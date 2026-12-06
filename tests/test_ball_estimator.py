"""感知模块单元测试 — BallEstimator 卡尔曼滤波器（显式物理时间）+ RM65Env 集成。

S1 时间合同：
- ``update`` 必须显式接收观测的物理时刻 ``observed_at``，不读取任何墙钟；
- 后验只停在最后已融合观测时刻，查询 ``estimate_at`` 是只读投影；
- 过程噪声按固定参考格点模型累积：Q0 只在 ``origin + k*dt`` 注入，区间为
  ``(t0, t1]``，每次注入按 ``F(t1 - τ_k) Q0 F(t1 - τ_k)^T`` 传播到目标时刻。

本文件的数学期望全部由测试侧独立公式生成（不调用生产 ``_build_Q``/``_predict``
helper），避免同义反复。
"""

import time

import numpy as np
import pytest
from pathlib import Path

from src.sim.rm65_env import RM65Env
from src.perception.ball_estimator import BallEstimator
from src.perception import BallEstimator as BallEstimatorTopLevel

MODEL_PATH = Path(__file__).parent.parent / "src" / "robot" / "rm65_model.xml"

# 独立 oracle 的物理常量（与生产实现解耦；默认重力与项目一致）。
_G = 9.80665


# ---------------------------------------------------------------------------
# 测试侧独立数学公式（不复用生产 helper）
# ---------------------------------------------------------------------------


def _transition(dt: float) -> np.ndarray:
    """独立构造匀速模型状态转移矩阵 F(dt)（6x6）。"""
    i3 = np.eye(3)
    z3 = np.zeros((3, 3))
    return np.block([[i3, dt * i3], [z3, i3]])


def _gravity_offset(dt: float) -> np.ndarray:
    """独立构造重力输入项：z 方向 -0.5g dt²，vz 方向 -g dt。"""
    offset = np.zeros(6)
    offset[2] = -0.5 * _G * dt * dt
    offset[5] = -_G * dt
    return offset


def _q0(a: float, b: float) -> np.ndarray:
    """单个参考区间的过程噪声 Q0：每轴位置方差 a、速度方差 b，无交叉项。"""
    q = np.zeros((6, 6))
    for axis in range(3):
        q[axis, axis] = a
        q[axis + 3, axis + 3] = b
    return q


def _q_grid(
    t0: float,
    t1: float,
    *,
    origin: float,
    dt0: float,
    a: float,
    b: float,
) -> np.ndarray:
    """独立公式：固定 origin 参考格点在区间 (t0, t1] 上的过程噪声累积。

    仅用于测试期望；格点时刻按 ``origin + k*dt0`` 逐点枚举（区间短，允许小循环）。
    """
    q = np.zeros((6, 6))
    if t1 <= t0:
        return q
    k = 1
    while True:
        tau = origin + k * dt0
        if tau > t1:
            break
        if tau > t0:
            f = _transition(t1 - tau)
            q = q + f @ _q0(a, b) @ f.T
        k += 1
    return q


def _r_matrix(pos_std: float, vel_std: float) -> np.ndarray:
    """独立构造观测噪声协方差 R。"""
    r = np.zeros((6, 6))
    r[0, 0] = r[1, 1] = r[2, 2] = pos_std ** 2
    r[3, 3] = r[4, 4] = r[5, 5] = vel_std ** 2
    return r


def _reference_predict(
    state: np.ndarray,
    cov: np.ndarray,
    dt: float,
    *,
    t0: float,
    t1: float,
    origin: float,
    dt0: float,
    a: float,
    b: float,
) -> tuple[np.ndarray, np.ndarray]:
    """独立预测步：x̄ = F x + Bu_g，P̄ = F P F^T + Q(t0,t1)。"""
    f = _transition(dt)
    return (
        f @ state + _gravity_offset(dt),
        f @ cov @ f.T + _q_grid(t0, t1, origin=origin, dt0=dt0, a=a, b=b),
    )


def _reference_correct(
    state: np.ndarray,
    cov: np.ndarray,
    z_pos: np.ndarray,
    z_vel: np.ndarray,
    *,
    pos_std: float,
    vel_std: float,
) -> tuple[np.ndarray, np.ndarray]:
    """独立校正步：K = P (P+R)^-1，x = x + K(z-x)，P = (I-K)P。"""
    r = _r_matrix(pos_std, vel_std)
    innovation = np.hstack([z_pos, z_vel]) - state
    gain = cov @ np.linalg.inv(cov + r)
    return state + gain @ innovation, (np.eye(6) - gain) @ cov


# 大过程噪声参数：让 Q 累积项在协方差中占主导，便于独立核对。
_A = 100.0 ** 2
_B = 100.0 ** 2
_PROCESS_NOISE_POS = 100.0
_PROCESS_NOISE_VEL = 100.0


def _big_q_estimator(
    *,
    pos_noise_std: float = 0.02,
    vel_noise_std: float = 0.2,
    dt: float = 0.005,
) -> BallEstimator:
    """构造过程噪声占主导的估计器（供区间 Q 精确核对）。"""
    return BallEstimator(
        dt=dt,
        pos_noise_std=pos_noise_std,
        vel_noise_std=vel_noise_std,
        process_noise_pos=_PROCESS_NOISE_POS,
        process_noise_vel=_PROCESS_NOISE_VEL,
    )


class TestPublicImport:
    """感知模块顶层导出。"""

    def test_top_level_import(self) -> None:
        """from src.perception import BallEstimator 可用且等价。"""
        assert BallEstimatorTopLevel is BallEstimator


class TestBackwardCompatNoEstimator:
    """基线：RM65Env 不持有滤波器，滤波责任归感知门控。"""

    def test_rm65env_no_estimator_works(self) -> None:
        """RM65Env(model_path) 正常初始化，且不再暴露估计器属性。"""
        env = RM65Env(MODEL_PATH, dt=0.005)
        assert not hasattr(env, "_estimator")
        assert not hasattr(env, "_preprocessor")

    def test_get_ball_state_returns_raw(self) -> None:
        """无 estimator 时 get_ball_state 返回 MuJoCo 原始数据。"""
        env = RM65Env(MODEL_PATH, dt=0.005)
        env.reset()
        pos, vel = env.get_ball_state()
        assert pos.shape == (3,)
        assert vel.shape == (3,)
        # 球初始位置在 [5.0, 0.0, 2.0]（reset 中的默认值）
        np.testing.assert_allclose(pos, [5.0, 0.0, 2.0], atol=0.01)

    def test_get_ball_pos_vel_independent(self) -> None:
        """无 estimator 时 get_ball_pos/vel 各自返回独立分量。"""
        env = RM65Env(MODEL_PATH, dt=0.005)
        env.reset()
        pos = env.get_ball_pos()
        vel = env.get_ball_vel()
        assert pos.shape == (3,)
        assert vel.shape == (3,)
        np.testing.assert_allclose(pos, [5.0, 0.0, 2.0], atol=0.01)


class TestBallEstimatorInit:
    """BallEstimator 初始化和首次观测。"""

    def test_first_update_slams_state(self) -> None:
        """首次 update() 应以观测值 slam 初始化状态。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        pos, vel = est.update(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.1, 0.2, 0.3]),
            observed_at=0.0,
        )
        np.testing.assert_allclose(pos, [1.0, 2.0, 3.0], atol=1e-6)
        np.testing.assert_allclose(vel, [0.1, 0.2, 0.3], atol=1e-6)

    def test_initialization_records_origin_time(self) -> None:
        """首次完整估计把物理时刻记为固定参考格点 origin。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        assert est.origin_time is None
        est.update(
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0]),
            observed_at=0.004,
        )
        assert est.origin_time == pytest.approx(0.004)
        assert est.last_observation_time == pytest.approx(0.004)


class TestBallEstimatorConvergence:
    """BallEstimator 收敛性测试。"""

    def test_repeated_update_converges(self) -> None:
        """滤波状态沿着同一物理轨迹收敛于真值。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.1)
        traces = []
        for i in range(50):
            t = i * 0.005
            true_z = 1.2 - 3.0 * t - 0.5 * 9.81 * t * t
            true_vz = -3.0 - 9.81 * t
            pos_in = np.array([0.35 + -1.5 * t, -7.91 + 9.9 * t, true_z])
            vel_in = np.array([-1.5, 9.9, true_vz])
            est.update(pos_in, vel_in, observed_at=t)
            traces.append(np.trace(est.covariance))

        final_pos, final_vel = est.state
        t_end = 49 * 0.005
        true_p = np.array([0.35 + -1.5 * t_end, -7.91 + 9.9 * t_end,
                           1.2 - 3.0 * t_end - 0.5 * 9.81 * t_end * t_end])
        true_v = np.array([-1.5, 9.9, -3.0 - 9.81 * t_end])
        np.testing.assert_allclose(final_pos, true_p, atol=0.10)
        np.testing.assert_allclose(final_vel, true_v, atol=0.30)
        assert traces[-1] < traces[0]


class TestBallEstimatorAttenuation:
    """BallEstimator 噪声衰减能力。"""

    def test_filter_attenuates_noise(self) -> None:
        """滤波后 RMSE < 原始观测 RMSE 的 1/3。"""
        rng = np.random.default_rng(42)
        dt = 0.005
        est = BallEstimator(dt=dt, pos_noise_std=0.05, vel_noise_std=0.3,
                            pos_noise_xyz=None, vel_noise_xyz=None)

        n = 200
        true_pos = np.zeros((n, 3))
        true_vel = np.zeros((n, 3))
        obs_pos = np.zeros((n, 3))
        obs_vel = np.zeros((n, 3))
        filt_pos = np.zeros((n, 3))
        filt_vel = np.zeros((n, 3))

        v0 = np.array([-1.5, 9.9, -3.0], dtype=float)
        g = np.array([0.0, 0.0, -9.81])
        for i in range(n):
            t = i * dt
            true_pos[i] = np.array([0.35, -7.91, 1.2]) + v0 * t + 0.5 * g * t * t
            true_vel[i] = v0 + g * t

            obs_pos[i] = true_pos[i] + rng.normal(0, 0.05, 3)
            obs_vel[i] = true_vel[i] + rng.normal(0, 0.3, 3)

            fp, fv = est.update(obs_pos[i], obs_vel[i], observed_at=t)
            filt_pos[i] = fp
            filt_vel[i] = fv

        raw_rmse_pos = np.sqrt(np.mean((obs_pos - true_pos) ** 2))
        filt_rmse_pos = np.sqrt(np.mean((filt_pos - true_pos) ** 2))
        assert filt_rmse_pos < raw_rmse_pos * 0.35

        raw_rmse_vel = np.sqrt(np.mean((obs_vel - true_vel) ** 2))
        filt_rmse_vel = np.sqrt(np.mean((filt_vel - true_vel) ** 2))
        assert filt_rmse_vel < raw_rmse_vel * 0.35


class TestBallEstimatorBounce:
    """BallEstimator 弹跳保护。"""

    def test_bounce_detection_handles_vz_flip(self) -> None:
        """弹跳后滤波器快速跟踪 vz 翻转，不卡在负值。"""
        rng = np.random.default_rng(42)
        dt = 0.005
        g = 9.80665
        est = BallEstimator(dt=dt, pos_noise_std=0.02, vel_noise_std=0.2, g=g)

        z = 1.2
        vz = -3.0
        total_steps = 200
        true_vz = np.zeros(total_steps)
        filt_vz = np.zeros(total_steps)
        bounce_happened = False

        for i in range(total_steps):
            z += vz * dt
            vz += -g * dt
            if z < 0.033 and vz < 0 and not bounce_happened:
                z = 0.033
                vz = -vz * 0.75
                bounce_happened = True
            true_vz[i] = vz
            z_obs = z + rng.normal(0, 0.02)
            vz_obs = vz + rng.normal(0, 0.2)
            _, fv = est.update(np.array([0.0, 0.0, z_obs]),
                               np.array([0.0, 0.0, vz_obs]),
                               observed_at=i * dt)
            filt_vz[i] = fv[2]

        assert bounce_happened
        # 弹跳后 30~40 步滤波 vz 应转为正值
        peak_idx = int(0.3 / dt)  # ~60 steps after start
        assert np.mean(filt_vz[peak_idx:peak_idx + 10]) > 0.0
        assert not np.any(np.isnan(est.covariance))


class TestBallEstimatorIdentity:
    """BallEstimator 零噪声恒等。"""

    def test_zero_noise_is_identity(self) -> None:
        """σ=0 时滤波输出 = 观测（不引入偏差）。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.0, vel_noise_std=0.0)
        for i in range(10):
            fp, fv = est.update(
                np.array([1.0, 2.0, 3.0]),
                np.array([0.1, 0.2, 0.3]),
                observed_at=i * 0.005,
            )
            np.testing.assert_allclose(fp, [1.0, 2.0, 3.0], atol=0.01)
            np.testing.assert_allclose(fv, [0.1, 0.2, 0.3], atol=0.01)


class TestBallEstimatorVariableDt:
    """BallEstimator 自适应帧间隔（显式采样时刻驱动的非均匀区间）。"""

    def test_variable_dt_handling(self) -> None:
        """变速输入（5ms / 33ms / 跳帧200ms）不导致发散或无 NaN。"""
        dt_default = 0.005
        est = BallEstimator(dt=dt_default, pos_noise_std=0.01, vel_noise_std=0.05)

        pos = np.array([0.35, -7.91, 1.2], dtype=float)
        vel = np.array([-1.5, 9.9, -3.0], dtype=float)
        t = 0.0

        for step in range(100):
            intervals = [0.005, 0.005, 0.005, 0.033, 0.033, 0.005, 0.005, 0.200]
            dt_i = intervals[step % len(intervals)]
            pos += vel * dt_i
            vel[2] += -9.81 * dt_i
            t += dt_i

            fp, fv = est.update(pos, vel, observed_at=t)
            assert not np.any(np.isnan(est.covariance))
            assert not np.any(np.isinf(fp))
            assert not np.any(np.isinf(fv))


class TestRM65EnvTruthInterface:
    """RM65Env 只保留物理执行/真值职责（旧内置滤波构造参数已退出）。"""

    def test_get_ball_state_is_truth_snapshot(self) -> None:
        """get_ball_state/pos/vel 与 get_ball_truth_state 返回同一物理真值。"""
        env = RM65Env(MODEL_PATH, dt=0.005)
        env.reset()
        state_pos, state_vel = env.get_ball_state()
        truth_pos, truth_vel = env.get_ball_truth_state()
        np.testing.assert_array_equal(state_pos, truth_pos)
        np.testing.assert_array_equal(state_vel, truth_vel)
        np.testing.assert_array_equal(env.get_ball_pos(), truth_pos)
        np.testing.assert_array_equal(env.get_ball_vel(), truth_vel)

    def test_reset_restores_physical_ball_state(self) -> None:
        """reset 恢复物理球初态，且不依赖任何估计器状态。"""
        env = RM65Env(MODEL_PATH, dt=0.005)
        env.reset()
        pos, _vel = env.get_ball_state()
        np.testing.assert_allclose(pos, [5.0, 0.0, 2.0], atol=0.01)
        env.set_ball_state(
            np.array([4.0, 1.0, 1.5]), np.array([0.0, -2.0, 0.5])
        )
        env.reset()
        pos_reset, _ = env.get_ball_state()
        np.testing.assert_allclose(pos_reset, [5.0, 0.0, 2.0], atol=0.01)


class TestRM65EnvLegacyFilterInjectionRejected:
    """旧内置滤波注入参数已删除：构造期显式拒绝，不静默接受。"""

    def test_estimator_config_rejected(self) -> None:
        """estimator_config 关键字不再被 RM65Env 接受。"""
        with pytest.raises(TypeError):
            RM65Env(  # type: ignore[call-arg]
                MODEL_PATH, dt=0.005,
                estimator_config={"pos_noise_std": 0.02},
            )

    def test_estimator_instance_rejected(self) -> None:
        """estimator 实例注入不再被 RM65Env 接受。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.05)
        with pytest.raises(TypeError):
            RM65Env(MODEL_PATH, dt=0.005, estimator=est)  # type: ignore[call-arg]

    def test_preprocessor_rejected(self) -> None:
        """preprocessor 注入不再被 RM65Env 接受。"""
        with pytest.raises(TypeError):
            RM65Env(  # type: ignore[call-arg]
                MODEL_PATH, dt=0.005, preprocessor=lambda *a, **k: None,
            )


class TestBallEstimatorZeroR:
    """R=0 直通透传：off 组 KF 性能税归零的基础。"""

    def test_zero_r_passthrough_returns_obs_unmodified(self) -> None:
        """R=0 时 update() 返回观测原样，不被 predict 或 Kalman 修改。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.0, vel_noise_std=0.0)
        est.update(
            np.array([1.0, 2.0, 3.0]),
            np.array([-0.5, 1.5, -2.0]),
            observed_at=0.0,
        )
        pos, vel = est.update(
            np.array([1.1, 2.2, 3.3]),
            np.array([-0.6, 1.6, -2.2]),
            observed_at=0.005,
        )
        np.testing.assert_allclose(pos, [1.1, 2.2, 3.3], atol=1e-10)
        np.testing.assert_allclose(vel, [-0.6, 1.6, -2.2], atol=1e-10)

    def test_zero_r_state_set_to_observation(self) -> None:
        """R=0 时内部状态 _x 直接设为观测值 [pos, vel]。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.0, vel_noise_std=0.0)
        est.update(
            np.array([10.0, 20.0, 30.0]),
            np.array([-5.0, 1.0, -2.0]),
            observed_at=0.0,
        )
        np.testing.assert_allclose(
            est._x, [10.0, 20.0, 30.0, -5.0, 1.0, -2.0], atol=1e-10
        )

    def test_zero_r_marks_initialized(self) -> None:
        """从未初始化时 R=0 首次 update() 也会标记 _initialized=True。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.0, vel_noise_std=0.0)
        assert est._initialized is False
        est.update(
            np.array([0.0, 0.0, 0.0]),
            np.array([0.0, 0.0, 0.0]),
            observed_at=0.0,
        )
        assert est._initialized is True

    def test_zero_r_no_predict_invoked_on_init(self) -> None:
        """R=0 首次调用（未初始化）不走 predict → 无除以零风险。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.0, vel_noise_std=0.0)
        pos, vel = est.update(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.1, 0.2, 0.3]),
            observed_at=0.0,
        )
        np.testing.assert_allclose(pos, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(vel, [0.1, 0.2, 0.3])

    def test_zero_r_handles_repeated_calls(self) -> None:
        """R=0 时反复调用 update() 始终直通，不累积偏差。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.0, vel_noise_std=0.0)
        for i in range(20):
            p_ref = np.array([float(i), float(i * 2), float(i * 3)])
            v_ref = np.array([0.1 * i, -0.1 * i, 0.0])
            p, v = est.update(p_ref, v_ref, observed_at=i * 0.005)
            np.testing.assert_allclose(p, p_ref, atol=1e-10, err_msg=f"步 {i} pos 偏差")
            np.testing.assert_allclose(v, v_ref, atol=1e-10, err_msg=f"步 {i} vel 偏差")

    def test_zero_r_zero_q_no_singularity(self) -> None:
        """R=0 + Q=0 也不触发矩阵奇异（inv(0)）。需要 ≥3 次调用触发。"""
        est = BallEstimator(
            dt=0.005, pos_noise_std=0.0, vel_noise_std=0.0,
            process_noise_pos=0.0, process_noise_vel=0.0,
        )
        est.update(
            np.array([1.0, 2.0, 3.0]),
            np.array([0.1, 0.2, 0.3]),
            observed_at=0.0,
        )
        est.update(
            np.array([1.1, 2.2, 3.3]),
            np.array([0.4, 0.5, 0.6]),
            observed_at=0.005,
        )
        pos, vel = est.update(
            np.array([1.5, 2.5, 3.5]),
            np.array([0.7, 0.8, 0.9]),
            observed_at=0.010,
        )
        np.testing.assert_allclose(pos, [1.5, 2.5, 3.5], atol=1e-10)
        np.testing.assert_allclose(vel, [0.7, 0.8, 0.9], atol=1e-10)


class TestBallEstimatorDynamicR:
    """BallEstimator 动态观测噪声参数。"""

    def test_update_noise_params_dynamic_R(self) -> None:
        """缩小噪声参数后协方差进一步减小。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.1, vel_noise_std=0.5)

        for i in range(5):
            est.update(
                np.array([1.0, 2.0, 3.0]),
                np.array([0.1, 0.2, 0.3]),
                observed_at=i * 0.005,
            )

        est.update_noise_params(pos_noise_std=0.001, vel_noise_std=0.005)
        assert est._R[0, 0] == 0.001 ** 2
        assert est._R[3, 3] == 0.005 ** 2

        p_before = np.trace(est.covariance)
        for i in range(5):
            est.update(
                np.array([1.0, 2.0, 3.0]),
                np.array([0.1, 0.2, 0.3]),
                observed_at=(5 + i) * 0.005,
            )
        p_after = np.trace(est.covariance)
        assert p_after < p_before

    def test_incremental_update_preserves_per_axis(self) -> None:
        """per-axis R 设置后，增量更新未传的轴保持原值。"""
        est = BallEstimator(dt=0.005, pos_noise_xyz=(0.02, 0.05, 0.03))
        est.update_noise_params(vel_noise_std=0.1)
        assert est._R[0, 0] == 0.02 ** 2
        assert est._R[1, 1] == 0.05 ** 2
        assert est._R[2, 2] == 0.03 ** 2
        assert est._R[3, 3] == est._R[4, 4] == est._R[5, 5] == 0.1 ** 2


class TestBallEstimatorExplicitTime:
    """S1 时间合同：显式时刻、纯查询、固定参考格点 Q 累积。"""

    def test_explicit_observation_time_ignores_wall_clock(self, monkeypatch) -> None:
        """显式观测时间决定传播；fake 墙钟值不改变滤波结果。"""
        calls = {"n": 0}

        def _fake_perf_counter() -> float:
            calls["n"] += 1
            # 墙钟值与物理时刻无关，且第二次调用给出巨大间隔。
            return 500.0 if calls["n"] == 1 else 900.0

        monkeypatch.setattr(time, "perf_counter", _fake_perf_counter)

        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        z0 = np.array([1.0, 2.0, 3.0])
        v0 = np.array([0.1, 0.2, 0.3])
        z1 = np.array([1.05, 2.1, 3.2])
        v1 = np.array([0.11, 0.21, 0.31])
        est.update(z0, v0, observed_at=0.0)
        pos, vel = est.update(z1, v1, observed_at=0.010)

        # 独立期望：x̄ = F(0.010) x0 + Bu_g，再按显式时刻校正。
        x0 = np.hstack([z0, v0])
        predicted = _transition(0.010) @ x0 + _gravity_offset(0.010)
        expected, _ = _reference_correct(
            predicted,
            _transition(0.010) @ (np.eye(6) * 100.0) @ _transition(0.010).T
            + _q_grid(0.0, 0.010, origin=0.0, dt0=0.005,
                      a=0.001 ** 2, b=0.01 ** 2),
            z1,
            v1,
            pos_std=0.02,
            vel_std=0.2,
        )
        np.testing.assert_allclose(np.hstack([pos, vel]), expected, atol=1e-9)

    def test_observation_after_future_query_uses_posterior_time(self) -> None:
        """先查询未来再接纳更早但未融合的观测时，从持久后验时刻推进。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        z0 = np.array([0.35, -7.91, 1.2])
        v0 = np.array([-1.5, 9.9, -3.0])
        est.update(z0, v0, observed_at=0.010)

        # 查询未来 20ms：纯读，不应改变后验。
        future = est.estimate_at(0.020)
        assert future is not None

        z1 = np.array([0.34, -7.90, 1.19])
        v1 = np.array([-1.5, 9.9, -2.99])
        pos, vel = est.update(z1, v1, observed_at=0.018)

        # 期望从 0.010 的持久后验推进 8ms，而不是从查询目标 0.020 回滚。
        predicted, predicted_cov = _reference_predict(
            np.hstack([z0, v0]),
            np.eye(6) * 100.0,
            0.008,
            t0=0.010,
            t1=0.018,
            origin=0.010,
            dt0=0.005,
            a=0.001 ** 2,
            b=0.01 ** 2,
        )
        expected, expected_cov = _reference_correct(
            predicted, predicted_cov, z1, v1, pos_std=0.02, vel_std=0.2
        )
        np.testing.assert_allclose(np.hstack([pos, vel]), expected, atol=1e-9)
        np.testing.assert_allclose(est.covariance, expected_cov, atol=1e-12)
        assert est.last_observation_time == pytest.approx(0.018)

    def test_query_does_not_mutate_posterior_or_origin(self) -> None:
        """同一时刻重复查询不改变后验、origin，也不影响后续接纳路径。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        est.update(
            np.array([0.35, -7.91, 1.2]),
            np.array([-1.5, 9.9, -3.0]),
            observed_at=0.002,
        )
        state_before = est.state
        cov_before = est.covariance
        origin_before = est.origin_time

        first = est.estimate_at(0.018)
        second = est.estimate_at(0.018)
        assert first is not None and second is not None

        mp0, mv0 = state_before
        np.testing.assert_allclose(est.state[0], mp0, atol=0.0)
        np.testing.assert_allclose(est.state[1], mv0, atol=0.0)
        np.testing.assert_allclose(est.covariance, cov_before, atol=0.0)
        assert est.origin_time == origin_before
        np.testing.assert_allclose(first[0], second[0], atol=0.0)
        np.testing.assert_allclose(first[1], second[1], atol=0.0)
        np.testing.assert_allclose(first[2], second[2], atol=0.0)

        # 与从未查询过的孪生估计器走后续接纳路径，结果必须一致。
        twin = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        twin.update(
            np.array([0.35, -7.91, 1.2]),
            np.array([-1.5, 9.9, -3.0]),
            observed_at=0.002,
        )
        z1 = np.array([0.3, -7.8, 1.25])
        v1 = np.array([-1.4, 9.8, -2.9])
        pos, vel = est.update(z1, v1, observed_at=0.020)
        twin_pos, twin_vel = twin.update(z1, v1, observed_at=0.020)
        np.testing.assert_allclose(np.hstack([pos, vel]), np.hstack([twin_pos, twin_vel]), atol=0.0)
        np.testing.assert_allclose(est.covariance, twin.covariance, atol=0.0)

    def test_interval_q_matches_independent_block_formula(self) -> None:
        """区间 Q 累积与独立闭式/枚举公式一致（含非格点起点与闭式系数）。"""
        dt0 = 0.005
        pos_std, vel_std = 0.02, 0.2
        a, b = _A, _B

        # 闭式系数核对：plan 的显式期望值。
        q_10 = _q_grid(0.0, 0.010, origin=0.0, dt0=dt0, a=a, b=b)
        np.testing.assert_allclose(q_10[0, 0], 2 * a + 25e-6 * b, rtol=1e-12)
        np.testing.assert_allclose(q_10[0, 3], 0.005 * b, rtol=1e-12)
        np.testing.assert_allclose(q_10[3, 3], 2 * b, rtol=1e-12)

        q_13 = _q_grid(0.0, 0.013, origin=0.0, dt0=dt0, a=a, b=b)
        np.testing.assert_allclose(q_13[0, 0], 2 * a + 73e-6 * b, rtol=1e-12)
        np.testing.assert_allclose(q_13[0, 3], 0.011 * b, rtol=1e-12)
        np.testing.assert_allclose(q_13[3, 3], 2 * b, rtol=1e-12)

        # 5+5=10 与 7+6=13 的区间合成（无中间校正/弹跳）。
        f5 = _transition(0.005)
        np.testing.assert_allclose(
            q_10,
            f5 @ _q_grid(0.0, 0.005, origin=0.0, dt0=dt0, a=a, b=b) @ f5.T
            + _q_grid(0.005, 0.010, origin=0.0, dt0=dt0, a=a, b=b),
            rtol=1e-12, atol=0.0,
        )
        f6 = _transition(0.006)
        np.testing.assert_allclose(
            q_13,
            f6 @ _q_grid(0.0, 0.007, origin=0.0, dt0=dt0, a=a, b=b) @ f6.T
            + _q_grid(0.007, 0.013, origin=0.0, dt0=dt0, a=a, b=b),
            rtol=1e-12, atol=0.0,
        )

        # 生产实现：初始化后纯查询，P = F P0 F^T + Q(0,t1)。
        for t1 in (0.010, 0.013):
            est = _big_q_estimator()
            est.update(
                np.zeros(3), np.zeros(3), observed_at=0.0,
            )
            result = est.estimate_at(t1)
            assert result is not None
            expected = (
                _transition(t1) @ (np.eye(6) * 100.0) @ _transition(t1).T
                + _q_grid(0.0, t1, origin=0.0, dt0=dt0, a=a, b=b)
            )
            np.testing.assert_allclose(result[2], expected, rtol=1e-10, atol=1e-9)

        # 非格点起点 .007→.013：只含 .010 的注入（含一次非格点校正）。
        est = _big_q_estimator()
        est.update(np.zeros(3), np.zeros(3), observed_at=0.0)
        z1 = np.array([0.01, -0.02, 0.03])
        v1 = np.array([0.1, -0.1, 0.2])
        est.update(z1, v1, observed_at=0.007)
        result = est.estimate_at(0.013)
        assert result is not None
        x1, p1 = _reference_predict(
            np.hstack([np.zeros(3), np.zeros(3)]),
            np.eye(6) * 100.0,
            0.007,
            t0=0.0,
            t1=0.007,
            origin=0.0,
            dt0=dt0,
            a=a,
            b=b,
        )
        x1, p1 = _reference_correct(x1, p1, z1, v1, pos_std=pos_std, vel_std=vel_std)
        expected_x, expected_p = _reference_predict(
            x1, p1, 0.006,
            t0=0.007, t1=0.013, origin=0.0, dt0=dt0, a=a, b=b,
        )
        np.testing.assert_allclose(result[0], expected_x[:3], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(result[1], expected_x[3:], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(result[2], expected_p, rtol=1e-10, atol=1e-9)

        # origin=.002，非格点校正 .006 后查 .018：含 .007/.012/.017 注入。
        est = _big_q_estimator()
        est.update(np.zeros(3), np.zeros(3), observed_at=0.002)
        z1 = np.array([0.005, -0.01, 0.02])
        v1 = np.array([0.05, -0.05, 0.1])
        est.update(z1, v1, observed_at=0.006)
        result = est.estimate_at(0.018)
        assert result is not None
        x1, p1 = _reference_predict(
            np.hstack([np.zeros(3), np.zeros(3)]),
            np.eye(6) * 100.0,
            0.004,
            t0=0.002, t1=0.006, origin=0.002, dt0=dt0, a=a, b=b,
        )
        x1, p1 = _reference_correct(x1, p1, z1, v1, pos_std=pos_std, vel_std=vel_std)
        expected_x, expected_p = _reference_predict(
            x1, p1, 0.012,
            t0=0.006, t1=0.018, origin=0.002, dt0=dt0, a=a, b=b,
        )
        np.testing.assert_allclose(result[0], expected_x[:3], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(result[1], expected_x[3:], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(result[2], expected_p, rtol=1e-10, atol=1e-9)

    def test_reference_grid_endpoints_are_half_open(self) -> None:
        """参考格点区间为 (t0, t1]：起点端点不注入、终点端点注入。"""
        dt0 = 0.005
        a, b = _A, _B
        p0 = np.eye(6) * 100.0
        grid = 0.010

        def _query_cov(est: BallEstimator, t1: float) -> np.ndarray:
            result = est.estimate_at(t1)
            assert result is not None
            return result[2]

        def _fresh() -> BallEstimator:
            est = _big_q_estimator()
            est.update(np.zeros(3), np.zeros(3), observed_at=0.0)
            return est

        # 零区间：同一时刻查询不注入任何 Q。
        np.testing.assert_allclose(_query_cov(_fresh(), 0.0), p0, atol=0.0)

        # t1 恰在格点：// .005 与 .010 两个注入点都包含。
        expected_at_grid = (
            _transition(grid) @ p0 @ _transition(grid).T
            + _q_grid(0.0, grid, origin=0.0, dt0=dt0, a=a, b=b)
        )
        np.testing.assert_allclose(
            _query_cov(_fresh(), grid), expected_at_grid, rtol=1e-10, atol=1e-9
        )

        # t1 在格点左侧一个 ulp：不包含 .010 注入。
        below = np.nextafter(grid, 0.0)
        expected_below = (
            _transition(below) @ p0 @ _transition(below).T
            + _q_grid(0.0, below, origin=0.0, dt0=dt0, a=a, b=b)
        )
        np.testing.assert_allclose(
            _query_cov(_fresh(), below), expected_below, rtol=1e-10, atol=1e-9
        )
        assert expected_below[0, 0] < expected_at_grid[0, 0]

        # t1 在格点右侧一个 ulp：仍包含 .010 注入。
        above = np.nextafter(grid, np.inf)
        np.testing.assert_allclose(
            _query_cov(_fresh(), above), expected_at_grid, rtol=1e-9, atol=1e-6
        )

        # t0 恰在格点（.005）：区间 (.005, .010] 只注入 .010。
        est = _fresh()
        z1 = np.array([0.01, -0.02, 0.03])
        v1 = np.array([0.1, -0.1, 0.2])
        est.update(z1, v1, observed_at=0.005)
        x1, p1 = _reference_predict(
            np.zeros(6), p0, 0.005,
            t0=0.0, t1=0.005, origin=0.0, dt0=dt0, a=a, b=b,
        )
        x1, p1 = _reference_correct(x1, p1, z1, v1, pos_std=0.02, vel_std=0.2)
        expected_x, expected_p = _reference_predict(
            x1, p1, 0.005,
            t0=0.005, t1=0.010, origin=0.0, dt0=dt0, a=a, b=b,
        )
        result = est.estimate_at(0.010)
        assert result is not None
        np.testing.assert_allclose(result[2], expected_p, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(result[0], expected_x[:3], rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(result[1], expected_x[3:], rtol=1e-10, atol=1e-9)

    def test_correction_does_not_rebase_noise_grid(self) -> None:
        """非格点校正不移动 origin；后续 Q 仍按初始化时刻的格点累积。"""
        dt0 = 0.005
        a, b = _A, _B
        est = _big_q_estimator()
        est.update(np.zeros(3), np.zeros(3), observed_at=0.002)
        assert est.origin_time == pytest.approx(0.002)

        z1 = np.array([0.01, -0.02, 0.03])
        v1 = np.array([0.1, -0.1, 0.2])
        est.update(z1, v1, observed_at=0.006)
        assert est.origin_time == pytest.approx(0.002)

        result = est.estimate_at(0.018)
        assert result is not None
        # 与“origin 被改写成 .006”的假设值不同（后者只含 .011/.016）。
        wrong_q = _q_grid(0.006, 0.018, origin=0.006, dt0=dt0, a=a, b=b)
        right_q = _q_grid(0.006, 0.018, origin=0.002, dt0=dt0, a=a, b=b)
        assert not np.allclose(wrong_q, right_q)

        x1, p1 = _reference_predict(
            np.zeros(6), np.eye(6) * 100.0, 0.004,
            t0=0.002, t1=0.006, origin=0.002, dt0=dt0, a=a, b=b,
        )
        x1, p1 = _reference_correct(x1, p1, z1, v1, pos_std=0.02, vel_std=0.2)
        _expected_x, expected_p = _reference_predict(
            x1, p1, 0.012,
            t0=0.006, t1=0.018, origin=0.002, dt0=dt0, a=a, b=b,
        )
        np.testing.assert_allclose(result[2], expected_p, rtol=1e-10, atol=1e-9)

    def test_reset_rebases_only_after_valid_initialization(self) -> None:
        """reset 清空 origin/后验；只有新的完整初始化才重建参考格点。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        assert est.estimate_at(0.0) is None
        assert est.origin_time is None
        est.reset()
        assert est.estimate_at(0.010) is None
        assert est.origin_time is None

        est.update(
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0]),
            observed_at=0.004,
        )
        est.update(
            np.array([0.01, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0]),
            observed_at=0.010,
        )
        assert est.origin_time == pytest.approx(0.004)

        est.reset()
        assert est.initialized is False
        assert est.origin_time is None
        assert est.last_observation_time is None
        assert est.estimate_at(0.010) is None

        est.update(
            np.array([0.0, 0.0, 1.0]),
            np.array([0.0, 0.0, 0.0]),
            observed_at=0.020,
        )
        assert est.origin_time == pytest.approx(0.020)
        result = est.estimate_at(0.026)
        assert result is not None
        expected_p = (
            _transition(0.006) @ (np.eye(6) * 100.0) @ _transition(0.006).T
            + _q_grid(0.020, 0.026, origin=0.020, dt0=0.005,
                      a=0.001 ** 2, b=0.01 ** 2)
        )
        np.testing.assert_allclose(result[2], expected_p, rtol=1e-10, atol=1e-9)
        # 新 origin 下区间 (.020, .026] 只有 .025 一个注入点。
        old_origin_q = _q_grid(0.020, 0.026, origin=0.004, dt0=0.005,
                               a=0.001 ** 2, b=0.01 ** 2)
        assert not np.allclose(old_origin_q, expected_p - _transition(0.006) @ (np.eye(6) * 100.0) @ _transition(0.006).T)

    def test_estimate_at_requires_non_negative_interval(self) -> None:
        """查询目标早于最后融合时刻时显式拒绝，不反演后验。"""
        est = BallEstimator(dt=0.005, pos_noise_std=0.02, vel_noise_std=0.2)
        est.update(np.zeros(3), np.zeros(3), observed_at=0.010)
        with pytest.raises(ValueError):
            est.estimate_at(0.005)


# ===== R1-fix（R1-09）：零 R 直通路径必须共享时间防护 =====


class TestZeroNoiseTimeGuard:
    """零测量噪声直通不得倒退持久后验时刻或污染时间语义。"""

    def test_zero_noise_observation_does_not_roll_back_posterior_time(self) -> None:
        """较晚的零 R 样本被采纳后，较早样本不得改写后验时刻。"""
        estimator = BallEstimator(dt=0.005)
        estimator.update(
            np.array([0.1, 0.2, 1.0]),
            np.array([0.0, -1.0, 0.0]),
            observed_at=0.02,
        )
        estimator.update(
            np.array([0.2, 0.1, 1.1]),
            np.array([0.0, -1.0, 0.0]),
            observed_at=0.03,
        )
        later_state = estimator.state
        estimator.update(
            np.array([9.0, 9.0, 9.0]),
            np.array([0.0, 0.0, 0.0]),
            observed_at=0.01,
        )
        # 零 R 合法直通仍生效：较晚样本就是当前后验。
        np.testing.assert_array_equal(
            np.concatenate(estimator.state),
            np.array([0.2, 0.1, 1.1, 0.0, -1.0, 0.0]),
        )
        np.testing.assert_array_equal(estimator.state[0], later_state[0])
        np.testing.assert_array_equal(estimator.state[1], later_state[1])
        assert estimator.last_observation_time == pytest.approx(0.03)

    def test_zero_noise_observation_cannot_invert_target_time(self) -> None:
        """后验时刻一旦前进，零 R 直通不得让更早的查询时间变合法。"""
        estimator = BallEstimator(dt=0.005)
        estimator.update(np.zeros(3), np.zeros(3), observed_at=0.02)
        estimator.update(np.ones(3), np.ones(3), observed_at=0.01)
        with pytest.raises(ValueError):
            estimator.estimate_at(0.015)
