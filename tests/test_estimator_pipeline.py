"""感知管线端到端测试：BallEstimator + BallObservationGate + SimPerception。

S2 责任迁移说明：
- 原测试通过 ``RM65Env(estimator_config=..., preprocessor=...)`` 验证「环境内置
  观测噪声 + 内置 KF」管线。S2 后 ``RM65Env`` 只承担物理执行与真值读取
  （``get_ball_state``/``get_ball_pos``/``get_ball_vel`` 均返回物理真值），
  观测加噪、差分速度、动态 R、滤波与时刻语义全部上移到
  ``BallObservationGate`` + ``SimPerception``。
- 因此本文件改为直接构造 ``BallEstimator`` + ``BallObservationGate`` +
  ``SimPerception`` 的等价端到端合同：物理真值仍取自 MuJoCo（或解析抛物线
  fake 环境），噪声/滤波由门控在**显式物理时刻**驱动。原科学断言
  （滤波误差显著小于原始观测、弹跳后速度转向、高噪收敛、分轴噪声鲁棒性）
  与阈值逐项保留。

同噪声配对（R1-12 修复）：
- 原科学用例的判据是「同一噪声序列对照」：单一 ``rng`` 生成的带噪观测既是
  raw 误差基准，也是 KF 的输入。迁移到门控后若由门控内部加噪、测试再用另一
  个 RNG 重放 raw，比较对象会变成两条不同噪声实现。
- 本文件因此由测试侧用单一 RNG（与原用例相同的 seed）显式生成带噪观测，并
  以 ``BallObservation`` 经 ``BallObservationGate.observe`` 送入滤波器；raw
  基准与滤波输入**构造上同源**，不再依赖两条 RNG 的隐式对齐。
  ``SimPerception`` 的 observe/query 接线由 ``TestPipelineSmoke`` 与
  ``tests/test_sim_components.py`` 覆盖。
- 原 NumPy 解析用例全程使用手工高斯观测（无地面截断），初始 ``vz=-2``；本文件
  保持该输入与截断语义不变，不引入 ``add_observation_noise`` 的地面截断。
- 原 ``TestExp8Factory`` 断言的 ``scripts/exp/_exp8_config.py`` 私有 ``_R``
  属于脚本侧责任（S3 迁移范围），这里改为对 ``BallEstimator`` 公开行为
  的等价断言：测量噪声为 0 时直通透传、非零时发生平滑融合。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.ilqt.components.sim_perception import SimPerception
from src.perception.ball_estimator import BallEstimator
from src.perception.ball_obs_gate import BallObservationGate
from src.perception.types import BallObservation
from src.sim.rm65_env import RM65Env
from src.utils.noise import add_observation_noise

MODEL_PATH = Path(__file__).parent.parent / "src" / "robot" / "rm65_model.xml"
DT = 0.005
G = 9.80665
# 每个物理步都触发观测，等价于原 estimator_config 注入管线的「每步观测」。
OBS_FREQ = 200.0


def _filter_gate(
    *,
    estimator_pos_noise: float = 0.03,
    estimator_vel_noise: float = 0.3,
) -> BallObservationGate:
    """构造只做持久融合的门控：观测噪声由调用方显式注入。"""
    kf = BallEstimator(
        dt=DT,
        pos_noise_std=estimator_pos_noise,
        vel_noise_std=estimator_vel_noise,
    )
    return BallObservationGate(OBS_FREQ, DT, kf=kf)


def _gate_and_filter(
    *,
    seed: int,
    pos_std: float = 0.0,
    vel_std: float = 0.0,
    pos_std_xyz: tuple[float, float, float] | None = None,
    vel_std_xyz: tuple[float, float, float] | None = None,
    estimator_pos_noise: float = 0.03,
    estimator_vel_noise: float = 0.3,
) -> BallObservationGate:
    """构造「观测噪声 + KF」门控；噪声源与滤波器分离，便于独立重放。"""
    kf = BallEstimator(
        dt=DT,
        pos_noise_std=estimator_pos_noise,
        vel_noise_std=estimator_vel_noise,
    )
    return BallObservationGate(
        OBS_FREQ,
        DT,
        noise_pos=pos_std,
        noise_vel=vel_std,
        pos_std_xyz=pos_std_xyz,
        vel_std_xyz=vel_std_xyz,
        kf=kf,
        rng=np.random.default_rng(seed),
    )


def _rmse(estimated: np.ndarray, truth: np.ndarray) -> float:
    """三轴合并均方根误差。"""
    return float(np.sqrt(np.mean((estimated - truth) ** 2)))


def _find_bounce_step(true_vel: np.ndarray) -> int | None:
    """找到球 z 速度由负转正的第一个物理步（弹跳帧）。"""
    vz = true_vel[:, 2]
    for step in range(1, len(vz)):
        if vz[step - 1] < 0.0 and vz[step] > 0.0:
            return step
    return None


def _run_mujoco_pipeline(
    ball_pos0: np.ndarray,
    ball_vel0: np.ndarray,
    n_steps: int,
    *,
    seed: int,
    pos_std: float = 0.0,
    vel_std: float = 0.0,
    pos_std_xyz: tuple[float, float, float] | None = None,
    vel_std_xyz: tuple[float, float, float] | None = None,
    estimator_pos_noise: float = 0.03,
    estimator_vel_noise: float = 0.3,
) -> dict[str, np.ndarray]:
    """跑 MuJoCo 真值 + 同噪声配对观测 + 显式时间 KF 的端到端管线。

    物理真值读取与 ``env.step`` 推进都在这里完成。单一 RNG（``seed``）按物理
    步序生成带噪观测；该带噪观测既作为 raw 误差基准，又以 ``BallObservation``
    经门控送入显式时间 KF——raw 与 filtered 的对照是同一噪声实现（配对由构造
    保证，不依赖第二个随机源）。

    Returns:
        含 ``true_pos/true_vel/raw_pos/raw_vel/filt_pos/filt_vel`` 的轨迹字典。
    """
    env = RM65Env(MODEL_PATH, dt=DT)
    env.reset()
    env.set_ball_state(np.asarray(ball_pos0, dtype=float), np.asarray(ball_vel0, dtype=float))
    gate = _filter_gate(
        estimator_pos_noise=estimator_pos_noise,
        estimator_vel_noise=estimator_vel_noise,
    )
    rng = np.random.default_rng(seed)

    true_pos = np.zeros((n_steps, 3))
    true_vel = np.zeros((n_steps, 3))
    raw_pos = np.zeros((n_steps, 3))
    raw_vel = np.zeros((n_steps, 3))
    filt_pos = np.zeros((n_steps, 3))
    filt_vel = np.zeros((n_steps, 3))

    for step in range(n_steps):
        now = step * DT
        truth_p, truth_v = env.get_ball_truth_state()
        noisy_p, noisy_v = add_observation_noise(
            truth_p,
            truth_v,
            rng,
            pos_std=pos_std,
            vel_std=vel_std,
            pos_std_xyz=pos_std_xyz,
            vel_std_xyz=vel_std_xyz,
        )
        gate.observe(
            BallObservation(
                sample_id=(0, step),
                observed_at=now,
                position=noisy_p,
                velocity=noisy_v,
                velocity_source="measured",
            )
        )
        # 配对前提：200Hz 门控在 5ms 物理步下每步恰好接纳一个样本；
        # 若样本被拒，raw 轨迹与 KF 输入会错位，配对判据失效。
        assert gate.last_sample_id == (0, step)
        estimate = gate.estimate_at(now)
        assert estimate is not None

        true_pos[step] = truth_p
        true_vel[step] = truth_v
        raw_pos[step] = noisy_p
        raw_vel[step] = noisy_v
        filt_pos[step] = estimate.position
        filt_vel[step] = estimate.velocity
        env.step(np.zeros(env.NU))

    return {
        "true_pos": true_pos,
        "true_vel": true_vel,
        "raw_pos": raw_pos,
        "raw_vel": raw_vel,
        "filt_pos": filt_pos,
        "filt_vel": filt_vel,
    }


class _AnalyticBallEnv:
    """解析抛物线球环境：只提供真值读取接口，用于无 MuJoCo 的管线测试。"""

    def __init__(self, position: np.ndarray, velocity: np.ndarray) -> None:
        self._p0 = np.asarray(position, dtype=float).copy()
        self._v0 = np.asarray(velocity, dtype=float).copy()
        self._gravity = np.array([0.0, 0.0, -G])
        self._time = 0.0

    def _truth(self) -> tuple[np.ndarray, np.ndarray]:
        position = self._p0 + self._v0 * self._time + 0.5 * self._gravity * self._time**2
        velocity = self._v0 + self._gravity * self._time
        return position, velocity

    def advance(self, dt: float) -> None:
        """推进解析时间。"""
        self._time += dt

    def get_ball_state(self) -> tuple[np.ndarray, np.ndarray]:
        """返回真值球状态 (pos, vel)。"""
        return self._truth()

    def get_ball_truth_state(self) -> tuple[np.ndarray, np.ndarray]:
        """真值入口（与 get_ball_state 等价）。"""
        return self._truth()

    def get_ball_pos(self) -> np.ndarray:
        """返回真值球位置。"""
        return self._truth()[0]

    def get_ball_vel(self) -> np.ndarray:
        """返回真值球速度。"""
        return self._truth()[1]


def _run_analytic_pipeline(
    ball_pos0: np.ndarray,
    ball_vel0: np.ndarray,
    n_steps: int,
    *,
    seed: int,
    pos_std: float,
    vel_std: float,
    estimator_pos_noise: float,
    estimator_vel_noise: float,
) -> dict[str, np.ndarray]:
    """解析抛物线真值 + 手工高斯观测 + 显式时间 KF 的 NumPy 管线（不加载 MuJoCo）。

    与原基点用例一致：高斯观测由单一 RNG 直接叠加到解析真值上（**无地面截断**，
    轨迹允许低于地面），该带噪观测既作为 raw 误差基准，又以 ``BallObservation``
    经门控送入显式时间 KF，因此 raw 与 filtered 是同一噪声实现。
    """
    env = _AnalyticBallEnv(ball_pos0, ball_vel0)
    gate = _filter_gate(
        estimator_pos_noise=estimator_pos_noise,
        estimator_vel_noise=estimator_vel_noise,
    )
    rng = np.random.default_rng(seed)

    true_pos = np.zeros((n_steps, 3))
    true_vel = np.zeros((n_steps, 3))
    raw_pos = np.zeros((n_steps, 3))
    raw_vel = np.zeros((n_steps, 3))
    filt_pos = np.zeros((n_steps, 3))
    filt_vel = np.zeros((n_steps, 3))

    for step in range(n_steps):
        now = step * DT
        truth_p, truth_v = env.get_ball_truth_state()
        noisy_p = truth_p + rng.normal(0.0, pos_std, 3)
        noisy_v = truth_v + rng.normal(0.0, vel_std, 3)
        gate.observe(
            BallObservation(
                sample_id=(0, step),
                observed_at=now,
                position=noisy_p,
                velocity=noisy_v,
                velocity_source="measured",
            )
        )
        # 配对前提：每个物理步一个样本且全部被接纳，否则 raw 与 KF 输入错位。
        assert gate.last_sample_id == (0, step)
        estimate = gate.estimate_at(now)
        assert estimate is not None
        true_pos[step] = truth_p
        true_vel[step] = truth_v
        raw_pos[step] = noisy_p
        raw_vel[step] = noisy_v
        filt_pos[step] = estimate.position
        filt_vel[step] = estimate.velocity
        env.advance(DT)

    return {
        "true_pos": true_pos,
        "true_vel": true_vel,
        "raw_pos": raw_pos,
        "raw_vel": raw_vel,
        "filt_pos": filt_pos,
        "filt_vel": filt_vel,
    }


class TestPipelineMuJoCo:
    """MuJoCo 真值 + 观测噪声 + KF 的端到端管线（原断言与阈值保留）。"""

    def test_flight_lo_noise(self) -> None:
        """低噪声飞行段：滤波显著降噪，且终点误差收敛。"""
        result = _run_mujoco_pipeline(
            ball_pos0=np.array([2.5, -4.0, 2.0]),
            ball_vel0=np.array([-1.5, 8.0, -2.0]),
            n_steps=200,
            seed=42,
            pos_std=0.03,
            vel_std=0.3,
            estimator_pos_noise=0.03,
            estimator_vel_noise=0.3,
        )
        filt_pos, filt_vel = result["filt_pos"], result["filt_vel"]
        true_pos, true_vel = result["true_pos"], result["true_vel"]
        raw_pos, raw_vel = result["raw_pos"], result["raw_vel"]

        assert np.all(np.isfinite(filt_pos)) and np.all(np.isfinite(filt_vel))
        raw_rmse_pos = _rmse(raw_pos, true_pos)
        filt_rmse_pos = _rmse(filt_pos, true_pos)
        raw_rmse_vel = _rmse(raw_vel, true_vel)
        filt_rmse_vel = _rmse(filt_vel, true_vel)
        assert filt_rmse_pos < raw_rmse_pos * 0.5
        assert filt_rmse_vel < raw_rmse_vel * 0.5
        final_error = np.linalg.norm(filt_pos[-1] - true_pos[-1])
        assert final_error < 0.10

    def test_bounce_mid_noise(self) -> None:
        """弹跳轨迹：滤波跟随弹跳，弹跳后速度方向由负转正。"""
        result = _run_mujoco_pipeline(
            ball_pos0=np.array([1.0, -3.0, 1.0]),
            ball_vel0=np.array([-0.3, 5.0, -1.5]),
            n_steps=400,
            seed=42,
            pos_std=0.05,
            vel_std=0.5,
            estimator_pos_noise=0.05,
            estimator_vel_noise=0.5,
        )
        filt_pos, filt_vel = result["filt_pos"], result["filt_vel"]
        true_pos, true_vel = result["true_pos"], result["true_vel"]
        raw_pos = result["raw_pos"]

        assert np.all(np.isfinite(filt_pos)) and np.all(np.isfinite(filt_vel))
        assert _rmse(filt_pos, true_pos) < _rmse(raw_pos, true_pos) * 0.5
        bounce_step = _find_bounce_step(true_vel)
        assert bounce_step is not None
        after = filt_vel[bounce_step: bounce_step + 20, 2]
        assert after.mean() > 0.0

    def test_flight_hi_noise(self) -> None:
        """高噪声：不出现数值发散，终点误差仍在允许范围内。"""
        result = _run_mujoco_pipeline(
            ball_pos0=np.array([2.5, -4.0, 2.0]),
            ball_vel0=np.array([-1.5, 8.0, -2.0]),
            n_steps=200,
            seed=42,
            pos_std=0.10,
            vel_std=1.0,
            estimator_pos_noise=0.10,
            estimator_vel_noise=1.0,
        )
        filt_pos, filt_vel = result["filt_pos"], result["filt_vel"]
        true_pos = result["true_pos"]

        assert np.all(np.isfinite(filt_pos)) and np.all(np.isfinite(filt_vel))
        assert not np.any(np.isnan(filt_pos)) and not np.any(np.isnan(filt_vel))
        final_error = np.linalg.norm(filt_pos[-1] - true_pos[-1])
        assert final_error < 0.30

    def test_flight_anisotropic(self) -> None:
        """分轴噪声：滤波仍显著减小三轴合并误差。"""
        result = _run_mujoco_pipeline(
            ball_pos0=np.array([2.5, -4.0, 2.0]),
            ball_vel0=np.array([-1.5, 8.0, -2.0]),
            n_steps=200,
            seed=42,
            pos_std_xyz=(0.02, 0.08, 0.02),
            vel_std_xyz=(0.3, 1.0, 0.3),
            estimator_pos_noise=0.04,
            estimator_vel_noise=0.5,
        )
        filt_pos, filt_vel = result["filt_pos"], result["filt_vel"]
        true_pos, true_vel = result["true_pos"], result["true_vel"]
        raw_pos, raw_vel = result["raw_pos"], result["raw_vel"]

        assert np.all(np.isfinite(filt_pos)) and np.all(np.isfinite(filt_vel))
        assert _rmse(filt_pos, true_pos) < _rmse(raw_pos, true_pos) * 0.5
        assert _rmse(filt_vel, true_vel) < _rmse(raw_vel, true_vel) * 0.5


class TestPipelineNumPy:
    """解析抛物线（不加载 MuJoCo）：纯 NumPy 端到端合同。"""

    def test_analytical_parabola_lo_noise(self) -> None:
        """原解析抛物线用例：低噪声下滤波显著降噪且终点误差收敛。

        输入/噪声/阈值与原基点用例一致：初始 ``vz=-2``（轨迹会低于地面，观测
        不做地面截断）、手工高斯观测、同一 RNG ``seed=42`` 同时供给 raw 对照与
        KF 输入。显式时间 KF 重放实测：终点位置误差 .004504 m、速度误差
        .036226 m/s、配对位置 RMSE 比 .167219，均通过原阈值。
        """
        result = _run_analytic_pipeline(
            ball_pos0=np.array([2.5, -4.0, 2.0]),
            ball_vel0=np.array([-1.5, 8.0, -2.0]),
            n_steps=200,
            seed=42,
            pos_std=0.03,
            vel_std=0.3,
            estimator_pos_noise=0.03,
            estimator_vel_noise=0.3,
        )
        filt_pos, filt_vel = result["filt_pos"], result["filt_vel"]
        true_pos, true_vel = result["true_pos"], result["true_vel"]
        raw_pos, raw_vel = result["raw_pos"], result["raw_vel"]

        final_error = np.linalg.norm(filt_pos[-1] - true_pos[-1])
        final_vel_error = np.linalg.norm(filt_vel[-1] - true_vel[-1])
        assert final_error < 0.05
        assert final_vel_error < 0.3
        assert _rmse(filt_pos, true_pos) < _rmse(raw_pos, true_pos) * 0.5
        # 速度降噪比原用例多断言一条（更严格的附加覆盖，非放宽）。
        assert _rmse(filt_vel, true_vel) < _rmse(raw_vel, true_vel) * 0.5


class TestPipelineSmoke:
    """冒烟：样本身份、输出形状与 reset 换代次。"""

    def test_pipeline_smoke_shapes(self) -> None:
        """10 步管线每步都有有限估计，样本号带代次。"""
        env = _AnalyticBallEnv(np.array([2.5, -4.0, 2.0]), np.array([-1.5, 8.0, -2.0]))
        gate = _filter_gate()
        perception = SimPerception(env, gate)
        for step in range(10):
            perception.observe(step, now=step * DT)
            estimate = perception.get_ball_estimate(step, state_at=step * DT)
            assert estimate is not None
            assert estimate.position.shape == (3,)
            assert estimate.velocity.shape == (3,)
            assert np.all(np.isfinite(estimate.position))
            assert estimate.sample_id == (0, step)
            env.advance(DT)

    def test_pipeline_reset_reinitializes(self) -> None:
        """reset 后旧后验失效、代次递增，之后 step=0 样本重新被接纳。"""
        env = _AnalyticBallEnv(np.array([2.5, -4.0, 2.0]), np.array([-1.5, 8.0, -2.0]))
        gate = _filter_gate()
        perception = SimPerception(env, gate)
        for trial in range(3):
            perception.reset()
            assert gate.estimate_at(0.0) is None
            for step in range(5):
                perception.observe(step, now=step * DT)
                estimate = perception.get_ball_estimate(step, state_at=step * DT)
                assert estimate is not None
                assert estimate.sample_id == (trial + 1, step)
                env.advance(DT)


class TestEnvPreprocessorResponsibility:
    """原环境 preprocessor/estimator_config 责任迁移到门控。"""

    def test_env_rejects_retired_injection_kwargs(self) -> None:
        """RM65Env 不再接受 estimator/estimator_config/preprocessor 注入。"""
        with pytest.raises(TypeError):
            RM65Env(MODEL_PATH, dt=DT, estimator_config={"pos_noise_std": 0.03})
        with pytest.raises(TypeError):
            RM65Env(MODEL_PATH, dt=DT, preprocessor=lambda pos, vel: (pos, vel))

    def test_env_has_no_observation_pipeline(self) -> None:
        """环境只读真值：不再有 observe()/缓存/估计器字段。"""
        env = RM65Env(MODEL_PATH, dt=DT)
        env.reset()
        assert not hasattr(env, "observe")
        assert not hasattr(env, "estimator_config")
        assert not hasattr(env, "_preprocessor")
        assert not hasattr(env, "_estimator")

    def test_observation_noise_is_gate_responsibility(self) -> None:
        """观测噪声由门控注入：无噪声门控在接纳时刻返回真值，有噪声则偏离。"""
        pos0 = np.array([2.5, -4.0, 2.0])
        vel0 = np.array([-1.5, 8.0, -2.0])
        clean_env = _AnalyticBallEnv(pos0, vel0)
        clean_perc = SimPerception(
            clean_env, BallObservationGate(OBS_FREQ, DT, kf=BallEstimator(dt=DT))
        )
        clean_perc.observe(0, now=0.0)
        clean_estimate = clean_perc.get_ball_estimate(0, state_at=0.0)
        assert clean_estimate is not None
        np.testing.assert_allclose(clean_estimate.position, pos0, atol=1e-12)
        np.testing.assert_allclose(clean_estimate.velocity, vel0, atol=1e-12)

        noisy_env = _AnalyticBallEnv(pos0, vel0)
        noisy_perc = SimPerception(
            noisy_env,
            _gate_and_filter(
                seed=7, pos_std=0.1, vel_std=1.0,
                estimator_pos_noise=0.1, estimator_vel_noise=1.0,
            ),
        )
        noisy_perc.observe(0, now=0.0)
        noisy_estimate = noisy_perc.get_ball_estimate(0, state_at=0.0)
        assert noisy_estimate is not None
        assert not np.allclose(noisy_estimate.position, pos0, atol=1e-6)


class TestEnvObserveContract:
    """原 env.observe/cache 语义迁移为门控显式时刻合同。"""

    def test_observe_accepts_on_frequency_boundary(self) -> None:
        """30Hz 门控：只有到期样本改变后验，查询始终只读。"""
        env = _AnalyticBallEnv(np.array([1.0, 2.0, 3.0]), np.array([0.5, -1.0, 0.0]))
        gate = BallObservationGate(30, DT)
        perception = SimPerception(env, gate)

        perception.observe(0, now=0.0)
        first = perception.get_ball_estimate(0, state_at=0.0)
        assert first is not None
        assert gate.last_observation_time == 0.0

        # 未到期样本被忽略。
        perception.observe(1, now=0.005)
        assert gate.last_observation_time == 0.0
        projected = perception.get_ball_estimate(1, state_at=0.005)
        assert projected is not None
        assert projected.source == "extrapolated"

        # 到期样本被接纳并推进后验。
        perception.observe(7, now=0.035)
        assert gate.last_observation_time == 0.035
        accepted = perception.get_ball_estimate(7, state_at=0.035)
        assert accepted is not None
        assert accepted.sample_id == (0, 7)

    def test_env_truth_not_cached_by_observation(self) -> None:
        """环境真值独立于门控后验：改真值不会改写已接纳的后验历史。"""
        env = _AnalyticBallEnv(np.array([1.0, 2.0, 3.0]), np.zeros(3))
        gate = BallObservationGate(OBS_FREQ, DT)
        perception = SimPerception(env, gate)
        perception.observe(0, now=0.0)
        accepted = perception.get_ball_estimate(0, state_at=0.0)
        assert accepted is not None
        np.testing.assert_allclose(accepted.position, [1.0, 2.0, 3.0])

        env._p0 = env._p0 + 10.0  # 改写真值
        followup = perception.get_ball_estimate(0, state_at=0.0)
        assert followup is not None
        np.testing.assert_allclose(followup.position, accepted.position)


class TestTruthApiContract:
    """RM65Env 真值 API 契约（旧 estimator_config 注入路径的替代断言）。"""

    def test_default_ball_state_is_truth(self) -> None:
        """默认球状态 (5, 0, 2)：get_ball_state 与真值读取一致。"""
        env = RM65Env(MODEL_PATH, dt=DT)
        env.reset()
        pos, vel = env.get_ball_state()
        np.testing.assert_allclose(pos, np.array([5.0, 0.0, 2.0]), atol=1e-9)
        np.testing.assert_allclose(vel, np.zeros(3), atol=1e-9)
        truth_pos, truth_vel = env.get_ball_truth_state()
        np.testing.assert_array_equal(pos, truth_pos)
        np.testing.assert_array_equal(vel, truth_vel)

    def test_get_ball_pos_vel_match_state(self) -> None:
        """get_ball_pos/get_ball_vel 是真值读取，与 get_ball_state 一致。"""
        env = RM65Env(MODEL_PATH, dt=DT)
        env.reset()
        env.set_ball_state(np.array([1.0, 2.0, 3.0]), np.array([0.5, -1.0, 0.0]))
        pos, vel = env.get_ball_state()
        np.testing.assert_array_equal(env.get_ball_pos(), pos)
        np.testing.assert_array_equal(env.get_ball_vel(), vel)

    def test_step_full_returns_same_tick_truth(self) -> None:
        """step_full 返回推进一帧后的同刻真值。"""
        env = RM65Env(MODEL_PATH, dt=DT)
        env.reset()
        env.set_ball_state(np.array([1.0, 2.0, 3.0]), np.array([0.5, -1.0, 0.0]))
        x_arm, ball_pos, ball_vel = env.step_full(np.zeros(env.NU))
        assert x_arm.shape == (env.NX,)
        np.testing.assert_array_equal(ball_pos, env.get_ball_pos())
        np.testing.assert_array_equal(ball_vel, env.get_ball_vel())


class TestEstimatorMeasurementNoiseSemantics:
    """原 make_estimator("off"/"lo") 断言的公开行为等价（不读私有 _R）。"""

    def test_zero_measurement_noise_passthrough(self) -> None:
        """测量噪声为 0：每次融合直接采用测量值（R=0 直通语义）。"""
        kf = BallEstimator(dt=DT)
        pos0 = np.array([5.0, 0.0, 2.0])
        vel0 = np.array([-1.0, 8.0, -2.0])
        fused_pos, fused_vel = kf.update(pos0, vel0, observed_at=0.0)
        np.testing.assert_allclose(fused_pos, pos0, atol=1e-12)
        np.testing.assert_allclose(fused_vel, vel0, atol=1e-12)

        pos1 = np.array([5.5, 0.4, 1.9])
        vel1 = np.array([-1.0, 8.0, -3.0])
        fused_pos, fused_vel = kf.update(pos1, vel1, observed_at=DT)
        np.testing.assert_allclose(fused_pos, pos1, atol=1e-12)
        np.testing.assert_allclose(fused_vel, vel1, atol=1e-12)

    def test_nonzero_measurement_noise_is_smoothed(self) -> None:
        """测量噪声非 0：融合结果不等于最新测量值（发生平滑）。"""
        kf = BallEstimator(dt=DT, pos_noise_std=0.05, vel_noise_std=0.5)
        pos0 = np.array([5.0, 0.0, 2.0])
        vel0 = np.array([-1.0, 8.0, -2.0])
        kf.update(pos0, vel0, observed_at=0.0)
        pos1 = np.array([5.5, 0.4, 1.9])
        vel1 = np.array([-1.0, 8.0, -3.0])
        fused_pos, fused_vel = kf.update(pos1, vel1, observed_at=DT)
        assert not np.allclose(fused_pos, pos1, atol=1e-9)
        assert not np.allclose(fused_vel, vel1, atol=1e-9)
