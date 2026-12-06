"""6-DOF 网球状态卡尔曼滤波器（显式物理时间）。

设计要点：
  - 零外部依赖（仅 numpy），不访问墙钟、不访问 MuJoCo 或环境；
  - ``update()`` 显式接收观测物理时刻，是唯一的持久校正入口；
  - ``estimate_at()`` 是只读投影，不改变后验、不消耗随机数、不推进物理；
  - 过程噪声按固定参考格点累积：``Q0`` 只在 ``origin + k*dt`` 注入，区间
    为 ``(t0, t1]``，每次注入按 ``F(t1 - τ_k) Q0 F(t1 - τ_k)^T`` 传播。
    这是对原离散过程噪声模型的显式时间延拓，不是连续白噪声模型。
"""

import numpy as np
from numpy.typing import NDArray


class BallEstimator:
    """6-DOF 网球状态卡尔曼滤波器（显式时间）。

    状态向量:  [x, y, z, vx, vy, vz]
    观测向量:  [x, y, z, vx, vy, vz]（直接观测全状态）
    过程模型:  匀速 + 重力加速度（线性）
    弹跳处理:  检测 vz 由负转正 → slam 状态 → 重置 Z-vel 协方差

    参考格点约定：构造参数 ``dt`` 为原配置的参考观测间隔 ``Δ0``。首次完整
    观测初始化时固定 ``origin``，此后 ``Q0`` 只在 ``origin + k*Δ0`` 注入；
    校正与查询都不移动 ``origin``，因此同一轨迹上的过程噪声与查询次数无关。
    """

    def __init__(
        self,
        dt: float,
        pos_noise_std: float = 0.0,
        vel_noise_std: float = 0.0,
        pos_noise_xyz: tuple[float, float, float] | None = None,
        vel_noise_xyz: tuple[float, float, float] | None = None,
        process_noise_pos: float = 0.001,
        process_noise_vel: float = 0.01,
        bounce_restitution: float = 0.75,
        g: float = 9.80665,
    ) -> None:
        """初始化 6D 卡尔曼滤波器。

        Args:
            dt: 参考观测间隔 ``Δ0``（s），必须为正；同时作为过程噪声注入格距。
            pos_noise_std: 位置观测噪声标准差 (m)，标量模式。
            vel_noise_std: 速度观测噪声标准差 (m/s)，标量模式。
            pos_noise_xyz: per-axis 位置噪声 (σx, σy, σz)，优先于标量。
            vel_noise_xyz: per-axis 速度噪声 (σx, σy, σz)，优先于标量。
            process_noise_pos: 每个参考区间的位置过程噪声标准差 (m)。
            process_noise_vel: 每个参考区间的速度过程噪声标准差 (m/s)。
            bounce_restitution: 弹跳恢复系数。
            g: 重力加速度 (m/s²)，向下为正。
        """
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0.0:
            raise ValueError(f"参考观测间隔 dt 必须为正有限值，实际 {dt!r}")

        self._dt = dt_value
        self._g = float(g)
        self._bounce_restitution = float(bounce_restitution)

        self._initialized = False
        # 固定参考格点原点（首次完整估计的物理时刻），校正/查询不移动。
        self._origin_time: float | None = None
        # 持久后验所在物理时刻（最后一次已融合观测的时刻）。
        self._time: float | None = None

        self._n = 6
        self._I = np.eye(self._n)

        self._R = self._build_R(pos_noise_std, vel_noise_std,
                                pos_noise_xyz, vel_noise_xyz)
        self._Q0 = self._build_Q0(process_noise_pos, process_noise_vel)
        # 每个参考区间的过程噪声标准差平方（供格点区间解析累积使用）。
        self._q_pos = float(process_noise_pos) ** 2
        self._q_vel = float(process_noise_vel) ** 2
        self._H = np.eye(self._n)

        self._x = np.zeros(self._n)
        self._P = np.eye(self._n) * 100.0

    @property
    def initialized(self) -> bool:
        """滤波器是否已接收过至少一次完整观测。"""
        return self._initialized

    @property
    def origin_time(self) -> float | None:
        """固定参考格点原点的物理时刻（未初始化时为 None）。"""
        return self._origin_time

    @property
    def last_observation_time(self) -> float | None:
        """最后已融合观测的物理时刻（后验所在时刻；未初始化时为 None）。"""
        return self._time

    @property
    def state(self) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """滤波后的球状态 (pos, vel)。"""
        return self._x[:3].copy(), self._x[3:].copy()

    @property
    def covariance(self) -> NDArray[np.floating]:
        """状态协方差矩阵 P。"""
        return self._P.copy()

    def _build_R(
        self, pos_std: float, vel_std: float,
        pos_xyz: tuple | None, vel_xyz: tuple | None,
    ) -> NDArray[np.floating]:
        """构造观测噪声协方差矩阵 R（per-axis 优先）。"""
        R = np.zeros((self._n, self._n))
        if pos_xyz is not None:
            R[0, 0], R[1, 1], R[2, 2] = pos_xyz[0]**2, pos_xyz[1]**2, pos_xyz[2]**2
        else:
            R[0, 0] = R[1, 1] = R[2, 2] = pos_std ** 2
        if vel_xyz is not None:
            R[3, 3], R[4, 4], R[5, 5] = vel_xyz[0]**2, vel_xyz[1]**2, vel_xyz[2]**2
        else:
            R[3, 3] = R[4, 4] = R[5, 5] = vel_std ** 2
        return R

    def _build_Q0(
        self, pos_std: float, vel_std: float,
    ) -> NDArray[np.floating]:
        """构造单个参考区间的过程噪声协方差 Q0（无交叉项）。"""
        Q = np.zeros((self._n, self._n))
        Q[0, 0] = Q[1, 1] = Q[2, 2] = pos_std ** 2
        Q[3, 3] = Q[4, 4] = Q[5, 5] = vel_std ** 2
        return Q

    @staticmethod
    def _transition(dt: float) -> NDArray[np.float64]:
        """构造匀速模型状态转移矩阵 F(dt)。"""
        I3 = np.eye(3)
        Z3 = np.zeros((3, 3))
        return np.asarray(np.block([[I3, dt * I3], [Z3, I3]]), dtype=np.float64)

    def _gravity_offset(self, dt: float) -> NDArray[np.float64]:
        """构造重力输入项 Bu_g：z 方向 -0.5g·dt²，vz 方向 -g·dt。"""
        Bu_g = np.zeros(self._n, dtype=np.float64)
        Bu_g[2] = -0.5 * self._g * dt * dt
        Bu_g[5] = -self._g * dt
        return Bu_g

    def _grid_indices(self, t0: float, t1: float) -> tuple[int, int] | None:
        """求区间 ``(t0, t1]`` 覆盖的参考格点下标范围 ``[k_lo, k_hi]``。

        格点时刻为 ``origin + k*Δ0``，只统计严格大于 ``t0`` 且小于等于
        ``t1`` 的格点；无格点时返回 None。用整数下标 + 浮点比较消除
        ``floor`` 在端点附近的舍入歧义。
        """
        origin = self._origin_time
        if origin is None or t1 <= t0:
            return None
        dt0 = self._dt
        k_hi = int(np.floor((t1 - origin) / dt0))
        while origin + k_hi * dt0 > t1:
            k_hi -= 1
        while origin + (k_hi + 1) * dt0 <= t1:
            k_hi += 1
        k_lo = int(np.floor((t0 - origin) / dt0))
        while origin + k_lo * dt0 > t0:
            k_lo -= 1
        while origin + (k_lo + 1) * dt0 <= t0:
            k_lo += 1
        k_lo += 1
        if k_lo > k_hi:
            return None
        return k_lo, k_hi

    def _grid_noise(self, t0: float, t1: float) -> NDArray[np.float64]:
        """参考格点过程噪声累积 Q(t0, t1) = Σ_{t0<τ_k<=t1} F(t1-τ_k)Q0F(t1-τ_k)^T。

        采用解析和式（格点数量由整数下标闭式求和），避免按步循环：
        Σ d_k = n·(t1-origin) - Δ0·Σk，Σ d_k² 同理展开。
        """
        Q = np.zeros((self._n, self._n), dtype=np.float64)
        origin = self._origin_time
        if origin is None:
            return Q
        span = self._grid_indices(t0, t1)
        if span is None:
            return Q
        k_lo, k_hi = span
        n = float(k_hi - k_lo + 1)
        sum_k = n * (k_lo + k_hi) / 2.0
        sum_k2 = (
            k_hi * (k_hi + 1) * (2 * k_hi + 1)
            - (k_lo - 1) * k_lo * (2 * k_lo - 1)
        ) / 6.0
        delta = t1 - origin
        dt0 = self._dt
        sum_d = n * delta - dt0 * sum_k
        sum_d2 = n * delta ** 2 - 2.0 * delta * dt0 * sum_k + dt0 ** 2 * sum_k2

        q_pos = n * self._q_pos + sum_d2 * self._q_vel
        q_cross = sum_d * self._q_vel
        q_vel = n * self._q_vel
        for axis in range(3):
            Q[axis, axis] = q_pos
            Q[axis, axis + 3] = q_cross
            Q[axis + 3, axis] = q_cross
            Q[axis + 3, axis + 3] = q_vel
        return Q

    def _predict_to(self, t1: float) -> None:
        """把持久后验从当前时刻推进到 ``t1``（含格点过程噪声注入）。"""
        t0 = self._time
        if t0 is None:
            raise RuntimeError("估计器未初始化，不能推进后验")
        dt = t1 - t0
        F = self._transition(dt)
        self._x = F @ self._x + self._gravity_offset(dt)
        self._P = F @ self._P @ F.T + self._grid_noise(t0, t1)

    def _initialize(
        self, z: NDArray[np.floating], observed_at: float,
    ) -> None:
        """用首个完整观测初始化后验，并固定参考格点原点。"""
        self._x = np.array(z, dtype=np.float64, copy=True)
        self._P = np.eye(self._n, dtype=np.float64) * 100.0
        self._initialized = True
        self._origin_time = float(observed_at)
        self._time = float(observed_at)

    @staticmethod
    def _validate_observation(
        z_pos: NDArray[np.floating], z_vel: NDArray[np.floating],
    ) -> NDArray[np.float64]:
        """校验并拼接观测：位置与速度各为 3 维有限值。"""
        pos = np.asarray(z_pos, dtype=np.float64)
        vel = np.asarray(z_vel, dtype=np.float64)
        if pos.shape != (3,) or vel.shape != (3,):
            raise ValueError(
                f"观测维度必须为 (3,)，实际 {pos.shape} 与 {vel.shape}"
            )
        z = np.hstack([pos, vel])
        if not np.all(np.isfinite(z)):
            raise ValueError("观测包含非有限值（NaN/Inf）")
        return np.asarray(z, dtype=np.float64)

    def update(
        self,
        z_pos: NDArray[np.floating],
        z_vel: NDArray[np.floating],
        *,
        observed_at: float,
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """用带显式物理时刻的新观测更新持久后验。

        观测的物理时刻由调用方（仿真/真机适配边界）给出，滤波器本身不读取
        任何墙钟。若观测时刻早于等于当前后验时刻，视为重复/乱序样本：
        不改写后验、不做二次融合，直接返回当前后验投影。

        Args:
            z_pos: 观测球位置 (3,)。
            z_vel: 观测球速度 (3,)。
            observed_at: 观测的物理时刻（s），必须有限。

        Returns:
            (filtered_pos, filtered_vel) 融合后的球位置和速度。
        """
        t = float(observed_at)
        if not np.isfinite(t):
            raise ValueError(f"observed_at 必须为有限值，实际 {observed_at!r}")
        z = self._validate_observation(z_pos, z_vel)

        if not self._initialized:
            self._initialize(z, t)
            return self._x[:3].copy(), self._x[3:].copy()

        # R1-09：时间防护先于零 R 直通——重复/乱序样本一律不改写持久
        # 后验及其时刻，零测量噪声也不能让后验时间倒退。
        last = self._time
        assert last is not None  # 已初始化后后验时刻必然存在
        if t <= last:
            # 重复或乱序样本：不二次融合，也不回滚后验。
            return self._x[:3].copy(), self._x[3:].copy()

        # R=0 直通透传：观测无噪时不运行预测/校正循环。
        if np.allclose(self._R, 0.0):
            self._x = z.copy()
            self._time = t
            return self._x[:3].copy(), self._x[3:].copy()

        self._predict_to(t)

        # 弹跳检测：预测 vz 为负且观测 vz 为正 → 弹跳发生
        pred_vz = self._x[5]
        obs_vz = z[5]
        if pred_vz < -1.0 and obs_vz > 1.0:
            self._x[2] = max(z[2], 0.02)
            self._x[5] = -pred_vz * self._bounce_restitution
            self._P[5, :] = 0.0
            self._P[:, 5] = 0.0
            self._P[5, 5] = 100.0

        # K = P·H'·(H·P·H' + R)⁻¹；H = I
        P_HT = self._P @ self._H.T
        S = self._H @ P_HT + self._R
        K = P_HT @ np.linalg.inv(S)

        innovation = z - self._H @ self._x
        self._x = self._x + K @ innovation
        self._P = (self._I - K @ self._H) @ self._P
        self._time = t

        return self._x[:3].copy(), self._x[3:].copy()

    def estimate_at(
        self, state_at: float,
    ) -> tuple[
        NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]
    ] | None:
        """只读投影：给出 ``state_at`` 时刻的状态与协方差估计。

        本方法不改变持久后验、不消耗随机数、不推进物理。未初始化时返回
        None（调用方应表达“尚无当前估计”而不是凭旧缓存冒充观测）。

        Args:
            state_at: 目标物理时刻（s），不得早于最后融合观测时刻。

        Returns:
            ``(position, velocity, covariance)`` 或 None。
        """
        if not self._initialized:
            return None
        t = float(state_at)
        if not np.isfinite(t):
            raise ValueError(f"state_at 必须为有限值，实际 {state_at!r}")
        last = self._time
        assert last is not None  # 已初始化后后验时刻必然存在
        dt = t - last
        if dt < 0.0:
            raise ValueError(
                f"state_at={t!r} 早于最后融合观测时刻 {last!r}，"
                "查询不反演后验"
            )
        if dt == 0.0:
            return self._x[:3].copy(), self._x[3:].copy(), self._P.copy()

        F = self._transition(dt)
        x_pred = F @ self._x + self._gravity_offset(dt)
        P_pred = F @ self._P @ F.T + self._grid_noise(last, t)
        return x_pred[:3].copy(), x_pred[3:].copy(), P_pred

    def update_noise_params(
        self,
        pos_noise_std: float | None = None,
        vel_noise_std: float | None = None,
        pos_noise_xyz: tuple[float, float, float] | None = None,
        vel_noise_xyz: tuple[float, float, float] | None = None,
    ) -> None:
        """动态更新观测噪声协方差矩阵 R。

        Args:
            pos_noise_std: 新的位置标量噪声 std，None 表示不修改。
            vel_noise_std: 新的速度标量噪声 std，None 表示不修改。
            pos_noise_xyz: 新的 per-axis 位置噪声，None 表示保持当前值。
            vel_noise_xyz: 新的 per-axis 速度噪声，None 表示保持当前值。
        """
        if pos_noise_xyz is not None:
            self._R[0, 0] = pos_noise_xyz[0] ** 2
            self._R[1, 1] = pos_noise_xyz[1] ** 2
            self._R[2, 2] = pos_noise_xyz[2] ** 2
        elif pos_noise_std is not None:
            self._R[0, 0] = self._R[1, 1] = self._R[2, 2] = pos_noise_std ** 2
        if vel_noise_xyz is not None:
            self._R[3, 3] = vel_noise_xyz[0] ** 2
            self._R[4, 4] = vel_noise_xyz[1] ** 2
            self._R[5, 5] = vel_noise_xyz[2] ** 2
        elif vel_noise_std is not None:
            self._R[3, 3] = self._R[4, 4] = self._R[5, 5] = vel_noise_std ** 2

    def reset(self) -> None:
        """完全重置滤波器（用于新的发球/回合）。"""
        self._initialized = False
        self._origin_time = None
        self._time = None
        self._x = np.zeros(self._n)
        self._P = np.eye(self._n) * 100.0
