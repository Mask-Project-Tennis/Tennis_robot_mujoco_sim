"""观测门控：样本接纳一次、查询只读。

门控是球观测进入估计链的唯一入口：

- :meth:`BallObservationGate.observe` 在采样边界被调用，按参考观测周期决定
  是否接纳一个新样本；接纳时最多加一次观测噪声、按样本时刻最多做一次持久
  融合。重复样本、乱序/过期样本、旧代样本与未到截止的样本都不会消耗噪声或
  二次融合。
- :meth:`BallObservationGate.estimate_at` 是纯查询：把最后融合后验只读投影到
  目标物理时刻，不改变后验、不消耗随机数、不推进物理。

采样调度沿参考格点推进（``period = obs_interval * physics_dt``，其中
``obs_interval = round(1 / (obs_freq * physics_dt))``）：首个样本在观测到达时
接纳并把下一截止设为「首个观测时刻 + period」，此后只接纳到达既定截止的样本，
接纳后把截止推进到「严格大于本次实际观测时刻的最小参考格点」。跳过的截止不回
放不存在的样本；已接纳样本记录实际观测时刻，不用目标截止冒充实际时刻。

``reset`` 是唯一的代次边界：reset 换代后，旧代样本在 :meth:`observe` 的去重边界
被拒绝，不消耗噪声、不改变差分基准与持久后验。

无 KF 时门控退化为「最近一次观测 + 抛物线外推」，速度可由位置差分得到；
有 KF 时由 :class:`~src.perception.ball_estimator.BallEstimator` 负责持久后验。
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

from src.perception.ball_estimator import BallEstimator
from src.perception.types import (
    BallEstimate,
    BallObservation,
    validate_ball_observation,
)
from src.utils.noise import add_observation_noise

_G = 9.80665

# 观测间隔判定的时间容差（秒）：浮点累加的物理时刻可能比名义间隔小 1 ulp 量级。
_TIME_EPS = 1e-12

# 参考格点索引的相对容差：实际到达时刻可能比名义格点小 1 ulp 量级，
# 取整到格点索引时加该相对容差，避免把「恰好到期」误判成上一格。
_GRID_REL_EPS = 1e-9


class BallObservationGate:
    """观测频率门控（一次接纳 + 纯查询）。

    采样边界每次物理步调用 :meth:`observe`；规划/执行侧在任意目标时刻调用
    :meth:`estimate_at`。查询次数不会改变后验、噪声消耗或下次接纳的基准。

    Args:
        obs_freq: 观测频率（Hz）。``<= 0`` 表示关闭频率门控（每次 ``observe``
            都算观测，供调用方自行控制采样节奏）。
        physics_dt: 物理积分步长（s），只用于无 KF 时的抛物线外推与兼容校验。
        noise_pos: 位置观测噪声标准差（m），0 表示不加噪。
        noise_vel: 速度观测噪声标准差（m/s），0 表示不加噪。
        pos_std_xyz: 三轴位置噪声，优先于 ``noise_pos``。
        vel_std_xyz: 三轴速度噪声，优先于 ``noise_vel``。
        kf: 可选卡尔曼滤波器；``None`` 时使用最近观测 + 抛物线外推。
        rng: 随机数生成器（噪声注入唯一消费者）。
        measured_pos_std: 真实位置测量标准差（m），只用于推导差分速度 R 的
            动态规则（``σ_v = σ_p·√2/Δt_obs``）与 R 位置分量；**不注入任何人工
            噪声**。``None`` 表示未提供。
        measured_pos_std_xyz: 三轴真实位置测量标准差，优先于
            ``measured_pos_std``。

    噪声语义区分：

    - ``noise_pos``/``noise_vel``/``pos_std_xyz``/``vel_std_xyz`` 是**仿真注入
      的人工观测噪声**，只在样本被接纳时通过 ``add_observation_noise`` 消费
      ``rng`` 加一次。
    - ``measured_pos_std``/``measured_pos_std_xyz`` 是**真实测量的不确定度**，
      只写入 KF 的观测噪声矩阵 R（位置分量 σ_p²、差分速度分量
      ``(σ_p·√2/Δt_obs)²``），不改变观测值、不消费 ``rng``。
    """

    def __init__(
        self,
        obs_freq: float,
        physics_dt: float,
        noise_pos: float = 0.0,
        noise_vel: float = 0.0,
        pos_std_xyz: tuple[float, float, float] | None = None,
        vel_std_xyz: tuple[float, float, float] | None = None,
        kf: BallEstimator | None = None,
        rng: np.random.Generator | None = None,
        measured_pos_std: float | None = None,
        measured_pos_std_xyz: tuple[float, float, float] | None = None,
    ) -> None:
        """初始化观测门控。

        Args:
            obs_freq: 观测频率（Hz）。
            physics_dt: 物理积分步长（s）。
            noise_pos: 位置观测噪声标准差（m）。
            noise_vel: 速度观测噪声标准差（m/s）。
            pos_std_xyz: 三轴位置噪声，优先于 ``noise_pos``。
            vel_std_xyz: 三轴速度噪声，优先于 ``noise_vel``。
            kf: 可选卡尔曼滤波器。
            rng: 随机数生成器。
            measured_pos_std: 真实位置测量标准差（m），只用于 R 动态规则。
            measured_pos_std_xyz: 三轴真实位置测量标准差，优先于标量版本。

        Raises:
            ValueError: ``physics_dt`` 非正、``obs_freq``/测量标准差含非法值。
        """
        physics_dt_value = float(physics_dt)
        if not np.isfinite(physics_dt_value) or physics_dt_value <= 0.0:
            raise ValueError(f"physics_dt 必须为正有限值，实际 {physics_dt!r}")
        obs_freq_value = float(obs_freq)
        if not np.isfinite(obs_freq_value) or obs_freq_value < 0.0:
            raise ValueError(f"obs_freq 必须为非负有限值，实际 {obs_freq!r}")

        measured_scalar: float | None = (
            None if measured_pos_std is None else float(measured_pos_std)
        )
        if measured_scalar is not None and (
            not np.isfinite(measured_scalar) or measured_scalar < 0.0
        ):
            raise ValueError(
                "measured_pos_std 必须为非负有限值，"
                f"实际 {measured_pos_std!r}"
            )
        measured_xyz: tuple[float, float, float] | None
        if measured_pos_std_xyz is None:
            measured_xyz = None
        else:
            try:
                measured_values = tuple(
                    float(value) for value in measured_pos_std_xyz
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "measured_pos_std_xyz 必须为三元素数值元组，"
                    f"实际 {measured_pos_std_xyz!r}"
                ) from exc
            if len(measured_values) != 3:
                raise ValueError(
                    "measured_pos_std_xyz 必须为三元素数值元组，"
                    f"实际 {measured_pos_std_xyz!r}"
                )
            measured_xyz = (
                measured_values[0],
                measured_values[1],
                measured_values[2],
            )
            measured_axis = np.asarray(measured_xyz, dtype=float)
            if not np.all(np.isfinite(measured_axis)) or np.any(
                measured_axis < 0.0
            ):
                raise ValueError(
                    "measured_pos_std_xyz 各轴必须为非负有限值，"
                    f"实际 {measured_pos_std_xyz!r}"
                )

        self.obs_freq = obs_freq_value
        self.physics_dt = physics_dt_value
        self.obs_interval = (
            max(1, round(1.0 / (obs_freq_value * physics_dt_value)))
            if obs_freq_value > 0.0
            else 1
        )
        self.noise_pos = float(noise_pos)
        self.noise_vel = float(noise_vel)
        self.pos_std_xyz = pos_std_xyz
        self.vel_std_xyz = vel_std_xyz
        self.kf = kf
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.measured_pos_std = measured_scalar
        self.measured_pos_std_xyz = measured_xyz

        # 参考观测周期（s）：沿该周期的参考格点推进采样截止。
        self._reference_period = self.obs_interval * physics_dt_value

        # 代次边界：reset 是唯一换代点。_generation_floor 是本代次可接受的最低
        # 样本代次；_current_generation 是本代次已接纳样本的代次。
        self._generation_floor = 0
        self._current_generation: int | None = None

        # 采样截止调度：_grid_origin 为首个接纳样本的观测时刻，
        # _next_due 为下一个允许接纳的参考格点截止。
        self._grid_origin: float | None = None
        self._next_due: float | None = None

        # 接纳基准：最后被接纳样本的身份/时刻/位置/速度。
        self._last_sample_id: tuple[int, int] | None = None
        self._last_obs_time: float | None = None
        self._last_obs_pos: NDArray[np.floating] | None = None
        self._last_obs_vel: NDArray[np.floating] | None = None
        # 位置差分的上一帧基准；乱序/重复样本不得覆盖它。
        self._baseline_pos: NDArray[np.floating] | None = None
        self._baseline_time: float | None = None
        # 不可用原因（只读诊断，不参与控制）。
        self._unavailable_reason: str | None = "no_observation"

    @property
    def last_observation_time(self) -> float | None:
        """返回最后一次被接纳样本的观测时刻；未曾接纳时返回 ``None``。"""
        return self._last_obs_time

    @property
    def last_sample_id(self) -> tuple[int, int] | None:
        """返回最后一次被接纳样本的身份；未曾接纳时返回 ``None``。"""
        return self._last_sample_id

    @property
    def unavailable_reason(self) -> str | None:
        """返回当前不可用原因；有可用后验时返回 ``None``。"""
        return self._unavailable_reason

    def _observation_due(self, observed_at: float) -> bool:
        """判断样本时刻是否已到达参考格点的既定采样截止。

        调度沿 ``period = obs_interval * physics_dt`` 的参考格点推进，而不是以
        「距上次实际采样已满一个观测周期」判断；这样门控时刻与原配置周期一致，
        不会随实际采样时刻累计漂移。

        Args:
            observed_at: 样本物理时刻（s）。

        Returns:
            无后验时（首个样本）总为 ``True``；``obs_freq <= 0``（关闭频率门控）
            时总为 ``True``；否则仅当样本时刻到达既定截止时为 ``True``。
        """
        if self._grid_origin is None or self._next_due is None:
            return True
        if self.obs_freq <= 0.0:
            return True
        return observed_at >= self._next_due - _TIME_EPS

    def _advance_schedule(self, observed_at: float) -> None:
        """接纳样本后把下一次接纳截止推进到参考格点。

        首个样本定义参考格点原点，下一截止为「首个观测时刻 + period」；此后
        下一截止取「严格大于本次实际观测时刻的最小参考格点」：跳过的截止不回
        放不存在的样本，也不以目标截止冒充实际采样时刻。``obs_freq <= 0`` 不做
        频率门控，不维护截止。

        Args:
            observed_at: 本次被接纳样本的实际观测时刻（s）。
        """
        if self.obs_freq <= 0.0:
            return
        period = self._reference_period
        if self._grid_origin is None:
            self._grid_origin = observed_at
            self._next_due = observed_at + period
            return
        ratio = (observed_at - self._grid_origin) / period
        next_index = int(np.floor(ratio + _GRID_REL_EPS)) + 1
        self._next_due = self._grid_origin + next_index * period

    def _measured_position_std_xyz(
        self,
    ) -> tuple[float, float, float] | None:
        """返回配置的真实位置测量标准差（分轴优先）；未配置时返回 ``None``。"""
        if self.measured_pos_std_xyz is not None:
            return self.measured_pos_std_xyz
        if self.measured_pos_std is not None:
            value = float(self.measured_pos_std)
            return (value, value, value)
        return None

    def _apply_measured_position_noise(self) -> None:
        """把真实测量位置标准差写入 KF 的 R 位置分量（不注入人工噪声）。

        每接纳一个样本刷新一次：``measured_pos_std``/``measured_pos_std_xyz``
        表达真实测量的不确定度，与仿真注入噪声（``noise_pos``）相互独立；
        未配置时保持既有 R 位置分量不变。
        """
        if self.kf is None:
            return
        measured_xyz = self._measured_position_std_xyz()
        if measured_xyz is None:
            return
        self.kf.update_noise_params(pos_noise_xyz=measured_xyz)

    def _difference_velocity(
        self, position: NDArray[np.floating], observed_at: float
    ) -> NDArray[np.floating] | None:
        """用位置差分补全速度并刷新动态观测噪声。

        动态 R 的速度分量规则为 ``σ_v = σ_p·√2/Δt_obs``。优先级：
        配置了真实测量标准差时以它为统一来源（真机路径不注入人工噪声）；否则
        沿用原有仿真注入噪声的 ``pos_std_xyz``/``noise_pos`` 标量/分轴规则。

        标量 ``measured_pos_std`` 仅在 ``> 0`` 时更新速度 R：``σ_p == 0`` 表示
        位置测量无不确定度，不是「差分速度 R = 0」，因此保持估计器构造时的
        速度 R 不变（与旧 ``ball_perceiver`` 标量规则一致）。分轴
        ``measured_pos_std_xyz``/``pos_std_xyz`` 维持原语义：即使某轴为 0 也按
        逐轴公式整组更新。

        Args:
            position: 当前位置观测 ``(3,)``。
            observed_at: 当前样本物理时刻（s）。

        Returns:
            差分速度 ``(3,)``；尚无上一帧基准时返回 ``None``（warming up）。
        """
        if self._baseline_pos is None or self._baseline_time is None:
            return None
        dt_obs = observed_at - self._baseline_time
        if not np.isfinite(dt_obs) or dt_obs <= 1e-6:
            return None
        velocity = (position - self._baseline_pos) / dt_obs
        measured_xyz = self.measured_pos_std_xyz
        velocity_xyz: tuple[float, float, float] | None = None
        velocity_scalar: float | None = None
        if measured_xyz is not None:
            velocity_xyz = tuple(
                float(sigma) * np.sqrt(2.0) / dt_obs for sigma in measured_xyz
            )
        elif self.measured_pos_std is not None and self.measured_pos_std > 0.0:
            # 标量 σp>0 才更新速度 R；σp==0 时保留估计器构造时的速度 R。
            velocity_scalar = float(self.measured_pos_std) * np.sqrt(2.0) / dt_obs
        elif self.pos_std_xyz is not None:
            velocity_xyz = tuple(
                float(sigma) * np.sqrt(2.0) / dt_obs for sigma in self.pos_std_xyz
            )
        elif self.noise_pos > 0.0:
            velocity_scalar = float(self.noise_pos) * np.sqrt(2.0) / dt_obs
        if self.kf is not None and velocity_xyz is not None:
            self.kf.update_noise_params(vel_noise_xyz=velocity_xyz)
        elif self.kf is not None and velocity_scalar is not None:
            self.kf.update_noise_params(vel_noise_std=velocity_scalar)
        return velocity

    def observe(self, observation: BallObservation) -> None:
        """接纳一个观测样本（旧代/重复/乱序/未到截止的样本会被忽略）。

        只有真正被接纳的样本才会加一次观测噪声并做一次持久融合；被拒绝的样本
        不消耗随机数，也不改变差分基准、采样截止或持久后验。

        Args:
            observation: 观测样本；样本时刻必须属于门控初始化时声明的时域。

        Raises:
            ValueError: 样本维度/有限值/速度来源标记非法。
        """
        validate_ball_observation(observation)
        sample_id = observation.sample_id
        observed_at = float(observation.observed_at)

        # 0) 代次边界：reset 是唯一换代点，旧代/跨代样本在去重边界拒绝。
        generation = int(sample_id[0])
        if generation < self._generation_floor or (
            self._current_generation is not None
            and generation != self._current_generation
        ):
            self._unavailable_reason = "stale_generation_observation"
            return

        # 1) 重复样本：身份不变，直接忽略（不消耗噪声、不二次融合）。
        if self._last_sample_id is not None and sample_id == self._last_sample_id:
            return
        # 2) 乱序/过期样本：早于最后已接纳观测，保留后验与差分基准。
        if self._last_obs_time is not None and observed_at <= self._last_obs_time:
            self._unavailable_reason = "out_of_order_observation"
            return
        # 3) 未到参考格点截止的新样本：不接纳，也不推动任何基准。
        if not self._observation_due(observed_at):
            return

        position = np.array(observation.position, dtype=float, copy=True)
        velocity = (
            None
            if observation.velocity is None
            else np.array(observation.velocity, dtype=float, copy=True)
        )

        # 真实测量不确定度进入 R 位置分量（不注入人工噪声）；每接纳样本刷新。
        self._apply_measured_position_noise()

        # 位置-only 样本：用上一帧基准做差分；首帧位置样本保持 warming up。
        if velocity is None:
            velocity = self._difference_velocity(position, observed_at)
            if velocity is None:
                self._current_generation = generation
                self._advance_schedule(observed_at)
                self._baseline_pos = position
                self._baseline_time = observed_at
                self._last_sample_id = sample_id
                self._last_obs_time = observed_at
                self._unavailable_reason = "velocity_warming_up"
                return

        # 只有被接纳的样本才注入观测噪声（唯一随机数消费者）。
        if (
            self.noise_pos > 0.0
            or self.noise_vel > 0.0
            or self.pos_std_xyz is not None
            or self.vel_std_xyz is not None
        ):
            position, velocity = add_observation_noise(
                position,
                velocity,
                self.rng,
                pos_std=self.noise_pos,
                vel_std=self.noise_vel,
                pos_std_xyz=self.pos_std_xyz,
                vel_std_xyz=self.vel_std_xyz,
            )

        if self.kf is not None:
            position, velocity = self.kf.update(
                position, velocity, observed_at=observed_at
            )

        self._current_generation = generation
        self._advance_schedule(observed_at)
        self._last_sample_id = sample_id
        self._last_obs_time = observed_at
        self._last_obs_pos = np.array(position, dtype=float, copy=True)
        self._last_obs_vel = np.array(velocity, dtype=float, copy=True)
        self._baseline_pos = np.array(observation.position, dtype=float, copy=True)
        self._baseline_time = observed_at
        self._unavailable_reason = None

    def _parabolic_project(
        self, state_at: float
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """从最近观测做抛物线投影（无 KF 分支）。

        Args:
            state_at: 目标物理时刻（s）。

        Returns:
            (位置(3,), 速度(3,)) 投影结果。
        """
        assert self._last_obs_pos is not None and self._last_obs_vel is not None
        assert self._last_obs_time is not None
        dt_total = float(state_at) - self._last_obs_time
        position = self._last_obs_pos + self._last_obs_vel * dt_total
        position = position.copy()
        position[2] += 0.5 * (-_G) * dt_total**2
        velocity = self._last_obs_vel.copy()
        velocity[2] += (-_G) * dt_total
        return position, velocity

    def estimate_at(self, state_at: float) -> BallEstimate | None:
        """只读查询目标物理时刻的球估计。

        Args:
            state_at: 目标物理时刻（s），不得早于最后观测时刻。

        Returns:
            估计快照；尚无可用后验（未观测或速度 warming up）时返回 ``None``。

        Raises:
            ValueError: 查询时刻早于最后已接纳观测，或不是有限值。
        """
        state_at_value = float(state_at)
        if not np.isfinite(state_at_value):
            raise ValueError(f"state_at 必须为有限值，实际 {state_at!r}")
        if self._last_obs_time is None or self._last_sample_id is None:
            return None
        if state_at_value < self._last_obs_time:
            raise ValueError(
                "查询时刻早于最后已接纳观测时刻: "
                f"state_at={state_at_value!r} < observed_at={self._last_obs_time!r}"
            )
        source: Literal["filtered", "observed", "extrapolated"]
        if self.kf is not None:
            projected = self.kf.estimate_at(state_at_value)
            if projected is None:
                return None
            position, velocity, _ = projected
            source = (
                "filtered"
                if state_at_value == self._last_obs_time
                else "extrapolated"
            )
        else:
            if self._last_obs_pos is None or self._last_obs_vel is None:
                return None
            position, velocity = self._parabolic_project(state_at_value)
            source = "observed" if state_at_value == self._last_obs_time else "extrapolated"
        return BallEstimate(
            sample_id=self._last_sample_id,
            observed_at=self._last_obs_time,
            state_at=state_at_value,
            position=position,
            velocity=velocity,
            source=source,
        )

    def reset(self) -> None:
        """重置门控状态（新发球/新 episode 时调用），同时推进代次边界。

        代次（``sample_id[0]``）是观测来源的采样代次：``reset`` 是唯一的换代点。
        重置后旧代样本在去重边界被拒绝（不消耗噪声、不改差分基准、也不改持久
        后验），新代的首个样本可以正常接纳。代次边界只向前推进，不回退。

        下一代的接受下界取「本代次已接纳样本的代次 + 1」；若本代次尚未接纳任何
        样本，则保持既有下界不变，避免同一代次内的重复 reset 把来源代次拒之门外。
        """
        if self._current_generation is not None:
            self._generation_floor = self._current_generation + 1
        self._current_generation = None
        self._grid_origin = None
        self._next_due = None
        self._last_sample_id = None
        self._last_obs_time = None
        self._last_obs_pos = None
        self._last_obs_vel = None
        self._baseline_pos = None
        self._baseline_time = None
        self._unavailable_reason = "no_observation"
        if self.kf is not None:
            self.kf.reset()
