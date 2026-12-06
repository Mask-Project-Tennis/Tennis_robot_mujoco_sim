"""真机部署主循环编排器 — 分步 start/step/stop 接口。

编排流程：
    读球感知 → MPC 规划 → 安全滤波 → 发送角度指令

使用方式：
    runner = RealRunner(env, robot, perceiver, safety, replanner,
                        config, robot_limits, solver, timer, replan_state)
    runner.start()
    while not runner.done:
        info = runner.step()
    metrics = runner.stop()

设计要点：
    - 首次规划同步完成（start 阶段），后续按 replan_interval 异步重规划
    - 位置模式下 U_buffer 存 q_desired（角度），直接发给机器人
    - 安全检查失败立即缓停并标记 done
    - 球不可达时优雅退出（done=True）
    - buffer 耗尽时 hold q（保持当前角度），等待新规划
    - 球感知按「采样边界接纳一次 + 查询只读」使用：每步显式
      ``observe(now=...)`` 后再 ``estimate_at(...)``；当前估计不可用时，历史
      后验只作诊断证据，不得用来生成/提交新的重规划请求（已有计划继续执行，
      buffer 耗尽按既有语义 hold q）
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.robot_limits import RobotLimits
    from src.ilqt.solver import ILQTSolver
    from src.perception.types import BallEstimate

from src.ilqt.async_replanner import AsyncReplanner, PlanRequest
from src.ilqt.replan_core import do_replan
from src.ilqt.tube_types import ReplanState
from src.real.adaptive_timer import AdaptiveTimer
from src.real.ball_perceiver import BallPerceiver
from src.real.rm65.safety_monitor import SafetyMonitor
from src.real.robot_arm_protocol import RobotArmInterface

logger = logging.getLogger(__name__)


def _ball_request_provenance(
    estimate: BallEstimate | None,
) -> dict[str, Any]:
    """把球估计快照投影为 PlanRequest 的最小溯源标量（R2-03b）。

    只复制样本身份与三个时刻/来源标量，不复制 p/v 镜像、不构造新日志框架；
    ``estimate`` 为 ``None`` 时四字段全部为 ``None``（保持既有请求形状）。

    Args:
        estimate: 本次请求使用的球估计快照；``None`` 表示无快照。

    Returns:
        可直接展开进 ``PlanRequest`` 的四字段字典。
    """
    if estimate is None:
        return {
            "ball_sample_id": None,
            "ball_observed_at": None,
            "ball_state_at": None,
            "ball_source": None,
        }
    return {
        "ball_sample_id": tuple(int(value) for value in estimate.sample_id),
        "ball_observed_at": float(estimate.observed_at),
        "ball_state_at": float(estimate.state_at),
        "ball_source": str(estimate.source),
    }


class RealRunner:
    """真机部署主循环编排器 — 分步接口。

    所有依赖组件通过构造函数注入，支持 Mock 测试与真机部署复用。

    Args:
        env: 规划计算环境（PlanningEnv，MuJoCo 纯计算）。
        robot: 机器人接口（FakeRobot 或 RobotInterface）。
        ball_perceiver: 球感知器（sensor → KF 滤波 → pos/vel）。
        safety: 安全监控（关节位置/速度/TCP 速度检查）。
        replanner: 异步重规划器（后台线程 iLQR）。
        config: MPCConfig（规划参数集，类型安全直接消费）。
        robot_limits: 关节约束 + 安全滤波器。
        solver: ILQTSolver 实例。
        timer: 自适应频率控制器。
        replan_state: 重规划可变状态快照。
    """

    def __init__(
        self,
        env: Any,
        robot: RobotArmInterface,
        ball_perceiver: BallPerceiver,
        safety: SafetyMonitor,
        replanner: AsyncReplanner,
        config: MPCConfig,
        robot_limits: RobotLimits,
        solver: ILQTSolver,
        timer: AdaptiveTimer,
        replan_state: ReplanState,
    ) -> None:
        self._env = env
        self._robot = robot
        self._perceiver = ball_perceiver
        self._safety = safety
        self._replanner = replanner
        self._config = config
        self._robot_limits = robot_limits
        self._solver = solver
        self._timer = timer
        self._replan_state = replan_state

        # 运行状态
        self._step_count: int = 0
        self._max_steps: int = int(config.total_horizon)
        self._replan_interval: int = int(config.replan_interval)
        self._U_buffer: NDArray[np.floating] = np.zeros((0, env.NU))
        self._buffer_idx: int = 0
        self._x_current: NDArray[np.floating] = np.zeros(env.NX)
        self._u_cmd: NDArray[np.floating] = np.zeros(env.NU)
        self._last_ball_pos: NDArray[np.floating] | None = None
        self._last_ball_vel: NDArray[np.floating] | None = None

        # 运行期击球方向（start() 中根据来球计算，每步 PlanRequest 携带）
        self._d_hat: NDArray[np.floating] = np.array([0.0, 1.0, 0.0])
        self._v_hit_desired: NDArray[np.floating] = np.zeros(3)

        # 结束标志
        self._done: bool = False
        self._ball_unreachable: bool = False
        self._safety_failed: bool = False

        # 指标
        self._safe_step_count: int = 0

        # 测试 hook：强制安全检查失败
        self._force_unsafe: bool = False

    # ── 启动 ──

    def start(self) -> None:
        """启动 episode：

        1. 连接机器人
        2. 启动球传感器
        3. 启动异步重规划线程
        4. 读取初始球状态 + 臂状态
        5. 计算 d_hat / v_hit_desired（存实例属性，供后续 PlanRequest 携带）
        6. 同步执行首次规划
        7. 初始化 U_buffer / buffer_idx / step_count
        """
        # 1. 连接机器人
        self._robot.connect()
        logger.info("RealRunner: 机器人已连接")

        # 2. 启动球传感器
        self._perceiver.start_sensor()
        logger.info("RealRunner: 球传感器已启动")

        # 3. 启动异步重规划线程 + 确保规划环境就绪
        self._replanner.start()
        env_plan = self._replanner._ensure_env_plan()
        if env_plan is None:
            raise RuntimeError("RealRunner: 规划环境创建失败")
        logger.info("RealRunner: 异步重规划线程已启动")

        # 4. 读取初始球状态 + 臂状态
        #    采样边界显式驱动一次观测，再只读查询估计；未初始化/时钟未知时
        #    保持既有「球不可达」语义，不伪造缓存或旧后验为新样本。
        now = time.monotonic()
        self._perceiver.observe(now=now)
        estimate = self._perceiver.estimate_at(now)
        if estimate is None:
            logger.error(
                "RealRunner: 初始球状态不可用（原因=%s）",
                self._perceiver.unavailable_reason,
            )
            self._ball_unreachable = True
            self._done = True
            return
        ball_pos = np.asarray(estimate.position, dtype=np.float64).copy()
        ball_vel = np.asarray(estimate.velocity, dtype=np.float64).copy()
        self._last_ball_pos = ball_pos
        self._last_ball_vel = ball_vel

        self._x_current = np.asarray(self._robot.get_arm_state(), dtype=np.float64).copy()

        # 5. 计算击球方向 d_hat（来球反方向）和期望击球速度
        ball_vel_norm = float(np.linalg.norm(ball_vel))
        if ball_vel_norm > 1e-6:
            d_hat = -ball_vel / ball_vel_norm
        else:
            d_hat = np.array([0.0, 1.0, 0.0])
        target_speed = float(self._config.racket_speed)
        if target_speed > 2.0:
            target_speed = 1.8  # 真机首版保守限速
        v_hit_desired = target_speed * d_hat
        # 存实例属性，供后续 _submit_replan 构建 PlanRequest 时携带
        self._d_hat = d_hat.copy()
        self._v_hit_desired = v_hit_desired.copy()
        logger.info(
            "RealRunner: d_hat=%s v_hit_desired=%s",
            np.round(d_hat, 3), np.round(v_hit_desired, 3),
        )

        # 6. 同步首次规划
        first_request = PlanRequest(
            x_current=self._x_current.copy(),
            ball_pos=ball_pos,
            ball_vel=ball_vel,
            step=0,
            k_hit_current=self._max_steps,
            U_prev=np.zeros((0, self._env.NU)),
            p_hit_current=ball_pos.copy(),
            v_hit_desired=v_hit_desired,
            n_des_current=d_hat.copy(),
            d_hat=d_hat.copy(),
            is_first_plan=True,
            **_ball_request_provenance(estimate),
        )
        first_result = do_replan(
            first_request,
            self._replanner.env_plan,  # type: ignore[arg-type]
            self._replan_state,
            self._config,
            self._robot_limits,
            self._solver,
        )

        # 球不可达 → 优雅退出
        if first_result.ball_unreachable:
            logger.warning("RealRunner: 首次规划判定球不可达，提前结束 episode")
            self._ball_unreachable = True
            self._done = True
            return

        # 更新重规划状态
        self._replan_state.is_first_plan = False
        self._replan_state.k_hit_new = first_result.k_hit_new
        self._replan_state.p_hit_new = first_result.p_hit_new.copy()
        self._replan_state.v_ball_hit_new = first_result.v_ball_hit_new.copy()
        self._replan_state.current_n_des = first_result.n_des_new.copy()
        self._replan_state.U_prev = first_result.U_prev.copy()

        # 7. 初始化控制缓冲
        self._U_buffer = first_result.U_buffer.copy()
        self._buffer_idx = 0
        logger.info(
            "RealRunner: 首次规划完成 k_hit=%d horizon=%d buffer_len=%d solver_ok=%s",
            first_result.k_hit_new,
            first_result.horizon_plan,
            len(self._U_buffer),
            first_result.solver_ok,
        )

    # ── 单步 ──

    def step(self) -> dict[str, Any]:
        """执行一个控制 tick：

        1. 采样边界观测 (perceiver.observe(now)) + 只读查询 (perceiver.estimate_at)
        2. 读臂 (robot.get_arm_state)
        3. 重规划检查 (周期性 / buffer 耗尽；仅当前估计可用时提交)
        4. 提取控制 (U_buffer[idx] 或 hold q)
        5. 安全检查 (safety.is_safe)
        6. 发送指令 (robot.send_joint_command)
        7. 更新 step_count

        Returns:
            info dict，含 u_cmd / safe / step / done 等键。
        """
        if self._done:
            return {
                "u_cmd": self._u_cmd,
                "safe": False,
                "step": self._step_count,
                "done": True,
                "reason": "already_done",
            }

        # 0. 节奏控制：记录 tick 起始时间
        self._timer.tick_start()

        # 1. 球观测：采样边界显式驱动一次观测，再只读查询本步时刻的估计。
        #    估计不可用（传感器停止/时钟映射未知/无后验）时保留历史后验只作
        #    诊断证据：不把旧缓存当作新观测、不伪造零速度，也不据此提交新的
        #    重规划请求。
        now = time.monotonic()
        self._perceiver.observe(now=now)
        estimate = self._perceiver.estimate_at(now)
        if estimate is not None:
            self._last_ball_pos = np.asarray(
                estimate.position, dtype=np.float64
            )
            self._last_ball_vel = np.asarray(
                estimate.velocity, dtype=np.float64
            )

        # 2. 读臂
        self._x_current = np.asarray(
            self._robot.get_arm_state(), dtype=np.float64
        ).copy()

        # 3. 异步重规划：应用就绪的新规划
        if self._replanner.has_new_plan():
            result = self._replanner.apply_new_plan()
            if result is not None:
                if result.ball_unreachable:
                    logger.warning("RealRunner: 异步规划判定球不可达，结束 episode")
                    self._ball_unreachable = True
                    self._done = True
                    self._robot.slow_stop()
                    return {
                        "u_cmd": self._u_cmd,
                        "safe": False,
                        "step": self._step_count,
                        "done": True,
                        "reason": "ball_unreachable",
                    }
                self._U_buffer = result.U_buffer.copy()
                self._buffer_idx = 0
                self._replan_state.k_hit_new = result.k_hit_new
                self._replan_state.p_hit_new = result.p_hit_new.copy()
                self._replan_state.U_prev = result.U_prev.copy()

        # 周期性提交异步重规划请求：当前估计不可用时不得用历史缓存生成请求，
        # 已有有效计划继续执行，buffer 耗尽按既有语义 hold q。
        need_submit = self._step_count > 0 and (
            self._step_count % self._replan_interval == 0
            or self._buffer_idx >= len(self._U_buffer)
        )
        if need_submit and estimate is None:
            logger.debug(
                "RealRunner 步 %d: 当前球估计不可用（%s），跳过重规划提交",
                self._step_count,
                self._perceiver.unavailable_reason,
            )
        elif (
            need_submit
            and estimate is not None
            and not self._replanner.is_planning()
        ):
            self._submit_replan(estimate)

        # 4. 提取控制
        if self._buffer_idx < len(self._U_buffer):
            u_cmd = np.asarray(
                self._U_buffer[self._buffer_idx], dtype=np.float64
            ).copy()
            self._buffer_idx += 1
        else:
            # buffer 耗尽 → hold q（保持当前角度）
            u_cmd = self._x_current[: self._env.NQ].copy()
            logger.debug("RealRunner 步 %d: buffer 耗尽，hold q", self._step_count)

        self._u_cmd = u_cmd

        # 5a. 位置模式 dq_max 限幅：逐步角度变化不超过 dq_max（平滑追踪规划轨迹）
        #     防止首规划（fp_limits=None）产生激进跳变直接发给真机
        robot_limits = self._robot_limits
        if robot_limits is not None and getattr(robot_limits, "dq_max", None) is not None:
            q_current = self._x_current[: self._env.NQ]
            dq = u_cmd - q_current
            dq_max = np.asarray(robot_limits.dq_max, dtype=np.float64)
            dq_clamped = np.clip(dq, -dq_max, dq_max)
            u_cmd = q_current + dq_clamped
            self._u_cmd = u_cmd

        # 5b. 安全检查（用雅可比精确计算 TCP 线速度）
        qdot = self._x_current[self._env.NQ:]
        try:
            self._env.set_arm_state(self._x_current)
            jacp = self._env.get_ee_jacp()
            tcp_speed = float(np.linalg.norm(jacp @ qdot))
        except Exception:  # noqa: BLE001
            tcp_speed = float(np.linalg.norm(qdot)) * 0.3  # 回退粗估
        safe = (not self._force_unsafe) and self._safety.is_safe(
            self._x_current, u_cmd, tcp_speed=tcp_speed
        )

        if not safe:
            logger.warning(
                "RealRunner 步 %d: 安全检查失败，缓停并结束 episode", self._step_count
            )
            self._safety_failed = True
            self._done = True
            self._robot.slow_stop()
            return {
                "u_cmd": u_cmd,
                "safe": False,
                "step": self._step_count,
                "done": True,
                "reason": "safety_failed",
            }

        # 6. 发送指令
        self._robot.send_joint_command(u_cmd)
        self._safe_step_count += 1
        self._step_count += 1

        # 7. 达到最大步数 → 结束
        if self._step_count >= self._max_steps:
            self._done = True
            logger.info("RealRunner: 达到最大步数 %d，结束 episode", self._max_steps)

        # 8. 节奏控制：sleep 补偿至目标 dt
        sleep_dt = self._timer.tick_end()
        if sleep_dt > 0:
            time.sleep(sleep_dt)

        return {
            "u_cmd": u_cmd,
            "safe": True,
            "step": self._step_count,
            "done": self._done,
            "ball_pos": self._last_ball_pos,
            "ball_vel": self._last_ball_vel,
            "buffer_remaining": max(0, len(self._U_buffer) - self._buffer_idx),
        }

    def _submit_replan(self, estimate: BallEstimate) -> None:
        """提交异步重规划请求（非阻塞）。

        只使用调用方传入的当前可用估计构造请求；``_last_ball_pos`` /
        ``_last_ball_vel`` 历史缓存仅作诊断证据，不参与请求生成。

        Args:
            estimate: 当前时刻可用的球估计（调用方保证非 ``None``）。
        """
        request = PlanRequest(
            x_current=self._x_current.copy(),
            ball_pos=np.asarray(estimate.position, dtype=np.float64).copy(),
            ball_vel=np.asarray(estimate.velocity, dtype=np.float64).copy(),
            step=self._step_count,
            k_hit_current=self._replan_state.k_hit_new,
            U_prev=self._replan_state.U_prev.copy(),
            p_hit_current=self._replan_state.p_hit_new.copy(),
            v_hit_desired=self._v_hit_desired.copy(),
            n_des_current=self._replan_state.current_n_des.copy(),
            d_hat=self._d_hat.copy(),
            is_first_plan=False,
            **_ball_request_provenance(estimate),
        )
        self._replanner.submit(request)

    # ── 状态查询 ──

    @property
    def done(self) -> bool:
        """是否结束（max_steps / safety / unreachable）。"""
        return self._done

    @property
    def ball_unreachable(self) -> bool:
        """球是否被判不可达。"""
        return self._ball_unreachable

    @property
    def safety_failed(self) -> bool:
        """是否因安全检查失败而结束。"""
        return self._safety_failed

    # ── 清理 ──

    def stop(self) -> dict[str, Any]:
        """清理资源并返回 episode 指标。

        停止异步重规划线程、球传感器，断开机器人。

        Returns:
            metrics dict，含 total_steps / safe_steps / ball_unreachable 等键。
        """
        try:
            self._replanner.stop()
        except Exception as e:  # noqa: BLE001
            logger.warning("RealRunner.stop: 停止重规划线程异常: %s", e)

        try:
            self._perceiver.stop_sensor()
        except Exception as e:  # noqa: BLE001
            logger.warning("RealRunner.stop: 停止球传感器异常: %s", e)

        try:
            self._robot.disconnect()
        except Exception as e:  # noqa: BLE001
            logger.warning("RealRunner.stop: 断开机器人异常: %s", e)

        metrics: dict[str, Any] = {
            "total_steps": self._step_count,
            "safe_steps": self._safe_step_count,
            "ball_unreachable": self._ball_unreachable,
            "safety_failed": self._safety_failed,
            "done": self._done,
            "replan_submit_count": self._replanner.submit_count,
            "replan_complete_count": self._replanner.complete_count,
        }
        logger.info("RealRunner.stop: %s", metrics)
        return metrics

    # ── EpisodeRunner 编排模式 ──

    def run_episode(self, max_steps: int = 500) -> dict[str, Any]:
        """运行完整 episode（内部用 EpisodeRunner 统一编排）。

        与 start/step/stop 分步接口等价，但通过 EpisodeRunner 组合
        MPCController + PerceptionAdapter + SafetyAdapter + RobotExecutor，
        统一仿真/真机编排路径。PerceptionAdapter 实现感知 Protocol：
        ``observe(step, now=...)`` 接纳采样，``get_ball_estimate(step,
        state_at=...)`` 只读查询。

        流程：
            1. 组装 4 个组件（mpc/perception/safety/executor）
            2. 连接机器人 + 启动球传感器
            3. EpisodeRunner.run(max_steps, now_provider=真实单调钟)
            4. 清理（停止传感器 + 断开机器人）

        Args:
            max_steps: 最大运行步数。

        Returns:
            metrics dict，含 total_steps/safe_steps/mpc_done 等键。
        """
        # 延迟导入：避免模块级循环依赖
        from src.ilqt.episode_runner import EpisodeRunner
        from src.ilqt.mpc_controller import MPCController
        from src.real.perception_adapter import PerceptionAdapter
        from src.real.rm65.robot_executor import RobotExecutor
        from src.real.rm65.safety_adapter import SafetyAdapter

        # 1. 组装组件
        mpc = MPCController(
            self._env,
            self._build_episode_mpc_config(),
            robot_limits=self._robot_limits,
        )
        perception = PerceptionAdapter(self._perceiver)
        safety = SafetyAdapter(self._safety, self._env)
        executor = RobotExecutor(self._robot)

        # 2. 启动硬件
        self._robot.connect()
        self._perceiver.start_sensor()
        logger.info("RealRunner.run_episode: 硬件已就绪，开始编排")

        # 3. EpisodeRunner 编排
        runner = EpisodeRunner(
            mpc=mpc,
            perception=perception,
            safety=safety,
            executor=executor,
        )
        try:
            # R2-06：活动入口先建立同一显式时域（host monotonic）首快照。
            # 预热后能交付完整 p/v 时直接交付 EpisodeRunner，不再二次 reset；
            # 冷启动不可用时由 EpisodeRunner 在一次 reset 后按显式查询判 no_ball。
            # R3-03：首快照与随后每个物理边界的 observe/查询必须来自同一真实
            # 单调钟——显式绑定函数后作为 now_provider 交给编排器，禁止再用
            # ``offset + n·dt`` 伪造本次读取时刻（首规划期间新样本到达时，
            # 伪匀步时钟会以旧时刻查询而误判 no_ball）。
            monotonic_now = time.monotonic
            snapshot_now = monotonic_now()
            self._perceiver.observe(now=snapshot_now)
            initial_ball_estimate = self._perceiver.estimate_at(snapshot_now)
            metrics = runner.run(
                max_steps=max_steps,
                initial_ball_estimate=initial_ball_estimate,
                ball_state_at_offset=snapshot_now,
                now_provider=monotonic_now,
            )
        finally:
            # 4. 清理（异常安全）
            try:
                self._perceiver.stop_sensor()
            except Exception as e:  # noqa: BLE001
                logger.warning("RealRunner.run_episode: 停止球传感器异常: %s", e)
            try:
                self._robot.disconnect()
            except Exception as e:  # noqa: BLE001
                logger.warning("RealRunner.run_episode: 断开机器人异常: %s", e)

        logger.info("RealRunner.run_episode: %s", metrics)
        return metrics

    def _build_episode_mpc_config(self) -> MPCConfig:
        """构建 run_episode 专用 MPCConfig（真机位置模式对齐）。

        从现有 config 提取时间/horizon 参数（保持与 start/step/stop
        路径一致），迭代次数采用真机保守值（少迭代减延迟）。

        Returns:
            MPCConfig 实例（位置模式，真机对齐）。
        """
        from src.ilqt.mpc_controller import MPCConfig

        return MPCConfig(
            is_position_mode=True,
            version="real",
            dt=self._config.dt,
            total_horizon=self._config.total_horizon,
            fixed_horizon=self._config.fixed_horizon,
            replan_interval=self._config.replan_interval,
            max_iter_per_plan=3,
            first_plan_iters=5,
            near_plan_iters=2,
            near_threshold=80,
            far_threshold=50,
            async_mode=False,
        )
