"""RealRunner 真机部署主循环编排器测试。

使用 FakeRobot + SimulatedBallSensor + PlanningEnv 构建完整 Mock 闭环，
验证 start/step/stop 分步接口的端到端行为。
"""

from __future__ import annotations

import logging
import sys
import time
import types
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest

from src.ilqt.async_replanner import AsyncReplanner
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.replan_core import do_replan
from src.ilqt.tube_types import ReplanState
from src.real.adaptive_timer import AdaptiveTimer
from src.real.ball_perceiver import BallPerceiver
from src.real.ball_sensor import SimulatedBallSensor
from src.real.config import RealRobotConfig
from src.real.fake_robot import FakeRobot
from src.real.real_runner import RealRunner
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_real_robot_mpc_config,
    build_robot_limits,
    build_solver,
)
from src.real.safety_monitor import SafetyMonitor

logger = logging.getLogger(__name__)

_CFG = RealRobotConfig()
_CFG.max_tcp_speed = 10.0  # 测试用宽松 TCP（安全测试走 _force_unsafe）


def _build_test_runner(
    ball_pos: np.ndarray | None = None,
    ball_vel: np.ndarray | None = None,
    *,
    push_frames: bool = True,
) -> RealRunner:
    """构建完整 Mock 测试 runner。

    组装 PlanningEnv（位置模式）+ FakeRobot + SimulatedBallSensor +
    BallPerceiver + SafetyMonitor + AsyncReplanner + AdaptiveTimer。

    Args:
        ball_pos: 初始球位置，默认 cand1（可达，k_hit≈97）。
        ball_vel: 初始球速度。

    Returns:
        已组装但尚未 start 的 RealRunner。
    """
    if ball_pos is None:
        ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)
    if ball_vel is None:
        ball_vel = np.array([0.0, 2.0, 1.0], dtype=np.float64)

    # 1. 规划环境（位置模式）
    env = PlanningEnv(dt=DT)
    env.init_q_left = INIT_Q_LEFT.copy()  # 维持左臂位姿（C++ 线性化需要）
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left

    # 2. 假机器人
    robot = FakeRobot(init_q=INIT_Q, dt=DT)

    # 3. 球传感器 + 推入初始观测
    sensor = SimulatedBallSensor()
    sensor.start()

    # 4. 球感知器（bootstrap：两帧模拟设备观测，使有限差分速度可用）
    #    采样只由 observe 驱动：模拟传感器的设备时间戳即主机单调时钟，两帧
    #    时间戳不晚于随后 start() 的查询时刻；映射由构造参数显式声明。
    # 显式声明映射：模拟传感器时间戳即主机时钟（offset=0）、位置为世界系。
    perceiver = BallPerceiver(
        sensor,
        estimator_config=None,
        dt=DT,
        device_time_offset=0.0,
        position_frame="world",
    )
    frame_dt = 0.02  # 模拟传感器 50Hz 间隔
    if push_frames:
        t_frame = time.monotonic() - frame_dt
        sensor.push(ball_pos, t_frame)
        perceiver.observe(now=t_frame)
        p_obs = ball_pos + ball_vel * frame_dt
        sensor.push(p_obs, t_frame + frame_dt)
        perceiver.observe(now=t_frame + frame_dt)

    # 5. 安全监控（限位与规划器 RobotLimits 含裕度一致，避免边界抖动误判）
    robot_limits_pre = build_robot_limits(env, _CFG)
    safety_cfg = RealRobotConfig()
    safety_cfg.q_lower = robot_limits_pre.q_lower.copy()
    safety_cfg.q_upper = robot_limits_pre.q_upper.copy()
    safety_cfg.max_qdot = robot_limits_pre.qdot_max.copy()
    safety_cfg.max_tcp_speed = float(robot_limits_pre.max_tcp_speed)
    safety = SafetyMonitor(safety_cfg, robot=robot)

    # 6. 规划方向（来球反方向，用于 replan_state.current_n_des）
    ball_vel_norm = float(np.linalg.norm(ball_vel))
    if ball_vel_norm > 1e-6:
        d_hat = -ball_vel / ball_vel_norm
    else:
        d_hat = np.array([0.0, 1.0, 0.0])

    # 7. 规划配置：构建 MPCConfig + 直接传 RealRunner（无翻译层）
    robot_limits = robot_limits_pre
    solver = build_solver()
    mpc_config = build_real_robot_mpc_config(_CFG)

    # 8. 重规划状态
    replan_state = ReplanState(
        k_hit_new=mpc_config.total_horizon,
        p_hit_new=ball_pos.copy(),
        v_ball_hit_new=ball_vel.copy(),
        current_n_des=d_hat.copy(),
        U_prev=np.zeros((0, env.NU)),
        is_first_plan=True,
    )

    # 9. 异步重规划器（静态注入 config/robot_limits/solver）
    model_path = Path(__file__).resolve().parent.parent / "src" / "robot" / "rm65_model.xml"
    replanner = AsyncReplanner(
        env, do_replan, mpc_config, robot_limits, solver,
        state=replan_state, model_path=model_path,
    )

    # 10. 自适应定时器
    timer = AdaptiveTimer(target_hz=100.0)

    return RealRunner(
        env=env,
        robot=robot,
        ball_perceiver=perceiver,
        safety=safety,
        replanner=replanner,
        config=mpc_config,
        robot_limits=robot_limits,
        solver=solver,
        timer=timer,
        replan_state=replan_state,
    )


class TestRealRunnerSmoke:
    """轮 1：start → step → stop 烟雾测试。"""

    def test_start_step_stop_smoke(self) -> None:
        """start → step × 1 → stop 不崩溃，返回 dict。"""
        runner = _build_test_runner()
        runner.start()
        info = runner.step()
        assert isinstance(info, dict)
        assert "u_cmd" in info
        assert "safe" in info
        metrics = runner.stop()
        assert isinstance(metrics, dict)
        assert "total_steps" in metrics


class TestRealRunnerCommandLimits:
    """轮 2：step 返回的 u_cmd 在合理关节范围内。"""

    def test_step_command_within_limits(self) -> None:
        """连续 5 步 u_cmd 均在 [-π, π] 范围内（dq_max 限幅生效）。"""
        runner = _build_test_runner()
        runner.start()
        for _ in range(5):
            info = runner.step()
            assert np.all(np.abs(info["u_cmd"]) < np.pi)
        assert runner._safe_step_count == 5
        runner.stop()


class TestRealRunnerSafetyFailure:
    """轮 3：安全检查失败时 step 返回 safe=False, done 变 True。"""

    def test_safety_failure_stops_episode(self) -> None:
        """注入 _force_unsafe=True → step 返回 safe=False 且 runner.done。"""
        runner = _build_test_runner()
        runner.start()
        runner._force_unsafe = True
        info = runner.step()
        assert not info["safe"]
        assert info["done"]
        assert runner.done
        assert runner.safety_failed
        metrics = runner.stop()
        assert metrics["safety_failed"] is True
        assert metrics["safe_steps"] == 0


class TestRealRunnerBallUnreachable:
    """轮 4：球飞出工作空间 → 优雅退出。"""

    def test_ball_unreachable_graceful_exit(self) -> None:
        """球在 [10,10,10]（远离工作空间）→ start 即判不可达 → stop 优雅退出。"""
        far_pos = np.array([10.0, 10.0, 10.0])
        far_vel = np.array([0.0, -1.0, 0.0])
        runner = _build_test_runner(ball_pos=far_pos, ball_vel=far_vel)
        runner.start()
        # 首次规划即判不可达，done 应为 True
        assert runner.ball_unreachable
        assert runner.done
        # 循环 step 不崩溃，立即退出
        for _ in range(3):
            runner.step()
            if runner.done:
                break
        metrics = runner.stop()
        assert metrics["ball_unreachable"] is True
        assert metrics["safe_steps"] == 0


class TestRealRunnerEpisodeMode:
    """轮 5：run_episode 模式 — 内部用 EpisodeRunner 编排。"""

    def test_runner_episode_mode(self) -> None:
        """run_episode(10) 返回 dict，含 total_steps/safe_steps 键（EpisodeRunner 编排）。"""
        runner = _build_test_runner()
        metrics = runner.run_episode(10)
        assert isinstance(metrics, dict)
        assert "total_steps" in metrics
        assert "safe_steps" in metrics


class TestRealRunnerPerceptionBoundary:
    """轮 5b：采样边界合同 — 每步显式 observe 一次、查询只读、不伪造新样本。"""

    def test_step_without_new_sample_uses_tagged_projection_not_fake_sample(
        self,
    ) -> None:
        """传感器无新样本时，step 用历史后验的只读投影，不冻结缓存/不注入零速度。"""
        runner = _build_test_runner()
        runner.start()
        accepted_at = runner._perceiver.last_observation_time
        initial_pos = runner._last_ball_pos.copy()
        assert accepted_at is not None
        for _ in range(3):
            info = runner.step()
            assert info["safe"]
            # 没有新设备样本：最后接纳观测时刻不变（步进不伪造新观测）。
            assert runner._perceiver.last_observation_time == pytest.approx(
                accepted_at
            )
            # 交付的是随时间推进的只读投影，而不是冻结的旧缓存。
            assert not np.array_equal(runner._last_ball_pos, initial_pos)
            # 速度沿用历史后验且非零（未被零速度注入覆盖）。
            assert np.linalg.norm(runner._last_ball_vel) > 0.5
        runner.stop()

    def test_step_after_sensor_stop_keeps_history_without_accepting_sample(
        self,
    ) -> None:
        """传感器停止后 step 不崩溃：历史后验可读，当前估计明确不可用。"""
        runner = _build_test_runner()
        runner.start()
        accepted_at = runner._perceiver.last_observation_time
        runner._perceiver.stop_sensor()
        info = runner.step()
        assert info["safe"]
        # 停止后不接纳新观测（最后观测时刻不变），也不交付当前估计。
        assert runner._perceiver.last_observation_time == pytest.approx(accepted_at)
        assert runner._perceiver.estimate_at(time.monotonic()) is None
        assert runner._perceiver.unavailable_reason == "sensor_not_running"
        # 历史后验仍保留（薄读可读），不阻塞既有控制循环。
        assert runner._perceiver.get_latest_filtered() is not None
        runner.stop()


class TestRealRunnerReplanAvailability:
    """R1-10：当前估计不可用时不得用历史缓存生成/提交新的重规划请求。

    历史后验只作为诊断证据保留；已有有效计划继续执行、buffer 耗尽后按既有
    规则 hold q。不新增失联时间阈值、停止控制器或看门狗。
    """

    @staticmethod
    def _install_submit_spy(runner: RealRunner) -> list:
        """用记录器替换 AsyncReplanner.submit（不启动后台规划，保持空闲）。"""
        submitted: list = []

        def _record(request):
            submitted.append(request)
            return True

        runner._replanner.submit = _record  # type: ignore[method-assign]
        return submitted

    def test_runner_does_not_submit_without_current_estimate(self) -> None:
        """停止传感器后即使到达重规划周期，也不得提交新的 PlanRequest。"""
        runner = _build_test_runner()
        runner.start()
        try:
            # 先让首个控制缓冲正常执行完（每步消费一个控制量）。
            for _ in range(runner._replan_interval):
                info = runner.step()
                assert info["safe"]
            assert runner._step_count == runner._replan_interval
            assert runner._replanner.submit_count == 0

            # 停止传感器：当前估计不可用，但历史后验仍保留（只作诊断）。
            runner._perceiver.stop_sensor()
            history_pos = runner._last_ball_pos.copy()
            assert runner._perceiver.estimate_at(time.monotonic()) is None

            # 此后任何一步（含入口 step_count=20 的周期重规划点）都不得提交。
            submitted = self._install_submit_spy(runner)
            for _ in range(5):
                info = runner.step()
                assert info["safe"]
            assert submitted == [], "估计不可用时不得提交重规划请求"
            assert runner._replanner.submit_count == 0
            # 历史后验只作诊断：不得被刷新为新的“当前估计”。
            np.testing.assert_allclose(runner._last_ball_pos, history_pos)
        finally:
            runner.stop()

    def test_runner_uses_existing_plan_when_estimate_unavailable(self) -> None:
        """估计不可用时既有计划继续执行；buffer 耗尽按既有语义 hold q。"""
        runner = _build_test_runner()
        runner.start()
        try:
            # 有估计时先执行 5 步，确认控制缓冲在推进。
            for _ in range(5):
                info = runner.step()
                assert info["safe"]
            remaining_before = info["buffer_remaining"]
            assert remaining_before > 0

            runner._perceiver.stop_sensor()
            submitted = self._install_submit_spy(runner)
            history_pos = runner._last_ball_pos.copy()

            # 停止后第一步仍从既有缓冲取控制量（计划继续执行），且不提交。
            info = runner.step()
            assert info["safe"]
            assert info["buffer_remaining"] == remaining_before - 1
            np.testing.assert_allclose(info["ball_pos"], history_pos)
            assert submitted == []

            # 消耗剩余缓冲；期间每步仍安全、仍不提交。
            while runner._buffer_idx < len(runner._U_buffer):
                info = runner.step()
                assert info["safe"]
            assert submitted == []
            assert info["buffer_remaining"] == 0

            # 缓冲耗尽边界：hold 当前关节角（既有语义），不提交、不结束。
            q_before = runner._robot.get_arm_state()[: runner._env.NQ].copy()
            info = runner.step()
            assert info["safe"]
            assert info["done"] is False
            np.testing.assert_allclose(info["u_cmd"], q_before)
            assert submitted == []
            assert runner._replanner.submit_count == 0
        finally:
            runner.stop()


class TestRealRunnerTimerPacing:
    """轮 6：step() 通过 AdaptiveTimer 控制节奏。"""

    def test_step_calls_timer_tick_start_and_end(self) -> None:
        """step() 调用 timer.tick_start() 和 tick_end() 各一次。"""
        runner = _build_test_runner()
        runner.start()

        calls: list[str] = []
        runner._timer.tick_start = lambda: calls.append("start")
        runner._timer.tick_end = lambda: (calls.append("end"), 0.0)[1]

        runner.step()

        assert calls == ["start", "end"]
        runner.stop()

    def test_step_sleeps_when_timer_returns_positive(
        self, monkeypatch
    ) -> None:
        """tick_end 返回正值 → time.sleep 被调用一次。"""
        runner = _build_test_runner()
        runner.start()
        runner._timer.tick_end = lambda: 0.002

        sleeps: list[float] = []
        monkeypatch.setattr(
            "src.real.real_runner.time.sleep",
            lambda dt: sleeps.append(dt),
        )
        runner.step()

        assert len(sleeps) == 1
        assert sleeps[0] == pytest.approx(0.002)
        runner.stop()

    def test_step_no_sleep_when_timer_returns_zero(
        self, monkeypatch
    ) -> None:
        """tick_end 返回 0.0 → time.sleep 不被调用。"""
        runner = _build_test_runner()
        runner.start()
        runner._timer.tick_end = lambda: 0.0

        sleeps: list[float] = []
        monkeypatch.setattr(
            "src.real.real_runner.time.sleep",
            lambda dt: sleeps.append(dt),
        )
        runner.step()

        assert len(sleeps) == 0
        runner.stop()


# ────────────────────────────────────────────────────────────────────────
# MC-03：真机入口 start/loop/stop 异常安全资源清理
# ────────────────────────────────────────────────────────────────────────


@pytest.fixture()
def real_entry() -> types.ModuleType:
    """导入 scripts/run_real_robot 入口模块。

    沿用 tests/test_robot_profile_entrypoint.py 的导入方式：只在测试内把
    scripts/ 加入 sys.path（不在模块导入期改动全局导入顺序）。
    """
    scripts_dir = Path(__file__).resolve().parent.parent / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import run_real_robot

    return run_real_robot


class _SpyBallSensor(SimulatedBallSensor):
    """记录 stop 调用的 SimulatedBallSensor 子类（入口构造期清理观测）。"""

    instances: ClassVar[list[_SpyBallSensor]] = []

    def __init__(self) -> None:
        super().__init__()
        self.stop_calls = 0
        type(self).instances.append(self)

    def stop(self) -> None:
        """记录一次 stop 调用后执行真实停止。"""
        self.stop_calls += 1
        super().stop()


class _EntryFakeRunner:
    """run_real_robot.main() 生命周期测试替身（记录并可选注入异常）。"""

    def __init__(
        self,
        *,
        start_error: BaseException | None = None,
        step_error: BaseException | None = None,
        stop_error: BaseException | None = None,
        done_after_steps: int = 1,
    ) -> None:
        self.start_error = start_error
        self.step_error = step_error
        self.stop_error = stop_error
        self.done_after_steps = done_after_steps
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0
        self.ball_unreachable = False
        self._done = False

    def start(self) -> None:
        """记录 start；注入异常时抛出。"""
        self.start_calls += 1
        if self.start_error is not None:
            raise self.start_error

    @property
    def done(self) -> bool:
        """是否结束（step 达到预定步数后置位）。"""
        return self._done

    def step(self) -> dict[str, object]:
        """记录 step；注入异常时抛出。"""
        self.step_calls += 1
        if self.step_error is not None:
            raise self.step_error
        if self.step_calls >= self.done_after_steps:
            self._done = True
        return {"safe": True, "step": self.step_calls}

    def stop(self) -> dict[str, object]:
        """记录 stop；注入异常时抛出，否则返回完整 metrics。"""
        self.stop_calls += 1
        if self.stop_error is not None:
            raise self.stop_error
        return {
            "total_steps": self.step_calls,
            "safe_steps": self.step_calls,
            "ball_unreachable": self.ball_unreachable,
            "safety_failed": False,
            "replan_submit_count": 0,
            "replan_complete_count": 0,
        }


def _run_main_with_fake_runner(
    monkeypatch: pytest.MonkeyPatch,
    entry: types.ModuleType,
    runner: _EntryFakeRunner,
) -> None:
    """以替身 runner 运行 main()（不构造真实设备、不连硬件）。"""
    args = types.SimpleNamespace(
        config=str(entry._DEFAULT_CONFIG_PATH),
        robot_config=None,
        mock=True,
        max_steps=3,
        ball_speed=3.0,
        no_plot=True,
    )
    monkeypatch.setattr(entry, "_parse_args", lambda argv=None: args)
    monkeypatch.setattr(entry, "create_runner", lambda **kwargs: runner)
    entry.main()


def test_create_runner_releases_sensor_when_startup_fails(
    monkeypatch: pytest.MonkeyPatch, real_entry: types.ModuleType
) -> None:
    """构造中途失败（传感器已启动）→ 传感器恰停止一次，原始异常继续抛出。"""
    _SpyBallSensor.instances.clear()
    monkeypatch.setattr(real_entry, "SimulatedBallSensor", _SpyBallSensor)

    def _raise_build_error(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected build failure")

    monkeypatch.setattr(
        real_entry, "build_real_robot_mpc_config", _raise_build_error
    )

    with pytest.raises(RuntimeError, match="injected build failure"):
        real_entry.create_runner(RealRobotConfig(), mock=True)

    assert len(_SpyBallSensor.instances) == 1
    sensor = _SpyBallSensor.instances[0]
    assert sensor.stop_calls == 1, "构造失败时传感器必须恰清理一次"
    assert sensor.is_running is False


def test_create_runner_chains_cleanup_error_when_sensor_stop_fails(
    monkeypatch: pytest.MonkeyPatch, real_entry: types.ModuleType
) -> None:
    """清理自身失败时：原始异常继续抛出，清理异常作为 __cause__ 保留。"""

    class _FailingStopSensor(SimulatedBallSensor):
        """stop 必失败的传感器（验证清理异常链式保留）。"""

        def stop(self) -> None:
            raise OSError("injected sensor stop failure")

    monkeypatch.setattr(real_entry, "SimulatedBallSensor", _FailingStopSensor)

    def _raise_build_error(*args: object, **kwargs: object) -> None:
        raise RuntimeError("injected build failure")

    monkeypatch.setattr(
        real_entry, "build_real_robot_mpc_config", _raise_build_error
    )

    with pytest.raises(RuntimeError, match="injected build failure") as excinfo:
        real_entry.create_runner(RealRobotConfig(), mock=True)

    assert isinstance(excinfo.value.__cause__, OSError)
    assert "injected sensor stop failure" in str(excinfo.value.__cause__)


def test_runner_stop_releases_resources_after_failed_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """start 中途失败（传感器启动前机器人已连接）→ stop 可完整释放资源。"""
    runner = _build_test_runner()

    def _raise_sensor_start() -> None:
        raise RuntimeError("injected sensor start failure")

    monkeypatch.setattr(runner._perceiver, "start_sensor", _raise_sensor_start)

    with pytest.raises(RuntimeError, match="injected sensor start failure"):
        runner.start()

    metrics = runner.stop()

    assert set(metrics) >= {"total_steps", "safe_steps", "ball_unreachable"}
    assert runner._robot._connected is False
    assert runner._perceiver._sensor.is_running is False
    assert runner._replanner.is_running is False


def test_main_stops_runner_once_when_start_fails(
    monkeypatch: pytest.MonkeyPatch, real_entry: types.ModuleType
) -> None:
    """main()：start 抛异常 → runner.stop 恰一次，原始异常继续抛出。"""
    runner = _EntryFakeRunner(start_error=RuntimeError("injected start failure"))

    with pytest.raises(RuntimeError, match="injected start failure"):
        _run_main_with_fake_runner(monkeypatch, real_entry, runner)

    assert runner.start_calls == 1
    assert runner.stop_calls == 1, "异常路径必须恰清理一次"


def test_main_stops_runner_once_when_step_fails(
    monkeypatch: pytest.MonkeyPatch, real_entry: types.ModuleType
) -> None:
    """main()：主循环 step 抛异常 → runner.stop 恰一次，原始异常继续抛出。"""
    runner = _EntryFakeRunner(step_error=RuntimeError("injected step failure"))

    with pytest.raises(RuntimeError, match="injected step failure"):
        _run_main_with_fake_runner(monkeypatch, real_entry, runner)

    assert runner.step_calls == 1
    assert runner.stop_calls == 1, "异常路径必须恰清理一次"


def test_main_chains_cleanup_error_and_keeps_original_error(
    monkeypatch: pytest.MonkeyPatch, real_entry: types.ModuleType
) -> None:
    """main()：清理失败不掩盖原始异常，清理异常作为 __cause__ 保留。"""
    runner = _EntryFakeRunner(
        start_error=RuntimeError("injected start failure"),
        stop_error=OSError("injected cleanup failure"),
    )

    with pytest.raises(RuntimeError, match="injected start failure") as excinfo:
        _run_main_with_fake_runner(monkeypatch, real_entry, runner)

    assert runner.stop_calls == 1
    assert isinstance(excinfo.value.__cause__, OSError)
    assert "injected cleanup failure" in str(excinfo.value.__cause__)


def test_main_prints_metrics_and_stops_once_on_normal_path(
    monkeypatch: pytest.MonkeyPatch,
    real_entry: types.ModuleType,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """main() 正常路径：stop 恰一次，且 metrics 仍打印到 stdout。"""
    runner = _EntryFakeRunner(done_after_steps=1)

    _run_main_with_fake_runner(monkeypatch, real_entry, runner)

    captured = capsys.readouterr()
    assert "总步数" in captured.out
    assert runner.stop_calls == 1



class TestRealRunnerR2Fix:
    """R2-03b/R2-06：真实入口请求来源与显式时域闭合。"""

    def test_ball_request_provenance_helper(self) -> None:
        from src.perception.types import BallEstimate
        from src.real.rm65 import real_runner as real_runner_module

        estimate = BallEstimate(
            sample_id=(4, 9),
            observed_at=0.2,
            state_at=0.25,
            position=np.array([0.0, 1.0, 0.0]),
            velocity=np.array([0.0, -3.0, 0.0]),
            source="filtered",
        )
        provenance = real_runner_module._ball_request_provenance(estimate)
        assert provenance["ball_sample_id"] == (4, 9)
        assert provenance["ball_observed_at"] == pytest.approx(0.2)
        assert provenance["ball_state_at"] == pytest.approx(0.25)
        assert provenance["ball_source"] == "filtered"
        empty = real_runner_module._ball_request_provenance(None)
        assert empty["ball_sample_id"] is None
        assert empty["ball_observed_at"] is None
        assert empty["ball_state_at"] is None
        assert empty["ball_source"] is None

    def test_runner_episode_uses_explicit_time_domain(self) -> None:
        runner = _build_test_runner()
        metrics = runner.run_episode(10)
        initial = metrics.get("initial_ball_estimate")
        assert isinstance(initial, dict)
        assert initial["sample_id"] is not None
        assert initial["source"] in {"filtered", "observed", "extrapolated", "truth"}
        assert int(initial["sample_id"][1]) >= 0
        assert float(initial["state_at"]) >= 0.0
        assert metrics.get("stop_reason") != "no_ball"

    def test_runner_episode_cold_start_reports_no_ball(self) -> None:
        """R2-06：无可用首帧映射/样本时冷启动保持合法 no_ball。"""
        runner = _build_test_runner(push_frames=False)
        metrics = runner.run_episode(5)
        assert metrics["stop_reason"] == "no_ball"
        assert metrics["total_steps"] == 0
    def test_runner_episode_reset_gated_source_same_time_domain(self) -> None:
        """R2-06：唯一 reset 后才交付完整 p/v 的 fake 源也走显式时域首快照。"""
        from src.perception.types import BallEstimate

        class _ResetGatedPerceiver:
            """唯一 reset 后才交付完整 p/v 的 fake 源（不伪造 reset 前快照）。"""

            def __init__(self) -> None:
                self.reset_count = 0
                self.queries: list[float] = []
                self._ready = False

            def reset(self) -> None:
                self.reset_count += 1
                self._ready = True

            def start_sensor(self) -> None:
                pass

            def stop_sensor(self) -> None:
                pass

            def observe(self, *, now: float) -> None:
                del now

            def estimate_at(self, state_at: float) -> BallEstimate | None:
                self.queries.append(float(state_at))
                if not self._ready:
                    return None
                return BallEstimate(
                    sample_id=(self.reset_count, 0),
                    observed_at=float(state_at),
                    state_at=float(state_at),
                    position=np.array([0.0, -1.5, 1.8]),
                    velocity=np.array([0.0, 2.0, 1.0]),
                    source="filtered",
                )

        runner = _build_test_runner(push_frames=False)
        fake = _ResetGatedPerceiver()
        runner._perceiver = fake
        metrics = runner.run_episode(3)

        # 活动入口只允许一次 reset；首快照与后续查询都在同一显式时域。
        assert fake.reset_count == 1
        initial = metrics.get("initial_ball_estimate")
        assert isinstance(initial, dict)
        assert initial["source"] == "filtered"
        assert initial["observed_at"] == pytest.approx(initial["state_at"])
        assert metrics.get("stop_reason") != "no_ball"
        assert fake.queries and all(value >= 0.0 for value in fake.queries)


    def test_start_request_carries_same_snapshot_provenance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R2-03b：RealRunner.start 的真实 PlanRequest 携带同一快照四标量。"""
        from types import SimpleNamespace

        from src.perception.types import BallEstimate
        from src.real.rm65 import real_runner as real_runner_module

        runner = _build_test_runner()
        estimate = BallEstimate(
            sample_id=(4, 9),
            observed_at=0.1,
            state_at=0.2,
            position=np.array([0.0, -1.5, 1.8]),
            velocity=np.array([0.0, 2.0, 1.0]),
            source="filtered",
        )
        monkeypatch.setattr(runner._perceiver, "observe", lambda *, now: None)
        monkeypatch.setattr(
            runner._perceiver, "estimate_at", lambda state_at: estimate
        )
        captured: dict[str, object] = {}

        def fake_replan(request: object, *_args: object, **_kwargs: object):
            captured["request"] = request
            return SimpleNamespace(
                ball_unreachable=False,
                k_hit_new=90,
                p_hit_new=estimate.position.copy(),
                v_ball_hit_new=estimate.velocity.copy(),
                n_des_new=np.array([0.0, -1.0, 0.0]),
                U_prev=np.zeros((1, 6)),
                U_buffer=np.zeros((3, 6)),
                horizon_plan=10,
                solver_ok=True,
            )

        monkeypatch.setattr(real_runner_module, "do_replan", fake_replan)
        runner.start()
        try:
            request = captured["request"]
            assert request.ball_sample_id == (4, 9)  # type: ignore[attr-defined]
            assert request.ball_observed_at == pytest.approx(0.1)  # type: ignore[attr-defined]
            assert request.ball_state_at == pytest.approx(0.2)  # type: ignore[attr-defined]
            assert request.ball_source == "filtered"  # type: ignore[attr-defined]
        finally:
            runner._replanner.stop()

    def test_submit_replan_request_carries_same_snapshot_provenance(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R2-03b：过期重提路径的 PlanRequest 携带同一快照四标量。"""
        from types import SimpleNamespace

        from src.perception.types import BallEstimate
        from src.real.rm65 import real_runner as real_runner_module

        runner = _build_test_runner()
        estimate = BallEstimate(
            sample_id=(4, 9),
            observed_at=0.1,
            state_at=0.2,
            position=np.array([0.0, -1.5, 1.8]),
            velocity=np.array([0.0, 2.0, 1.0]),
            source="filtered",
        )
        monkeypatch.setattr(runner._perceiver, "observe", lambda *, now: None)
        monkeypatch.setattr(
            runner._perceiver, "estimate_at", lambda state_at: estimate
        )
        monkeypatch.setattr(
            real_runner_module,
            "do_replan",
            lambda request, *_args, **_kwargs: SimpleNamespace(
                ball_unreachable=False,
                k_hit_new=90,
                p_hit_new=estimate.position.copy(),
                v_ball_hit_new=estimate.velocity.copy(),
                n_des_new=np.array([0.0, -1.0, 0.0]),
                U_prev=np.zeros((1, 6)),
                U_buffer=np.zeros((3, 6)),
                horizon_plan=10,
                solver_ok=True,
            ),
        )
        runner.start()
        submitted: list[object] = []
        runner._replanner.stop()
        runner._replanner = SimpleNamespace(submit=submitted.append)
        runner._step_count = 7
        runner._submit_replan(estimate)
        request = submitted[0]
        assert request.ball_sample_id == (4, 9)  # type: ignore[attr-defined]
        assert request.ball_observed_at == pytest.approx(0.1)  # type: ignore[attr-defined]
        assert request.ball_state_at == pytest.approx(0.2)  # type: ignore[attr-defined]
        assert request.ball_source == "filtered"  # type: ignore[attr-defined]


class TestRealRunnerR3Fix:
    """R3-03：真实入口显式单调钟边界与真实不可用原因转发。

    与主代理 fake 级合同测试互补：这里走真实生产调用点
    ``RealRunner.run_episode`` → ``PerceptionAdapter`` → ``BallPerceiver`` →
    ``SimulatedBallSensor``，只替换 MPC、可控时钟与安全 monitor 放行桩
    （SafetyAdapter 接线与执行器保留），不手填任何感知属性。
    """

    def test_runner_episode_reads_actual_now_at_each_boundary(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """R3-03：run_episode 每个物理边界读取真实时刻，不用 offset+n·dt。"""
        from src.ilqt.mpc_controller import MPCStepResult
        from src.real.ball_sensor import SimulatedBallSensor
        from src.real.rm65 import real_runner as real_runner_module

        clock = [100.0]

        def fake_monotonic() -> float:
            return float(clock[0])

        # 只替换时钟与安全 monitor：真实 RealRunner/EpisodeRunner/传感器/
        # 感知器/适配器/执行器保留；真实生产代码在调用边界取时刻。
        monkeypatch.setattr(
            real_runner_module.time, "monotonic", fake_monotonic
        )
        runner = _build_test_runner()

        class _AlwaysSafeMonitor:
            """安全放行桩：本测试只验证时间语义，不触发真实阈值判定。"""

            def is_safe(
                self,
                arm_state: np.ndarray,
                u_cmd: np.ndarray,
                *,
                tcp_speed: float = 0.0,
            ) -> bool:
                del arm_state, u_cmd, tcp_speed
                return True

        # 阈值行为由既有安全测试覆盖；这里替换 monitor 以避免关节速度
        # 阈值提前终止，从而覆盖首读之后的逐帧真实时刻读取。
        runner._safety = _AlwaysSafeMonitor()  # type: ignore[attr-defined]
        sensor = runner._perceiver._sensor
        assert isinstance(sensor, SimulatedBallSensor)

        # 记录真实 BallPerceiver 收到的 observe/query 时刻（转发而非手填）。
        observes: list[float] = []
        queries: list[float] = []
        original_observe = runner._perceiver.observe
        original_estimate_at = runner._perceiver.estimate_at

        def recording_observe(*, now: float) -> None:
            observes.append(float(now))
            original_observe(now=now)

        def recording_estimate_at(state_at: float):
            queries.append(float(state_at))
            return original_estimate_at(state_at)

        monkeypatch.setattr(runner._perceiver, "observe", recording_observe)
        monkeypatch.setattr(
            runner._perceiver, "estimate_at", recording_estimate_at
        )

        new_sample_at = 100.02
        ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)
        ball_vel = np.array([0.0, 2.0, 1.0], dtype=np.float64)

        class _RecordingMPC:
            """仅替换控制器：记录交付的球估计，并在首规划内推进真实时钟。"""

            instances: ClassVar[list[_RecordingMPC]] = []

            def __init__(self, *_args: object, **_kwargs: object) -> None:
                self.start_estimates: list[object] = []
                self.step_estimates: list[object] = []
                self.done = False
                # S1：真实入口只传 now_provider，不再向 MPC 反查 config.dt。
                _RecordingMPC.instances.append(self)

            def start(
                self,
                ball_pos_: np.ndarray,
                ball_vel_: np.ndarray,
                arm_state: np.ndarray,
                *,
                ball_estimate: object = None,
            ) -> None:
                del ball_pos_, ball_vel_, arm_state
                self.start_estimates.append(ball_estimate)
                # 首规划期间：新合法样本到达，真实时钟推进到该样本时刻。
                clock[0] = new_sample_at
                sensor.push(ball_pos + ball_vel * 0.02, new_sample_at)

            def step(
                self,
                ball_pos_: np.ndarray,
                ball_vel_: np.ndarray,
                arm_state: np.ndarray,
                *,
                ball_estimate: object = None,
            ) -> object:
                del ball_pos_, ball_vel_
                self.step_estimates.append(ball_estimate)
                # 后续每个物理步推进真实时钟，验证逐帧读取用当时真实时刻。
                clock[0] = round(clock[0] + DT, 6)
                # 位置保持指令更贴近真实执行语义（FakeRobot 以
                # (q_desired - q)/dt 计算 qdot）；不修改任何安全阈值。
                hold_q = np.asarray(arm_state[:6], dtype=np.float64).copy()
                return MPCStepResult(u_cmd=hold_q, phase="far", k_hit=10)

            def stop(self) -> None:
                pass

        monkeypatch.setattr(
            "src.ilqt.mpc_controller.MPCController", _RecordingMPC
        )
        _RecordingMPC.instances.clear()

        metrics = runner.run_episode(2)
        assert len(_RecordingMPC.instances) == 1
        mpc = _RecordingMPC.instances[0]

        # 修复前 step0 用 offset+0·dt=100.0 读取，而新样本 100.02 已接纳，
        # 查询早于最新观测 → no_ball 零执行；修复后首估计可用且正常执行。
        assert metrics["stop_reason"] != "no_ball"
        assert metrics["total_steps"] == 2
        assert len(mpc.start_estimates) == 1
        assert mpc.start_estimates[0] is not None
        assert len(mpc.step_estimates) == 2
        assert all(estimate is not None for estimate in mpc.step_estimates)

        # run_episode 首个 observe/estimate_at 与随后逐物理步同一真实时钟源。
        assert observes[0] == pytest.approx(100.0)
        assert queries[0] == pytest.approx(100.0)
        # step0 边界：真实时刻已是 100.02（新样本到达后），不是 100.0。
        assert observes[1] == pytest.approx(new_sample_at)
        assert queries[1] == pytest.approx(new_sample_at)
        # step1 边界：假 MPC 在 step0 推进 DT 后的真实时刻。
        assert observes[2] == pytest.approx(new_sample_at + DT)
        assert queries[2] == pytest.approx(new_sample_at + DT)
        # BallPerceiver 接收时间：最后一条新样本的真实接收时刻是 100.02
        # （无需重复样本不刷新接收时刻），来自真实边界而非伪匀步时钟。
        assert runner._perceiver.last_received_at == pytest.approx(new_sample_at)

    @pytest.mark.parametrize(
        ("mode", "expected_reason"),
        [
            ("stopped", "sensor_not_running"),
            ("mapping_unknown", "time_mapping_unknown"),
        ],
    )
    def test_adapter_forwards_unavailable_reason_into_metrics(
        self, mode: str, expected_reason: str
    ) -> None:
        """R3-03：真实 Adapter 把源不可用原因原样交给 timed 记录。"""
        from src.ilqt.plan_timing import TimingExperimentSpec
        from src.real.ball_perceiver import BallPerceiver
        from src.real.ball_sensor import SimulatedBallSensor
        from src.real.perception_adapter import PerceptionAdapter
        from tests.test_perception_timed_start import (
            _make_factory,
            _make_timed_runner,
        )
        from tests.test_timed_episode import _TimedFakeMpc

        sensor = SimulatedBallSensor()
        device_time_offset: float | None = 0.0
        if mode == "mapping_unknown":
            # 传感器运行但设备时间→回合时域映射未知：真实源原因不可伪装。
            sensor.start()
            device_time_offset = None
        perceiver = BallPerceiver(
            sensor,
            dt=DT,
            device_time_offset=device_time_offset,
            position_frame="world",
        )
        adapter = PerceptionAdapter(perceiver)
        runner, _executor, _safety = _make_timed_runner(adapter)
        timing = TimingExperimentSpec(
            prepare_wait_s=None,
            first_response_delay_s=0.2,
            replan_delay_cycle_s=(0.0,),
            exhaustion_policy="jt",
        )
        metrics = runner.run_timed(
            first_response_factory=_make_factory([], _TimedFakeMpc(), 0.2),
            timing=timing,
            serve_runtime_s=None,
            observation_steps=10,
            main_cutoff_step=40,
            dt=0.1,
            plan_deadline_step=40,
        )
        # 真实适配器只读转发源原因，不写成 initial_estimate_requires_serving。
        assert metrics["stop_reason"] == "no_usable_initial_plan"
        facts = metrics["timing_initial_estimate"]
        assert facts["first_estimate_available"] is False
        assert facts["unavailable_reason"] == expected_reason
        # 与真实感知器当前事实一致（同一源，不是测试另填的字符串）。
        assert adapter.unavailable_reason == expected_reason
        if mode == "stopped":
            sensor.stop()
