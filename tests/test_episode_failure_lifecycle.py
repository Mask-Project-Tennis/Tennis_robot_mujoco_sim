"""B4/S11：回合软 deadline、失败状态归一与 attempt 记录测试。

覆盖 S11/C-002（软 deadline 协作退出 / 失败状态分级 / 运行期异常可见）：
- ``EpisodeRunner`` 三个协作检查点、超时属性与 ``stop_reason="timeout"``、
  正常路径 metrics 键集不变、``BaseException`` 原对象重抛且只 stop 一次；
- ``finalize_execution_status`` 失败优先级（hard safety → cancelled → timed_out
  → 运行期异常 → completed）与 ``status`` 映射；
- ``_resolve_failure_reason`` 对 timeout/cancelled/planner_error 的误判修复；
- ``build_attempt_record`` / ``write_attempt_record`` 的 schema、原子写与异常传播；
- ``run_v12_episode_impl`` 软 deadline 解析（显式参数 / 环境变量 / 非法值）
  与评价分支超时短路（不进入 recovery / 证据采集 / 评分）。

全部用例不跑真实回合：runner 与 impl 均用替身 + monkeypatch，其中检查点时序
通过替换 runner 模块的 ``time`` 时钟确定触发（不使用 sleep 轮询，不杀线程）。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt import episode_runner as episode_runner_module
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.step_context import ExecutionTarget
from src.perception.types import BallEstimate
from src.sim.configuration.types import ResolvedV12Config
from src.sim.episode import execution as execution_module
from src.sim.episode.execution import (
    _resolve_deadline_monotonic,
    run_v12_episode_impl,
)
from src.sim.episode.results import (
    CANCELLED_STOP_REASON,
    EPISODE_ERROR_STOP_REASON,
    PLANNER_ERROR_STOP_REASON,
    TIMED_OUT_STOP_REASON,
    _resolve_failure_reason,
    build_attempt_record,
    finalize_execution_status,
    write_attempt_record,
)
from src.sim.episode_runtime import EpisodeBudgetFacts

_NU = 6


# ──────────────────────────────────────────────────────────────────────
# runner 替身与时钟注入
# ──────────────────────────────────────────────────────────────────────
class _FakeMPC:
    """最小 MPC 替身：记录 start/step/stop 调用，可配置第几步 done。"""

    def __init__(self, done_after_steps: int = 5) -> None:
        self._done_after = done_after_steps
        self._done = False
        self.step_calls = 0
        self.stop_calls = 0
        self.started = 0

    def start(self, ball_pos: np.ndarray, ball_vel: np.ndarray, arm_state: np.ndarray, *, ball_estimate: object | None = None) -> None:
        self.started += 1

    def step(self, ball_pos: np.ndarray, ball_vel: np.ndarray, arm_state: np.ndarray, *, ball_estimate: object | None = None, physical_step: int | None = None) -> MPCStepResult:
        # B2/S7：Runner 在明确仿真步长时显式传物理边界。
        self.physical_steps = getattr(self, "physical_steps", []) + [physical_step]
        self.step_calls += 1
        if self.step_calls >= self._done_after:
            self._done = True
        return MPCStepResult(
            u_cmd=np.zeros(_NU),
            phase="far",
            k_hit=10,
            execution_target=ExecutionTarget(
                k_hit=10,
                p_hit=np.array([0.40, 0.20, 0.80], dtype=np.float64),
                n_des=np.array([0.0, 1.0, 0.0], dtype=np.float64),
            ),
        )

    def stop(self) -> None:
        self.stop_calls += 1

    @property
    def done(self) -> bool:
        return self._done


class _RaisingStepMPC(_FakeMPC):
    """step 抛指定异常（模拟运行期错误）。"""

    def __init__(self, exc: BaseException, *, stop_exc: BaseException | None = None) -> None:
        super().__init__()
        self._exc = exc
        self._stop_exc = stop_exc

    def step(self, ball_pos: np.ndarray, ball_vel: np.ndarray, arm_state: np.ndarray, *, ball_estimate: object | None = None, physical_step: int | None = None) -> MPCStepResult:
        raise self._exc

    def stop(self) -> None:
        self.stop_calls += 1
        if self._stop_exc is not None:
            raise self._stop_exc


class _FakePerception:
    """最小感知替身：返回零球态。"""

    def get_ball_state(self, step: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.zeros(3)

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        """接纳本步观测（测试替身：无滤波，只记录步/时刻）。"""
        del step, now

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """返回纯读估计（测试替身：把固定球态映射为 BallEstimate）。"""
        state = self.get_ball_state(step=step)
        if state is None:
            return None
        position, velocity = state
        return BallEstimate(
            sample_id=(0, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.asarray(position, dtype=np.float64).copy(),
            velocity=np.asarray(velocity, dtype=np.float64).copy(),
            source="truth",
        )

    def reset(self) -> None:
        """空操作。"""


class _FakeExecutor:
    """最小执行器替身：记录执行过的控制。"""

    def __init__(self) -> None:
        self.executed: list[np.ndarray] = []
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(12)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.executed.append(np.asarray(u_cmd).copy())


class _FakeSafety:
    """最小安全替身：总是放行。"""

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        return u_cmd, True


def _make_runner(
    *,
    mpc: Any | None = None,
    pre_plan_hooks: tuple[Any, ...] = (),
    on_unsafe_hooks: tuple[Any, ...] = (),
) -> tuple[EpisodeRunner, Any, _FakeExecutor]:
    """构造 EpisodeRunner（全替身）并返回 (runner, mpc, executor)。"""
    mpc_instance = _FakeMPC() if mpc is None else mpc
    executor = _FakeExecutor()
    runner = EpisodeRunner(
        mpc=mpc_instance,
        perception=_FakePerception(),
        safety=_FakeSafety(),
        executor=executor,
        pre_plan_hooks=pre_plan_hooks,
        on_unsafe_hooks=on_unsafe_hooks,
    )
    return runner, mpc_instance, executor


def _install_clock(monkeypatch: pytest.MonkeyPatch, values: list[float]) -> list[float]:
    """替换 runner 模块的 time 时钟：按序返回固定值，并记录调用次数。

    只替换 ``episode_runner`` 模块级 ``time`` 引用（不动全局 ``time`` 模块），
    检查点因此确定触发；``perf_counter`` 透传真实实现（仅用于首规划计时）。
    """
    sequence = iter(values)
    calls: list[float] = []

    def _monotonic() -> float:
        calls.append(1.0)
        try:
            return next(sequence)
        except StopIteration as exc:  # pragma: no cover - 断言触发时给出明确原因
            raise AssertionError("deadline 检查点调用次数超出预期") from exc

    fake_time = SimpleNamespace(monotonic=_monotonic, perf_counter=time.perf_counter)
    monkeypatch.setattr(episode_runner_module, "time", fake_time)
    return calls


# ──────────────────────────────────────────────────────────────────────
# S11-1：runner 三个协作检查点
# ──────────────────────────────────────────────────────────────────────
class TestRunnerDeadlineCheckpoints:
    """协作边界到期时不执行任何步，且只在该分支追加 timed_out。"""

    def test_checkpoint_after_first_plan(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """检查点 1（首规划返回后）到期：不进入主循环、不执行。"""
        runner, mpc, executor = _make_runner()
        calls = _install_clock(monkeypatch, [10.0])

        metrics = runner.run(max_steps=0, deadline_monotonic=5.0)

        assert len(calls) == 1
        assert runner.timed_out is True
        assert metrics["stop_reason"] == "timeout"
        assert metrics["timed_out"] is True
        assert metrics["total_steps"] == 0
        assert metrics["safe_steps"] == 0
        assert mpc.step_calls == 0
        assert executor.executed == []
        assert mpc.stop_calls == 1
        assert "safety_stop_count" not in metrics

    def test_checkpoint_at_loop_top(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """检查点 2（主循环顶）到期：不读感知、不规划、不执行。"""
        pre_plan_calls: list[int] = []
        runner, mpc, executor = _make_runner(
            pre_plan_hooks=(lambda ctx: pre_plan_calls.append(ctx.step_count),)
        )
        calls = _install_clock(monkeypatch, [0.0, 10.0])

        metrics = runner.run(max_steps=10, deadline_monotonic=5.0)

        assert len(calls) == 2
        assert runner.timed_out is True
        assert metrics["stop_reason"] == "timeout"
        assert metrics["timed_out"] is True
        assert metrics["total_steps"] == 0
        assert pre_plan_calls == []
        assert mpc.step_calls == 0
        assert executor.executed == []

    def test_checkpoint_before_mpc_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """检查点 3（pre_plan 后、mpc.step 前）到期：不产生半步控制。"""
        pre_plan_calls: list[int] = []
        runner, mpc, executor = _make_runner(
            pre_plan_hooks=(lambda ctx: pre_plan_calls.append(ctx.step_count),)
        )
        # S2 新增检查点 0（mpc.start 前）后再多消耗一次时钟读数；序列保持
        # “前四个边界均未到期、pre_plan 执行后到期”的原语义。
        calls = _install_clock(monkeypatch, [0.0, 0.0, 0.0, 0.0, 10.0])

        metrics = runner.run(max_steps=10, deadline_monotonic=5.0)

        assert len(calls) == 5
        assert runner.timed_out is True
        assert pre_plan_calls == [0]
        assert mpc.step_calls == 0
        assert executor.executed == []
        assert metrics["total_steps"] == 0
        assert metrics["safe_steps"] == 0
        assert metrics["stop_reason"] == "timeout"
        assert "safety_stop_count" not in metrics

    def test_no_deadline_never_calls_clock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """无 deadline 时不调用 monotonic，正常路径 metrics 键集不变（S3）。

        S3 删除控制器签名探测后，估计模式由真实快照/ provider 来源决定；
        本用例的 fake provider 提供观测快照，既有 ``initial_ball_estimate``
        证据键按原语义出现，其余键与顺序断言保持。
        """
        calls = _install_clock(monkeypatch, [])
        runner, mpc, executor = _make_runner(mpc=_FakeMPC(done_after_steps=3))

        # B1/S1 + B2/S7：普通 run 需要显式执行环境步长来给 n>0 的球读取定时刻。
        metrics = runner.run(max_steps=10, simulation_dt=0.005)

        assert calls == []
        assert runner.timed_out is False
        assert set(metrics) == {
            "total_steps",
            "safe_steps",
            "mpc_done",
            "first_plan_ms",
            "stop_reason",
            "unsafe",
            "initial_ball_estimate",
        }
        assert metrics["stop_reason"] == "mpc_done"
        assert metrics["total_steps"] == 3
        assert metrics["safe_steps"] == 3
        assert len(executor.executed) == 3
        assert mpc.stop_calls == 1


# ──────────────────────────────────────────────────────────────────────
# S11-2：运行期异常原对象重抛、stop 至多一次
# ──────────────────────────────────────────────────────────────────────
class TestRunnerExceptionPassthrough:
    """BaseException 路径不得吞异常、不得重复 stop。"""

    def test_original_exception_reraised_and_stop_once(self) -> None:
        """step 抛 RuntimeError → 原对象重抛，mpc.stop 恰好一次。"""
        original = RuntimeError("step 失败")
        runner, mpc, executor = _make_runner(mpc=_RaisingStepMPC(original))

        with pytest.raises(RuntimeError) as excinfo:
            runner.run(max_steps=5)

        assert excinfo.value is original
        assert mpc.stop_calls == 1
        assert executor.executed == []

    def test_stop_failure_does_not_mask_original_exception(self) -> None:
        """stop() 自身抛错时只记录日志，原始异常仍然重抛。"""
        original = RuntimeError("step 失败")
        runner, mpc, _executor = _make_runner(
            mpc=_RaisingStepMPC(original, stop_exc=ValueError("stop 失败"))
        )

        with pytest.raises(RuntimeError) as excinfo:
            runner.run(max_steps=5)

        assert excinfo.value is original
        assert mpc.stop_calls == 1


# ──────────────────────────────────────────────────────────────────────
# S11-3：finalize_execution_status 失败优先级与 status 映射
# ──────────────────────────────────────────────────────────────────────
class TestFinalizeExecutionStatus:
    """四值优先级 + status 仅 completed→"ok" 的映射合同。"""

    def test_clean_run_is_completed(self) -> None:
        """无失败事实 → completed / ok / stop_reason None，且无 execution_error 键。"""
        status = finalize_execution_status(
            {"total_steps": 10, "safe_steps": 5, "stop_reason": "mpc_done"}
        )

        assert status == {
            "execution_outcome": "completed",
            "status": "ok",
            "execution_stop_reason": None,
        }

    def test_timed_out_param_maps_to_wall_timeout(self) -> None:
        """显式 timed_out=True → timed_out / error / wall_timeout。"""
        status = finalize_execution_status({"total_steps": 3, "safe_steps": 2}, timed_out=True)

        assert status["execution_outcome"] == "timed_out"
        assert status["status"] == "error"
        assert status["execution_stop_reason"] == TIMED_OUT_STOP_REASON

    def test_timed_out_from_run_metrics_key(self) -> None:
        """run_metrics["timed_out"]=True 同样归一（runner 只在该分支追加键）。"""
        status = finalize_execution_status(
            {"total_steps": 0, "safe_steps": 0, "timed_out": True}
        )

        assert status["execution_outcome"] == "timed_out"
        assert status["execution_stop_reason"] == "wall_timeout"

    def test_cancelled_maps_to_cancelled(self) -> None:
        """外部取消 → cancelled / cancelled。"""
        status = finalize_execution_status({"total_steps": 4, "safe_steps": 1}, cancelled=True)

        assert status["execution_outcome"] == "cancelled"
        assert status["status"] == "error"
        assert status["execution_stop_reason"] == CANCELLED_STOP_REASON

    def test_hard_safety_has_priority(self) -> None:
        """hard safety（禁止接触证据）优先于 timeout/cancelled → failed。"""
        safety_evidence = {
            "applicability": "applicable",
            "observed_forbidden_contact_steps": 2,
            "sampling_complete": True,
        }
        status = finalize_execution_status(
            {"total_steps": 5, "safe_steps": 3, "timed_out": True, "cancelled": True},
            safety_evidence=safety_evidence,
            timed_out=True,
            cancelled=True,
        )

        assert status["execution_outcome"] == "failed"
        assert status["status"] == "error"
        assert status["execution_stop_reason"] == "observed_forbidden_contact"

    def test_execution_error_maps_to_failed_planner_error(self) -> None:
        """运行期异常 → failed / planner_error，并返回 execution_error 键。"""
        status = finalize_execution_status(
            {"total_steps": 2, "safe_steps": 1}, execution_error="RuntimeError: boom"
        )

        assert status["execution_outcome"] == "failed"
        assert status["status"] == "error"
        assert status["execution_stop_reason"] == PLANNER_ERROR_STOP_REASON
        assert status["execution_error"] == "RuntimeError: boom"

    def test_planner_error_metrics_key_is_used(self) -> None:
        """run_metrics["planner_error"] 可替代显式 execution_error 参数。"""
        status = finalize_execution_status(
            {"total_steps": 2, "safe_steps": 1, "planner_error": "ValueError: bad"}
        )

        assert status["execution_outcome"] == "failed"
        assert status["execution_error"] == "ValueError: bad"

    @pytest.mark.parametrize(
        ("kwargs", "expected_outcome"),
        [
            ({"cancelled": True, "timed_out": True}, "cancelled"),
            ({"timed_out": True, "execution_error": "RuntimeError: x"}, "timed_out"),
        ],
    )
    def test_non_safety_priority_order(self, kwargs: dict[str, Any], expected_outcome: str) -> None:
        """非安全失败优先级：cancelled > timed_out > 运行期异常。"""
        status = finalize_execution_status({"total_steps": 1, "safe_steps": 0}, **kwargs)

        assert status["execution_outcome"] == expected_outcome


# ──────────────────────────────────────────────────────────────────────
# S11-4：_resolve_failure_reason 误判修复
# ──────────────────────────────────────────────────────────────────────
class TestResolveFailureReason:
    """timeout/cancelled/planner_error 不得落成 ball_state_unavailable。"""

    def test_timeout_stop_reason_is_not_ball_state_unavailable(self) -> None:
        """提前退出（safe_steps<total_steps）时 stop_reason="timeout" → wall_timeout。"

        旧实现会因提前退出判成 ball_state_unavailable，S11 修复后必须是
        wall_timeout（这是 deadline 分支的真实语义）。
        """
        reason = _resolve_failure_reason(
            run_metrics={"total_steps": 100, "safe_steps": 40, "stop_reason": "timeout"},
            ball_unreachable=False,
            stop_reason="timeout",
        )

        assert reason == TIMED_OUT_STOP_REASON

    def test_execution_stop_reason_wall_timeout_passthrough(self) -> None:
        """finalize 归一后的 wall_timeout 原样透传。"""
        reason = _resolve_failure_reason(
            run_metrics={"total_steps": 100, "safe_steps": 40},
            ball_unreachable=False,
            stop_reason=None,
            execution_stop_reason=TIMED_OUT_STOP_REASON,
        )

        assert reason == TIMED_OUT_STOP_REASON

    def test_cancelled_and_planner_error(self) -> None:
        """cancelled/planner_error 分别直出规范原因。"""
        cancelled = _resolve_failure_reason(
            run_metrics={"total_steps": 10, "safe_steps": 1},
            ball_unreachable=False,
            stop_reason=None,
            execution_stop_reason=CANCELLED_STOP_REASON,
        )
        planner = _resolve_failure_reason(
            run_metrics={"total_steps": 10, "safe_steps": 1, "planner_error": "RuntimeError: x"},
            ball_unreachable=False,
            stop_reason=None,
        )

        assert cancelled == CANCELLED_STOP_REASON
        assert planner == PLANNER_ERROR_STOP_REASON

    def test_normal_early_exit_still_ball_state_unavailable(self) -> None:
        """未归类的提前退出（如 no_ball）仍保留旧口径。"""
        reason = _resolve_failure_reason(
            run_metrics={"total_steps": 10, "safe_steps": 1, "stop_reason": "no_ball"},
            ball_unreachable=False,
            stop_reason="no_ball",
        )

        assert reason == "ball_state_unavailable"


# ──────────────────────────────────────────────────────────────────────
# S11-5：attempt 记录结构、原子写与异常传播
# ──────────────────────────────────────────────────────────────────────
class TestAttemptRecord:
    """build_attempt_record/write_attempt_record 的 schema 与原子性。"""

    def test_build_record_schema_and_extra_guard(self) -> None:
        """schema 固定、字段 JSON 原生，extra 不得覆盖既有字段。"""
        record = build_attempt_record(
            outcome="failed",
            failure_reason="artifact_write",
            error="OSError: disk full",
            traceback="Traceback ...",
            artifacts_available=False,
            artifact_committed=False,
            generation_id=3,
            extra={"schema": "覆盖失败", "robot_id": "unitree_r1d"},
        )

        assert record["schema"] == "r1d_episode_attempt_v1"
        assert record["outcome"] == "failed"
        assert record["failure_reason"] == "artifact_write"
        assert record["error"] == "OSError: disk full"
        assert record["artifacts_available"] is False
        assert record["artifact_committed"] is False
        assert record["generation_id"] == 3
        assert record["robot_id"] == "unitree_r1d"
        assert record["written_utc"].endswith("+00:00")

    def test_write_record_atomic_roundtrip(self, tmp_path: Path) -> None:
        """写入后可直接 JSON 读取且无临时文件残留；父目录自动创建。"""
        target = tmp_path / "nested" / "execution_failure.json"
        record = build_attempt_record(
            outcome="failed",
            failure_reason="run_v12_episode",
            error="RuntimeError: boom",
            traceback=None,
            artifacts_available=False,
            artifact_committed=False,
        )

        write_attempt_record(target, record)

        assert json.loads(target.read_text(encoding="utf-8")) == record
        leftovers = [path.name for path in target.parent.iterdir() if path.name != target.name]
        assert leftovers == []

    def test_write_record_oserror_propagates_and_cleans_tmp(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """os.replace 失败时抛 OSError、清理临时文件、不留下半成品目标。"""
        target = tmp_path / "attempt.json"
        record = {"schema": "r1d_episode_attempt_v1"}

        def _boom(_src: str, _dst: str) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(os, "replace", _boom)

        with pytest.raises(OSError, match="disk full"):
            write_attempt_record(target, record)

        assert not target.exists()
        assert list(tmp_path.glob(".attempt.json.*.tmp")) == []


# ──────────────────────────────────────────────────────────────────────
# S11-6：软 deadline 解析（显式参数 / 环境变量 / 非法值）
# ──────────────────────────────────────────────────────────────────────
class TestResolveDeadlineMonotonic:
    """显式参数优先于环境变量；非法值必须报错而非静默忽略。"""

    def test_explicit_seconds_returns_future_monotonic(self) -> None:
        """显式 30s → 约 now+30（不被环境变量覆盖）。"""
        before = time.monotonic()

        deadline = _resolve_deadline_monotonic(30.0, environ={"R1D_SOFT_DEADLINE_S": "1.0"})

        assert deadline is not None
        assert before + 29.0 <= deadline <= time.monotonic() + 31.0

    def test_env_var_is_used_when_explicit_missing(self) -> None:
        """未显式传入时读 R1D_SOFT_DEADLINE_S。"""
        before = time.monotonic()

        deadline = _resolve_deadline_monotonic(None, environ={"R1D_SOFT_DEADLINE_S": " 12.5 "})

        assert deadline is not None
        assert before + 11.5 <= deadline <= time.monotonic() + 13.5

    @pytest.mark.parametrize("environ", [{}, {"R1D_SOFT_DEADLINE_S": ""}, {"R1D_SOFT_DEADLINE_S": "  "}])
    def test_missing_or_blank_env_means_no_deadline(self, environ: dict[str, str]) -> None:
        """缺失/空白环境变量 → None（不启用软 deadline）。"""
        assert _resolve_deadline_monotonic(None, environ=environ) is None

    @pytest.mark.parametrize(
        "raw",
        ["abc", "0", "-1.0", "nan", "inf", "-inf"],
    )
    def test_invalid_env_value_raises_valueerror(self, raw: str) -> None:
        """非法文本/非正数/非有限值必须 ValueError。"""
        with pytest.raises(ValueError):
            _resolve_deadline_monotonic(None, environ={"R1D_SOFT_DEADLINE_S": raw})

    def test_invalid_env_ignored_when_explicit_given(self) -> None:
        """显式参数优先：环境变量非法也不影响显式路径。"""
        deadline = _resolve_deadline_monotonic(1.0, environ={"R1D_SOFT_DEADLINE_S": "abc"})

        assert deadline is not None
        assert deadline - time.monotonic() <= 1.0


# ──────────────────────────────────────────────────────────────────────
# S11-7：run_v12_episode_impl 软 deadline 与评价分支短路
# ──────────────────────────────────────────────────────────────────────
def _resolved_config() -> ResolvedV12Config:
    """构造最小合法 ResolvedV12Config（仅供 impl 编排测试，不参与真实解析）。"""
    return ResolvedV12Config(
        robot_id="rm65",
        task_mode="legacy_cli",
        robot_profile_path=None,
        runtime_path=None,
        racket_path=None,
        task_path=None,
        dt=0.005,
        seed=0,
        actuator_mode="torque",
        feedforward=None,
        kp=None,
        kd=None,
        ablation_mode="full",
        solver_backend="cpp",
        solver_config={"backend": "cpp"},
        mpc_config={"total_horizon": 10},
        cost_config={},
        perception_config={},
        hitting_config={},
        scene_config={},
        serve_config={"mode": "serve_box", "ball_speed": 7.0},
        target_center=np.zeros(3),
        target_offset=0.1,
        workspace_radius=0.8,
        output_dir=Path("results/test"),
        viewer=False,
        no_plot=True,
        sources={},
        explicit_options=frozenset(),
    )


class _ImplHarness:
    """run_v12_episode_impl 的替身装配：记录 runner/build_result 入参。"""

    def __init__(self) -> None:
        self.run_kwargs: dict[str, Any] = {}
        self.build_kwargs: dict[str, Any] = {}
        self.run_post_hit_calls = 0
        self.sentinel = object()
        self.prep = SimpleNamespace(
            hit_info=object(),
            physics_snapshot=None,
            total_steps=7,
            # S2：编排只消费预算事实投影；替身保持 total_steps == B 的生产形状。
            budget=EpisodeBudgetFacts(
                total_horizon=7,
                follow_through_steps=0,
                requested_cap=None,
                main_steps=7,
                legacy_early_max_steps=7,
            ),
            limits=SimpleNamespace(terminal_exempt_steps=2),
            # B2/S7：impl 用显式执行步长构造普通 run 的时间输入。
            execution=SimpleNamespace(
                dt=0.005, get_arm_state=lambda: np.zeros(12)
            ),
        )
        self.assembly = SimpleNamespace(
            safety=SimpleNamespace(k_hit_remaining=0, emergency_stop_count=None),
            runner=SimpleNamespace(run=self._run),
            contact_observer=None,
        )

    def _run(
        self,
        *,
        max_steps: int,
        deadline_monotonic: float | None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        self.run_kwargs = {
            "max_steps": max_steps,
            "deadline_monotonic": deadline_monotonic,
            **kwargs,
        }
        return {"timed_out": True, "total_steps": 0, "safe_steps": 0, "stop_reason": "timeout"}

    def _build(self, **kwargs: Any) -> object:
        self.build_kwargs = kwargs
        return self.sentinel


def _install_impl_fakes(
    monkeypatch: pytest.MonkeyPatch, harness: _ImplHarness, *, timed_out: bool
) -> None:
    """替换 impl 的准备/装配/击打后阶段，禁止进入未预期的重逻辑。"""
    monkeypatch.setattr(
        execution_module, "prepare_episode", lambda config, **kwargs: harness.prep
    )
    monkeypatch.setattr(
        execution_module, "assemble_episode", lambda prep, **kwargs: harness.assembly
    )
    monkeypatch.setattr(execution_module, "build_result", harness._build)

    def _forbidden_recovery(**kwargs: Any) -> Any:
        raise AssertionError("软超时/非评价分支不得进入恢复保持")

    monkeypatch.setattr(execution_module, "run_recovery_hold", _forbidden_recovery)
    monkeypatch.setattr(
        execution_module,
        "evidence_module",
        SimpleNamespace(
            capture_evaluation_evidence=lambda **kwargs: (_ for _ in ()).throw(
                AssertionError("软超时分支不得采集评价证据")
            )
        ),
    )
    monkeypatch.setattr(
        execution_module,
        "scoring_module",
        SimpleNamespace(
            evaluate_evidence=lambda *args, **kwargs: (_ for _ in ()).throw(
                AssertionError("软超时分支不得评分")
            )
        ),
    )


class TestRunV12EpisodeImplDeadline:
    """impl 层软 deadline 传参与评价分支超时短路。"""

    def test_evaluation_timed_out_short_circuits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """超时 + 评价：runner 收到 deadline，跳过恢复/证据/评分。"""
        harness = _ImplHarness()
        _install_impl_fakes(monkeypatch, harness, timed_out=True)

        result = run_v12_episode_impl(
            _resolved_config(),
            evaluation_protocol=SimpleNamespace(total_steps=5, k_hit_remaining=99),
            soft_deadline_s=30.0,
        )

        assert result is harness.sentinel
        assert harness.run_kwargs["max_steps"] == 5
        # B2/S7：普通 run 现在显式声明执行环境步长，不再依赖私有反查。
        assert harness.run_kwargs["simulation_dt"] == 0.005
        deadline = harness.run_kwargs["deadline_monotonic"]
        assert deadline is not None
        assert 20.0 <= deadline - time.monotonic() <= 31.0
        # 评价模式显式禁用终段豁免
        assert harness.assembly.safety.k_hit_remaining == 99
        run_metrics = harness.build_kwargs["run_metrics"]
        assert run_metrics["evaluation_skipped_reason"] == "wall_timeout"
        assert harness.build_kwargs["evaluation"] is None
        assert harness.build_kwargs["evaluation_evidence"] is None
        assert harness.build_kwargs["post_hit_steps"] == 0
        assert harness.build_kwargs["post_hit_skipped_reason"] == "timeout"
        assert harness.build_kwargs["safety_evidence"] is None
        assert harness.build_kwargs["physics_snapshot"] is None
        assert np.array_equal(harness.build_kwargs["x_current"], np.zeros(12))

    def test_env_deadline_is_forwarded_to_runner(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """soft_deadline_s=None 时由 R1D_SOFT_DEADLINE_S 注入 deadline。"""
        harness = _ImplHarness()
        _install_impl_fakes(monkeypatch, harness, timed_out=True)
        monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "0.5")

        run_v12_episode_impl(
            _resolved_config(),
            evaluation_protocol=SimpleNamespace(total_steps=5, k_hit_remaining=99),
        )

        deadline = harness.run_kwargs["deadline_monotonic"]
        assert deadline is not None
        assert 0.2 <= deadline - time.monotonic() <= 0.6

    def test_explicit_deadline_wins_over_invalid_env(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """显式参数优先，环境变量非法也不抛错。"""
        harness = _ImplHarness()
        _install_impl_fakes(monkeypatch, harness, timed_out=True)
        monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "not-a-number")

        run_v12_episode_impl(
            _resolved_config(),
            evaluation_protocol=SimpleNamespace(total_steps=5, k_hit_remaining=99),
            soft_deadline_s=1.0,
        )

        deadline = harness.run_kwargs["deadline_monotonic"]
        assert deadline is not None
        assert deadline - time.monotonic() <= 1.0

    def test_non_evaluation_timeout_keeps_post_hit_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """非评价分支照常调用 run_post_hit，并与 timed_out 事实并存。"""
        harness = _ImplHarness()
        _install_impl_fakes(monkeypatch, harness, timed_out=True)

        def _post_hit(**kwargs: Any) -> tuple[int, None]:
            harness.run_post_hit_calls += 1
            return 4, None

        monkeypatch.setattr(execution_module, "run_post_hit", _post_hit)
        monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)

        run_v12_episode_impl(_resolved_config(), soft_deadline_s=10.0)

        assert harness.run_post_hit_calls == 1
        assert harness.run_kwargs["deadline_monotonic"] is not None
        run_metrics = harness.build_kwargs["run_metrics"]
        assert run_metrics["safety_evidence"] is None
        assert "emergency_stop_count" in run_metrics
        assert harness.build_kwargs["post_hit_steps"] == 4
        assert harness.build_kwargs["post_hit_skipped_reason"] is None


# ──────────────────────────────────────────────────────────────────────
# B1R2-M2：旧 r1d_runner 语义对齐——active 命中且 mpc_done 属正常收尾
# ──────────────────────────────────────────────────────────────────────
class TestResolveFailureReasonActiveHit:
    """真实 active 命中 + 控制器正常结束不得被 ball_unreachable 误报。

    语义来源：``src/sim/r1d_runner.py::_summarize``（旧汇总规则）——
    ``active and mpc_done`` 在安全/异常/规划异常分支之后、不可达 latch
    之前返回正常；命中后球飞离工作区触发的 ``ball_unreachable`` 只是
    收尾语义。真实执行失败（异常/安全停止/超时/取消/规划异常）优先级
    必须保留，不能被“曾命中”覆盖。
    """

    def test_active_hit_with_mpc_done_is_normal_finish(self) -> None:
        """active 命中 + mpc_done + 不可达 latch → 正常收尾（None）。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 900,
                "safe_steps": 900,
                "mpc_done": True,
                "stop_reason": "mpc_done",
                "ball_unreachable": True,
            },
            ball_unreachable=True,
            stop_reason="mpc_done",
            active_contact=True,
        )

        assert reason is None

    def test_no_hit_mpc_done_ball_unreachable_still_fails(self) -> None:
        """未命中（active_contact=False）时不可达仍如实报失败。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 100,
                "safe_steps": 100,
                "mpc_done": True,
            },
            ball_unreachable=True,
            stop_reason="mpc_done",
            active_contact=False,
        )

        assert reason == "ball_unreachable"

    def test_hit_but_not_mpc_done_still_ball_unreachable(self) -> None:
        """曾命中但控制器未正常结束：不可达不得被命中事实掩盖。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 100,
                "safe_steps": 100,
                "mpc_done": False,
            },
            ball_unreachable=True,
            stop_reason="unreachable",
            active_contact=True,
        )

        assert reason == "ball_unreachable"

    def test_active_hit_does_not_mask_runtime_error(self) -> None:
        """运行期异常优先级最高，命中收尾不得覆盖。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 900,
                "safe_steps": 900,
                "mpc_done": True,
                "error": "RuntimeError: boom",
            },
            ball_unreachable=True,
            stop_reason="mpc_done",
            active_contact=True,
        )

        assert reason == "RuntimeError: boom"

    def test_active_hit_does_not_mask_planner_error(self) -> None:
        """规划异常终止（planning_failed/planner_error）不得被命中收尾覆盖。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 900,
                "safe_steps": 900,
                "mpc_done": True,
                "planner_error": "RuntimeError: solver",
            },
            ball_unreachable=True,
            stop_reason="mpc_done",
            active_contact=True,
        )

        assert reason == PLANNER_ERROR_STOP_REASON

    def test_active_hit_does_not_mask_safety_execution_stop(self) -> None:
        """真实执行安全停止（规范化 execution_stop_reason）优先于命中收尾。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 900,
                "safe_steps": 899,
                "mpc_done": True,
            },
            ball_unreachable=True,
            stop_reason="mpc_done",
            execution_stop_reason="observed_forbidden_contact",
            active_contact=True,
        )

        assert reason == "observed_forbidden_contact"

    def test_active_hit_does_not_mask_raw_unsafe_stop_reason(self) -> None:
        """未经 finalize 的原始 stop_reason="unsafe" 仍报安全停止。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 900,
                "safe_steps": 899,
                "mpc_done": True,
                "stop_reason": "unsafe",
            },
            ball_unreachable=True,
            stop_reason="unsafe",
            active_contact=True,
        )

        assert reason == "safety_filter_stop"

    @pytest.mark.parametrize(
        ("stop_reason", "execution_stop_reason", "expected"),
        [
            ("timeout", None, TIMED_OUT_STOP_REASON),
            (None, TIMED_OUT_STOP_REASON, TIMED_OUT_STOP_REASON),
            ("cancelled", None, CANCELLED_STOP_REASON),
            (None, CANCELLED_STOP_REASON, CANCELLED_STOP_REASON),
            ("planner_error", None, PLANNER_ERROR_STOP_REASON),
            ("episode_error", None, EPISODE_ERROR_STOP_REASON),
        ],
    )
    def test_active_hit_does_not_mask_timeout_cancel_error(
        self,
        stop_reason: str | None,
        execution_stop_reason: str | None,
        expected: str,
    ) -> None:
        """超时/取消/规划异常/回合异常均保留为 failure_reason。"""
        reason = _resolve_failure_reason(
            run_metrics={
                "total_steps": 900,
                "safe_steps": 900,
                "mpc_done": True,
            },
            ball_unreachable=True,
            stop_reason=stop_reason,
            execution_stop_reason=execution_stop_reason,
            active_contact=True,
        )

        assert reason == expected
