"""R3-03：公共 ``run_v12_episode`` facade 的取消令牌接线测试。

设计合同（review-3-fix/design.md R3-03）：

* 公共 ``run_v12_episode`` 新增 keyword-only ``cancellation``（默认 ``None``，
  位于 ``physics_override`` 之后），并原样传给 ``run_v12_episode_impl``；
* ``run_v12_episode_impl`` 只在显式提供令牌时把它透传进 ``EpisodeRunner``，
  runner 再透传给签名支持 ``cancellation`` 的 ``advance_ball``；
* 首次规划飞行期间（``first_plan_flight``）取消后，必须停止继续推进物理步，
  回合归一为 ``cancelled``/``error``，MPC ``stop`` 恰好调用一次。

A 段只替换 facade 的委托目标与注入类，验证参数与调用时读取语义；
B 段使用**真实** ``run_v12_episode_impl`` 编排，只替换准备/组装/结果三个
阶段函数（与 ``test_episode_failure_lifecycle`` 相同的替身模式），不加载模型、
不跑真实首次规划长耗时仿真。
"""

from __future__ import annotations

import inspect
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from test_episode_failure_lifecycle import _resolved_config
from test_execution_x_wall_stop import (
    _NU,
    _RunnerMPC,
    _RunnerPerception,
    _RunnerSafety,
)

import src.sim.v12_episode as v12_episode_module
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.run_control import CancelToken
from src.sim.episode import execution as execution_module
from src.sim.episode.execution import run_v12_episode_impl
from src.sim.episode.results import finalize_execution_status
from src.sim.v12_episode import run_v12_episode


# ──────────────────────────────────────────────────────────────────────
# A 段：facade → impl 的参数透传与调用时注入
# ──────────────────────────────────────────────────────────────────────
def test_facade_cancellation_is_keyword_only_default_none() -> None:
    """facade ``cancellation`` 必须是签名末尾的 keyword-only、默认 None。"""
    parameters = inspect.signature(run_v12_episode).parameters
    assert list(parameters)[-1] == "cancellation"
    cancellation = parameters["cancellation"]
    assert cancellation.kind is inspect.Parameter.KEYWORD_ONLY
    assert cancellation.default is None


def test_facade_forwards_cancellation_token_to_impl(
    monkeypatch: Any,
) -> None:
    """显式令牌原样转发给 impl；注入类仍是调用时读取的模块属性。"""
    captured: dict[str, Any] = {}
    sentinel_result = object()
    sentinel_robot_builder = object()
    sentinel_mpc_cls = object()
    sentinel_sim_cls = object()

    def _spy_impl(config: Any, **kwargs: Any) -> Any:
        captured["config"] = config
        captured.update(kwargs)
        return sentinel_result

    monkeypatch.setattr(v12_episode_module, "run_v12_episode_impl", _spy_impl)
    monkeypatch.setattr(
        v12_episode_module, "build_v12_robot", sentinel_robot_builder
    )
    monkeypatch.setattr(v12_episode_module, "MPCController", sentinel_mpc_cls)
    monkeypatch.setattr(v12_episode_module, "SimComponent", sentinel_sim_cls)
    token = CancelToken()
    config = object()

    result = run_v12_episode(config, cancellation=token)

    assert result is sentinel_result
    assert captured["config"] is config
    assert captured["cancellation"] is token
    assert captured["robot_builder"] is sentinel_robot_builder
    assert captured["mpc_controller_cls"] is sentinel_mpc_cls
    assert captured["sim_component_cls"] is sentinel_sim_cls


def test_facade_default_cancellation_is_none(monkeypatch: Any) -> None:
    """未显式提供令牌时，facade 仍以 ``cancellation=None`` 调用 impl。"""
    captured: dict[str, Any] = {}

    def _spy_impl(config: Any, **kwargs: Any) -> Any:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(v12_episode_module, "run_v12_episode_impl", _spy_impl)

    run_v12_episode(object())

    assert captured["cancellation"] is None


# ──────────────────────────────────────────────────────────────────────
# B 段：真实 impl 编排 + 真实 runner，令牌到达 advance 层
# ──────────────────────────────────────────────────────────────────────
class _CountingMPC(_RunnerMPC):
    """最小 MPC 替身 + stop 调用计数（验证取消后只停止一次）。"""

    def __init__(self) -> None:
        super().__init__()
        self.stop_calls = 0

    def stop(self) -> None:
        self.stop_calls += 1


class _FakeAdvanceExecutor:
    """首次规划飞行推进替身：记录令牌并在推进内部触发取消。

    真实 ``SimComponent.advance_ball`` 收到令牌后会在每个物理步顶部检查取消；
    此处用「收到令牌即取消并返回 0 步」模拟首个物理步内部取消，在覆盖同一
    接线路径的同时不引入真实长耗时仿真。
    """

    def __init__(self) -> None:
        self.execution_stop_reason: str | None = None
        self.received_cancellation: Any = "unset"
        self.received_deadline: Any = "unset"
        self.advance_calls = 0

    def advance_ball(
        self,
        elapsed_s: float,
        *,
        deadline_monotonic: float | None = None,
        clock: Any = time.monotonic,
        cancellation: Any = None,
    ) -> int:
        assert elapsed_s >= 0.0
        self.advance_calls += 1
        self.received_cancellation = cancellation
        self.received_deadline = deadline_monotonic
        if cancellation is not None:
            cancellation.cancel()
        return 0

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(_NU, dtype=np.float64)

    def get_metrics(self) -> dict[str, Any]:
        return {}


class _ImplFakes:
    """真实 impl 编排测试的替身集合与记录槽。"""

    def __init__(self) -> None:
        self.executor = _FakeAdvanceExecutor()
        self.mpc = _CountingMPC()
        self.runner = EpisodeRunner(
            mpc=self.mpc,
            perception=_RunnerPerception(),
            safety=_RunnerSafety(),
            executor=self.executor,
        )
        self.prep = SimpleNamespace(
            first_plan_flight_value=True,
            hit_info=object(),
            physics_snapshot=None,
            total_steps=6,
            limits=SimpleNamespace(terminal_exempt_steps=0),
            execution=SimpleNamespace(
                get_arm_state=lambda: np.zeros(_NU, dtype=np.float64)
            ),
            is_position_mode=False,
            dt=0.005,
            total_horizon=6,
            follow_through_steps=2,
        )
        self.assembly = SimpleNamespace(
            runner=self.runner,
            safety=SimpleNamespace(
                k_hit_remaining=0, emergency_stop_count=None
            ),
            contact_observer=None,
            mpc=SimpleNamespace(ball_unreachable=False),
            recorder=None,
            sim_component=self.executor,
            backend={"solver": "test"},
            ball_radius=0.033,
            racket_radius=0.08,
            proximity_margin=0.05,
        )
        self.prepare_calls: dict[str, Any] = {}
        self.assemble_calls: dict[str, Any] = {}
        self.build_calls: dict[str, Any] = {}
        self.sentinel_result = object()


def _install_impl_fakes(monkeypatch: Any) -> _ImplFakes:
    """替换准备/组装/结果三个阶段函数，返回替身集合与记录槽。"""
    fakes = _ImplFakes()

    def _fake_prepare(config: Any, **kwargs: Any) -> Any:
        fakes.prepare_calls["config"] = config
        fakes.prepare_calls.update(kwargs)
        return fakes.prep

    def _fake_assemble(inner_prep: Any, **kwargs: Any) -> Any:
        fakes.assemble_calls["prep"] = inner_prep
        fakes.assemble_calls.update(kwargs)
        return fakes.assembly

    def _fake_build_result(*args: Any, **kwargs: Any) -> Any:
        fakes.build_calls.update(kwargs)
        return fakes.sentinel_result

    monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)
    monkeypatch.setattr(execution_module, "prepare_episode", _fake_prepare)
    monkeypatch.setattr(execution_module, "assemble_episode", _fake_assemble)
    monkeypatch.setattr(execution_module, "build_result", _fake_build_result)
    return fakes


def test_real_impl_cancel_reaches_advance_and_stops_once(
    monkeypatch: Any,
) -> None:
    """真实 impl：注入类传入准备/组装，令牌到达 advance 层并归为 cancelled。"""
    fakes = _install_impl_fakes(monkeypatch)
    token = CancelToken()
    fake_robot_builder = object()
    fake_mpc_cls = object()
    fake_sim_cls = object()
    config = _resolved_config()

    result = run_v12_episode_impl(
        config,
        first_plan_flight=True,
        robot_builder=fake_robot_builder,
        mpc_controller_cls=fake_mpc_cls,
        sim_component_cls=fake_sim_cls,
        cancellation=token,
    )

    # 注入对象经真实 impl 编排到达准备/组装阶段
    assert fakes.prepare_calls["config"] is config
    assert fakes.prepare_calls["robot_builder"] is fake_robot_builder
    assert fakes.prepare_calls["first_plan_flight"] is True
    assert fakes.assemble_calls["prep"] is fakes.prep
    assert fakes.assemble_calls["mpc_controller_cls"] is fake_mpc_cls
    assert fakes.assemble_calls["sim_component_cls"] is fake_sim_cls
    # 取消令牌到达真实 runner 的 advance_ball
    assert fakes.executor.advance_calls == 1
    assert fakes.executor.received_cancellation is token
    assert token.is_cancelled() is True
    # 取消在首个规划飞行内部命中：0 个物理步、MPC 只停止一次
    assert fakes.mpc.stop_calls == 1
    assert fakes.mpc.step_calls == 0
    run_metrics = fakes.build_calls["run_metrics"]
    assert run_metrics["stop_reason"] == "cancelled"
    assert run_metrics["cancelled"] is True
    assert run_metrics["total_steps"] == 0
    assert run_metrics["safe_steps"] == 0
    assert fakes.build_calls["post_hit_steps"] == 0
    assert fakes.build_calls["post_hit_skipped_reason"] == "cancelled"
    # 结果层把取消归为 cancelled/error（不是 completed）
    status = finalize_execution_status(run_metrics)
    assert status["execution_outcome"] == "cancelled"
    assert status["status"] == "error"
    assert result is fakes.sentinel_result


def test_real_impl_passes_deadline_and_cancellation_together(
    monkeypatch: Any,
) -> None:
    """软 deadline 与取消令牌同时生效时，advance 接到同一令牌与绝对 deadline。"""
    fakes = _install_impl_fakes(monkeypatch)
    token = CancelToken()

    result = run_v12_episode_impl(
        _resolved_config(),
        first_plan_flight=True,
        soft_deadline_s=30.0,
        cancellation=token,
    )

    assert fakes.executor.received_cancellation is token
    assert fakes.executor.received_deadline is not None
    assert token.is_cancelled() is True
    assert fakes.mpc.stop_calls == 1
    run_metrics = fakes.build_calls["run_metrics"]
    # 取消优先于超时：即便 deadline 仍有效，也归为 cancelled
    assert run_metrics["stop_reason"] == "cancelled"
    assert run_metrics["cancelled"] is True
    assert bool(run_metrics.get("timed_out", False)) is False
    assert result is fakes.sentinel_result
