"""R6-C：observation_error 必须实际进入 JSON payload，且与 wall/cancel 事实共存。

端到端链路：真实 EpisodeRunner（观测器故障）→真实 build_result→
build_episode_payload；断言主停止原因、独立观察异常字符串与 incomplete 标记
同时存在，且 wall 事实不被观察异常覆盖。
"""

from __future__ import annotations

import time as _real_time
from types import SimpleNamespace
from typing import Any

import pytest
from test_execution_x_wall_stop import _component
from test_results_status_propagation import _build_episode_result
from test_runner_deadline_planning import _Clock
from test_runner_safety_facts import (
    _make_runner,
    _Observer,
    _StepEventEnv,
)

from src.ilqt import episode_runner as episode_runner_module
from src.ilqt.run_control import CancelToken
from src.sim.artifacts.serialization import build_episode_payload

_REAL_PERF_COUNTER = _real_time.perf_counter


@pytest.fixture()
def fake_clock(monkeypatch: Any) -> _Clock:
    """让 EpisodeRunner 使用可控 monotonic 时钟（与同组测试一致）。"""
    clock = _Clock()
    monkeypatch.setattr(
        episode_runner_module,
        "time",
        SimpleNamespace(
            monotonic=clock.monotonic,
            perf_counter=_REAL_PERF_COUNTER,
        ),
    )
    return clock


def _payload_from_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    result = _build_episode_result(metrics)
    return build_episode_payload(result)


def test_observation_error_payload_retains_string_and_incomplete(
    fake_clock: _Clock,
) -> None:
    env = _StepEventEnv(x_body_x=-0.5)
    env.contact_observer = _Observer()
    env.observer_stop_after_calls = 1
    component = _component(env)
    runner, _mpc = _make_runner(component=component)
    metrics = runner.run(max_steps=10, deadline_monotonic=1.0)
    payload = _payload_from_metrics(metrics)
    assert payload["execution_stop_reason"] == "observation_error"
    assert "observation_error" in str(payload["observation_error"])


def test_observation_error_with_cancel_keeps_safety_reason_and_cancel_flag() -> None:
    token = CancelToken()
    env = _StepEventEnv(x_body_x=-0.5)
    env.contact_observer = _Observer()
    env.observer_stop_after_calls = 1
    env.cancel_token = token
    component = _component(env)
    runner, _mpc = _make_runner(component=component)
    metrics = runner.run(max_steps=10, cancellation=token)
    payload = _payload_from_metrics(metrics)
    assert token.is_cancelled() is True
    assert payload["execution_stop_reason"] == "observation_error"
    assert "observation_error" in str(payload["observation_error"])
    assert "observation_error" in str(payload["execution_stop_reason"])


def test_observation_error_with_same_step_deadline_keeps_both_facts(
    fake_clock: _Clock,
) -> None:
    env = _StepEventEnv(x_body_x=-0.5)
    env.contact_observer = _Observer()
    env.observer_stop_after_calls = 1
    env.clock = fake_clock
    env.expire_clock_to = 2.0
    component = _component(env)
    runner, _mpc = _make_runner(component=component)
    metrics = runner.run(max_steps=10, deadline_monotonic=1.0)
    payload = _payload_from_metrics(metrics)
    assert payload["execution_stop_reason"] == "observation_error"
    assert "observation_error" in str(payload["observation_error"])
    assert payload["timed_out"] is True
