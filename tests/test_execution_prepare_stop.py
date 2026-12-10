"""R3-05：prepare 返回边界的协作超时/取消终态测试。

背景（review-3-fix R3-05）：``run_v12_episode_impl`` 在 prepare 之前把软
deadline 折算成绝对 monotonic 时刻，但 prepare 返回后、不可达早退/组装/首次
规划之前没有检查 deadline/cancel；不可达分支直接 ``build_unreachable_result``，
结果层只能归一为 completed/ok，timed_out/cancelled 事实丢失。

本文件全部使用**真实** ``resolve_v12_config()`` + 真实 RM65 模型
``prepare_episode``（不替换机器人/模型/准备阶段），只在真实 prepare 返回边界
推进确定性单调时钟或置位真实 ``CancelToken``；同时把组装/规划/正常结果构造
入口替换成“禁止调用”替身，锁定：

1. 不可达 prepare + 超时/取消 → 早退结果写终态事实且不进入组装/规划；
2. 可达 prepare + 超时/取消 → 同样早退（不组装/不规划）；
3. 取消优先于已到期 deadline；
4. 正常不可达（未到期/未取消）仍 completed/ok 且与既有构造逐字一致；
5. 早退结果不伪造 trajectory/history 与停止次数。
"""

from __future__ import annotations

import time as _real_time
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.run_control import CancelToken
from src.sim.configuration import resolve_v12_config
from src.sim.episode import execution as execution_module
from src.sim.episode.evaluation_protocol import EvaluationProtocol
from src.sim.episode.preparation import prepare_episode
from src.sim.episode.results import (
    build_early_stop_result,
    build_unreachable_result,
)

# 保持真实的 perf_counter（只有 monotonic deadline 需要可控），与既有
# test_runner_deadline_planning / test_runner_cancellation 的假时钟模式一致。
_REAL_PERF_COUNTER = _real_time.perf_counter
# 软 deadline 预算（秒）；prepare 返回边界把可控时钟推进到 deadline 之后。
_DEADLINE_S = 1.0
# prepare 早退后不得触碰的入口：组装（含 MPC/SimComponent 构造）、不可达早退、
# 正常结果构造、击打后阶段。
_FORBIDDEN_AFTER_EARLY_STOP = (
    "assemble_episode",
    "build_unreachable_result",
    "build_result",
    "run_post_hit",
)


class _Clock:
    """可控单调时钟：只在真实 prepare 返回边界被推进。"""

    def __init__(self, value: float = 0.0) -> None:
        self.value = float(value)

    def monotonic(self) -> float:
        """返回当前单调时刻（秒）。"""
        return self.value

    def advance_to(self, value: float) -> None:
        """把当前单调时刻推进到指定值（不回退）。"""
        self.value = max(self.value, float(value))


def _unreachable_ball() -> tuple[np.ndarray, np.ndarray]:
    """构造规划判定不可达的来球初态（远场、零速度）。"""
    return np.array([100.0, 100.0, 100.0]), np.zeros(3, dtype=np.float64)


def _reachable_ball(config: Any) -> tuple[np.ndarray, np.ndarray]:
    """构造真实可达的来球初态（静止球位于目标中心）。"""
    target_center = np.asarray(config.target_center, dtype=np.float64)
    return target_center.copy(), np.zeros(3, dtype=np.float64)


@pytest.fixture(autouse=True)
def _clean_ambient_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清除环境里可能注入的软 deadline 与评价合同版本。"""
    monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)
    monkeypatch.delenv("R1D_EVALUATION_CONTRACT_VERSION", raising=False)


@pytest.fixture()
def config() -> Any:
    """真实解析的默认 RM65 配置。"""
    return resolve_v12_config()


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """把 ``execution.time`` 换成可控 monotonic + 真实 perf_counter。"""
    fake_clock = _Clock()
    monkeypatch.setattr(
        execution_module,
        "time",
        SimpleNamespace(
            monotonic=fake_clock.monotonic,
            perf_counter=_REAL_PERF_COUNTER,
        ),
    )
    return fake_clock


def _instrument_prepare_boundary(
    monkeypatch: pytest.MonkeyPatch,
    clock: _Clock,
    *,
    expire_deadline: bool,
    token: CancelToken | None = None,
) -> list[bool]:
    """在真实 prepare 返回边界推进时钟/置位令牌，并记录不可达判定。

    Args:
        monkeypatch: pytest monkeypatch 夹具。
        clock: 可控单调时钟夹具。
        expire_deadline: 返回时是否把时钟推进到软 deadline 之后。
        token: 需要取消的真实令牌（``None`` 表示不启用取消）。

    Returns:
        每次准备返回时 ``prep.hit_info is None`` 的记录列表。
    """
    real_prepare = execution_module.prepare_episode
    observed_unreachable: list[bool] = []

    def _prepare_at_boundary(*args: Any, **kwargs: Any) -> Any:
        prep = real_prepare(*args, **kwargs)
        observed_unreachable.append(prep.hit_info is None)
        if expire_deadline:
            clock.advance_to(_DEADLINE_S + 1.0)
        if token is not None:
            token.cancel()
        return prep

    monkeypatch.setattr(execution_module, "prepare_episode", _prepare_at_boundary)
    return observed_unreachable


def _forbid_episode_construction(monkeypatch: pytest.MonkeyPatch) -> None:
    """把早退后不应触达的入口替换成断言失败替身。"""

    def _forbidden(name: str) -> Any:
        def _raise(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"prepare 早退后不应调用 {name}()")

        return _raise

    for name in _FORBIDDEN_AFTER_EARLY_STOP:
        monkeypatch.setattr(execution_module, name, _forbidden(name))


def _assert_early_stop_terminal(
    result: Any, *, cause: str, unreachable: bool
) -> None:
    """断言早退结果写入了准确的终态事实（不伪造另一终态）。"""
    metrics = result.metrics
    if cause == "timed_out":
        expected_outcome = "timed_out"
        expected_stop = "timeout"
        expected_failure = "wall_timeout"
    else:
        expected_outcome = "cancelled"
        expected_stop = "cancelled"
        expected_failure = "cancelled"
    assert metrics["execution_outcome"] == expected_outcome
    assert metrics["status"] == "error"
    assert metrics["execution_stop_reason"] == expected_failure
    assert metrics["stop_reason"] == expected_stop
    assert metrics["failure_reason"] == expected_failure
    assert metrics["post_hit_skipped_reason"] == expected_stop
    if cause == "timed_out":
        assert metrics["timed_out"] is True
        assert "cancelled" not in metrics
    else:
        assert metrics["cancelled"] is True
        assert "timed_out" not in metrics
    assert metrics["unreachable"] is unreachable
    assert result.evaluation is None


def _assert_no_fabricated_trajectory(result: Any) -> None:
    """断言早退结果只保留 prepare 形成的初始事实，不伪造轨迹/计数。"""
    assert result.hit_type == "miss"
    assert result.hit_step == -1
    assert result.active_contact is False
    assert result.passive_contact is False
    # 未推进执行：只有一个初始控制步位姿、零条控制输入。
    assert result.X.shape[0] == 1
    assert result.U.shape[0] == 0
    assert result.time.shape == (1,)
    assert result.ball_pos.shape[0] == 1
    assert result.ball_vel.shape[0] == 1
    assert result.racket_pos.shape == (1, 3)
    metrics = result.metrics
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert metrics["n_mpc_steps"] == 0
    assert metrics["post_hit_steps"] == 0
    histories = metrics["histories"]
    assert set(histories) == {
        "distances",
        "normal_align",
        "ball_near",
        "tube_ready",
        "pos_error",
    }
    assert all(len(samples) == 0 for samples in histories.values())
    # 未启动执行/安全滤波：未知停止次数写 None，不伪造 0。
    assert metrics["emergency_stop_count"] is None
    assert metrics["first_plan_ms"] == 0.0
    assert metrics["wall_time_s"] == 0.0
    assert metrics["mpc_time_s"] == 0.0


def test_unreachable_prepare_timeout_returns_timed_out_before_assembly(
    config: Any, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不可达 prepare + 超时：早退 timed_out，不再启动组装/规划。"""
    observed = _instrument_prepare_boundary(
        monkeypatch, clock, expire_deadline=True
    )
    _forbid_episode_construction(monkeypatch)

    result = execution_module.run_v12_episode_impl(
        config,
        ball_initial_state=_unreachable_ball(),
        soft_deadline_s=_DEADLINE_S,
    )

    assert observed == [True]
    _assert_early_stop_terminal(result, cause="timed_out", unreachable=True)
    _assert_no_fabricated_trajectory(result)


def test_unreachable_prepare_cancelled_returns_cancelled_before_assembly(
    config: Any, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不可达 prepare + 取消：早退 cancelled，不再启动组装/规划。"""
    token = CancelToken()
    observed = _instrument_prepare_boundary(
        monkeypatch, clock, expire_deadline=False, token=token
    )
    _forbid_episode_construction(monkeypatch)

    result = execution_module.run_v12_episode_impl(
        config,
        ball_initial_state=_unreachable_ball(),
        cancellation=token,
    )

    assert observed == [True]
    _assert_early_stop_terminal(result, cause="cancelled", unreachable=True)
    _assert_no_fabricated_trajectory(result)


def test_reachable_prepare_timeout_returns_timed_out_before_assembly(
    config: Any, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """可达 prepare + 超时：同样早退 timed_out，不组装/不规划。"""
    observed = _instrument_prepare_boundary(
        monkeypatch, clock, expire_deadline=True
    )
    _forbid_episode_construction(monkeypatch)

    result = execution_module.run_v12_episode_impl(
        config,
        ball_initial_state=_reachable_ball(config),
        soft_deadline_s=_DEADLINE_S,
    )

    assert observed == [False]
    _assert_early_stop_terminal(result, cause="timed_out", unreachable=False)
    _assert_no_fabricated_trajectory(result)


def test_reachable_prepare_cancelled_returns_cancelled_before_assembly(
    config: Any, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """可达 prepare + 取消：同样早退 cancelled，不组装/不规划。"""
    token = CancelToken()
    observed = _instrument_prepare_boundary(
        monkeypatch, clock, expire_deadline=False, token=token
    )
    _forbid_episode_construction(monkeypatch)

    result = execution_module.run_v12_episode_impl(
        config,
        ball_initial_state=_reachable_ball(config),
        cancellation=token,
    )

    assert observed == [False]
    _assert_early_stop_terminal(result, cause="cancelled", unreachable=False)
    _assert_no_fabricated_trajectory(result)


def test_cancel_takes_priority_over_expired_deadline(
    config: Any, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """deadline 已到期且令牌已取消：按取消优先返回 cancelled。"""
    token = CancelToken()
    observed = _instrument_prepare_boundary(
        monkeypatch, clock, expire_deadline=True, token=token
    )
    _forbid_episode_construction(monkeypatch)

    result = execution_module.run_v12_episode_impl(
        config,
        ball_initial_state=_unreachable_ball(),
        soft_deadline_s=_DEADLINE_S,
        cancellation=token,
    )

    assert observed == [True]
    _assert_early_stop_terminal(result, cause="cancelled", unreachable=True)
    _assert_no_fabricated_trajectory(result)


def test_normal_unreachable_stays_completed_ok_and_unchanged(
    config: Any,
) -> None:
    """未到期/未取消的不可达早退：仍 completed/ok，且与既有构造逐字一致。"""
    ball_state = _unreachable_ball()
    result = execution_module.run_v12_episode_impl(
        config, ball_initial_state=ball_state
    )

    metrics = result.metrics
    assert metrics["execution_outcome"] == "completed"
    assert metrics["status"] == "ok"
    assert metrics["failure_reason"] == "ball_unreachable"
    assert metrics["unreachable"] is True
    assert metrics["stop_reason"] is None
    # 无终态事实时不新增 timed_out/cancelled 键（既有口径逐字保留）。
    assert "timed_out" not in metrics
    assert "cancelled" not in metrics
    _assert_no_fabricated_trajectory(result)

    # 与直接使用真实 prepare + build_unreachable_result 的既有路径逐字段比对。
    prep = prepare_episode(
        config,
        ball_initial_state=_unreachable_ball(),
    )
    assert prep.hit_info is None
    expected = build_unreachable_result(
        prep,
        physics_snapshot=prep.physics_snapshot,
        safety_evidence=None,
    )
    # B3/T8：run_v12_episode_impl 现在总是创建本回合目标证据记录器，并在
    # 结果层写入可选 ``objective`` 段（schema_version=1 + 空证据快照）。该段
    # 是新增的纵向切片，不改变既有执行/结果语义；剔除后其余 metrics 仍要求
    # 与既有构造逐字一致（不降低断言强度）。
    actual_metrics = dict(result.metrics)
    objective_section = actual_metrics.pop("objective", None)
    assert objective_section is not None
    assert objective_section["schema_version"] == 1
    assert isinstance(objective_section["evidence"], dict)
    assert actual_metrics == expected.metrics
    np.testing.assert_array_equal(result.X, expected.X)
    np.testing.assert_array_equal(result.U, expected.U)
    np.testing.assert_array_equal(result.ball_pos, expected.ball_pos)
    np.testing.assert_array_equal(result.ball_vel, expected.ball_vel)
    np.testing.assert_array_equal(result.time, expected.time)
    np.testing.assert_array_equal(result.racket_pos, expected.racket_pos)
    assert result.hit_type == expected.hit_type
    assert result.hit_step == expected.hit_step


@pytest.mark.parametrize("cause", ["timed_out", "cancelled"])
def test_early_stop_result_does_not_fabricate_trajectory_or_stop_counts(
    config: Any,
    clock: _Clock,
    monkeypatch: pytest.MonkeyPatch,
    cause: str,
) -> None:
    """早退结果 histories 全空、零步数、停止次数未知（None），不伪造。"""
    token = CancelToken() if cause == "cancelled" else None
    _instrument_prepare_boundary(
        monkeypatch,
        clock,
        expire_deadline=cause == "timed_out",
        token=token,
    )
    _forbid_episode_construction(monkeypatch)
    kwargs: dict[str, Any] = {"ball_initial_state": _unreachable_ball()}
    if cause == "timed_out":
        kwargs["soft_deadline_s"] = _DEADLINE_S
    else:
        kwargs["cancellation"] = token

    result = execution_module.run_v12_episode_impl(config, **kwargs)

    _assert_early_stop_terminal(result, cause=cause, unreachable=True)
    _assert_no_fabricated_trajectory(result)


def test_build_early_stop_result_rejects_unknown_cause() -> None:
    """终态原因白名单之外直接 ValueError（在触碰 prep 字段之前拒绝）。"""
    with pytest.raises(ValueError, match="timed_out/cancelled"):
        build_early_stop_result(object(), cause="completed")  # type: ignore[arg-type]


def test_early_stop_with_evaluation_protocol_records_skipped_reason(
    config: Any, clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """评价协议存在时早退跳过评分，并写入既有口径的 evaluation_skipped_reason。

    真实评价协议需要完整跑完才能评分；prepare 边界已到期时协议不被使用，
    因此这里只需一个带明确字段的协议替身触发评价分支（早退发生在评分前，
    不读取 k_hit/接触字段），锁定 metrics 口径与 result.evaluation=None。
    """
    _instrument_prepare_boundary(monkeypatch, clock, expire_deadline=True)
    _forbid_episode_construction(monkeypatch)

    result = execution_module.run_v12_episode_impl(
        config,
        ball_initial_state=_unreachable_ball(),
        # S2：预算事实读取明确协议字段 total_steps，占位对象改为真实协议。
        evaluation_protocol=EvaluationProtocol(
            total_steps=20,
            min_post_contact_steps=0,
            contact_deadline_step=19,
        ),
        soft_deadline_s=_DEADLINE_S,
    )

    _assert_early_stop_terminal(result, cause="timed_out", unreachable=True)
    assert result.metrics["evaluation_skipped_reason"] == "wall_timeout"


# ──────────────────────────────────────────────────────────────────────
# E7（R1-E7）：prepare 失败必须落一条 failed plan attempt
# ──────────────────────────────────────────────────────────────────────
def _config_with_missing_reference(tmp_path: Any) -> tuple[Any, Any]:
    """真实解析配置 + 指向不存在文件的 joint reference 目标规格。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        ``(config, missing_path)``：修改了 ``objective_spec`` 的真实配置与
        缺失的参考文件路径。
    """
    import argparse
    import dataclasses

    from src.ilqt.objectives.types import ObjectiveSpec

    missing = tmp_path / "missing_joint_reference.yaml"
    config = resolve_v12_config(argparse.Namespace(seed=42))
    config = dataclasses.replace(
        config,
        objective_spec=ObjectiveSpec(
            id="tennis_joint_reference",
            params={"reference_path": str(missing)},
            spec_version=1,
        ),
    )
    return config, missing


def _assert_prepare_failure_attempt(
    snapshot: Any,
    *,
    error_type: str,
    message_fragment: str,
    objective_id: str = "tennis_joint_reference",
    spec_version: Any = 1,
) -> None:
    """断言快照恰含一条 prepare 阶段的 failed attempt，其余证据为空。"""
    attempts = snapshot["plan_attempts"]
    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt["status"] == "failed"
    assert attempt["outcome"] == "error"
    assert attempt["stage"] == "prepare"
    assert attempt["error_type"] == error_type
    assert message_fragment in attempt["error_message"]
    assert attempt["failure_reason"] == f"{error_type}: {attempt['error_message']}"
    # requested spec 落盘；未形成的输入/公式/上下文保持 unknown。
    assert attempt["objective_id"] == objective_id
    assert attempt["spec_version"] == spec_version
    assert attempt["inputs"] == "unknown"
    assert attempt["formula_version"] == "unknown"
    assert attempt["far_plan_policy"] == "unknown"
    assert attempt["solver_step_policy"] == "unknown"
    assert attempt["control_origin"] == "unknown"
    assert attempt["plan_id"] is None
    assert attempt["request_step"] is None
    assert attempt["accepted_step"] is None
    # 失败旁的 CLI 消费者按 attempt["objective_report"] 取 hash：键必须存在。
    assert "objective_report" in attempt
    assert attempt["objective_report"] is None
    # 未形成任何接受计划/消费/执行调用事实。
    assert snapshot["accepted_plans"] == []
    assert snapshot["consumed"] == []
    assert snapshot["execution_calls"] == []


def test_real_missing_reference_prepare_failure_records_failed_attempt(
    tmp_path: Any,
) -> None:
    """真实缺 reference 文件：原异常传播且记录一条 failed prepare attempt。"""
    from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder

    config, missing = _config_with_missing_reference(tmp_path)
    recorder = ObjectiveEvidenceRecorder()

    with pytest.raises(FileNotFoundError) as excinfo:
        execution_module.run_v12_episode_impl(
            config,
            objective_evidence=recorder,
        )

    # API 原异常对象/属性保持：不包装、不降级为普通失败。
    assert excinfo.value.filename == str(missing)
    _assert_prepare_failure_attempt(
        recorder.snapshot(),
        error_type="FileNotFoundError",
        message_fragment=missing.name,
    )


def test_prepare_validation_error_records_failed_attempt_and_reraises(
    config: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prepare 校验异常（ValueError）：记录真实原因、原异常原样传播、只记一次。"""
    from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder

    boom = ValueError("缺少 reference 输入")
    recorder = ObjectiveEvidenceRecorder()

    def _raising_prepare(*args: Any, **kwargs: Any) -> Any:
        raise boom

    monkeypatch.setattr(execution_module, "prepare_episode", _raising_prepare)

    with pytest.raises(ValueError) as excinfo:
        execution_module.run_v12_episode_impl(
            config,
            objective_evidence=recorder,
        )

    assert excinfo.value is boom
    snapshot = recorder.snapshot()
    _assert_prepare_failure_attempt(
        snapshot,
        error_type="ValueError",
        message_fragment="缺少 reference 输入",
        objective_id="unknown",
        spec_version=None,
    )
    # 同一失败不得重复登记：快照只一条、原始记录器内部也只一条。
    assert len(snapshot["plan_attempts"]) == 1


def test_successful_prepare_adds_no_failed_attempt(
    config: Any,
) -> None:
    """正常 prepare（不可达早退）不追加 failed attempt，保持既有空证据。"""
    from src.ilqt.objectives.reporting import ObjectiveEvidenceRecorder

    recorder = ObjectiveEvidenceRecorder()

    result = execution_module.run_v12_episode_impl(
        config,
        ball_initial_state=_unreachable_ball(),
        objective_evidence=recorder,
    )

    assert result.metrics["failure_reason"] == "ball_unreachable"
    snapshot = recorder.snapshot()
    assert snapshot["plan_attempts"] == []
    assert snapshot["accepted_plans"] == []
    assert snapshot["consumed"] == []
    assert snapshot["execution_calls"] == []
