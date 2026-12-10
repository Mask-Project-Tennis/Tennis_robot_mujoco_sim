"""R3-03：公共 ``run_v12_episode`` facade 的取消令牌接线测试。

设计合同（review-3-fix/design.md R3-03）：

* 公共 ``run_v12_episode`` 新增 keyword-only ``cancellation``（默认 ``None``，
  位于 ``physics_override`` 之后），并原样传给 ``run_v12_episode_impl``；
* ``run_v12_episode_impl`` 只在显式提供令牌时把它透传进 ``EpisodeRunner``，
  runner 在协作检查点停止新增普通步：首次规划期间取消 → 检查点 1 命中，
  0 次 execute、0 次 ``mpc.step``，回合归一为 ``cancelled``/``error``，
  MPC ``stop`` 恰好调用一次；
* 首规划飞行模式（``first_plan_flight``）与 ``SimComponent.advance_ball``
  已整体退休（B2/S6）：facade/impl 不再接受该关键字（``TypeError``），旧
  saved runtime 的拒绝语义由 ``test_v12_runtime_restore`` 覆盖。

A 段只替换 facade 的委托目标与注入类，验证参数与调用时读取语义；
B 段使用**真实** ``run_v12_episode_impl`` 编排，只替换准备/组装/结果三个
阶段函数（与 ``test_episode_failure_lifecycle`` 相同的替身模式），不加载模型、
不跑真实首次规划长耗时仿真。
"""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from test_episode_failure_lifecycle import _resolved_config
from test_execution_x_wall_stop import (
    _NU,
    _RunnerMPC,
    _RunnerPerception,
    _RunnerSafety,
)

import src.sim.v12_episode as v12_episode_module
from src.ilqt import episode_runner as _episode_runner_module
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.run_control import CancelToken
from src.sim.episode import assembly as _assembly_module
from src.sim.episode import execution as execution_module
from src.sim.episode import post_hit as _post_hit_module
from src.sim.episode.assessment import recovery as _recovery_module
from src.sim.episode.evaluation_protocol import EvaluationProtocol
from src.sim.episode.execution import run_v12_episode_impl
from src.sim.episode.results import finalize_execution_status
from src.sim.episode_runtime import EpisodeBudgetFacts
from src.sim.v12_episode import run_v12_episode


# ──────────────────────────────────────────────────────────────────────
# A 段：facade → impl 的参数透传与调用时注入
# ──────────────────────────────────────────────────────────────────────
def test_facade_cancellation_is_keyword_only_default_none() -> None:
    """facade ``cancellation`` 必须是 keyword-only、默认 None。

    B3/T8 在签名末尾追加 ``objective_evidence`` 后，cancellation 不再是
    最后一个参数，因此这里不再绑定末尾位置，只校验 keyword-only 语义。
    """
    parameters = inspect.signature(run_v12_episode).parameters
    cancellation = parameters["cancellation"]
    assert cancellation.kind is inspect.Parameter.KEYWORD_ONLY
    assert cancellation.default is None
    objective_evidence = parameters["objective_evidence"]
    assert objective_evidence.kind is inspect.Parameter.KEYWORD_ONLY
    assert objective_evidence.default is None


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


def test_retired_first_plan_flight_keyword_is_rejected() -> None:
    """首飞模式退休：facade/impl 都不再接受 ``first_plan_flight`` 关键字。

    旧 saved runtime 覆盖的规范化/拒绝语义（缺省/None/严格 false 移除，
    true 或非布尔结构显式拒绝）由 runtime 恢复测试覆盖；本节点只锁调用面
    参数错误，避免退休参数被静默忽略。
    """
    assert "first_plan_flight" not in inspect.signature(
        run_v12_episode
    ).parameters
    assert "first_plan_flight" not in inspect.signature(
        run_v12_episode_impl
    ).parameters
    with pytest.raises(TypeError, match="first_plan_flight"):
        run_v12_episode(object(), first_plan_flight=True)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="first_plan_flight"):
        run_v12_episode_impl(object(), first_plan_flight=True)  # type: ignore[call-arg]


# ──────────────────────────────────────────────────────────────────────
# B 段：真实 impl 编排 + 真实 runner，令牌在首规划期间置位、检查点 1 命中
# ──────────────────────────────────────────────────────────────────────
class _CountingMPC(_RunnerMPC):
    """最小 MPC 替身 + stop 调用计数（验证取消后只停止一次）。

    ``cancellation_during_start`` 在首次同步规划内部置位取消，模拟“首规划
    期间取消”：runner 只能在 ``mpc.start`` 返回后的检查点 1 观测到该事实，
    因此仍能锁定“首规划返回后取消不再执行控制”的行为。
    """

    def __init__(
        self, *, cancellation_during_start: CancelToken | None = None
    ) -> None:
        super().__init__()
        self.stop_calls = 0
        self._cancellation_during_start = cancellation_during_start

    def start(
        self,
        ball_pos: Any,
        ball_vel: Any,
        arm_state: Any,
        *,
        ball_estimate: object | None = None,
    ) -> None:
        super().start(ball_pos, ball_vel, arm_state, ball_estimate=ball_estimate)
        if self._cancellation_during_start is not None:
            self._cancellation_during_start.cancel()

    def stop(self) -> None:
        self.stop_calls += 1


class _FakeExecutor:
    """普通执行器替身：只记录 execute 次数并保持执行侧停止原因为空。

    B2/S6：首飞专属 ``advance_ball`` 已从生产 ``SimComponent`` 删除，本替身
    不再提供该方法；首规划返回后的取消由 runner 检查点 1 负责短路。
    """

    def __init__(self) -> None:
        self.execution_stop_reason: str | None = None
        self.execute_calls = 0

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(_NU, dtype=np.float64)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.execute_calls += 1

    def get_metrics(self) -> dict[str, Any]:
        return {}


class _SpyRunner(EpisodeRunner):
    """记录本回合对现行 ``runner.run`` 的关键字（只记录，不替换参数）。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.run_kwargs: list[dict[str, Any]] = []

    def run(self, *args: Any, **kwargs: Any) -> dict:
        self.run_kwargs.append(dict(kwargs))
        return super().run(*args, **kwargs)


class _ImplFakes:
    """真实 impl 编排测试的替身集合与记录槽。"""

    def __init__(
        self,
        *,
        cancellation_during_first_plan: CancelToken | None = None,
        runner_cls: type[EpisodeRunner] = EpisodeRunner,
    ) -> None:
        self.executor = _FakeExecutor()
        self.mpc = _CountingMPC(
            cancellation_during_start=cancellation_during_first_plan
        )
        self.runner = runner_cls(
            mpc=self.mpc,
            perception=_RunnerPerception(),
            safety=_RunnerSafety(),
            executor=self.executor,
        )
        self.prep = SimpleNamespace(
            hit_info=object(),
            physics_snapshot=None,
            total_steps=6,
            # S2：编排只消费预算事实投影；替身保持 total_steps == B 的生产形状
            # （显式 cap=6 使 H=6/F=2 下 main_steps 可被唯一工厂精确产出）。
            budget=EpisodeBudgetFacts(
                total_horizon=6,
                follow_through_steps=2,
                requested_cap=6,
                main_steps=6,
                legacy_early_max_steps=8,
            ),
            limits=SimpleNamespace(terminal_exempt_steps=0),
            # S7：真实 impl 把 prep.execution.dt 作为 simulation_dt 显式交给普通 run。
            execution=SimpleNamespace(
                get_arm_state=lambda: np.zeros(_NU, dtype=np.float64),
                dt=0.005,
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


def _install_impl_fakes(
    monkeypatch: Any,
    *,
    cancellation_during_first_plan: CancelToken | None = None,
    runner_cls: type[EpisodeRunner] = EpisodeRunner,
) -> _ImplFakes:
    """替换准备/组装/结果三个阶段函数，返回替身集合与记录槽。"""
    fakes = _ImplFakes(
        cancellation_during_first_plan=cancellation_during_first_plan,
        runner_cls=runner_cls,
    )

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


def test_real_impl_cancel_during_first_plan_skips_all_execution(
    monkeypatch: Any,
) -> None:
    """真实 impl：首规划期间取消 → 检查点 1 命中，0 execute、0 mpc.step。"""
    token = CancelToken()
    fakes = _install_impl_fakes(
        monkeypatch,
        cancellation_during_first_plan=token,
        runner_cls=_SpyRunner,
    )
    fake_robot_builder = object()
    fake_mpc_cls = object()
    fake_sim_cls = object()
    config = _resolved_config()

    result = run_v12_episode_impl(
        config,
        robot_builder=fake_robot_builder,
        mpc_controller_cls=fake_mpc_cls,
        sim_component_cls=fake_sim_cls,
        cancellation=token,
    )

    # 注入对象经真实 impl 编排到达准备/组装阶段；首飞退休键不再下传。
    assert fakes.prepare_calls["config"] is config
    assert fakes.prepare_calls["robot_builder"] is fake_robot_builder
    assert "first_plan_flight" not in fakes.prepare_calls
    assert fakes.assemble_calls["prep"] is fakes.prep
    assert fakes.assemble_calls["mpc_controller_cls"] is fake_mpc_cls
    assert fakes.assemble_calls["sim_component_cls"] is fake_sim_cls
    # 现行 runner.run 关键字：取消令牌、显式物理步长、未设 deadline 时为 None。
    assert len(fakes.runner.run_kwargs) == 1
    run_kwargs = fakes.runner.run_kwargs[0]
    assert run_kwargs["cancellation"] is token
    assert run_kwargs["deadline_monotonic"] is None
    assert run_kwargs["simulation_dt"] == 0.005
    # 首规划期间取消：检查点 1 命中，0 次 execute、0 次 mpc.step，只 stop 一次。
    assert token.is_cancelled() is True
    assert fakes.executor.execute_calls == 0
    assert fakes.mpc.stop_calls == 1
    assert fakes.mpc.step_calls == 0
    run_metrics = fakes.build_calls["run_metrics"]
    assert run_metrics["stop_reason"] == "cancelled"
    assert run_metrics["cancelled"] is True
    assert "timed_out" not in run_metrics
    assert run_metrics["total_steps"] == 0
    assert run_metrics["safe_steps"] == 0
    assert fakes.build_calls["post_hit_steps"] == 0
    assert fakes.build_calls["post_hit_skipped_reason"] == "cancelled"
    # 结果层把取消归为 cancelled/error（不是 completed）
    status = finalize_execution_status(run_metrics)
    assert status["execution_outcome"] == "cancelled"
    assert status["status"] == "error"
    assert result is fakes.sentinel_result


def test_real_impl_passes_deadline_cancellation_and_simulation_dt(
    monkeypatch: Any,
) -> None:
    """软 deadline 与取消同时生效：runner 收到同一绝对 deadline、令牌与显式 dt。"""
    token = CancelToken()
    fakes = _install_impl_fakes(
        monkeypatch,
        cancellation_during_first_plan=token,
        runner_cls=_SpyRunner,
    )
    called_after = time.monotonic()

    result = run_v12_episode_impl(
        _resolved_config(),
        soft_deadline_s=30.0,
        cancellation=token,
    )

    assert len(fakes.runner.run_kwargs) == 1
    run_kwargs = fakes.runner.run_kwargs[0]
    assert run_kwargs["cancellation"] is token
    assert run_kwargs["simulation_dt"] == 0.005
    deadline = run_kwargs["deadline_monotonic"]
    assert deadline is not None
    # 同一绝对截止时刻由 impl 折算一次后原样透传（不重置、不重算预算）。
    assert deadline >= called_after + 29.0
    assert deadline <= time.monotonic() + 31.0
    assert token.is_cancelled() is True
    assert fakes.executor.execute_calls == 0
    assert fakes.mpc.stop_calls == 1
    run_metrics = fakes.build_calls["run_metrics"]
    # 取消优先于超时：即便 deadline 仍有效，也归为 cancelled
    assert run_metrics["stop_reason"] == "cancelled"
    assert run_metrics["cancelled"] is True
    assert bool(run_metrics.get("timed_out", False)) is False
    assert result is fakes.sentinel_result


# ──────────────────────────────────────────────────────────────────────
# C 段（S3/MC-20）：真实 prepare / 真实多步 SimComponent / 真实 payload
#
# 规划器用最小替身加速（``_StubMPC``，只替换求解耗时，不替换受测边界）；
# 准备阶段、组装阶段、``SimComponent`` 物理步、results 聚合与
# ``build_episode_payload`` 全部为真实实现。
# ──────────────────────────────────────────────────────────────────────
class _StubMPC(_RunnerMPC):
    """装配期可构造的 MPC 替身：保留 runner/SimComponent 需要的接口。

    ``assemble_episode`` 以
    ``(planning, mpc_config, robot_limits=..., planning_env_factory=...,
    objective_factory=..., objective_inputs=...)``
    构造控制器，并读取 ``effective_backend``；``run_post_hit`` 读取
    ``ball_unreachable``。这里只补齐这些事实，规划步返回零控制；
    B2/T6 目标注入 kwargs 原样记录，不改变本文件受测的取消/安全边界。
    """

    effective_backend = "python-analytic"
    ball_unreachable = False

    def set_execution_safety_factory(self, factory: object) -> None:
        """R1-S02：装配可传入 worker 安全事实工厂；本替身只记录。"""
        self.execution_safety_factory = factory

    def __init__(
        self,
        planning: Any,
        mpc_config: Any,
        *,
        robot_limits: Any = None,
        planning_env_factory: Any = None,
        **objective_injection: Any,
    ) -> None:
        super().__init__()
        self.stop_calls = 0
        self.objective_injection = objective_injection
        self.execution_candidate_validator: Any = None
        self.execution_candidate_initializer: Any = None

    def set_execution_candidate_validator(self, validator: Any) -> None:
        """记录装配阶段注入的执行安全候选准入回调。"""
        self.execution_candidate_validator = validator

    def set_execution_candidate_initializer(self, initializer: Any) -> None:
        """记录装配阶段注入的候选初值修复回调。"""
        self.execution_candidate_initializer = initializer

    def step(
        self,
        ball_pos: Any,
        ball_vel: Any,
        arm_state: Any,
        *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ) -> Any:
        """S4/S7：显式 dt 的普通 run 会透传物理边界 n；本替身只转发。"""
        return super().step(
            ball_pos, ball_vel, arm_state, ball_estimate=ball_estimate
        )

    def stop(self) -> None:
        self.stop_calls += 1


_EARLY_STOP_PAYLOAD_KEYS = (
    "safety_evidence",
    "execution_outcome",
    "status",
    "execution_stop_reason",
    "emergency_stop_count",
)

# B2/S9（用户协调事项①）：安全停止次数与“评价被跳过原因”也必须随 payload
# 落盘，才能在同一持久化产物内独立核验终态事实。两者只在 metrics 中存在时
# 透传——例如未配置评价协议的早退不回填 evaluation_skipped_reason。
#
# C1-01（Codex 第 1 轮）：``timed_out``/``cancelled`` 是独立协作终止事实，
# 安全原因优先时也必须随 payload/磁盘产物保留；存在才写、False 也保留。
_OPTIONAL_TERMINAL_PAYLOAD_KEYS = (
    "safety_stop_count",
    "evaluation_skipped_reason",
    "timed_out",
    "cancelled",
)


def _assert_payload_matches_metrics(result: Any) -> dict[str, Any]:
    """真实结果 → ``build_episode_payload``：安全/评价终态键与 metrics 单源一致。"""
    from src.sim.artifacts.serialization import build_episode_payload

    payload = build_episode_payload(result)
    metrics = result.metrics
    for key in _EARLY_STOP_PAYLOAD_KEYS:
        assert key in metrics, f"metrics 缺少安全键 {key!r}"
        assert key in payload, f"payload 缺少安全键 {key!r}"
        if key == "safety_evidence":
            evidence = metrics["safety_evidence"]
            assert payload["safety_evidence"] == (
                None if evidence is None else json.loads(json.dumps(evidence))
            )
            continue
        assert payload[key] == metrics[key], key
    for key in _OPTIONAL_TERMINAL_PAYLOAD_KEYS:
        if key in metrics:
            assert key in payload, f"payload 缺少已存在的终态键 {key!r}"
            assert payload[key] == metrics[key], key
        else:
            assert key not in payload, f"payload 凭空补写缺失终态键 {key!r}"
    return payload


@pytest.mark.parametrize("cause", ["cancelled", "timed_out"])
@pytest.mark.parametrize("reachable", [True, False])
def test_facade_r1d_real_prepare_early_stop_reaches_payload(
    monkeypatch: Any, cause: str, reachable: bool
) -> None:
    """MC-20(e)：R1D 真实 prepare 早退 × 可达/不可达 × 取消/超时。

    通过公共 facade 走真实准备/结果路径；取消由真实 ``CancelToken`` 触发，
    超时由真实软 deadline 环境变量触发。零物理步、无伪造轨迹，安全五键
    经 ``build_episode_payload`` 单源贯通。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    ball_initial_state = None
    if not reachable:
        ball_initial_state = (
            np.array([100.0, 100.0, 100.0], dtype=np.float64),
            np.zeros(3, dtype=np.float64),
        )
    token = None
    if cause == "cancelled":
        token = CancelToken()
        token.cancel()
    else:
        monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "1e-9")

    result = run_v12_episode(
        config, ball_initial_state=ball_initial_state, cancellation=token
    )

    metrics = result.metrics
    expected_stop_reason = "wall_timeout" if cause == "timed_out" else "cancelled"
    expected_legacy = "timeout" if cause == "timed_out" else "cancelled"
    assert metrics["execution_outcome"] == cause
    assert metrics["status"] == "error"
    assert metrics["execution_stop_reason"] == expected_stop_reason
    assert metrics["failure_reason"] == expected_stop_reason
    assert metrics["post_hit_skipped_reason"] == expected_legacy
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert bool(metrics["unreachable"]) is (not reachable)
    # 未形成合法轨迹：X 只含初始帧、U 无行、球历史只含初态。
    assert len(result.U) == 0
    assert len(result.X) == 1
    assert len(result.ball_pos) == 1
    # safety_stop_count 按「存在即 1/max」聚合，不得因早退凭空 +1。
    assert metrics.get("safety_stop_count") == 0
    _assert_payload_matches_metrics(result)


def test_facade_r1d_cancel_during_first_executed_step_stops_physical_steps(
    monkeypatch: Any,
) -> None:
    """MC-20(a)：facade 贯通真实 impl/prepare/多步 SimComponent。

    真实 R1D 准备与组装、真实 ``SimComponent`` 物理步；仅规划器换替身。
    第一个执行步的 post_exec hook 取消令牌后，runner 必须在步边界停止：
    已执行步如实保留，但不再产生任何新增物理步，打后段被跳过。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    token = CancelToken()

    def _cancel_after_first_executed_step(_ctx: Any) -> None:
        token.cancel()

    monkeypatch.setattr(v12_episode_module, "MPCController", _StubMPC)
    result = run_v12_episode(
        config,
        cancellation=token,
        post_exec_hooks=(_cancel_after_first_executed_step,),
    )

    metrics = result.metrics
    assert token.is_cancelled() is True
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["cancelled"] is True
    assert bool(metrics.get("timed_out", False)) is False
    # 取消后不再产生物理步：已执行 1 步，U/X/球历史一一对应。
    assert metrics["total_steps"] == 1
    assert len(result.U) == 1
    assert len(result.X) == metrics["total_steps"] + 1
    assert len(result.ball_pos) == metrics["total_steps"] + 1
    assert metrics["post_hit_skipped_reason"] == "cancelled"
    assert metrics["post_hit_steps"] == 0
    assert metrics["execution_outcome"] == "cancelled"
    assert metrics["execution_stop_reason"] == "cancelled"
    assert metrics["failure_reason"] == "cancelled"
    _assert_payload_matches_metrics(result)


# ──────────────────────────────────────────────────────────────────────
# D 段（GLM-004）：安全停止 / 取消 / 超时 × 击打后 / 恢复阶段的真实边界贯通
#
# 真实 prepare/assemble/SimComponent/runner/results/build_episode_payload；
# 只替换慢求解器（_StubMPC）与受控受测边界注入：
# * 安全滤波：真实决策替身返回一次 (u, False)（拒绝之后的停止路径不动）；
# * 接触观察器：包一层受控触发，真实观察器仍推进相位与采样；
# * 单调时钟：同一边界到期；
# * 取消令牌：同一边界取消。
# 每个用例注释写明触发条件、受测边界与覆盖层级。
# ──────────────────────────────────────────────────────────────────────

_REAL_TIME = time


class _ExpiringClock:
    """可注入的单调时钟：``expired`` 置位后返回很大值，模拟边界到期。"""

    def __init__(self) -> None:
        self.expired = False

    def monotonic(self) -> float:
        return 1e9 if self.expired else _REAL_TIME.monotonic()

    def perf_counter(self) -> float:
        return _REAL_TIME.perf_counter()

    def sleep(self, seconds: float) -> None:
        _REAL_TIME.sleep(seconds)


class _RejectingSafetyFilter:
    """真实安全停止路径的拒绝替身：第 ``reject_on_call`` 次滤波返回 ``(u, False)``。

    ``reject_on_call`` 默认 1（主段首次滤波即拒绝，GLM-004 用例口径）；C2-01
    恢复段组合传 3（主段 2 个执行步各调用一次后，恢复段首次控制被拒绝），
    以便受测边界真正落在 ``run_recovery_hold`` 内。
    """

    emergency_stop_count = 0

    def __init__(
        self,
        cancellation: CancelToken | None = None,
        clock: _ExpiringClock | None = None,
        reject_on_call: int = 1,
    ) -> None:
        self._cancellation = cancellation
        self._clock = clock
        self._reject_on_call = int(reject_on_call)
        self.calls = 0

    def filter(self, u_cmd: Any, arm_state: Any) -> tuple[Any, bool]:
        self.calls += 1
        if self.calls < self._reject_on_call:
            return u_cmd, True
        if self.calls == self._reject_on_call:
            if self._cancellation is not None:
                self._cancellation.cancel()
            if self._clock is not None:
                self._clock.expired = True
        return u_cmd, False


class _ObserverTrigger:
    """真实接触观察器的受控触发包装（不改观察器采样语义）。"""

    def __init__(
        self,
        real_observer: Any,
        *,
        trigger_phase: str,
        cancellation: CancelToken | None = None,
        clock: _ExpiringClock | None = None,
        forced_stop_reason: str | None = None,
    ) -> None:
        self._real = real_observer
        self._trigger_phase = trigger_phase
        self._cancellation = cancellation
        self._clock = clock
        self._forced_stop_reason = forced_stop_reason
        self._current_phase: str | None = None
        self._fired = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def begin_phase(self, phase: str) -> None:
        self._real.begin_phase(phase)
        self._current_phase = phase

    def on_step(self, *args: Any, **kwargs: Any) -> Any:
        result = self._real.on_step(*args, **kwargs)
        if not self._fired and self._current_phase == self._trigger_phase:
            self._fired = True
            if self._cancellation is not None:
                self._cancellation.cancel()
            if self._clock is not None:
                self._clock.expired = True
        return result

    @property
    def stop_reason(self) -> str | None:
        if self._fired and self._forced_stop_reason is not None:
            return self._forced_stop_reason
        return self._real.stop_reason

    def finalize(self, **kwargs: Any) -> dict[str, Any]:
        evidence = self._real.finalize(**kwargs)
        if self._fired and self._forced_stop_reason is not None:
            evidence = dict(evidence)
            evidence["observed_forbidden_contact_steps"] = max(
                1, int(evidence.get("observed_forbidden_contact_steps") or 0)
            )
        return evidence


class _DoneAfterTwoMPC(_StubMPC):
    """主段两步后正常完成的最小替身（让 post_hit/恢复阶段可达）。"""

    @property
    def done(self) -> bool:
        return self.step_calls >= 2


def _install_rejecting_filter(
    monkeypatch: Any,
    *,
    cancellation: CancelToken | None = None,
    clock: _ExpiringClock | None = None,
    reject_on_call: int = 1,
) -> None:
    """把装配期的真实安全滤波替换为受控拒绝替身（只替换决策结果）。"""

    def _factory(*args: Any, **kwargs: Any) -> _RejectingSafetyFilter:
        return _RejectingSafetyFilter(
            cancellation=cancellation,
            clock=clock,
            reject_on_call=reject_on_call,
        )

    monkeypatch.setattr(_assembly_module, "PredictiveSafetyFilter", _factory)


def _install_observer_trigger(
    monkeypatch: Any,
    *,
    trigger_phase: str,
    cancellation: CancelToken | None = None,
    clock: _ExpiringClock | None = None,
    forced_stop_reason: str | None = None,
) -> None:
    """包装真实 ``build_contact_observer``：真实观察器仍推进相位/采样。"""
    real_builder = _assembly_module.build_contact_observer

    def _factory(model: Any, pairs: Any) -> _ObserverTrigger:
        return _ObserverTrigger(
            real_builder(model, pairs),
            trigger_phase=trigger_phase,
            cancellation=cancellation,
            clock=clock,
            forced_stop_reason=forced_stop_reason,
        )

    monkeypatch.setattr(_assembly_module, "build_contact_observer", _factory)


def _assert_payload_terminal(
    result: Any, *, expect_safety_stop: bool | None = None
) -> dict[str, Any]:
    """真实 build_episode_payload：终态事实与 metrics 单源一致。"""
    from src.sim.artifacts.serialization import build_episode_payload

    payload = build_episode_payload(result)
    metrics = result.metrics
    for key in ("status", "execution_outcome", "failure_reason"):
        assert key in metrics, f"metrics 缺少终态键 {key!r}"
        assert payload[key] == metrics[key], key
    if "safety_stop_count" in metrics:
        assert payload["safety_stop_count"] == metrics["safety_stop_count"]
    if "safety_evidence" in metrics:
        assert payload["safety_evidence"] == json.loads(
            json.dumps(metrics["safety_evidence"])
        )
    # C1-01：独立协作终止事实同口径透传（存在才写、False 也保留、缺失不代填）。
    for optional in (
        "execution_stop_reason",
        "evaluation_skipped_reason",
        "timed_out",
        "cancelled",
    ):
        if optional in metrics:
            assert payload[optional] == metrics[optional], optional
        else:
            assert optional not in payload
    if expect_safety_stop is not None:
        evidence = metrics["safety_evidence"]
        assert evidence is not None
        assert evidence["safety_stop_count"] == (1 if expect_safety_stop else 0)
    return payload


def _assert_disk_payload_terminal(result: Any, out_dir: Path) -> dict[str, Any]:
    """真实 v2 writer 落盘后读回 ``v12_episode.json``：磁盘终态与内存单源一致。

    C1-01/C1-03（Codex 第 1 轮）：只检查 ``build_episode_payload`` 的内存字典
    不足以证明持久化边界；这里调用真实 ``write_episode_artifacts`` 并读取磁盘
    JSON，逐键核对安全与协作终止事实（含独立 canceled/timed_out 布尔值）。
    """
    from src.sim.artifacts.snapshot import write_episode_artifacts
    from src.sim.artifacts.types import ARTIFACT_JSON_NAME

    payload = write_episode_artifacts(result, out_dir)
    disk = json.loads((out_dir / ARTIFACT_JSON_NAME).read_text(encoding="utf-8"))
    assert disk["schema"] == "v12_episode_v2"
    for key in ("status", "execution_outcome", "failure_reason"):
        assert disk[key] == payload[key], key
    for key in (
        "execution_stop_reason",
        "evaluation_skipped_reason",
        "safety_stop_count",
        "emergency_stop_count",
        "timed_out",
        "cancelled",
    ):
        if key in payload:
            assert disk[key] == payload[key], key
        else:
            assert key not in disk, f"磁盘产物凭空补写 {key!r}"
    if "safety_evidence" in payload:
        assert disk["safety_evidence"] == payload["safety_evidence"]
    return disk


def test_facade_filter_reject_same_boundary_cancel_keeps_both_facts(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """安全滤波拒绝 × 同边界取消：安全为主，取消事实保留并落盘。

    触发条件：首次 ``safety.filter`` 返回 ``(u, False)`` 同时置位取消令牌。
    受测边界：runner 检查点 8 的协作判定、post_hit 入口取消门控、结果归一、
    真实 payload 与真实 writer 磁盘 JSON 的终态一致性（C1-01）。
    设计上 unsafe 优先于 cancelled（R3-04），两者并存。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    token = CancelToken()
    _install_rejecting_filter(monkeypatch, cancellation=token)
    monkeypatch.setattr(v12_episode_module, "MPCController", _StubMPC)

    result = run_v12_episode(config, cancellation=token)

    metrics = result.metrics
    assert token.is_cancelled() is True
    # runner 的停止原因是 unsafe；post_hit 入口看到取消后把协作停止原因
    # 规范化为 cancelled（安全事实由 failure_reason/safety_evidence 保留）。
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["unsafe"] is True
    # 取消事实在同一协作边界被锁存（不是被安全事件吞掉）。
    assert metrics["cancelled"] is True
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert len(result.U) == 0
    assert len(result.X) == 1
    assert metrics["safety_stop_count"] == 1
    assert metrics["safety_evidence"]["safety_stop_count"] == 1
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "safety_filter_stop"
    assert metrics["post_hit_skipped_reason"] == "cancelled"
    _assert_payload_terminal(result, expect_safety_stop=True)
    # C1-01：真实结果 → 真实 writer → 磁盘 JSON，取消事实必须与安全原因共存。
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["cancelled"] is True
    assert disk["failure_reason"] == "safety_filter_stop"
    assert disk["safety_stop_count"] == 1


def test_facade_filter_reject_same_boundary_timeout_keeps_safety_priority(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """安全滤波拒绝 × 同边界超时：安全优先，timed_out 事实并存。

    触发条件：``R1D_SOFT_DEADLINE_S=30`` 提供真实绝对 deadline；首次滤波拒绝
    同时把注入单调时钟置为已到期，runner 在检查点 8 判超时。
    受测边界：安全优先的终止归因（stop_reason=unsafe）与超时事实保留。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    clock = _ExpiringClock()
    monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "30")
    _install_rejecting_filter(monkeypatch, clock=clock)
    monkeypatch.setattr(_episode_runner_module, "time", clock)
    monkeypatch.setattr(v12_episode_module, "MPCController", _StubMPC)

    result = run_v12_episode(config)

    metrics = result.metrics
    assert clock.expired is True
    assert metrics["stop_reason"] == "unsafe"
    assert metrics["unsafe"] is True
    assert metrics["timed_out"] is True
    assert bool(metrics.get("cancelled", False)) is False
    assert metrics["total_steps"] == 0
    assert metrics["safety_stop_count"] == 1
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "safety_filter_stop"
    assert metrics["post_hit_skipped_reason"] == "timed_out"
    _assert_payload_terminal(result, expect_safety_stop=True)
    # C1-01：真实结果 → 真实 writer → 磁盘 JSON，超时事实必须与安全原因共存。
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["timed_out"] is True
    assert disk["failure_reason"] == "safety_filter_stop"
    assert disk["safety_stop_count"] == 1


def test_facade_forbidden_contact_same_boundary_cancel_safety_wins(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """禁止接触 × 同边界取消：执行侧安全停止优先，取消事实不覆盖原因。

    触发条件：真实观察器在首个 execution 物理步记录禁止接触；包装层同时置位
    取消令牌。受测边界：执行侧停止（execution_stop_reason）优先于同边界取消，
    停止步恰记录一次，post_hit 跳过并回写取消事实。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    token = CancelToken()
    _install_observer_trigger(
        monkeypatch,
        trigger_phase="execution",
        cancellation=token,
        forced_stop_reason="observed_forbidden_contact",
    )
    monkeypatch.setattr(v12_episode_module, "MPCController", _StubMPC)

    result = run_v12_episode(config, cancellation=token)

    metrics = result.metrics
    assert token.is_cancelled() is True
    # post_hit 入口取消会把协作停止原因规范化为 cancelled；执行侧安全停止
    # 原因仍由 execution_stop_reason/failure_reason/safety_evidence 保留。
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["safety_stop_count"] == 1
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 0
    assert len(result.U) == 1
    assert len(result.X) == metrics["total_steps"] + 1
    # post_hit 入口先锁存全部事实：安全停止（execution_stop）优先于协作取消，
    # 因此 skupped_reason 为 execution_stop 而非 cancelled；取消事实仍记录。
    assert metrics["cancelled"] is True
    assert metrics["post_hit_steps"] == 0
    assert metrics["post_hit_skipped_reason"] == "execution_stop"
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "observed_forbidden_contact"
    _assert_payload_terminal(result, expect_safety_stop=True)
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["cancelled"] is True
    assert disk["failure_reason"] == "observed_forbidden_contact"


def test_facade_post_hit_same_boundary_cancel_stops_hold(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """击打后保持段 × 阶段内取消：保持 1 步后停止并回写取消事实。

    触发条件：主段两步正常 mpc_done；真实观察器在首个 post_hit 物理步置位取消
    令牌。受测边界：post_hit 保持循环内的协作取消（不是入口跳过），已完成步
    history/recorder 保留、不补步。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    token = CancelToken()
    _install_observer_trigger(monkeypatch, trigger_phase="post_hit", cancellation=token)
    monkeypatch.setattr(v12_episode_module, "MPCController", _DoneAfterTwoMPC)

    result = run_v12_episode(config, cancellation=token)

    metrics = result.metrics
    assert token.is_cancelled() is True
    # 阶段内取消锁存后，post_hit 把停止原因规范化为 cancelled。
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 2
    assert metrics["cancelled"] is True
    assert bool(metrics.get("timed_out", False)) is False
    assert metrics["post_hit_steps"] == 1
    assert metrics["post_hit_skipped_reason"] == "cancelled"
    assert metrics["execution_outcome"] == "cancelled"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "cancelled"
    _assert_payload_terminal(result)
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["cancelled"] is True
    assert disk.get("timed_out", False) is False


def test_facade_post_hit_same_boundary_timeout_stops_hold(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """击打后保持段 × 阶段内超时：保持 1 步后停止并回写 timed_out。

    触发条件：主段两步正常 mpc_done；真实观察器在首个 post_hit 物理步把注入的
    post_hit 单调时钟置为到期。受测边界：保持循环边界检查（入口后才到期），
    已完成步保留、timed_out 事实进入同一 payload。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    clock = _ExpiringClock()
    monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "30")
    _install_observer_trigger(monkeypatch, trigger_phase="post_hit", clock=clock)
    monkeypatch.setattr(_post_hit_module, "time", clock)
    monkeypatch.setattr(v12_episode_module, "MPCController", _DoneAfterTwoMPC)

    result = run_v12_episode(config)

    metrics = result.metrics
    assert clock.expired is True
    assert metrics["stop_reason"] == "timeout"
    assert metrics["total_steps"] == 2
    assert metrics["timed_out"] is True
    assert bool(metrics.get("cancelled", False)) is False
    assert metrics["post_hit_steps"] == 1
    # 阶段内到期路径返回实际步数且不写跳过原因（由 timed_out 事实归因）。
    assert metrics.get("post_hit_skipped_reason") is None
    assert metrics["execution_outcome"] == "timed_out"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "wall_timeout"
    _assert_payload_terminal(result)
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["timed_out"] is True
    assert disk.get("cancelled", False) is False


def test_facade_recovery_same_boundary_timeout_skips_evaluation(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """评价恢复段 × 入口超时：真实 recovery 返回 timed_out 并跳过评价。

    触发条件：评价协议 total_steps=8；主段两步正常完成后，注入的 recovery 单调
    时钟立即到期。受测边界：真实 ``run_recovery_hold`` 入口 deadline 判定、
    ``evaluation_skipped_reason`` 与 post_hit 跳过原因写回同一结果与 payload。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    clock = _ExpiringClock()
    clock.expired = True
    protocol = EvaluationProtocol(
        total_steps=12,
        min_post_contact_steps=4,
        contact_deadline_step=8,
        settle_window_steps=2,
    )
    monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "30")
    monkeypatch.setattr(_recovery_module, "time", clock)
    monkeypatch.setattr(v12_episode_module, "MPCController", _DoneAfterTwoMPC)

    result = run_v12_episode(config, evaluation_protocol=protocol)

    metrics = result.metrics
    # 恢复段入口超时把协作停止原因规范化为 timeout；安全/评价事实另行保留。
    assert metrics["stop_reason"] == "timeout"
    assert metrics["total_steps"] == 2
    assert metrics["timed_out"] is True
    assert metrics["evaluation_skipped_reason"] == "wall_timeout"
    assert metrics["post_hit_steps"] == 0
    assert metrics["post_hit_skipped_reason"] == "timeout"
    assert metrics["execution_outcome"] == "timed_out"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "wall_timeout"
    _assert_payload_terminal(result)
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["timed_out"] is True
    assert disk["evaluation_skipped_reason"] == "wall_timeout"


def test_facade_evaluation_branch_cancel_skips_recovery_and_evaluation(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """评价分支 × 主段尾部取消：不进入恢复段而跳过评价，取消事实落盘。

    触发条件：评价协议 total_steps=8；第 2 个执行步的 post_exec hook 置位取消
    令牌（主段在此正常两步后取消）。受测边界：编排层取消优先——恢复段不再被
    调用，evaluation_skipped_reason/post_hit 跳过原因与 payload 一致。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    protocol = EvaluationProtocol(
        total_steps=12,
        min_post_contact_steps=4,
        contact_deadline_step=8,
        settle_window_steps=2,
    )
    token = CancelToken()
    executed_steps: list[int] = []

    def _cancel_after_second_step(_ctx: Any) -> None:
        executed_steps.append(1)
        if len(executed_steps) == 2:
            token.cancel()

    monkeypatch.setattr(v12_episode_module, "MPCController", _DoneAfterTwoMPC)
    result = run_v12_episode(
        config,
        evaluation_protocol=protocol,
        cancellation=token,
        post_exec_hooks=(_cancel_after_second_step,),
    )

    metrics = result.metrics
    assert len(executed_steps) == 2
    assert token.is_cancelled() is True
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["total_steps"] == 2
    assert metrics["cancelled"] is True
    assert metrics["evaluation_skipped_reason"] == "cancelled"
    assert metrics["post_hit_steps"] == 0
    assert metrics["post_hit_skipped_reason"] == "cancelled"
    assert metrics["execution_outcome"] == "cancelled"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "cancelled"
    _assert_payload_terminal(result)
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["cancelled"] is True
    assert disk["evaluation_skipped_reason"] == "cancelled"


def test_facade_recovery_step_cancel_stops_without_extra_steps(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """恢复保持段 × 阶段内取消：真实进入恢复 1 物理步后停止，不补步。

    触发条件：主段两步 mpc_done（``_DoneAfterTwoMPC``）后进入评价协议恢复段；
    真实观察器在首个 recovery 物理步置位取消令牌。
    受测边界（C1-03）：必须真正进入 ``run_recovery_hold`` 的逐步控制路径
    （不是在主段第二步取消），取消后不再新增物理步；取消事实经 result →
    ``build_episode_payload`` → 真实 writer 磁盘 JSON 一致。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    token = CancelToken()
    _install_observer_trigger(
        monkeypatch,
        trigger_phase="recovery",
        cancellation=token,
    )
    monkeypatch.setattr(v12_episode_module, "MPCController", _DoneAfterTwoMPC)
    protocol = EvaluationProtocol(
        total_steps=12,
        min_post_contact_steps=4,
        contact_deadline_step=8,
        settle_window_steps=2,
    )

    result = run_v12_episode(
        config, evaluation_protocol=protocol, cancellation=token
    )

    metrics = result.metrics
    assert token.is_cancelled() is True
    assert metrics["total_steps"] == 2
    # 主段 2 步 + 恢复段恰好 1 步（取消在该步 execute 返回后的协作边界命中），
    # 之后不再补步：history 长度即物理步证据。
    assert len(result.U) == 3
    assert len(result.X) == 4
    assert len(result.ball_pos) == 4
    assert metrics["stop_reason"] == "cancelled"
    assert metrics["cancelled"] is True
    assert metrics["evaluation_skipped_reason"] == "cancelled"
    assert metrics["post_hit_steps"] == 0
    assert metrics["post_hit_skipped_reason"] == "cancelled"
    assert metrics["execution_outcome"] == "cancelled"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "cancelled"
    assert metrics["safety_stop_count"] == 0
    _assert_payload_terminal(result)
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["cancelled"] is True
    assert disk["failure_reason"] == "cancelled"
    assert disk.get("timed_out", False) is False


def test_facade_post_hit_forbidden_contact_and_timeout_keep_safety_priority(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """禁止接触 × 待判超时（post-hit 相位）：安全事实与超时事实并存。

    触发条件：主段两步正常 mpc_done；``R1D_SOFT_DEADLINE_S=30`` 提供真实绝对
    deadline；真实观察器首个 post_hit 物理步记录禁止接触并把注入单调时钟置为
    已到期（``_post_hit_module.time`` 必须被真实接线，否则用例不覆盖生产时钟）。
    受测边界：保持循环在记录执行侧安全停止原因后**补查同一边界终态事实**
    （C1-03），因此 ``timed_out`` 与安全原因同时保留；``stop_reason`` 按既有
    ``_latch_terminal_fact`` 语义规范化为 ``timeout``，安全归因由
    ``execution_stop_reason``/``failure_reason``/``safety_evidence`` 保留。
    """
    from test_episode_safety_evidence import _r1d_short_config

    config = _r1d_short_config()
    clock = _ExpiringClock()
    monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "30")
    _install_observer_trigger(
        monkeypatch,
        trigger_phase="post_hit",
        clock=clock,
        forced_stop_reason="observed_forbidden_contact",
    )
    # C1-03：此前只创建时钟未接线，导致本用例未真正覆盖 post_hit 的 deadline
    # 判定；这里把模块级 time 命名空间替换为同一注入时钟。
    monkeypatch.setattr(_post_hit_module, "time", clock)
    monkeypatch.setattr(v12_episode_module, "MPCController", _DoneAfterTwoMPC)

    result = run_v12_episode(config)

    metrics = result.metrics
    assert clock.expired is True
    # 同一边界补查：超时事实被保留，规范化停止原因为 timeout。
    assert metrics["stop_reason"] == "timeout"
    assert metrics["timed_out"] is True
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["safety_stop_count"] == 1
    assert metrics["total_steps"] == 2
    assert metrics["post_hit_steps"] == 1
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["failure_reason"] == "observed_forbidden_contact"
    _assert_payload_terminal(result, expect_safety_stop=True)
    # C1-01/C1-03：磁盘产物必须同时保留安全原因与独立超时事实。
    disk = _assert_disk_payload_terminal(result, tmp_path)
    assert disk["timed_out"] is True
    assert disk["failure_reason"] == "observed_forbidden_contact"
    assert disk["safety_stop_count"] == 1
    assert disk.get("cancelled", False) is False


# ──────────────────────────────────────────────────────────────────────
# C2-01（Codex 第 2 轮）：恢复段安全失败与同边界取消/超时并存的真实边界
#
# 生产事实：`run_recovery_hold` 的安全滤波拒绝分支与执行侧安全停止分支
# 都先于“同一物理步边界”的终态事实补查返回。安全原因必须保持主原因，
# 但同一边界已经发生的取消/超时必须写入既有 `run_metrics` 事实通道，
# 由编排层（`execution._run_after_main_phase`）读取后跳过恢复后评价，
# 而不是把独立事实投影成“安全失败 + 仍评价”。
# ──────────────────────────────────────────────────────────────────────
def _run_recovery_safety_same_boundary(
    monkeypatch: Any,
    tmp_path: Path,
    *,
    cause: str,
    boundary: str,
) -> tuple[Any, dict[str, Any]]:
    """跑“恢复段安全 × 同边界取消/超时”组合，返回结果与磁盘产物。

    Args:
        monkeypatch: pytest monkeypatch。
        tmp_path: 真实 writer 输出目录。
        cause: ``"cancelled"`` 或 ``"timed_out"``。
        boundary: ``"filter_reject"``（安全滤波拒绝，拒绝步不执行）或
            ``"execution_stop"``（恢复段真实执行一步后观测到安全停止）。

    Returns:
        ``(result, disk_payload)``。
    """
    from test_episode_safety_evidence import _r1d_short_config

    token = CancelToken() if cause == "cancelled" else None
    clock = _ExpiringClock() if cause == "timed_out" else None
    if clock is not None:
        monkeypatch.setenv("R1D_SOFT_DEADLINE_S", "30")
        # 真实 recovery 模块使用 ``time.monotonic`` 作为默认时钟：替换模块
        # 级 time 命名空间即可让同一边界到期进入真实 `_terminal_fact` 判定。
        monkeypatch.setattr(_recovery_module, "time", clock)
    if boundary == "filter_reject":
        # 主段两步各调用一次滤波后，恢复段首次控制被拒绝：受测边界在
        # ``run_recovery_hold`` 内，而不是主段第一步。
        _install_rejecting_filter(
            monkeypatch,
            cancellation=token,
            clock=clock,
            reject_on_call=3,
        )
    else:
        _install_observer_trigger(
            monkeypatch,
            trigger_phase="recovery",
            cancellation=token,
            clock=clock,
            forced_stop_reason="observed_forbidden_contact",
        )
    monkeypatch.setattr(v12_episode_module, "MPCController", _DoneAfterTwoMPC)
    protocol = EvaluationProtocol(
        total_steps=12,
        min_post_contact_steps=4,
        contact_deadline_step=8,
        settle_window_steps=2,
    )
    result = run_v12_episode(
        _r1d_short_config(),
        evaluation_protocol=protocol,
        cancellation=token,
    )
    if token is not None:
        assert token.is_cancelled() is True
    if clock is not None:
        assert clock.expired is True
    # 停止后不评价：评价对象与后段跳过事实同时成立。
    assert result.evaluation is None
    disk = _assert_disk_payload_terminal(result, tmp_path)
    return result, disk


def _assert_recovery_safety_terminal(
    result: Any,
    disk: dict[str, Any],
    *,
    cause: str,
    boundary: str,
) -> None:
    """断言安全主原因与独立终态事实在内存结果、真实磁盘 payload 中一致。"""
    metrics = result.metrics
    fact_key = cause
    other_key = "timed_out" if cause == "cancelled" else "cancelled"
    expected_skip = "cancelled" if cause == "cancelled" else "wall_timeout"
    expected_skip_post_hit = "cancelled" if cause == "cancelled" else "timeout"
    expected_stop = "cancelled" if cause == "cancelled" else "timeout"
    expected_safety = (
        "observed_forbidden_contact"
        if boundary == "execution_stop"
        else "safety_filter_stop"
    )
    # 独立终态事实：两种 cause 均进入 metrics 与磁盘，不存在“丢标志”。
    assert metrics[fact_key] is True, fact_key
    assert bool(metrics.get(other_key, False)) is False, other_key
    assert disk[fact_key] is True, fact_key
    assert bool(disk.get(other_key, False)) is False, other_key
    # 安全原因优先：failure/execution_stop_reason 仍为安全事实（滤波拒绝
    # 记 safety_filter_stop；执行侧观测记 observed_forbidden_contact）。
    assert metrics["failure_reason"] == expected_safety
    assert metrics["execution_stop_reason"] == expected_safety
    assert metrics["stop_reason"] == expected_stop
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["safety_stop_count"] == 1
    # 停止后不评价：评价跳过原因与后段跳过原因写入同一份结果。
    assert metrics["evaluation_skipped_reason"] == expected_skip
    assert metrics["post_hit_steps"] == 0
    assert metrics["post_hit_skipped_reason"] == expected_skip_post_hit
    assert disk["evaluation_skipped_reason"] == expected_skip
    # 步数：主段 2 步；滤波拒绝不执行物理步；执行侧安全停止恰执行 1 步，
    # 之后不再追加（history 长度即物理步证据，含初始帧的三类为 n+1）。
    assert metrics["total_steps"] == 2
    if boundary == "filter_reject":
        assert len(result.U) == 2
        assert len(result.X) == 3
        assert len(result.ball_pos) == 3
    else:
        assert len(result.U) == 3
        assert len(result.X) == 4
        assert len(result.ball_pos) == 4
    assert disk["failure_reason"] == expected_safety


def test_facade_recovery_filter_reject_cancel_keeps_terminal_fact(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """恢复段滤波拒绝 × 取消：拒绝步不执行，但取消事实必须保留并跳过评价。

    触发条件：主段两步 mpc_done；真实 ``safety.filter`` 在恢复段首次调用时
    返回拒绝，同一边界取消令牌置位。
    受测边界（C2-01）：滤波拒绝分支返回前的同边界终态补查；拒绝步不执行、
    不补步；安全原因优先，取消事实经 result → 真实 writer 磁盘一致。
    """
    result, disk = _run_recovery_safety_same_boundary(
        monkeypatch, tmp_path, cause="cancelled", boundary="filter_reject",
    )
    _assert_recovery_safety_terminal(
        result, disk, cause="cancelled", boundary="filter_reject",
    )


def test_facade_recovery_filter_reject_timeout_keeps_terminal_fact(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """恢复段滤波拒绝 × 超时：拒绝步不执行，但超时事实必须保留并跳过评价。

    触发条件：主段两步 mpc_done；``R1D_SOFT_DEADLINE_S=30`` 提供真实绝对
    deadline；真实 ``safety.filter`` 首次拒绝时注入时钟到期。
    受测边界（C2-01）：滤波拒绝分支的同边界 ``_terminal_fact`` 补查与
    ``run_metrics["timed_out"]`` 锁存；拒绝步不执行、不补步。
    """
    result, disk = _run_recovery_safety_same_boundary(
        monkeypatch, tmp_path, cause="timed_out", boundary="filter_reject",
    )
    _assert_recovery_safety_terminal(
        result, disk, cause="timed_out", boundary="filter_reject",
    )


def test_facade_recovery_execution_safety_cancel_keeps_terminal_fact(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """恢复段执行侧安全停止 × 取消：完整步恰记一次，取消事实保留并跳过评价。

    触发条件：主段两步 mpc_done；真实观察器在恢复段首个物理步记录禁止接触并
    置位取消令牌；``sim_component.execution_stop_reason`` 锁存安全停止。
    受测边界（C2-01）：执行侧安全停止分支返回前补查同一边界终态事实；该物理
    步完整执行并仅记录一次（主段 2 + 恢复 1 = 3 行），不再追加。
    """
    result, disk = _run_recovery_safety_same_boundary(
        monkeypatch, tmp_path, cause="cancelled", boundary="execution_stop",
    )
    _assert_recovery_safety_terminal(
        result, disk, cause="cancelled", boundary="execution_stop",
    )


def test_facade_recovery_execution_safety_timeout_keeps_terminal_fact(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    """恢复段执行侧安全停止 × 超时：完整步恰记一次，超时事实保留并跳过评价。

    触发条件：主段两步 mpc_done；``R1D_SOFT_DEADLINE_S=30``；真实观察器在
    恢复段首个物理步记录禁止接触并把注入时钟置为到期。
    受测边界（C2-01）：执行侧安全停止分支返回前的同边界终态补查；超时事实
    与安全原因并存，评价被跳过。
    """
    result, disk = _run_recovery_safety_same_boundary(
        monkeypatch, tmp_path, cause="timed_out", boundary="execution_stop",
    )
    _assert_recovery_safety_terminal(
        result, disk, cause="timed_out", boundary="execution_stop",
    )
