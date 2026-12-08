"""执行安全证据（S3/S4/S5）单元与集成测试（B3/S9）。

覆盖范围（与 design.md §2–§5、contracts.md S3/S4/S5/S6 对应）：

1. ``results.finalize_execution_status`` 的执行状态映射（completed/failed、
   ``execution_stop_reason`` 规范化）；
2. ``EpisodeRunner`` 的停止传播：执行后观测停止、初始位形停止、正常路径返回
   键集合与旧版逐字一致；
3. ``post_hit._run_post_hit_hold`` 的观测截断与门控；
4. ``run_recovery_hold`` 的观测截断与既有门禁不回归；
5. 产物序列化（``build_episode_payload``）的五个顶层安全元数据键；
6. 评分合同：legacy_v1 的 19 键输出与冻结实现（e8416ef）逐字段一致、
   v2（r1d_execution_safety_v2）的 23 键结构与三类 failure_reason；
7. 真实 R1D 短回合端到端：安全证据从观察器经 metrics/评分证据/产物单源贯通。

测试纪律：不修改 ``src/``、不放宽既有断言、不引入 skip；真实仿真只跑
小预算短回合（total_steps=60），避免长仿真。
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.episode_runner import EpisodeRunner
from src.perception.types import BallEstimate
from src.sim.artifacts.serialization import build_episode_payload
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.assessment.records import (
    EvaluationEvidence,
    RecoveryOutcome,
)
from src.sim.episode.assessment.recovery import run_recovery_hold
from src.sim.episode.assessment.scoring import (
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    EVALUATION_CONTRACT_VERSION_V3,
    evaluate_evidence,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol
from src.sim.episode.execution import _finalize_safety_evidence
from src.sim.episode.post_hit import (
    _POST_HIT_STEPS,
    _apply_post_hit_phase,
    _run_post_hit_hold,
)
from src.sim.episode.results import (
    _inject_execution_status,
    _resolve_failure_reason,
    finalize_execution_status,
)
from src.sim.episode.types import V12EpisodeResult


class _PassThroughPostHitSafety:
    """测试替身：显式提供必需 safety 协议，不改写控制/不拒绝。"""

    def __init__(self) -> None:
        self.emergency_stop_count = 0
        self.last_stop_reason: str | None = None


    def filter(self, u: np.ndarray, arm_state: np.ndarray) -> tuple[np.ndarray, bool]:
        return np.asarray(u, dtype=np.float64).copy(), True


_PASS_THROUGH_SAFETY = _PassThroughPostHitSafety()


_REPO_ROOT = Path(__file__).resolve().parents[1]
_H2_TEST = _REPO_ROOT / "tests" / "test_episode_assessment_equivalence.py"
_H2_MODULE_NAME = "_episode_assessment_h2_harness_b3"

# 历史冻结实现 checkout（H2 层基线，e8416ef）；优先级：环境变量显式指定。
# 缺省路径遵循仓库文档约定 <ROOT>/.worktrees/r1d-sim-integrity-history
# （与 tests/test_episode_assessment_equivalence.py、baseline_contract.py 一致）。
_LEGACY_BASE_ENV_VAR = "EPISODE_ASSESSMENT_LEGACY_BASE"
_DEFAULT_LEGACY_BASE = (
    _REPO_ROOT / ".worktrees" / "r1d-sim-integrity-history"
)
_FROZEN_LEGACY_HEAD = "e8416ef05e24a6757bbf778615ed07c17c79134f"

# legacy_v1 的 19 个顶层键（冻结；不得新增/删减）。
_LEGACY_OUTPUT_KEYS = (
    "schema",
    "index_convention",
    "protocol_version",
    "protocol_hash",
    "status",
    "safe_complete_success",
    "failure_reason",
    "contact_success",
    "contact",
    "post_contact_steps",
    "min_post_contact_steps",
    "evaluated_steps",
    "total_steps",
    "evidence_issues",
    "safety",
    "settle",
    "metrics",
    "recovery",
    "run_metrics",
)

# v2 在 legacy 19 键之外新增的 4 个顶层键（design §4：19 + 4 = 23）。
_V2_NEW_OUTPUT_KEYS = (
    "evaluation_contract_version",
    "safety_evidence",
    "safety_pass",
    "safety_problems",
)

# S3 的 12 个安全证据字段（顺序与 finalize 输出一致）。
_SAFETY_EVIDENCE_KEYS = (
    "version",
    "applicability",
    "sampling_complete",
    "executed_physical_steps",
    "observed_forbidden_contact_steps",
    "initial_forbidden_contact",
    "first_observed_forbidden_contact",
    "events",
    "safety_stop_count",
    "emergency_stop_count",
    "incomplete_reasons",
    "observation_error",
)


# ---------------------------------------------------------------------------
# 通用构造辅助
# ---------------------------------------------------------------------------


def _applicable_safety_evidence(**overrides: Any) -> dict[str, Any]:
    """构造一份“适用且完整、无违例”的 S3 安全证据（字段可覆盖）。"""
    evidence: dict[str, Any] = {
        "version": 1,
        "applicability": "applicable",
        "sampling_complete": True,
        "executed_physical_steps": 24,
        "observed_forbidden_contact_steps": 0,
        "initial_forbidden_contact": False,
        "first_observed_forbidden_contact": None,
        "events": [],
        "safety_stop_count": 0,
        "emergency_stop_count": 0,
        "incomplete_reasons": [],
        "observation_error": None,
    }
    evidence.update(overrides)
    return evidence


def _load_h2_module() -> ModuleType:
    """按路径加载 H2 harness 模块（与既有 H3 测试共用同一加载方式）。"""
    cached = sys.modules.get(_H2_MODULE_NAME)
    if cached is not None:
        return cached
    if not _H2_TEST.is_file():
        pytest.fail(f"H2 harness 文件不存在：{_H2_TEST}；本测试不得 skip。", pytrace=False)
    spec = importlib.util.spec_from_file_location(_H2_MODULE_NAME, _H2_TEST)
    if spec is None or spec.loader is None:  # pragma: no cover - 防御分支
        pytest.fail(f"无法按路径加载 H2 harness：{_H2_TEST}；本测试不得 skip。", pytrace=False)
    module = importlib.util.module_from_spec(spec)
    sys.modules[_H2_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


def _legacy_base_root() -> Path:
    """返回冻结实现 checkout 路径（缺失即明确失败，不退化为 skip）。"""
    configured = os.environ.get(_LEGACY_BASE_ENV_VAR)
    root = Path(configured) if configured else _DEFAULT_LEGACY_BASE
    if not root.is_dir():
        pytest.fail(
            f"冻结实现 checkout 不存在：{root}；H2 逐字段对照需要它，"
            f"可用 {_LEGACY_BASE_ENV_VAR} 显式指定，本测试不得 skip。",
            pytrace=False,
        )
    return root


# ---------------------------------------------------------------------------
# 1. 执行状态映射（results.finalize_execution_status）
# ---------------------------------------------------------------------------


def test_finalize_execution_status_completed_when_no_evidence() -> None:
    """无安全证据、无停止原因：completed/ok，execution_stop_reason 为 None。"""
    status = finalize_execution_status({"unsafe": False})
    assert status == {
        "execution_outcome": "completed",
        "status": "ok",
        "execution_stop_reason": None,
    }


def test_finalize_execution_status_completed_when_applicable_clean() -> None:
    """适用且完整的“零违例”证据不改变 completed 判定。"""
    evidence = _applicable_safety_evidence()
    status = finalize_execution_status({"unsafe": False}, safety_evidence=evidence)
    assert status["execution_outcome"] == "completed"
    assert status["status"] == "ok"
    assert status["execution_stop_reason"] is None


def test_finalize_execution_status_failed_when_initial_violation() -> None:
    """初始位形违例锁定 failed/error，停止原因规范化为 observed_forbidden_contact。"""
    evidence = _applicable_safety_evidence(initial_forbidden_contact=True)
    status = finalize_execution_status({"unsafe": False}, safety_evidence=evidence)
    assert status == {
        "execution_outcome": "failed",
        "status": "error",
        "execution_stop_reason": "observed_forbidden_contact",
    }


def test_finalize_execution_status_failed_when_observed_steps() -> None:
    """执行期实际违例步数大于 0：failed/error + observed_forbidden_contact。"""
    evidence = _applicable_safety_evidence(observed_forbidden_contact_steps=2)
    status = finalize_execution_status({"unsafe": False}, safety_evidence=evidence)
    assert status["execution_outcome"] == "failed"
    assert status["status"] == "error"
    assert status["execution_stop_reason"] == "observed_forbidden_contact"


def test_finalize_execution_status_failed_when_sampling_incomplete() -> None:
    """证据不完整（sampling_complete=False）不得判 completed；规范化 observation_error。"""
    evidence = _applicable_safety_evidence(sampling_complete=False)
    status = finalize_execution_status({"unsafe": False}, safety_evidence=evidence)
    assert status["execution_outcome"] == "failed"
    assert status["status"] == "error"
    assert status["execution_stop_reason"] == "observation_error"


def test_finalize_execution_status_failed_when_observation_error() -> None:
    """观察器故障锁存 observation_error 时停止原因取 observation_error。"""
    evidence = _applicable_safety_evidence(
        observation_error="RuntimeError: boom",
        incomplete_reasons=["sampling_error:post_state_query"],
    )
    status = finalize_execution_status({"unsafe": False}, safety_evidence=evidence)
    assert status["execution_outcome"] == "failed"
    assert status["execution_stop_reason"] == "observation_error"


def test_finalize_execution_status_not_applicable_is_not_safety_failure() -> None:
    """not_applicable 证据（RM65/旧路径）不得被当作安全失败（S1）。"""
    evidence = _applicable_safety_evidence(
        applicability="not_applicable",
        sampling_complete=False,
        executed_physical_steps=None,
        observed_forbidden_contact_steps=None,
        initial_forbidden_contact=None,
    )
    status = finalize_execution_status({"unsafe": False}, safety_evidence=evidence)
    assert status["execution_outcome"] == "completed"
    assert status["status"] == "ok"
    assert status["execution_stop_reason"] is None


def test_finalize_execution_status_unsafe_maps_safety_filter_stop() -> None:
    """预测安全滤波拒绝：failed/error + safety_filter_stop。"""
    status = finalize_execution_status({"unsafe": True})
    assert status == {
        "execution_outcome": "failed",
        "status": "error",
        "execution_stop_reason": "safety_filter_stop",
    }


@pytest.mark.parametrize(
    ("raw_reason", "expected"),
    [
        ("observed_forbidden_contact", "observed_forbidden_contact"),
        ("observation_error", "observation_error"),
    ],
)
def test_finalize_execution_status_normalizes_raw_stop_reason(
    raw_reason: str, expected: str
) -> None:
    """run_metrics 已锁存停止原因时即使无证据也判 failed/error。"""
    status = finalize_execution_status(
        {"unsafe": False, "execution_stop_reason": raw_reason}
    )
    assert status["execution_outcome"] == "failed"
    assert status["status"] == "error"
    assert status["execution_stop_reason"] == expected


def test_finalize_execution_status_reads_recovery_safety_stop() -> None:
    """恢复段安全停止（run_metrics 携带 recovery 事实）同样判 failed/error。"""
    run_metrics = {
        "unsafe": False,
        "recovery": {
            "failed": True,
            "failure_reason": "observed_forbidden_contact",
            "safety_stop_reason": "observed_forbidden_contact",
        },
    }
    status = finalize_execution_status(run_metrics)
    assert status["execution_outcome"] == "failed"
    assert status["execution_stop_reason"] == "observed_forbidden_contact"


def test_finalize_execution_status_does_not_mutate_run_metrics() -> None:
    """纯函数：不修改入参 run_metrics 与 safety_evidence。"""
    run_metrics = {"unsafe": False}
    evidence = _applicable_safety_evidence(observed_forbidden_contact_steps=1)
    snapshot = json.loads(json.dumps(evidence))
    metrics_snapshot = dict(run_metrics)
    finalize_execution_status(run_metrics, safety_evidence=evidence)
    assert run_metrics == metrics_snapshot
    assert evidence == snapshot


def test_inject_execution_status_writes_five_top_level_keys() -> None:
    """_inject_execution_status 把五个安全元数据键写入 metrics 顶层。"""
    metrics: dict[str, Any] = {"total_steps": 4}
    evidence = _applicable_safety_evidence(
        observed_forbidden_contact_steps=1,
        emergency_stop_count=3,
    )
    _inject_execution_status(metrics, safety_evidence=evidence)
    assert metrics["safety_evidence"] is evidence
    assert metrics["execution_outcome"] == "failed"
    assert metrics["status"] == "error"
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["emergency_stop_count"] == 3


def test_resolve_failure_reason_maps_safety_causes() -> None:
    """build_result 的 failure_reason 优先映射两类观测停止原因。"""
    base = {"run_metrics": {"error": None, "unsafe": False}, "ball_unreachable": False}
    assert _resolve_failure_reason(
        **base,
        stop_reason=None,
        execution_stop_reason="observed_forbidden_contact",
    ) == "observed_forbidden_contact"
    assert _resolve_failure_reason(
        **base,
        stop_reason=None,
        execution_stop_reason="observation_error",
    ) == "safety_evidence_incomplete"
    # 无观测停止原因时保持 legacy 顺序。
    assert (
        _resolve_failure_reason(
            **base, stop_reason="unsafe", execution_stop_reason=None
        )
        == "safety_filter_stop"
    )
    assert (
        _resolve_failure_reason(
            **base, stop_reason="mpc_done", execution_stop_reason=None
        )
        is None
    )


# ---------------------------------------------------------------------------
# 2. EpisodeRunner 停止传播
# ---------------------------------------------------------------------------


class _FakeMPC:
    """Mock MPC：第 done_after 步后 done。"""

    def __init__(self, done_after: int = 5) -> None:
        self._step = 0
        self._done_after = done_after
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0

    def start(self, ball_pos, ball_vel, arm_state, *, ball_estimate: object | None = None) -> None:
        self.start_calls += 1

    def step(
        self,
        ball_pos,
        ball_vel,
        arm_state,
        *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ):
        del ball_estimate
        from src.ilqt.mpc_controller import MPCStepResult

        self.step_calls += 1
        self._step += 1
        if self._step >= self._done_after:
            self._done = True
        return MPCStepResult(u_cmd=np.zeros(7), phase="far", k_hit=10)

    def stop(self) -> None:
        self.stop_calls += 1

    @property
    def done(self) -> bool:
        return getattr(self, "_done", False)


class _FakePerception:
    """Mock 感知：可配置第 N 步后返回 None（球状态不可用）。"""

    def __init__(self, none_after: int | None = None) -> None:
        self._step = 0
        self._none_after = none_after

    def get_ball_state(self, step: int = 0):
        self._step += 1
        if self._none_after is not None and self._step > self._none_after:
            return None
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
        self._step = 0


class _FakeSafety:
    """Mock 安全滤波：总是放行。"""

    def filter(self, u_cmd, arm_state):
        return u_cmd, True


class _StopExecutor:
    """Mock 执行器：可锁存执行侧停止原因，并记录执行/推进调用。"""

    def __init__(
        self,
        *,
        initial_reason: str | None = None,
        stop_after_executes: int | None = None,
        stop_reason: str = "observed_forbidden_contact",
    ) -> None:
        self.executed: list[np.ndarray] = []
        self._reason = initial_reason
        self._stop_after = stop_after_executes
        self._stop_reason = stop_reason

    @property
    def execution_stop_reason(self) -> str | None:
        return self._reason

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(14)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.executed.append(np.asarray(u_cmd, dtype=np.float64).copy())
        if self._stop_after is not None and len(self.executed) >= self._stop_after:
            # 该步真实执行完成后再锁存停止原因（模拟观察器在本步采样到违例）。
            self._reason = self._stop_reason


def _run_with_executor(executor: Any, *, max_steps: int = 10):
    """用固定 mock 组合跑一次普通 runner，返回 (metrics, mpc)。

    S7：普通 run 在 n>0 的球读取需要显式物理步长（生产 SimComponent 的 dt=0.005）。
    """
    mpc = _FakeMPC(done_after=5)
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_FakePerception(),
        safety=_FakeSafety(),
        executor=executor,
    )
    metrics = runner.run(max_steps=max_steps, simulation_dt=0.005)
    return metrics, mpc


def test_runner_stop_propagation_after_execute() -> None:
    """执行后观测停止：计步但不计入 safe_steps，stop_reason=execution_stop。"""
    executor = _StopExecutor(stop_after_executes=2)
    metrics, mpc = _run_with_executor(executor)
    assert len(executor.executed) == 2
    assert metrics["total_steps"] == 2
    assert metrics["safe_steps"] == 1, "违例步不得计入 safe_steps"
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["unsafe"] is False
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["safety_stop_count"] == 1
    assert mpc.stop_calls == 1


def test_runner_stop_propagation_observation_error_reason() -> None:
    """观察器故障停止：原因原样透传到 run_metrics（S4 结构化诊断）。"""
    executor = _StopExecutor(
        stop_after_executes=1, stop_reason="observation_error"
    )
    metrics, _ = _run_with_executor(executor)
    assert metrics["total_steps"] == 1
    assert metrics["safe_steps"] == 0
    assert metrics["execution_stop_reason"] == "observation_error"
    assert metrics["safety_stop_count"] == 1


def test_runner_initial_stop_skips_first_step() -> None:
    """初始位形违例（循环前已锁存）：任何控制执行之前短路。

    B2/S6：首飞专属推进已退休，原“initial 违例必须在首飞前短路”的语义迁移为
    “必须在任何控制执行前短路”：0 次 execute、0 次 mpc.step。
    """
    executor = _StopExecutor(initial_reason="observed_forbidden_contact")
    metrics, mpc = _run_with_executor(executor)
    assert executor.executed == []
    assert mpc.step_calls == 0, "初始违例必须在任何 mpc.step 之前短路"
    assert metrics["total_steps"] == 0
    assert metrics["safe_steps"] == 0
    assert metrics["stop_reason"] == "execution_stop"
    assert metrics["unsafe"] is False
    assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
    assert metrics["safety_stop_count"] == 1
    assert mpc.start_calls == 1
    assert mpc.stop_calls == 1


def test_runner_normal_path_metrics_keys_unchanged() -> None:
    """正常路径（无观测停止）不新增安全键；估计证据键按既有语义保留（S3）。

    S3 删除控制器签名探测后，估计模式由真实快照/provider 来源决定，既有
    ``initial_ball_estimate`` 证据键在正常路径按原语义出现；其余键集合与
    旧版一致，不新增安全/停止键。
    """
    executor = _StopExecutor()
    metrics, _ = _run_with_executor(executor)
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
    assert "execution_stop_reason" not in metrics
    assert "safety_stop_count" not in metrics


def test_runner_no_ball_early_exit_dict_unchanged() -> None:
    """no_ball 早退 dict 逐字不变（冻结契约，S4 不得污染正常路径）。"""
    mpc = _FakeMPC()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_FakePerception(none_after=0),
        safety=_FakeSafety(),
        executor=_StopExecutor(),
    )
    metrics = runner.run(max_steps=10)
    assert metrics == {
        "total_steps": 0,
        "safe_steps": 0,
        "error": "no_ball",
        "stop_reason": "no_ball",
        "unsafe": False,
    }


def test_runner_legacy_executor_without_stop_property() -> None:
    """旧 executor 无 execution_stop_reason 属性时等价 None，行为不变。"""

    class _LegacyExecutor:
        def __init__(self) -> None:
            self.executed = 0

        def get_arm_state(self) -> np.ndarray:
            return np.zeros(14)

        def execute(self, u_cmd: np.ndarray) -> None:
            self.executed += 1

    executor = _LegacyExecutor()
    metrics, _ = _run_with_executor(executor)
    assert executor.executed == 5
    assert metrics["stop_reason"] == "mpc_done"
    assert "execution_stop_reason" not in metrics


# ---------------------------------------------------------------------------
# 3. post_hit 截断与门控
# ---------------------------------------------------------------------------


class _FakePostHitObserver:
    """最小观察器替身：记录相位声明，可在第 N 个物理步后锁存停止原因。"""

    def __init__(self, stop_after_steps: int | None = None) -> None:
        self.phases: list[str] = []
        self.stop_reason: str | None = None
        self._stop_after = stop_after_steps

    def begin_phase(self, phase: str) -> None:
        self.phases.append(phase)

    def note_step(self) -> None:
        if self._stop_after is not None and self._step_count() >= self._stop_after:
            self.stop_reason = "observed_forbidden_contact"

    def _step_count(self) -> int:
        return self._count

    def reset_counter(self) -> None:
        self._count = 0

    _count = 0


class _FakePostHitExecution:
    """post_hit 需要的执行环境替身（NQ/NU/model/step_full/get_*）。"""

    def __init__(self, observer: _FakePostHitObserver | None) -> None:
        self.NQ = 7
        self.NU = 7
        self.model = SimpleNamespace(
            actuator_ctrlrange=np.array([[-2.0, 2.0]] * self.NU, dtype=np.float64)
        )
        self.contact_observer = observer
        self.step_calls = 0

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(2 * self.NQ)

    def step_full(self, u_cmd: np.ndarray):
        self.step_calls += 1
        if self.contact_observer is not None:
            self.contact_observer._count = self.step_calls
            self.contact_observer.note_step()
        return np.zeros(2 * self.NQ), np.zeros(3), np.zeros(3)

    def get_ball_vel(self) -> np.ndarray:
        return np.zeros(3)

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3)


class _FakeHistoryHost:
    """SimComponent history 宿主替身（仅四个 append 列表）。

    S3：需要观察证据的用例显式传入观察器替身；宿主只经执行组件公开入口
    ``begin_post_hit_phase`` / ``execution_stop_reason`` 暴露观察能力，生产
    代码不再直接读取执行环境的 ``contact_observer``。基本用例不传观察器时
    两个公开能力分别为安全 no-op 与 ``None``（与真实组件的可选观察器一致）。
    """

    def __init__(self, observer: _FakePostHitObserver | None = None) -> None:
        self.X_history: list[np.ndarray] = []
        self.U_history: list[np.ndarray] = []
        self.ball_pos_history: list[np.ndarray] = []
        self.ball_vel_history: list[np.ndarray] = []
        self._observer = observer

    def begin_post_hit_phase(self) -> None:
        """公开相位入口：向观察器替身声明 ``post_hit``（无观察器时 no-op）。"""
        if self._observer is not None:
            self._observer.begin_phase("post_hit")

    @property
    def execution_stop_reason(self) -> str | None:
        """公开只读停止事实：转发观察器替身锁存的停止原因（无观察器为 None）。"""
        if self._observer is None:
            return None
        return self._observer.stop_reason


def test_post_hit_hold_truncates_on_observed_stop() -> None:
    """post_hit 每步 append 后检查停止原因：截断并保留已完成步证据。"""
    observer = _FakePostHitObserver(stop_after_steps=3)
    execution = _FakePostHitExecution(observer)
    # S3：需要观察证据的用例显式让宿主实现公开观察入口/事实。
    sim_component = _FakeHistoryHost(observer)

    steps = _run_post_hit_hold(
        execution=execution,
        sim_component=sim_component,
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=2,
        recorder=None,
        safety=_PASS_THROUGH_SAFETY,
    )

    assert steps == 3
    assert execution.step_calls == 3
    assert observer.phases == ["post_hit"]
    for history in (
        sim_component.X_history,
        sim_component.U_history,
        sim_component.ball_pos_history,
        sim_component.ball_vel_history,
    ):
        assert len(history) == 3, "已完成步的 history 必须保留且不得补测"


def test_post_hit_hold_without_observer_keeps_legacy_step_count() -> None:
    """无观察器时行为不变：固定跑满 _POST_HIT_STEPS 步。"""
    execution = _FakePostHitExecution(None)
    sim_component = _FakeHistoryHost()
    steps = _run_post_hit_hold(
        execution=execution,
        sim_component=sim_component,
        is_position_mode=False,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=2,
        recorder=None,
        safety=_PASS_THROUGH_SAFETY,
    )
    assert steps == _POST_HIT_STEPS
    assert len(sim_component.X_history) == _POST_HIT_STEPS


def test_apply_post_hit_phase_gating_unchanged() -> None:
    """门控语义保持：unsafe/no_ball/不可达不进入未滤波保持段。"""
    observer = _FakePostHitObserver(stop_after_steps=2)
    execution = _FakePostHitExecution(observer)
    # S3：宿主显式实现公开观察入口/事实（真实 SimComponent 同语义）。
    sim_component = _FakeHistoryHost(observer)

    assert _apply_post_hit_phase(
        run_metrics={"stop_reason": "unsafe"},
        execution=execution,
        sim_component=sim_component,
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=0,
        recorder=None,
        ball_unreachable=False,
        safety=_PASS_THROUGH_SAFETY,
    ) == (0, "unsafe")
    assert execution.step_calls == 0

    assert _apply_post_hit_phase(
        run_metrics={"stop_reason": "mpc_done"},
        execution=execution,
        sim_component=sim_component,
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=0,
        recorder=None,
        ball_unreachable=True,
        safety=_PASS_THROUGH_SAFETY,
    ) == (0, "ball_unreachable")
    assert execution.step_calls == 0

    assert _apply_post_hit_phase(
        run_metrics={"stop_reason": "mpc_done"},
        execution=execution,
        sim_component=sim_component,
        is_position_mode=True,
        dt=0.005,
        total_horizon=10,
        follow_through_steps=0,
        recorder=None,
        ball_unreachable=False,
        safety=_PASS_THROUGH_SAFETY,
    ) == (2, "execution_stop")


# ---------------------------------------------------------------------------
# 4. recovery 截断与门禁
# ---------------------------------------------------------------------------


class _RecoveryExecution:
    """恢复段执行环境替身（position 模式，NQ/NU/get_arm_state）。"""

    def __init__(self, *, stop_after_executes: int | None = None) -> None:
        self.NQ = 7
        self.NU = 7
        self.execute_calls = 0
        self._stop_after = stop_after_executes
        self._reason: str | None = None
        # S3：本替身同时充当 sim_component，记录公开相位入口的声明。
        self.phases: list[str] = []

    def begin_recovery_phase(self) -> bool:
        """公开相位入口：记录 ``recovery`` 声明并返回是否推进（恒为 True）。"""
        self.phases.append("recovery")
        return True

    @property
    def execution_stop_reason(self) -> str | None:
        return self._reason

    def get_arm_state(self) -> np.ndarray:
        return np.zeros(2 * self.NQ)

    def execute(self, u_cmd: np.ndarray) -> None:
        self.execute_calls += 1
        if self._stop_after is not None and self.execute_calls >= self._stop_after:
            self._reason = "observed_forbidden_contact"


class _RecoverySafety:
    """恢复段安全替身：默认放行。"""

    def __init__(self) -> None:
        self.last_stop_reason: str | None = None

    def filter(self, u_cmd, arm_state):
        return u_cmd, True


def _recovery_protocol(**overrides: Any) -> EvaluationProtocol:
    """构造小预算但通过冻结校验的评价协议。"""
    defaults: dict[str, Any] = {
        "total_steps": 10,
        "min_post_contact_steps": 0,
        "contact_deadline_step": 10,
        "settle_window_steps": 1,
        "recovery_hold": True,
    }
    defaults.update(overrides)
    return EvaluationProtocol(**defaults)


def _recovery_inputs(
    *,
    execution: _RecoveryExecution,
    run_metrics: dict[str, Any] | None = None,
    ball_unreachable: bool = False,
) -> tuple[SimpleNamespace, SimpleNamespace, dict[str, Any]]:
    """构造恢复段所需的最小 prep/assembly/run_metrics。"""
    prep = SimpleNamespace(is_position_mode=True, execution=execution)
    assembly = SimpleNamespace(
        mpc=SimpleNamespace(ball_unreachable=ball_unreachable),
        safety=_RecoverySafety(),
        sim_component=execution,
    )
    metrics = {
        "total_steps": 4,
        "safe_steps": 4,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    if run_metrics is not None:
        metrics = run_metrics
    return prep, assembly, metrics


def test_recovery_truncates_on_observed_stop() -> None:
    """恢复段每步 execute 后检查停止原因：完成该步计数后停止并结构化失败。"""
    execution = _RecoveryExecution(stop_after_executes=2)
    prep, assembly, run_metrics = _recovery_inputs(execution=execution)
    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
    )
    assert isinstance(outcome, RecoveryOutcome)
    assert outcome.steps == 2
    assert outcome.start_step == 4
    assert outcome.end_step == 6
    assert outcome.failed is True
    assert outcome.failure_reason == "observed_forbidden_contact"
    assert outcome.safety_stop_reason == "observed_forbidden_contact"


def test_recovery_declares_recovery_phase() -> None:
    """恢复段真实步进前经公开入口声明 ``recovery`` 相位（contracts S2 相位证据）。"""
    execution = _RecoveryExecution()
    prep, assembly, run_metrics = _recovery_inputs(execution=execution)
    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
    )
    assert outcome.failed is False
    assert execution.phases == ["recovery"]


def test_recovery_without_stop_completes_budget() -> None:
    """无观测停止时恢复段填满剩余预算且成功。"""
    execution = _RecoveryExecution()
    prep, assembly, run_metrics = _recovery_inputs(execution=execution)
    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
    )
    assert outcome.steps == 6
    assert outcome.end_step == 10
    assert outcome.failed is False
    assert outcome.safety_stop_reason is None


@pytest.mark.parametrize(
    ("run_metrics", "ball_unreachable", "expected_reason", "expected_steps"),
    [
        (
            {"total_steps": 4, "stop_reason": "mpc_done", "unsafe": True},
            False,
            "main_stop_unsafe",
            0,
        ),
        (
            {"total_steps": 4, "stop_reason": "no_ball", "unsafe": False},
            False,
            "main_stop_no_ball",
            0,
        ),
        (
            {"total_steps": 4, "stop_reason": "mpc_done", "unsafe": False},
            True,
            "ball_unreachable",
            0,
        ),
    ],
)
def test_recovery_existing_gates_unchanged(
    run_metrics: dict[str, Any],
    ball_unreachable: bool,
    expected_reason: str,
    expected_steps: int,
) -> None:
    """既有门禁顺序/原因不变（S4 只在 execute 返回后新增停止检查）。"""
    execution = _RecoveryExecution()
    prep, assembly, _defaults = _recovery_inputs(execution=execution)
    assembly.mpc = SimpleNamespace(ball_unreachable=ball_unreachable)
    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
    )
    assert outcome.failed is True
    assert outcome.failure_reason == expected_reason
    assert outcome.steps == expected_steps


def test_recovery_budget_full_is_zero_step_success() -> None:
    """预算已满：零步成功（不得误判失败）。"""
    execution = _RecoveryExecution()
    prep, assembly, run_metrics = _recovery_inputs(
        execution=execution,
        run_metrics={
            "total_steps": 10,
            "safe_steps": 10,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        },
    )
    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_recovery_protocol(),
        run_metrics=run_metrics,
    )
    assert outcome.failed is False
    assert outcome.steps == 0
    assert execution.execute_calls == 0


# ---------------------------------------------------------------------------
# 5. 产物序列化顶层字段
# ---------------------------------------------------------------------------


_JOINT_NAMES_RM65 = (
    "r_joint1",
    "r_joint2",
    "r_joint3",
    "r_joint4",
    "r_joint5",
    "r_joint6",
)


def _fabricated_result(
    resolved_config: Any, metrics: dict[str, Any]
) -> V12EpisodeResult:
    """构造不依赖仿真的 V12EpisodeResult（仅用于序列化层测试）。"""
    joint_count = len(_JOINT_NAMES_RM65)
    frames = 4
    rng = np.random.default_rng(0)
    return V12EpisodeResult(
        config=resolved_config,
        robot_id="rm65",
        mode=resolved_config.actuator_mode,
        joint_names=_JOINT_NAMES_RM65,
        dt=float(resolved_config.dt),
        racket_id=None,
        X=rng.normal(size=(frames + 1, 2 * joint_count)) * 0.1,
        U=rng.normal(size=(frames, joint_count)) * 0.01,
        ball_pos=np.tile(np.array([0.30, 0.00, 1.00]), (frames + 1, 1)),
        ball_vel=np.tile(np.array([-2.0, 0.2, 0.1]), (frames + 1, 1)),
        time=np.arange(frames + 1, dtype=np.float64) * float(resolved_config.dt),
        racket_pos=np.tile(np.array([0.28, 0.0, 1.05]), (frames + 1, 1)),
        hit_type="active",
        hit_step=2,
        active_contact=True,
        passive_contact=False,
        v_ee_at_hit=1.2,
        p_ee_at_hit=np.array([0.30, 0.0, 1.0]),
        ball_pos_at_hit=np.array([0.30, 0.00, 1.00]),
        ball_out_speed=5.0,
        ball_out_vy=1.0,
        metrics=metrics,
    )


@pytest.fixture(scope="module")
def resolved_config() -> Any:
    """解析默认 V12 配置（RM65 产物层测试用，不启动仿真）。"""
    return resolve_v12_config()


def test_serialization_writes_safety_top_level_keys(resolved_config: Any) -> None:
    """metrics 中存在安全/评价终态元数据时产物顶层原样（JSON 安全）写出七个键。"""
    safety_evidence = _applicable_safety_evidence(
        observed_forbidden_contact_steps=1,
        emergency_stop_count=2,
        first_observed_forbidden_contact={
            "physical_step": 3,
            "phase": "execution",
            "sampling_stage": "integrator_contacts",
            "time_s": 0.015,
            "geom_names": ["arm", "torso"],
            "min_distance_m": -0.01,
        },
    )
    metrics = {
        "total_steps": 4,
        "safe_steps": 3,
        "failure_reason": "observed_forbidden_contact",
        "safety_evidence": safety_evidence,
        "execution_outcome": "failed",
        "status": "error",
        "execution_stop_reason": "observed_forbidden_contact",
        "emergency_stop_count": 2,
        "safety_stop_count": 1,
        "evaluation_skipped_reason": "wall_timeout",
    }
    result = _fabricated_result(resolved_config, metrics)
    payload = build_episode_payload(result)

    assert payload["safety_evidence"] == safety_evidence
    assert payload["execution_outcome"] == "failed"
    assert payload["status"] == "error"
    assert payload["execution_stop_reason"] == "observed_forbidden_contact"
    assert payload["emergency_stop_count"] == 2
    # B2/S9：安全停止次数与评价跳过原因同样顶层透传，与 metrics 同源。
    assert payload["safety_stop_count"] == 1
    assert payload["evaluation_skipped_reason"] == "wall_timeout"
    # JSON 原生：geom_names 为 list（tuple 不得泄漏进产物）。
    assert isinstance(payload["safety_evidence"]["first_observed_forbidden_contact"]["geom_names"], list)
    json.dumps(payload, ensure_ascii=False)


def test_serialization_omits_absent_safety_keys(resolved_config: Any) -> None:
    """metrics 无安全元数据时不写顶层键（旧产物逐字不变）。"""
    result = _fabricated_result(
        resolved_config, {"total_steps": 4, "safe_steps": 4}
    )
    payload = build_episode_payload(result)
    for key in (
        "safety_evidence",
        "execution_outcome",
        "status",
        "execution_stop_reason",
        "emergency_stop_count",
        "safety_stop_count",
        "evaluation_skipped_reason",
        # C1-01：独立协作终止事实同样只在 metrics 实际存在时透传。
        "timed_out",
        "cancelled",
    ):
        assert key not in payload, f"旧产物不得新增顶层键 {key!r}"


# ---------------------------------------------------------------------------
# 6. 评分合同：legacy_v1 冻结 + v2 三类 failure_reason
# ---------------------------------------------------------------------------


def _scoring_inputs() -> tuple[dict[str, Any], Any, Any]:
    """构造固定评分 fixture 与当前模块引用（不依赖仿真）。"""
    h2 = _load_h2_module()
    fixtures = h2._build_scoring_fixtures()
    records = importlib.import_module("src.sim.episode.assessment.records")
    scoring = importlib.import_module("src.sim.episode.assessment.scoring")
    return fixtures, records, scoring


def _evidence_and_protocol(
    input_spec: dict[str, Any], records: Any
) -> tuple[EvaluationEvidence, EvaluationProtocol]:
    """从 H2 冻结输入重建证据与协议。"""
    h2 = _load_h2_module()
    evidence = h2._evidence_from_spec(input_spec, records)
    protocol = EvaluationProtocol.from_dict(input_spec["protocol"])
    return evidence, protocol


def test_legacy_v1_output_matches_frozen_implementation(tmp_path: Path) -> None:
    """legacy_v1 纯评分与冻结实现（e8416ef）逐字段一致。"""
    h2 = _load_h2_module()
    fixtures, records, scoring = _scoring_inputs()
    fixtures_path, fixture_sha = h2._write_fixtures(tmp_path)
    legacy_root = _legacy_base_root()
    payload = h2._run_scoring_root(
        legacy_root,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "frozen-out",
        label="B3 legacy 冻结对照",
        expected_head=_FROZEN_LEGACY_HEAD,
    )

    compared = 0
    for key in (
        "eval_success_full",
        "eval_no_contact",
        "eval_main_safety_stop",
    ):
        input_spec = fixtures[key]["input"]
        legacy_output = h2._decorate_result(
            scoring.evaluate_evidence(*_evidence_and_protocol(input_spec, records))
        )
        frozen = dict(payload["fixtures"][key])
        assert frozen.pop("kind") == "eval"
        assert legacy_output == frozen, f"legacy_v1 与冻结实现不一致：{key}"
        compared += 1
    assert compared == 3


def test_legacy_v1_explicit_version_equals_inferred_legacy() -> None:
    """显式 legacy_v1 与默认推断（证据无 safety_evidence）逐字段相等且 19 键。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)

    inferred = evaluate_evidence(evidence, protocol)
    explicit = evaluate_evidence(
        evidence, protocol, evaluation_contract_version=EVALUATION_CONTRACT_VERSION_LEGACY
    )
    assert set(inferred) == set(_LEGACY_OUTPUT_KEYS)
    assert len(inferred) == 19
    assert inferred == explicit
    assert not (set(inferred) & set(_V2_NEW_OUTPUT_KEYS))


def test_legacy_v1_ignores_not_applicable_evidence() -> None:
    """not_applicable 证据不得进入 v2（legacy 输入保持 19 键）。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    evidence = dataclasses.replace(
        evidence,
        safety_evidence=_applicable_safety_evidence(
            applicability="not_applicable",
            sampling_complete=False,
            executed_physical_steps=None,
            observed_forbidden_contact_steps=None,
            initial_forbidden_contact=None,
        ),
    )
    output = evaluate_evidence(evidence, protocol)
    assert set(output) == set(_LEGACY_OUTPUT_KEYS)


def _v2_output(evidence: EvaluationEvidence, protocol: EvaluationProtocol) -> dict[str, Any]:
    """显式调用 v2（历史语义），断言版本并用其输出做 v2 断言。

    B5/S12 起默认推断对 applicable 证据改为 v3；历史 v2 语义必须显式传版本，
    不得依赖默认值（默认行为由 ``test_default_inference_applicable_is_v3`` 覆盖）。
    """
    output = evaluate_evidence(
        evidence,
        protocol,
        evaluation_contract_version=EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    )
    assert output["evaluation_contract_version"] == (
        EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2
    )
    return output


def test_default_inference_applicable_is_v3() -> None:
    """B5/S12：applicable 证据 + 未显式版本 → 默认推断 v3（23 键）。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    evidence = dataclasses.replace(
        evidence, safety_evidence=_applicable_safety_evidence()
    )

    inferred = evaluate_evidence(evidence, protocol)
    assert inferred["evaluation_contract_version"] == EVALUATION_CONTRACT_VERSION_V3
    assert len(inferred) == 23
    assert set(inferred) == set(_LEGACY_OUTPUT_KEYS) | set(_V2_NEW_OUTPUT_KEYS)
    assert inferred["safety_pass"] is True
    assert inferred["safety_problems"] == []
    # 同一证据显式 legacy/v2 仍分别保持 19/23 键旧语义。
    legacy = evaluate_evidence(
        evidence,
        protocol,
        evaluation_contract_version=EVALUATION_CONTRACT_VERSION_LEGACY,
    )
    v2 = _v2_output(evidence, protocol)
    assert len(legacy) == 19
    assert legacy == evaluate_evidence(
        dataclasses.replace(evidence, safety_evidence=None),
        protocol,
        evaluation_contract_version=EVALUATION_CONTRACT_VERSION_LEGACY,
    )
    assert v2["evaluation_contract_version"] == (
        EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2
    )


def test_default_inference_v3_requires_authoritative_face_geom() -> None:
    """默认 v3 下 face 身份必须来自权威 face_geom_name（缺失即不通过）。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    evidence = dataclasses.replace(
        evidence, safety_evidence=_applicable_safety_evidence()
    )

    no_face = evaluate_evidence(evidence, protocol)
    assert no_face["evaluation_contract_version"] == EVALUATION_CONTRACT_VERSION_V3
    assert no_face["contact_success"] is False
    assert no_face["contact"]["reason"] == "face_geometry_unresolved"
    assert no_face["safety_pass"] is True

    with_face = evaluate_evidence(
        dataclasses.replace(evidence, face_geom_name="racket_face"), protocol
    )
    assert with_face["evaluation_contract_version"] == EVALUATION_CONTRACT_VERSION_V3
    assert with_face["contact_success"] is True


def test_v2_safety_pass_clean_evidence() -> None:
    """三类场景①：适用且完整、无违例 → safety_pass True、problems 为空。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    evidence = dataclasses.replace(
        evidence, safety_evidence=_applicable_safety_evidence()
    )
    output = _v2_output(evidence, protocol)

    assert len(output) == 23
    assert set(output) == set(_LEGACY_OUTPUT_KEYS) | set(_V2_NEW_OUTPUT_KEYS)
    assert output["safety_pass"] is True
    assert output["safety_problems"] == []
    assert output["safety_evidence"] == _applicable_safety_evidence()
    legacy = evaluate_evidence(
        dataclasses.replace(evidence, safety_evidence=None),
        protocol,
        evaluation_contract_version=EVALUATION_CONTRACT_VERSION_LEGACY,
    )
    assert output["safe_complete_success"] == legacy["safe_complete_success"]
    assert output["failure_reason"] == legacy["failure_reason"]
    assert output["status"] == legacy["status"]
    json.dumps(output, ensure_ascii=False, allow_nan=False)


def test_v2_observed_forbidden_contact_rejects() -> None:
    """三类场景②：实际观测到禁止接触 → safety_pass False + 精确失败原因。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    violation_event = {
        "physical_step": 7,
        "phase": "execution",
        "sampling_stage": "integrator_contacts",
        "time_s": 0.035,
        "geom_names": ["arm_link", "torso_box"],
        "min_distance_m": -0.004,
    }
    evidence = dataclasses.replace(
        evidence,
        safety_evidence=_applicable_safety_evidence(
            observed_forbidden_contact_steps=1,
            first_observed_forbidden_contact=violation_event,
            events=[violation_event],
        ),
    )
    output = _v2_output(evidence, protocol)

    assert output["safety_pass"] is False
    assert output["failure_reason"] == "observed_forbidden_contact"
    assert "observed_forbidden_contact" in output["safety_problems"]
    assert output["safe_complete_success"] is False
    assert output["status"] != "ok"


@pytest.mark.parametrize(
    "overrides",
    [
        {"sampling_complete": False},
        {"version": 2},
        {"observation_error": "RuntimeError: boom"},
        {"incomplete_reasons": ["phase_not_set"]},
        {"executed_physical_steps": None},
    ],
)
def test_v2_incomplete_evidence_is_evidence_issue(overrides: dict[str, Any]) -> None:
    """三类场景③：证据缺失/不完整 → safety_evidence_incomplete，不得声称碰撞。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    evidence = dataclasses.replace(
        evidence,
        safety_evidence=_applicable_safety_evidence(**overrides),
    )
    output = _v2_output(evidence, protocol)

    assert output["safety_pass"] is False
    assert output["failure_reason"] == "safety_evidence_incomplete"
    assert "safety_evidence_incomplete" in output["safety_problems"]
    assert "observed_forbidden_contact" not in output["safety_problems"]


def test_v2_explicit_version_without_evidence_fails_closed() -> None:
    """显式 v2 但无安全证据：fail closed 到 safety_evidence_incomplete。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    assert evidence.safety_evidence is None
    output = evaluate_evidence(
        evidence,
        protocol,
        evaluation_contract_version=EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    )
    assert output["evaluation_contract_version"] == (
        EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2
    )
    assert output["safety_evidence"] is None
    assert output["safety_pass"] is False
    assert output["failure_reason"] == "safety_evidence_incomplete"
    assert output["safety_problems"] == ["safety_evidence_missing"]


def test_v2_unknown_contract_version_rejected() -> None:
    """未知合同版本必须显式拒绝（不得静默回落）。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    with pytest.raises(ValueError):
        evaluate_evidence(
            evidence, protocol, evaluation_contract_version="r1d_execution_safety_v3"
        )


def test_v2_does_not_mutate_input_safety_evidence() -> None:
    """评分只输出规范化副本，不修改输入证据（单源快照不可变）。"""
    fixtures, records, _scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    safety = _applicable_safety_evidence(
        first_observed_forbidden_contact={
            "physical_step": 3,
            "phase": "execution",
            "sampling_stage": "post_state_query",
            "time_s": 0.015,
            "geom_names": ["a", "b"],
            "min_distance_m": -0.01,
        },
        observed_forbidden_contact_steps=1,
    )
    snapshot = json.loads(json.dumps(safety))
    evidence = dataclasses.replace(evidence, safety_evidence=safety)
    output = _v2_output(evidence, protocol)
    assert safety == snapshot
    assert output["safety_evidence"] == snapshot


# ---------------------------------------------------------------------------
# 7. 真实 R1D 短回合端到端（安全证据单源贯通）
# ---------------------------------------------------------------------------


def _r1d_short_config() -> Any:
    """按冻结 R1D 场景构造短回合配置（规划 horizon 保持冻结值）。

    复用 ``tests/test_r1d_v12_acceptance.py`` 的解析路径（冻结物理配置 +
    torque 模式覆盖）；主段预算由评价协议截断为 60 步，避免长仿真，同时
    保留冻结规划 horizon 以保证来球可达（不进入 ball_unreachable 早退）。
    """
    scripts_dir = _REPO_ROOT / "scripts"
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import rm65_mpc_v12 as v12
    import yaml

    scenario = yaml.safe_load(
        (_REPO_ROOT / "configs" / "scenarios" / "r1d_v12_active.yaml").read_text(
            encoding="utf-8"
        )
    )
    common = scenario["common_physical"]
    mode_cfg = scenario["modes"]["torque"]
    overrides = dict(mode_cfg["overrides"])

    def _override_value(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, float):
            return repr(value)
        return str(value)

    argv = [
        "--robot-config",
        str(_REPO_ROOT / common["robot_profile"]),
        "--seed",
        str(int(mode_cfg["expected"]["seed"])),
        "--no-plot",
        "--serve-box",
        "--ball-speed",
        str(common["serve"]["ball_speed"]),
    ]
    parsed_overrides = v12._parse_task_overrides(
        [f"{key}={_override_value(value)}" for key, value in overrides.items()]
    )
    assert parsed_overrides is not None
    parser = v12._build_parser()
    args = parser.parse_args(argv)
    args.task_overrides = parsed_overrides
    explicit = v12._explicit_cli_actions(parser, argv)
    return v12.resolve_v12_config(args, explicit)


def test_real_r1d_short_episode_safety_evidence_end_to_end() -> None:
    """真实 R1D 短回合：观察器 → metrics → 评分证据 → 产物 单源贯通。"""
    mujoco = pytest.importorskip("mujoco")
    assert mujoco is not None
    from src.sim.v12_episode import run_v12_episode

    main_steps = 60
    config = _r1d_short_config()
    protocol = dataclasses.replace(
        EvaluationProtocol(),
        total_steps=main_steps,
        min_post_contact_steps=4,
        contact_deadline_step=main_steps - 10,
        settle_window_steps=2,
    )
    result = run_v12_episode(config, evaluation_protocol=protocol)

    # ---- metrics 顶层安全元数据（S3，单源快照）----
    metrics = result.metrics
    for key in (
        "safety_evidence",
        "execution_outcome",
        "status",
        "execution_stop_reason",
        "emergency_stop_count",
    ):
        assert key in metrics, f"metrics 缺少顶层安全键 {key!r}"

    evidence = metrics["safety_evidence"]
    assert isinstance(evidence, dict)
    assert set(evidence) == set(_SAFETY_EVIDENCE_KEYS)
    assert evidence["version"] == 1
    assert evidence["applicability"] == "applicable"
    assert evidence["sampling_complete"] is True, (
        "真实完整回合的观察器必须完整采样："
        f"{evidence['incomplete_reasons']!r}"
    )
    assert evidence["observation_error"] is None
    assert evidence["incomplete_reasons"] == []
    assert isinstance(evidence["executed_physical_steps"], int)
    assert evidence["executed_physical_steps"] >= int(metrics["total_steps"])

    # ---- 执行状态与 metrics 一致（completed/ok 或 failed/error）----
    assert metrics["execution_outcome"] in {"completed", "failed"}
    assert metrics["status"] == (
        "ok" if metrics["execution_outcome"] == "completed" else "error"
    )

    # ---- 评分证据与 metrics 同一份安全快照 ----
    evaluation = result.evaluation
    assert evaluation is not None
    assert set(evaluation) == set(_LEGACY_OUTPUT_KEYS) | set(_V2_NEW_OUTPUT_KEYS)
    # B5/S12：默认推断 applicable 证据为 v3；真实装配提供权威 face_geom_name。
    assert evaluation["evaluation_contract_version"] == EVALUATION_CONTRACT_VERSION_V3
    assert evaluation["safety_evidence"] == evidence
    assert isinstance(evaluation["safety_pass"], bool)

    # ---- 产物顶层字段与 metrics 一致（T8：既有字段不变，仅新增协议元数据）----
    payload = build_episode_payload(result)
    assert payload["safety_evidence"] == evidence
    assert payload["execution_outcome"] == metrics["execution_outcome"]
    assert payload["status"] == metrics["status"]
    assert payload["execution_stop_reason"] == metrics["execution_stop_reason"]
    assert payload["emergency_stop_count"] == metrics["emergency_stop_count"]


# ---------------------------------------------------------------------------
# 8. R1-06：post_hit 锁存停止原因必须进入安全证据（同一观测对象终值）
# ---------------------------------------------------------------------------


class _LatchedObserver:
    """最小观测器替身：暴露锁存的 stop_reason 并记录 finalize 入参。"""

    def __init__(self, stop_reason: str | None) -> None:
        self.stop_reason = stop_reason
        self.finalize_calls: list[dict[str, Any]] = []

    def finalize(
        self, *, safety_stop_count: int, emergency_stop_count: int | None
    ) -> dict[str, Any]:
        self.finalize_calls.append(
            {
                "safety_stop_count": safety_stop_count,
                "emergency_stop_count": emergency_stop_count,
            }
        )
        return _applicable_safety_evidence(
            safety_stop_count=int(safety_stop_count),
            emergency_stop_count=emergency_stop_count,
        )


@pytest.mark.parametrize(
    "stop_reason",
    ["observed_forbidden_contact", "observation_error"],
)
def test_finalize_safety_evidence_reads_latched_observer_stop_reason(
    stop_reason: str,
) -> None:
    """R1-06：post_hit 已锁存的 stop_reason 必须计为安全停止（不再补 0）。"""
    observer = _LatchedObserver(stop_reason)

    evidence = _finalize_safety_evidence(
        observer,
        {"stop_reason": "mpc_done", "unsafe": False},
        emergency_stop_count=None,
    )

    assert evidence is not None
    assert evidence["safety_stop_count"] == 1
    # 未知紧急制动次数保持 None，不补 0。
    assert evidence["emergency_stop_count"] is None
    assert observer.finalize_calls == [
        {"safety_stop_count": 1, "emergency_stop_count": None}
    ]


def test_finalize_safety_evidence_clean_observer_keeps_zero() -> None:
    """无锁存停止且无 unsafe 时安全停止计数保持 0（既有行为不变）。"""
    observer = _LatchedObserver(None)

    evidence = _finalize_safety_evidence(
        observer,
        {"stop_reason": "mpc_done", "unsafe": False},
        emergency_stop_count=0,
    )

    assert evidence is not None
    assert evidence["safety_stop_count"] == 0
    assert evidence["emergency_stop_count"] == 0


def _post_hit_contact_fixture() -> tuple[Any, Any, Any]:
    """构造两个自由球体的最小 MuJoCo 场景（真实接触观测器路径）。"""
    mujoco = pytest.importorskip("mujoco")
    xml = """
    <mujoco>
      <option gravity="0 0 0" timestep="0.005"/>
      <worldbody>
        <body name="a" pos="0 0 1">
          <freejoint/>
          <geom name="a" type="sphere" size="0.05"/>
        </body>
        <body name="b" pos="1 0 1">
          <freejoint/>
          <geom name="b" type="sphere" size="0.05"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return mujoco, model, data


def test_real_post_hit_contact_latches_into_safety_evidence() -> None:
    """R1-06 真实路径：post_hit 阶段真实违例 → 观察器锁存 → 证据同源计数。"""
    from src.sim.contact_observation import ContactObservation

    mujoco, model, data = _post_hit_contact_fixture()
    observer = ContactObservation(model, ((0, 1),))
    observer.bind_live_data(data)
    assert observer.check_initial(np.array(data.qpos, copy=True)) is False
    observer.begin_phase("post_hit")
    # 将球 b 移到与球 a 重叠（半径各 0.05，中心距 0.06 → 穿透）。
    data.qpos[7] = 0.06
    t_before = float(data.time)
    mujoco.mj_step(model, data)
    observer.on_step(t_before=t_before, t_after=float(data.time))

    assert observer.stop_reason == "observed_forbidden_contact"
    evidence = _finalize_safety_evidence(
        observer,
        {"stop_reason": "mpc_done", "unsafe": False},
        emergency_stop_count=0,
    )
    assert evidence is not None
    assert evidence["safety_stop_count"] == 1
    assert evidence["observed_forbidden_contact_steps"] == 1
    assert evidence["observation_error"] is None


class _ExplodingContacts:
    """接触列表替身：一旦被索引即抛出运行时错误（模拟观测故障）。"""

    def __getitem__(self, index: int) -> Any:  # pragma: no cover - 触发即失败路径
        raise RuntimeError("injected observation failure")

    def __len__(self) -> int:
        return 1


class _ExplodingLiveData:
    """live data 替身：其余成员合法，仅接触采样阶段故障。"""

    def __init__(self, qpos: np.ndarray, time_s: float) -> None:
        self.qpos = qpos
        self.time = time_s
        self.ncon = 1
        self.contact = _ExplodingContacts()


def test_real_observation_error_latches_into_safety_evidence() -> None:
    """R1-06 真实路径：采样异常锁存 observation_error → 安全停止计数为 1。"""
    from src.sim.contact_observation import ContactObservation

    _, model, _ = _post_hit_contact_fixture()
    observer = ContactObservation(model, ((0, 1),))
    # 初始位形不接触：两球分置 (0,0,1) 与 (1,0,1)。
    initial_qpos = np.zeros(int(model.nq), dtype=np.float64)
    initial_qpos[2] = 1.0
    initial_qpos[3] = 1.0
    initial_qpos[7] = 1.0
    initial_qpos[9] = 1.0
    initial_qpos[10] = 1.0
    live = _ExplodingLiveData(initial_qpos, 0.0)
    observer.bind_live_data(live)
    assert observer.check_initial(np.array(live.qpos, copy=True)) is False
    observer.begin_phase("post_hit")
    live.time = 0.005
    observer.on_step(t_before=0.0, t_after=0.005)

    assert observer.stop_reason == "observation_error"
    assert observer.observation_error is not None
    evidence = _finalize_safety_evidence(
        observer,
        {"stop_reason": "mpc_done", "unsafe": False},
        emergency_stop_count=None,
    )
    assert evidence is not None
    assert evidence["safety_stop_count"] == 1
    assert evidence["observation_error"] is not None
    assert evidence["emergency_stop_count"] is None


def test_safety_evidence_single_source_metrics_artifact_rescore(
    resolved_config: Any,
) -> None:
    """R1-06：同一安全快照在 metrics → 产物 → 重新评分三层保持一致。"""
    safety = _applicable_safety_evidence(
        observed_forbidden_contact_steps=1,
        safety_stop_count=1,
        emergency_stop_count=3,
    )
    metrics = {
        "total_steps": 4,
        "safe_steps": 1,
        "failure_reason": "observed_forbidden_contact",
        "safety_evidence": safety,
        "execution_outcome": "failed",
        "status": "error",
        "execution_stop_reason": "observed_forbidden_contact",
        "emergency_stop_count": 3,
    }
    result = _fabricated_result(resolved_config, metrics)
    payload = build_episode_payload(result)
    assert payload["emergency_stop_count"] == 3
    assert payload["safety_evidence"]["emergency_stop_count"] == 3
    assert payload["safety_evidence"]["safety_stop_count"] == 1

    fixtures, records, scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    evaluable = dataclasses.replace(evidence, safety_evidence=safety)
    output = scoring.evaluate_evidence(
        evaluable,
        protocol,
        evaluation_contract_version=EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    )
    assert output["safety_evidence"] == safety
    assert output["safety_evidence"]["emergency_stop_count"] == 3
