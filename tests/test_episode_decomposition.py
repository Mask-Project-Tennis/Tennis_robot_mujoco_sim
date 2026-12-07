"""B2 阶段拆分契约测试（facade / 阶段顺序 / 早退 / 结构防回退）。

绝大多数测试**不启动真实仿真**：通过 monkeypatch 阶段入口验证编排关系，真实
闭环行为由既有 ``test_v12_*`` 测试覆盖，避免重复长跑。例外是 S4 联合预算测试：
它使用真实 ``MPCController``/``EpisodeRunner``/恢复保持与真实反馈链路，仅把
规划计算入口 ``do_replan`` 换成确定性 stub；执行仍是记录型替身，不冒充物理回合。
"""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.ilqt.async_replanner import PlanResult
from src.ilqt.components.sim_component import SimComponent
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCConfig, MPCController, MPCStepResult
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.step_context import ExecutionTarget
from src.perception.types import BallEstimate
from src.real.config import RealRobotConfig
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_robot_limits,
)
from src.sim import v12_episode
from src.sim.configuration.types import ResolvedV12Config
from src.sim.episode import (
    V12EpisodeResult as PackageResult,
)
from src.sim.episode import (
    assembly,
    execution,
    hooks,
    post_hit,
    preparation,
    results,
)
from src.sim.episode.assessment import evidence as evidence_module
from src.sim.episode.assessment import scoring as scoring_module
from src.sim.episode.evaluation import EvaluationProtocol
from src.sim.episode.types import V12EpisodeResult as TypesResult
from src.sim.v12_robot_adapter import build_v12_robot

REPO_ROOT = Path(__file__).resolve().parents[1]
FACADE_PATH = REPO_ROOT / "src" / "sim" / "v12_episode.py"
EXECUTION_PATH = REPO_ROOT / "src" / "sim" / "episode" / "execution.py"

# 旧路径必须继续可见的私有名 → 现在所属阶段模块
_PRIVATE_EXPORTS = [
    (preparation, "_DEFAULT_HIT_DIRECTION"),
    (preparation, "_effective_backend"),
    (preparation, "_model_shoulder_pos"),
    (preparation, "_mpc_workspace_center_pos"),
    (preparation, "_normalize_hit_direction"),
    (preparation, "_predict_effective_backend"),
    (preparation, "_resolve_hit_direction"),
    (preparation, "_resolve_serve_box_center"),
    (preparation, "_resolve_serve_box_halfsize"),
    (preparation, "_resolve_shoulder_pos"),
    (preparation, "_select_follow_direction"),
    (preparation, "_set_rm65_left_arm"),
    (preparation, "_shoulder_body_name"),
    (preparation, "_build_tube_config"),
    (assembly, "_build_mpc_config"),
    (assembly, "_build_obs_gate"),
    (assembly, "_racket_radius_from_bundle"),
    (assembly, "_resolve_body_ids"),
    (assembly, "_resolve_geom_ids"),
    (assembly, "_resolve_geom_pairs"),
    (post_hit, "_POST_HIT_ALLOWED_STOP_REASONS"),
    (post_hit, "_POST_HIT_STEPS"),
    (post_hit, "_apply_post_hit_phase"),
    (post_hit, "_run_post_hit_hold"),
    (hooks, "_seed_ball_history"),
    (results, "_apply_limits_overrides"),
    (results, "_explicit_runtime_options"),
    (results, "_model_dependency_manifest"),
    (results, "_r1d_artifact_metadata"),
    (results, "_real_config_snapshot"),
    (results, "_resolve_failure_reason"),
    (results, "_runtime_option_overrides"),
    (results, "_scene_to_jsonable"),
    (results, "_serialize_hit_window"),
    (results, "_sha256_file"),
]


def _resolved_config(robot_id: str = "rm65") -> ResolvedV12Config:
    """构造最小合法 ``ResolvedV12Config``（仅供编排测试，不参与真实解析）。

    Args:
        robot_id: 机器人标识；默认 ``"rm65"``（legacy 作用域）。R1-07 之后
            评分合同版本按 robot_id 作用域解析：RM65→legacy_v1、
            R1D→r1d_protocol_scoring_v3，需要验证 v3 路径的用例应显式传
            ``"unitree_r1d"``。
    """
    return ResolvedV12Config(
        robot_id=robot_id,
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


def test_result_type_is_single_definition() -> None:
    """旧路径、包入口与 types 模块必须是同一个 ``V12EpisodeResult`` 类。"""
    assert v12_episode.V12EpisodeResult is TypesResult
    assert PackageResult is TypesResult
    assert TypesResult.__module__ == "src.sim.episode.types"


def test_facade_keeps_public_exports() -> None:
    """facade 的 ``__all__`` 与公有重导出保持旧契约。"""
    assert v12_episode.__all__ == ["V12EpisodeResult", "run_v12_episode"]
    assert v12_episode.build_v12_robot is build_v12_robot
    assert v12_episode.MPCController is MPCController
    assert v12_episode.SimComponent is SimComponent
    assert v12_episode.EpisodeRunner is EpisodeRunner


@pytest.mark.parametrize(("module", "name"), _PRIVATE_EXPORTS)
def test_private_compat_names_are_same_objects(
    module: object, name: str
) -> None:
    """旧路径私有名必须存在且与阶段模块内是同一对象（含 monkeypatch 语义）。"""
    assert hasattr(v12_episode, name), name
    assert getattr(v12_episode, name) is getattr(module, name), name


def test_facade_signature_unchanged() -> None:
    """facade 签名逐字保留（含 9 个 UNSET 覆盖参数与顺序；R3-03 追加取消令牌 keyword-only）。"""
    import inspect

    from src.sim.episode_runtime import UNSET

    params = list(inspect.signature(v12_episode.run_v12_episode).parameters)
    assert params == [
        "config",
        "dump_trajectory",
        "first_plan_flight",
        "always_collision",
        "ball_speed_perturb_pct",
        "fixed_direction",
        "hit_direction",
        "post_exec_hooks",
        "limits_config",
        "max_tcp",
        "terminal_exempt_steps",
        "dq_max_fraction",
        "ball_initial_state",
        "evaluation_protocol",
        "physics_override",
        "cancellation",
        # B3/T8：目标/执行证据记录器作为尾部 keyword-only 参数追加。
        "objective_evidence",
        # S5：显式 timing 实验模式作为尾部 keyword-only 参数追加（规范 §3.2）。
        "timing",
    ]
    defaults = inspect.signature(v12_episode.run_v12_episode).parameters
    for name in (
        "first_plan_flight",
        "always_collision",
        "ball_speed_perturb_pct",
        "fixed_direction",
        "hit_direction",
        "limits_config",
        "max_tcp",
        "terminal_exempt_steps",
        "dq_max_fraction",
    ):
        assert defaults[name].default is UNSET, name
    assert defaults["dump_trajectory"].default is None
    assert defaults["post_exec_hooks"].default == ()
    for name in ("ball_initial_state", "evaluation_protocol", "physics_override", "cancellation"):
        assert defaults[name].default is None, name


def test_facade_reads_patched_symbols_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """facade 调用时读取本模块三个可变属性并注入 impl（monkeypatch 契约）。"""
    captured: dict[str, object] = {}

    def spy_impl(config: object, **kwargs: object) -> object:
        captured["config"] = config
        captured.update(kwargs)
        return "impl-sentinel"

    class _FakeMPC:
        pass

    class _FakeSim:
        pass

    fake_builder = object()
    monkeypatch.setattr(v12_episode, "run_v12_episode_impl", spy_impl)
    monkeypatch.setattr(v12_episode, "build_v12_robot", fake_builder)
    monkeypatch.setattr(v12_episode, "MPCController", _FakeMPC)
    monkeypatch.setattr(v12_episode, "SimComponent", _FakeSim)

    config = object()  # 类型校验在 impl 内；spy 不校验
    result = v12_episode.run_v12_episode(
        config,  # type: ignore[arg-type]
        first_plan_flight=False,
        hit_direction=(1.0, 0.0, 0.0),
    )

    assert result == "impl-sentinel"
    assert captured["config"] is config
    assert captured["robot_builder"] is fake_builder
    assert captured["mpc_controller_cls"] is _FakeMPC
    assert captured["sim_component_cls"] is _FakeSim
    assert captured["first_plan_flight"] is False
    assert captured["hit_direction"] == (1.0, 0.0, 0.0)


def test_impl_forwards_robot_builder_to_prepare(monkeypatch: pytest.MonkeyPatch) -> None:
    """impl 必须把 facade 注入的 ``robot_builder`` 透传给准备阶段。"""
    captured: dict[str, object] = {}
    fake_builder = object()

    def fake_prepare(config: object, **kwargs: object) -> SimpleNamespace:
        captured["config"] = config
        captured.update(kwargs)
        return SimpleNamespace(hit_info=None, physics_snapshot=None)

    monkeypatch.setattr(execution, "prepare_episode", fake_prepare)
    monkeypatch.setattr(
        execution,
        "build_unreachable_result",
        lambda prep, **kwargs: "unreachable-sentinel",
    )

    result = execution.run_v12_episode_impl(
        _resolved_config(), robot_builder=fake_builder,  # type: ignore[arg-type]
    )

    assert result == "unreachable-sentinel"
    assert captured["robot_builder"] is fake_builder


def test_stage_order_and_injected_classes(monkeypatch: pytest.MonkeyPatch) -> None:
    """编排顺序固定为 prepare → assemble → runner.run → post_hit → result。"""
    sequence: list[str] = []
    captured: dict[str, object] = {}

    class _FakeMPC:
        pass

    class _FakeSim:
        pass

    def fake_run(**kwargs: object) -> dict[str, object]:
        sequence.append("run")
        captured["run_kwargs"] = kwargs
        return {"stop_reason": "mpc_done", "safe_steps": 3}

    fake_prep = SimpleNamespace(
        hit_info=object(),
        total_steps=7,
        first_plan_flight_value=False,
        execution=SimpleNamespace(
            get_arm_state=lambda: np.zeros(12, dtype=np.float64)
        ),
        physics_snapshot=None,
    )
    fake_assembly = SimpleNamespace(runner=SimpleNamespace(run=fake_run))

    def fake_prepare(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("prepare")
        return fake_prep

    def fake_assemble(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("assemble")
        captured["assemble_kwargs"] = kwargs
        return fake_assembly

    def fake_post_hit(**kwargs: object) -> tuple[int, None]:
        sequence.append("post_hit")
        return 0, None

    def fake_build_result(**kwargs: object) -> str:
        sequence.append("result")
        return "result-sentinel"

    monkeypatch.setattr(execution, "prepare_episode", fake_prepare)
    monkeypatch.setattr(execution, "assemble_episode", fake_assemble)
    monkeypatch.setattr(execution, "run_post_hit", fake_post_hit)
    monkeypatch.setattr(execution, "build_result", fake_build_result)

    result = execution.run_v12_episode_impl(
        _resolved_config(),
        mpc_controller_cls=_FakeMPC,  # type: ignore[arg-type]
        sim_component_cls=_FakeSim,  # type: ignore[arg-type]
    )

    assert result == "result-sentinel"
    assert sequence == ["prepare", "assemble", "run", "post_hit", "result"]
    assert captured["run_kwargs"] == {
        "max_steps": 7,
        "first_plan_flight": False,
        # B4/S11：EpisodeRunner.run 新增仅关键字 deadline_monotonic（无预算时显式传 None）
        "deadline_monotonic": None,
    }
    assemble_kwargs = captured["assemble_kwargs"]
    assert isinstance(assemble_kwargs, dict)
    assert assemble_kwargs["mpc_controller_cls"] is _FakeMPC
    assert assemble_kwargs["sim_component_cls"] is _FakeSim


def test_unreachable_early_return_skips_assembly(monkeypatch: pytest.MonkeyPatch) -> None:
    """``hit_info is None`` 时只构造早退结果，不进入组装/运行。"""
    bundle = SimpleNamespace(
        robot_id="rm65",
        init_q=np.zeros(6, dtype=np.float64),
        joint_names=tuple(f"r_joint{i}" for i in range(1, 7)),
        racket=None,
        robot_model_bundle=None,
    )
    fake_prep = SimpleNamespace(
        hit_info=None,
        config=_resolved_config(),
        bundle=bundle,
        execution=SimpleNamespace(NQ=6, NX=12, NU=6),
        backend={"requested": "cpp", "effective": "cpp"},
        p0=np.array([1.0, 2.0, 3.0]),
        v0=np.array([0.0, -7.0, 0.0]),
        rng=np.random.default_rng(0),
        target_center=np.zeros(3),
        workspace_radius=0.8,
        physics_snapshot=None,
    )

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("早退路径不得进入组装/运行/击打后阶段")

    monkeypatch.setattr(execution, "prepare_episode", lambda *a, **k: fake_prep)
    monkeypatch.setattr(execution, "assemble_episode", forbidden)
    monkeypatch.setattr(execution, "run_post_hit", forbidden)

    result = execution.run_v12_episode_impl(_resolved_config())

    assert result.hit_type == "miss"
    assert result.hit_step == -1
    assert result.metrics["failure_reason"] == "ball_unreachable"
    assert result.metrics["post_hit_skipped_reason"] == "ball_unreachable"
    assert result.metrics["unreachable"] is True
    assert result.U.shape == (0, 6)
    assert result.X.shape == (1, 12)


def test_facade_stays_thin() -> None:
    """结构防回退：facade 行数 < 250，``run_v12_episode`` 体只剩一次委托。"""
    source = FACADE_PATH.read_text(encoding="utf-8")
    assert len(source.splitlines()) < 250

    tree = ast.parse(source)
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_v12_episode"
    )
    body = [
        node
        for node in function.body
        if not (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        )
    ]
    assert len(body) == 1
    assert isinstance(body[0], ast.Return)


def test_execution_orchestrator_stays_small() -> None:
    """结构防回退：``run_v12_episode_impl`` 行数 < 300（只编排、不复制阶段）。

    B5/S12 起评价入口需要内联评分合同版本解析与 ``k_hit_remaining`` 校验
    （design §1.3，D-002），实现由 250 行量级增至 279 行；上限从 250 调整为
    300 以继续拦截“把阶段实现抄进编排器”，若再增长应先抽 helper。
    """
    tree = ast.parse(EXECUTION_PATH.read_text(encoding="utf-8"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "run_v12_episode_impl"
    )
    assert function.end_lineno is not None
    assert function.lineno is not None
    assert function.end_lineno - function.lineno + 1 < 300

    source = EXECUTION_PATH.read_text(encoding="utf-8")
    for stage_call in (
        "prepare_episode(",
        "assemble_episode(",
        "run_post_hit(",
        "build_result(",
    ):
        assert stage_call in source


def test_stage_modules_do_not_import_facade() -> None:
    """阶段模块不得反向 import facade（防循环依赖）。"""
    for module in (preparation, assembly, hooks, post_hit, results, execution):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module is not None:
                assert not node.module.startswith("src.sim.v12_episode")
            if isinstance(node, ast.Import):
                assert all(
                    not alias.name.startswith("src.sim.v12_episode")
                    for alias in node.names
                )


# ────────────────────────────────────────────────────────────────────────
# E2a/S1 新增：评价模式主段预算、评价飞行拒绝、legacy 行为保持
# ────────────────────────────────────────────────────────────────────────


def _make_episode_protocol(total_steps: int) -> EvaluationProtocol:
    """构造最小合法评价协议（只关心总步数；恢复/评价路径由 fake 替代）。"""
    return EvaluationProtocol(
        total_steps=total_steps,
        min_post_contact_steps=0,
        contact_deadline_step=0,
    )


def _make_orchestration_prep(
    *,
    hit_info: object | None,
    total_steps: int = 7,
    first_plan_flight_value: bool = False,
) -> SimpleNamespace:
    """构造编排测试用准备快照（字段与 execution.py 实际读取的属性一致）。"""
    return SimpleNamespace(
        hit_info=hit_info,
        total_steps=total_steps,
        first_plan_flight_value=first_plan_flight_value,
        limits=SimpleNamespace(terminal_exempt_steps=20),
        execution=SimpleNamespace(
            get_arm_state=lambda: np.zeros(12, dtype=np.float64)
        ),
        physics_snapshot=None,
    )


@pytest.mark.parametrize(
    ("prep_total_steps", "protocol_total_steps", "expected_max_steps"),
    [
        pytest.param(3, 5, 3, id="prepared_smaller"),
        pytest.param(5, 5, 5, id="equal"),
        pytest.param(8, 5, 5, id="protocol_smaller"),
    ],
)
def test_evaluation_main_budget_preserves_prepared_horizon(
    monkeypatch: pytest.MonkeyPatch,
    prep_total_steps: int,
    protocol_total_steps: int,
    expected_max_steps: int,
) -> None:
    """评价模式主段预算 = min(准备预算, 协议总步数)，恢复/评价在 run 之后。"""
    sequence: list[str] = []
    captured: dict[str, object] = {}
    protocol = _make_episode_protocol(protocol_total_steps)
    fake_prep = _make_orchestration_prep(
        hit_info=object(), total_steps=prep_total_steps
    )

    def fake_prepare(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("prepare")
        return fake_prep

    def fake_run(**kwargs: object) -> dict[str, object]:
        sequence.append("run")
        captured["run_kwargs"] = kwargs
        return {"stop_reason": "max_steps", "total_steps": expected_max_steps}

    fake_assembly = SimpleNamespace(
        runner=SimpleNamespace(run=fake_run), safety=SimpleNamespace()
    )

    def fake_assemble(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("assemble")
        return fake_assembly

    def fake_recovery(**kwargs: object) -> str:
        sequence.append("recovery")
        captured["recovery_kwargs"] = kwargs
        return "recovery-sentinel"

    def fake_capture(**kwargs: object) -> str:
        sequence.append("capture")
        captured["capture_kwargs"] = kwargs
        return "evidence-sentinel"

    def fake_score(
        evidence: object, protocol: object, **kwargs: object
    ) -> dict[str, object]:
        sequence.append("score")
        captured["evaluate_args"] = (evidence, protocol)
        captured["score_kwargs"] = dict(kwargs)
        return {"status": "ok"}

    def fake_post_hit(**kwargs: object) -> tuple[int, None]:
        sequence.append("post_hit")
        return 0, None

    def fake_result(**kwargs: object) -> str:
        sequence.append("result")
        captured["result_kwargs"] = kwargs
        return "result-sentinel"

    monkeypatch.setattr(execution, "prepare_episode", fake_prepare)
    monkeypatch.setattr(execution, "assemble_episode", fake_assemble)
    monkeypatch.setattr(execution, "run_recovery_hold", fake_recovery)
    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", fake_capture)
    monkeypatch.setattr(scoring_module, "evaluate_evidence", fake_score)
    monkeypatch.setattr(execution, "run_post_hit", fake_post_hit)
    monkeypatch.setattr(execution, "build_result", fake_result)

    # R1-07：评分合同版本按 robot_id 作用域解析；本用例验证 R1D 默认 v3
    # 路径（RM65 现在解析为 legacy_v1，见评分合同按机器人作用域规格）。
    result = execution.run_v12_episode_impl(
        _resolved_config(robot_id="unitree_r1d"),
        evaluation_protocol=protocol,
    )

    assert result == "result-sentinel"
    assert sequence == [
        "prepare",
        "assemble",
        "run",
        "recovery",
        "capture",
        "score",
        "result",
    ]
    assert captured["run_kwargs"] == {
        "max_steps": expected_max_steps,
        "first_plan_flight": False,
        # B4/S11：一致地显式传 deadline_monotonic=None（无软预算）
        "deadline_monotonic": None,
    }
    # D-002：评价路径 k_hit 直接取协议值（默认 99），不再 max(99, exempt+1)。
    assert fake_assembly.safety.k_hit_remaining == protocol.k_hit_remaining == 99
    recovery_kwargs = captured["recovery_kwargs"]
    assert isinstance(recovery_kwargs, dict)
    assert recovery_kwargs["protocol"] is protocol
    # 单次捕获 + 同一对象评分：evidence 只捕获一次，评分只拿到这一个对象。
    capture_kwargs = captured["capture_kwargs"]
    assert isinstance(capture_kwargs, dict)
    assert capture_kwargs["prep"] is fake_prep
    assert capture_kwargs["assembly"] is fake_assembly
    assert capture_kwargs["run_metrics"]["total_steps"] == expected_max_steps
    assert capture_kwargs["run_metrics"]["stop_reason"] == "max_steps"
    assert capture_kwargs["recovery"] == "recovery-sentinel"
    assert captured["evaluate_args"] == ("evidence-sentinel", protocol)
    # B5/S12：评分入口显式传生效评分合同版本（默认 v3）。
    assert captured["score_kwargs"] == {
        "evaluation_contract_version": scoring_module.EVALUATION_CONTRACT_VERSION_V3
    }
    result_kwargs = captured["result_kwargs"]
    assert isinstance(result_kwargs, dict)
    assert result_kwargs["evaluation"] == {"status": "ok"}
    assert result_kwargs["evaluation_evidence"] == "evidence-sentinel"
    assert result_kwargs["physics_snapshot"] is fake_prep.physics_snapshot
    assert result_kwargs["post_hit_steps"] == 0
    assert result_kwargs["post_hit_skipped_reason"] == "evaluation_protocol"


@pytest.mark.parametrize(
    ("prep_hit_info", "explicit_first_plan_flight", "resolved_first_plan_flight",
     "expect_rejected"),
    [
        pytest.param(
            object(), True, True, True,
            id="saved_false_explicit_true_reachable",
        ),
        pytest.param(
            None, True, True, True,
            id="saved_false_explicit_true_unreachable",
        ),
        pytest.param(
            object(), False, False, False,
            id="saved_true_explicit_false_overridden",
        ),
    ],
)
def test_evaluation_rejects_effective_first_plan_flight(
    monkeypatch: pytest.MonkeyPatch,
    prep_hit_info: object | None,
    explicit_first_plan_flight: bool,
    resolved_first_plan_flight: bool,
    expect_rejected: bool,
) -> None:
    """评价协议下解析后的 first_plan_flight=True 必须在 assembly 之前拒绝。

    解析优先级（显式 > 保存 > 默认）由 prepare 负责；这里 monkeypatch 的
    prepare 直接返回解析结果，只验证编排层行为：True 拒绝（含 hit_info=None
    时先拒绝而非早退），False 正常进入 assembly。
    """
    sequence: list[str] = []
    captured: dict[str, object] = {}
    protocol = _make_episode_protocol(5)
    fake_prep = _make_orchestration_prep(
        hit_info=prep_hit_info,
        first_plan_flight_value=resolved_first_plan_flight,
    )

    def fake_prepare(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("prepare")
        captured["prepare_kwargs"] = kwargs
        return fake_prep

    def fake_run(**kwargs: object) -> dict[str, object]:
        sequence.append("run")
        captured["run_kwargs"] = kwargs
        return {"stop_reason": "max_steps", "total_steps": 1}

    fake_assembly = SimpleNamespace(
        runner=SimpleNamespace(run=fake_run), safety=SimpleNamespace()
    )

    def fake_assemble(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("assemble")
        return fake_assembly

    def fake_recovery(**kwargs: object) -> str:
        sequence.append("recovery")
        return "recovery-sentinel"

    def fake_capture(**kwargs: object) -> str:
        sequence.append("capture")
        return "evidence-sentinel"

    def fake_score(
        evidence: object, protocol: object, **kwargs: object
    ) -> dict[str, object]:
        sequence.append("score")
        return {"status": "ok"}

    def fake_post_hit(**kwargs: object) -> tuple[int, None]:
        sequence.append("post_hit")
        return 0, None

    def fake_result(**kwargs: object) -> str:
        sequence.append("result")
        return "result-sentinel"

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("评价飞行拒绝必须发生在不可达早退之前")

    monkeypatch.setattr(execution, "prepare_episode", fake_prepare)
    monkeypatch.setattr(execution, "assemble_episode", fake_assemble)
    monkeypatch.setattr(execution, "run_recovery_hold", fake_recovery)
    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", fake_capture)
    monkeypatch.setattr(scoring_module, "evaluate_evidence", fake_score)
    monkeypatch.setattr(execution, "run_post_hit", fake_post_hit)
    monkeypatch.setattr(execution, "build_result", fake_result)
    monkeypatch.setattr(execution, "evaluate_unreachable", forbidden)
    monkeypatch.setattr(execution, "build_unreachable_result", forbidden)

    if expect_rejected:
        with pytest.raises(ValueError) as excinfo:
            execution.run_v12_episode_impl(
                _resolved_config(),
                first_plan_flight=explicit_first_plan_flight,
                evaluation_protocol=protocol,
            )
        assert str(excinfo.value) == "evaluation_protocol 不支持 first_plan_flight=True"
        # prepare 之后立即拒绝：assemble/run/recovery/evaluate/result 全为零次
        assert sequence == ["prepare"]
        prepare_kwargs = captured["prepare_kwargs"]
        assert isinstance(prepare_kwargs, dict)
        assert prepare_kwargs["first_plan_flight"] is explicit_first_plan_flight
    else:
        result = execution.run_v12_episode_impl(
            _resolved_config(),
            first_plan_flight=explicit_first_plan_flight,
            evaluation_protocol=protocol,
        )
        assert result == "result-sentinel"
        assert sequence == [
            "prepare",
            "assemble",
            "run",
            "recovery",
            "capture",
            "score",
            "result",
        ]
        prepare_kwargs = captured["prepare_kwargs"]
        assert isinstance(prepare_kwargs, dict)
        assert prepare_kwargs["first_plan_flight"] is explicit_first_plan_flight


def test_legacy_budget_and_flight_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """无评价协议：主段预算、first_plan_flight 原值与 post_hit 阶段完全保留。"""
    sequence: list[str] = []
    captured: dict[str, object] = {}
    fake_prep = _make_orchestration_prep(
        hit_info=object(), total_steps=7, first_plan_flight_value=True
    )

    def fake_prepare(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("prepare")
        return fake_prep

    def fake_run(**kwargs: object) -> dict[str, object]:
        sequence.append("run")
        captured["run_kwargs"] = kwargs
        return {"stop_reason": "mpc_done", "safe_steps": 3}

    fake_assembly = SimpleNamespace(runner=SimpleNamespace(run=fake_run))

    def fake_assemble(*args: object, **kwargs: object) -> SimpleNamespace:
        sequence.append("assemble")
        return fake_assembly

    def fake_post_hit(**kwargs: object) -> tuple[int, None]:
        sequence.append("post_hit")
        return 2, None

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("无评价协议不得进入评价/恢复路径")

    def fake_result(**kwargs: object) -> str:
        sequence.append("result")
        captured["result_kwargs"] = kwargs
        return "result-sentinel"

    monkeypatch.setattr(execution, "prepare_episode", fake_prepare)
    monkeypatch.setattr(execution, "assemble_episode", fake_assemble)
    monkeypatch.setattr(execution, "run_post_hit", fake_post_hit)
    monkeypatch.setattr(execution, "run_recovery_hold", forbidden)
    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", forbidden)
    monkeypatch.setattr(scoring_module, "evaluate_evidence", forbidden)
    monkeypatch.setattr(execution, "build_result", fake_result)

    result = execution.run_v12_episode_impl(_resolved_config())

    assert result == "result-sentinel"
    assert sequence == ["prepare", "assemble", "run", "post_hit", "result"]
    # 无协议时 first_plan_flight=True 原值直接透传，max_steps 用准备预算
    assert captured["run_kwargs"] == {
        "max_steps": 7,
        "first_plan_flight": True,
        # B4/S11：legacy 预算/飞行语义不变，仅新增显式 deadline=None
        "deadline_monotonic": None,
    }
    # legacy 分支不得触碰评价模式安全器设置
    assert not hasattr(fake_assembly, "safety")
    result_kwargs = captured["result_kwargs"]
    assert isinstance(result_kwargs, dict)
    assert result_kwargs["post_hit_steps"] == 2
    assert result_kwargs["post_hit_skipped_reason"] is None
    assert result_kwargs["evaluation"] is None


# ────────────────────────────────────────────────────────────────────────
# E2a/S4 新增：评价模式主段预算 + 恢复保持 + 异常清理 的联合编排
# ────────────────────────────────────────────────────────────────────────

# 真实 RM65 规划/执行语义：6 个驱动关节（nq=nv=6，U 每行 6 维），
# 臂状态 = 6 q + 6 qdot。主段控制与恢复保持必须共享这一状态语义。
_S4_NQ = 6
_S4_NU = 6
_S4_STATE_DIM = 2 * _S4_NQ  # = 12；Runner 与恢复共用的唯一执行状态维度


class _S4FakeSafety:
    """安全滤波替身：默认放行；记录每次过滤的控制值供顺序断言。"""

    def __init__(self) -> None:
        self.k_hit_remaining = 0
        self.last_stop_reason: str | None = None
        self.filtered: list[np.ndarray] = []

    def filter(
        self, u_cmd: object, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        """原样放行控制，并记录过滤后的控制序列。"""
        control = np.asarray(u_cmd, dtype=np.float64).copy()
        self.filtered.append(control)
        return control, True


class _S4FakeSim:
    """故障路径执行组件替身：记录成功返回的控制，可在第 N 次 execute 抛错。

    与真实 ``SimComponent`` 一样暴露 ``NQ``/``NU`` 与 12 维（6 q + 6 qdot）臂状态：
    ``prep.execution`` 与 Runner executor 可以是同一对象，恢复路径不会因维度不符
    退化成“忽略多余状态”。
    """

    NQ = _S4_NQ
    NU = _S4_NU

    def __init__(self, fail_at: int | None = None, error: BaseException | None = None) -> None:
        self.executed: list[np.ndarray] = []
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)
        self.arm_state = np.zeros(_S4_STATE_DIM, dtype=np.float64)
        self.fail_at = fail_at
        self.error = error

    def get_arm_state(self) -> np.ndarray:
        """返回固定 12 维臂状态（故障路径不校验物理含义）。"""
        return self.arm_state.copy()

    def execute(self, u_cmd: object) -> None:
        """记录成功返回的控制；达到 fail_at 后抛预设异常。"""
        if self.fail_at is not None and len(self.executed) >= self.fail_at:
            assert self.error is not None
            raise self.error
        self.executed.append(np.asarray(u_cmd, dtype=np.float64).copy())

    def advance_ball(self, seconds: float) -> None:
        """仅为 first_plan_flight 接口占位（本测试不启用）。"""


class _S4FakePerception:
    """球感知替身：始终返回固定来球。"""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        """记录重置次数（runner 每次 run 调用一次）。"""
        self.reset_calls += 1

    def get_ball_state(
        self, step: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """返回固定球位置/速度。"""
        return np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])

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


class _S4StepResult:
    """MPCStepResult 的最小确定性替身。"""

    def __init__(self, u_cmd: np.ndarray) -> None:
        self.u_cmd = u_cmd


class _S4FakeMpc:
    """真实 ``MPCController.step`` 的确定性桩：只提供编排所需接口与 done 语义。"""

    def __init__(self, fail_step: int | None = None) -> None:
        self.start_calls = 0
        self.step_calls = 0
        self.stop_calls = 0
        self.fail_step = fail_step
        self._done = False

    def start(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: object | None = None,
    ) -> None:
        """记录启动次数（不与真实规划交互）。"""
        self.start_calls += 1

    def step(
        self,
        ball_pos: np.ndarray,
        ball_vel: np.ndarray,
        arm_state: np.ndarray,
        *,
        ball_estimate: object | None = None,
    ) -> _S4StepResult:
        """返回随步数递增的确定性控制；fail_step 命中时抛错。"""
        index = self.step_calls
        if self.fail_step is not None and index == self.fail_step:
            raise RuntimeError("mpc step boom")
        self.step_calls += 1
        return _S4StepResult(np.full(_S4_NU, 0.1 * (index + 1)))

    @property
    def done(self) -> bool:
        """本桩永不完结，便于用 max_steps 放大预算差异。"""
        return self._done

    def stop(self) -> None:
        """记录停止次数；不访问任何真实组件。"""
        self.stop_calls += 1


# 真实 MPC 联合测试的静态数据：stub 规划结果与可审计执行轨迹（逐行独立断言）。

_S4_REAL_MPC_U_ROWS = np.array(
    [
        [0.11, 0.12, 0.13, 0.14, 0.15, 0.16],
        [0.21, 0.22, 0.23, 0.24, 0.25, 0.26],
        [0.31, 0.32, 0.33, 0.34, 0.35, 0.36],
    ],
    dtype=np.float64,
)
_S4_AUDITED_X_BASE = np.array(
    [
        0.10, 0.20, 0.30, 0.40, 0.50, 0.60,
        0.80, 0.90, 1.00, 1.10, 1.20, 1.30,
    ],
    dtype=np.float64,
)
_S4_AUDITED_X_DELTA = np.array(
    [
        0.01, 0.02, 0.03, 0.04, 0.05, 0.06,
        0.08, 0.09, 0.10, 0.11, 0.12, 0.13,
    ],
    dtype=np.float64,
)


def _build_s4_planning_env() -> PlanningEnv:
    """构造与 ``tests/test_mpc_controller.py`` 一致的 RM65 规划环境。"""
    env = PlanningEnv(dt=DT)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.configure_actuator_mode("position", kp=KP, kd=KD)
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left
    env.update_kinematics()
    return env


def _build_s4_mpc_config() -> MPCConfig:
    """构造联合预算测试配置：horizon=3、禁随挥、重规划间隔大于主段步数。"""
    return MPCConfig(
        is_position_mode=True,
        dt=DT,
        total_horizon=3,
        fixed_horizon=3,
        replan_interval=100,
        max_iter_per_plan=2,
        first_plan_iters=2,
        near_plan_iters=1,
        near_threshold=80,
        follow_through_steps=0,
    )


def _make_s4_plan_result() -> PlanResult:
    """构造确定性规划结果：U_buffer (3,6) 非零，k_hit=10 低于 Refiner 锁定阈值。"""
    return PlanResult(
        U_buffer=_S4_REAL_MPC_U_ROWS.copy(),
        U_prev=_S4_REAL_MPC_U_ROWS.copy(),
        k_hit_new=10,
        p_hit_new=np.array([0.0, -0.6, 1.2], dtype=np.float64),
        v_ball_hit_new=np.array([0.0, 2.0, 0.0], dtype=np.float64),
        n_des_new=np.array([0.0, 1.0, 0.0], dtype=np.float64),
        solver_ok=True,
        iters_plan=2,
        horizon_plan=3,
        nu=6,
    )


class _S4AuditedExecution:
    """确定性执行替身：内部维护 12 维臂状态，保存 X/U 的独立快照。

    不冒充物理仿真，但严格保持真实 RM65 的 6DOF 语义：控制 6 维、状态
    ``X = [q(6), qdot(6)]`` 共 12 维。同一对象同时作为 ``prep.execution`` 与
    ``EpisodeRunner`` 的 executor，因此主段推进后的真实末态就是恢复 q_ref 的
    唯一来源（不再是独立恒零状态）。
    """

    NQ = _S4_NQ
    NU = _S4_NU

    def __init__(self) -> None:
        self.step_index = 0
        # 供 runner 由步号换算球查询物理时刻（镜像生产 SimComponent 的 _env.dt）
        self._env = SimpleNamespace(dt=0.005)
        self.X = _S4_AUDITED_X_BASE.copy()
        # 历史含初态：随后每次 execute 追加一个推进后的新状态，5 次后共 6 行。
        self.x_history: list[np.ndarray] = [
            np.array(self.X, dtype=np.float64, copy=True)
        ]
        self.u_history: list[np.ndarray] = []

    def get_arm_state(self) -> np.ndarray:
        """返回当前 12 维臂状态 [q(6), qdot(6)] 的独立拷贝。"""
        return np.array(self.X, dtype=np.float64, copy=True)

    def execute(self, u_cmd: object) -> None:
        """记录本次 6 维控制，按确定性规则推进 12 维状态并保存独立快照。"""
        self.u_history.append(np.array(u_cmd, dtype=np.float64, copy=True))
        self.X = self.X + _S4_AUDITED_X_DELTA
        self.step_index += 1
        self.x_history.append(np.array(self.X, dtype=np.float64, copy=True))

    def advance_ball(self, seconds: float) -> None:
        """仅为 first_plan_flight 接口占位（本测试不启用）。"""


def _s4_prep(*, total_steps: int = 3, execution: object) -> SimpleNamespace:
    """构造 execution/恢复所需的最小 prep 替身（position 模式）。

    ``execution`` 必须与 Runner 的 executor 是同一对象：恢复 ``get_arm_state()``
    读到的就是主段推进后的真实末态。position 模式不需要保持增益，故 ``bundle``
    为空 ``SimpleNamespace``。
    """
    return SimpleNamespace(
        hit_info=object(),
        total_steps=total_steps,
        first_plan_flight_value=False,
        limits=SimpleNamespace(terminal_exempt_steps=0),
        physics_snapshot=object(),
        execution=execution,
        is_position_mode=True,
        bundle=SimpleNamespace(),
    )


def _s4_assembly(
    mpc: object,
    *,
    executor: object | None = None,
    post_plan_hooks: list | None = None,
) -> tuple[SimpleNamespace, _S4FakeSafety, object]:
    """构造带真实 EpisodeRunner 的 assembly 替身，返回 (assembly, safety, executor)。

    ``assembly.mpc`` 必须与 Runner 内部是同一实例：恢复门禁读的正是它。
    ``executor`` 同时作为 Runner 执行组件与 ``assembly.sim_component``；联合预算
    测试传入可审计替身，故障路径测试用默认轻量替身。
    """
    safety = _S4FakeSafety()
    execution_component = executor if executor is not None else _S4FakeSim()
    runner = EpisodeRunner(
        mpc=mpc,
        perception=_S4FakePerception(),
        safety=safety,
        executor=execution_component,
        post_plan_hooks=list(post_plan_hooks or []),
    )
    assembly = SimpleNamespace(
        runner=runner,
        safety=safety,
        sim_component=execution_component,
        mpc=mpc,
    )
    return assembly, safety, execution_component


def _install_s4_stage_spies(
    monkeypatch: pytest.MonkeyPatch,
    prep: SimpleNamespace,
    assembly: SimpleNamespace,
    recorded: dict[str, object],
) -> None:
    """把 prepare/assemble/评价/结果替换为记录型替身。

    ``run_post_hit`` 与 ``build_unreachable_result`` 设为断言失败替身：
    评价模式绝不能进入 legacy 随挥或不可达早退。
    """
    monkeypatch.setattr(execution, "prepare_episode", lambda *a, **k: prep)
    monkeypatch.setattr(execution, "assemble_episode", lambda *a, **k: assembly)

    def _forbidden(name: str) -> object:
        def _raise(*args: object, **kwargs: object) -> None:
            raise AssertionError(f"E2a/S4 契约要求 {name} 不被调用")

        return _raise

    monkeypatch.setattr(
        execution, "run_post_hit", _forbidden("run_post_hit")
    )
    monkeypatch.setattr(
        execution,
        "build_unreachable_result",
        _forbidden("build_unreachable_result"),
    )

    evidence_sentinel = object()
    recorded["evidence"] = evidence_sentinel

    def _capture(**kwargs: object) -> object:
        recorded["capture"] = kwargs
        return evidence_sentinel

    def _evaluate(
        evidence: object, protocol: object, **kwargs: object
    ) -> SimpleNamespace:
        recorded["evaluate"] = {
            "evidence": evidence,
            "protocol": protocol,
            "kwargs": kwargs,
        }
        return SimpleNamespace(recovery=recorded["capture"]["recovery"])

    def _build_result(**kwargs: object) -> SimpleNamespace:
        recorded["build_result"] = kwargs
        return SimpleNamespace(kind="built", kwargs=dict(kwargs))

    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", _capture)
    monkeypatch.setattr(scoring_module, "evaluate_evidence", _evaluate)
    monkeypatch.setattr(execution, "build_result", _build_result)


def test_evaluation_control_then_recovery_respects_total_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """评价模式联合编排：真实 MPC/Runner/恢复，主段 3 步 + 恢复 2 步。

    仅把规划计算入口 ``src.ilqt.mpc_controller.do_replan`` 换成确定性 stub；
    ``MPCController.start/step/stop``、``EpisodeRunner`` 与 ``run_recovery_hold``
    全部真实执行。执行状态按真实 RM65 语义为 6DOF：控制 6 维、状态 12 维
    （6 q + 6 qdot）；同一执行对象既是 ``prep.execution`` 又是 Runner executor，
    因此恢复 q_ref 必须来自主段 3 步推进后的非零末态。X 历史含初态共 6 行
    （初始 1 行 + 5 次 execute 后的 5 行），U 历史 5 行，逐行独立快照。
    """
    audited = _S4AuditedExecution()
    prep = _s4_prep(total_steps=3, execution=audited)
    # 初始状态与每步推进量都必须非零：否则“恢复读主段末态”无法被证明。
    assert _S4_AUDITED_X_BASE.shape == (_S4_STATE_DIM,)
    assert _S4_AUDITED_X_DELTA.shape == (_S4_STATE_DIM,)
    assert np.all(_S4_AUDITED_X_BASE != 0.0)
    assert np.all(_S4_AUDITED_X_DELTA != 0.0)

    stub_results: list[PlanResult] = []

    def _deterministic_do_replan(*args: object, **kwargs: object) -> PlanResult:
        """规划计算确定性替身：只返回固定 PlanResult，不触碰 Controller 生命周期。"""
        # B2/T6：MPCController 现在总会把冻结的目标注入（factory + 冻结
        # inputs）作为 keyword 透传给 do_replan；位置参数合同保持不变。
        assert len(args) == 6
        # B2-continuation/I1：MPCController 还会把执行安全候选准入回调整体
        # 透传到 do_replan；位置参数合同保持不变。
        assert set(kwargs) <= {
            "objective_factory",
            "objective_inputs",
            "candidate_validator",
            "candidate_initializer",
        }
        result = _make_s4_plan_result()
        stub_results.append(result)
        return result

    monkeypatch.setattr(
        "src.ilqt.mpc_controller.do_replan", _deterministic_do_replan
    )
    planning_env = _build_s4_planning_env()
    mpc = MPCController(
        planning_env,
        _build_s4_mpc_config(),
        robot_limits=build_robot_limits(planning_env, RealRobotConfig()),
    )
    # 真实生命周期方法未被替换（只替换规划计算）
    assert mpc.start.__func__ is MPCController.start
    assert mpc.step.__func__ is MPCController.step
    assert mpc.stop.__func__ is MPCController.stop

    controller_us: list[np.ndarray] = []
    controller_k_hits: list[int] = []

    def _record_controller_step(ctx: object) -> None:
        """post_plan hook：只记录公开 MPCStepResult 的 u_cmd 副本与 k_hit。

        不读取 Controller 私有属性（``_step_count``/``_U_buffer`` 等）；
        ``k_hit`` 是公开结果字段，用它的序列证明真实 step 推进。
        """
        step_result = getattr(ctx, "mpc_result", None)
        assert isinstance(step_result, MPCStepResult)
        controller_us.append(
            np.asarray(step_result.u_cmd, dtype=np.float64).copy()
        )
        assert step_result.k_hit is not None
        controller_k_hits.append(int(step_result.k_hit))

    assembly, safety, sim = _s4_assembly(
        mpc, executor=audited, post_plan_hooks=[_record_controller_step]
    )
    # R1-01 核心：assembly.mpc 就是真实 Controller 本体，Runner 内部同一实例
    assert assembly.mpc is mpc
    assert assembly.runner._mpc is mpc
    assert isinstance(assembly.mpc, MPCController)
    assert type(assembly.runner) is EpisodeRunner
    # R2-01 核心：主段与恢复共享同一 6DOF 执行状态（同一对象）
    assert assembly.sim_component is audited
    assert assembly.runner._executor is audited
    assert prep.execution is audited
    assert prep.execution is assembly.runner._executor
    assert prep.execution.NQ == _S4_NQ
    assert prep.execution.NU == _S4_NU

    lifecycle = {"start": 0, "stop": 0}
    real_start = mpc.start
    real_stop = mpc.stop

    def _counting_start(*args: object, **kwargs: object) -> None:
        lifecycle["start"] += 1
        real_start(*args, **kwargs)

    def _counting_stop(*args: object, **kwargs: object) -> None:
        lifecycle["stop"] += 1
        real_stop(*args, **kwargs)

    monkeypatch.setattr(mpc, "start", _counting_start)
    monkeypatch.setattr(mpc, "stop", _counting_stop)

    recorded: dict[str, object] = {}
    _install_s4_stage_spies(monkeypatch, prep, assembly, recorded)
    # 恢复保持没有被替换：仍是 assessment.recovery 模块里的真实 run_recovery_hold
    assert (
        execution.run_recovery_hold.__module__
        == "src.sim.episode.assessment.recovery"
    )

    result = execution.run_v12_episode_impl(
        _resolved_config(), evaluation_protocol=_make_episode_protocol(5)
    )

    assert result.kind == "built"
    assert safety.k_hit_remaining == 99
    assert mpc.done is False
    assert mpc.ball_unreachable is False
    metrics = recorded["build_result"]["run_metrics"]
    assert metrics["total_steps"] == 3
    assert metrics["safe_steps"] == 3
    assert metrics["stop_reason"] == "max_steps"
    assert metrics["mpc_done"] is False
    assert recorded["build_result"]["post_hit_steps"] == 0
    assert (
        recorded["build_result"]["post_hit_skipped_reason"]
        == "evaluation_protocol"
    )

    # 单次捕获 + 同对象评分：评分拿到的必须是捕获返回的同一 evidence。
    assert recorded["evaluate"]["evidence"] is recorded["evidence"]
    assert recorded["evaluate"]["protocol"] is not None
    recovery = recorded["capture"]["recovery"]
    assert recovery.start_step == 3
    assert recovery.end_step == 5
    assert recovery.steps == 2
    assert recovery.failed is False

    # 真实生命周期只各调用一次；主段真实 3 步 + 恢复真实 2 步
    assert lifecycle == {"start": 1, "stop": 1}
    assert len(safety.filtered) == 5
    assert len(sim.u_history) == 5
    assert sim.step_index == 5
    # X 历史：构造时先存初始状态，再存 5 次 execute 推进后的状态 → 恰 6 行
    assert len(sim.x_history) == 6
    x_history = np.stack(sim.x_history)
    u_history = np.stack(sim.u_history)
    assert x_history.shape == (6, _S4_STATE_DIM)
    assert x_history.shape == (6, 12)  # 6 q + 6 qdot
    assert u_history.shape == (5, _S4_NU)
    assert u_history.shape == (5, 6)

    # 主段 U 逐行等于真实 Controller.step 返回，也等于 stub 规划结果
    assert len(controller_us) == 3
    assert len(stub_results) == 2  # start + step0 各一次，未触发额外重规划
    main_u = u_history[:3]
    stub_u = stub_results[-1].U_buffer
    assert _S4_REAL_MPC_U_ROWS.shape == (3, 6)
    assert np.all(_S4_REAL_MPC_U_ROWS != 0.0)
    assert stub_u.shape == (3, 6)
    for row_index in range(3):
        assert np.array_equal(
            main_u[row_index], _S4_REAL_MPC_U_ROWS[row_index]
        )
    assert np.array_equal(main_u, _S4_REAL_MPC_U_ROWS)
    assert np.array_equal(np.stack(controller_us), _S4_REAL_MPC_U_ROWS)
    assert np.array_equal(stub_u, _S4_REAL_MPC_U_ROWS)
    assert np.array_equal(main_u, np.stack(controller_us))
    # 真实 Controller 的公开推进证据：3 次 step 返回的公开 k_hit 序列
    # （不再断言私有 _step_count/_k_hit/_U_buffer，避免绑定内部实现细节）
    assert controller_k_hits == [9, 8, 7]

    # X 历史逐行按确定性规则增量演进（与 execute 的浮点运算逐位一致）
    expected_x_rows = [_S4_AUDITED_X_BASE.copy()]
    for _ in range(5):
        expected_x_rows.append(expected_x_rows[-1] + _S4_AUDITED_X_DELTA)
    expected_x_rows = np.stack(expected_x_rows)
    assert expected_x_rows.shape == (6, _S4_STATE_DIM)
    assert np.array_equal(x_history, expected_x_rows)
    assert np.array_equal(x_history[0], _S4_AUDITED_X_BASE)
    # 主段 3 步推进后的状态序列；x_history[3] 即主段/恢复交界状态
    assert np.array_equal(x_history[1:4], expected_x_rows[1:4])
    # 恢复两步推进后的状态
    assert np.array_equal(x_history[4:], expected_x_rows[4:])
    assert np.all(x_history != 0.0)
    assert not np.array_equal(x_history[0], x_history[-1])
    assert not np.array_equal(x_history[2], x_history[3])

    # 恢复起点 = 主段 3 步执行后的真实末态；q_ref = 该 12 维状态的前 6 维关节角
    prepared_execution_state = x_history[3].copy()
    assert prepared_execution_state.shape == (_S4_STATE_DIM,)
    q_ref = prepared_execution_state[:_S4_NQ].copy()
    assert q_ref.shape == (_S4_NQ,)
    assert np.array_equal(q_ref, expected_x_rows[3][:_S4_NQ])
    assert np.all(q_ref != 0.0)
    assert not np.array_equal(q_ref, np.zeros(_S4_NQ, dtype=np.float64))
    # 恢复 q_ref 不是初始状态/独立零状态：证明控制来自主段推进后的末态
    assert not np.array_equal(q_ref, _S4_AUDITED_X_BASE[:_S4_NQ])
    assert not np.array_equal(prepared_execution_state, _S4_AUDITED_X_BASE)

    # 恢复段 position hold 每步返回 q_ref 的独立拷贝（不是独立零状态）
    recovery_u = u_history[3:]
    assert recovery_u.shape == (2, _S4_NU)
    assert recovery_u.shape == (2, 6)
    for row_index in range(2):
        assert np.array_equal(recovery_u[row_index], q_ref)
        assert np.array_equal(
            recovery_u[row_index], prepared_execution_state[:_S4_NQ]
        )
    assert np.array_equal(recovery_u, np.tile(q_ref, (2, 1)))
    assert np.array_equal(sim.u_history[3], prepared_execution_state[:_S4_NQ])
    assert np.array_equal(sim.u_history[4], prepared_execution_state[:_S4_NQ])
    # position hold 控制来自主段末态 q_ref，整体非零（旧零位 fixture 会被拒绝）
    assert np.all(recovery_u != 0.0)
    assert not np.array_equal(
        recovery_u, np.zeros((2, _S4_NU), dtype=np.float64)
    )

    # X/U 历史行之间及与外部数组都不得共享内存（逐行独立快照）
    def _assert_independent(rows: list[np.ndarray]) -> None:
        """断言各行 dtype 为 float64、互不共享内存且数据指针不同。"""
        for i in range(len(rows)):
            assert rows[i].dtype == np.float64
            for j in range(i + 1, len(rows)):
                assert not np.shares_memory(rows[i], rows[j])
                assert (
                    rows[i].__array_interface__["data"][0]
                    != rows[j].__array_interface__["data"][0]
                )

    _assert_independent(sim.x_history)
    _assert_independent(sim.u_history)
    # 历史行与模块级常量容器也不得共享内存
    for x_row in sim.x_history:
        assert not np.shares_memory(x_row, _S4_AUDITED_X_BASE)
        assert not np.shares_memory(x_row, _S4_AUDITED_X_DELTA)
    for u_row in sim.u_history:
        assert not np.shares_memory(u_row, _S4_REAL_MPC_U_ROWS)
    for x_row in sim.x_history:
        for u_row in sim.u_history:
            assert not np.shares_memory(x_row, u_row)
    # 恢复 U 与主段 U / Controller 返回 / Controller 缓冲 / 交界状态均独立
    for recovery_row in sim.u_history[3:]:
        for main_row in sim.u_history[:3]:
            assert not np.shares_memory(recovery_row, main_row)
        for controller_row in controller_us:
            assert not np.shares_memory(recovery_row, controller_row)
        assert not np.shares_memory(recovery_row, stub_u)
        assert not np.shares_memory(recovery_row, sim.x_history[3])
        assert not np.shares_memory(recovery_row, q_ref)
        assert not np.shares_memory(recovery_row, prepared_execution_state)
    for index in range(3):
        assert not np.shares_memory(sim.u_history[index], stub_u)
        assert not np.shares_memory(sim.u_history[index], controller_us[index])


def test_zero_main_steps_recovery_uses_initial_execution_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S2：主段 0 步的 legacy 恢复从公有快照取初始执行目标并每步滤波前准备。

    真实 ``MPCController.start/stop``（只把规划计算 ``do_replan`` 换成确定性
    桩）与真实 ``run_recovery_hold``；执行/滤波为记录型替身。恢复目标必须
    来自 ``assembly.mpc.execution_target_snapshot()``（首计划接纳后的只读
    快照），不得重新规划或私造状态；``stop`` 后快照仍可查询且数值不变；
    每步在 ``safety.filter`` 之前交付同一步目标，恢复预算/控制不因 0 步主段
    改变。
    """
    from src.sim.episode.evaluation import run_recovery_hold

    stub_results: list[PlanResult] = []

    def _deterministic_do_replan(*args: object, **kwargs: object) -> PlanResult:
        """规划计算确定性替身：只返回固定 PlanResult，不触碰 Controller 生命周期。"""
        assert len(args) == 6
        assert set(kwargs) <= {
            "objective_factory",
            "objective_inputs",
            "candidate_validator",
            "candidate_initializer",
        }
        result = _make_s4_plan_result()
        stub_results.append(result)
        return result

    monkeypatch.setattr(
        "src.ilqt.mpc_controller.do_replan", _deterministic_do_replan
    )
    planning_env = _build_s4_planning_env()
    mpc = MPCController(
        planning_env,
        _build_s4_mpc_config(),
        robot_limits=build_robot_limits(planning_env, RealRobotConfig()),
    )
    arm_state = _S4_AUDITED_X_BASE.copy()
    mpc.start(
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
        arm_state,
    )
    # 真实 start 成功：首计划被接纳并发布执行目标（0 步主段不消耗目标）。
    assert len(stub_results) == 1
    assert mpc.done is False
    snapshot = mpc.execution_target_snapshot()
    assert snapshot is not None
    assert snapshot.k_hit == 10
    np.testing.assert_array_equal(snapshot.p_hit, [0.0, -0.6, 1.2])
    np.testing.assert_array_equal(snapshot.n_des, [0.0, 1.0, 0.0])
    # stop 后仍可查询：旧快照数值不被清理/改写，新快照数值一致。
    mpc.stop()
    after_stop = mpc.execution_target_snapshot()
    assert after_stop is not None
    assert after_stop is not snapshot
    assert after_stop.k_hit == snapshot.k_hit == 10
    np.testing.assert_array_equal(after_stop.p_hit, snapshot.p_hit)
    np.testing.assert_array_equal(after_stop.n_des, snapshot.n_des)

    events: list[tuple[str, object]] = []
    windows: list[tuple[int, int, int]] = []

    class _RecoveryFakeExecution:
        """恢复段执行替身：状态固定为 start 时的非零臂状态。"""

        NQ = _S4_NQ
        NU = _S4_NU

        def __init__(self) -> None:
            self.executed: list[np.ndarray] = []
            self.prepared: list[object] = []
            self.prepared_target: object | None = None

        def get_arm_state(self) -> np.ndarray:
            """返回固定 12 维臂状态（主段 0 步 → 恢复 q_ref 即初始状态）。"""
            return arm_state.copy()

        def prepare_execution_step(
            self,
            target: object,
            *,
            phase: str | None = None,
            physical_step: int | None = None,
        ) -> None:
            """记录每步滤波前交付的执行目标（legacy 路径应恰为快照对象）。"""
            assert phase is None
            self.prepared.append(target)
            self.prepared_target = target
            events.append(("prepare", target))

        def execute(self, u_cmd: object) -> None:
            """记录恢复控制；执行前必须已准备本步目标。"""
            assert self.prepared_target is not None
            self.executed.append(np.asarray(u_cmd, dtype=np.float64).copy())
            events.append(("execute", self.prepared_target))

    sim = _RecoveryFakeExecution()

    class _RecoveryFakeSafety:
        """恢复段安全滤波替身：记录滤波时已经交付的执行目标。"""

        def set_recovery_window(
            self,
            *,
            physical_step: int,
            remaining_main_steps: int,
            remaining_post_hit_steps: int,
        ) -> None:
            """记录有限恢复窗口（主段预算已结束，剩余步作为尾段预算）。"""
            windows.append(
                (
                    int(physical_step),
                    int(remaining_main_steps),
                    int(remaining_post_hit_steps),
                )
            )

        def filter(
            self, u_cmd: np.ndarray, state: np.ndarray
        ) -> tuple[np.ndarray, bool]:
            """记录滤波时执行端已看到的执行目标，并原样放行。"""
            del state
            events.append(("filter", sim.prepared_target))
            return np.asarray(u_cmd, dtype=np.float64).copy(), True

    safety = _RecoveryFakeSafety()
    assembly = SimpleNamespace(
        mpc=mpc,
        sim_component=sim,
        safety=safety,
        runner=None,
        set_recovery_window=safety.set_recovery_window,
    )
    prep = _s4_prep(total_steps=0, execution=sim)
    run_metrics = {
        "total_steps": 0,
        "safe_steps": 0,
        "stop_reason": "max_steps",
        "mpc_done": False,
        "unsafe": False,
    }
    # 记录恢复段对公有快照入口的调用：目标只能来自它，且只取一次。
    snapshot_calls: list[object] = []
    real_snapshot = mpc.execution_target_snapshot

    def _recording_snapshot() -> object:
        target = real_snapshot()
        snapshot_calls.append(target)
        return target

    monkeypatch.setattr(
        mpc, "execution_target_snapshot", _recording_snapshot
    )

    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_make_episode_protocol(3),
        run_metrics=run_metrics,
        step_contract="legacy",
    )

    # 预算/控制不变：恢复仍执行完整 3 步，控制恒为 0 步主段末态的 q_ref。
    assert outcome.failed is False
    assert (outcome.start_step, outcome.end_step, outcome.steps) == (0, 3, 3)
    assert [entry for entry in windows] == [(0, 0, 3), (1, 0, 2), (2, 0, 1)]
    assert len(sim.executed) == 3
    q_ref = arm_state[:_S4_NQ].copy()
    for control in sim.executed:
        np.testing.assert_array_equal(control, q_ref)
    # 每步在 filter 之前交付同一步目标；恢复段经公有快照取一次目标并逐步
    # 重交付同一个对象（与 stop 后的公有快照数值一致，不重新规划/私造）。
    assert len(sim.prepared) == 3
    recovery_target = sim.prepared[0]
    assert recovery_target is not None
    # 恢复段经 assembly.mpc.execution_target_snapshot() 恰好取一次目标。
    assert snapshot_calls == [recovery_target]
    assert all(target is recovery_target for target in sim.prepared)
    assert recovery_target.k_hit == after_stop.k_hit
    np.testing.assert_array_equal(recovery_target.p_hit, after_stop.p_hit)
    np.testing.assert_array_equal(recovery_target.n_des, after_stop.n_des)
    assert len(events) == 9
    for index in range(3):
        step_events = events[index * 3 : index * 3 + 3]
        assert [name for name, _ in step_events] == [
            "prepare",
            "filter",
            "execute",
        ]
        assert all(target is recovery_target for _, target in step_events)
    # 恢复 fact 正常落账（0 步主段不被回填成其它指标）。
    assert run_metrics["recovery_steps"] == 3
    assert run_metrics["recovery_failed"] is False
    assert run_metrics["total_steps"] == 0
    assert run_metrics["safe_steps"] == 0


def test_legacy_recovery_prepares_each_step_without_set_window_capability() -> None:
    """S2：legacy 恢复每步滤波前交付目标，独立于可选 set_recovery_window。

    assembly 不提供 ``set_recovery_window`` 时恢复窗口设置可以缺省，但执行
    目标准备仍是正式合同：既有门禁之后经 ``mpc.execution_target_snapshot()``
    取一次目标，并在每步 ``safety.filter`` 之前交付同一对象。
    """
    from src.sim.episode.evaluation import run_recovery_hold

    target = ExecutionTarget(
        k_hit=10,
        p_hit=np.array([0.40, 0.20, 0.80], dtype=np.float64),
        n_des=np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )

    class _SnapshotMpc:
        """只提供恢复门禁事实与公开目标快照的最小控制器替身。"""

        ball_unreachable = False

        def __init__(self) -> None:
            self.snapshot_calls = 0

        def execution_target_snapshot(self) -> ExecutionTarget:
            """返回已接纳计划的公开只读目标快照。"""
            self.snapshot_calls += 1
            return target

    events: list[tuple[str, object]] = []

    class _RecoveryFakeExecution:
        """恢复段执行替身：记录准备/执行顺序与目标引用。"""

        NQ = _S4_NQ
        NU = _S4_NU

        def __init__(self) -> None:
            self.executed = 0
            self.prepared: list[object] = []
            self.prepared_target: object | None = None

        def get_arm_state(self) -> np.ndarray:
            """返回固定 12 维臂状态（position 模式下 q_ref 即该状态）。"""
            return np.zeros(_S4_STATE_DIM, dtype=np.float64)

        def prepare_execution_step(
            self,
            target_obj: object,
            *,
            phase: str | None = None,
            physical_step: int | None = None,
        ) -> None:
            """记录 legacy 每步准备；正常路径不传 phase/physical_step。"""
            assert phase is None
            assert physical_step is None
            self.prepared.append(target_obj)
            self.prepared_target = target_obj
            events.append(("prepare", target_obj))

        def execute(self, u_cmd: object) -> None:
            """执行前必须已准备本步目标。"""
            assert self.prepared_target is not None
            self.executed += 1
            events.append(("execute", self.prepared_target))

    sim = _RecoveryFakeExecution()

    class _RecoveryFakeSafety:
        """没有 set_recovery_window 能力的安全滤波替身。"""

        def filter(
            self, u_cmd: np.ndarray, state: np.ndarray
        ) -> tuple[np.ndarray, bool]:
            """记录滤波时执行端已看到的准备目标，并原样放行。"""
            del state
            events.append(("filter", sim.prepared_target))
            return np.asarray(u_cmd, dtype=np.float64).copy(), True

    safety = _RecoveryFakeSafety()
    mpc = _SnapshotMpc()
    assembly = SimpleNamespace(
        mpc=mpc,
        sim_component=sim,
        safety=safety,
        runner=None,
    )
    assert not hasattr(assembly, "set_recovery_window")
    prep = _s4_prep(total_steps=0, execution=sim)
    run_metrics = {
        "total_steps": 0,
        "safe_steps": 0,
        "stop_reason": "max_steps",
        "mpc_done": False,
        "unsafe": False,
    }

    outcome = run_recovery_hold(
        prep=prep,
        assembly=assembly,
        protocol=_make_episode_protocol(3),
        run_metrics=run_metrics,
        step_contract="legacy",
    )

    assert outcome.failed is False
    assert (outcome.start_step, outcome.end_step, outcome.steps) == (0, 3, 3)
    assert sim.executed == 3
    # 门禁后经公有快照取一次目标，逐步重交付同一对象。
    assert mpc.snapshot_calls == 1
    assert len(sim.prepared) == 3
    assert all(prepared is target for prepared in sim.prepared)
    # 即使窗口能力缺失，每步顺序仍固定为 prepare → filter → execute。
    assert [name for name, _ in events] == ["prepare", "filter", "execute"] * 3
    for _, prepared_target in events:
        assert prepared_target is target


def test_evaluation_runner_error_skips_recovery_and_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """主段 runner 抛错：真实清理一次后原异常传播，恢复/评价/结果零调用。"""
    sim = _S4FakeSim()
    prep = _s4_prep(total_steps=3, execution=sim)
    mpc = _S4FakeMpc(fail_step=1)
    assembly, _safety, sim = _s4_assembly(mpc, executor=sim)
    recorded: dict[str, object] = {}
    _install_s4_stage_spies(monkeypatch, prep, assembly, recorded)

    recovery_spy: list[dict] = []
    capture_spy: list[dict] = []
    evaluate_spy: list[dict] = []
    build_result_spy: list[dict] = []

    def _recovery(**kwargs: object) -> None:
        recovery_spy.append(dict(kwargs))
        raise AssertionError("主段异常后不得进入恢复")

    def _capture(**kwargs: object) -> None:
        capture_spy.append(dict(kwargs))
        raise AssertionError("主段异常后不得捕获评价证据")

    def _evaluate(
        evidence: object, protocol: object, **kwargs: object
    ) -> None:
        evaluate_spy.append({"evidence": evidence, "protocol": protocol})
        raise AssertionError("主段异常后不得进入评价")

    def _build_result(**kwargs: object) -> None:
        build_result_spy.append(dict(kwargs))
        raise AssertionError("主段异常后不得构造结果")

    monkeypatch.setattr(execution, "run_recovery_hold", _recovery)
    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", _capture)
    monkeypatch.setattr(scoring_module, "evaluate_evidence", _evaluate)
    monkeypatch.setattr(execution, "build_result", _build_result)

    with pytest.raises(RuntimeError, match="mpc step boom"):
        execution.run_v12_episode_impl(
            _resolved_config(), evaluation_protocol=_make_episode_protocol(5)
        )

    assert mpc.stop_calls == 1
    assert len(sim.executed) == 1
    assert recovery_spy == []
    assert capture_spy == []
    assert evaluate_spy == []
    assert build_result_spy == []


def test_evaluation_recovery_error_skips_evaluation_and_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """恢复段 execute 抛错：原异常传播，评价/结果零调用。

    S2 契约要求记录“确认完整返回的 execute 次数”后原异常重抛，不补造
    RecoveryOutcome、不猜测物理步数；本测试主段 3 次 execute 均完整返回，
    因此日志中的确认次数必须为 0（恢复段尚未完整执行任何一步）。
    """
    sim = _S4FakeSim()
    prep = _s4_prep(total_steps=3, execution=sim)
    mpc = _S4FakeMpc()
    assembly, _safety, sim = _s4_assembly(mpc, executor=sim)
    sentinel = RuntimeError("recovery exec boom")
    sim.fail_at = 3
    sim.error = sentinel
    recorded: dict[str, object] = {}
    _install_s4_stage_spies(monkeypatch, prep, assembly, recorded)

    capture_spy: list[dict] = []
    evaluate_spy: list[dict] = []
    build_result_spy: list[dict] = []

    def _capture(**kwargs: object) -> SimpleNamespace:
        capture_spy.append(dict(kwargs))
        return SimpleNamespace(recovery=kwargs["recovery"])

    def _evaluate(
        evidence: object, protocol: object, **kwargs: object
    ) -> SimpleNamespace:
        evaluate_spy.append({"evidence": evidence, "protocol": protocol})
        return SimpleNamespace(recovery=None)

    def _build_result(**kwargs: object) -> SimpleNamespace:
        build_result_spy.append(dict(kwargs))
        return SimpleNamespace(kind="built")

    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", _capture)
    monkeypatch.setattr(scoring_module, "evaluate_evidence", _evaluate)
    monkeypatch.setattr(execution, "build_result", _build_result)

    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError) as excinfo:
        execution.run_v12_episode_impl(
            _resolved_config(),
            evaluation_protocol=_make_episode_protocol(5),
        )

    assert excinfo.value is sentinel
    assert mpc.stop_calls == 1
    assert len(sim.executed) == 3
    assert capture_spy == []
    assert evaluate_spy == []
    assert build_result_spy == []
    assert "确认完整返回的 execute 次数=0" in caplog.text
