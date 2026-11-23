"""RV2 残留 A 回归：worker 对 v2 产物写入异常的“科学失败 vs 完整性错误”分类。

本文件是**真实链测试**（不是对 writer/loader 的 mock 单测）：

- 真实 ``materialize_campaign`` 物化 P0 campaign 与任务；
- 真实 worker ``main`` 做执行前校验、解析配置、写证据、写 trajectory、
  写 completion（不替换 writer/completion 保存）；
- 仅把 ``run_v12_episode``（真实 MuJoCo 回合执行）替换为 fake：这是被允许
  控制的外部边界，禁止真实回合。

覆盖 RV2 spec 第 2 项要求的六类边界：

1. 完全成功：v2 写入 ``written=true``，completion 正常（status=ok）；
2. 真正的非有限科学内容：只跳过 v2（专用异常），保留原 status/failure_reason，
   已写证据（trajectory.npz 原始 NaN）保留；
3. 有限但科学失败：v2 正常写入，且 ``load_tuning_replay`` 仍可重建；
4. 缺装配依赖清单：``artifact_integrity_error``，不得静默降级为科学失败；
5. 复制后摘要漂移（``_copy_verified`` 失败）：``artifact_integrity_error``；
6. 数组维度损坏：``artifact_integrity_error``。

修复前（RV1）旧实现用 ``except ValueError`` 把所有 writer ValueError 都当
“内容不可物化”跳过，场景 4/5/6 会被静默降级为科学失败并保留 ok 状态；本
文件用 fake 回合构造“评价本身成功（ok）”的结果来证明这类完整性错误必须
落 ``artifact_integrity_error`` 且 completion 不得 ok。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

# 复用同目录 worker 真实链测试的 campaign 物化与 fake 回合基础设施：
# 那里已证明“真实 worker + fake run_v12_episode”能走完整落盘路径。
import test_r1d_tuning_worker_numerical as base

from scripts.exp import tuning_replay
from scripts.exp._run_r1d_tuning_episode import (
    _EVALUATION_CONTRACT_VERSION_ENV,
    _V12_EPISODE_DIR_NAME,
    _check_effective_physics_identity,
    _evaluation_contract_version_env,
    _task_contract_version,
)
from scripts.exp.r1d_tuning_cases import build_tasks
from scripts.exp.r1d_tuning_schema import (
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_V3,
    SCORING_CONTRACT_VERSION,
    TASK_SCHEMA_VERSION_V3,
    EvaluationProtocol,
    load_campaign,
)
from src.sim.episode.assessment.evidence import (
    capture_evaluation_evidence,
)
from src.sim.episode.assessment.records import ContactEvidence
from src.sim.episode.assessment.scoring import evaluate_evidence
from src.sim.episode.physics import apply_physics_override
from src.sim.episode.types import V12EpisodeResult
from src.sim.v12_robot_adapter import build_v12_robot


def _frames_for(protocol: EvaluationProtocol) -> int:
    """返回与评价协议一致的历史帧数（含初始帧，故为总步数 + 1）。"""
    return int(protocol.total_steps) + 1


def _success_arrays(
    protocol: EvaluationProtocol, *, dt: float
) -> dict[str, np.ndarray]:
    """构造可被真实评分判为 ok 的有限数组（零速度、零误差）。"""
    frames = _frames_for(protocol)
    return {
        "X": np.zeros((frames, 2 * base._NQ), dtype=np.float64),
        "U": np.zeros((frames - 1, base._NU), dtype=np.float64),
        "ball_pos": np.tile(
            np.array([0.4, -2.2, 1.1], dtype=np.float64), (frames, 1)
        ),
        "ball_vel": np.tile(
            np.array([0.0, 6.5, 1.4], dtype=np.float64), (frames, 1)
        ),
        "racket_pos": np.tile(
            np.array([0.6, -1.0, 1.3], dtype=np.float64), (frames, 1)
        ),
        "time": np.arange(frames, dtype=np.float64) * float(dt),
    }


def _success_assembly(
    protocol: EvaluationProtocol, arrays: dict[str, np.ndarray]
) -> SimpleNamespace:
    """构造能判出 contact_success + settle 的组装快照（含真实接触证据）。"""
    frames = int(arrays["X"].shape[0])
    contact = ContactEvidence(
        step=200,
        time_s=1.0,
        ball_geom_name="ball",
        other_geom_name="racket_face",
        surface_kind="face",
        distance_m=0.0,
        face_speed_m_s=0.8,
        physical_contact=True,
        hit_type="active",
    )
    sim_component = SimpleNamespace(
        X_history=[row.copy() for row in arrays["X"]],
        U_history=[row.copy() for row in arrays["U"]],
        ball_pos_history=[row.copy() for row in arrays["ball_pos"]],
        ball_vel_history=[row.copy() for row in arrays["ball_vel"]],
        contact_events=[contact],
        tcp_speed_history=[0.0 for _ in range(frames)],
        tau_history=[np.zeros(base._NU, dtype=np.float64) for _ in range(frames - 1)],
        history_includes_initial_state=True,
    )
    return SimpleNamespace(
        sim_component=sim_component,
        safety=SimpleNamespace(last_stop_reason=None),
        mpc=SimpleNamespace(ball_unreachable=False),
    )


def _no_contact_assembly(
    protocol: EvaluationProtocol, arrays: dict[str, np.ndarray]
) -> SimpleNamespace:
    """构造“无合格接触”的有限组装快照（科学失败，但内容可物化）。"""
    assembly = _success_assembly(protocol, arrays)
    assembly.sim_component.contact_events = []
    return assembly


def _success_run_metrics(protocol: EvaluationProtocol) -> dict[str, Any]:
    """返回与协议总步数一致的成功 run_metrics。"""
    steps = int(protocol.total_steps)
    return {
        "total_steps": steps,
        "safe_steps": steps,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }


def _failed_run_metrics(protocol: EvaluationProtocol) -> dict[str, Any]:
    """返回有限但科学失败（unsafe 停止）的 run_metrics。"""
    metrics = _success_run_metrics(protocol)
    metrics["stop_reason"] = "unsafe"
    metrics["unsafe"] = True
    return metrics


def _evaluate(
    protocol: EvaluationProtocol,
    *,
    assembly: SimpleNamespace,
    run_metrics: dict[str, Any],
) -> tuple[dict[str, Any], Any]:
    """用真实证据捕获 + 真实纯评分生成与 evidence 同源的 evaluation。"""
    evidence = capture_evaluation_evidence(
        prep=base._fake_prep(),
        assembly=assembly,
        run_metrics=dict(run_metrics),
        recovery=base.RecoveryOutcome(start_step=0, end_step=0, steps=0),
        wall_time_s=0.1,
    )
    return evaluate_evidence(evidence, protocol), evidence


def _real_dependency_result(
    config: Any,
    *,
    evaluation: dict[str, Any],
    evidence: Any,
    arrays: dict[str, np.ndarray],
    physics_override: Any,
) -> V12EpisodeResult:
    """用真实 ``build_v12_robot`` 闭包与真实物理覆盖快照构造回合结果。

    与 replay 测试的 ``_build_attempt`` 同源：joint_names/physics_snapshot/
    model_dependency_manifest 都来自真实 bundle，使 ``load_tuning_replay``
    的关节绑定与物理恢复校验走真实语义（不是为回放定制的伪造值）。
    """
    bundle = build_v12_robot(config)
    snapshot = apply_physics_override(
        bundle, physics_override, nominal_restitution=0.75
    )
    manifest = getattr(bundle, "robot_model_bundle", None)
    dependency_manifest = (
        [dict(entry) for entry in manifest.dependency_manifest]
        if manifest is not None
        else []
    )
    return V12EpisodeResult(
        config=config,
        robot_id=str(config.robot_id),
        mode=str(config.actuator_mode),
        joint_names=tuple(str(name) for name in bundle.joint_names),
        dt=float(config.dt),
        racket_id=None if bundle.racket is None else str(bundle.racket.racket_id),
        X=arrays["X"],
        U=arrays["U"],
        ball_pos=arrays["ball_pos"],
        ball_vel=arrays["ball_vel"],
        time=arrays["time"],
        racket_pos=arrays["racket_pos"],
        hit_type="miss",
        hit_step=-1,
        active_contact=False,
        passive_contact=False,
        v_ee_at_hit=None,
        p_ee_at_hit=None,
        ball_pos_at_hit=None,
        ball_out_speed=None,
        ball_out_vy=None,
        metrics={},
        model_dependency_manifest=dependency_manifest,
        evaluation=evaluation,
        physics_snapshot=snapshot,
        evaluation_evidence=evidence,
    )


def _make_fake_episode(
    *,
    mode: str,
    mutate: Any = None,
) -> Any:
    """构造注入 worker 的 fake ``run_v12_episode``。

    Args:
        mode: ``"ok"`` 用成功评价；``"no_contact"`` 用有限科学失败评价；
            ``"nonfinite"`` 用非有限科学失败评价与轨迹。
        mutate: 可选的结果改写函数，用于制造 writer 完整性错误。
    """

    def fake_run_v12_episode(
        config: Any,
        *,
        ball_initial_state: Any,
        evaluation_protocol: EvaluationProtocol,
        physics_override: Any,
    ) -> V12EpisodeResult:
        del ball_initial_state
        if mode == "nonfinite":
            # 与真实数值失败同源：X/TCP 含 NaN/Inf，评价判 numerical_failure。
            evaluation, evidence = base._fake_evaluation(
                protocol=evaluation_protocol,
                assembly=base._fake_assembly(),
                run_metrics=dict(base._RUN_METRICS),
                recovery=base.RecoveryOutcome(start_step=base._N, end_step=base._N, steps=0),
            )
            result = base._fake_v12_result(
                config,
                evaluation=evaluation,
                evidence=evidence,
                trajectory=dict(base._TRAJECTORY_FIELDS),
                metrics=dict(base._RUN_METRICS),
            )
            return result if mutate is None else mutate(result)

        arrays = _success_arrays(evaluation_protocol, dt=float(config.dt))
        if mode == "ok":
            assembly = _success_assembly(evaluation_protocol, arrays)
            run_metrics = _success_run_metrics(evaluation_protocol)
        else:
            assembly = _no_contact_assembly(evaluation_protocol, arrays)
            run_metrics = _failed_run_metrics(evaluation_protocol)
        evaluation, evidence = _evaluate(
            evaluation_protocol,
            assembly=assembly,
            run_metrics=run_metrics,
        )
        assert evaluation["status"] == ("ok" if mode == "ok" else "failed"), (
            f"fake 评价状态与场景不符：mode={mode} status={evaluation['status']}"
        )
        result = _real_dependency_result(
            config,
            evaluation=evaluation,
            evidence=evidence,
            arrays=arrays,
            physics_override=physics_override,
        )
        return result if mutate is None else mutate(result)

    return fake_run_v12_episode


@pytest.fixture(scope="module")
def campaign(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """模块级物化一次真实 P0 campaign（临时根 + 测试用固定代码身份）。"""
    return base._materialize_worker_campaign(
        tmp_path_factory.mktemp("rv2-worker-artifact-errors")
    )


def _read_completion(attempt_dir: Path) -> dict[str, Any]:
    """读取 attempt 的 completion.json。"""
    path = attempt_dir / "completion.json"
    assert path.is_file(), base._completion_debug(attempt_dir)
    return json.loads(path.read_text(encoding="utf-8"))


def _run_case(
    campaign: SimpleNamespace,
    *,
    index: int,
    fake: Any,
) -> SimpleNamespace:
    """在独立 P0 任务上跑一次真实 worker 主路径。"""
    task = campaign.tasks[index]
    return base._run_worker(
        campaign=campaign, task=task, fake_run_v12_episode=fake
    )


def _assert_artifact_integrity_error(
    record: SimpleNamespace, *, needle: str | None = None
) -> dict[str, Any]:
    """断言 worker 以 artifact_integrity_error 结束且未产出 ok completion。"""
    assert record.returncode == 1, base._completion_debug(record.attempt_dir)
    completion = _read_completion(record.attempt_dir)
    metadata = completion["execution_metadata"]
    assert completion["status"] == "error"
    assert metadata["error_kind"] == "artifact_integrity_error"
    assert metadata["error_stage"] == "v12_episode"
    if needle is not None:
        assert needle in completion["failure_reason"]
    return completion


def test_success_episode_writes_v2_and_ok_completion(
    campaign: SimpleNamespace,
) -> None:
    """完全成功回合：真实 worker 写 v2 三件产物，completion 为 ok。"""
    record = _run_case(campaign, index=0, fake=_make_fake_episode(mode="ok"))
    assert record.returncode == 0, base._completion_debug(record.attempt_dir)
    completion = _read_completion(record.attempt_dir)
    assert completion["status"] == "ok"
    assert completion["failure_reason"] is None
    metadata = completion["execution_metadata"]
    assert metadata["v2_artifacts"] == {"written": True}
    assert metadata["evidence_kind"] == "evaluation"
    artifacts = completion["artifacts"]
    for name in (
        "v12_episode",
        "v12_episode_npz",
        "v12_episode_snapshot",
        "trajectory",
        "evaluation",
        "physics_snapshot",
    ):
        assert name in artifacts, f"completion.artifacts 缺少 {name}"
    v2_dir = record.attempt_dir / _V12_EPISODE_DIR_NAME
    assert (v2_dir / "v12_episode.json").is_file()
    assert (v2_dir / "v12_episode.npz").is_file()
    assert (v2_dir / "snapshot" / "manifest.json").is_file()
    evaluation = json.loads(
        (record.attempt_dir / "evaluation.json").read_text(encoding="utf-8")
    )
    assert evaluation["status"] == "ok"



def test_nonfinite_science_skips_v2_and_preserves_failure(
    campaign: SimpleNamespace,
) -> None:
    """真正非有限科学失败：只跳过 v2，保留原 status/failure_reason 与原始轨迹。"""
    record = _run_case(campaign, index=1, fake=_make_fake_episode(mode="nonfinite"))
    assert record.returncode == 0, base._completion_debug(record.attempt_dir)
    completion = _read_completion(record.attempt_dir)
    evaluation = json.loads(
        (record.attempt_dir / "evaluation.json").read_text(encoding="utf-8")
    )
    assert completion["status"] == "failed"
    assert completion["failure_reason"] == evaluation["failure_reason"]
    metadata = completion["execution_metadata"]
    v2_artifacts = metadata["v2_artifacts"]
    assert v2_artifacts["written"] is False
    assert v2_artifacts["reason"].startswith("NonFiniteArtifactContentError: ")
    assert "含非有限值" in v2_artifacts["reason"]
    names = set(completion["artifacts"])
    assert not any(name.startswith("v12_episode") for name in names)
    v2_dir = record.attempt_dir / _V12_EPISODE_DIR_NAME
    produced = (
        {path for path in v2_dir.rglob("*") if path.is_file()}
        if v2_dir.exists()
        else set()
    )
    assert produced == set()
    # 已写证据保留：trajectory.npz 原样保存科学失败的非有限数组。
    trajectory = np.load(record.attempt_dir / "trajectory.npz", allow_pickle=False)
    assert not np.all(np.isfinite(trajectory["X"]))


def test_finite_scientific_failure_is_still_replayable(
    campaign: SimpleNamespace,
) -> None:
    """有限科学失败仍可物化 v2，且回放侧能从保存配置/闭包重建。"""
    record = _run_case(
        campaign, index=2, fake=_make_fake_episode(mode="no_contact")
    )
    assert record.returncode == 0, base._completion_debug(record.attempt_dir)
    completion = _read_completion(record.attempt_dir)
    assert completion["status"] == "failed"
    assert completion["failure_reason"].startswith("no_qualified_contact")
    assert completion["execution_metadata"]["v2_artifacts"] == {"written": True}
    replay = tuning_replay.load_tuning_replay(record.attempt_dir)
    assert replay.completion.status == "failed"
    assert replay.summary["model_dependency_source"] == "v2_manifest"
    assert replay.summary["planning_nominal"] is True
    assert replay.summary["phase"] == "P0"
    assert replay.summary["frame_count"] == _frames_for(
        EvaluationProtocol.from_dict(record.task.evaluation_protocol)
    )


def test_missing_dependency_manifest_is_artifact_integrity_error(
    campaign: SimpleNamespace,
) -> None:
    """缺装配依赖清单（严格模式）不得被当作科学失败跳过，必须完整性报错。"""

    def drop_manifest(result: V12EpisodeResult) -> V12EpisodeResult:
        return dataclasses.replace(result, model_dependency_manifest=[])

    record = _run_case(
        campaign, index=3, fake=_make_fake_episode(mode="ok", mutate=drop_manifest)
    )
    completion = _assert_artifact_integrity_error(
        record, needle="装配依赖清单"
    )
    assert completion["status"] != "ok"
    # 已写半成品保留：evaluation/trajectory 不清洗，completion 记录完整性错误。
    assert (record.attempt_dir / "evaluation.json").is_file()
    assert (record.attempt_dir / "trajectory.npz").is_file()
    assert (record.attempt_dir / "input_validation.json").is_file()
    assert completion["artifacts"] == {}


def test_copy_verified_drift_is_artifact_integrity_error(
    campaign: SimpleNamespace,
) -> None:
    """复制后摘要变化（``_copy_verified``）必须落 artifact_integrity_error。"""

    def drift_manifest(result: V12EpisodeResult) -> V12EpisodeResult:
        asset = record_tmp_root() / "external_mesh.stl"
        asset.write_bytes(b"old-bytes")
        stale_sha = hashlib.sha256(b"old-bytes").hexdigest()
        entry = {
            "role": "mesh",
            "relative_path": "external/external_mesh.stl",
            "source": str(asset),
            "sha256": stale_sha,
            "size": len(b"old-bytes"),
        }
        # 在 writer 归一化之后、复制校验之前改变源文件内容。
        asset.write_bytes(b"changed-bytes-after-derive")
        return dataclasses.replace(result, model_dependency_manifest=[entry])

    record = _run_case(
        campaign, index=4, fake=_make_fake_episode(mode="ok", mutate=drift_manifest)
    )
    _assert_artifact_integrity_error(record, needle="复制前被改动")


def record_tmp_root() -> Path:
    """返回本测试会话的临时根目录（供外部资产漂移用例使用）。"""
    root = _TMP_ROOTS["root"]
    root.mkdir(parents=True, exist_ok=True)
    return root


def test_bad_array_shape_is_artifact_integrity_error(
    campaign: SimpleNamespace,
) -> None:
    """坏数组维度（坏 shape）不得被当作科学失败跳过。"""

    def bad_shape(result: V12EpisodeResult) -> V12EpisodeResult:
        return dataclasses.replace(
            result, X=np.zeros((result.X.shape[0], 8), dtype=np.float64)
        )

    record = _run_case(
        campaign, index=5, fake=_make_fake_episode(mode="ok", mutate=bad_shape)
    )
    _assert_artifact_integrity_error(record, needle="形状")


def test_bad_joint_layout_is_artifact_integrity_error(
    campaign: SimpleNamespace,
) -> None:
    """坏关节布局（joint_names 与数组宽度不一致）必须完整性报错。"""

    def bad_layout(result: V12EpisodeResult) -> V12EpisodeResult:
        return dataclasses.replace(result, joint_names=("joint_1",))

    record = _run_case(
        campaign, index=6, fake=_make_fake_episode(mode="ok", mutate=bad_layout)
    )
    _assert_artifact_integrity_error(record, needle="joint_names")


_TMP_ROOTS: dict[str, Path] = {}


@pytest.fixture(autouse=True)
def _isolated_external_root(tmp_path: Path) -> Any:
    """为每个用例提供独立外部资产根（不写入仓库/EXEC-01 现场）。"""
    previous = _TMP_ROOTS.get("root")
    _TMP_ROOTS["root"] = tmp_path / "external-assets"
    try:
        yield
    finally:
        if previous is None:
            _TMP_ROOTS.pop("root", None)
        else:
            _TMP_ROOTS["root"] = previous

# ---------------------------------------------------------------------------
# B5/S12：worker 评分合同版本 helper（版本相关断言）
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def v2_task(campaign: SimpleNamespace) -> Any:
    """返回真实物化的 v2 任务（旧 schema，仅读兼容执行）。"""
    return campaign.tasks[0]


@pytest.fixture(scope="module")
def v3_task(v2_task: Any) -> Any:
    """返回同一科学配置物化出的 v3 任务（8 字段载荷 + 版本绑定）。"""
    config = load_campaign(base._CONFIG_PATH)
    config = dataclasses.replace(
        config, task_schema_version=TASK_SCHEMA_VERSION_V3
    )
    return build_tasks(config, "P0")[0]


def test_task_contract_version_follows_task_schema(v2_task: Any, v3_task: Any) -> None:
    """v2 任务按历史 legacy 执行，v3 任务按新版评分合同执行。"""
    assert _task_contract_version(v2_task) == EVALUATION_CONTRACT_VERSION_LEGACY
    assert _task_contract_version(v3_task) == SCORING_CONTRACT_VERSION
    assert SCORING_CONTRACT_VERSION == EVALUATION_CONTRACT_VERSION_V3


def test_evaluation_contract_version_env_sets_and_restores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上下文管理器设置环境变量，退出后恢复原值（含未设置场景）。"""
    monkeypatch.delenv(_EVALUATION_CONTRACT_VERSION_ENV, raising=False)
    with _evaluation_contract_version_env(EVALUATION_CONTRACT_VERSION_V3):
        assert os.environ[_EVALUATION_CONTRACT_VERSION_ENV] == (
            EVALUATION_CONTRACT_VERSION_V3
        )
    assert _EVALUATION_CONTRACT_VERSION_ENV not in os.environ

    monkeypatch.setenv(_EVALUATION_CONTRACT_VERSION_ENV, "previous-value")
    with _evaluation_contract_version_env(EVALUATION_CONTRACT_VERSION_LEGACY):
        assert os.environ[_EVALUATION_CONTRACT_VERSION_ENV] == (
            EVALUATION_CONTRACT_VERSION_LEGACY
        )
    assert os.environ[_EVALUATION_CONTRACT_VERSION_ENV] == "previous-value"


def test_evaluation_contract_version_env_rejects_unknown_version() -> None:
    """白名单外版本在进入上下文之前即报错，且不得污染环境变量。"""
    assert _EVALUATION_CONTRACT_VERSION_ENV not in os.environ
    with pytest.raises(ValueError, match="不支持的评分合同版本"), (
        _evaluation_contract_version_env("r1d_bogus_v9")
    ):
        pass
    assert _EVALUATION_CONTRACT_VERSION_ENV not in os.environ


def _result_with_physics_hash(value: Any) -> SimpleNamespace:
    """构造带 ``metrics["physics_identity"]`` 的回合结果替身。"""
    return SimpleNamespace(metrics={"physics_identity": {"hash": value}})


def test_check_effective_physics_identity_v3(v3_task: Any) -> None:
    """v3 任务核对执行侧物理身份：一致通过、缺失/不一致给出失败原因。"""
    expected = v3_task.effective_physics_hash
    assert isinstance(expected, str) and len(expected) == 64

    ok, identity = _check_effective_physics_identity(
        v3_task, _result_with_physics_hash(expected.upper())
    )
    assert ok is None
    assert identity == {"hash": expected.upper()}

    missing, missing_identity = _check_effective_physics_identity(
        v3_task, SimpleNamespace(metrics={})
    )
    assert missing == "effective_physics_missing"
    assert missing_identity is None

    mismatch, mismatch_identity = _check_effective_physics_identity(
        v3_task, _result_with_physics_hash("0" * 64)
    )
    assert mismatch == "effective_physics_mismatch"
    assert mismatch_identity == {"hash": "0" * 64}


def test_check_effective_physics_identity_v2_is_noop(v2_task: Any) -> None:
    """v2 任务不校验物理身份（历史任务只读，不得因新字段改变结论）。"""
    assert v2_task.effective_physics_hash is None
    assert _check_effective_physics_identity(
        v2_task, _result_with_physics_hash("f" * 64)
    ) == (None, None)
