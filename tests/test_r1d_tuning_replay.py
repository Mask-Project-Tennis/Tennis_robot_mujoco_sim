"""RV1 ST01/SP02 验收：attempt v2 证据的离线回放重建（合成 episode，无真实回合）。

覆盖内容：

- producer 用既有 ``write_episode_artifacts`` 把真实回合写成 ``attempt/v12_episode/``
  v2 产物（JSON + NPZ + 输入快照 + 模型依赖闭包），completion 记录 v2 条目；
- ``load_tuning_replay`` 只读消费 v2 产物，经既有 ``load_episode_artifacts`` /
  ``build_replay_bundle`` 从保存配置/快照/闭包重建，不按 ``task.argv`` 重读原
  robot/runtime/racket YAML、不从仓库重读原模型；
- 保存的 joint_names/layout/dt/帧数/记录状态与 physics_snapshot 恢复一致，
  7 关节 bundle 拒绝 ``X=(N, 8)`` 等错误宽度，非有限/坏身份/坏摘要被拒绝；
- 执行侧按保存绝对物理值恢复、规划侧保持标称估计、派生量恰好刷新一次；
- 原始 campaign 输入（candidates/cases/physics/protocol）或临时模型树被移走后
  仍可只凭 attempt 证据重建；
- 冻结模型依赖闭包按 campaign 配置的 ``paths["reports"]`` 定位（含自定义目录与
  P1+ 阶段），合法冻结不被忽略、摘要漂移被拒绝；
- 旧 attempt 无 v2 产物（或 producer 因内容不可物化而显式跳过 v2）时给出明确
  错误，绝不静默回退读取原输入伪装成功；
- completion 记录的 v2 JSON/NPZ/snapshot 已校验路径必须与固定布局真实消费路径
  一致，否则在模型构建前拒绝（禁止“校验一份副本、消费另一份文件”）。

全部证据由 ``materialize_campaign`` 的临时 campaign 加合成 episode 结果组成，
不运行真实仿真回合；MuJoCo 仅用于模型构造与模型常量读取。
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

# 复用真实冻结链测试的冻结写入器（真实 gates.write_freeze + 真实自校验），
# 本文件的冻结用例不再替换 gates.load_freeze_manifests/validate_freeze。
from test_r1d_tuning_freeze_chain import (
    _tamper_real_freeze_closure,
    write_real_freeze,
)

from scripts.exp import _run_r1d_tuning_episode as worker
from scripts.exp import r1d_tuning_cases as cases
from scripts.exp import r1d_tuning_schema as schema
from scripts.exp import tuning_replay
from src.sim import episode_artifacts as artifacts
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.physics import PhysicsOverride, apply_physics_override
from src.sim.episode.types import V12EpisodeResult
from src.sim.v12_robot_adapter import build_v12_robot

CONFIG_PATH = REPO_ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml"
FAKE_CODE_IDENTITY: dict[str, Any] = {
    "schema": "test",
    "files": {},
    "dirty": False,
    "git_commit": "test-commit",
}
_FRAMES = 5
_NOMINAL_DAMPING = np.asarray(
    [2.0, 2.0, 1.0, 0.5, 0.3, 0.2, 0.1], dtype=np.float64
)
_V2_JSON = "v12_episode.json"
_V2_NPZ = "v12_episode.npz"


def _load_json(path: Path) -> Any:
    """读取 JSON 文件。"""
    return json.loads(path.read_text(encoding="utf-8"))


def _dump_json(path: Path, payload: Any) -> None:
    """以稳定格式写回 JSON 文件。"""
    path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def _local_campaign(campaign_root: Path) -> schema.CampaignConfig:
    """把真实 campaign 配置重定向到临时根并使用测试代码身份。"""
    base = schema.load_campaign(CONFIG_PATH)
    return dataclasses.replace(
        base,
        code_identity=dict(FAKE_CODE_IDENTITY),
        paths={**base.paths, "root": str(campaign_root / "campaigns")},
    )


def _condition(
    campaign: schema.CampaignConfig, condition_id: str
) -> schema.PhysicalCondition:
    """按 ID 取 campaign 的物理条件。"""
    for candidate in campaign.physical_conditions:
        if candidate.condition_id == condition_id:
            return candidate
    raise AssertionError(f"campaign 缺少物理条件：{condition_id!r}")


def _synthesize_task(
    tasks_path: Path,
    *,
    condition: schema.PhysicalCondition | None = None,
    phase: str | None = None,
    argv: tuple[str, ...] | None = None,
) -> schema.TaskSpec:
    """从真实任务派生合成任务（可替换条件/阶段/argv，并重算 v2 身份）。"""
    base = schema.read_tasks(tasks_path)[0]
    selected = (
        schema.PhysicalCondition.from_dict(base.physics_condition)
        if condition is None
        else condition
    )
    selected_phase = base.phase if phase is None else phase
    base_argv = tuple(base.argv) if argv is None else tuple(argv)
    payload = {
        "mode": base.mode,
        "effective_config": base.effective_config,
        "task_overrides": base.task_overrides,
        "ball_initial_state": base.ball_initial_state,
        "physics_condition": selected.to_dict(),
        "evaluation_protocol": base.evaluation_protocol,
    }
    payload_sha256 = schema.task_payload_digest(payload)
    identity = schema.build_task_identity(
        code_identity_hash=base.code_identity_hash,
        physics_model_hash=base.physics_model_hash,
        mode=base.mode,
        candidate_id=base.candidate_id,
        case_id=base.case_id,
        physics_condition=selected,
        evaluation_protocol_hash=base.evaluation_protocol_hash,
        phase=selected_phase,
        campaign_id=base.campaign_id,
        payload_sha256=payload_sha256,
    )
    task_id = schema.compute_task_id(identity)
    final_argv = tuple(
        str(argument).replace(base.task_id, task_id) for argument in base_argv
    )
    return dataclasses.replace(
        base,
        task_id=task_id,
        identity=identity,
        argv=final_argv,
        phase=selected_phase,
        physics_condition_id=selected.condition_id,
        physics_condition=selected.to_dict(),
        task_payload_sha256=payload_sha256,
    )


def _resolve_config(task: schema.TaskSpec, attempt_dir: Path) -> Any:
    """按任务 argv 恢复解析后配置（与 producer 相同的解析入口）。"""
    worker._parse_argv(tuple(task.argv))
    namespace = worker._build_namespace(task, attempt_dir)
    return resolve_v12_config(namespace, list(worker._RESOLVE_EXPLICIT_KEYS))


def _artifact_entry(path: Path, attempt_dir: Path) -> dict[str, Any]:
    """构造与 producer 一致的 artifact 摘要条目。"""
    return {
        "path": path.relative_to(attempt_dir).as_posix(),
        "sha256": schema.sha256_file(path),
        "size": int(path.stat().st_size),
    }


def _arrays(config: Any, joint_count: int) -> dict[str, np.ndarray]:
    """构造与 v2 writer 口径一致的标准数组（有限、时间轴正确）。"""
    dt = float(config.dt)
    frames = _FRAMES
    return {
        "X": np.zeros((frames, 2 * joint_count), dtype=np.float64),
        "U": np.zeros((frames - 1, joint_count), dtype=np.float64),
        "ball_pos": np.zeros((frames, 3), dtype=np.float64),
        "ball_vel": np.zeros((frames, 3), dtype=np.float64),
        "racket_pos": np.zeros((frames, 3), dtype=np.float64),
        "time": np.arange(frames, dtype=np.float64) * dt,
    }


def _episode_result(
    config: Any,
    bundle: Any,
    arrays: dict[str, np.ndarray],
) -> V12EpisodeResult:
    """用静态合成数组构造 ``V12EpisodeResult``（不运行真实回合）。"""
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
        evaluation={"status": "ok", "failure_reason": None},
        physics_snapshot=None,
        evaluation_evidence=None,
    )


def _write_attempt(
    attempt_dir: Path,
    task: schema.TaskSpec,
    config: Any,
    bundle: Any,
    snapshot: dict[str, Any],
) -> None:
    """写出合成 attempt：物理快照/轨迹 + 真实 v2 writer 产物 + completion。"""
    arrays = _arrays(config, len(bundle.joint_names))
    result = _episode_result(config, bundle, arrays)
    snapshot_path = attempt_dir / tuning_replay._PHYSICS_NAME
    _dump_json(snapshot_path, snapshot)
    trajectory_path = attempt_dir / tuning_replay._TRAJECTORY_NAME
    np.savez_compressed(trajectory_path, **arrays)
    v2_entries = worker._write_v12_episode_artifacts(result, attempt_dir)
    artifacts: dict[str, Any] = {
        "physics_snapshot": _artifact_entry(snapshot_path, attempt_dir),
        "trajectory": _artifact_entry(trajectory_path, attempt_dir),
    }
    artifacts.update(v2_entries)
    completion = schema.AttemptResult(
        schema_version=schema.ATTEMPT_SCHEMA_VERSION,
        task_id=task.task_id,
        attempt_id=attempt_dir.name,
        status="ok",
        artifacts=artifacts,
        execution_metadata={
            "mode": task.mode,
            "candidate_id": task.candidate_id,
            "case_id": task.case_id,
            "physics_condition_id": task.physics_condition_id,
            "v2_artifacts": {"written": True},
        },
    )
    completion.save(attempt_dir / tuning_replay._COMPLETION_NAME)


def _build_attempt(
    root: Path,
    task: schema.TaskSpec,
    attempt_number: int = 1,
) -> SimpleNamespace:
    """在指定 campaign 根内构造一个完整合成 attempt 并返回其事实。"""
    attempt_dir = Path(task.attempt_dir(root, attempt_number))
    attempt_dir.mkdir(parents=True, exist_ok=True)
    config = _resolve_config(task, attempt_dir)
    bundle = build_v12_robot(config)
    override = PhysicsOverride.from_dict(dict(task.physics_condition))
    snapshot = apply_physics_override(bundle, override, nominal_restitution=0.75)
    _write_attempt(attempt_dir, task, config, bundle, snapshot)
    return SimpleNamespace(
        attempt_dir=attempt_dir,
        config=config,
        bundle=bundle,
        snapshot=snapshot,
    )


@pytest.fixture(scope="module")
def replay_case(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    """构造临时 campaign + 合成 v2 attempt，返回回放验收所需的只读事实。"""
    base = tmp_path_factory.mktemp("r5_replay")
    campaign = _local_campaign(base)
    materialized = cases.materialize_campaign(campaign, "P0")
    root = Path(materialized["root"])
    tasks_path = root / campaign.paths["tasks"] / "P0.jsonl"
    task = _synthesize_task(tasks_path, condition=_condition(campaign, "combined_hardest"))
    schema.write_tasks(tasks_path, [task])
    built = _build_attempt(root, task)
    return SimpleNamespace(
        root=root,
        campaign=campaign,
        task=task,
        attempt_dir=built.attempt_dir,
        config=built.config,
        snapshot=built.snapshot,
    )


def _copy_campaign(replay_case: SimpleNamespace, tmp_path: Path) -> Path:
    """把模块级临时 campaign 整体复制到测试独立目录（供篡改测试使用）。"""
    target = tmp_path / replay_case.root.name
    shutil.copytree(replay_case.root, target)
    return target


def _attempt_dir_in(root: Path, task: schema.TaskSpec) -> Path:
    """返回复制后 campaign 根内的 attempt 目录。"""
    return Path(task.attempt_dir(root, 1))


def _update_completion_artifact(
    attempt_dir: Path, name: str, relative: str
) -> None:
    """重算 completion 中某个 artifact 的摘要（模拟“摘要同步重算”篡改）。"""
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    completion["artifacts"][name] = _artifact_entry(
        attempt_dir / relative, attempt_dir
    )
    _dump_json(completion_path, completion)


def _strip_v2_new_protocol_signals(attempt_dir: Path) -> None:
    """把 attempt 内 v2 产物目录降级为旧格式（T5 显式 legacy 夹具）。

    删除提交清单与发布中断标记，并从 payload 移除新协议信号字段；语义校验
    用例（宽度/非有限/身份漂移）必须在真 legacy 目录上运行，否则会先被受控
    完整性校验拒绝，覆盖不到原本要测的诊断分支。
    """
    episode_dir = attempt_dir / "v12_episode"
    (episode_dir / artifacts.ARTIFACT_COMMIT_NAME).unlink(missing_ok=True)
    (episode_dir / artifacts.INCOMPLETE_MARKER_NAME).unlink(missing_ok=True)
    json_path = episode_dir / _V2_JSON
    payload = _load_json(json_path)
    payload.pop("artifact_commit_version", None)
    payload.pop("generation_id", None)
    _dump_json(json_path, payload)
    # payload 字节变化必须同步 completion 摘要，否则回放先报 completion 漂移
    _update_completion_artifact(
        attempt_dir, "v12_episode", f"v12_episode/{_V2_JSON}"
    )


def _rewrite_v2_npz(
    attempt_dir: Path, mutate: Any
) -> None:
    """改写 v2 NPZ 数组并同步更新 completion 摘要。"""
    _strip_v2_new_protocol_signals(attempt_dir)
    npz_path = attempt_dir / "v12_episode" / _V2_NPZ
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    pending = dict(arrays)
    mutate(pending)
    np.savez_compressed(npz_path, **pending)
    _update_completion_artifact(
        attempt_dir, "v12_episode_npz", f"v12_episode/{_V2_NPZ}"
    )


def _rewrite_v2_payload(attempt_dir: Path, mutate: Any) -> None:
    """改写 v2 payload（JSON）并同步更新 completion 摘要。"""
    _strip_v2_new_protocol_signals(attempt_dir)
    json_path = attempt_dir / "v12_episode" / _V2_JSON
    payload = _load_json(json_path)
    mutate(payload)
    _dump_json(json_path, payload)
    _update_completion_artifact(
        attempt_dir, "v12_episode", f"v12_episode/{_V2_JSON}"
    )


def _replace_artifact_with_copy(
    attempt_dir: Path, name: str, archive_name: str
) -> Path:
    """把 completion 中某 artifact 改指 attempt 内的副本（副本摘要同步重算）。"""
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    source = attempt_dir / str(completion["artifacts"][name]["path"])
    copy_path = attempt_dir / archive_name
    shutil.copy2(source, copy_path)
    completion["artifacts"][name] = _artifact_entry(copy_path, attempt_dir)
    _dump_json(completion_path, completion)
    return copy_path


def _spy_model_build(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """把模型构建入口替换成记录型哨兵，用于断言错误在构建之前阻断。"""
    calls: list[str] = []

    def _blocked(v2_dir: Path) -> Any:
        """记录调用；若真的走到模型构建则让测试立即失败。"""
        calls.append(str(v2_dir))
        raise AssertionError("路径绑定校验失败后不得构建模型")

    monkeypatch.setattr(tuning_replay, "_load_v2_artifacts", _blocked)
    return calls


def _write_custom_reports_campaign(
    replay_case: SimpleNamespace, tmp_path: Path, reports: str
) -> Path:
    """复制 campaign 并把 config.yaml 的 ``paths["reports"]`` 改成自定义目录。"""
    import yaml

    root = _copy_campaign(replay_case, tmp_path)
    campaign = schema.load_campaign(root / "config.yaml")
    updated = dataclasses.replace(
        campaign, paths={**campaign.paths, "reports": reports}
    )
    (root / "config.yaml").write_text(
        yaml.safe_dump(
            updated.to_dict(),
            allow_unicode=True,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return root


def _write_p1_task(
    root: Path, replay_case: SimpleNamespace
) -> schema.TaskSpec:
    """从已物化的 P0 任务派生 P1 合成任务并写入 P1 任务清单。"""
    tasks_dir = root / replay_case.campaign.paths["tasks"]
    task = _synthesize_task(tasks_dir / "P0.jsonl", phase="P1")
    schema.write_tasks(tasks_dir / "P1.jsonl", [task])
    return task


def _freeze_entries(campaign: schema.CampaignConfig) -> list[dict[str, Any]]:
    """按 campaign 模型路径收集真实模型依赖闭包（用于合成冻结记录）。"""
    from src.robot.model_assets.dependencies import collect_model_file_dependencies

    model_path = tuning_replay.REPO_ROOT / campaign.robot_model_path
    entries, missing = collect_model_file_dependencies(model_path)
    assert not missing
    return [dict(entry) for entry in entries]


def _planning_dof_indices(bundle: Any) -> list[int]:
    """按 joint_names 解析规划模型的 qvel 地址。"""
    import mujoco

    model = bundle.planning.model
    return [
        int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
        for name in bundle.joint_names
    ]


def test_attempt_replay_restores_saved_physics(replay_case: SimpleNamespace) -> None:
    """执行侧按保存绝对物理值恢复，规划侧保持标称，证据链字段一致。"""
    replay = tuning_replay.load_tuning_replay(replay_case.attempt_dir)
    summary = replay.summary
    assert replay.task.task_id == replay_case.task.task_id
    assert replay.campaign_root == replay_case.root.resolve()
    assert summary["physics_condition"] == "combined_hardest"
    assert summary["model_dependency_source"] == "v2_manifest"
    assert summary["planning_nominal"] is True
    assert summary["execution_derived_fields_verified"] is True
    assert summary["artifact_count"] == 5
    assert "v12_episode" in summary["artifact_names"]
    assert summary["applied_restitution"] == pytest.approx(0.85)
    assert summary["dt"] == pytest.approx(float(replay_case.config.dt))
    assert summary["v2_schema"] == "v12_episode_v2"
    assert summary["v2_frame_count"] == _FRAMES
    assert replay.dt == pytest.approx(float(replay_case.config.dt))
    assert replay.frame_count == _FRAMES
    assert replay.bundle.robot_id == replay_case.config.robot_id
    assert len(replay.bundle.joint_names) == len(_NOMINAL_DAMPING)
    assert replay.trajectory is not None
    assert replay.trajectory["X"].shape == (_FRAMES, 14)
    assert replay.trajectory["time"].shape == (_FRAMES,)
    saved_execution = replay_case.snapshot["execution"]
    saved_planning = replay_case.snapshot["planning"]
    indices = list(replay.bundle.active_dof_indices)
    assert len(indices) == len(replay.bundle.joint_names)
    execution_model = replay.bundle.execution.model
    np.testing.assert_array_equal(
        execution_model.dof_damping[indices],
        np.asarray(saved_execution["dof_damping"], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        execution_model.dof_armature[indices],
        np.asarray(saved_execution["dof_armature"], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        execution_model.dof_M0[indices],
        np.asarray(saved_execution["dof_M0"], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        execution_model.dof_invweight0[indices],
        np.asarray(saved_execution["dof_invweight0"], dtype=np.float64),
    )
    body_id = replay.bundle.geometry.racket_body_id
    assert execution_model.body_mass[body_id] == pytest.approx(
        saved_execution["racket_body_mass"]
    )
    np.testing.assert_array_equal(
        execution_model.body_inertia[body_id],
        np.asarray(saved_execution["racket_body_inertia"], dtype=np.float64),
    )
    assert execution_model.body_subtreemass[body_id] == pytest.approx(
        saved_execution["racket_body_subtreemass"]
    )
    np.testing.assert_array_equal(
        execution_model.body_invweight0[body_id],
        np.asarray(saved_execution["racket_body_invweight0"], dtype=np.float64),
    )
    planning_model = replay.bundle.planning.model
    planning_indices = _planning_dof_indices(replay.bundle)
    np.testing.assert_array_equal(
        planning_model.dof_damping[planning_indices],
        np.asarray(saved_planning["dof_damping"], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        planning_model.dof_armature[planning_indices],
        np.asarray(saved_planning["dof_armature"], dtype=np.float64),
    )
    np.testing.assert_array_equal(
        planning_model.dof_damping[planning_indices],
        _NOMINAL_DAMPING,
    )


def test_load_tuning_replay_bundle_returns_bundle(
    replay_case: SimpleNamespace,
) -> None:
    """``load_tuning_replay_bundle`` 返回恢复后的可回放 bundle。"""
    bundle = tuning_replay.load_tuning_replay_bundle(replay_case.attempt_dir)
    assert bundle.execution is not bundle.planning
    assert bundle.joint_names
    assert bundle.active_dof_indices


def test_replay_survives_original_input_move(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """原始 campaign 输入被移走后，仍能只凭 attempt v2 产物重建。"""
    root = _copy_campaign(replay_case, tmp_path)
    for name in ("candidates", "cases", "physics"):
        source = root / name
        assert source.is_dir()
        source.rename(root / f"{name}__moved")
    for name in ("protocol.json", "manifest.json"):
        source = root / name
        if source.exists():
            source.rename(root / f"{name}.moved")
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    for extra in (
        "input_validation.json",
        "evidence.json",
        "evidence.npz",
        "evaluation.json",
    ):
        path = attempt_dir / extra
        if path.exists():
            path.unlink()
    replay = tuning_replay.load_tuning_replay(attempt_dir)
    assert replay.summary["physics_condition"] == "combined_hardest"
    assert replay.task.task_id == replay_case.task.task_id
    assert replay.frame_count == _FRAMES


def test_replay_survives_missing_runtime_and_model_tree(
    replay_case: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """原 runtime/model/mesh 文件被移除后，v2 快照仍可独立重建。"""
    inputs = tmp_path / "inputs"
    (inputs / "configs" / "robots").mkdir(parents=True)
    (inputs / "src" / "robot").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "configs" / "robots" / "r1d_right.yaml",
        inputs / "configs" / "robots" / "r1d_right.yaml",
    )
    shutil.copy2(
        REPO_ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml",
        inputs / "configs" / "robots" / "r1d_v12_runtime_right.yaml",
    )
    (inputs / "configs" / "rackets").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "configs" / "rackets" / "blade100_v9_reference.yaml",
        inputs / "configs" / "rackets" / "blade100_v9_reference.yaml",
    )
    shutil.copy2(
        REPO_ROOT / "src" / "robot" / "r1d_model_right.xml",
        inputs / "src" / "robot" / "r1d_model_right.xml",
    )
    shutil.copytree(
        REPO_ROOT / "assets" / "unitree_r1d" / "meshes",
        inputs / "assets" / "unitree_r1d" / "meshes",
    )

    root = _copy_campaign(replay_case, tmp_path)
    tasks_path = root / replay_case.campaign.paths["tasks"] / "P0.jsonl"
    profile = (inputs / "configs" / "robots" / "r1d_right.yaml").as_posix()
    runtime = (
        inputs / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
    ).as_posix()
    racket = (
        inputs / "configs" / "rackets" / "blade100_v9_reference.yaml"
    ).as_posix()
    base = schema.read_tasks(tasks_path)[0]
    rewritten: list[str] = []
    index = 0
    while index < len(base.argv):
        item = str(base.argv[index])
        if item == "--robot-config":
            rewritten.extend([item, profile])
            index += 2
            continue
        if item == "--runtime-config":
            rewritten.extend([item, runtime])
            index += 2
            continue
        if item == "--racket-config":
            rewritten.extend([item, racket])
            index += 2
            continue
        rewritten.append(item)
        index += 1
    task = _synthesize_task(
        tasks_path,
        condition=_condition(replay_case.campaign, "combined_hardest"),
        argv=tuple(rewritten),
    )
    schema.write_tasks(tasks_path, [task])

    # 临时机器人描述不在仓库注册表中：登记为右臂（runtime/racket 指向临时输入，
    # 任务覆盖仍用仓库既有 r1d_v12.yaml），让解析器按正式 R1D 路径解析。
    from src.sim.configuration import selection as selection_module

    registry_entry = selection_module.R1DConfigRegistry(
        side="right",
        runtime_path=Path(runtime),
        task_path=(REPO_ROOT / "configs" / "r1d_v12.yaml").resolve(),
        racket_path=Path(racket),
    )
    monkeypatch.setattr(
        selection_module,
        "R1D_V12_REGISTRY",
        {
            **selection_module.R1D_V12_REGISTRY,
            Path(profile).resolve(): registry_entry,
        },
    )
    built = _build_attempt(root, task)

    # 移除原输入闭包（profile/runtime/racket/model/mesh 全部不可用）。
    shutil.rmtree(inputs)
    replay = tuning_replay.load_tuning_replay(built.attempt_dir)
    assert replay.task.task_id == task.task_id
    assert replay.summary["physics_condition"] == "combined_hardest"
    assert replay.bundle.joint_names
    assert replay.frame_count == _FRAMES


def test_replay_allows_missing_trajectory(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """不可达回合可能没有轨迹产物：只依赖 v2 产物也能重建。"""
    copied_root = tmp_path / "without-trajectory"
    shutil.copytree(replay_case.root, copied_root)
    relative = replay_case.attempt_dir.relative_to(replay_case.root)
    attempt_dir = copied_root / relative
    completion = schema.AttemptResult.load(attempt_dir / "completion.json")
    artifacts = dict(completion.artifacts)
    trajectory_entry = artifacts.pop("trajectory")
    (attempt_dir / trajectory_entry["path"]).unlink()
    patched = schema.AttemptResult.from_dict(
        {**completion.to_dict(), "artifacts": artifacts}
    )
    patched.save(attempt_dir / "completion.json")

    replay = tuning_replay.load_tuning_replay(attempt_dir)
    assert replay.trajectory is None
    assert replay.frame_count is None
    assert replay.summary["v2_frame_count"] == _FRAMES
    assert replay.summary["artifact_count"] == 4


def test_replay_rejects_tampered_artifact_digest(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """artifact 字节被改动导致摘要不一致时拒绝回放。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    snapshot_path = attempt_dir / tuning_replay._PHYSICS_NAME
    snapshot_path.write_text(
        snapshot_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    with pytest.raises(tuning_replay.TuningReplayError, match="摘要不一致"):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_tampered_snapshot_self_digest(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """artifact 摘要被同步重算后，快照内部的段自摘要仍需通过校验。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    snapshot_path = attempt_dir / tuning_replay._PHYSICS_NAME
    snapshot = _load_json(snapshot_path)
    snapshot["execution"]["dof_damping"][0] = (
        float(snapshot["execution"]["dof_damping"][0]) + 0.25
    )
    _dump_json(snapshot_path, snapshot)
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    completion["artifacts"]["physics_snapshot"] = _artifact_entry(
        snapshot_path, attempt_dir
    )
    _dump_json(completion_path, completion)
    with pytest.raises(tuning_replay.TuningReplayError, match="段摘要自校验失败"):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_json_artifact_path_substitution(
    replay_case: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completion 指向 JSON 副本、固定目录 JSON 被换内容：拒绝且不构建模型。"""
    calls = _spy_model_build(monkeypatch)
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    archived = _replace_artifact_with_copy(
        attempt_dir, "v12_episode", "archived-v12_episode.json"
    )
    fixed_json = attempt_dir / "v12_episode" / _V2_JSON
    payload = _load_json(fixed_json)
    payload["note"] = "固定目录 JSON 已被替换（副本才是 completion 校验对象）"
    _dump_json(fixed_json, payload)
    entry = _load_json(attempt_dir / tuning_replay._COMPLETION_NAME)["artifacts"][
        "v12_episode"
    ]
    assert schema.sha256_file(archived) == entry["sha256"]
    assert schema.sha256_file(fixed_json) != entry["sha256"]
    with pytest.raises(tuning_replay.TuningReplayError, match="消费路径绑定失败"):
        tuning_replay.load_tuning_replay(attempt_dir)
    assert calls == []


def test_replay_rejects_npz_artifact_path_substitution(
    replay_case: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completion 指向原 NPZ 副本、固定目录 NPZ 改成 6 帧：拒绝（主审反例）。"""
    calls = _spy_model_build(monkeypatch)
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    archived = _replace_artifact_with_copy(
        attempt_dir, "v12_episode_npz", "archived-original.npz"
    )
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    # 省略可选 trajectory 条目，避免 5 帧轨迹与 6 帧 v2 的额外交叉校验干扰本反例。
    completion["artifacts"].pop("trajectory")
    _dump_json(completion_path, completion)
    fixed_npz = attempt_dir / "v12_episode" / _V2_NPZ
    with np.load(fixed_npz, allow_pickle=False) as stored:
        arrays = {key: np.asarray(stored[key]) for key in stored.files}
    for key in ("X", "U", "ball_pos", "ball_vel", "racket_pos"):
        arrays[key] = np.concatenate([arrays[key], arrays[key][-1:]], axis=0)
    arrays["time"] = np.arange(_FRAMES + 1, dtype=np.float64) * float(
        replay_case.config.dt
    )
    np.savez_compressed(fixed_npz, **arrays)
    entry = _load_json(completion_path)["artifacts"]["v12_episode_npz"]
    assert schema.sha256_file(archived) == entry["sha256"]
    assert schema.sha256_file(fixed_npz) != entry["sha256"]
    assert int(arrays["X"].shape[0]) == _FRAMES + 1
    with pytest.raises(tuning_replay.TuningReplayError, match="消费路径绑定失败"):
        tuning_replay.load_tuning_replay(attempt_dir)
    assert calls == []


def test_replay_rejects_snapshot_artifact_path_substitution(
    replay_case: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completion 指向 snapshot manifest 副本、固定目录 manifest 被换：拒绝。"""
    calls = _spy_model_build(monkeypatch)
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    archived = _replace_artifact_with_copy(
        attempt_dir,
        "v12_episode_snapshot",
        "archived-snapshot-manifest.json",
    )
    fixed_manifest = attempt_dir / "v12_episode" / "snapshot" / "manifest.json"
    manifest = _load_json(fixed_manifest)
    # 加一个 snapshot 读取路径不校验的键：只改变固定目录被消费文件的内容。
    manifest["replay_binding_probe"] = "固定目录 manifest 已被替换"
    _dump_json(fixed_manifest, manifest)
    entry = _load_json(attempt_dir / tuning_replay._COMPLETION_NAME)["artifacts"][
        "v12_episode_snapshot"
    ]
    assert schema.sha256_file(archived) == entry["sha256"]
    assert schema.sha256_file(fixed_manifest) != entry["sha256"]
    with pytest.raises(tuning_replay.TuningReplayError, match="消费路径绑定失败"):
        tuning_replay.load_tuning_replay(attempt_dir)
    assert calls == []


def test_replay_rejects_completion_task_id_mismatch(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """completion.task_id 与 attempt 目录 task_id 段不一致时拒绝。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    completion["task_id"] = "task-0000000000000000"
    _dump_json(completion_path, completion)
    with pytest.raises(tuning_replay.TuningReplayError, match="task_id"):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_completion_metadata_mismatch(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """completion.execution_metadata 与任务身份不一致时拒绝。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    completion["execution_metadata"]["mode"] = "position"
    _dump_json(completion_path, completion)
    with pytest.raises(
        tuning_replay.TuningReplayError, match="execution_metadata.mode"
    ):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_requires_physics_snapshot_artifact(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """缺少 physics_snapshot artifact 时拒绝回放（无可恢复执行侧参数）。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    del completion["artifacts"]["physics_snapshot"]
    _dump_json(completion_path, completion)
    with pytest.raises(tuning_replay.TuningReplayError, match="physics_snapshot"):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_missing_task_spec(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """campaign 任务清单缺失导致任务无法唯一定位时拒绝。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    tasks_path = root / replay_case.campaign.paths["tasks"] / "P0.jsonl"
    tasks_path.unlink()
    with pytest.raises(tuning_replay.TuningReplayError, match="找不到 task_id"):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_legacy_attempt_without_v2(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """旧 attempt 无 v2 产物时显式拒绝，不回退读取原输入。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    shutil.rmtree(attempt_dir / "v12_episode")
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    for name in ("v12_episode", "v12_episode_npz", "v12_episode_snapshot"):
        del completion["artifacts"][name]
    _dump_json(completion_path, completion)
    with pytest.raises(
        tuning_replay.TuningReplayError, match="未保存 v2|缺少 v12_episode"
    ):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_reports_explicit_v2_skip_reason(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """producer 因内容不可物化显式跳过 v2 时，回放给出可诊断原因。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    shutil.rmtree(attempt_dir / "v12_episode")
    completion_path = attempt_dir / tuning_replay._COMPLETION_NAME
    completion = _load_json(completion_path)
    for name in ("v12_episode", "v12_episode_npz", "v12_episode_snapshot"):
        del completion["artifacts"][name]
    completion["status"] = "failed"
    completion["execution_metadata"]["v2_artifacts"] = {
        "written": False,
        "reason": "NonFiniteArtifactContentError: U 含非有限值（NaN/Inf），拒绝写入产物",
    }
    _dump_json(completion_path, completion)
    with pytest.raises(
        tuning_replay.TuningReplayError,
        match="显式跳过 v2 写入.*非有限值",
    ):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_wrong_state_width(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """7 关节 bundle 必须拒绝 ``X=(N, 8)`` 等错误宽度（SP02 缺口）。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)

    def _narrow(arrays: dict[str, np.ndarray]) -> None:
        """把状态宽度改成 8 列（模拟旧证据/错误布局）。"""
        arrays["X"] = np.zeros((_FRAMES, 8), dtype=np.float64)

    _rewrite_v2_npz(attempt_dir, _narrow)
    with pytest.raises(
        tuning_replay.TuningReplayError, match="宽度|关节宽度|不一致"
    ):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_non_finite_v2_array(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """v2 数组含 NaN/Inf 时拒绝从坏证据重建。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)

    def _poison(arrays: dict[str, np.ndarray]) -> None:
        """注入非有限控制值。"""
        arrays["U"][0, 0] = np.nan

    _rewrite_v2_npz(attempt_dir, _poison)
    with pytest.raises(tuning_replay.TuningReplayError, match="非有限"):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_tampered_v2_identity(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """v2 payload 身份（mode/config）被篡改时拒绝。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)

    def _tamper_mode(payload: dict[str, Any]) -> None:
        """把保存 mode 改成 position（任务为 torque）。"""
        payload["mode"] = "position"

    _rewrite_v2_payload(attempt_dir, _tamper_mode)
    with pytest.raises(tuning_replay.TuningReplayError, match="mode"):
        tuning_replay.load_tuning_replay(attempt_dir)

    def _tamper_config(payload: dict[str, Any]) -> None:
        """恢复 mode 后把保存配置的 actuator_mode 改掉（配置身份漂移）。"""
        payload["mode"] = "torque"
        payload["config"]["actuator_mode"] = "position"

    _rewrite_v2_payload(attempt_dir, _tamper_config)
    with pytest.raises(
        tuning_replay.TuningReplayError, match="actuator_mode"
    ):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_rejects_tampered_v2_with_new_protocol_signals(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """保留新协议信号时，篡改 v2 NPZ 被受控完整性校验拒绝（不降级 legacy）。"""
    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    npz_path = attempt_dir / "v12_episode" / _V2_NPZ
    with np.load(npz_path, allow_pickle=False) as data:
        arrays = {key: np.asarray(data[key]) for key in data.files}
    arrays["X"] = np.zeros((_FRAMES, 8), dtype=np.float64)
    np.savez_compressed(npz_path, **arrays)
    _update_completion_artifact(
        attempt_dir, "v12_episode_npz", f"v12_episode/{_V2_NPZ}"
    )

    # 未删除提交清单：读取端先校验受控文件字节，必须先于数组语义拒绝
    with pytest.raises(
        tuning_replay.TuningReplayError,
        match="受控文件|摘要|大小|清单|完整性",
    ):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_uses_freeze_model_dependency_closure(
    replay_case: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实合法冻结：按冻结闭包校验，并拒绝与冻结记录不一致的摘要漂移。"""
    from scripts.exp import r1d_tuning_gates as gates

    root = _copy_campaign(replay_case, tmp_path)
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    campaign = schema.load_campaign(root / "config.yaml")
    freeze_path = write_real_freeze(campaign, monkeypatch, root=root)
    assert json.loads(freeze_path.read_text(encoding="utf-8"))["schema"] == (
        gates.FREEZE_SCHEMA
    )
    gates.validate_freeze(
        freeze_path,
        campaign_id=campaign.campaign_id,
        campaign=campaign,
        campaign_root=root,
        repo_root=tuning_replay.REPO_ROOT,
        verify_current=True,
    )
    entries = _freeze_entries(replay_case.campaign)
    replay = tuning_replay.load_tuning_replay(attempt_dir)
    assert replay.model_dependency_source == "freeze"
    assert replay.summary["model_dependency_count"] == len(entries)

    # 文档层面仍自洽、但冻结闭包摘要被篡改：real loader 仍可读，回放逐条比对拒绝。
    _tamper_real_freeze_closure(freeze_path)
    gates.load_freeze_manifests(freeze_path, campaign_root=root)
    with pytest.raises(tuning_replay.TuningReplayError, match="摘要漂移"):
        tuning_replay.load_tuning_replay(attempt_dir)


def test_replay_uses_custom_reports_dir_freeze(
    replay_case: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ST01：真实冻结记录按 campaign 配置的 ``paths["reports"]`` 定位。"""
    root = _write_custom_reports_campaign(replay_case, tmp_path, "custom_reports")
    attempt_dir = _attempt_dir_in(root, replay_case.task)
    campaign = schema.load_campaign(root / "config.yaml")
    freeze_path = write_real_freeze(campaign, monkeypatch, root=root)
    assert freeze_path == (root / "custom_reports" / "freeze.json")
    # 默认 reports 目录下没有 freeze.json：若实现写死 reports/freeze.json，
    # P0 会静默回退 v2_manifest（source 不再是 freeze）。
    assert not (root / "reports" / "freeze.json").exists()
    entries = _freeze_entries(replay_case.campaign)
    replay = tuning_replay.load_tuning_replay(attempt_dir)
    assert replay.model_dependency_source == "freeze"
    assert replay.summary["model_dependency_count"] == len(entries)


def test_replay_p1_uses_custom_reports_dir_freeze(
    replay_case: SimpleNamespace,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ST01：P1+ 合法冻结记录不被忽略，且路径来自自定义 reports 目录。"""
    root = _write_custom_reports_campaign(replay_case, tmp_path, "custom_reports")
    task = _write_p1_task(root, replay_case)
    built = _build_attempt(root, task)
    campaign = schema.load_campaign(root / "config.yaml")
    freeze_path = write_real_freeze(campaign, monkeypatch, root=root)
    assert freeze_path == (root / "custom_reports" / "freeze.json")
    assert not (root / "reports" / "freeze.json").exists()
    replay = tuning_replay.load_tuning_replay(built.attempt_dir)
    assert replay.model_dependency_source == "freeze"
    assert replay.task.phase == "P1"


def test_replay_p1_missing_freeze_reports_configured_path(
    replay_case: SimpleNamespace, tmp_path: Path
) -> None:
    """ST01：P1+ 缺冻结记录时报出配置路径（而非写死 reports/freeze.json）。"""
    root = _write_custom_reports_campaign(replay_case, tmp_path, "custom_reports")
    task = _write_p1_task(root, replay_case)
    built = _build_attempt(root, task)
    with pytest.raises(
        tuning_replay.TuningReplayError,
        match="custom_reports/freeze.json",
    ):
        tuning_replay.load_tuning_replay(built.attempt_dir)


def test_replay_cli_prints_summary(
    replay_case: SimpleNamespace, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI 入口成功时打印摘要并返回 0。"""
    return_code = tuning_replay.main(["--attempt-dir", str(replay_case.attempt_dir)])
    assert return_code == 0
    captured = capsys.readouterr()
    assert replay_case.task.task_id in captured.out
    assert "physics_condition: combined_hardest" in captured.out
    assert "planning_nominal: True" in captured.out


def test_tuning_replay_import_does_not_load_mujoco() -> None:
    """import 期不得加载 MuJoCo/启动仿真（轻量子进程验证）。"""
    code = (
        "import sys; import scripts.exp.tuning_replay; "
        "assert 'mujoco' not in sys.modules, sorted(sys.modules); print('ok')"
    )
    environment = {
        **os.environ,
        "PYTHONPATH": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
    }
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert "ok" in completed.stdout
