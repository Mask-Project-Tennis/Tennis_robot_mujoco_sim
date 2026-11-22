"""T0 任务身份 v2 测试（S1）：科学载荷绑定、v1 只读与执行门禁。

覆盖 ``r1d_tuning_task_v2`` 的验收要点：

1. 改科学载荷（effective_config/覆盖/球初态/物理条件/协议/mode）→ 载荷
   摘要与 task_id 都变化；
2. 改输出路径/worker 数/campaign 根/argv/output_template 等非科学字段 →
   task_id 与载荷摘要不变；
3. 磁盘读回后改球初态并保留旧 task_id → 读取与 ``from_dict`` 均拒绝；
4. 顶层 campaign_id/phase 与 identity 不符、P1 任务重标 P0、只改嵌套
   identity 并重算 task_id → 拒绝（ID 校验不能只 hash 嵌套 identity）；
5. evaluation_protocol_hash 与协议实际摘要不符 → 拒绝；
6. v1 任务可读但不可执行，v2 可执行；
7. 改输出路径不改变 ``task_payload_sha256``，且输出路径不入 identity；
8. save/load roundtrip 后 task_id、载荷摘要与规范 JSON 字节不变。
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp.r1d_tuning_cases import build_tasks
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    TASK_SCHEMA_VERSION_V2,
    PhysicalCondition,
    TaskSpec,
    assert_task_executable,
    build_task_identity,
    compute_task_id,
    load_campaign,
    read_tasks,
    task_payload_digest,
    write_tasks,
)
from src.sim.episode.evaluation_protocol import EvaluationProtocol

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"


@pytest.fixture(scope="module")
def campaign():
    """加载冻结 campaign 配置。"""
    return load_campaign(CONFIG_PATH)


@pytest.fixture(scope="module")
def tasks(campaign):
    """P0 的 100 个 v2 任务（两模式各 50）。"""
    return build_tasks(campaign, "P0")


@pytest.fixture(scope="module")
def task(tasks):
    """第一个 P0 v2 任务。"""
    return tasks[0]


@pytest.fixture(scope="module")
def p1_task(campaign):
    """真实 P1 任务（用于 P1 重标 P0 的拒绝用例）。"""
    return build_tasks(campaign, "P1")[0]


def _replace_science(task: TaskSpec, **changes: Any) -> TaskSpec:
    """按 v2 生成顺序重建任务：科学载荷 → 摘要 → identity → task_id。

    只允许修改科学载荷/phase/campaign_id；argv 不参与摘要。返回值本身
    必须通过 v2 校验（用于证明“一致的重新标注”会得到新 task_id）。
    """
    payload = copy.deepcopy(task.science_payload())
    for field_name in (
        "mode",
        "effective_config",
        "task_overrides",
        "ball_initial_state",
        "physics_condition",
        "evaluation_protocol",
    ):
        if field_name in changes:
            payload[field_name] = copy.deepcopy(changes[field_name])
    phase = changes.get("phase", task.phase)
    campaign_id = changes.get("campaign_id", task.campaign_id)
    condition = PhysicalCondition.from_dict(payload["physics_condition"])
    protocol = EvaluationProtocol.from_dict(payload["evaluation_protocol"])
    payload_sha256 = task_payload_digest(payload)
    identity = build_task_identity(
        code_identity_hash=task.code_identity_hash,
        physics_model_hash=task.physics_model_hash,
        mode=payload["mode"],
        candidate_id=task.candidate_id,
        case_id=task.case_id,
        physics_condition=condition,
        evaluation_protocol_hash=protocol.hash,
        phase=phase,
        campaign_id=campaign_id,
        payload_sha256=payload_sha256,
    )
    return dataclasses.replace(
        task,
        schema_version=TASK_SCHEMA_VERSION_V2,
        task_id=compute_task_id(identity),
        campaign_id=campaign_id,
        phase=phase,
        mode=payload["mode"],
        physics_condition_id=condition.condition_id,
        evaluation_protocol_hash=protocol.hash,
        identity=identity,
        task_overrides=payload["task_overrides"],
        effective_config=payload["effective_config"],
        ball_initial_state=payload["ball_initial_state"],
        physics_condition=payload["physics_condition"],
        evaluation_protocol=payload["evaluation_protocol"],
        task_payload_sha256=payload_sha256,
    )


def _make_v1_task() -> TaskSpec:
    """构造合法的 v1 旧任务（模拟历史 JSONL 中的任务）。"""
    condition = PhysicalCondition(
        condition_id="nominal",
        damping_scale=1.0,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
        notes="标称",
    )
    identity = build_task_identity(
        code_identity_hash="c" * 64,
        physics_model_hash="p" * 64,
        mode="torque",
        candidate_id="torque-" + "0" * 16,
        case_id="case-" + "0" * 16,
        physics_condition=condition,
        evaluation_protocol_hash="e" * 64,
    )
    return TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(identity),
        campaign_id="legacy-campaign",
        phase="P0",
        mode="torque",
        candidate_id="torque-" + "0" * 16,
        case_id="case-" + "0" * 16,
        physics_condition_id="nominal",
        evaluation_protocol_hash="e" * 64,
        code_identity_hash="c" * 64,
        physics_model_hash="p" * 64,
        identity=identity,
        argv=(),
        task_overrides={},
        effective_config={},
        ball_initial_state={},
        physics_condition={},
        evaluation_protocol={},
        inputs={},
    )


# ---------------------------------------------------------------------------
# 1) 科学载荷变化必须改变摘要与 task_id
# ---------------------------------------------------------------------------


def _mutate_effective_config(task: TaskSpec) -> dict[str, Any]:
    """改一个有效配置字段（总时域）。"""
    payload = copy.deepcopy(task.effective_config)
    payload["mpc"]["total_horizon"] = payload["mpc"]["total_horizon"] + 1
    return payload


def _mutate_task_overrides(task: TaskSpec) -> dict[str, Any]:
    """改一个任务覆盖字段。"""
    payload = copy.deepcopy(task.task_overrides)
    payload["mpc.total_horizon"] = int(payload["mpc.total_horizon"]) + 1
    return payload


def _ball_initial_state_lists(task: TaskSpec) -> dict[str, Any]:
    """把球初态三元组转成可改写的 list（模拟 JSON 读回后的形态）。"""
    return {
        key: [float(component) for component in value]
        for key, value in task.ball_initial_state.items()
    }


def _mutate_ball_initial_state(task: TaskSpec) -> dict[str, Any]:
    """改球初态位置第一个分量。"""
    payload = _ball_initial_state_lists(task)
    payload["p0"][0] = payload["p0"][0] + 0.01
    return payload


def _mutate_physics_condition(task: TaskSpec) -> dict[str, Any]:
    """换一个 P3 物理失配条件。"""
    condition = PhysicalCondition(
        condition_id="damping_x0p8",
        damping_scale=0.8,
        armature_scale=1.0,
        racket_mass_scale=1.0,
        restitution=None,
        notes="阻尼 ×0.8（S1 测试）",
    )
    return condition.to_dict()


def _mutate_evaluation_protocol(task: TaskSpec) -> dict[str, Any]:
    """改评价协议总步数。"""
    protocol = EvaluationProtocol.from_dict(task.evaluation_protocol)
    return dataclasses.replace(protocol, total_steps=501).to_dict()


@pytest.mark.parametrize(
    ("mutator", "kind"),
    [
        (_mutate_effective_config, "effective_config"),
        (_mutate_task_overrides, "task_overrides"),
        (_mutate_ball_initial_state, "ball_initial_state"),
        (_mutate_physics_condition, "physics_condition"),
        (_mutate_evaluation_protocol, "evaluation_protocol"),
    ],
)
def test_science_payload_change_changes_digest_and_task_id(
    task: TaskSpec, mutator, kind: str
) -> None:
    """改任一科学字段：载荷摘要变、重建后的 task_id 变。"""
    old_digest = task_payload_digest(task.science_payload())
    new_digest = task_payload_digest(
        _replace_science(task, **{kind: mutator(task)}).science_payload()
    )
    assert new_digest != old_digest
    rebuilt = _replace_science(task, **{kind: mutator(task)})
    assert rebuilt.is_executable
    assert rebuilt.task_payload_sha256 == new_digest
    assert rebuilt.task_id != task.task_id


def test_mode_change_changes_digest_and_task_id(task: TaskSpec) -> None:
    """改 mode（torque→position）：载荷摘要与 task_id 都变。"""
    rebuilt = _replace_science(task, mode="position")
    assert rebuilt.mode == "position"
    assert rebuilt.identity["mode"] == "position"
    assert rebuilt.task_payload_sha256 != task.task_payload_sha256
    assert rebuilt.task_id != task.task_id


# ---------------------------------------------------------------------------
# 2)/7) 非科学字段不进入身份与摘要
# ---------------------------------------------------------------------------


def test_output_path_and_argv_do_not_change_identity(
    task: TaskSpec, tmp_path: Path
) -> None:
    """改 --output/argv/output_template：task_id 与科学摘要不变。"""
    argv = list(task.argv)
    output_index = argv.index("--output")
    argv[output_index + 1] = str(tmp_path / "{task_id}" / "attempt-{attempt:04d}")
    changed = dataclasses.replace(
        task,
        argv=tuple(argv),
        output_template=str(tmp_path / "{task_id}" / "attempt-{attempt:04d}"),
    )
    assert changed.task_id == task.task_id
    assert changed.task_payload_sha256 == task.task_payload_sha256
    assert changed.science_payload() == task.science_payload()
    assert task_payload_digest(changed.science_payload()) == task_payload_digest(
        task.science_payload()
    )
    # 输出路径、worker、机器名、时间都不允许出现在 identity 键中。
    for name in ("argv", "output_template", "workers", "machine", "started_utc"):
        assert name not in changed.identity


def test_campaign_root_and_workers_do_not_change_task_identity(
    campaign, tasks
) -> None:
    """改 campaign 输出根与 worker 数：重新生成的 task_id 完全一致。"""
    altered = dataclasses.replace(
        campaign,
        paths={**campaign.paths, "root": "experiment_data/_s1_identity_other_root"},
        workers_default=campaign.workers_default + 7,
    )
    regenerated = build_tasks(altered, "P0")
    assert [item.task_id for item in regenerated] == [
        item.task_id for item in tasks
    ]
    assert [item.task_payload_sha256 for item in regenerated] == [
        item.task_payload_sha256 for item in tasks
    ]


def test_payload_digest_rejects_non_science_fields(task: TaskSpec) -> None:
    """把输出路径/argv 塞进科学载荷必须被拒绝。"""
    payload = task.science_payload()
    payload["argv"] = list(task.argv)
    payload["output_template"] = "raw/{task_id}/attempt-{attempt:04d}"
    with pytest.raises(ValueError, match="非科学字段"):
        task_payload_digest(payload)


def test_payload_digest_rejects_nan_and_inf(task: TaskSpec) -> None:
    """科学载荷含 NaN/Inf 必须被拒绝（不得静默哈希）。"""
    payload = task.science_payload()
    payload["ball_initial_state"] = _ball_initial_state_lists(task)
    payload["ball_initial_state"]["p0"][0] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        task_payload_digest(payload)
    payload = task.science_payload()
    payload["ball_initial_state"] = _ball_initial_state_lists(task)
    payload["ball_initial_state"]["v0"][2] = float("inf")
    with pytest.raises(ValueError, match="NaN/Inf"):
        task_payload_digest(payload)


# ---------------------------------------------------------------------------
# 3) 读回后改科学载荷但保留旧 task_id → 拒绝
# ---------------------------------------------------------------------------


def test_modified_ball_state_with_old_task_id_rejected(
    task: TaskSpec, tmp_path: Path
) -> None:
    """磁盘 JSONL 改球初态保留旧 task_id：from_dict 与 read_tasks 都拒绝。"""
    path = tmp_path / "tasks.jsonl"
    write_tasks(path, [task])
    payload = json.loads(path.read_text(encoding="utf-8").splitlines()[0])
    payload["ball_initial_state"]["p0"][0] = float(payload["ball_initial_state"]["p0"][0]) + 0.05
    assert payload["task_id"] == task.task_id
    assert payload["identity"]["payload_sha256"] == task.task_payload_sha256
    with pytest.raises(ValueError, match="科学载荷摘要不一致"):
        TaskSpec.from_dict(payload)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="科学载荷摘要不一致"):
        read_tasks(path)


def _mutate_payload_keeping_old_id(
    payload: dict[str, Any], kind: str
) -> dict[str, Any]:
    """在磁盘 JSON 上改一个科学字段，但保留旧 task_id/identity/摘要。"""
    mutated = copy.deepcopy(payload)
    if kind == "effective_config":
        mutated["effective_config"]["mpc"]["total_horizon"] += 1
    elif kind == "task_overrides":
        mutated["task_overrides"]["mpc.total_horizon"] += 1
    elif kind == "ball_initial_state":
        mutated["ball_initial_state"]["p0"][0] += 0.05
    elif kind == "evaluation_protocol":
        mutated["evaluation_protocol"]["total_steps"] = 501
    elif kind == "physics_condition":
        mutated["physics_condition"]["damping_scale"] = 0.9
    elif kind == "mode":
        mutated["mode"] = "position"
    else:  # pragma: no cover - 防御测试自身的参数拼写错误
        raise AssertionError(f"未知变异类型：{kind}")
    return mutated


@pytest.mark.parametrize(
    ("kind", "match"),
    [
        ("effective_config", "科学载荷摘要不一致"),
        ("task_overrides", "科学载荷摘要不一致"),
        ("ball_initial_state", "科学载荷摘要不一致"),
        ("evaluation_protocol", "evaluation_protocol_hash 与 evaluation_protocol 实际"),
        ("physics_condition", "physics_condition"),
        ("mode", "顶层 mode 与 identity 不一致"),
    ],
)
def test_science_change_with_old_task_id_rejected(
    task: TaskSpec, kind: str, match: str
) -> None:
    """复用旧 task_id 改任一科学字段（含配置/覆盖/协议/条件/mode）必须拒绝。"""
    payload = task.to_dict()
    mutated = _mutate_payload_keeping_old_id(payload, kind)
    assert mutated["task_id"] == task.task_id
    assert mutated["identity"] == task.identity
    assert mutated["task_payload_sha256"] == task.task_payload_sha256
    with pytest.raises(ValueError, match=match):
        TaskSpec.from_dict(mutated)


# ---------------------------------------------------------------------------
# 4) 顶层/identity 不一致、P1 重标 P0、只改嵌套 identity → 拒绝
# ---------------------------------------------------------------------------


def test_identity_only_mutation_with_recomputed_task_id_rejected(
    task: TaskSpec,
) -> None:
    """只改嵌套 identity 并重算 task_id（hash 自洽）仍必须拒绝。"""
    payload = copy.deepcopy(task.to_dict())
    payload["identity"]["campaign_id"] = "other-campaign"
    payload["identity"]["payload_sha256"] = task_payload_digest(
        task.science_payload()
    )
    payload["task_id"] = compute_task_id(payload["identity"])
    assert payload["task_id"] != task.task_id
    with pytest.raises(ValueError, match="顶层 campaign_id 与 identity 不一致"):
        TaskSpec.from_dict(payload)


def test_unbound_identity_field_rejected(task: TaskSpec) -> None:
    """identity 注入未绑定顶层字段（workers）并重算 task_id 必须拒绝。"""
    payload = copy.deepcopy(task.to_dict())
    payload["identity"]["workers"] = 8
    payload["task_id"] = compute_task_id(payload["identity"])
    with pytest.raises(ValueError, match="identity 字段与规范不一致"):
        TaskSpec.from_dict(payload)


def test_top_level_campaign_and_phase_mismatch_rejected(task: TaskSpec) -> None:
    """顶层 campaign_id/phase 与 identity 不符：即使 task_id 未变也必须拒绝。"""
    payload = copy.deepcopy(task.to_dict())
    payload["campaign_id"] = "other-campaign"
    with pytest.raises(ValueError, match="顶层 campaign_id 与 identity 不一致"):
        TaskSpec.from_dict(payload)
    payload = copy.deepcopy(task.to_dict())
    payload["phase"] = "P1"
    with pytest.raises(ValueError, match="顶层 phase 与 identity 不一致"):
        TaskSpec.from_dict(payload)


def test_p1_task_relabelled_p0_rejected(p1_task: TaskSpec) -> None:
    """真实 P1 任务重标为 P0 必须拒绝（P1 身份仍绑定 P1）。"""
    assert p1_task.phase == "P1"
    assert p1_task.identity["phase"] == "P1"
    assert p1_task.is_executable
    with pytest.raises(ValueError, match="顶层 phase 与 identity 不一致"):
        dataclasses.replace(p1_task, phase="P0")


def test_physics_condition_relabel_rejected(task: TaskSpec) -> None:
    """改顶层 physics_condition_id/条件但 identity 不变：拒绝。"""
    payload = copy.deepcopy(task.to_dict())
    payload["physics_condition"]["condition_id"] = "p3-other"
    payload["physics_condition_id"] = "p3-other"
    with pytest.raises(ValueError, match="physics_condition"):
        TaskSpec.from_dict(payload)


# ---------------------------------------------------------------------------
# 5) 评价协议摘要必须与协议实际内容一致
# ---------------------------------------------------------------------------


def test_evaluation_protocol_hash_mismatch_rejected(task: TaskSpec) -> None:
    """顶层/identity 协议摘要与协议实际 .hash 不符：即使 task_id 自洽也拒绝。"""
    payload = copy.deepcopy(task.to_dict())
    fake_hash = "0" * 64
    payload["evaluation_protocol_hash"] = fake_hash
    payload["identity"]["evaluation_protocol_hash"] = fake_hash
    payload["task_id"] = compute_task_id(payload["identity"])
    with pytest.raises(
        ValueError, match="evaluation_protocol_hash 与 evaluation_protocol 实际"
    ):
        TaskSpec.from_dict(payload)


# ---------------------------------------------------------------------------
# 6) v1 可读但不可执行；v2 可执行
# ---------------------------------------------------------------------------


def test_v1_task_readable_but_not_executable(tmp_path: Path) -> None:
    """v1 任务仍可解析/读写，但 is_executable=False 且执行断言拒绝。"""
    legacy = _make_v1_task()
    assert legacy.schema_version == TASK_SCHEMA_VERSION
    assert legacy.task_payload_sha256 is None
    assert not legacy.is_executable
    with pytest.raises(ValueError, match="重新物化"):
        assert_task_executable(legacy)
    path = tmp_path / "tasks.jsonl"
    assert write_tasks(path, [legacy]) == 1
    loaded = read_tasks(path)
    assert len(loaded) == 1
    assert loaded[0].to_dict() == legacy.to_dict()
    assert not loaded[0].is_executable


def test_v2_task_is_executable(task: TaskSpec) -> None:
    """v2 任务可通过执行断言。"""
    assert task.is_executable
    assert task.schema_version == TASK_SCHEMA_VERSION_V2
    assert_task_executable(task)


# ---------------------------------------------------------------------------
# 8) save/load roundtrip 与物化默认 v2
# ---------------------------------------------------------------------------


def test_write_read_roundtrip_preserves_identity(
    tasks: list[TaskSpec], tmp_path: Path
) -> None:
    """写入→读回→再写：task_id、载荷摘要与规范 JSON 字节完全不变。"""
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    assert write_tasks(first, tasks) == len(tasks)
    loaded = read_tasks(first)
    assert [item.task_id for item in loaded] == [item.task_id for item in tasks]
    assert [item.task_payload_sha256 for item in loaded] == [
        item.task_payload_sha256 for item in tasks
    ]
    assert [item.identity for item in loaded] == [item.identity for item in tasks]
    assert [item.to_dict() for item in loaded] == [
        item.to_dict() for item in tasks
    ]
    assert all(item.is_executable for item in loaded)
    write_tasks(second, loaded)
    assert first.read_text(encoding="utf-8") == second.read_text(encoding="utf-8")


def test_materialize_generates_executable_v2_tasks(
    campaign, tmp_path: Path
) -> None:
    """materialize_campaign 旧签名生成的任务默认是 v2 且可读回执行。"""
    from scripts.exp.r1d_tuning_cases import materialize_campaign

    local = dataclasses.replace(
        campaign, paths={**campaign.paths, "root": str(tmp_path)}
    )
    result = materialize_campaign(local, "P0")
    tasks_path = Path(result["tasks_path"])
    materialized = read_tasks(tasks_path)
    assert result["task_count"] == 100
    assert len(materialized) == 100
    assert {item.schema_version for item in materialized} == {TASK_SCHEMA_VERSION_V2}
    assert all(item.is_executable for item in materialized)
    assert all(item.task_payload_sha256 for item in materialized)
    assert len({item.task_id for item in materialized}) == 100
