"""R1-03：v3 任务逐任务派生有效物理身份（真实构建路径 + worker 同一校验）。

覆盖契约（review-1 R1 / standards S-01）：

1. 正常 v3 campaign 物化时，每个 task 的 ``effective_physics_hash`` 由
   **与 worker 完全相同的权威构建路径**派生（``build_v12_robot`` 真实构建
   → ``PhysicsOverride.from_dict(task.physics_condition)`` 应用执行侧覆盖 →
   快照 ``effective_physics_identity``），不再把 campaign 级物理文件摘要
   复制给全部任务；
2. torque/position 两模式、nominal 与至少两个不同物理 condition 的任务
   身份互不相同；同一 ``(mode, 条件)`` 跨 case 身份一致（seed 不进入模型
   构建）；
3. 用独立重建的 bundle/override 身份核对每个 task 的期望 hash 一致，并以
   worker 的 ``_check_effective_physics_identity(task, result_like)`` 通过；
4. 篡改 task hash、或篡改执行模型物理数组（球 geom 尺寸）后重新计算身份
   → worker 校验必须拒绝（mismatch）；
5. v2 路径不构建任何模型、字段与 task_id 冻结合同不变（``physics_model_hash``
   仍是六文件 + estimates 摘要，identity 键集为 v2 冻结集合）。

测试只用真实 ``load_campaign`` + 真实构建/覆盖，不运行 campaign/闭环搜索；
物化 case 数裁剪到 2 个以控制构建次数（每个 (mode, 条件) 仅构建一次，
由身份缓存复用）。
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

pytest.importorskip("mujoco")

import mujoco

from scripts.exp import _run_r1d_tuning_episode as worker
from scripts.exp import r1d_tuning_cases as cases
from scripts.exp import r1d_tuning_schema as schema
from src.sim.episode.physics import (
    PhysicsOverride,
    apply_physics_override,
    effective_physics_identity,
)
from src.sim.robot_adapters.factory import build_v12_robot

_TUNING_YAML = ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml"


# ---------------------------------------------------------------- 夹具/辅助


@pytest.fixture(scope="module")
def attempt_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """模块级临时 attempt 目录（等价 worker 的 ``attempt-0001`` 输出路径）。

    原先使用仓库 ``results/_r1_physics_identity_v3/attempt-0001`` 仅作为
    ``_build_namespace`` 的 output 字符串；改为 pytest 临时目录后不写仓库，
    同时保留“attempt-0001”命名以维持 worker 物化语义不变。
    """
    return tmp_path_factory.mktemp("physics_identity_v3") / "attempt-0001"


def _load_campaign() -> schema.CampaignConfig:
    """加载真实 T7 campaign（legacy v2 配置）。"""
    return schema.load_campaign(_TUNING_YAML)


@pytest.fixture(scope="module")
def campaign_v2() -> schema.CampaignConfig:
    """真实 campaign 的 v2 只读快照。"""
    return _load_campaign()


@pytest.fixture(scope="module")
def campaign_v3(campaign_v2: schema.CampaignConfig) -> schema.CampaignConfig:
    """把真实 campaign 切换为 v3 任务 schema（物化/身份路径）。"""
    return dataclasses.replace(
        campaign_v2, task_schema_version=schema.TASK_SCHEMA_VERSION_V3
    )


def _conditions(
    campaign: schema.CampaignConfig,
) -> dict[str, schema.PhysicalCondition]:
    """按 condition_id 索引物理条件。"""
    return {
        condition.condition_id: condition
        for condition in campaign.physical_conditions
    }


def _baseline_candidates(campaign: schema.CampaignConfig) -> dict[str, list[str]]:
    """P0 基线候选（每个模式唯一）。"""
    plan = cases.expand_phase_plan(campaign, "P0")
    return {mode: list(ids) for mode, ids in plan["candidates"].items()}


def _rebuild_snapshot(
    task: schema.TaskSpec, attempt_dir: Path
) -> tuple[Any, dict[str, Any], Any]:
    """按 worker 同一入口独立重建任务配置与覆盖快照。

    Args:
        task: 待重建的 v3 任务。
        attempt_dir: worker 物化输出目录（测试用临时目录，不写仓库）。

    Returns:
        ``(config, snapshot, bundle)``：解析后的配置、覆盖快照、构建 bundle。
    """
    namespace = worker._build_namespace(task, attempt_dir)
    config = worker.resolve_v12_config(
        namespace, list(worker._RESOLVE_EXPLICIT_KEYS)
    )
    bundle = build_v12_robot(config)
    snapshot = apply_physics_override(
        bundle,
        PhysicsOverride.from_dict(task.physics_condition),
        nominal_restitution=float(
            dict(config.scene_config).get("bounce_restitution", 0.75)
        ),
        ball_physics=getattr(bundle, "ball_physics", None),
    )
    return config, snapshot, bundle


def _result_with_identity(identity: dict[str, Any]) -> SimpleNamespace:
    """构造带真实物理身份的回合结果替身（worker 只读 metrics）。"""
    return SimpleNamespace(metrics={"physics_identity": identity})


def _task_like(
    *, effective_physics_hash: str | None
) -> SimpleNamespace:
    """构造 worker 校验所需的轻量任务替身（绕开 TaskSpec 自校验）。"""
    return SimpleNamespace(
        schema_version=schema.TASK_SCHEMA_VERSION_V3,
        effective_physics_hash=effective_physics_hash,
    )


# ---------------------------------------------------------------- v3 物化派生


def test_v3_materialization_derives_per_task_identity(
    campaign_v3: schema.CampaignConfig, attempt_dir: Path
) -> None:
    """v3 P0 物化：逐任务派生真实身份，不再复制 campaign 文件摘要。"""
    tasks = cases.build_tasks(campaign_v3, "P0")
    assert len(tasks) == 100  # 2 模式 × 1 基线候选 × 50 case × nominal

    hashes = {task.effective_physics_hash for task in tasks}
    assert len(hashes) == 2, f"torque/position 应各一身份，实际 {hashes}"
    assert all(
        isinstance(value, str)
        and len(value) == 64
        and value == value.lower()
        for value in hashes
    )
    file_hash = schema.compute_physics_model_hash(
        file_paths=cases._physics_files(campaign_v3),
        estimates=campaign_v3.physics_estimates,
    )
    assert file_hash not in hashes, "v3 任务不得复用 campaign 级文件摘要"
    # 旧 campaign 级 auto 回填（load_campaign 把文件摘要写回 campaign 级）不得
    # 覆盖已派生的任务身份：把 campaign 级值设为文件摘要后重新物化，任务身份不变。
    backfilled = dataclasses.replace(
        campaign_v3, effective_physics_hash=file_hash
    )
    assert backfilled.effective_physics_hash == file_hash
    backfilled_tasks = cases.build_tasks(backfilled, "P0")
    assert [
        (t.task_id, t.effective_physics_hash) for t in backfilled_tasks
    ] == [(t.task_id, t.effective_physics_hash) for t in tasks]

    by_mode: dict[str, set[str]] = {}
    for task in tasks:
        by_mode.setdefault(task.mode, set()).add(task.effective_physics_hash)
    assert by_mode["torque"] != by_mode["position"]
    assert all(len(values) == 1 for values in by_mode.values())

    # 独立重建 + worker 校验：两个模式各抽一个任务。
    checked: set[str] = set()
    for task in tasks:
        if task.mode in checked:
            continue
        config, snapshot, bundle = _rebuild_snapshot(task, attempt_dir)
        assert cases.export_effective_config(config) == task.effective_config
        identity = snapshot["physics_identity"]
        assert identity["hash"].lower() == task.effective_physics_hash
        # 身份球物理段 == 任务声明的解析值（bundle 携带 resolve_ball_physics）。
        assert identity["inputs"]["ball_physics"] == dataclasses.asdict(
            bundle.ball_physics
        )
        reason, checked_identity = worker._check_effective_physics_identity(
            task, _result_with_identity(identity)
        )
        assert reason is None, f"worker 校验失败：{reason}"
        assert checked_identity is identity
        checked.add(task.mode)
    assert checked == {"torque", "position"}


def test_v3_multi_condition_identity_and_tamper_rejection(
    campaign_v3: schema.CampaignConfig, attempt_dir: Path
) -> None:
    """多物理条件派生不同身份；篡改 hash/模型数组必须 mismatch 拒绝。"""
    conditions = _conditions(campaign_v3)
    selected = [conditions["nominal"], conditions["damping_x0p5"]]
    sub_cases = cases.build_cases(campaign_v3, "P0")[:2]
    tasks = cases.build_phase_tasks(
        campaign_v3,
        "P0",
        candidates_by_mode=_baseline_candidates(campaign_v3),
        cases=sub_cases,
        conditions=selected,
    )
    assert len(tasks) == 8  # 2 模式 × 1 候选 × 2 case × 2 条件

    by_pairs: dict[tuple[str, str], schema.TaskSpec] = {}
    for task in tasks:
        key = (task.mode, task.physics_condition_id)
        previous = by_pairs.get(key)
        if previous is not None:
            # 同 (mode, 条件) 跨 case 身份必须一致（seed 不进入构建）。
            assert previous.effective_physics_hash == task.effective_physics_hash
        else:
            by_pairs[key] = task
    assert len(by_pairs) == 4
    hashes = {
        task.effective_physics_hash for task in by_pairs.values()
    }
    assert len(hashes) == 4, f"四个 (mode, 条件) 组合身份应互不相同：{hashes}"

    # 独立重建每个组合的真实身份并过 worker 校验。
    for key, task in by_pairs.items():
        _, snapshot, _ = _rebuild_snapshot(task, attempt_dir)
        identity = snapshot["physics_identity"]
        assert identity["hash"].lower() == task.effective_physics_hash, key
        reason, _ = worker._check_effective_physics_identity(
            task, _result_with_identity(identity)
        )
        assert reason is None, f"{key} worker 校验失败：{reason}"

    # 篡改 task 声明的 hash（"0"*64）→ mismatch。
    tampered_task = _task_like(effective_physics_hash="0" * 64)
    nominal_task = by_pairs[("torque", "nominal")]
    _, snapshot, _ = _rebuild_snapshot(nominal_task, attempt_dir)
    real_identity = snapshot["physics_identity"]
    reason, _ = worker._check_effective_physics_identity(
        tampered_task, _result_with_identity(real_identity)
    )
    assert reason == "effective_physics_mismatch"

    # 篡改执行模型物理数组（球 geom 尺寸）→ 重算身份后 mismatch。
    _, _tampered_snapshot, tampered_bundle = _rebuild_snapshot(
        nominal_task, attempt_dir
    )
    execution = tampered_bundle.execution
    ball_geom_id = int(
        mujoco.mj_name2id(
            execution.model, mujoco.mjtObj.mjOBJ_GEOM, "ball"
        )
    )
    assert ball_geom_id >= 0
    execution.model.geom_size[ball_geom_id][0] += 1e-4
    tampered_identity = effective_physics_identity(
        execution_model=execution.model,
        planning_model=tampered_bundle.planning.model,
        override=PhysicsOverride.from_dict(nominal_task.physics_condition),
        ball_physics=getattr(tampered_bundle, "ball_physics", None),
    )
    assert tampered_identity["hash"] != nominal_task.effective_physics_hash
    reason, _ = worker._check_effective_physics_identity(
        nominal_task, _result_with_identity(tampered_identity)
    )
    assert reason == "effective_physics_mismatch"
    assert dataclasses.asdict(tampered_bundle.ball_physics) == (
        real_identity["inputs"]["ball_physics"]
    )


# ---------------------------------------------------------------- v2 冻结


def test_v2_materialization_frozen_contract(
    campaign_v2: schema.CampaignConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v2 路径不构建模型；physics_model_hash/identity 键集冻结不变。"""

    def _boom(*args: Any, **kwargs: Any) -> Any:  # 失败注入
        raise AssertionError("v2 物化不得调用真实模型构建")

    monkeypatch.setattr(
        "src.sim.robot_adapters.factory.build_v12_robot", _boom
    )
    tasks = cases.build_tasks(campaign_v2, "P0")
    assert len(tasks) == 100
    file_hash = schema.compute_physics_model_hash(
        file_paths=cases._physics_files(campaign_v2),
        estimates=campaign_v2.physics_estimates,
    )
    identity_fields = schema.TASK_IDENTITY_V2_FIELDS
    for task in tasks:
        assert task.schema_version == schema.TASK_SCHEMA_VERSION_V2
        assert task.effective_physics_hash is None
        assert task.evaluation_contract_version is None
        assert task.physics_model_hash == file_hash
        assert set(task.identity) == set(identity_fields)
        assert task.identity["physics_model_hash"] == file_hash
        assert task.task_id == schema.compute_task_id(task.identity)
        on_disk = task.to_dict()
        assert "evaluation_contract_version" not in on_disk
        assert "effective_physics_hash" not in on_disk


def test_v2_and_v3_share_materialization_but_not_identity(
    campaign_v2: schema.CampaignConfig,
    campaign_v3: schema.CampaignConfig,
) -> None:
    """v2/v3 物化顺序一致；v3 顶层多出两个字段且身份不同。"""
    v2_tasks = cases.build_tasks(campaign_v2, "P0")
    v3_tasks = cases.build_tasks(campaign_v3, "P0")
    v2_keys = [
        (t.mode, t.candidate_id, t.case_id, t.physics_condition_id)
        for t in v2_tasks
    ]
    v3_keys = [
        (t.mode, t.candidate_id, t.case_id, t.physics_condition_id)
        for t in v3_tasks
    ]
    assert v2_keys == v3_keys
    for v2_task, v3_task in zip(v2_tasks, v3_tasks):
        assert v2_task.task_id != v3_task.task_id
        assert v2_task.physics_model_hash == v3_task.physics_model_hash


def test_v3_multi_condition_identity_derived_once_per_combination(
    campaign_v3: schema.CampaignConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """v3 有效物理身份按唯一 (mode, 配置, 条件) 只派生一次并跨 case 复用。"""
    base_candidates = _baseline_candidates(campaign_v3)
    cases_subset = cases.build_cases(campaign_v3, "P0")[:2]
    conditions = _conditions(campaign_v3)
    selected = [conditions["nominal"], conditions["damping_x0p5"]]
    original = cases._task_effective_physics_hash
    calls = {"count": 0}

    def spy(config: Any, physics_condition: Any) -> str:
        """包装真实派生函数并累计调用次数。"""
        calls["count"] += 1
        return original(config, physics_condition)

    monkeypatch.setattr(cases, "_task_effective_physics_hash", spy)
    tasks = cases.build_phase_tasks(
        campaign_v3,
        "P0",
        candidates_by_mode=base_candidates,
        cases=cases_subset,
        conditions=selected,
    )
    unique_combinations = len(schema.MODES) * len(selected)
    assert len(tasks) == unique_combinations * len(cases_subset)
    assert calls["count"] == unique_combinations
    assert len({task.effective_physics_hash for task in tasks}) == (
        unique_combinations
    )
