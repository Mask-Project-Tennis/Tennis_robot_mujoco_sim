"""T0 冻结协议、候选/case/task 生成与预检测试。"""

from __future__ import annotations

import dataclasses
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp.r1d_tuning_cases import (
    MaterializationError,
    PreflightError,
    assert_preflight,
    build_cases,
    build_tasks,
    generate_candidates,
    generate_phase_inputs,
    materialize_campaign,
    preflight,
)
from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    CANDIDATE_SCHEMA_VERSION,
    CASE_SCHEMA_VERSION,
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_SAFETY_V2,
    EVALUATION_CONTRACT_VERSION_V3,
    EVALUATION_CONTRACT_VERSIONS,
    SCORING_CONTRACT_VERSION,
    TASK_IDENTITY_V2_FIELDS,
    TASK_IDENTITY_V3_FIELDS,
    TASK_PAYLOAD_FIELDS,
    TASK_PAYLOAD_FIELDS_V3,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    AttemptResult,
    CampaignConfig,
    EvaluationProtocol,
    PhysicalCondition,
    TaskSpec,
    build_task_identity,
    build_task_payload,
    canonical_json,
    code_identity_digest,
    compute_campaign_id,
    compute_candidate_id,
    compute_physics_model_hash,
    compute_task_id,
    load_campaign,
    load_task,
    read_tasks,
    sha256_payload,
    task_payload_digest,
    validate_payload,
    write_tasks,
)

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"


@pytest.fixture(scope="module")
def campaign():
    """加载冻结 campaign 配置。"""
    return load_campaign(CONFIG_PATH)


@pytest.fixture(scope="module")
def generated(campaign):
    """生成两模式候选（只生成一次）。"""
    return generate_candidates(campaign)


def _canonical(items) -> str:
    """把 dataclass 列表转成规范 JSON，便于字节级比较。"""
    return canonical_json([item.to_dict() for item in items])


def test_campaign_load_is_stable(campaign):
    """同一 YAML 在同一代码状态加载两次必须得到相同身份。"""
    again = load_campaign(CONFIG_PATH)
    assert again.campaign_id == campaign.campaign_id
    assert again.design_hash == campaign.design_hash
    assert code_identity_digest(again.code_identity) == code_identity_digest(
        campaign.code_identity
    )
    assert campaign.campaign_id.startswith("r1d-t7-")
    assert len(campaign.physical_conditions) == 10
    assert campaign.evaluation_protocol.total_steps == 500
    assert campaign.timeout_s == 900.0
    assert campaign.noise_protocol == "none"


def test_evaluation_protocol_hash_roundtrip():
    """评价协议任一字段变化都会改变摘要。"""
    protocol = EvaluationProtocol()
    assert protocol.hash == EvaluationProtocol.from_dict(
        protocol.to_dict()
    ).hash
    changed = dataclasses.replace(protocol, total_steps=501)
    assert changed.hash != protocol.hash
    with pytest.raises(ValueError):
        EvaluationProtocol(total_steps=400, contact_deadline_step=400)
    with pytest.raises(ValueError):
        EvaluationProtocol(timeout_s=0)


def test_physical_conditions_cover_p3_grid(campaign):
    """P3 的十个条件必须且只能出现一次。"""
    ids = [condition.condition_id for condition in campaign.physical_conditions]
    assert len(ids) == len(set(ids)) == 10
    assert ids[0] == "nominal"
    combined = next(
        condition
        for condition in campaign.physical_conditions
        if condition.condition_id == "combined_hardest"
    )
    assert combined.damping_scale == 0.5
    assert combined.armature_scale == 2.0
    assert combined.racket_mass_scale == 1.1
    assert combined.restitution == 0.85
    assert combined.actual_restitution(0.75) == 0.85


def test_candidate_generation_counts_baseline_and_uniqueness(generated):
    """每模式 48 组、第 0 组基线、ID 唯一、身份字段完整。"""
    for mode in ("torque", "position"):
        candidates = generated[mode]
        assert len(candidates) == 48
        assert candidates[0].ordinal == 0
        assert candidates[0].is_baseline
        assert candidates[0].overrides == {}
        ids = [candidate.candidate_id for candidate in candidates]
        assert len(ids) == len(set(ids)) == 48
        for candidate in candidates:
            assert candidate.schema_version == CANDIDATE_SCHEMA_VERSION
            assert candidate.candidate_id.startswith(f"{mode}-")
            assert candidate.control_identity
            assert candidate.generator_version == "r1d_tuning_candidate_v1"


def test_candidate_generation_is_deterministic(campaign, generated):
    """候选生成不得依赖时间/哈希随机化。"""
    again = generate_candidates(campaign)
    assert _canonical(generated["torque"]) == _canonical(again["torque"])
    assert _canonical(generated["position"]) == _canonical(again["position"])


def test_candidate_overrides_are_absolute_not_multipliers(generated):
    """候选文件保存绝对值；R/Q_du 不保存 0.5/1/2/4 这类乘数。"""
    for mode in ("torque", "position"):
        for candidate in generated[mode][1:]:
            assert candidate.overrides["cost.R"] > 0.0
            assert candidate.overrides["cost.Q_du"] > 0.0
            assert candidate.overrides["cost.R"] not in (0.5, 1.0, 2.0, 4.0)


def test_torque_follow_candidate_has_frozen_follow_fields(generated):
    """torque 开启随挥时 steps=80、v_terminal=0、trigger=planned。"""
    follow_candidates = [
        candidate
        for candidate in generated["torque"]
        if candidate.follow_enabled
    ]
    assert follow_candidates, "48 组 torque 候选应至少包含一个随挥开启"
    for candidate in follow_candidates:
        assert candidate.overrides["mpc.no_follow_through"] is False
        assert candidate.overrides["mpc.follow_through_steps"] == 80
        assert candidate.overrides["mpc.follow_through_v_terminal"] == 0.0
        assert candidate.overrides["mpc.follow_trigger"] == "planned"
        assert candidate.control_identity["follow_through_steps"] == 80


def test_position_candidate_kp_kd_are_seven_dimensional(generated):
    """position 候选必须保存完整 7 维 kp/kd，且腕阻尼比属于设计集合。"""
    for candidate in generated["position"][1:]:
        kp = candidate.control_identity["kp"]
        kd = candidate.control_identity["kd"]
        assert len(kp) == len(kd) == 7
        assert all(value > 0 for value in kp)
        assert all(value > 0 for value in kd)
        # 基线腕 kd[4]=2.5，候选按 1/1.5/2 的比例缩放，故此处除 2.5。
        wrist_ratio = kd[4] / 2.5
        assert wrist_ratio in (1.0, 1.5, 2.0)


def test_case_generation_is_deterministic_and_geometry_is_r1d(campaign):
    """P0 50 个 case 可复现；R1D 发球中心/半尺寸必须正确。"""
    cases_a = build_cases(campaign, "P0")
    cases_b = build_cases(campaign, "P0")
    assert _canonical(cases_a) == _canonical(cases_b)
    assert len(cases_a) == 50
    assert [case.seed for case in cases_a] == list(range(10000, 10050))
    assert len({case.case_id for case in cases_a}) == 50
    geometry = cases_a[0].generator
    assert np.allclose(geometry["serve_box_center"], [-3.75, -0.9, 1.2])
    assert np.allclose(geometry["serve_box_halfsize"], [0.1, 4.0, 0.15])
    assert geometry["shoulder_pos_source"] == "workspace_center_proxy"
    for case in cases_a:
        assert case.schema_version == CASE_SCHEMA_VERSION
        assert case.case_id.startswith("case-")
        assert all(np.isfinite(item) for item in (*case.p0, *case.v0))


def test_task_id_sensitive_to_all_scientific_identity_fields(campaign):
    """候选/case/物理/评价/代码/模型任一变化都必须改变 task_id。"""
    condition = campaign.physical_conditions[0]
    protocol_hash = campaign.evaluation_protocol.hash
    code_hash = code_identity_digest(campaign.code_identity)
    model_hash = "0" * 64
    base = build_task_identity(
        code_identity_hash=code_hash,
        physics_model_hash=model_hash,
        mode="torque",
        candidate_id="torque-0000000000000000",
        case_id="case-0000000000000000",
        physics_condition=condition,
        evaluation_protocol_hash=protocol_hash,
    )
    base_hash = compute_task_id(base)
    assert len(base_hash) == 64
    assert "phase" not in base
    assert "output" not in base

    variants = [
        build_task_identity(
            code_identity_hash="1" * 64,
            physics_model_hash=model_hash,
            mode="torque",
            candidate_id="torque-0000000000000000",
            case_id="case-0000000000000000",
            physics_condition=condition,
            evaluation_protocol_hash=protocol_hash,
        ),
        build_task_identity(
            code_identity_hash=code_hash,
            physics_model_hash="2" * 64,
            mode="torque",
            candidate_id="torque-0000000000000000",
            case_id="case-0000000000000000",
            physics_condition=condition,
            evaluation_protocol_hash=protocol_hash,
        ),
        build_task_identity(
            code_identity_hash=code_hash,
            physics_model_hash=model_hash,
            mode="position",
            candidate_id="torque-0000000000000000",
            case_id="case-0000000000000000",
            physics_condition=condition,
            evaluation_protocol_hash=protocol_hash,
        ),
        build_task_identity(
            code_identity_hash=code_hash,
            physics_model_hash=model_hash,
            mode="torque",
            candidate_id="torque-1111111111111111",
            case_id="case-0000000000000000",
            physics_condition=condition,
            evaluation_protocol_hash=protocol_hash,
        ),
        build_task_identity(
            code_identity_hash=code_hash,
            physics_model_hash=model_hash,
            mode="torque",
            candidate_id="torque-0000000000000000",
            case_id="case-1111111111111111",
            physics_condition=condition,
            evaluation_protocol_hash=protocol_hash,
        ),
        build_task_identity(
            code_identity_hash=code_hash,
            physics_model_hash=model_hash,
            mode="torque",
            candidate_id="torque-0000000000000000",
            case_id="case-0000000000000000",
            physics_condition=PhysicalCondition(
                "damping_x0p5", 0.5, 1.0, 1.0, None
            ),
            evaluation_protocol_hash=protocol_hash,
        ),
        build_task_identity(
            code_identity_hash=code_hash,
            physics_model_hash=model_hash,
            mode="torque",
            candidate_id="torque-0000000000000000",
            case_id="case-0000000000000000",
            physics_condition=condition,
            evaluation_protocol_hash="3" * 64,
        ),
    ]
    hashes = {compute_task_id(item) for item in variants}
    assert len(hashes) == len(variants)
    assert base_hash not in hashes


def test_build_p0_tasks_counts_and_identity(campaign):
    """P0 共 100 个任务，两模式各 50，ID 唯一，argv 与覆盖完整。"""
    tasks = build_tasks(campaign, "P0")
    assert len(tasks) == 100
    assert len({task.task_id for task in tasks}) == 100
    assert sum(task.mode == "torque" for task in tasks) == 50
    assert sum(task.mode == "position" for task in tasks) == 50
    for task in tasks:
        assert task.schema_version == TASK_SCHEMA_VERSION_V2
        assert task.phase == "P0"
        assert task.physics_condition_id == "nominal"
        assert "--robot-config" in task.argv
        assert "--runtime-config" in task.argv
        assert "--racket-config" in task.argv
        assert "--output" in task.argv
        assert "attempt-{attempt:04d}" in task.argv[task.argv.index("--output") + 1]
        assert task.task_overrides["mpc.total_horizon"] == 270
        assert task.effective_config["mpc"]["total_horizon"] == 270
        validate_payload("task", task.to_dict())
        assert task.attempt_dir(Path("/tmp/campaign"), 1).name == "attempt-0001"


def test_build_p1_tasks_count(campaign):
    """P1 共 48×40×2 = 3,840 个任务。"""
    tasks = build_tasks(campaign, "P1")
    assert len(tasks) == 3840
    assert len({task.task_id for task in tasks}) == 3840
    assert {task.case_id for task in tasks} == {
        case.case_id for case in build_cases(campaign, "P1")
    }


def test_task_manifest_roundtrip_and_duplicate_rejection(tmp_path):
    """JSONL 清单可读写；重复 task_id 必须失败。"""
    campaign = load_campaign(CONFIG_PATH)
    tasks = build_tasks(campaign, "P0")[:3]
    path = tmp_path / "tasks.jsonl"
    assert write_tasks(path, tasks) == 3
    loaded = read_tasks(path)
    assert [task.task_id for task in loaded] == [task.task_id for task in tasks]
    found = load_task(path, tasks[1].task_id)
    assert found.to_dict() == tasks[1].to_dict()
    # v2 身份绑定 phase；用仅改输出模板的副本制造同 task_id 重复任务。
    duplicate = dataclasses.replace(
        tasks[0], output_template="dup/{attempt:04d}"
    )
    with pytest.raises(ValueError, match="重复 task_id"):
        write_tasks(path, [tasks[0], duplicate])


def test_attempt_result_roundtrip(tmp_path):
    """completion 结果可原子写/读，interrupted 不是终态。"""
    result = AttemptResult(
        schema_version=ATTEMPT_SCHEMA_VERSION,
        task_id="0" * 64,
        attempt_id="attempt-0001",
        status="ok",
        failure_reason=None,
        metrics={"safe_complete_success": True},
        artifacts={"trajectory": "trajectory.npz"},
        wall_time_s=12.5,
        started_utc="2026-11-20T00:00:00Z",
        finished_utc="2026-11-20T00:00:13Z",
        execution_metadata={"workers": 4},
    )
    path = tmp_path / "completion.json"
    result.save(path)
    loaded = AttemptResult.load(path)
    assert loaded.to_dict() == result.to_dict()
    assert loaded.is_terminal
    interrupted = dataclasses.replace(result, status="interrupted")
    assert not interrupted.is_terminal


def test_preflight_ok(campaign):
    """冻结配置必须通过预检。"""
    report = preflight(campaign)
    assert report["ok"], report["errors"]
    assert report["summary"]["candidate_count"] == {
        "torque": 48,
        "position": 48,
    }
    assert report["summary"]["case_count_P0"] == 50
    assert assert_preflight(campaign)["ok"]


def test_preflight_rejects_zero_baseline_cost(campaign):
    """基线 R/Q_du 为 0 时乘法候选失效，预检必须报错。"""
    baseline = {mode: dict(values) for mode, values in campaign.baseline.items()}
    baseline["torque"]["cost.R"] = 0.0
    broken = dataclasses.replace(campaign, baseline=baseline)
    report = preflight(broken)
    assert not report["ok"]
    assert any("cost.R" in error for error in report["errors"])
    with pytest.raises(PreflightError):
        assert_preflight(broken)


def test_materialize_campaign_writes_manifest(campaign, tmp_path):
    """物化 P0 写入候选/case/协议/任务/manifest，且不写共享 CSV。"""
    local = dataclasses.replace(
        campaign,
        paths={**campaign.paths, "root": str(tmp_path)},
    )
    result = materialize_campaign(local, "P0")
    root = Path(result["root"])
    assert result["task_count"] == 100
    assert (root / "tasks/P0.jsonl").is_file()
    assert (root / "manifest.json").is_file()
    assert (root / "protocol.json").is_file()
    assert len(list((root / "candidates").glob("*.json"))) == 96
    assert len(list((root / "cases").glob("*.json"))) == 50
    assert len(list((root / "physics").glob("*.json"))) == 10
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["task_count"] == 100
    assert manifest["candidate_count"] == {"torque": 48, "position": 48}
    assert not (root / "results.csv").exists()


def test_physics_model_hash_changes_with_estimates(campaign):
    """物理模型哈希必须覆盖估计参数，而不只是文件路径。"""
    files = {
        "robot": REPO_ROOT / campaign.robot_profile_path,
        "runtime": REPO_ROOT / campaign.runtime_path,
        "racket": REPO_ROOT / campaign.racket_path,
        "task": REPO_ROOT / campaign.task_config_path,
        "model": REPO_ROOT / campaign.robot_model_path,
    }
    hash_a = compute_physics_model_hash(
        file_paths=files, estimates=campaign.physics_estimates
    )
    changed = dict(campaign.physics_estimates)
    changed["dof_damping"] = list(changed["dof_damping"])
    changed["dof_damping"][0] = 2.5
    hash_b = compute_physics_model_hash(file_paths=files, estimates=changed)
    assert hash_a != hash_b


def test_candidate_id_depends_only_on_mode_and_control():
    """candidate_id 不包含路径/生成序号，同一控制配置必须同 ID。"""
    control = {"speed": 3.0, "R": 0.0001}
    first = compute_candidate_id("torque", control)
    second = compute_candidate_id("torque", dict(control))
    assert first == second
    assert first != compute_candidate_id("position", control)
    assert compute_candidate_id("torque", {**control, "R": 0.0002}) != first
    assert sha256_payload(control) != first


# ────────────────────────────────────────────────────────────────────────
# E2b/S1：唯一评价协议、冻结摘要与校验矩阵
# ────────────────────────────────────────────────────────────────────────

#: 冻结评价协议 v1 的完整默认字典（13 字段逐字段写定，禁止从实现反推）。
_FROZEN_DEFAULT_DICT: dict[str, object] = {
    "protocol_version": "v1",
    "total_steps": 500,
    "min_post_contact_steps": 100,
    "contact_deadline_step": 400,
    "settle_window_steps": 20,
    "qdot_limit_rad_s": 0.5,
    "qdot_ratio_limit": 0.1,
    "tcp_limit_m_s": 0.1,
    "k_hit_remaining": 99,
    "timeout_s": 900.0,
    "contact_min_face_speed_m_s": 0.3,
    "recovery_hold": True,
    "legacy_post_hit_hold_steps": 20,
}

#: 冻结默认摘要：排序键 + 紧凑分隔 + UTF-8 + 拒绝 NaN 后的 SHA256。
_FROZEN_DEFAULT_HASH = (
    "1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a"
)


def _protocol_class() -> type[EvaluationProtocol]:
    """返回协议唯一定义类（延迟导入，使缺模块时按用例名单独报错）。"""
    from src.sim.episode.evaluation_protocol import EvaluationProtocol

    return EvaluationProtocol


def test_evaluation_protocol_is_single_object() -> None:
    """唯一协议定义在 evaluation_protocol，两个旧路径必须转发同一对象。"""
    from scripts.exp.r1d_tuning_schema import EvaluationProtocol as T0
    from src.sim.episode.evaluation import EvaluationProtocol as Src
    from src.sim.episode.evaluation_protocol import EvaluationProtocol as Canonical

    assert Canonical is Src
    assert Src is T0


def test_protocol_default_hash_frozen() -> None:
    """默认 to_dict 逐字段等于冻结字典，默认 hash 等于冻结摘要。"""
    from scripts.exp.r1d_tuning_schema import EvaluationProtocol as T0
    from src.sim.episode.evaluation import EvaluationProtocol as Src
    from src.sim.episode.evaluation_protocol import EvaluationProtocol as Canonical

    assert _FROZEN_DEFAULT_DICT.keys() == {
        field.name for field in dataclasses.fields(Canonical)
    }
    for cls in (Canonical, Src, T0):
        protocol = cls()
        assert protocol.to_dict() == _FROZEN_DEFAULT_DICT
        for name, expected in _FROZEN_DEFAULT_DICT.items():
            assert getattr(protocol, name) == expected
            assert protocol.to_dict()[name] == expected
        assert protocol.hash == _FROZEN_DEFAULT_HASH


#: 校验矩阵：``(字段覆盖, 是否应抛 ValueError)``。
#: 冻结契约见 `.workflow/episode-evaluation-correctness/plan.md` L51-69。
_PROTOCOL_VALIDATION_MATRIX: list[tuple[dict[str, object], bool]] = [
    # —— 接受：默认、零阈值、整数边界、有限最小 timeout ——
    pytest.param({}, False, id="default"),
    pytest.param({"contact_deadline_step": 0}, False, id="deadline-zero"),
    pytest.param(
        {"contact_deadline_step": 0, "min_post_contact_steps": 0},
        False,
        id="deadline-and-min-post-zero",
    ),
    pytest.param(
        {
            "qdot_limit_rad_s": 0,
            "qdot_ratio_limit": 0,
            "tcp_limit_m_s": 0,
            "contact_min_face_speed_m_s": 0,
        },
        False,
        id="zero-thresholds-as-int",
    ),
    pytest.param({"timeout_s": 1}, False, id="timeout-one-int"),
    pytest.param({"timeout_s": 1.0}, False, id="timeout-one-float"),
    pytest.param(
        {"total_steps": 500, "min_post_contact_steps": 0, "contact_deadline_step": 500},
        False,
        id="deadline-at-total",
    ),
    pytest.param(
        {"total_steps": 1, "min_post_contact_steps": 0, "contact_deadline_step": 0},
        False,
        id="total-steps-minimum",
    ),
    pytest.param(
        {"settle_window_steps": 1, "k_hit_remaining": 1},
        False,
        id="positive-int-minimums",
    ),
    pytest.param(
        {
            "min_post_contact_steps": 0,
            "contact_deadline_step": 0,
            "legacy_post_hit_hold_steps": 0,
        },
        False,
        id="non-negative-int-zero",
    ),
    pytest.param({"recovery_hold": False}, False, id="recovery-hold-false"),
    # —— 拒绝：版本/原生 int/有限数值/bool/字符串/窗口关系 ——
    pytest.param({"protocol_version": "v2"}, True, id="version-v2"),
    pytest.param({"total_steps": 0}, True, id="total-steps-zero"),
    pytest.param({"total_steps": True}, True, id="total-steps-bool"),
    pytest.param({"total_steps": 500.0}, True, id="total-steps-float"),
    pytest.param({"settle_window_steps": 0}, True, id="settle-window-zero"),
    pytest.param({"settle_window_steps": True}, True, id="settle-window-bool"),
    pytest.param({"min_post_contact_steps": 100.0}, True, id="min-post-float"),
    pytest.param({"k_hit_remaining": 0}, True, id="k-hit-zero"),
    pytest.param({"legacy_post_hit_hold_steps": -1}, True, id="legacy-negative"),
    pytest.param(
        {"total_steps": 499, "contact_deadline_step": 400, "min_post_contact_steps": 100},
        True,
        id="window-exceeds-total",
    ),
    pytest.param({"qdot_limit_rad_s": float("nan")}, True, id="qdot-nan"),
    pytest.param({"tcp_limit_m_s": float("inf")}, True, id="tcp-inf"),
    pytest.param(
        {"contact_min_face_speed_m_s": float("-inf")}, True, id="face-min-speed-negative-inf"
    ),
    pytest.param({"qdot_limit_rad_s": -0.1}, True, id="qdot-negative"),
    pytest.param({"qdot_limit_rad_s": True}, True, id="qdot-bool"),
    pytest.param({"qdot_limit_rad_s": "0.5"}, True, id="qdot-numeric-string"),
    pytest.param({"timeout_s": 0}, True, id="timeout-zero"),
    pytest.param({"timeout_s": "900"}, True, id="timeout-numeric-string"),
    pytest.param({"recovery_hold": 1}, True, id="recovery-hold-int"),
    pytest.param({"recovery_hold": "yes"}, True, id="recovery-hold-string"),
]


@pytest.mark.parametrize(("overrides", "should_raise"), _PROTOCOL_VALIDATION_MATRIX)
def test_protocol_validation_matrix(
    overrides: dict[str, object], should_raise: bool
) -> None:
    """直接构造与冻结矩阵逐条一致：接受清单不抛错，拒绝清单抛 ValueError。"""
    protocol_cls = _protocol_class()
    payload = {**_FROZEN_DEFAULT_DICT, **overrides}
    if should_raise:
        with pytest.raises(ValueError):
            protocol_cls(**payload)
        return
    protocol = protocol_cls(**payload)
    assert protocol.to_dict() == payload


def test_protocol_from_dict_ignores_unknown_keys() -> None:
    """from_dict 忽略未知扩展键、缺失键用默认，且往返摘要不变。"""
    protocol_cls = _protocol_class()
    default = protocol_cls()
    extended = protocol_cls.from_dict(
        {**_FROZEN_DEFAULT_DICT, "future_extension_key": {"nested": 1}}
    )
    assert extended == default
    assert extended.to_dict() == _FROZEN_DEFAULT_DICT
    assert extended.hash == _FROZEN_DEFAULT_HASH
    assert protocol_cls.from_dict({"total_steps": 500}) == default
    assert protocol_cls.from_dict(protocol_cls().to_dict()).hash == default.hash
    with pytest.raises(ValueError):
        protocol_cls.from_dict({**_FROZEN_DEFAULT_DICT, "protocol_version": "v2"})


# ---------------------------------------------------------------------------
# B5/S12：任务科学载荷 v3（评分合同版本 + 有效物理身份摘要）
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def campaign_v3(campaign):
    """由冻结 v2 YAML 派生 v3 campaign（任务物化默认走 v3 语义）。"""
    return dataclasses.replace(campaign, task_schema_version=TASK_SCHEMA_VERSION_V3)


@pytest.fixture(scope="module")
def v3_tasks(campaign_v3):
    """生成一次 v3 P0 任务（两模式共 100 个）。"""
    return build_tasks(campaign_v3, "P0")


def _payload_common(campaign) -> dict:
    """构造 ``build_task_payload`` 的六个科学字段。"""
    condition = campaign.physical_conditions[0]
    return {
        "mode": "torque",
        "effective_config": {"mpc": {"total_horizon": 270}},
        "task_overrides": {"mpc.total_horizon": 270},
        "ball_initial_state": {"p0": (0.0, 1.0, 2.0), "v0": (3.0, 0.0, -1.0)},
        "physics_condition": condition.to_dict(),
        "evaluation_protocol": campaign.evaluation_protocol.to_dict(),
    }


def test_scoring_contract_version_and_v3_fields_frozen() -> None:
    """评分合同版本常量、白名单与 v3 载荷/身份字段集合必须冻结。"""
    assert SCORING_CONTRACT_VERSION == "r1d_protocol_scoring_v3"
    assert EVALUATION_CONTRACT_VERSION_V3 == "r1d_protocol_scoring_v3"
    assert EVALUATION_CONTRACT_VERSION_LEGACY == "legacy_v1"
    assert EVALUATION_CONTRACT_VERSION_SAFETY_V2 == "r1d_execution_safety_v2"
    assert EVALUATION_CONTRACT_VERSIONS == (
        EVALUATION_CONTRACT_VERSION_LEGACY,
        EVALUATION_CONTRACT_VERSION_SAFETY_V2,
        EVALUATION_CONTRACT_VERSION_V3,
    )

    assert TASK_PAYLOAD_FIELDS == (
        "mode",
        "effective_config",
        "task_overrides",
        "ball_initial_state",
        "physics_condition",
        "evaluation_protocol",
    )
    assert TASK_PAYLOAD_FIELDS_V3 == TASK_PAYLOAD_FIELDS + (
        "evaluation_contract_version",
        "effective_physics_hash",
    )
    assert TASK_IDENTITY_V2_FIELDS | {
        "evaluation_contract_version",
        "effective_physics_hash",
    } == TASK_IDENTITY_V3_FIELDS
    assert len(TASK_IDENTITY_V2_FIELDS) == 11
    assert len(TASK_IDENTITY_V3_FIELDS) == 13


def test_v2_task_payload_digest_stays_six_fields(campaign) -> None:
    """v2 任务保持六字段科学载荷与旧摘要语义（逐字节漂移即回归）。

    旧 v2 task_id 不因 B5 引入 v3 而改变：载荷键集、摘要算法、to_dict 键集
    都必须与历史一致（这里用“重算摘要 == 存储摘要 + 六字段逐一敏感”冻结）。
    """
    task = build_tasks(campaign, "P0")[0]
    assert task.schema_version == TASK_SCHEMA_VERSION_V2
    assert task.evaluation_contract_version is None
    assert task.effective_physics_hash is None

    payload = task.science_payload()
    assert tuple(payload) == TASK_PAYLOAD_FIELDS
    assert task.task_payload_sha256 == task_payload_digest(payload)
    assert task.task_payload_sha256 == task_payload_digest(
        payload, payload_fields=TASK_PAYLOAD_FIELDS
    )
    # 六个科学字段逐一进入摘要：任一字段变化都必须改变摘要。
    digests = {
        task_payload_digest({**payload, name: "changed"})
        for name in TASK_PAYLOAD_FIELDS
    }
    assert len(digests) == len(TASK_PAYLOAD_FIELDS)
    assert task.task_payload_sha256 not in digests

    # 旧 v2 JSON 键集不新增 v3 字段，且写回→读回→再写回字节稳定。
    payload_dict = task.to_dict()
    assert "evaluation_contract_version" not in payload_dict
    assert "effective_physics_hash" not in payload_dict
    restored = TaskSpec.from_dict(json.loads(canonical_json(payload_dict)))
    assert restored.to_dict() == payload_dict
    assert restored.task_id == task.task_id


def test_v3_campaign_materializes_eight_field_tasks(campaign, v3_tasks) -> None:
    """v3 campaign 物化 8 字段任务：版本/物理摘要绑定、identity 13 键、可执行。"""
    v3_task = v3_tasks[0]
    v2_task = build_tasks(campaign, "P0")[0]
    assert v3_task.schema_version == TASK_SCHEMA_VERSION_V3
    payload = v3_task.science_payload()
    assert tuple(payload) == TASK_PAYLOAD_FIELDS_V3
    assert payload["evaluation_contract_version"] == EVALUATION_CONTRACT_VERSION_V3
    assert re.fullmatch(r"[0-9a-f]{64}", payload["effective_physics_hash"])
    assert v3_task.evaluation_contract_version == EVALUATION_CONTRACT_VERSION_V3
    assert v3_task.effective_physics_hash == payload["effective_physics_hash"]
    assert v3_task.task_payload_sha256 == task_payload_digest(
        payload, payload_fields=TASK_PAYLOAD_FIELDS_V3
    )
    assert set(v3_task.identity) == TASK_IDENTITY_V3_FIELDS
    assert v3_task.identity["schema"] == TASK_SCHEMA_VERSION_V3
    assert v3_task.is_executable
    # 同一 mode/case/condition 下 v3 语义必须得到不同于 v2 的 task_id。
    assert (
        v3_task.mode,
        v3_task.candidate_id,
        v3_task.case_id,
        v3_task.physics_condition_id,
    ) == (
        v2_task.mode,
        v2_task.candidate_id,
        v2_task.case_id,
        v2_task.physics_condition_id,
    )
    assert v3_task.task_id != v2_task.task_id
    assert v2_task.schema_version == TASK_SCHEMA_VERSION_V2
    # v3 JSON 含两个新身份字段，且写回→读回→再写回字节稳定。
    dto = v3_task.to_dict()
    assert dto["evaluation_contract_version"] == EVALUATION_CONTRACT_VERSION_V3
    assert dto["effective_physics_hash"] == v3_task.effective_physics_hash
    restored = TaskSpec.from_dict(json.loads(canonical_json(dto)))
    assert restored.to_dict() == dto
    assert restored.task_id == v3_task.task_id


def test_v3_payload_digest_binds_contract_and_physics_hash(
    campaign, v3_tasks
) -> None:
    """v3 摘要必须绑定评分合同版本与有效物理身份摘要。"""
    task = v3_tasks[0]
    payload = task.science_payload()
    base = task_payload_digest(payload)
    assert base == task.task_payload_sha256

    changed_contract = {**payload, "evaluation_contract_version": "r1d_execution_safety_v2"}
    assert task_payload_digest(changed_contract) != base
    changed_physics = {**payload, "effective_physics_hash": "e" * 64}
    assert task_payload_digest(changed_physics) != base
    # 新旧版本必须得到不同摘要（v3 不是 v2 摘要的超集复用）。
    v2_task = build_tasks(campaign, "P0")[0]
    assert task_payload_digest(v2_task.science_payload()) != base

    # 只出现一个 v3 字段 → 拒绝推断，不得静默按 6 字段摘要。
    partial = {
        name: value for name, value in payload.items() if name != "effective_physics_hash"
    }
    with pytest.raises(ValueError, match="必须同时包含"):
        task_payload_digest(partial)
    # 多出非科学字段 → 拒绝。
    with pytest.raises(ValueError, match="非科学字段"):
        task_payload_digest({**payload, "run_dir": "/tmp/x"})


def test_build_task_payload_v3_contract_rules(campaign) -> None:
    """v3 载荷构造：两新字段必须同时提供且通过白名单/摘要格式校验。"""
    common = _payload_common(campaign)
    with pytest.raises(ValueError, match="不支持的评分合同版本"):
        build_task_payload(**common)
    with pytest.raises(ValueError, match="不支持的评分合同版本"):
        build_task_payload(**common, effective_physics_hash="a" * 64)
    # 缺少有效物理摘要 → 先撞摘要格式校验（两新字段在 v3 载荷中均为必填）。
    with pytest.raises(ValueError, match="64 位小写十六进制"):
        build_task_payload(
            **common, evaluation_contract_version=EVALUATION_CONTRACT_VERSION_V3
        )

    # v2 载荷不得携带 v3 字段（历史六字段逐字节稳定）。
    with pytest.raises(ValueError, match="v2 任务科学载荷不得包含 v3 专用字段"):
        build_task_payload(
            **common,
            schema_version=TASK_SCHEMA_VERSION_V2,
            evaluation_contract_version=EVALUATION_CONTRACT_VERSION_V3,
            effective_physics_hash="a" * 64,
        )
    # 未知 schema 版本。
    with pytest.raises(ValueError, match="task schema 版本不支持"):
        build_task_payload(**common, schema_version="r1d_tuning_task_v9")
    # 非法评分合同版本。
    with pytest.raises(ValueError, match="不支持的评分合同版本"):
        build_task_payload(
            **common,
            evaluation_contract_version="r1d_bogus_v9",
            effective_physics_hash="a" * 64,
        )
    # effective_physics_hash 必须 64 位小写十六进制。
    with pytest.raises(ValueError, match="64 位小写十六进制"):
        build_task_payload(
            **common,
            evaluation_contract_version=EVALUATION_CONTRACT_VERSION_V3,
            effective_physics_hash="A" * 64,
        )
    with pytest.raises(ValueError, match="64 位小写十六进制"):
        build_task_payload(
            **common,
            evaluation_contract_version=EVALUATION_CONTRACT_VERSION_V3,
            effective_physics_hash="a" * 63,
        )


def test_v3_task_identity_binding_rejects_drift(campaign, v3_tasks) -> None:
    """v3 TaskSpec 拒绝身份漂移、缺字段、v2 携带 v3 字段与未知协议键。"""
    task = v3_tasks[0]

    # 顶层新字段与嵌套 identity 不一致。
    with pytest.raises(ValueError, match="与 identity 不一致"):
        dataclasses.replace(task, effective_physics_hash="f" * 64)

    # identity 缺 v3 字段（同时重算 task_id，确保进入键集校验分支）。
    missing_key_identity = {
        name: value
        for name, value in task.identity.items()
        if name != "evaluation_contract_version"
    }
    with pytest.raises(ValueError, match="identity 字段与规范不一致"):
        dataclasses.replace(
            task,
            identity=missing_key_identity,
            task_id=compute_task_id(missing_key_identity),
        )

    # v3 任务缺少评分合同版本（顶层与 identity 同为 None）→ 白名单校验拒绝。
    none_version_identity = {**task.identity, "evaluation_contract_version": None}
    with pytest.raises(ValueError, match="不支持的评分合同版本"):
        dataclasses.replace(
            task,
            evaluation_contract_version=None,
            identity=none_version_identity,
            task_id=compute_task_id(none_version_identity),
        )

    # v3 任务的评价协议读回必须走严格解析：未知键直接拒绝。
    with pytest.raises(ValueError, match="无法解析"):
        TaskSpec.from_dict(
            {
                **task.to_dict(),
                "evaluation_protocol": {**task.evaluation_protocol, "bogus_key": 1},
            }
        )

    # v2 任务不得携带 v3 专用身份字段。
    v2_task = build_tasks(campaign, "P0")[0]
    with pytest.raises(ValueError, match="v2 task 不得携带 v3 专用身份字段"):
        TaskSpec.from_dict(
            {
                **v2_task.to_dict(),
                "evaluation_contract_version": EVALUATION_CONTRACT_VERSION_V3,
            }
        )


def test_campaign_v3_uses_strict_protocol_and_versioned_id(campaign) -> None:
    """campaign 读入：缺 task_schema_version 按 v2 历史；v3 用严格协议与新区分 id。"""
    base = campaign.to_dict()
    # 旧 YAML 缺 task_schema_version → 保持 v2 行为与历史自动 id。
    v2_payload = {
        name: value for name, value in base.items() if name != "task_schema_version"
    }
    restored_v2 = CampaignConfig.from_dict(v2_payload)
    assert restored_v2.task_schema_version == TASK_SCHEMA_VERSION_V2
    assert restored_v2.effective_physics_hash is None
    assert compute_campaign_id(restored_v2) == compute_campaign_id(campaign)

    # v3 显式声明 → 严格协议解析；campaign id 计入版本与有效物理摘要。
    v3_payload = {
        **base,
        "task_schema_version": TASK_SCHEMA_VERSION_V3,
        "effective_physics_hash": "b" * 64,
    }
    restored_v3 = CampaignConfig.from_dict(v3_payload)
    assert restored_v3.task_schema_version == TASK_SCHEMA_VERSION_V3
    assert compute_campaign_id(restored_v3) != compute_campaign_id(campaign)
    other_hash = CampaignConfig.from_dict(
        {**v3_payload, "effective_physics_hash": "c" * 64}
    )
    assert compute_campaign_id(other_hash) != compute_campaign_id(restored_v3)

    # v3：未知协议键在 read 时就拒绝；v2 历史宽松路径仍忽略未知键。
    with pytest.raises(ValueError, match="未知键"):
        CampaignConfig.from_dict(
            {
                **v3_payload,
                "evaluation_protocol": {
                    **v3_payload["evaluation_protocol"],
                    "bogus_key": 1,
                },
            }
        )
    lax_v2 = CampaignConfig.from_dict(
        {
            **v2_payload,
            "evaluation_protocol": {
                **v2_payload["evaluation_protocol"],
                "bogus_key": 1,
            },
        }
    )
    assert lax_v2.task_schema_version == TASK_SCHEMA_VERSION_V2

    # v2 campaign 不得携带 v3 专用有效物理摘要。
    with pytest.raises(ValueError, match="v2 campaign 不得携带 effective_physics_hash"):
        CampaignConfig.from_dict(
            {**v2_payload, "effective_physics_hash": "b" * 64}
        )


@pytest.mark.parametrize(
    "entrypoint",
    (
        "expand_phase_plan",
        "build_tasks",
        "generate_phase_inputs",
        "materialize_campaign",
    ),
)
def test_public_expansion_generates_inputs_once(
    campaign: CampaignConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entrypoint: str,
) -> None:
    """公开展开入口在一次调用内只生成候选/case/阶段条件各一次。"""
    import scripts.exp.r1d_tuning_cases as cases_module

    local = dataclasses.replace(
        campaign,
        paths={**campaign.paths, "root": str(tmp_path / "campaigns")},
    )
    counts = {
        "generate_candidates": 0,
        "build_cases": 0,
        "_phase_conditions": 0,
    }
    originals = {
        name: getattr(cases_module, name)
        for name in counts
    }

    def make_spy(name: str) -> Callable[..., Any]:
        """构造计数 spy：调用真实实现一次并累计次数。"""

        def spy(*args: Any, **kwargs: Any) -> Any:
            counts[name] += 1
            return originals[name](*args, **kwargs)

        return spy

    for name in counts:
        monkeypatch.setattr(cases_module, name, make_spy(name))

    getattr(cases_module, entrypoint)(local, "P0")

    assert counts == {
        "generate_candidates": 1,
        "build_cases": 1,
        "_phase_conditions": 1,
    }


def test_expansion_reloads_changed_inputs_between_calls(
    campaign: CampaignConfig, tmp_path: Path
) -> None:
    """同一逻辑路径的 runtime 文件被改写后，第二次展开必须重新读取。"""
    source = Path(campaign.runtime_path)
    if not source.is_absolute():
        source = REPO_ROOT / source
    runtime_path = tmp_path / "runtime.yaml"
    runtime_payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    runtime_path.write_text(
        yaml.safe_dump(runtime_payload, sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    local = dataclasses.replace(campaign, runtime_path=str(runtime_path))

    first_candidates, first_cases, first_tasks = generate_phase_inputs(
        local, "P0"
    )
    changed = dict(runtime_payload)
    changed["kp"] = [float(value) + 5.0 for value in runtime_payload["kp"]]
    runtime_path.write_text(
        yaml.safe_dump(changed, sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    second_candidates, second_cases, second_tasks = generate_phase_inputs(
        local, "P0"
    )

    assert [candidate.candidate_id for candidate in second_candidates] == [
        candidate.candidate_id for candidate in first_candidates
    ]
    assert [case.case_id for case in second_cases] == [
        case.case_id for case in first_cases
    ]
    assert [task.task_id for task in second_tasks] != [
        task.task_id for task in first_tasks
    ]


def test_materialization_rechecks_decision_before_reuse(
    campaign: CampaignConfig,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """物化复用前必须重新核验上游决策；决策变化时拒绝复用旧产物。"""
    import scripts.exp.r1d_tuning_cases as cases_module

    local = dataclasses.replace(
        campaign,
        paths={**campaign.paths, "root": str(tmp_path / "campaigns")},
    )
    generated = generate_candidates(local)
    selected = {
        mode: next(
            candidate.candidate_id
            for candidate in generated[mode]
            if not candidate.is_baseline
        )
        for mode in ("torque", "position")
    }
    state = {"selected": {mode: [candidate_id] for mode, candidate_id in selected.items()}}

    def fake_decision(
        config: CampaignConfig,
        phase: str,
        *,
        root: Path | None = None,
    ) -> dict[str, list[str]]:
        """返回当前桩决策；篡改 state 后第二次物化必须发现内容变化。"""
        return {
            mode: list(candidate_ids)
            for mode, candidate_ids in state["selected"].items()
        }

    monkeypatch.setattr(
        cases_module, "_decision_selected_for_phase", fake_decision
    )

    first = materialize_campaign(
        local, "P2", selected_candidates=state["selected"]
    )
    assert first["task_count"] > 0
    reused = materialize_campaign(
        local, "P2", selected_candidates=state["selected"]
    )
    assert reused["reused"] is True
    assert reused["content_sha256"] == first["content_sha256"]

    other = next(
        candidate.candidate_id
        for candidate in generated["torque"]
        if not candidate.is_baseline
        and candidate.candidate_id != selected["torque"]
    )
    state["selected"]["torque"] = [other]
    with pytest.raises((MaterializationError, ValueError)):
        materialize_campaign(local, "P2")
