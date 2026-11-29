"""R1D V12 T7 调参的候选、来球 case 与任务生成（T0）。

本模块只做纯 Python 数据生成与配置解析，不创建 MuJoCo 环境；它与
``r1d_tuning_schema``、``r1d_tuning_candidates`` 一起把设计文档中的候选
空间、case seed 分区、P3 物理失配条件、任务身份和 V12 argv 冻结成可审计
的清单。候选生成已拆到纯模块 ``r1d_tuning_candidates``，本模块以同一对象
重导出 ``generate_candidates`` / ``CandidateGenerationError``（兼容 facade，
禁止第二份实现）。

关键约束
--------
- 候选 RNG 固定为 ``default_rng(20261120)``；torque 先生成、position 后生成。
- 每个模式第 0 组是基线；随机候选按**有效配置**去重，直到补足 47 组。
- 所有乘数先展开成绝对值再写入候选/任务文件，运行器不再做乘算。
- R1D 发球几何与 RM65 不同：X/Y 半尺寸交换，中心按 +X 平移；case 生成
  必须使用 R1D 分支后的几何。
- 生成器不依赖候选 RNG 生成来球；同一 ``seed`` 的 case 对所有候选一致。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scripts.exp.r1d_tuning_candidates import (
    CANDIDATE_GENERATOR_VERSION,  # noqa: F401 - 兼容 facade 重导出（同一对象）
    CandidateGenerationError,  # noqa: F401 - 兼容 facade 重导出（同一对象）
    _json_value,
    _validate_resolved_candidate,
    generate_candidates,
    resolve_mode_config,
)
from scripts.exp.r1d_tuning_schema import (
    CASE_SCHEMA_VERSION,
    EVALUATION_CONTRACT_VERSION_V3,
    MODES,
    PHASES,
    TASK_PAYLOAD_FIELDS,
    TASK_PAYLOAD_FIELDS_V3,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    CampaignConfig,
    CandidateSpec,
    CaseSpec,
    PhysicalCondition,
    TaskSpec,
    atomic_write_json,
    atomic_write_text,
    build_task_identity,
    build_task_payload,
    canonical_json,
    code_identity_digest,
    compute_case_id,
    compute_physics_model_hash,
    compute_task_id,
    read_tasks,
    sha256_file,
    sha256_payload,
    task_payload_digest,
    write_tasks,
)

#: 仓库根目录（worktree 根）。
REPO_ROOT = Path(__file__).resolve().parents[2]

#: case 生成器版本；任何公式/采样顺序变化必须递增。
CASE_GENERATOR_VERSION = "r1d_tuning_case_v1"

#: v3 有效物理身份摘要格式（64 位小写 SHA-256 十六进制）。
_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")

#: 网球半径（与 ``src.robot.constants.BALL_RADIUS`` 对齐）。
BALL_RADIUS = 0.033
BALL_GRAVITY = (0.0, 0.0, -9.81)


class CaseGenerationError(RuntimeError):
    """case 生成失败。"""


class PreflightError(RuntimeError):
    """预检发现不可继续的科学/配置错误。"""


class MaterializationError(ValueError):
    """阶段物化记录与既有内容冲突，拒绝覆盖旧产物。"""


# ---------------------------------------------------------------------------
# 有效值导出
# ---------------------------------------------------------------------------


def export_effective_config(config: Any) -> dict[str, Any]:
    """从 ``ResolvedV12Config`` 导出任务身份所需的有效配置快照。

    只保存与科学结果相关的字段；输出路径、CLI 源文件和临时目录不入快照。
    """
    mpc = dict(getattr(config, "mpc_config", {}) or {})
    cost = dict(getattr(config, "cost_config", {}) or {})
    serve = dict(getattr(config, "serve_config", {}) or {})
    scene = dict(getattr(config, "scene_config", {}) or {})
    return {
        "robot_id": getattr(config, "robot_id", None),
        "task_mode": getattr(config, "task_mode", None),
        "actuator_mode": getattr(config, "actuator_mode", None),
        "kp": _json_value(getattr(config, "kp", None)),
        "kd": _json_value(getattr(config, "kd", None)),
        "solver_backend": getattr(config, "solver_backend", None),
        "mpc": {
            "total_horizon": mpc.get("total_horizon"),
            "fixed_horizon": mpc.get("fixed_horizon"),
            "far_threshold": mpc.get("far_threshold"),
            "racket_speed": mpc.get("racket_speed"),
            "target_speed": mpc.get("target_speed"),
            "normal_weight": mpc.get("normal_weight"),
            "no_follow_through": mpc.get("no_follow_through"),
            "follow_through_steps": mpc.get("follow_through_steps"),
            "follow_through_length": mpc.get("follow_through_length"),
            "follow_through_v_terminal": mpc.get(
                "follow_through_v_terminal"
            ),
            "follow_trigger": mpc.get("follow_trigger"),
            "follow_kp": mpc.get("follow_kp"),
            "follow_kd": mpc.get("follow_kd"),
        },
        "cost": {
            "R": cost.get("R"),
            "Q_du": cost.get("Q_du"),
            "Q_p": cost.get("Q_p"),
            "Q_v": cost.get("Q_v"),
        },
        "serve": {
            "serve_box_center": _json_value(serve.get("serve_box_center")),
            "serve_box_halfsize": _json_value(serve.get("serve_box_halfsize")),
            "serve_distance": serve.get("serve_distance"),
            "serve_height": serve.get("serve_height"),
            "ball_speed": serve.get("ball_speed"),
        },
        "scene": {
            "use_bounce": scene.get("use_bounce"),
            "bounce_restitution": scene.get("bounce_restitution"),
            "ball_gravity": _json_value(scene.get("ball_gravity")),
        },
        "target_center": _json_value(getattr(config, "target_center", None)),
        "target_offset": getattr(config, "target_offset", None),
        "workspace_radius": getattr(config, "workspace_radius", None),
        "perception": _json_value(getattr(config, "perception_config", {})),
    }


# ---------------------------------------------------------------------------
# 来球 case 生成
# ---------------------------------------------------------------------------


def _serve_geometry(campaign: CampaignConfig) -> dict[str, Any]:
    """解析 R1D 实际发球几何（不是 RM65 语义值）。"""
    base = campaign.baseline_overrides("torque")
    resolved = resolve_mode_config(campaign, "torque", base, seed=0)
    serve = dict(resolved.serve_config)
    scene = dict(resolved.scene_config)
    target = np.asarray(resolved.target_center, dtype=np.float64)
    distance = float(serve.get("serve_distance", 8.0))
    height = float(serve.get("serve_height", 1.2))
    # resolve_v12_config 返回 RM65 语义；R1D 在 v12_episode 中交换 X/Y。
    rm65_half = np.asarray(
        serve.get("serve_box_halfsize", (4.0, 0.1, 0.15)),
        dtype=np.float64,
    )
    center = (float(target[0] + distance), float(target[1]), height)
    halfsize = (
        float(rm65_half[1]),
        float(rm65_half[0]),
        float(rm65_half[2]),
    )
    shoulder = np.asarray(resolved.target_center, dtype=np.float64)
    return {
        "center": center,
        "halfsize": halfsize,
        "target_center": tuple(float(item) for item in target),
        "target_offset": float(resolved.target_offset),
        "shoulder_pos": tuple(float(item) for item in shoulder),
        "shoulder_pos_source": "workspace_center_proxy",
        "workspace_radius": float(resolved.workspace_radius),
        "ball_speed": float(serve.get("ball_speed", 7.0)),
        "use_bounce": bool(scene.get("use_bounce", True)),
        "bounce_restitution": float(
            scene.get("bounce_restitution", 0.75)
        ),
        "bounce_friction": 0.95,
        "max_retries": int(campaign.case_generator.get("max_retries", 500)),
        "rm65_halfsize": tuple(float(item) for item in rm65_half),
    }


def sample_case_ball(
    *,
    serve_box_center: Sequence[float],
    serve_box_halfsize: Sequence[float],
    target_center: Sequence[float],
    target_offset: float,
    shoulder_pos: Sequence[float],
    workspace_radius: float,
    ball_speed: float,
    use_bounce: bool,
    bounce_restitution: float,
    bounce_friction: float,
    rng: np.random.Generator,
    max_retries: int = 500,
    g: Sequence[float] = BALL_GRAVITY,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """纯 Python 复刻 ``generate_ball_from_serve_box`` 的解析采样。

    与 ``src/tennis/ball.py`` 的区别：不做 MuJoCo 预测验证，因而 T0 不需要
    加载模型；RNG 调用顺序与公式保持一致，便于审计和未来与 T1 对齐。
    """
    g_arr = np.asarray(g, dtype=np.float64)
    tgt = np.asarray(target_center, dtype=np.float64)
    sh_pos = np.asarray(shoulder_pos, dtype=np.float64)
    center = np.asarray(serve_box_center, dtype=np.float64)
    half = np.asarray(serve_box_halfsize, dtype=np.float64)
    gz = float(g_arr[2])
    spd = float(ball_speed)
    if not math.isfinite(spd) or spd <= 0:
        raise CaseGenerationError(f"ball_speed 必须为正有限数：{spd!r}")

    for _attempt in range(max_retries):
        # 保持与原函数一致的随机数消耗顺序：先球速，再击球点。
        _ = rng.uniform(spd, spd)
        p_hit = tgt + rng.uniform(-target_offset, target_offset, size=3)
        p_hit[2] = max(p_hit[2], 0.3)

        d_to_shoulder = float(np.linalg.norm(p_hit - sh_pos))
        dz = float(p_hit[2] - sh_pos[2])
        if (
            d_to_shoulder >= workspace_radius
            or dz <= -0.60
            or dz >= 0.55
        ):
            continue

        p0_xy = center[:2] + rng.uniform(-half[:2], half[:2])
        d_xy_vec = p_hit[:2] - p0_xy
        d_xy = float(np.linalg.norm(d_xy_vec))
        if d_xy < 0.5:
            continue
        v_hat_xy = d_xy_vec / d_xy

        if use_bounce:
            t_total = d_xy / spd
            if t_total < 0.15 or t_total > 2.0:
                continue
            t2_max = min(0.60, (t_total - 0.02) / bounce_friction)
            t2_min = 0.05
            if t2_max <= t2_min:
                continue

            z_lo = float(center[2] - half[2])
            z_hi = float(center[2] + half[2])
            best_t2: float | None = None
            best_p0_z_req: float | None = None
            best_v0_z: float | None = None
            best_p0_z_err = float("inf")
            for _ in range(60):
                t2 = float(rng.uniform(t2_min, t2_max))
                t1 = t_total - bounce_friction * t2
                if t1 <= 0.02:
                    continue
                vz_after = (
                    float(p_hit[2]) - BALL_RADIUS - 0.5 * gz * t2**2
                ) / t2
                if vz_after <= 0.5:
                    continue
                vz_before = -vz_after / bounce_restitution
                if vz_before >= 0.0:
                    continue
                v0_z = vz_before - gz * t1
                p0_z_req = (
                    BALL_RADIUS
                    - v0_z * t1
                    - 0.5 * gz * t1**2
                )
                if p0_z_req < 0.2 or p0_z_req > 4.0:
                    continue
                if v0_z >= 0.2:
                    continue
                z_err = abs(p0_z_req - float(center[2]))
                if z_err < best_p0_z_err:
                    best_p0_z_err = z_err
                    best_t2 = t2
                    best_p0_z_req = p0_z_req
                    best_v0_z = v0_z
            if (
                best_p0_z_req is not None
                and best_v0_z is not None
                and best_t2 is not None
                and z_lo - 1.5 <= best_p0_z_req <= z_hi + 1.5
            ):
                p0 = np.array(
                    [p0_xy[0], p0_xy[1], best_p0_z_req],
                    dtype=np.float64,
                )
                v0 = np.array(
                    [
                        v_hat_xy[0] * spd,
                        v_hat_xy[1] * spd,
                        best_v0_z,
                    ],
                    dtype=np.float64,
                )
                return p0, v0, p_hit
        else:
            p0_z = float(center[2]) + float(
                rng.uniform(-half[2], half[2])
            )
            t_total = d_xy / spd
            if t_total < 0.1 or t_total > 2.0:
                continue
            v0_z = (
                float(p_hit[2]) - p0_z - 0.5 * gz * t_total**2
            ) / t_total
            if abs(v0_z) > 25.0:
                continue
            p0 = np.array([p0_xy[0], p0_xy[1], p0_z], dtype=np.float64)
            v0 = np.array(
                [v_hat_xy[0] * spd, v_hat_xy[1] * spd, v0_z],
                dtype=np.float64,
            )
            return p0, v0, p_hit

    raise CaseGenerationError(
        f"在 {max_retries} 次重试后未找到可行来球："
        f"center={tuple(center)}, half={tuple(half)}, speed={spd}"
    )


def build_cases(campaign: CampaignConfig, phase: str) -> list[CaseSpec]:
    """按阶段 seed 分区生成 case；同 seed 对所有候选一致。"""
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    start, end = campaign.phase_seed_ranges[phase]
    geometry = _serve_geometry(campaign)
    cases: list[CaseSpec] = []
    for seed in range(int(start), int(end) + 1):
        rng = np.random.default_rng(seed)
        p0, v0, p_hit = sample_case_ball(
            serve_box_center=geometry["center"],
            serve_box_halfsize=geometry["halfsize"],
            target_center=geometry["target_center"],
            target_offset=geometry["target_offset"],
            shoulder_pos=geometry["shoulder_pos"],
            workspace_radius=geometry["workspace_radius"],
            ball_speed=geometry["ball_speed"],
            use_bounce=geometry["use_bounce"],
            bounce_restitution=geometry["bounce_restitution"],
            bounce_friction=geometry["bounce_friction"],
            rng=rng,
            max_retries=geometry["max_retries"],
        )
        p0_tuple = tuple(float(item) for item in p0)
        v0_tuple = tuple(float(item) for item in v0)
        p_hit_tuple = tuple(float(item) for item in p_hit)
        noise_protocol = str(campaign.noise_protocol)
        noise_seed = None if noise_protocol == "none" else int(seed) ^ 0x5EED
        case_id = compute_case_id(
            p0_tuple,
            v0_tuple,
            generator_version=CASE_GENERATOR_VERSION,
            noise_protocol=noise_protocol,
            noise_seed=noise_seed,
        )
        cases.append(
            CaseSpec(
                schema_version=CASE_SCHEMA_VERSION,
                case_id=case_id,
                phase=phase,
                seed=int(seed),
                p0=p0_tuple,
                v0=v0_tuple,
                p_hit=p_hit_tuple,
                generator_version=CASE_GENERATOR_VERSION,
                generator={
                    "serve_box_center": list(geometry["center"]),
                    "serve_box_halfsize": list(geometry["halfsize"]),
                    "rm65_semantic_halfsize": list(
                        geometry["rm65_halfsize"]
                    ),
                    "target_center": list(geometry["target_center"]),
                    "target_offset": geometry["target_offset"],
                    "shoulder_pos": list(geometry["shoulder_pos"]),
                    "shoulder_pos_source": geometry[
                        "shoulder_pos_source"
                    ],
                    "workspace_radius": geometry["workspace_radius"],
                    "ball_speed": geometry["ball_speed"],
                    "use_bounce": geometry["use_bounce"],
                    "bounce_restitution": geometry[
                        "bounce_restitution"
                    ],
                    "bounce_friction": geometry["bounce_friction"],
                    "max_retries": geometry["max_retries"],
                },
                noise_protocol=noise_protocol,
                noise_seed=noise_seed,
            )
        )
    return cases


# ---------------------------------------------------------------------------
# 任务生成
# ---------------------------------------------------------------------------


#: 阶段 → 上游阶段；P2–P4 必须消费上游决策。
_PHASE_PREDECESSORS: dict[str, str] = {"P1": "P0", "P2": "P1", "P3": "P2", "P4": "P3"}


def phase_predecessor(phase: str) -> str | None:
    """返回阶段的上游阶段；P0 没有上游，返回 ``None``。"""
    return _PHASE_PREDECESSORS.get(phase)


def campaign_root(campaign: CampaignConfig) -> Path:
    """返回 campaign 根目录 ``<paths.root>/<campaign_id>``。"""
    return REPO_ROOT / campaign.paths["root"] / campaign.campaign_id


def _decision_selected_for_phase(
    campaign: CampaignConfig,
    phase: str,
    *,
    root: Path | None = None,
) -> dict[str, list[str]]:
    """P2–P4：读取并校验上游阶段决策，返回 ``mode → 晋级候选 ID 列表``。

    上游决策必须由门禁/提取器在阶段闭合时写出；缺失、身份不符、任务/证据
    摘要冲突一律拒绝，绝不用“文件存在”占位。校验时同时传入前序任务清单与
    前序全部规范行（``evidence.collect_phase_canonical_rows``），由门禁按真实
    证据摘要重核，而不是只信决策文件里的自述。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P2–P4。
        root: 覆盖 campaign 根目录（默认按配置解析）。

    Returns:
        每个模式的晋级候选 ID 列表；空列表表示该模式停止。

    Raises:
        ValueError: 决策缺失、校验失败或结构不合法。
    """
    predecessor = _PHASE_PREDECESSORS.get(phase)
    if predecessor is None:
        raise ValueError(f"{phase} 没有上游阶段决策")
    resolved_root = campaign_root(campaign) if root is None else Path(root)
    decision_path = (
        resolved_root / campaign.paths["decisions"] / f"{predecessor}.json"
    )
    if not decision_path.is_file():
        raise ValueError(
            f"{phase} 需要已闭合的 {predecessor} 阶段决策：{decision_path}"
        )
    previous_tasks_path = (
        resolved_root / campaign.paths["tasks"] / f"{predecessor}.jsonl"
    )
    has_previous_tasks = previous_tasks_path.is_file()
    previous_tasks = (
        read_tasks(previous_tasks_path) if has_previous_tasks else None
    )
    source_tasks_sha256 = (
        sha256_file(previous_tasks_path) if has_previous_tasks else None
    )
    # 延迟 import：数据生成层只在消费决策时依赖门禁/证据层。
    from scripts.exp import r1d_tuning_evidence as evidence
    from scripts.exp import r1d_tuning_gates as gates

    previous_rows: list[dict[str, Any]] | None = None
    if has_previous_tasks:
        collect_rows = getattr(evidence, "collect_phase_canonical_rows", None)
        if collect_rows is None:
            raise ValueError(
                "P2–P4 决策校验需要 "
                "r1d_tuning_evidence.collect_phase_canonical_rows（证据层未就绪）"
            )
        previous_rows = list(
            collect_rows(
                previous_tasks_path,
                previous_tasks or [],
                campaign_root=resolved_root,
            )
        )
    try:
        decision = gates.validate_phase_decision(
            decision_path,
            campaign_id=campaign.campaign_id,
            source_phase=predecessor,
            source_tasks_sha256=source_tasks_sha256,
            source_tasks=previous_tasks,
            source_rows=previous_rows,
            candidate_meta=None,
            require_source_verification=True,
        )
    except gates.GateError as exc:
        raise ValueError(
            f"{phase} 上游 {predecessor} 决策校验失败：{exc}"
        ) from exc
    raw_selected = decision.get("selected")
    if not isinstance(raw_selected, Mapping):
        raise TypeError(
            f"{phase} 上游决策缺少 selected 映射：{decision_path}"
        )
    selected: dict[str, list[str]] = {}
    for mode in MODES:
        values = raw_selected.get(mode, ())
        if isinstance(values, str) or not isinstance(values, Sequence):
            raise TypeError(
                f"{phase} 上游决策 {mode} selected 不是列表：{values!r}"
            )
        selected[mode] = [str(item) for item in values]
    return selected


def _ensure_selected_matches_decision(
    phase: str,
    given: Mapping[str, Sequence[str]] | None,
    expected: Mapping[str, Sequence[str]],
) -> None:
    """显式传入的晋级候选集合必须与上游决策一致（顺序无关）。"""
    if given is None:
        return
    for mode in MODES:
        supplied = [str(item) for item in given.get(mode, ())]
        if sorted(supplied) != sorted(str(item) for item in expected.get(mode, ())):
            raise ValueError(
                f"{phase} 的 {mode} 晋级候选与上游决策不一致："
                f"{supplied} != {list(expected.get(mode, ()))}"
            )


def _phase_conditions(campaign: CampaignConfig, phase: str) -> list[Any]:
    """返回阶段使用的物理条件：P3 全部，其余只取 nominal。"""
    if phase == "P3":
        return list(campaign.physical_conditions)
    return [
        condition
        for condition in campaign.physical_conditions
        if condition.is_nominal
    ]


@dataclass(frozen=True)
class _PhaseExpansion:
    """一次阶段展开的只读快照：候选、case、条件与计划共用同一结果。

    公开/内部入口在一次调用内只展开一次，再把同一份数据用于计划、任务生成
    与物化，避免重复生成候选、case 与配置解析。字段只读消费，不修改其中
    对象；``plan`` 与 ``expand_phase_plan`` 的公开返回结构保持一致。
    """

    generated: Mapping[str, tuple[CandidateSpec, ...]]
    cases: tuple[CaseSpec, ...]
    conditions: tuple[PhysicalCondition, ...]
    plan: dict[str, Any]


def _expand_phase(
    campaign: CampaignConfig,
    phase: str,
    *,
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
    root: Path | None = None,
) -> _PhaseExpansion:
    """唯一展开规则：把阶段决策展开成确定的候选/case/条件/任务元组全集。

    P0 每模式只跑基线；P1 每模式跑全部 48 个候选；P2–P4 消费上一阶段
    决策：selected 非空时为 ``[baseline] + selected``（去重、保序、baseline
    在前），selected 为空表示该模式停止，严格产生 0 个任务（绝不补
    baseline）。返回的 ``plan["expected_tuples"]`` 是调度器校验任务清单时
    使用的精确多重集；``generated``/``cases``/``conditions`` 与该计划同源，
    供任务生成与物化直接复用。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4。
        selected_candidates: 可选 ``mode → 候选 ID``；P2–P4 传入时必须与
            上游决策集合一致（顺序无关）。
        root: 覆盖 campaign 根目录（P2–P4 读决策用）。

    Returns:
        含同源 ``generated``/``cases``/``conditions``/``plan`` 的展开快照。

    Raises:
        ValueError: 阶段非法、决策缺失/不一致或候选不存在。
    """
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    generated = generate_candidates(campaign)
    baseline_ids = {
        mode: next(
            candidate.candidate_id
            for candidate in generated[mode]
            if candidate.is_baseline
        )
        for mode in MODES
    }
    candidates: dict[str, list[str]] = {}
    if phase == "P0":
        candidates = {mode: [baseline_ids[mode]] for mode in MODES}
    elif phase == "P1":
        candidates = {
            mode: [candidate.candidate_id for candidate in generated[mode]]
            for mode in MODES
        }
    else:
        decision_selected = _decision_selected_for_phase(
            campaign, phase, root=root
        )
        _ensure_selected_matches_decision(
            phase, selected_candidates, decision_selected
        )
        by_mode_ids = {
            mode: {
                candidate.candidate_id for candidate in generated[mode]
            }
            for mode in MODES
        }
        for mode in MODES:
            chosen = [str(item) for item in decision_selected.get(mode, ())]
            if not chosen:
                candidates[mode] = []
                continue
            ordered: list[str] = [baseline_ids[mode]]
            for candidate_id in chosen:
                if candidate_id not in by_mode_ids[mode]:
                    raise ValueError(
                        f"{phase} 的 {mode} 晋级候选不存在：{candidate_id}"
                    )
                if candidate_id not in ordered:
                    ordered.append(candidate_id)
            candidates[mode] = ordered
    cases = build_cases(campaign, phase)
    case_ids = [case.case_id for case in cases]
    conditions = _phase_conditions(campaign, phase)
    condition_ids = [condition.condition_id for condition in conditions]
    if not condition_ids:
        raise ValueError("physical_conditions 缺少 nominal 条件")
    expected_tuples = [
        (mode, candidate_id, case_id, condition_id)
        for mode in MODES
        for candidate_id in candidates[mode]
        for case_id in case_ids
        for condition_id in condition_ids
    ]
    plan: dict[str, Any] = {
        "phase": phase,
        "campaign_id": campaign.campaign_id,
        "candidates": candidates,
        "stopped": {mode: not candidates[mode] for mode in MODES},
        "case_ids": case_ids,
        "condition_ids": condition_ids,
        "expected_tuples": expected_tuples,
        "task_count": len(expected_tuples),
    }
    return _PhaseExpansion(
        generated={mode: tuple(generated[mode]) for mode in MODES},
        cases=tuple(cases),
        conditions=tuple(conditions),
        plan=plan,
    )


def expand_phase_plan(
    campaign: CampaignConfig,
    phase: str,
    *,
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """唯一展开规则的计划入口；单次展开后返回公开计划结构。

    展开顺序与规则见 :func:`_expand_phase`：phase 校验 → 候选生成 →
    阶段决策校验/选参 → case 生成 → 条件选择 → 计划。本函数只返回计划，
    供调度器/测试核对；任务生成与物化走内部展开快照，避免重复计算。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4。
        selected_candidates: 可选 ``mode → 候选 ID``；P2–P4 传入时必须与
            上游决策集合一致（顺序无关）。
        root: 覆盖 campaign 根目录（P2–P4 读决策用）。

    Returns:
        ``{"phase","campaign_id","candidates","stopped","case_ids",
        "condition_ids","expected_tuples","task_count"}``。

    Raises:
        ValueError: 阶段非法、决策缺失/不一致或候选不存在。
    """
    expansion = _expand_phase(
        campaign, phase, selected_candidates=selected_candidates, root=root
    )
    return expansion.plan


def _select_candidates(
    campaign: CampaignConfig,
    phase: str,
    generated: Mapping[str, list[CandidateSpec]],
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, list[CandidateSpec]]:
    """按阶段决定候选集合（薄 wrapper，统一走 :func:`expand_phase_plan`）。"""
    plan = expand_phase_plan(
        campaign, phase, selected_candidates=selected_candidates
    )
    result: dict[str, list[CandidateSpec]] = {}
    for mode in MODES:
        by_id = {candidate.candidate_id: candidate for candidate in generated[mode]}
        selected: list[CandidateSpec] = []
        for candidate_id in plan["candidates"][mode]:
            try:
                selected.append(by_id[candidate_id])
            except KeyError as exc:
                raise ValueError(
                    f"{phase} 的 {mode} 晋级候选不存在：{candidate_id}"
                ) from exc
        result[mode] = selected
    return result


def _format_override_value(value: Any) -> str:
    """把覆盖值格式化为 ``--task-overrides`` 可解析的 YAML/JSON 片段。"""
    value = _json_value(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _build_v12_argv(
    campaign: CampaignConfig,
    *,
    mode: str,
    overrides: Mapping[str, Any],
    seed: int,
    task_id: str,
) -> tuple[str, ...]:
    """构造 V12 子进程 argv；``--output`` 保留 attempt 占位符。"""
    argv: list[str] = [
        "--robot-config",
        campaign.robot_profile_path,
        "--runtime-config",
        campaign.runtime_path,
        "--racket-config",
        campaign.racket_path,
        "--output",
        f"raw/{task_id}/attempt-{{attempt:04d}}",
        "--seed",
        str(int(seed)),
        "--serve-box",
        "--no-plot",
    ]
    if mode == "position":
        argv.append("--position-mode")
    for key in sorted(overrides):
        argv.extend(
            ["--task-overrides", f"{key}={_format_override_value(overrides[key])}"]
        )
    return tuple(argv)


def _physics_files(campaign: CampaignConfig) -> dict[str, Path]:
    """返回物理模型身份涉及的文件路径。"""
    return {
        "scenario": REPO_ROOT / campaign.scenario_path,
        "robot_profile": REPO_ROOT / campaign.robot_profile_path,
        "runtime": REPO_ROOT / campaign.runtime_path,
        "racket": REPO_ROOT / campaign.racket_path,
        "task_config": REPO_ROOT / campaign.task_config_path,
        "robot_model": REPO_ROOT / campaign.robot_model_path,
    }


def _task_effective_physics_hash(
    config: Any,
    physics_condition: Mapping[str, Any],
) -> str:
    """按 worker 同一权威构建路径派生单个任务的执行侧有效物理身份摘要。

    R1-03：v3 任务的 ``effective_physics_hash`` 必须逐任务派生，不能把
    campaign 级物理文件摘要复制给全部任务（campaign 摘要只覆盖输入文件
    内容，不覆盖构建后模型的实际数组）。派生路径与 worker 完全一致：

    1. 真实 ``build_v12_robot(config)`` 构建执行/规划模型；
    2. 用与任务 payload 完全一致的 ``physics_condition`` 构造
       ``PhysicsOverride`` 并应用执行侧覆盖（标称条件同样走该路径——worker
       恒传入 ``PhysicsOverride.from_dict(task.physics_condition)``）；
    3. 取覆盖快照中 ``effective_physics_identity`` 的 ``hash``（含执行/规划
       实际数组、覆盖条件和球物理解析值）。

    Args:
        config: 该 ``(mode, candidate)`` 已解析的 ``ResolvedV12Config``。
        physics_condition: 任务物理条件字典（与写入科学载荷的完全一致）。

    Returns:
        64 位小写十六进制有效物理身份摘要。

    Raises:
        TypeError: 覆盖快照缺少 ``physics_identity`` 映射（内部结构契约破坏）。
        ValueError: 构建/覆盖失败，或身份不可用、hash 不是合法摘要。
    """
    # 延迟 import：数据生成层只在 v3 物化时依赖 MuJoCo 构建链，v2 路径
    # 保持纯数据生成、不构建任何模型。
    from src.sim.episode.physics import PhysicsOverride, apply_physics_override
    from src.sim.robot_adapters.factory import build_v12_robot

    condition = dict(physics_condition)
    # 标称恢复系数必须与 prepare_episode 同源（resolved scene_config）；
    # 否则快照 applied_restitution 会与 worker 执行时不同。
    nominal_restitution = float(
        dict(config.scene_config).get("bounce_restitution", 0.75)
    )
    bundle = build_v12_robot(config)
    snapshot = apply_physics_override(
        bundle,
        PhysicsOverride.from_dict(condition),
        nominal_restitution=nominal_restitution,
        ball_physics=getattr(bundle, "ball_physics", None),
    )
    identity = snapshot.get("physics_identity")
    if not isinstance(identity, Mapping):
        raise TypeError(
            "有效物理身份派生失败：覆盖快照缺少 physics_identity 映射"
            "（内部结构契约破坏）"
        )
    identity_hash = identity.get("hash")
    if (
        not isinstance(identity_hash, str)
        or not _SHA256_PATTERN.fullmatch(identity_hash)
    ):
        raise ValueError(
            "有效物理身份派生失败：快照 hash 不是 64 位小写十六进制："
            f"{identity_hash!r}"
        )
    return identity_hash.lower()


def _build_phase_tasks_from_generated(
    campaign: CampaignConfig,
    phase: str,
    *,
    generated: Mapping[str, Sequence[CandidateSpec]],
    candidates_by_mode: Mapping[str, Sequence[str]],
    cases: Sequence[CaseSpec],
    conditions: Sequence[PhysicalCondition],
) -> list[TaskSpec]:
    """用已生成的候选与已展开的 case/条件物化任务列表（唯一物化内核）。

    本函数是任务物化的确定性内核：输入已生成的候选映射、已校验的候选集、
    case 列表与物理条件列表，输出按 mode → 候选 → case → condition 顺序
    展开的任务。阶段策略（``_expand_phase``）由调用方负责，本函数不读取
    上游决策、不再重复生成候选。

    v2 任务的 ``physics_model_hash`` 与 task_id 逐字节不变（不构建模型）；
    v3 任务的 ``effective_physics_hash`` 逐 (mode, candidate resolved
    config, physics_condition) 用真实构建路径派生（同组合跨 case 复用，
    seed 不参与模型构建），并同时写入科学载荷、task identity 与 task_id。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4（写入任务与身份）。
        generated: 每个模式已生成的候选序列（按生成顺序）。
        candidates_by_mode: 每个模式的候选 ID 序列（已按阶段策略裁剪）。
        cases: 阶段 case 列表。
        conditions: 阶段物理条件对象列表（含 nominal）。

    Returns:
        物化任务列表（顺序 = mode → 候选 → case → condition）。

    Raises:
        ValueError: 候选不存在或 v3 有效物理身份派生失败。
    """
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    by_mode_id = {
        mode: {
            candidate.candidate_id: candidate
            for candidate in generated[mode]
        }
        for mode in MODES
    }
    code_hash = code_identity_digest(campaign.code_identity)
    physics_hash = compute_physics_model_hash(
        file_paths=_physics_files(campaign),
        estimates=campaign.physics_estimates,
    )
    protocol = campaign.evaluation_protocol
    protocol_dict = protocol.to_dict()
    # v3 campaign 的任务在科学载荷中额外绑定执行侧评分合同版本与逐任务
    # 派生的有效物理身份摘要；v2 路径保持旧六字段载荷与旧 task id 逐字节
    # 不变（不受本函数新增的 v3 派生逻辑影响）。
    is_v3 = campaign.task_schema_version == TASK_SCHEMA_VERSION_V3
    task_schema_version = (
        TASK_SCHEMA_VERSION_V3 if is_v3 else TASK_SCHEMA_VERSION_V2
    )
    payload_fields = TASK_PAYLOAD_FIELDS_V3 if is_v3 else TASK_PAYLOAD_FIELDS
    # 同一 (mode, resolved 覆盖, 条件) 的有效物理身份与 case 无关（seed/
    # 输出目录不进入模型构建），跨 case 复用避免重复构建模型。
    identity_cache: dict[tuple[str, str, str], str] = {}

    tasks: list[TaskSpec] = []
    for mode in MODES:
        base_overrides = campaign.baseline_overrides(mode)
        for candidate_id in candidates_by_mode.get(mode, ()):
            candidate = by_mode_id[mode].get(candidate_id)
            if candidate is None:
                raise ValueError(
                    f"{phase} 的 {mode} 晋级候选不存在：{candidate_id}"
                )
            merged = dict(base_overrides)
            merged.update(candidate.overrides)
            resolved = resolve_mode_config(
                campaign,
                mode,
                merged,
                seed=int(cases[0].seed) if cases else 0,
            )
            effective = export_effective_config(resolved)
            # 展开后的覆盖先转 JSON 原生值，随后同时用于载荷摘要与任务字段。
            task_overrides = {
                key: _json_value(value)
                for key, value in sorted(merged.items())
            }
            overrides_key = canonical_json(task_overrides)
            for case in cases:
                ball_initial_state = {
                    "p0": case.p0,
                    "v0": case.v0,
                    "p_hit": case.p_hit,
                }
                for condition in conditions:
                    physics_condition = condition.to_dict()
                    effective_physics_hash: str | None = None
                    if is_v3:
                        cache_key = (
                            mode,
                            overrides_key,
                            canonical_json(physics_condition),
                        )
                        effective_physics_hash = identity_cache.get(
                            cache_key
                        )
                        if effective_physics_hash is None:
                            effective_physics_hash = (
                                _task_effective_physics_hash(
                                    resolved, physics_condition
                                )
                            )
                            identity_cache[cache_key] = (
                                effective_physics_hash
                            )
                    # 生成顺序：科学载荷 → 载荷摘要 → v2/v3 identity →
                    # task_id → argv；argv/输出路径不参与科学摘要。
                    payload = build_task_payload(
                        mode=mode,
                        effective_config=effective,
                        task_overrides=task_overrides,
                        ball_initial_state=ball_initial_state,
                        physics_condition=physics_condition,
                        evaluation_protocol=protocol_dict,
                        schema_version=task_schema_version,
                        evaluation_contract_version=(
                            EVALUATION_CONTRACT_VERSION_V3 if is_v3 else None
                        ),
                        effective_physics_hash=effective_physics_hash,
                    )
                    payload_sha256 = task_payload_digest(
                        payload, payload_fields=payload_fields
                    )
                    identity = build_task_identity(
                        code_identity_hash=code_hash,
                        physics_model_hash=physics_hash,
                        mode=mode,
                        candidate_id=candidate.candidate_id,
                        case_id=case.case_id,
                        physics_condition=condition,
                        evaluation_protocol_hash=protocol.hash,
                        phase=phase,
                        campaign_id=campaign.campaign_id,
                        payload_sha256=payload_sha256,
                        evaluation_contract_version=(
                            EVALUATION_CONTRACT_VERSION_V3 if is_v3 else None
                        ),
                        effective_physics_hash=effective_physics_hash,
                    )
                    task_id = compute_task_id(identity)
                    argv = _build_v12_argv(
                        campaign,
                        mode=mode,
                        overrides=merged,
                        seed=case.seed,
                        task_id=task_id,
                    )
                    tasks.append(
                        TaskSpec(
                            schema_version=task_schema_version,
                            task_id=task_id,
                            campaign_id=campaign.campaign_id,
                            phase=phase,
                            mode=mode,
                            candidate_id=candidate.candidate_id,
                            case_id=case.case_id,
                            physics_condition_id=condition.condition_id,
                            evaluation_protocol_hash=protocol.hash,
                            code_identity_hash=code_hash,
                            physics_model_hash=physics_hash,
                            identity=identity,
                            argv=argv,
                            task_overrides=task_overrides,
                            effective_config=effective,
                            ball_initial_state=ball_initial_state,
                            physics_condition=physics_condition,
                            evaluation_protocol=protocol_dict,
                            inputs={
                                "config": "config.yaml",
                                "candidate": f"candidates/{candidate.candidate_id}.json",
                                "case": f"cases/{case.case_id}.json",
                                "physics": f"physics/{condition.condition_id}.json",
                                "evaluation": "protocol.json",
                            },
                            task_payload_sha256=payload_sha256,
                            evaluation_contract_version=(
                                EVALUATION_CONTRACT_VERSION_V3
                                if is_v3
                                else None
                            ),
                            effective_physics_hash=effective_physics_hash,
                        )
                    )
    return tasks


def build_phase_tasks(
    campaign: CampaignConfig,
    phase: str,
    *,
    candidates_by_mode: Mapping[str, Sequence[str]],
    cases: Sequence[CaseSpec],
    conditions: Sequence[Any],
) -> list[TaskSpec]:
    """把外部给定的候选/case/条件多重集物化为任务列表（公开入口）。

    公开签名与语义保持不变：先校验阶段，再生成一次候选，然后调用唯一
    物化内核 :func:`_build_phase_tasks_from_generated`；本入口不读取上游
    决策、也不展开 case/条件（由调用方传入）。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4（写入任务与身份）。
        candidates_by_mode: 每个模式的候选 ID 序列（已按阶段策略裁剪）。
        cases: 阶段 case 列表。
        conditions: 阶段物理条件对象列表（含 nominal）。

    Returns:
        物化任务列表（顺序 = mode → 候选 → case → condition）。

    Raises:
        ValueError: 阶段非法、候选不存在或 v3 有效物理身份派生失败。
    """
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    generated = generate_candidates(campaign)
    return _build_phase_tasks_from_generated(
        campaign,
        phase,
        generated=generated,
        candidates_by_mode=candidates_by_mode,
        cases=cases,
        conditions=conditions,
    )


def build_tasks(
    campaign: CampaignConfig,
    phase: str,
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
    *,
    root: Path | None = None,
) -> list[TaskSpec]:
    """生成某阶段全部任务；唯一展开规则是 :func:`expand_phase_plan`。

    P0/P1 可直接生成；P2–P4 必须消费已校验的上游阶段决策
    （``root/decisions/{上一阶段}.json``），显式传入的 ``selected_candidates``
    必须与决策一致。空列表模式完全跳过，不补 baseline；P2–P4 允许 0 任务
    （所有模式停止），P0/P1 仍要求非空。

    v3 任务的 ``effective_physics_hash`` 由 :func:`build_phase_tasks` 逐任务
    派生（真实构建路径，不用 campaign 级文件摘要复制）；v2 任务字段与
    task_id 保持历史逐字节不变。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4。
        selected_candidates: 可选的 ``mode → 候选 ID`` 映射；P2–P4 传入时
            必须与上游决策集合相等（顺序无关）。
        root: 覆盖 campaign 根目录（P2–P4 读决策用）。

    Returns:
        按 mode → 候选 → case → condition 顺序展开的任务列表。

    Raises:
        ValueError: 阶段/决策/候选不一致。
        CaseGenerationError: 任务展开与计划不一致或 P0/P1 为空。
    """
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    expansion = _expand_phase(
        campaign, phase, selected_candidates=selected_candidates, root=root
    )
    return _tasks_from_expansion(campaign, phase, expansion)


def _tasks_from_expansion(
    campaign: CampaignConfig,
    phase: str,
    expansion: _PhaseExpansion,
) -> list[TaskSpec]:
    """从单次展开快照派生任务，并集中保留非空与顺序一致性校验。

    ``P0``/``P1`` 必须非空；任务四元组序列必须与同一快照的
    ``plan["expected_tuples"]`` 严格相等（顺序敏感，不做集合化比较）。
    这样所有调用方共享同一次候选/case/条件展开结果，不再重复生成。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4。
        expansion: :func:`_expand_phase` 的展开快照。

    Returns:
        按 mode → 候选 → case → condition 顺序展开的任务列表。

    Raises:
        CaseGenerationError: P0/P1 为空或任务顺序/集合与计划不一致。
    """
    plan = expansion.plan
    if phase in ("P0", "P1") and int(plan["task_count"]) == 0:
        raise CaseGenerationError(f"{phase} 任务展开为空（P0/P1 不允许）")
    tasks = _build_phase_tasks_from_generated(
        campaign,
        phase,
        generated=expansion.generated,
        candidates_by_mode=plan["candidates"],
        cases=expansion.cases,
        conditions=expansion.conditions,
    )
    actual_tuples = [
        (
            task.mode,
            task.candidate_id,
            task.case_id,
            task.physics_condition_id,
        )
        for task in tasks
    ]
    if actual_tuples != [tuple(item) for item in plan["expected_tuples"]]:
        raise CaseGenerationError(
            f"{phase} 任务展开顺序/集合与 expand_phase_plan 不一致"
        )
    return tasks


# ---------------------------------------------------------------------------
# 物化与预检
# ---------------------------------------------------------------------------


def _sha256_text(text: str) -> str:
    """返回 UTF-8 文本的 SHA-256 十六进制摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tasks_text(tasks: Sequence[TaskSpec]) -> str:
    """返回与 :func:`write_tasks` 逐字节一致的 JSONL 文本。"""
    return "\n".join(canonical_json(task.to_dict()) for task in tasks) + (
        "\n" if tasks else ""
    )


def _validate_p0_freeze(campaign: CampaignConfig, root: Path) -> dict[str, Any]:
    """P1 物化前校验 P0 冻结记录（``gates.validate_freeze`` 通过）。

    按 R1 合同使用新签名：同时传入 campaign 与 campaign_root，并启用
    ``verify_current=True``，由门禁重算代码身份/fixed input manifest/
    candidate manifest，不只核对文件存在。
    """
    freeze_path = Path(root) / campaign.paths["reports"] / "freeze.json"
    if not freeze_path.is_file():
        raise ValueError(f"P1 物化需要 P0 冻结记录：{freeze_path}")
    # 延迟 import：冻结记录由 S3 门禁维护，数据生成层不在 import 期依赖它。
    from scripts.exp import r1d_tuning_gates as gates

    try:
        return gates.validate_freeze(
            freeze_path,
            campaign_id=campaign.campaign_id,
            campaign=campaign,
            campaign_root=Path(root),
            repo_root=REPO_ROOT,
            verify_current=True,
        )
    except gates.GateError as exc:
        raise ValueError(f"P0 冻结记录未通过校验：{exc}") from exc


def _read_materialization(path: Path) -> dict[str, Any]:
    """读取既有物化记录；损坏时明确失败，不静默重建。"""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MaterializationError(
            f"物化记录无法解析：{path}：{exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise MaterializationError(f"物化记录不是 JSON 对象：{path}")
    return payload


def _materialize_locked(
    campaign: CampaignConfig,
    phase: str,
    root: Path,
    *,
    selected_candidates: Mapping[str, Sequence[str]] | None,
) -> dict[str, Any]:
    """物化主体：先校验冻结/决策，再单次展开，最后按内容摘要做幂等判定。

    P1 的 P0 冻结校验仍最先执行；随后只用一份展开快照同时派生任务、
    候选与 case，内容摘要确定之后才判断是否复用既有物化记录。写入
    manifest 的条件列表仍是 campaign 全部物理条件，与任务使用的阶段条件
    保持区分。
    """
    if phase == "P1":
        _validate_p0_freeze(campaign, root)
    expansion = _expand_phase(
        campaign, phase, selected_candidates=selected_candidates, root=root
    )
    tasks = _tasks_from_expansion(campaign, phase, expansion)
    generated = expansion.generated
    cases = expansion.cases

    tasks_path = root / campaign.paths["tasks"] / f"{phase}.jsonl"
    candidate_ids = {
        mode: [candidate.candidate_id for candidate in generated[mode]]
        for mode in MODES
    }
    case_ids = [case.case_id for case in cases]
    condition_ids = [
        condition.condition_id for condition in campaign.physical_conditions
    ]
    content: dict[str, Any] = {
        "schema": "r1d_tuning_materialized_v1",
        "campaign_id": campaign.campaign_id,
        "phase": phase,
        "tasks_sha256": _sha256_text(_tasks_text(tasks)),
        "candidate_ids": candidate_ids,
        "case_ids": case_ids,
        "condition_ids": condition_ids,
        "task_count": len(tasks),
    }
    content_sha256 = sha256_payload(content)
    materialization = {**content, "content_sha256": content_sha256}
    materialization_path = (
        root / "manifests" / f"{phase}.materialized.json"
    )

    if materialization_path.is_file():
        existing = _read_materialization(materialization_path)
        if existing.get("content_sha256") != content_sha256:
            raise MaterializationError(
                f"{phase} 物化记录已存在且内容不同，拒绝覆盖旧 tasks/"
                f"cases/candidates：{materialization_path}"
            )
        # 幂等复用：不重写 tasks/cases/candidates/协议/配置。
        return {
            "root": str(root),
            "tasks_path": str(tasks_path),
            "task_count": int(existing.get("task_count", len(tasks))),
            "candidate_count": {
                mode: len(candidate_ids[mode]) for mode in MODES
            },
            "case_count": len(case_ids),
            "manifest": existing,
            "materialization_path": str(materialization_path),
            "content_sha256": content_sha256,
            "reused": True,
        }

    # 首次物化：只在内容摘要确定后创建目录和写文件。
    for key in (
        "candidates",
        "cases",
        "tasks",
        "raw",
        "decisions",
        "reports",
        "physics",
    ):
        (root / campaign.paths[key]).mkdir(parents=True, exist_ok=True)
    materialization_path.parent.mkdir(parents=True, exist_ok=True)
    candidates_dir = root / campaign.paths["candidates"]
    cases_dir = root / campaign.paths["cases"]
    physics_dir = root / campaign.paths["physics"]
    for mode in MODES:
        for candidate in generated[mode]:
            atomic_write_json(
                candidates_dir / f"{candidate.candidate_id}.json",
                candidate.to_dict(),
            )
    for case in cases:
        atomic_write_json(cases_dir / f"{case.case_id}.json", case.to_dict())
    for condition in campaign.physical_conditions:
        atomic_write_json(
            physics_dir / f"{condition.condition_id}.json",
            condition.to_dict(),
        )
    atomic_write_json(
        root / "protocol.json", campaign.evaluation_protocol.to_dict()
    )
    atomic_write_text(
        root / "config.yaml",
        yaml.safe_dump(
            campaign.to_dict(),
            sort_keys=True,
            allow_unicode=True,
        ),
    )
    task_count = write_tasks(tasks_path, tasks)

    # 阶段物化记录：该阶段任务集合的不可变承诺（旧记录绝不覆写）。
    atomic_write_json(materialization_path, materialization)
    # 兼容旧入口：manifest.json 保留最新一次物化的摘要。
    legacy_manifest = {
        "schema": "r1d_tuning_materialized_v1",
        "campaign_id": campaign.campaign_id,
        "phase": phase,
        "candidate_count": {
            mode: len(candidate_ids[mode]) for mode in MODES
        },
        "case_count": len(cases),
        "task_count": task_count,
        "candidate_ids": candidate_ids,
        "case_ids": case_ids,
        "physical_condition_ids": condition_ids,
        "tasks_path": str(tasks_path.relative_to(root)),
        "materialization_path": str(
            materialization_path.relative_to(root)
        ),
        "content_sha256": content_sha256,
    }
    atomic_write_json(root / "manifest.json", legacy_manifest)
    return {
        "root": str(root),
        "tasks_path": str(tasks_path),
        "task_count": task_count,
        "candidate_count": {
            mode: len(candidate_ids[mode]) for mode in MODES
        },
        "case_count": len(cases),
        "manifest": legacy_manifest,
        "materialization_path": str(materialization_path),
        "content_sha256": content_sha256,
        "reused": False,
    }


def materialize_campaign(
    campaign: CampaignConfig,
    phase: str,
    *,
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """把候选、case、物理条件、协议和任务清单写入 campaign 根目录。

    物化是幂等的：``manifests/{phase}.materialized.json`` 记录内容摘要
    ``content_sha256``；相同内容复用既有产物（不重写任务/候选文件），
    内容不同则抛 :class:`MaterializationError`，绝不覆盖旧产物。

    P1 要求 P0 冻结记录通过 ``gates.validate_freeze``；P2–P4 必须消费
    已校验的上游门禁决策（见 :func:`build_tasks`）。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4。
        selected_candidates: 可选 ``mode → 候选 ID``；P2–P4 必须与决策一致。

    Returns:
        含 ``root`` / ``tasks_path`` / ``task_count`` / ``candidate_count`` /
        ``case_count`` / ``manifest`` / ``materialization_path`` /
        ``content_sha256`` / ``reused`` 的字典。

    Raises:
        ValueError: 阶段非法或上游冻结/决策校验失败。
        MaterializationError: 既有物化记录内容不同或损坏。
    """
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    root = campaign_root(campaign)
    return _materialize_locked(
        campaign,
        phase,
        root,
        selected_candidates=selected_candidates,
    )


def preflight(campaign: CampaignConfig) -> dict[str, Any]:
    """检查候选空间、基线代价、case 确定性与 R1D 发球几何。

    Returns:
        ``{"ok": bool, "errors": [...], "warnings": [...], "summary": {...}}``。
    """
    errors: list[str] = []
    warnings: list[str] = []
    generated = generate_candidates(campaign)

    for mode in MODES:
        candidates = generated[mode]
        expected = int(campaign.candidate_generator.get("count_per_mode", 48))
        if len(candidates) != expected:
            errors.append(f"{mode} 候选数 {len(candidates)} != {expected}")
        ids = [candidate.candidate_id for candidate in candidates]
        if len(ids) != len(set(ids)):
            errors.append(f"{mode} 候选 ID 不唯一")
        if not candidates or not candidates[0].is_baseline:
            errors.append(f"{mode} 第 0 组不是基线")
        baseline_cost = dict(
            resolve_mode_config(
                campaign,
                mode,
                campaign.baseline_overrides(mode),
                seed=0,
            ).cost_config
        )
        for key in ("R", "Q_du"):
            value = float(baseline_cost.get(key, 0.0))
            if value <= 0.0:
                errors.append(
                    f"{mode} 基线 cost.{key}={value!r}；乘法候选无法形成不同值"
                )
        for candidate in candidates:
            try:
                merged = campaign.baseline_overrides(mode)
                merged.update(candidate.overrides)
                _validate_resolved_candidate(
                    campaign, mode, merged, seed=0
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    f"{mode}/{candidate.candidate_id} 预检失败：{exc}"
                )

    try:
        cases_a = build_cases(campaign, "P0")
        cases_b = build_cases(campaign, "P0")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"P0 case 生成失败：{exc}")
        cases_a = []
        cases_b = []
    if cases_a and cases_b:
        if canonical_json([case.to_dict() for case in cases_a]) != canonical_json(
            [case.to_dict() for case in cases_b]
        ):
            errors.append("同一 seed 的 case 生成不可复现")
        if len(cases_a) != 50:
            errors.append(f"P0 case 数 {len(cases_a)} != 50")
        ids = [case.case_id for case in cases_a]
        if len(ids) != len(set(ids)):
            errors.append("P0 case ID 不唯一")
        geometry = cases_a[0].generator
        expected_center = [-3.75, -0.9, 1.2]
        expected_half = [0.1, 4.0, 0.15]
        if not np.allclose(geometry["serve_box_center"], expected_center):
            warnings.append(
                "R1D 发球中心与设计预期不同："
                f"{geometry['serve_box_center']} != {expected_center}"
            )
        if not np.allclose(geometry["serve_box_halfsize"], expected_half):
            errors.append(
                "R1D 发球半尺寸错误："
                f"{geometry['serve_box_halfsize']} != {expected_half}"
            )
        for case in cases_a:
            if not all(math.isfinite(item) for item in (*case.p0, *case.v0)):
                errors.append(f"{case.case_id} 含非有限 p0/v0")
                break

    summary = {
        "candidate_count": {
            mode: len(generated[mode]) for mode in MODES
        },
        "case_count_P0": len(cases_a),
        "physical_condition_count": len(campaign.physical_conditions),
        "evaluation_protocol_hash": campaign.evaluation_protocol.hash,
        "campaign_id": campaign.campaign_id,
    }
    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
    }


def assert_preflight(campaign: CampaignConfig) -> dict[str, Any]:
    """运行预检；有任何 error 时抛 ``PreflightError``。"""
    report = preflight(campaign)
    if not report["ok"]:
        raise PreflightError("；".join(report["errors"]))
    return report


# ---------------------------------------------------------------------------
# 便捷入口
# ---------------------------------------------------------------------------


def generate_phase_inputs(
    campaign: CampaignConfig,
    phase: str,
    *,
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
) -> tuple[list[CandidateSpec], list[CaseSpec], list[TaskSpec]]:
    """返回 ``(candidates, cases, tasks)``；三者共用同一份展开计划。

    展开规则唯一来源是 :func:`expand_phase_plan`；本函数只负责把计划解析成
    具体数据对象，并核对 ``build_tasks`` 与计划完全一致，避免物化/预检/运行器
    各自推出不同任务集合。

    Args:
        campaign: 冻结 campaign 配置。
        phase: P0–P4。
        selected_candidates: 可选的 ``mode → 候选 ID``；P2–P4 须与决策一致。

    Returns:
        ``(按计划顺序展平的候选, 阶段 case 列表, 任务列表)``。

    Raises:
        CaseGenerationError: 任务展开与计划不一致。
        ValueError: 阶段/决策/候选不一致。
    """
    expansion = _expand_phase(
        campaign, phase, selected_candidates=selected_candidates
    )
    plan = expansion.plan
    by_mode_id = {
        mode: {
            candidate.candidate_id: candidate
            for candidate in expansion.generated[mode]
        }
        for mode in MODES
    }
    candidates: list[CandidateSpec] = [
        by_mode_id[mode][candidate_id]
        for mode in MODES
        for candidate_id in plan["candidates"][mode]
    ]
    tasks = _tasks_from_expansion(campaign, phase, expansion)
    return candidates, list(expansion.cases), tasks
