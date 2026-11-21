"""R1D V12 T7 调参的候选、来球 case 与任务生成（T0）。

本模块只做纯 Python 数据生成与配置解析，不创建 MuJoCo 环境；它与
``r1d_tuning_schema`` 一起把设计文档中的候选空间、case seed 分区、P3
物理失配条件、任务身份和 V12 argv 冻结成可审计的清单。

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

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from scripts.exp.r1d_tuning_schema import (
    CANDIDATE_SCHEMA_VERSION,
    CASE_SCHEMA_VERSION,
    MODES,
    PHASES,
    CampaignConfig,
    CandidateSpec,
    CaseSpec,
    TaskSpec,
    atomic_write_json,
    atomic_write_text,
    build_task_identity,
    canonical_json,
    code_identity_digest,
    compute_candidate_id,
    compute_case_id,
    compute_physics_model_hash,
    compute_task_id,
    write_tasks,
)
from src.sim.v12_config import _OVERRIDE_VALIDATORS, resolve_v12_config

#: 仓库根目录（worktree 根）。
REPO_ROOT = Path(__file__).resolve().parents[2]

#: 生成器版本；任何公式/采样顺序变化必须递增。
CANDIDATE_GENERATOR_VERSION = "r1d_tuning_candidate_v1"
CASE_GENERATOR_VERSION = "r1d_tuning_case_v1"

#: 网球半径（与 ``src.robot.constants.BALL_RADIUS`` 对齐）。
BALL_RADIUS = 0.033
BALL_GRAVITY = (0.0, 0.0, -9.81)

#: 候选空间（设计 §5）；顺序即 RNG 抽取顺序，不得重排。
TORQUE_SPEEDS = (1.0, 1.5, 2.0, 2.5, 3.0)
POSITION_SPEEDS = (0.75, 1.0, 1.25, 1.5, 1.8)
NORMAL_WEIGHTS = (0.0, 5.0e3, 5.0e4, 5.0e5)
R_MULTIPLIERS = (0.5, 1.0, 2.0, 4.0)
Q_DU_MULTIPLIERS = (1.0, 2.0, 4.0, 8.0)
FOLLOW_KP = (100.0, 200.0, 300.0)
FOLLOW_KD = (20.0, 40.0, 60.0)
FOLLOW_LENGTHS = (0.04, 0.08, 0.12)
FOLLOW_STEPS = 80
FOLLOW_V_TERMINAL = 0.0
FOLLOW_TRIGGER = "planned"
SHOULDER_KP_SCALES = (0.75, 1.0, 1.25)
SHOULDER_KD_RATIOS = (0.75, 1.0, 1.5)
WRIST_KP_SCALES = (0.5, 0.75, 1.0, 1.25)
WRIST_KD_RATIOS = (1.0, 1.5, 2.0)


class CandidateGenerationError(RuntimeError):
    """候选生成失败。"""


class CaseGenerationError(RuntimeError):
    """case 生成失败。"""


class PreflightError(RuntimeError):
    """预检发现不可继续的科学/配置错误。"""


# ---------------------------------------------------------------------------
# 配置解析与有效值导出
# ---------------------------------------------------------------------------


def _json_value(value: Any) -> Any:
    """把 NumPy/元组转换为 JSON 原生值。"""
    if isinstance(value, np.ndarray):
        return [_json_value(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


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


def resolve_mode_config(
    campaign: CampaignConfig,
    mode: str,
    overrides: Mapping[str, Any],
    *,
    seed: int = 42,
    output: str = "results/_r1d_tuning_t0",
) -> Any:
    """用 campaign 的固定文件路径解析某模式的完整 V12 配置。

    不把 ``configs/r1d_v12.yaml`` 当作 ``sim_task_config`` 传入；它是 R1D
    overlay，由 ``_select_robot`` 按 robot profile 自动加载。
    """
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode!r}")
    merged = campaign.baseline_overrides(mode)
    merged.update(overrides)
    namespace = argparse.Namespace(
        robot_config=campaign.robot_profile_path,
        runtime_config=campaign.runtime_path,
        racket_config=campaign.racket_path,
        task_overrides={str(key): _json_value(value) for key, value in merged.items()},
        position_mode=(mode == "position"),
        seed=int(seed),
        output=output,
        serve_box=True,
        ball_speed=7.0,
    )
    explicit = [
        "robot_config",
        "runtime_config",
        "racket_config",
        "task_overrides",
        "position_mode",
        "seed",
        "output",
        "serve_box",
        "ball_speed",
    ]
    return resolve_v12_config(namespace, explicit)


def _validate_override_keys(overrides: Mapping[str, Any]) -> None:
    """确认所有覆盖键都在 V12 白名单内。"""
    unknown = [key for key in overrides if key not in _OVERRIDE_VALIDATORS]
    if unknown:
        raise CandidateGenerationError(
            f"候选包含未注册的 task_overrides 键：{unknown}"
        )


def _validate_resolved_candidate(
    campaign: CampaignConfig,
    mode: str,
    merged_overrides: Mapping[str, Any],
    *,
    seed: int,
) -> Any:
    """解析并校验候选确实进入执行/规划配置。"""
    _validate_override_keys(merged_overrides)
    try:
        resolved = resolve_mode_config(
            campaign, mode, merged_overrides, seed=seed
        )
    except Exception as exc:
        raise CandidateGenerationError(
            f"{mode} 候选解析失败：{exc}"
        ) from exc
    if resolved.actuator_mode != mode:
        raise CandidateGenerationError(
            f"{mode} 候选解析后 actuator_mode={resolved.actuator_mode!r}"
        )
    if mode == "position":
        kp = np.asarray(resolved.kp, dtype=np.float64)
        kd = np.asarray(resolved.kd, dtype=np.float64)
        if kp.shape != (7,) or kd.shape != (7,):
            raise CandidateGenerationError(
                f"position kp/kd 必须是 7 维，实际 {kp.shape}/{kd.shape}"
            )
    mpc = dict(resolved.mpc_config)
    if mode == "torque" and not bool(mpc.get("no_follow_through")):
        if int(mpc.get("follow_through_steps", 0)) != FOLLOW_STEPS:
            raise CandidateGenerationError(
                "torque 开启随挥时 follow_through_steps 必须为 80"
            )
        if float(mpc.get("follow_through_v_terminal", 0.0)) != 0.0:
            raise CandidateGenerationError(
                "torque 开启随挥时 follow_through_v_terminal 必须为 0.0"
            )
    return resolved


def _control_identity(
    mode: str,
    overrides: Mapping[str, Any],
    *,
    resolved: Any | None = None,
) -> dict[str, Any]:
    """从展开后的绝对覆盖构造候选身份（只含被搜索的控制参数）。"""
    if mode == "torque":
        no_follow = bool(overrides.get("mpc.no_follow_through", True))
        identity: dict[str, Any] = {
            "racket_speed": float(overrides["mpc.racket_speed"]),
            "target_speed": float(overrides["mpc.target_speed"]),
            "normal_weight": float(overrides["mpc.normal_weight"]),
            "R": float(overrides["cost.R"]),
            "Q_du": float(overrides["cost.Q_du"]),
            "no_follow_through": no_follow,
        }
        if not no_follow:
            if resolved is None:
                raise CandidateGenerationError(
                    "torque 随挥候选缺少解析后配置"
                )
            mpc = dict(resolved.mpc_config)
            identity.update(
                {
                    "follow_kp": float(mpc["follow_kp"]),
                    "follow_kd": float(mpc["follow_kd"]),
                    "follow_through_length": float(
                        mpc["follow_through_length"]
                    ),
                    "follow_through_steps": int(mpc["follow_through_steps"]),
                    "follow_through_v_terminal": float(
                        mpc["follow_through_v_terminal"]
                    ),
                    "follow_trigger": str(mpc["follow_trigger"]),
                }
            )
        return identity

    if mode == "position":
        if resolved is None:
            raise CandidateGenerationError("position 候选缺少解析后配置")
        return {
            "racket_speed": float(overrides["mpc.racket_speed"]),
            "target_speed": float(overrides["mpc.target_speed"]),
            "normal_weight": float(overrides["mpc.normal_weight"]),
            "R": float(overrides["cost.R"]),
            "Q_du": float(overrides["cost.Q_du"]),
            "kp": [float(item) for item in np.asarray(resolved.kp)],
            "kd": [float(item) for item in np.asarray(resolved.kd)],
        }

    raise CandidateGenerationError(f"未知模式：{mode!r}")


# ---------------------------------------------------------------------------
# 候选生成
# ---------------------------------------------------------------------------


def _draw_torque(
    rng: np.random.Generator,
    baseline: Any,
) -> tuple[dict[str, Any], bool]:
    """按设计 §5 的顺序抽取一个 torque 候选。"""
    base_cost = dict(baseline.cost_config)
    speed = float(rng.choice(TORQUE_SPEEDS))
    normal = float(rng.choice(NORMAL_WEIGHTS))
    control_r = float(base_cost["R"]) * float(rng.choice(R_MULTIPLIERS))
    control_du = float(base_cost["Q_du"]) * float(rng.choice(Q_DU_MULTIPLIERS))
    follow_enabled = bool(rng.integers(0, 2))
    overrides: dict[str, Any] = {
        "mpc.racket_speed": speed,
        "mpc.target_speed": speed,
        "mpc.normal_weight": normal,
        "cost.R": control_r,
        "cost.Q_du": control_du,
        "mpc.no_follow_through": not follow_enabled,
    }
    if follow_enabled:
        overrides.update(
            {
                "mpc.follow_kp": float(rng.choice(FOLLOW_KP)),
                "mpc.follow_kd": float(rng.choice(FOLLOW_KD)),
                "mpc.follow_through_length": float(
                    rng.choice(FOLLOW_LENGTHS)
                ),
                "mpc.follow_through_steps": FOLLOW_STEPS,
                "mpc.follow_through_v_terminal": FOLLOW_V_TERMINAL,
                "mpc.follow_trigger": FOLLOW_TRIGGER,
            }
        )
    return overrides, follow_enabled


def _draw_position(
    rng: np.random.Generator,
    baseline: Any,
) -> dict[str, Any]:
    """按设计 §5 的顺序抽取一个 position 候选。"""
    base_cost = dict(baseline.cost_config)
    base_kp = np.asarray(baseline.kp, dtype=np.float64)
    base_kd = np.asarray(baseline.kd, dtype=np.float64)
    speed = float(rng.choice(POSITION_SPEEDS))
    normal = float(rng.choice(NORMAL_WEIGHTS))
    control_r = float(base_cost["R"]) * float(rng.choice(R_MULTIPLIERS))
    control_du = float(base_cost["Q_du"]) * float(rng.choice(Q_DU_MULTIPLIERS))
    shoulder_kp_scale = float(rng.choice(SHOULDER_KP_SCALES))
    shoulder_kd_ratio = float(rng.choice(SHOULDER_KD_RATIOS))
    wrist_kp_scale = float(rng.choice(WRIST_KP_SCALES))
    wrist_kd_ratio = float(rng.choice(WRIST_KD_RATIOS))

    kp = np.concatenate(
        [
            base_kp[:4] * shoulder_kp_scale,
            base_kp[4:] * wrist_kp_scale,
        ]
    )
    kd = base_kd.copy()
    kd[:4] = base_kd[:4] * math.sqrt(shoulder_kp_scale) * shoulder_kd_ratio
    kd[4:] = base_kd[4:] * wrist_kd_ratio
    return {
        "mpc.racket_speed": speed,
        "mpc.target_speed": speed,
        "mpc.normal_weight": normal,
        "cost.R": control_r,
        "cost.Q_du": control_du,
        "actuator.kp": [float(item) for item in kp],
        "actuator.kd": [float(item) for item in kd],
    }


def generate_candidates(
    campaign: CampaignConfig,
) -> dict[str, list[CandidateSpec]]:
    """生成两模式各 48 个候选；第 0 组为基线。"""
    seed = int(campaign.candidate_generator.get("seed", 20261120))
    count = int(campaign.candidate_generator.get("count_per_mode", 48))
    random_count = count - 1
    if random_count < 0:
        raise CandidateGenerationError("count_per_mode 必须为正")

    rng = np.random.default_rng(seed)
    result: dict[str, list[CandidateSpec]] = {}
    for mode in MODES:
        base_overrides = campaign.baseline_overrides(mode)
        base_resolved = _validate_resolved_candidate(
            campaign, mode, base_overrides, seed=0
        )
        base_control = _control_identity(
            mode, base_overrides, resolved=base_resolved
        )
        baseline = CandidateSpec(
            schema_version=CANDIDATE_SCHEMA_VERSION,
            candidate_id=compute_candidate_id(mode, base_control),
            mode=mode,
            ordinal=0,
            is_baseline=True,
            overrides={},
            control_identity=base_control,
            generator_version=CANDIDATE_GENERATOR_VERSION,
            follow_enabled=(
                None
                if mode == "position"
                else not bool(base_overrides.get("mpc.no_follow_through", True))
            ),
            notes="第 0 组：原 T7 控制参数",
        )
        candidates = [baseline]
        seen = {baseline.candidate_id}
        attempts = 0
        while len(candidates) < count:
            attempts += 1
            if attempts > 20_000:
                raise CandidateGenerationError(
                    f"{mode} 候选去重后无法补足 {random_count} 组"
                )
            if mode == "torque":
                candidate_overrides, follow_enabled = _draw_torque(
                    rng, base_resolved
                )
            else:
                candidate_overrides = _draw_position(rng, base_resolved)
                follow_enabled = None
            merged = dict(base_overrides)
            merged.update(candidate_overrides)
            # 设计预检：配置本身不可解析时直接失败，不静默丢样本。
            resolved = _validate_resolved_candidate(
                campaign, mode, merged, seed=0
            )
            control = _control_identity(
                mode, merged, resolved=resolved
            )
            candidate_id = compute_candidate_id(mode, control)
            if candidate_id in seen:
                continue
            seen.add(candidate_id)
            candidates.append(
                CandidateSpec(
                    schema_version=CANDIDATE_SCHEMA_VERSION,
                    candidate_id=candidate_id,
                    mode=mode,
                    ordinal=len(candidates),
                    is_baseline=False,
                    overrides=candidate_overrides,
                    control_identity=control,
                    generator_version=CANDIDATE_GENERATOR_VERSION,
                    follow_enabled=follow_enabled,
                    notes="由 default_rng(20261120) 独立均匀抽取",
                )
            )
        result[mode] = candidates
    return result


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


def _select_candidates(
    campaign: CampaignConfig,
    phase: str,
    generated: Mapping[str, list[CandidateSpec]],
    selected_candidates: Mapping[str, Sequence[str]] | None,
) -> dict[str, list[CandidateSpec]]:
    """按阶段决定候选集合；P2–P4 必须显式传入晋级结果。"""
    if phase == "P0":
        return {
            mode: [candidate for candidate in generated[mode] if candidate.is_baseline]
            for mode in MODES
        }
    if phase == "P1":
        return {mode: list(generated[mode]) for mode in MODES}
    if selected_candidates is None:
        raise ValueError(
            f"{phase} 需要上一阶段晋级结果 selected_candidates"
        )
    result: dict[str, list[CandidateSpec]] = {}
    for mode in MODES:
        by_id = {candidate.candidate_id: candidate for candidate in generated[mode]}
        baseline = next(
            candidate for candidate in generated[mode] if candidate.is_baseline
        )
        ids = list(selected_candidates.get(mode, ()))
        if baseline.candidate_id not in ids:
            ids.insert(0, baseline.candidate_id)
        selected: list[CandidateSpec] = []
        for candidate_id in ids:
            try:
                selected.append(by_id[candidate_id])
            except KeyError as exc:
                raise ValueError(
                    f"{phase} 的 {mode} 晋级候选不存在：{candidate_id}"
                ) from exc
        if not selected:
            raise ValueError(f"{phase} 的 {mode} 没有候选")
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


def build_tasks(
    campaign: CampaignConfig,
    phase: str,
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
) -> list[TaskSpec]:
    """生成某阶段全部任务；P0/P1 可直接生成，P2–P4 需晋级结果。"""
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    generated = generate_candidates(campaign)
    selected = _select_candidates(
        campaign, phase, generated, selected_candidates
    )
    cases = build_cases(campaign, phase)
    conditions = (
        list(campaign.physical_conditions)
        if phase == "P3"
        else [
            condition
            for condition in campaign.physical_conditions
            if condition.is_nominal
        ]
    )
    if not conditions:
        raise ValueError("physical_conditions 缺少 nominal 条件")

    code_hash = code_identity_digest(campaign.code_identity)
    physics_hash = compute_physics_model_hash(
        file_paths=_physics_files(campaign),
        estimates=campaign.physics_estimates,
    )
    protocol = campaign.evaluation_protocol

    tasks: list[TaskSpec] = []
    for mode in MODES:
        base_overrides = campaign.baseline_overrides(mode)
        for candidate in selected[mode]:
            merged = dict(base_overrides)
            merged.update(candidate.overrides)
            resolved = resolve_mode_config(
                campaign,
                mode,
                merged,
                seed=int(cases[0].seed) if cases else 0,
            )
            effective = export_effective_config(resolved)
            for case in cases:
                for condition in conditions:
                    identity = build_task_identity(
                        code_identity_hash=code_hash,
                        physics_model_hash=physics_hash,
                        mode=mode,
                        candidate_id=candidate.candidate_id,
                        case_id=case.case_id,
                        physics_condition=condition,
                        evaluation_protocol_hash=protocol.hash,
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
                            schema_version="r1d_tuning_task_v1",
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
                            task_overrides={
                                key: _json_value(value)
                                for key, value in sorted(merged.items())
                            },
                            effective_config=effective,
                            ball_initial_state={
                                "p0": case.p0,
                                "v0": case.v0,
                                "p_hit": case.p_hit,
                            },
                            physics_condition=condition.to_dict(),
                            evaluation_protocol=protocol.to_dict(),
                            inputs={
                                "config": "config.yaml",
                                "candidate": f"candidates/{candidate.candidate_id}.json",
                                "case": f"cases/{case.case_id}.json",
                                "physics": f"physics/{condition.condition_id}.json",
                                "evaluation": "protocol.json",
                            },
                        )
                    )
    return tasks


# ---------------------------------------------------------------------------
# 物化与预检
# ---------------------------------------------------------------------------


def materialize_campaign(
    campaign: CampaignConfig,
    phase: str,
    *,
    selected_candidates: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """把候选、case、物理条件、协议和任务清单写入 campaign 根目录。"""
    root = REPO_ROOT / campaign.paths["root"] / campaign.campaign_id
    for key in ("candidates", "cases", "tasks", "raw", "decisions", "reports", "physics"):
        (root / campaign.paths[key]).mkdir(parents=True, exist_ok=True)

    generated = generate_candidates(campaign)
    cases = build_cases(campaign, phase)
    tasks = build_tasks(
        campaign, phase, selected_candidates=selected_candidates
    )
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
    atomic_write_json(root / "protocol.json", campaign.evaluation_protocol.to_dict())
    atomic_write_text(
        root / "config.yaml",
        yaml.safe_dump(
            campaign.to_dict(),
            sort_keys=True,
            allow_unicode=True,
        ),
    )

    tasks_path = root / campaign.paths["tasks"] / f"{phase}.jsonl"
    task_count = write_tasks(tasks_path, tasks)
    manifest = {
        "schema": "r1d_tuning_materialized_v1",
        "campaign_id": campaign.campaign_id,
        "phase": phase,
        "candidate_count": {
            mode: len(generated[mode]) for mode in MODES
        },
        "case_count": len(cases),
        "task_count": task_count,
        "candidate_ids": {
            mode: [candidate.candidate_id for candidate in generated[mode]]
            for mode in MODES
        },
        "case_ids": [case.case_id for case in cases],
        "physical_condition_ids": [
            condition.condition_id for condition in campaign.physical_conditions
        ],
        "tasks_path": str(tasks_path.relative_to(root)),
    }
    atomic_write_json(root / "manifest.json", manifest)
    return {
        "root": str(root),
        "tasks_path": str(tasks_path),
        "task_count": task_count,
        "candidate_count": manifest["candidate_count"],
        "case_count": len(cases),
        "manifest": manifest,
    }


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
    """返回 (candidates, cases, tasks)，供测试与调试使用。"""
    generated = generate_candidates(campaign)
    selected = _select_candidates(
        campaign, phase, generated, selected_candidates
    )
    cases = build_cases(campaign, phase)
    tasks = build_tasks(
        campaign, phase, selected_candidates=selected_candidates
    )
    merged_candidates = [
        candidate for mode in MODES for candidate in selected[mode]
    ]
    return merged_candidates, cases, tasks
