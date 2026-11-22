"""R1D V12 T7 调参的候选纯生成入口（T0）。

本模块只做候选空间的纯计算：按冻结的 RNG 顺序把设计 §5 的乘数展开成
绝对覆盖值，解析并校验有效配置，再冻结成 :class:`CandidateSpec`。它只
通过 ``resolve_v12_config`` 读取冻结配置做有效值校验，不写文件、不创建
MuJoCo 环境、不启动实验、不访问网络，也不导入 ``r1d_tuning_cases`` /
``r1d_tuning_gates``，从而断开候选生成与门禁层之间的反向依赖。

关键约束
--------
- 候选 RNG 固定为 ``default_rng(20261120)``；torque 先生成、position 后生成，
  顺序不得重排（重排会改变全部候选 ID）。
- 每个模式第 0 组是基线；随机候选按**有效配置**去重，直到补足 47 组。
- 所有乘数先展开成绝对值再写入候选文件，运行器不再做乘算。
- ``CANDIDATE_GENERATOR_VERSION`` 只在公式/采样顺序变化时递增。

``r1d_tuning_cases`` 以同一对象重导出本模块的 ``generate_candidates`` 与
``CandidateGenerationError``（兼容 facade，禁止第二份实现）。
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from scripts.exp.r1d_tuning_schema import (
    CANDIDATE_SCHEMA_VERSION,
    MODES,
    CampaignConfig,
    CandidateSpec,
    compute_candidate_id,
)
from src.sim.v12_config import _OVERRIDE_VALIDATORS, resolve_v12_config

#: 生成器版本；任何公式/采样顺序变化必须递增。
CANDIDATE_GENERATOR_VERSION = "r1d_tuning_candidate_v1"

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
    """生成两模式各 48 个候选；第 0 组为基线。

    Args:
        campaign: 已加载并校验的冻结 campaign 配置。

    Returns:
        按 ``MODES`` 顺序排列的 ``{mode: [CandidateSpec, ...]}``；每个模式
        第 0 组为基线，其余 ``count_per_mode - 1`` 组为按有效配置去重的随机
        候选。只读配置与固定 RNG，不写文件、不启动仿真、不访问网络。

    Raises:
        CandidateGenerationError: 候选空间无法补足、配置解析失败或基线无效。
    """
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
