"""V12 配置解析：任务覆盖白名单与类型校验。

从 ``src/sim/v12_config.py`` 迁入的 ``_v_*`` 校验器、``_OVERRIDE_VALIDATORS``
注册表，以及任务覆盖映射的展开与校验。本模块只依赖标准库与 numpy，
不读取配置文件、不 import 上层解析模块（单向依赖的最低层之一）。

校验器沿用迁移前的 ``ValueError`` 口径（异常类型与消息逐字不变），
因此对 Ruff 的 TRY004 建议做局部抑制。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# 任务覆盖白名单与类型校验
# ---------------------------------------------------------------------------


def _as_float(value: Any) -> float:
    """把值转换为有限 float；拒绝布尔与字符串（防止 YAML 隐式类型混淆）。"""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"必须是数值，实际为 {type(value).__name__}")  # noqa: TRY004
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("必须是有限数值")
    return result


def _v_num(value: Any) -> float:
    return _as_float(value)


def _v_pos_num(value: Any) -> float:
    number = _as_float(value)
    if number <= 0.0:
        raise ValueError("必须大于 0")
    return number


def _v_nonneg_num(value: Any) -> float:
    number = _as_float(value)
    if number < 0.0:
        raise ValueError("必须大于等于 0")
    return number


def _v_objective_shell(value: Any) -> dict[str, Any]:
    """校验目标配置壳 ``cost.objective`` 的三键结构。

    只做壳级校验（必须是映射、只允许 ``spec_version``/``id``/``params``、
    ``params`` 必须是映射或 None）；ID 白名单、参数白名单、权重范围等严格
    schema 由 ``src.ilqt.objectives.factory.objective_spec_from_mapping`` 在
    ``resolution._finalize`` 解析期统一执行，避免校验逻辑出现第二份实现。

    Args:
        value: 覆盖层给出的 ``cost.objective`` 原始值。

    Returns:
        三键结构的浅拷贝字典（params 亦复制一层）。

    Raises:
        ValueError: 不是映射、含未知键或 params 结构非法。
    """
    # 与既有 V12 配置校验一致：结构非法统一抛 ValueError（非 TypeError）
    if not isinstance(value, Mapping):
        raise ValueError(  # noqa: TRY004
            "cost.objective 必须是映射（spec_version/id/params 三键壳）"
        )
    unknown = sorted(
        str(key) for key in value if key not in _OBJECTIVE_SHELL_KEYS
    )
    if unknown:
        raise ValueError(
            f"cost.objective 只允许键 {list(_OBJECTIVE_SHELL_KEYS)}，"
            f"未知键: {unknown}"
        )
    shell: dict[str, Any] = dict(value)
    params = shell.get("params")
    if params is not None:
        if not isinstance(params, Mapping):
            raise ValueError("cost.objective.params 必须是映射（mapping）")
        shell["params"] = dict(params)
    return shell


def _v_pos_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("必须是整数")  # noqa: TRY004
    number = int(value)
    if number <= 0:
        raise ValueError("必须大于 0")
    return number


def _v_optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return _v_pos_int(value)


def _v_bool(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("必须是布尔值")  # noqa: TRY004
    return value


def _v_str(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("必须是非空字符串")
    return value.strip()


def _choice_validator(*allowed: str) -> Callable[[Any], str]:
    """构造枚举字符串校验器。"""

    def validate(value: Any) -> str:
        text = _v_str(value)
        if text not in allowed:
            raise ValueError(f"必须是 {', '.join(allowed)} 之一")
        return text

    return validate


def _v_vec3(value: Any) -> np.ndarray:
    """校验并返回 3 维 float 向量。"""
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (list, tuple, np.ndarray)
    ):
        raise ValueError("必须是长度为 3 的数值序列")  # noqa: TRY004
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size != 3:
        raise ValueError("必须是长度为 3 的数值序列")
    if not np.all(np.isfinite(array)):
        raise ValueError("必须全部为有限数值")
    return array


def _v_vec3_list(value: Any) -> list[float]:
    return [float(item) for item in _v_vec3(value)]


def _v_gain_vector(value: Any) -> list[float]:
    """校验 PD 增益序列（长度在解析完成后按主关节数检查）。"""
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (list, tuple, np.ndarray)
    ):
        raise ValueError("必须是数值序列")  # noqa: TRY004
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("不能为空")
    if not np.all(np.isfinite(array)):
        raise ValueError("必须全部为有限数值")
    return [float(item) for item in array]


def _v_optional_vec3(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    return _v_vec3(value)


_OVERRIDE_VALIDATORS: dict[str, Callable[[Any], Any]] = {}

#: 目标配置壳允许的三键（严格 schema 由 objectives factory 解析期执行）。
_OBJECTIVE_SHELL_KEYS: tuple[str, ...] = ("spec_version", "id", "params")


def _register(path: str, validator: Callable[[Any], Any]) -> None:
    _OVERRIDE_VALIDATORS[path] = validator


# 顶层与执行器
_register("seed", _v_optional_int)
_register("actuator.mode", _choice_validator("torque", "position"))
_register("actuator.feedforward", _v_bool)
_register("actuator.kp", _v_gain_vector)
_register("actuator.kd", _v_gain_vector)

# 执行预算（S2/A2）：显式主段执行上限。它不是规划时域，缺省（None）不写
# runtime_overrides；只接受正整数（bool/0/负/浮点/字符串由 _v_pos_int 拒绝）。
_register("execution.max_steps", _v_pos_int)

# MPC 时间/阈值/权重字面量
for _key in (
    "total_horizon",
    "fixed_horizon",
    "replan_interval",
    "max_iter_per_plan",
    "first_plan_iters",
    "near_plan_iters",
    "follow_through_steps",
    "hit_lock_threshold",
    "refiner_window_half",
):
    _register(f"mpc.{_key}", _v_pos_int)
for _key in ("near_threshold", "far_threshold"):
    _register(f"mpc.{_key}", _v_pos_int)
for _key in (
    "Q_p_scale_far",
    "Q_v_scale_far",
    "Q_p_scale_near",
    "Q_v_scale_near",
    "normal_weight",
    "racket_speed",
    "target_speed",
    "Q_tcp_soft",
    "Q_qdot_limit",
    "softmin_beta",
    "follow_through_length",
    "follow_through_v_terminal",
    "follow_kp",
    "follow_kd",
    "hard_margin_deg",
    "warn_margin_deg",
    "j1_warn_margin_deg",
    "backswing_offset",
    "backswing_ratio",
    "r_decay_ratio",
    "time_perturb_s",
    "space_perturb_m",
    "perturb_alpha_min",
):
    _register(f"mpc.{_key}", _v_num)
for _key in (
    "use_backswing",
    "use_r_decay",
    "async_mode",
    "normal_flip",
    "no_follow_through",
    "shared_input_full",
):
    _register(f"mpc.{_key}", _v_bool)
_register("mpc.follow_trigger", _choice_validator("planned", "contact"))
_register(
    "mpc.spatial_perturb_target",
    _choice_validator("hitpoint", "ballstate"),
)
# A-P4：Task 6 两项新规划策略必须可从 V12 配置显式选择，不得只存在于
# MPCConfig 构造器（否则用户只能绕过配置系统手改对象）。枚举值在此与
# MPCConfig 的 Literal 保持一致；缺省值由 defaults 的 V12 字面量给出。
_register("mpc.far_plan_policy", _choice_validator("jt", "optimize"))
_register(
    "mpc.solver_step_policy",
    _choice_validator("line_search", "fixed"),
)

# 求解器
_register("solver.backend", _choice_validator("auto", "python", "cpp"))
for _key in ("max_iter", "horizon"):
    _register(f"solver.{_key}", _v_pos_int)
for _key in ("tol", "mu_min", "mu_max", "mu_init", "delta_0", "lin_eps"):
    _register(f"solver.{_key}", _v_num)

# 代价
_register("cost.Q_p", _v_vec3_list)
_register("cost.Q_v", _v_vec3_list)
for _key in ("R", "Q_qdot", "Q_qddot", "Q_du"):
    _register(f"cost.{_key}", _v_nonneg_num)
for _stage in ("far", "mid", "near"):
    for _mult in ("Q_qdot_mult", "Q_qddot_mult", "Q_du_mult"):
        _register(f"cost.stage_weights.{_stage}.{_mult}", _v_num)
# B2/T4：新定义阶段运动权重（旧平滑键仅经输入适配层迁移，新配置走这里）。
# T6：Q_acceleration 允许显式非负有限值（本批生产默认仍为 0）；离散加速度
# 惩罚是否可用由 objectives factory 在 prepare 期声明，配置层不再强制 0。
for _stage in ("far", "mid", "near"):
    _register(f"cost.motion_weights.{_stage}.Q_velocity", _v_nonneg_num)
    _register(
        f"cost.motion_weights.{_stage}.Q_control_difference", _v_nonneg_num
    )
    _register(f"cost.motion_weights.{_stage}.Q_acceleration", _v_nonneg_num)
# T6 目标配置壳：整体子树校验（params 的严格内容由 objectives factory 解析）。
_register("cost.objective", _v_objective_shell)
for _key in (
    "window_half_ms",
    "Q_p_tube",
    "Q_v_tube",
    "Q_n_tube",
    "tube_cost_ratio",
    "softmin_beta",
    "corridor_radius",
):
    _register(f"cost.tube.{_key}", _v_num)
_register("cost.tube.use_softmin_terminal", _v_bool)

# 感知
_register("perception.obs_freq", _v_nonneg_num)
_register("perception.obs_noise_pos", _v_nonneg_num)
_register("perception.obs_noise_vel", _v_nonneg_num)
_register("perception.obs_use_kf", _v_bool)

# 来球
# fixed（S1/A1）：固定来球初态的两个三维向量；仅 fixed 模式允许出现，
# 缺一/NaN/Inf/错长度与“非 fixed 却给向量”由 resolution._finalize 交叉拒绝。
_register("serve.mode", _choice_validator("serve_box", "target_box", "fixed"))
_register("serve.initial_position", _v_vec3)
_register("serve.initial_velocity", _v_vec3)
_register("serve.ball_speed", _v_pos_num)
_register("serve.ball_distance", _v_pos_num)
_register("serve.approach_angle", _v_num)
for _key in (
    "serve_distance",
    "serve_height",
    "serve_x_size",
    "serve_y_size",
    "serve_z_size",
    "bounce_restitution",
):
    _register(f"serve.{_key}", _v_pos_num)
_register("serve.use_bounce", _v_bool)

# 目标区域
_register("target.center", _v_vec3)
_register("target.offset", _v_nonneg_num)
_register("target.workspace_radius", _v_pos_num)
_register("target.shoulder_pos", _v_optional_vec3)

# B-005：MPC 工作空间中心独立字段（None 表示回退 shoulder_pos 旧语义）。
# 旧键 ``mpc.shoulder_pos`` 未登记：MPC 层从 config.shoulder_pos 继承，
# 不再作为覆盖路径，避免“校验中心/真实肩点”双语义混淆。
_register("mpc.workspace_center", _v_optional_vec3)

# 击球参数（目前只开放方向）
_register("hitting.hit_direction", _v_vec3)


def allowed_override_keys() -> frozenset[str]:
    """返回 V12 task override 白名单的键集合（只读副本）。"""
    return frozenset(_OVERRIDE_VALIDATORS)


def resolve_fixed_serve_initial_state(
    serve_config: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """从已解析 serve 配置提取固定来球初始状态（fixed 模式的唯一提取点）。

    ``serve.mode="fixed"`` 时返回配置中的名义初态 ``(p0, v0)``（世界系，
    单位 m / m/s）；非 fixed 模式返回 ``None``，交给既有来球采样分支。
    本函数只做读取与形状/有限性复核（幂等），调用方据此复用既有
    ``ball_initial_state`` 流程，不得再维护第二份 fixed 解析。

    Args:
        serve_config: ``ResolvedV12Config.serve_config``（或等价映射）。

    Returns:
        ``(p0, v0)`` 三维 float64 数组副本；非 fixed 模式返回 ``None``。

    Raises:
        ValueError: fixed 模式缺少 ``initial_position``/``initial_velocity``，
            或向量长度不为 3、含 NaN/Inf（产物快照等绕过解析期校验的入口）。
    """
    if str(serve_config.get("mode", "")) != "fixed":
        return None
    position = serve_config.get("initial_position")
    velocity = serve_config.get("initial_velocity")
    missing = [
        name
        for name, value in (
            ("serve.initial_position", position),
            ("serve.initial_velocity", velocity),
        )
        if value is None
    ]
    if missing:
        raise ValueError(
            "serve.mode=fixed 要求同时提供 serve.initial_position 与 "
            f"serve.initial_velocity，缺少 {missing}"
        )
    return (
        np.array(_v_vec3(position), dtype=np.float64, copy=True),
        np.array(_v_vec3(velocity), dtype=np.float64, copy=True),
    )


def _flatten_overrides(value: Any, prefix: str = "") -> dict[str, Any]:
    """把（可能嵌套的）任务覆盖映射展开为点路径扁平字典。"""
    if not isinstance(value, Mapping):
        raise ValueError("非法任务覆盖键：任务覆盖必须是映射")  # noqa: TRY004
    flat: dict[str, Any] = {}
    for raw_key, raw_value in value.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError("非法任务覆盖键：键必须是非空字符串")
        path = f"{prefix}.{raw_key.strip()}" if prefix else raw_key.strip()
        if path == "cost.objective":
            # 目标配置壳是整体结构（id/spec_version/params 三键），不展开为
            # 叶子点路径：params 的键（如 reference_path）由 objectives
            # factory 在解析期按 ID 白名单校验，这里展开会被误判为未知覆盖键。
            flat[path] = raw_value
            continue
        if isinstance(raw_value, Mapping):
            flat.update(_flatten_overrides(raw_value, path))
        else:
            flat[path] = raw_value
    return flat


def _validate_overrides(
    raw_overrides: Any,
    origin: str,
) -> dict[str, Any]:
    """展开并校验任务覆盖；未知键或类型错误立即失败。"""
    flat = _flatten_overrides(raw_overrides)
    validated: dict[str, Any] = {}
    for key, value in flat.items():
        validator = _OVERRIDE_VALIDATORS.get(key)
        if validator is None:
            raise ValueError(
                f"非法任务覆盖键: {key}（来源 {origin}，允许键见 "
                "src/sim/configuration/validation.py::allowed_override_keys）"
            )
        try:
            validated[key] = validator(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"任务覆盖值类型非法: {key}={value!r}（来源 {origin}）：{exc}"
            ) from exc
    return validated


# ---------------------------------------------------------------------------
# 任务配置顶层可选节：physics（球物理）与 metadata（目标区域来源元数据）
# ---------------------------------------------------------------------------

#: physics 节允许键（ball_mass 可省略，缺省用 constants.BALL_MASS）。
_BALL_PHYSICS_FIELDS: tuple[str, ...] = (
    "source",
    "provisional",
    "ball_radius",
    "bounce_restitution",
    "bounce_friction",
    "ball_mass",
)
_BALL_PHYSICS_REQUIRED: tuple[str, ...] = (
    "source",
    "provisional",
    "ball_radius",
    "bounce_restitution",
    "bounce_friction",
)

#: metadata 只描述目标区域；kind 语义见 analysis-s13 §5.1。
_TARGET_METADATA_PATHS: frozenset[str] = frozenset(
    {"target.center", "target.offset", "target.workspace_radius"}
)
_TARGET_METADATA_KINDS: tuple[str, ...] = (
    "provisional",
    "authoritative",
    "unknown",
)
_TARGET_METADATA_FIELDS: frozenset[str] = frozenset(
    {"source", "kind", "provisional", "note"}
)


def _validate_ball_physics(raw: Any, origin: str) -> dict[str, Any]:
    """校验任务配置 ``physics`` 节并返回规范化字典。

    与 override 白名单不同，``physics`` 不是点路径覆盖，而是任务配置的
    显式数值来源；因此单独校验（未知键拒绝、数值范围检查），解析结果由
    调用方构造成 ``src.robot.sim_config.BallPhysicsConfig``。

    Args:
        raw: YAML ``physics`` 节原始值。
        origin: 来源标签（任务配置文件名），用于错误信息。

    Returns:
        含 ``source/provisional/ball_radius/bounce_restitution/
        bounce_friction/ball_mass`` 的规范化字典（ball_mass 缺省用
        ``constants.BALL_MASS``）。

    Raises:
        ValueError: 结构非法、含未知/缺失键、类型不符或数值越界。
    """
    from src.robot.constants import BALL_MASS

    if not isinstance(raw, Mapping):
        # 与既有 V12 配置校验一致：结构非法统一抛 ValueError（非 TypeError）
        raise ValueError(  # noqa: TRY004
            f"任务配置 physics 节必须是映射结构（来源 {origin}）"
        )
    unknown = sorted(str(key) for key in set(raw) - set(_BALL_PHYSICS_FIELDS))
    if unknown:
        raise ValueError(
            f"任务配置 physics 节含未知键 {unknown}（来源 {origin}，"
            f"允许 {list(_BALL_PHYSICS_FIELDS)}）"
        )
    missing = [key for key in _BALL_PHYSICS_REQUIRED if key not in raw]
    if missing:
        raise ValueError(
            f"任务配置 physics 节缺少键 {missing}（来源 {origin}）"
        )
    source = _v_str(raw["source"])
    provisional = _v_bool(raw["provisional"])
    radius = _v_pos_num(raw["ball_radius"])
    restitution = _as_float(raw["bounce_restitution"])
    friction = _as_float(raw["bounce_friction"])
    if not 0.0 <= restitution <= 1.0:
        raise ValueError(
            f"任务配置 physics.bounce_restitution={restitution} 超出 [0, 1]"
            f"（来源 {origin}）"
        )
    if not 0.0 <= friction <= 1.0:
        raise ValueError(
            f"任务配置 physics.bounce_friction={friction} 超出 [0, 1]"
            f"（来源 {origin}）"
        )
    if "ball_mass" in raw:
        mass = _v_pos_num(raw["ball_mass"])
    else:
        mass = float(BALL_MASS)
    return {
        "source": source,
        "provisional": bool(provisional),
        "ball_radius": float(radius),
        "bounce_restitution": float(restitution),
        "bounce_friction": float(friction),
        "ball_mass": float(mass),
    }


def _expand_target_metadata(raw: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """把 ``metadata`` 节展开为点路径 → 元数据映射（支持一层嵌套写法）。"""
    expanded: dict[str, Mapping[str, Any]] = {}
    for raw_key, raw_value in raw.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError("metadata 键必须是非空字符串")
        key = raw_key.strip()
        if key == "target" and isinstance(raw_value, Mapping):
            for sub_key, sub_value in raw_value.items():
                if not isinstance(sub_key, str) or not sub_key.strip():
                    raise ValueError("metadata.target 下的键必须是非空字符串")
                expanded[f"target.{sub_key.strip()}"] = sub_value
        else:
            expanded[key] = raw_value
    return expanded


def _validate_target_metadata(
    raw: Any,
    origin: str,
) -> dict[str, dict[str, Any]]:
    """校验任务配置 ``metadata`` 节并返回规范化元数据映射。

    只允许 ``target.*``（center/offset/workspace_radius）路径；每个条目的
    允许键为 ``source/kind/provisional/note``，未知键拒绝。``kind`` 取
    ``provisional/authoritative/unknown``；``provisional`` 缺省由 kind 派生
    （authoritative → False，其余 → True）。

    Args:
        raw: YAML ``metadata`` 节原始值。
        origin: 来源标签（任务配置文件名），用于错误信息。

    Returns:
        点路径 → ``{source, kind, provisional[, note]}`` 的规范化字典。

    Raises:
        ValueError: 结构非法、路径未知、缺 source/kind 或类型不符。
    """
    if not isinstance(raw, Mapping):
        # 与既有 V12 配置校验一致：结构非法统一抛 ValueError（非 TypeError）
        raise ValueError(  # noqa: TRY004
            f"任务配置 metadata 节必须是映射结构（来源 {origin}）"
        )
    expanded = _expand_target_metadata(raw)
    result: dict[str, dict[str, Any]] = {}
    for path, entry in expanded.items():
        if path not in _TARGET_METADATA_PATHS:
            raise ValueError(
                f"任务配置 metadata 含未知路径 {path!r}（来源 {origin}，"
                f"允许 {sorted(_TARGET_METADATA_PATHS)}）"
            )
        if not isinstance(entry, Mapping):
            # 统一 ValueError（配置解析错误，不区分 TypeError）
            raise ValueError(  # noqa: TRY004
                f"任务配置 metadata[{path}] 必须是映射结构（来源 {origin}）"
            )
        unknown = sorted(str(key) for key in set(entry) - _TARGET_METADATA_FIELDS)
        if unknown:
            raise ValueError(
                f"任务配置 metadata[{path}] 含未知键 {unknown}（来源 {origin}，"
                f"允许 {sorted(_TARGET_METADATA_FIELDS)}）"
            )
        if "source" not in entry or "kind" not in entry:
            raise ValueError(
                f"任务配置 metadata[{path}] 缺少 source/kind（来源 {origin}）"
            )
        source = _v_str(entry["source"])
        kind = _choice_validator(*_TARGET_METADATA_KINDS)(entry["kind"])
        if "provisional" in entry:
            provisional = _v_bool(entry["provisional"])
        else:
            provisional = kind != "authoritative"
        normalized: dict[str, Any] = {
            "source": source,
            "kind": kind,
            "provisional": bool(provisional),
        }
        if "note" in entry:
            normalized["note"] = _v_str(entry["note"])
        result[path] = normalized
    return result
