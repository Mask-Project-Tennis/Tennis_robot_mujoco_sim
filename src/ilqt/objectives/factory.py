"""内置网球目标工厂（T6-core）：spec 规范化、每回合 prepare 与目标构建。

本模块只实现"目标工厂核心合同"，不接线 ``mpc_controller``/``replan_core``：

- :func:`normalize_objective_spec`：纯函数，分派内置目标
  （``tennis_hit`` / ``tennis_joint_reference``）的目标专属校验，填充显式
  缺省值；未知 ID、未知参数、非有限值、不受支持的组合都在这里早失败。
  配置层启动校验与 :meth:`DefaultObjectiveFactory.prepare` 复用同一入口。
- :func:`normalize_objective_settings`：目标相关 settings 白名单校验，
  保证所有影响目标的非动态参数进入 :class:`ObjectiveInputs`，而不是留在
  外部配置对象里形成第二权威。
- :class:`DefaultObjectiveFactory`：``prepare`` 每回合恰执行一次（读取声明
  输入文件、计算内容哈希、冻结有效 settings），``__call__`` 每次规划请求
  返回独占的 :class:`PlanningObjective`，不缓存回合、不持有活动环境。
- :func:`build_objective`：默认构建函数，只消费
  :class:`ObjectiveInputs` + :class:`ObjectiveBuildContext` + 调用方线程独占
  的 env，不重复 ``prepare``。

研究入口可以显式注入自定义 ``ObjectiveFactory`` 实现；本模块不提供动态
插件发现/注册平台。普通 Python 工厂不是安全沙箱，输入哈希只覆盖声明输入，
工厂代码身份由提交版本标识。

公开语义约定（供接线方使用）：

- ``context.p_hit``/``context.v_hit`` 是本回合"终端击打目标"，对应现
  ``replan_core`` 中的 ``p_terminal_v5``/``v_terminal_v5``（含
  ``follow_through_length`` 前移后的位置）；``context.n_des`` 对应
  ``n_des_new``。
- 终端调度使用的末端位置误差 = ``||env.get_ee_pos() - context.p_hit||``。
  因此调用方必须在构建目标前把 env 摆到 ``context.x_current`` 并调用
  ``update_kinematics()``（与现 ``do_replan`` 的 ``pos_err_now`` 语义一致）；
  当 ``follow_through_length != 0`` 时该误差与旧的
  ``||ee - p_hit_new||`` 存在已知偏差，属于接线缺口（见交付报告）。
- ``formula_version`` 由实现写为 ``"2"``，不是用户可调开关。
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, cast

import numpy as np

from src.ilqt.cost_terms import (
    ControlEffortTerm,
    JointVelocityTerm,
    QdotLimitTerm,
    TcpSoftTerm,
    TerminalHitTerm,
)
from src.ilqt.objectives.core import PlanningObjective
from src.ilqt.objectives.penalties import ControlDifferencePenalty
from src.ilqt.objectives.tennis import assemble_tennis_local_cost
from src.ilqt.objectives.types import (
    F64,
    FrozenDataMapping,
    ObjectiveBuildContext,
    ObjectiveInputs,
    ObjectiveInputSnapshot,
    ObjectiveSpec,
    TermDescriptor,
    declared_term_definitions,
    freeze_data_mapping,
    freeze_json_mapping,
)
from src.ilqt.tube_types import TubeConfig

__all__ = [
    "BUILTIN_OBJECTIVE_IDS",
    "DEFAULT_OBJECTIVE_FACTORY",
    "FORMULA_VERSION",
    "DefaultObjectiveFactory",
    "build_objective",
    "default_objective_factory",
    "default_objective_spec",
    "env_joint_names",
    "normalize_objective_settings",
    "normalize_objective_spec",
    "objective_settings_from_config",
    "objective_spec_from_mapping",
]

_LOGGER = logging.getLogger(__name__)

#: 内置目标 ID 白名单（不支持动态注册第三个生产目标）。
BUILTIN_OBJECTIVE_IDS: Final[tuple[str, ...]] = ("tennis_hit", "tennis_joint_reference")

#: 目标公式版本（由实现写入，用户不可配置）。
FORMULA_VERSION: Final[str] = "2"

_SUPPORTED_SPEC_VERSION: Final[int] = 1
_PHASE_NAMES: Final[tuple[str, ...]] = ("far", "mid", "near")
_PHASE_TERM_KEYS: Final[tuple[str, ...]] = ("Q_velocity", "Q_control_difference", "Q_acceleration")
_SCHEDULE_KEYS: Final[tuple[str, ...]] = (
    "Q_p_scale_far",
    "Q_v_scale_far",
    "Q_p_scale_near",
    "Q_v_scale_near",
    "sigmoid_center",
    "sigmoid_width",
)
_REQUIRED_SETTINGS_KEYS: Final[frozenset[str]] = frozenset(
    {
        "R",
        "normal_weight",
        "Q_p_base",
        "Q_v_base",
        "terminal_schedule",
        "phases",
    },
)
_OPTIONAL_SETTINGS_KEYS: Final[frozenset[str]] = frozenset(
    {
        "Q_tcp_soft",
        "tcp_soft_ratio",
        "Q_qdot_limit",
        "qdot_limit_ratio",
        "tube",
        "r_decay",
    },
)
#: 由工厂注入、禁止用户提供的保留 settings 键。
_RESERVED_SETTINGS_KEYS: Final[frozenset[str]] = frozenset({"robot", "input_bindings"})
_ALLOWED_SETTINGS_KEYS: Final[frozenset[str]] = _REQUIRED_SETTINGS_KEYS | _OPTIONAL_SETTINGS_KEYS
_TUBE_FLOAT_KEYS: Final[tuple[str, ...]] = (
    "window_half_ms",
    "contact_offset",
    "Q_p_tube",
    "Q_v_tube",
    "Q_n_tube",
    "tube_cost_ratio",
    "softmin_beta",
    "corridor_radius",
)
_TUBE_ALLOWED_KEYS: Final[frozenset[str]] = frozenset(_TUBE_FLOAT_KEYS) | frozenset(
    {"tube_cost_mode", "use_softmin_terminal"},
)


# ---------------------------------------------------------------------------
# 通用校验助手（早失败、错误信息带字段路径）
# ---------------------------------------------------------------------------
def _as_mapping(value: object, *, name: str) -> Mapping[str, object]:
    """要求 ``value`` 是字符串键映射，否则抛 TypeError。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} 必须是映射（Mapping），实际 {type(value).__name__}")
    return value


def _require_finite_float(
    value: object,
    *,
    name: str,
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
) -> float:
    """把数值标量规范化为有限 float，并校验下界（bool 不算数值）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} 必须是实数，实际 {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限数值，实际 {result}")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，实际 {result}")
    if exclusive_minimum is not None and result <= exclusive_minimum:
        raise ValueError(f"{name} 必须 > {exclusive_minimum}，实际 {result}")
    return result


def _require_int(value: object, *, name: str, minimum: int | None = None) -> int:
    """要求整型（排除 bool），可选下界。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} 必须是整数，实际 {type(value).__name__}")
    result = int(value)
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，实际 {result}")
    return result


def _require_non_empty_str(value: object, *, name: str) -> str:
    """要求非空字符串。"""
    if not isinstance(value, str) or not value:
        raise TypeError(f"{name} 必须是非空字符串，实际 {type(value).__name__}")
    return value


def _sigmoid(value: float) -> float:
    """数值稳定的 logistic 函数，避免 exp 溢出。"""
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1.0 + exp_value)


# ---------------------------------------------------------------------------
# ObjectiveSpec 规范化：内置目标专属校验统一入口
# ---------------------------------------------------------------------------
def normalize_objective_spec(spec: ObjectiveSpec) -> ObjectiveSpec:
    """规范化目标外壳：校验内置 ID/参数并填充显式缺省值。

    该纯函数是配置层启动校验与 ``prepare`` 共用的唯一 spec 校验入口。
    幂等：对已规范化 spec 再次调用返回等值的新冻结外壳。

    Args:
        spec: 配置层构造的原始目标外壳。

    Returns:
        参数已冻结、缺省值已显式填充的 ``ObjectiveSpec``。

    Raises:
        TypeError: ``spec`` 不是 ``ObjectiveSpec``，或参数类型错误。
        ValueError: 未知目标 ID、未知参数、缺失必填参数、非有限值或
            不受支持的参数组合。
    """
    if not isinstance(spec, ObjectiveSpec):
        raise TypeError(f"normalize_objective_spec 需要 ObjectiveSpec，实际 {type(spec).__name__}")
    if spec.spec_version != _SUPPORTED_SPEC_VERSION:
        raise ValueError(
            f"不支持的 spec_version={spec.spec_version}；当前只支持 "
            f"{_SUPPORTED_SPEC_VERSION}（配置升级需显式迁移，不做静默降级）"
        )
    objective_id = spec.id
    if objective_id not in BUILTIN_OBJECTIVE_IDS:
        raise ValueError(
            f"未知目标 id={objective_id!r}；内置目标只允许 {BUILTIN_OBJECTIVE_IDS}，"
            "自定义目标需在研究入口显式注入工厂（ObjectiveFactory），本模块不提供动态注册平台"
        )

    params = spec.params
    if objective_id == "tennis_hit":
        if params:
            unknown = sorted(str(key) for key in params)
            raise ValueError(
                f"tennis_hit 不接受目标参数（击打目标来自 ObjectiveBuildContext），"
                f"未知参数: {unknown}"
            )
        normalized_params = freeze_json_mapping({}, name="params")
    else:  # tennis_joint_reference
        allowed = ("reference_path", "reference_weight", "terminal_reference_weight")
        unknown = sorted(str(key) for key in params if key not in allowed)
        if unknown:
            raise ValueError(
                f"tennis_joint_reference 只接受参数 {list(allowed)}，未知参数: {unknown}"
            )
        if "reference_path" not in params:
            raise ValueError("tennis_joint_reference 必须提供 reference_path（声明输入文件路径）")
        reference_path = _require_non_empty_str(params["reference_path"], name="params.reference_path")
        reference_weight = _require_finite_float(
            params.get("reference_weight", 1.0),
            name="params.reference_weight",
            exclusive_minimum=0.0,
        )
        terminal_reference_weight = _require_finite_float(
            params.get("terminal_reference_weight", 0.0),
            name="params.terminal_reference_weight",
            minimum=0.0,
        )
        normalized_params = freeze_json_mapping(
            {
                "reference_path": reference_path,
                "reference_weight": reference_weight,
                "terminal_reference_weight": terminal_reference_weight,
            },
            name="params",
        )

    return ObjectiveSpec(
        id=objective_id,
        params=normalized_params,
        spec_version=_SUPPORTED_SPEC_VERSION,
    )


def objective_spec_from_mapping(raw: Mapping[str, object]) -> ObjectiveSpec:
    """把配置层解析出的 ``cost.objective`` 原始映射规范化为 ``ObjectiveSpec``。

    配置层（YAML/参数外壳）负责读取与来源优先级；本函数只做结构转接与
    目标专属校验，不读文件、不加载模型。

    Args:
        raw: 形如 ``{"spec_version": 1, "id": "...", "params": {...}}`` 的映射。

    Returns:
        规范化后的 ``ObjectiveSpec``。
    """
    raw_mapping = _as_mapping(raw, name="cost.objective")
    allowed = frozenset({"spec_version", "id", "params"})
    unknown = sorted(str(key) for key in raw_mapping if key not in allowed)
    if unknown:
        raise ValueError(f"cost.objective 只允许键 {sorted(allowed)}，未知键: {unknown}")
    if "id" not in raw_mapping:
        raise ValueError("cost.objective 缺少必填键 id")
    spec_version = _require_int(
        raw_mapping.get("spec_version", _SUPPORTED_SPEC_VERSION),
        name="cost.objective.spec_version",
        minimum=1,
    )
    raw_params = raw_mapping.get("params", {})
    if raw_params is None:
        raw_params = {}
    params = _as_mapping(raw_params, name="cost.objective.params")
    return normalize_objective_spec(
        ObjectiveSpec(id=raw_mapping["id"], params=params, spec_version=spec_version)  # type: ignore[arg-type]
    )


# ---------------------------------------------------------------------------
# settings 规范化：只允许已声明键，且全部进入 Inputs
# ---------------------------------------------------------------------------
def _validate_terminal_base_array(array: np.ndarray, *, name: str) -> None:
    """校验终端基底数组形状/有限性/对称性（(3,)/(3,3)/标量）。"""
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含非有限值")
    if array.shape == ():
        if float(array) < 0.0:
            raise ValueError(f"{name} 必须 >= 0")
        return
    if array.shape == (3,):
        if np.any(array < 0.0):
            raise ValueError(f"{name} 的对角权重必须 >= 0")
        return
    if array.shape == (3, 3):
        if not np.allclose(array, array.T, rtol=0.0, atol=1e-9):
            raise ValueError(f"{name} 必须是 3x3 对称矩阵")
        if np.any(np.diag(array) < 0.0):
            raise ValueError(f"{name} 的对角权重必须 >= 0")
        return
    raise ValueError(f"{name} 形状必须是标量、{3} 或 {(3, 3)}，实际 {array.shape}")


def _normalize_terminal_base(
    value: object, *, name: str
) -> float | tuple[float, ...] | tuple[tuple[float, ...], ...] | np.ndarray:
    """规范化终端权重基底：标量 / (3,) / (3,3)，保持输入形态以便幂等。"""
    if isinstance(value, bool):
        raise TypeError(f"{name} 不允许 bool，必须是数值或 (3,)/(3,3) 数组")
    if isinstance(value, (int, float, np.integer, np.floating)):
        scalar = _require_finite_float(value, name=name, minimum=0.0)
        return scalar
    is_array_input = isinstance(value, np.ndarray)
    if is_array_input:
        if cast(np.ndarray, value).dtype != np.float64:  # type: ignore[attr-defined]
            raise TypeError(f"{name} 只允许 float64 数组（目标合同要求显式 dtype），实际 {cast(np.ndarray, value).dtype}")  # type: ignore[attr-defined]
        array = np.array(value, dtype=np.float64, copy=True)
    elif isinstance(value, (tuple, list)):
        try:
            array = np.asarray(value, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} 必须是数值数组") from exc
    else:
        raise TypeError(f"{name} 必须是数值、序列或 float64 数组，实际 {type(value).__name__}")
    _validate_terminal_base_array(array, name=name)
    if array.shape == ():
        if is_array_input:
            return np.array(array, dtype=np.float64, copy=True)
        return _require_finite_float(float(array), name=name, minimum=0.0)
    if is_array_input:
        # 数组输入保留数组形态：由 freeze_data_mapping 统一复制并置只读。
        return array
    if array.shape == (3,):
        return tuple(float(item) for item in array)
    return tuple(tuple(float(item) for item in row) for row in array)


def _normalize_phase_settings(phases_raw: object) -> dict[str, dict[str, float]]:
    """校验阶段权重表：far/mid/near 三段必须完整，每段三个非负权重。"""
    phases = _as_mapping(phases_raw, name="settings.phases")
    unknown = sorted(str(key) for key in phases if key not in _PHASE_NAMES)
    missing = [name for name in _PHASE_NAMES if name not in phases]
    if unknown:
        raise ValueError(f"settings.phases 只允许阶段 {_PHASE_NAMES}，未知阶段: {unknown}")
    if missing:
        raise ValueError(f"settings.phases 缺少阶段: {missing}（三阶段必须完整给定）")
    normalized: dict[str, dict[str, float]] = {}
    for phase_name in _PHASE_NAMES:
        section = _as_mapping(phases[phase_name], name=f"settings.phases.{phase_name}")
        unknown_terms = sorted(str(key) for key in section if key not in _PHASE_TERM_KEYS)
        missing_terms = [name for name in _PHASE_TERM_KEYS if name not in section]
        if unknown_terms:
            raise ValueError(f"settings.phases.{phase_name} 未知键: {unknown_terms}")
        if missing_terms:
            raise ValueError(f"settings.phases.{phase_name} 缺少键: {missing_terms}")
        normalized[phase_name] = {
            term_key: _require_finite_float(
                section[term_key],
                name=f"settings.phases.{phase_name}.{term_key}",
                minimum=0.0,
            )
            for term_key in _PHASE_TERM_KEYS
        }
    return normalized


def _normalize_schedule_settings(schedule_raw: object) -> dict[str, float]:
    """校验终端调度：四个 scale 必须 >0，sigmoid_width 必须 >0。"""
    schedule = _as_mapping(schedule_raw, name="settings.terminal_schedule")
    unknown = sorted(str(key) for key in schedule if key not in _SCHEDULE_KEYS)
    missing = [key for key in _SCHEDULE_KEYS if key not in schedule]
    if unknown:
        raise ValueError(f"settings.terminal_schedule 未知键: {unknown}")
    if missing:
        raise ValueError(f"settings.terminal_schedule 缺少键: {missing}")
    normalized: dict[str, float] = {}
    for key in _SCHEDULE_KEYS:
        minimum = 0.0
        exclusive = 0.0 if key in {"Q_p_scale_far", "Q_v_scale_far", "Q_p_scale_near", "Q_v_scale_near", "sigmoid_width"} else None
        normalized[key] = _require_finite_float(
            schedule[key],
            name=f"settings.terminal_schedule.{key}",
            minimum=minimum,
            exclusive_minimum=exclusive,
        )
    return normalized


def _normalize_tube_settings(tube_raw: object) -> dict[str, object]:
    """校验 TubeConfig 已声明键子集（未知键/类型错误早失败）。"""
    tube = _as_mapping(tube_raw, name="settings.tube")
    unknown = sorted(str(key) for key in tube if key not in _TUBE_ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"settings.tube 未知键: {unknown}；只允许 TubeConfig 已声明字段")
    normalized: dict[str, object] = {}
    for key in _TUBE_FLOAT_KEYS:
        if key not in tube:
            continue
        minimum = 0.0
        exclusive = 0.0 if key in {"tube_cost_ratio", "softmin_beta"} else None
        normalized[key] = _require_finite_float(
            tube[key],
            name=f"settings.tube.{key}",
            minimum=minimum,
            exclusive_minimum=exclusive,
        )
    if "tube_cost_mode" in tube:
        normalized["tube_cost_mode"] = _require_non_empty_str(
            tube["tube_cost_mode"], name="settings.tube.tube_cost_mode"
        )
    if "use_softmin_terminal" in tube:
        raw_value = tube["use_softmin_terminal"]
        if not isinstance(raw_value, bool):
            raise TypeError(f"settings.tube.use_softmin_terminal 必须是 bool，实际 {type(raw_value).__name__}")
        normalized["use_softmin_terminal"] = raw_value
    return normalized


def normalize_objective_settings(settings: Mapping[str, object]) -> FrozenDataMapping:
    """校验并冻结目标相关 settings 白名单（供配置启动校验与 prepare 复用）。

    只允许原击球代价相关（``R``/``normal_weight``/终端基底）、终端调度、
    三阶段 MotionWeights、可选软限位/soft-TCP 权重与 TubeConfig 已声明键；
    保留键 ``robot``/``input_bindings`` 只能由工厂注入，用户提供会被拒绝。

    Args:
        settings: 配置层汇总后的 settings 映射（可含数组）。

    Returns:
        递归冻结的 ``FrozenDataMapping``（数组会被复制并置只读）。

    Raises:
        TypeError: 类型错误（bool 冒充数值、非 float64 数组、任意对象等）。
        ValueError: 未知/缺失/保留键、非有限值、负权重、错误形状等。
    """
    mapping = _as_mapping(settings, name="settings")
    provided = set(mapping)
    unknown = sorted(str(key) for key in provided - _ALLOWED_SETTINGS_KEYS)
    if unknown:
        reserved = sorted(str(key) for key in provided & _RESERVED_SETTINGS_KEYS)
        detail = f"（其中保留键 {reserved} 只能由工厂注入）" if reserved else ""
        raise ValueError(f"settings 含未声明键: {unknown}{detail}")
    missing = sorted(_REQUIRED_SETTINGS_KEYS - provided)
    if missing:
        raise ValueError(f"settings 缺少必填键: {missing}")

    normalized: dict[str, object] = {
        "R": _require_finite_float(mapping["R"], name="settings.R", minimum=0.0),
        "normal_weight": _require_finite_float(
            mapping["normal_weight"], name="settings.normal_weight", minimum=0.0
        ),
        "Q_p_base": _normalize_terminal_base(mapping["Q_p_base"], name="settings.Q_p_base"),
        "Q_v_base": _normalize_terminal_base(mapping["Q_v_base"], name="settings.Q_v_base"),
        "terminal_schedule": _normalize_schedule_settings(mapping["terminal_schedule"]),
        "phases": _normalize_phase_settings(mapping["phases"]),
    }

    for weight_key, ratio_key in (("Q_tcp_soft", "tcp_soft_ratio"), ("Q_qdot_limit", "qdot_limit_ratio")):
        has_weight = weight_key in provided
        has_ratio = ratio_key in provided
        if has_weight != has_ratio:
            raise ValueError(f"{weight_key} 与 {ratio_key} 必须同时提供")
        if not has_weight:
            continue
        normalized[weight_key] = _require_finite_float(
            mapping[weight_key], name=f"settings.{weight_key}", minimum=0.0
        )
        normalized[ratio_key] = _require_finite_float(
            mapping[ratio_key], name=f"settings.{ratio_key}", exclusive_minimum=0.0
        )

    if "tube" in provided:
        normalized["tube"] = _normalize_tube_settings(mapping["tube"])

    if "r_decay" in provided:
        normalized["r_decay"] = _normalize_r_decay_settings(mapping["r_decay"])

    return freeze_data_mapping(normalized, name="settings")




def _normalize_r_decay_settings(section: object) -> FrozenDataMapping:
    """规范化 R 退火静态配置（``settings.r_decay``）。

    退火属于目标静态装配：``use_r_decay`` 与 ``ratio`` 在 prepare 期冻结，
    目标构建期据此生成 ``ControlEffortTerm`` 的 R 调度；规划期不再改变评分。
    """
    mapping = _as_mapping(section, name="settings.r_decay")
    unknown = sorted(str(key) for key in set(mapping) - {"use_r_decay", "ratio"})
    if unknown:
        raise ValueError(f"settings.r_decay 含未声明键: {unknown}")
    if "use_r_decay" not in mapping:
        raise ValueError("settings.r_decay 缺少必填键: ['use_r_decay']")
    use_decay = mapping["use_r_decay"]
    if not isinstance(use_decay, bool):
        raise TypeError(
            "settings.r_decay.use_r_decay 必须是 bool，实际 "
            f"{type(use_decay).__name__}"
        )
    normalized: dict[str, object] = {"use_r_decay": use_decay}
    if "ratio" in mapping:
        normalized["ratio"] = _require_finite_float(
            mapping["ratio"], name="settings.r_decay.ratio", minimum=0.0
        )
    return freeze_data_mapping(normalized, name="settings.r_decay")


# ---------------------------------------------------------------------------
# 默认工厂：每回合 prepare 一次，每次 __call__ 独占目标
# ---------------------------------------------------------------------------
class DefaultObjectiveFactory:
    """无状态默认网球目标工厂（实现 ``ObjectiveFactory`` Protocol）。

    生命周期约定：

    - ``prepare`` 每回合恰执行一次：规范化 spec、冻结 settings、读取声明
      输入文件（``tennis_joint_reference`` 的参考轨迹）并计算内容哈希；
      不加载 Mujoco 模型、不持有活动环境、不写文件。
    - ``__call__`` 每次规划请求执行一次：只消费 ``ObjectiveInputs`` 的冻结
      事实与本次 ``ObjectiveBuildContext`` 动态快照，返回独占
      ``PlanningObjective``；不重新读取文件、不缓存回合内可变状态。
    - 两个并发构建实例之间只共享只读事实（Inputs/spec），不共享可写缓冲。
    """

    def prepare(
        self,
        spec: ObjectiveSpec,
        *,
        dt: float,
        joint_names: tuple[str, ...],
        actuator_mode: str,
        settings: Mapping[str, object],
        base_dir: Path,
    ) -> ObjectiveInputs:
        """每回合一次：把目标外壳 + 有效 settings + 声明输入冻结为 Inputs。

        Args:
            spec: 配置层构造的原始目标外壳（本方法内部会规范化）。
            dt: 规划离散步长（秒），必须有限且 > 0。
            joint_names: 关节名顺序，决定参考轨迹列映射。
            actuator_mode: ``"torque"``/``"position"``。
            settings: 目标相关 settings（``normalize_objective_settings`` 白名单）。
            base_dir: 解析 ``params.reference_path`` 相对路径的基准目录。

        Returns:
            每回合不可变的 ``ObjectiveInputs``。

        Raises:
            RuntimeError: 参考目标需要 T7 的 ``objectives/reference.py`` 但
                当前工作树尚未提供（给出明确错误而非静默降级）。
            TypeError/ValueError: 参数类型/取值/结构错误。
        """
        normalized_spec = normalize_objective_spec(spec)
        dt_value = _require_finite_float(dt, name="prepare.dt", exclusive_minimum=0.0)
        names = _validate_joint_names(joint_names)
        if normalized_spec.id == "tennis_joint_reference" and not names:
            raise ValueError(
                "tennis_joint_reference 需要非空 prepare.joint_names（参考列按关节名映射）"
            )
        mode = _validate_actuator_mode(actuator_mode)
        base_path = _validate_base_dir(base_dir)
        frozen_settings = normalize_objective_settings(settings)

        settings_dict: dict[str, object] = {key: frozen_settings[key] for key in frozen_settings}
        settings_dict["robot"] = {
            "dt": dt_value,
            "joint_names": names,
            "actuator_mode": mode,
        }

        sources: tuple[ObjectiveInputSnapshot, ...] = ()
        if normalized_spec.id == "tennis_joint_reference":
            snapshot = self._load_reference_source(
                normalized_spec,
                base_dir=base_path,
                dt=dt_value,
                joint_names=names,
            )
            sources = (snapshot,)
            settings_dict["input_bindings"] = {"reference_path": snapshot.role}

        return ObjectiveInputs(
            spec=normalized_spec,
            formula_version=FORMULA_VERSION,
            settings=freeze_data_mapping(settings_dict, name="settings"),
            sources=sources,
        )

    def __call__(
        self,
        inputs: ObjectiveInputs,
        context: ObjectiveBuildContext,
        env: object,
    ) -> PlanningObjective:
        """每次规划请求一次：按 Inputs 分派构造独占目标实例。

        Args:
            inputs: 本回合 ``prepare`` 产出的冻结事实。
            context: 本次请求的只读动态快照。
            env: 调用方线程独占的规划环境（函数内只读维度/dt/末端位置）。

        Returns:
            独占的 ``PlanningObjective``。

        Raises:
            NotImplementedError: ``tennis_joint_reference`` 目标构建属于 T7
                扩展点，当前工作树尚未接入。
            TypeError/ValueError: 类型或"Inputs ↔ context"一致性错误。
        """
        if not isinstance(inputs, ObjectiveInputs):
            raise TypeError(f"目标工厂 __call__ 需要 ObjectiveInputs，实际 {type(inputs).__name__}")
        if not isinstance(context, ObjectiveBuildContext):
            raise TypeError(f"目标工厂 __call__ 需要 ObjectiveBuildContext，实际 {type(context).__name__}")
        return build_objective(inputs, context, env)

    def _load_reference_source(
        self,
        spec: ObjectiveSpec,
        *,
        base_dir: Path,
        dt: float,
        joint_names: tuple[str, ...],
    ) -> ObjectiveInputSnapshot:
        """读取一次参考轨迹文件，返回带内容哈希的输入快照（惰性导入 T7 实现）。"""
        reference_path = Path(str(spec.params["reference_path"]))
        resolved_path = reference_path if reference_path.is_absolute() else base_dir / reference_path
        resolved_path = resolved_path.resolve()
        try:
            from src.ilqt.objectives.reference import load_joint_reference
        except ImportError as exc:  # T7 尚未落地/被测试隔离时的明确错误
            raise RuntimeError(
                "tennis_joint_reference 需要 src.ilqt.objectives.reference.load_joint_reference，"
                "但当前工作树无法导入 objectives/reference.py（T7 合同尚未落地）。"
                "请先合入 T7 的参考轨迹加载实现；本工厂不复制该实现。"
            ) from exc
        snapshot = load_joint_reference(resolved_path)
        if not isinstance(snapshot, ObjectiveInputSnapshot):
            raise TypeError(
                "load_joint_reference 必须返回 ObjectiveInputSnapshot，"
                f"实际 {type(snapshot).__name__}"
            )
        if snapshot.role != "joint_reference":
            raise ValueError(
                f"参考输入快照角色必须是 'joint_reference'，实际 {snapshot.role!r}"
            )
        # 轻校验：快照解析值若声明了 dt/joint_names，必须与本回合 prepare 一致。
        data = snapshot.data
        if "dt" in data:
            snapshot_dt = _require_finite_float(data["dt"], name="sources.joint_reference.data.dt", exclusive_minimum=0.0)
            if not math.isclose(snapshot_dt, dt, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(
                    f"参考轨迹 dt={snapshot_dt} 与本回合 dt={dt} 不一致（不做隐式插值/重采样）"
                )
        if "joint_names" in data:
            snapshot_names = tuple(str(name) for name in cast(Any, data["joint_names"]))  # type: ignore[union-attr]
            if snapshot_names != joint_names:
                raise ValueError(
                    f"参考轨迹 joint_names={snapshot_names} 与本回合 {joint_names} 不一致"
                )
        _LOGGER.debug(
            "目标输入已加载: id=%s role=%s sha256=%s",
            spec.id,
            snapshot.role,
            snapshot.sha256,
        )
        return snapshot


#: 缺省工厂对象：显式装配入口可直接选用（无状态，可安全复用）。
DEFAULT_OBJECTIVE_FACTORY: Final[DefaultObjectiveFactory] = DefaultObjectiveFactory()


def default_objective_factory() -> DefaultObjectiveFactory:
    """显式创建新的默认工厂实例（无状态，等价于复用 ``DEFAULT_OBJECTIVE_FACTORY``）。"""
    return DefaultObjectiveFactory()


# ---------------------------------------------------------------------------
# prepare 入参 / Inputs↔context 一致性校验
# ---------------------------------------------------------------------------
def _validate_joint_names(joint_names: tuple[str, ...]) -> tuple[str, ...]:
    """校验关节名序列：非空、字符串、不重复。"""
    if not isinstance(joint_names, Sequence) or isinstance(joint_names, (str, bytes)):
        raise TypeError(f"prepare.joint_names 必须是字符串序列，实际 {type(joint_names).__name__}")
    names = tuple(joint_names)
    # 空序列合法：仅表示"未声明关节名绑定"；tennis_joint_reference 会在
    # prepare 中显式要求非空（参考列映射必须有名字），tennis_hit 可不绑定。
    for index, name in enumerate(names):
        if not isinstance(name, str) or not name:
            raise TypeError(f"prepare.joint_names[{index}] 必须是非空字符串")
    if len(set(names)) != len(names):
        raise ValueError(f"prepare.joint_names 存在重复项: {names}")
    return names


def _validate_actuator_mode(actuator_mode: str) -> str:
    """校验执行器模式只允许 torque/position。"""
    if not isinstance(actuator_mode, str) or actuator_mode not in {"torque", "position"}:
        raise ValueError(f"prepare.actuator_mode 只允许 'torque'/'position'，实际 {actuator_mode!r}")
    return actuator_mode


def _validate_base_dir(base_dir: Path) -> Path:
    """校验 base_dir 为路径对象并规范化为绝对目录。"""
    if isinstance(base_dir, (str, bytes)):
        raise TypeError("prepare.base_dir 必须是 pathlib.Path（不允许裸字符串，避免隐式相对路径歧义）")
    if not isinstance(base_dir, Path):
        raise TypeError(f"prepare.base_dir 必须是 pathlib.Path，实际 {type(base_dir).__name__}")
    return base_dir


def _validate_prepare_context_consistency(inputs: ObjectiveInputs, context: ObjectiveBuildContext) -> None:
    """校验动态快照与 Inputs 冻结的回合事实一致（防丢字段/跨回合串用）。"""
    robot = inputs.settings.get("robot")
    if robot is None:
        raise ValueError("ObjectiveInputs.settings 缺少 robot 身份（应由工厂 prepare 注入，禁止手写）")
    robot_map = _as_mapping(robot, name="settings.robot")
    for key in ("dt", "joint_names", "actuator_mode"):
        if key not in robot_map:
            raise ValueError(f"ObjectiveInputs.settings.robot 缺少键 {key!r}（应由 prepare 注入）")
    prepared_dt = _require_finite_float(robot_map["dt"], name="settings.robot.dt", exclusive_minimum=0.0)
    if not math.isclose(prepared_dt, context.dt, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"ObjectiveInputs 冻结的 dt={prepared_dt} 与本次 context.dt={context.dt} 不一致；"
            "新回合必须重新 prepare，不得跨回合复用 Inputs"
        )
    prepared_names = tuple(str(name) for name in cast(Any, robot_map["joint_names"]))  # type: ignore[union-attr]
    if prepared_names != context.joint_names:
        raise ValueError(
            f"Inputs 冻结的 joint_names={prepared_names} 与 context.joint_names="
            f"{context.joint_names} 不一致"
        )
    prepared_mode = robot_map["actuator_mode"]
    if prepared_mode != context.actuator_mode:
        raise ValueError(
            f"Inputs 冻结的 actuator_mode={prepared_mode!r} 与 context.actuator_mode="
            f"{context.actuator_mode!r} 不一致"
        )


def _validate_sources_for_build(inputs: ObjectiveInputs) -> None:
    """默认构建函数只装配无声明输入的 tennis_hit。"""
    if inputs.sources:
        raise ValueError(
            f"tennis_hit 不接受声明输入来源，实际 sources={[snapshot.role for snapshot in inputs.sources]}"
        )


# ---------------------------------------------------------------------------
# 默认构建函数：只消费 Inputs + context + 线程独占 env
# ---------------------------------------------------------------------------
def _terminal_base_matrix(value: object, *, name: str) -> F64:
    """把 settings 中的终端基底规范化为 (3,3) 只读矩阵。"""
    if isinstance(value, bool):
        raise TypeError(f"{name} 不允许 bool")
    if isinstance(value, (int, float, np.integer, np.floating)):
        scalar = _require_finite_float(value, name=name, minimum=0.0)
        return scalar * np.eye(3, dtype=np.float64)
    if isinstance(value, (np.ndarray, tuple, list)):
        matrix = np.asarray(value, dtype=np.float64)
    else:
        raise TypeError(f"{name} 必须是数值、序列或数组，实际 {type(value).__name__}")
    if matrix.shape == ():
        scalar = _require_finite_float(float(matrix), name=name, minimum=0.0)
        return scalar * np.eye(3, dtype=np.float64)
    if matrix.shape == (3,):
        if np.any(matrix < 0.0):
            raise ValueError(f"{name} 的对角权重必须 >= 0")
        return np.diag(matrix).astype(np.float64, copy=False)
    if matrix.shape == (3, 3):
        if np.any(np.diag(matrix) < 0.0):
            raise ValueError(f"{name} 的对角权重必须 >= 0")
        return np.array(matrix, dtype=np.float64, copy=True)
    raise ValueError(f"{name} 形状必须是标量、{3} 或 {(3, 3)}，实际 {matrix.shape}")


def _settings_mapping(settings: Mapping[str, object], key: str) -> Mapping[str, object]:
    """读取 settings 的必填子映射，缺失时报明确错误。"""
    if key not in settings:
        raise ValueError(f"ObjectiveInputs.settings 缺少键 {key!r}（应由 normalize_objective_settings 生成）")
    return _as_mapping(settings[key], name=f"settings.{key}")


def _read_env_contract(env: Any) -> tuple[int, int, int, float]:
    """读取并校验规划环境的最小只读合同（维度/dt/FK 摆位），返回 (nq,nx,nu,dt)。

    阶段权重调度需要按 ``context.x_current`` 临时摆位后读取 FK（不得依赖
    调用前 env 的残留仿真状态），因此除只读接口外还要求
    ``get_arm_state``/``set_arm_state``/``update_kinematics`` 可调用。
    """
    required = (
        "NQ",
        "NX",
        "NU",
        "dt",
        "get_ee_pos",
        "get_arm_state",
        "set_arm_state",
        "update_kinematics",
    )
    missing = [name for name in required if not hasattr(env, name)]
    if missing:
        raise TypeError(
            f"构建目标的环境对象必须提供 {required}（RobotEnv 读取合同），缺少 {missing}"
        )
    nq = _require_int(env.NQ, name="env.NQ", minimum=1)
    nx = _require_int(env.NX, name="env.NX", minimum=1)
    nu = _require_int(env.NU, name="env.NU", minimum=1)
    env_dt = _require_finite_float(env.dt, name="env.dt", exclusive_minimum=0.0)
    for method in ("get_ee_pos", "get_arm_state", "set_arm_state", "update_kinematics"):
        if not callable(getattr(env, method)):
            raise TypeError(f"env.{method} 必须可调用")
    return nq, nx, nu, env_dt


def _read_ee_pos(env: Any) -> F64:
    """读取末端位置 (3,)，要求有限数值。"""
    ee_pos = np.asarray(env.get_ee_pos(), dtype=np.float64)
    if ee_pos.shape != (3,):
        raise ValueError(f"env.get_ee_pos() 必须返回形状 (3,)，实际 {ee_pos.shape}")
    if not np.all(np.isfinite(ee_pos)):
        raise ValueError("env.get_ee_pos() 返回非有限值")
    return ee_pos


def _read_ee_pos_at_arm_state(env: Any, x_current: F64) -> F64:
    """按给定臂状态临时摆位并读 FK 末端位置，返回前恢复 env 原状态。

    阶段权重调度必须基于 ``context.x_current`` 的正运动学结果，而不是调用
    前 env 的残留仿真状态；因此先保存 ``get_arm_state()``，临时
    ``set_arm_state(x_current)`` + ``update_kinematics()`` 读取
    ``get_ee_pos()``，最后在 ``finally`` 中恢复原状态并再次更新运动学。
    """
    nx = _require_int(env.NX, name="env.NX", minimum=1)
    saved_state = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    if saved_state.shape != (nx,):
        raise ValueError(
            f"env.get_arm_state() 必须返回形状 ({nx},)，实际 {saved_state.shape}"
        )
    target_state = np.asarray(x_current, dtype=np.float64).copy()
    if target_state.shape != (nx,):
        raise ValueError(
            f"context.x_current 必须为形状 ({nx},)，实际 {target_state.shape}"
        )
    try:
        env.set_arm_state(target_state)
        env.update_kinematics()
        return _read_ee_pos(env)
    finally:
        env.set_arm_state(saved_state)
        env.update_kinematics()


def _limit_value(limits: Mapping[str, object], key: str) -> object:
    """读取本回合规划限位快照中的字段（缺失时明确报错）。"""
    if key not in limits:
        raise ValueError(f"context.limits 缺少键 {key!r}（启用对应软约束项时必需）")
    return limits[key]


def _limit_scalar(
    limits: Mapping[str, object], key: str, *, allow_positive_infinity: bool = False
) -> float:
    """读取正标量限位（可选放行 +Inf 表示"无上限"）。

    ``max_tcp_speed=+Inf`` 是 :class:`RobotLimits.from_config` 既有语义中
    "关闭 TCP 限速"的无上限表示；只有显式声明该语义的字段才允许，NaN 与
    负 Inf 一律拒绝。
    """
    value = float(cast(Any, _limit_value(limits, key)))
    if math.isnan(value):
        raise ValueError(f"context.limits.{key} 不允许 NaN，实际 {value!r}")
    if value <= 0.0:
        raise ValueError(f"context.limits.{key} 必须 > 0，实际 {value!r}")
    if math.isinf(value) and not allow_positive_infinity:
        raise ValueError(f"context.limits.{key} 必须是有限数值，实际 {value!r}")
    return value


def _resolve_tube_config(settings: Mapping[str, object]) -> TubeConfig:
    """从 settings 构造 TubeConfig（未声明时使用目标工厂显式缺省）。"""
    if "tube" not in settings:
        return TubeConfig()
    tube_settings = _settings_mapping(settings, "tube")
    config_kwargs: dict[str, object] = {}
    for key in _TUBE_FLOAT_KEYS:
        if key in tube_settings:
            config_kwargs[key] = float(tube_settings[key])  # type: ignore[arg-type]
    if "tube_cost_mode" in tube_settings:
        config_kwargs["tube_cost_mode"] = str(tube_settings["tube_cost_mode"])
    if "use_softmin_terminal" in tube_settings:
        config_kwargs["use_softmin_terminal"] = bool(tube_settings["use_softmin_terminal"])
    return TubeConfig(**config_kwargs)  # type: ignore[arg-type]


def build_objective(
    inputs: ObjectiveInputs,
    context: ObjectiveBuildContext,
    env: object,
) -> PlanningObjective:
    """默认构建函数：把冻结事实 + 本次动态快照装配为固定权重的规划目标。

    本函数不重复 ``prepare``、不读文件；每次调用返回独立实例，因此两个
    并发规划请求不会共享可写导数/FK 缓冲。阶段权重调度会按
    ``context.x_current`` 临时摆位 env（``set_arm_state`` +
    ``update_kinematics``）读取正运动学末端位置，并在 ``finally`` 中恢复
    调用前的 env 状态，因此结果与调用前 env 残留仿真状态无关。

    装配内容（formula_version="2"）::

        J = Σ_k [ ½ uᵀ R u + ½ Q_velocity ||qdot||² (+ 软约束项) ]
            + ½||p_ee - p_hit||²_Qp + ½||v_ee - v_hit||²_Qv
              + ½ Q_n ||n - n_des||²
            + J_du (ControlDifferencePenalty，可选)
            + Σ_k transition (DiscreteAccelerationPenalty，Q_acceleration>0 时)

    其中 ``Qp/Qv`` 由 ``terminal_schedule`` 按
    ``||FK(context.x_current) - context.p_schedule||`` 做 sigmoid 调度
    （``p_schedule`` 是生产 ``p_hit_new``：含空间扰动/候选重选，不含随挥
    偏移；与终端击球目标 ``context.p_hit`` 区分）；消融模式经
    ``assemble_tennis_local_cost`` 接管。

    Args:
        inputs: 本回合 ``prepare`` 产出的不可变事实。
        context: 本次请求的只读动态快照（绝对起点/horizon/击打目标/限位）。
        env: 调用方线程独占的规划环境；构建期会临时摆位到
            ``context.x_current`` 并在返回前恢复原状态。

    Returns:
        独占的 ``PlanningObjective``（固定权重，无回合缓存）。

    Raises:
        TypeError/ValueError: 类型、维度、dt 或"Inputs ↔ context"一致性问题。
        NotImplementedError: ``tennis_joint_reference`` 构建未接入（T7）。
        RuntimeError: ``Q_acceleration>0`` 但 T5 离散加速度惩罚不可用。
    """
    if not isinstance(inputs, ObjectiveInputs):
        raise TypeError(f"build_objective 需要 ObjectiveInputs，实际 {type(inputs).__name__}")
    if not isinstance(context, ObjectiveBuildContext):
        raise TypeError(f"build_objective 需要 ObjectiveBuildContext，实际 {type(context).__name__}")
    if inputs.spec.id not in BUILTIN_OBJECTIVE_IDS:
        raise ValueError(f"未知目标 id={inputs.spec.id!r}；内置目标只允许 {BUILTIN_OBJECTIVE_IDS}")
    _validate_prepare_context_consistency(inputs, context)
    if inputs.spec.id == "tennis_hit":
        _validate_sources_for_build(inputs)
    else:
        _validate_reference_sources(inputs)

    nq, nx, nu, env_dt = _read_env_contract(env)
    if (nq, nx, nu) != (context.nq, context.nx, context.nu):
        raise ValueError(
            f"环境维度 (NQ,NX,NU)=({nq},{nx},{nu}) 与 context=({context.nq},{context.nx},{context.nu}) 不一致"
        )
    if not math.isclose(env_dt, context.dt, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"env.dt={env_dt} 与 context.dt={context.dt} 不一致")

    # 延迟导入：阶段阈值唯一实现在配置层，避免 objectives.factory 与
    # configuration.objectives 的导入期循环。
    from src.sim.configuration.objectives import select_motion_phase

    settings = inputs.settings
    phases = _settings_mapping(settings, "phases")
    phase_name = select_motion_phase(context.k_hit)
    phase = _as_mapping(phases[phase_name], name=f"settings.phases.{phase_name}")
    q_velocity = _require_finite_float(phase["Q_velocity"], name=f"settings.phases.{phase_name}.Q_velocity", minimum=0.0)
    q_control_difference = _require_finite_float(
        phase["Q_control_difference"],
        name=f"settings.phases.{phase_name}.Q_control_difference",
        minimum=0.0,
    )
    q_acceleration = _require_finite_float(
        phase["Q_acceleration"],
        name=f"settings.phases.{phase_name}.Q_acceleration",
        minimum=0.0,
    )

    schedule = _settings_mapping(settings, "terminal_schedule")
    scale_far_p = _require_finite_float(schedule["Q_p_scale_far"], name="settings.terminal_schedule.Q_p_scale_far", exclusive_minimum=0.0)
    scale_far_v = _require_finite_float(schedule["Q_v_scale_far"], name="settings.terminal_schedule.Q_v_scale_far", exclusive_minimum=0.0)
    scale_near_p = _require_finite_float(schedule["Q_p_scale_near"], name="settings.terminal_schedule.Q_p_scale_near", exclusive_minimum=0.0)
    scale_near_v = _require_finite_float(schedule["Q_v_scale_near"], name="settings.terminal_schedule.Q_v_scale_near", exclusive_minimum=0.0)
    sigmoid_center = _require_finite_float(schedule["sigmoid_center"], name="settings.terminal_schedule.sigmoid_center")
    sigmoid_width = _require_finite_float(schedule["sigmoid_width"], name="settings.terminal_schedule.sigmoid_width", exclusive_minimum=0.0)

    # 阶段权重调度：按 context.x_current 的正运动学末端位置与未偏移调度目标
    # p_schedule（生产 p_hit_new）的距离做 sigmoid；不得使用调用前 env 的
    # 残留仿真状态。_read_ee_pos_at_arm_state 内部负责恢复 env 原状态。
    ee_pos = _read_ee_pos_at_arm_state(env, context.x_current)
    pos_err = float(np.linalg.norm(ee_pos - context.p_schedule))
    schedule_weight = _sigmoid((pos_err - sigmoid_center) / sigmoid_width)
    q_p_scale = scale_near_p + (scale_far_p - scale_near_p) * schedule_weight
    q_v_scale = scale_near_v + (scale_far_v - scale_near_v) * schedule_weight

    q_p_mat = q_p_scale * _terminal_base_matrix(settings["Q_p_base"], name="settings.Q_p_base")
    q_v_mat = q_v_scale * _terminal_base_matrix(settings["Q_v_base"], name="settings.Q_v_base")
    normal_weight = _require_finite_float(settings["normal_weight"], name="settings.normal_weight", minimum=0.0)
    effort_weight = _require_finite_float(settings["R"], name="settings.R", minimum=0.0)
    # R 退火属于目标静态装配：必须在目标构建时固化，规划期不得再调用
    # set_R_schedule 改变评分（B2-continuation 合同）。
    r_schedule = _r_decay_schedule(settings, context, env=env)

    running_terms: list[object] = [
        ControlEffortTerm(
            effort_weight,
            R_schedule=r_schedule,
            actuator_mode=1 if context.actuator_mode == "position" else 0,
            NU=context.nu,
        )
    ]
    if q_velocity > 0.0:
        running_terms.append(JointVelocityTerm(q_velocity, NQ=context.nq, NX=context.nx))

    limits = context.limits
    tcp_soft_weight = 0.0
    tcp_soft_threshold: float | None = None
    if "Q_tcp_soft" in settings:
        tcp_weight = float(settings["Q_tcp_soft"])  # type: ignore[arg-type]
        if tcp_weight > 0.0:
            max_tcp_speed = _limit_scalar(
                limits, "max_tcp_speed", allow_positive_infinity=True
            )
            ratio = _require_finite_float(settings["tcp_soft_ratio"], name="settings.tcp_soft_ratio", exclusive_minimum=0.0)  # type: ignore[arg-type]
            threshold = ratio * max_tcp_speed
            if math.isnan(threshold) or threshold <= 0.0:
                raise ValueError("tcp_soft_ratio * limits.max_tcp_speed 必须 > 0")
            tcp_soft_weight = tcp_weight
            tcp_soft_threshold = threshold if math.isfinite(threshold) else None
            running_terms.append(
                TcpSoftTerm(
                    tcp_weight,
                    threshold,
                    NQ=context.nq,
                    NX=context.nx,
                    threshold_definition="ratio_times_limit",
                    threshold_scale=ratio,
                )
            )
    qdot_limit_weight = 0.0
    qdot_limit_ratio: float | None = None
    qdot_limit_thresholds: tuple[float, ...] = ()
    qdot_limit_raw_thresholds: tuple[float, ...] = ()
    if "Q_qdot_limit" in settings:
        qdot_weight = float(settings["Q_qdot_limit"])  # type: ignore[arg-type]
        if qdot_weight > 0.0:
            qdot_limit_weight = qdot_weight
            ratio = _require_finite_float(settings["qdot_limit_ratio"], name="settings.qdot_limit_ratio", exclusive_minimum=0.0)  # type: ignore[arg-type]
            qdot_limit_ratio = ratio
            raw_thresholds = np.asarray(_limit_value(limits, "qdot_max"), dtype=np.float64)
            if raw_thresholds.shape == ():
                raw_thresholds = np.full(context.nq, float(raw_thresholds), dtype=np.float64)
            if raw_thresholds.shape != (context.nq,):
                raise ValueError(
                    f"context.limits.qdot_max 形状必须是标量或 ({context.nq},)，实际 {raw_thresholds.shape}"
                )
            if not np.all(np.isfinite(raw_thresholds)) or np.any(raw_thresholds <= 0.0):
                raise ValueError("context.limits.qdot_max 必须全为有限正数")
            thresholds = ratio * raw_thresholds
            qdot_limit_raw_thresholds = tuple(
                float(value) for value in raw_thresholds.ravel()
            )
            qdot_limit_thresholds = tuple(float(value) for value in thresholds.ravel())
            running_terms.append(
                QdotLimitTerm(
                    qdot_weight,
                    thresholds,
                    NQ=context.nq,
                    NX=context.nx,
                    threshold_definition="ratio_times_limit",
                    threshold_scale=ratio,
                    raw_thresholds=raw_thresholds,
                )
            )

    extra_terminal_terms: tuple[object, ...] = ()
    if inputs.spec.id == "tennis_joint_reference":
        reference_running, reference_terminal = _build_reference_terms(inputs, context)
        running_terms.append(reference_running)
        extra_terminal_terms = (reference_terminal,)

    control_difference: ControlDifferencePenalty | None = None
    if q_control_difference > 0.0:
        weights = np.broadcast_to(
            np.eye(context.nu, dtype=np.float64) * q_control_difference,
            (context.horizon, context.nu, context.nu),
        ).copy()
        control_difference = ControlDifferencePenalty(weights)

    transitions: tuple[object, ...] = ()
    if q_acceleration > 0.0:
        try:
            from src.ilqt.objectives.penalties import DiscreteAccelerationPenalty
        except ImportError as exc:  # pragma: no cover - 防御性兜底
            raise RuntimeError(
                "Q_acceleration>0 需要 T5 的 DiscreteAccelerationPenalty，但当前工作树不可用"
            ) from exc
        acceleration_weights = np.broadcast_to(
            np.eye(context.nq, dtype=np.float64) * q_acceleration,
            (context.horizon, context.nq, context.nq),
        ).copy()
        transitions = (DiscreteAccelerationPenalty(acceleration_weights, context.dt, context.nq),)

    hit_term = TerminalHitTerm(
        context.p_hit,
        context.v_hit,
        q_p_mat,
        q_v_mat,
        normal_weight,
        context.n_des,
        NX=context.nx,
        NQ=context.nq,
    )
    tube_config = _resolve_tube_config(settings)
    local_cost = assemble_tennis_local_cost(
        cast(Any, env),
        cast(Any, running_terms),
        hit_term,
        cast(Any, extra_terminal_terms),
        context.tube,
        tube_config,
        context.ablation_mode,
        horizon=context.horizon,
    )

    effective_identity = _effective_identity(
        context=context,
        phase_name=phase_name,
        pos_err=pos_err,
        schedule_weight=schedule_weight,
        q_p_scale=q_p_scale,
        q_v_scale=q_v_scale,
        effort_weight=effort_weight,
        q_velocity=q_velocity,
        q_control_difference=q_control_difference,
        q_acceleration=q_acceleration,
        normal_weight=normal_weight,
        q_p_mat=q_p_mat,
        q_v_mat=q_v_mat,
        r_schedule=r_schedule,
        local_cost=local_cost,
        control_difference=control_difference,
        transitions=transitions,
        tcp_soft_weight=tcp_soft_weight,
        tcp_soft_threshold=tcp_soft_threshold,
        qdot_limit_weight=qdot_limit_weight,
        qdot_limit_ratio=qdot_limit_ratio,
        qdot_limit_thresholds=qdot_limit_thresholds,
        qdot_limit_raw_thresholds=qdot_limit_raw_thresholds,
    )

    _LOGGER.debug(
        "目标实例已构建: id=%s phase=%s k_hit=%d horizon=%d ablation=%s dt=%.6g",
        inputs.spec.id,
        phase_name,
        context.k_hit,
        context.horizon,
        context.ablation_mode,
        context.dt,
    )
    return PlanningObjective(
        local_cost=local_cost,
        control_difference=control_difference,
        transitions=cast(Any, transitions),
        effective_identity=effective_identity,
    )


def _validate_reference_sources(inputs: ObjectiveInputs) -> None:
    """参考目标需要恰好一个 ``joint_reference`` 角色输入快照。"""
    roles = tuple(snapshot.role for snapshot in inputs.sources)
    if roles != ("joint_reference",):
        raise ValueError(
            "tennis_joint_reference 需要恰好一个 role='joint_reference' 的输入快照，"
            f"实际 roles={roles}"
        )


def _build_reference_terms(
    inputs: ObjectiveInputs,
    context: ObjectiveBuildContext,
) -> tuple[object, object]:
    """按绝对 request_step 取窗口，装配参考运行项与参考终端项。

    窗口内容来自 ``prepare`` 时一次读取并冻结的 snapshot（不重读文件），取
    ``[request_step, request_step+N]`` 共 N+1 帧；不足时由
    ``JointReference.window`` 报错，不做插值/补帧。
    """
    from src.ilqt.objectives.reference import (
        JointReference,
        JointReferenceRunningTerm,
        JointReferenceTerminalTerm,
    )

    snapshot = inputs.sources[0]
    reference = JointReference.from_snapshot(snapshot)
    window = reference.window(
        context.request_step,
        context.horizon,
        context.dt,
        context.joint_names,
    )
    params = _as_mapping(inputs.spec.params, name="spec.params")
    running_weight = _require_finite_float(
        params["reference_weight"],
        name="spec.params.reference_weight",
        exclusive_minimum=0.0,
    )
    terminal_weight = _require_finite_float(
        params["terminal_reference_weight"],
        name="spec.params.terminal_reference_weight",
        minimum=0.0,
    )
    return (
        JointReferenceRunningTerm(window, running_weight),
        JointReferenceTerminalTerm(window, terminal_weight),
    )


def _r_decay_schedule(
    settings: Mapping[str, object],
    context: ObjectiveBuildContext,
    *,
    env: object,
) -> np.ndarray | None:
    """按 settings.r_decay 在目标构建期计算 R 退火调度（规划期不再改评分）。"""
    if "r_decay" not in settings:
        return None
    section = _as_mapping(settings["r_decay"], name="settings.r_decay")
    use_decay = section["use_r_decay"]
    if not isinstance(use_decay, bool):
        raise TypeError(
            f"settings.r_decay.use_r_decay 必须是 bool，实际 {type(use_decay).__name__}"
        )
    if not use_decay or context.actuator_mode == "position":
        return None
    ratio = _require_finite_float(
        section["ratio"], name="settings.r_decay.ratio", minimum=0.0
    )
    effort_weight = _require_finite_float(
        settings["R"], name="settings.R", minimum=0.0
    )
    # 复用既有退火公式实现（RM65 关节 1 特殊衰减 / R1D 均匀比例的差异由
    # _is_bound_env 判定），不在目标模块复制公式。
    from src.ilqt.mpc_helpers import _is_bound_env, compute_r_schedule

    schedule = compute_r_schedule(
        context.horizon_full,
        effort_weight,
        decay_ratio=ratio,
        n_joints=context.nu,
        uniform_decay=_is_bound_env(cast(Any, env)),
    )
    schedule = np.asarray(schedule, dtype=np.float64)
    # 既有实现返回 (steps, n_joints)，也允许逐关节均匀的 (steps,)。
    if schedule.shape == (context.horizon_full,) or schedule.ndim == 2 and schedule.shape == (context.horizon_full, context.nu):
        pass
    else:
        raise RuntimeError(
            "compute_r_schedule 返回形状必须为 "
            f"({context.horizon_full},) 或 ({context.horizon_full}, {context.nu})，"
            f"实际 {schedule.shape}"
        )
    return np.array(schedule[: context.horizon], dtype=np.float64, copy=True)


def _term_descriptor_identity(descriptor: TermDescriptor) -> dict[str, object]:
    """把项描述符投影为可冻结的有限 JSON 映射（describe_effective 用）。

    项自身声明的 ``effective_definition``（权重矩阵内容/阈值/动态限位/
    积分与求导方法）原样进入身份；未声明时记 ``None``，不读取私有属性。
    """
    definition = descriptor.effective_definition
    return {
        "id": descriptor.id,
        "role": descriptor.role,
        "enabled": bool(descriptor.enabled),
        "weight_values": tuple(float(value) for value in descriptor.weight_values),
        "weight_shape": tuple(int(value) for value in descriptor.weight_shape),
        "units": descriptor.units,
        "gradient_method": descriptor.gradient_method,
        "hessian_method": descriptor.hessian_method,
        "effective_definition": (
            None if definition is None else dict(definition)
        ),
    }


def _r_schedule_identity(schedule: np.ndarray | None) -> dict[str, object]:
    """把构建期实际生效的 R 退火序列投影为摘要（无退火时只声明 active=False）。

    摘要包含目标规划窗口内实际使用的行（``_r_decay_schedule`` 已截到
    horizon）的形状、内容哈希与首/末行，供 reporting 实例身份哈希消费。
    """
    if schedule is None:
        return {"active": False}
    array = np.ascontiguousarray(np.asarray(schedule, dtype=np.float64))
    first: tuple[float, ...]
    last: tuple[float, ...]
    if array.ndim == 1:
        first = (float(array[0]),) if array.size else ()
        last = (float(array[-1]),) if array.size else ()
    else:
        first = tuple(float(value) for value in array[0].ravel()) if array.size else ()
        last = tuple(float(value) for value in array[-1].ravel()) if array.size else ()
    return {
        "active": True,
        "shape": tuple(int(value) for value in array.shape),
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "first": first,
        "last": last,
    }


def _effective_identity(
    *,
    context: ObjectiveBuildContext,
    phase_name: str,
    pos_err: float,
    schedule_weight: float,
    q_p_scale: float,
    q_v_scale: float,
    effort_weight: float,
    q_velocity: float,
    q_control_difference: float,
    q_acceleration: float,
    normal_weight: float,
    q_p_mat: F64,
    q_v_mat: F64,
    r_schedule: np.ndarray | None,
    local_cost: object,
    control_difference: object | None,
    transitions: Sequence[object],
    tcp_soft_weight: float,
    tcp_soft_threshold: float | None,
    qdot_limit_weight: float,
    qdot_limit_ratio: float | None = None,
    qdot_limit_thresholds: tuple[float, ...] = (),
    qdot_limit_raw_thresholds: tuple[float, ...] = (),
) -> dict[str, object]:
    """汇总目标实际生效配置（E1 实例身份上游唯一事实）。

    只表达本次构建真实使用的调度/权重/项清单，全部数值有限（无上限的
    ``inf`` 阈值以 ``None`` 表示并由 ``enabled`` 声明生效性）；不依赖 env、
    文件路径或目标 ID 分支，也不复制求解器逻辑。项的有效定义由项自身
    公开声明（``effective_definition``），本函数只负责投影，不补造数值。
    """
    terms: list[dict[str, object]] = []
    definitions = declared_term_definitions(local_cost)
    describe_local = getattr(local_cost, "describe", None)
    if callable(describe_local):
        for descriptor in describe_local():
            if isinstance(descriptor, TermDescriptor):
                row = _term_descriptor_identity(descriptor)
                if row["effective_definition"] is None and descriptor.id in definitions:
                    row["effective_definition"] = dict(definitions[descriptor.id])
                terms.append(row)
    if control_difference is not None:
        control_difference_definition = getattr(
            control_difference, "effective_definition", None
        )
        terms.append(
            {
                "id": "control_difference:0:ControlDifferencePenalty",
                "role": "control_difference",
                "enabled": True,
                "weight_values": (float(q_control_difference),),
                "weight_shape": (int(context.horizon), int(context.nu), int(context.nu)),
                "units": "u^2",
                "gradient_method": "analytic",
                "hessian_method": "analytic",
                "effective_definition": (
                    None
                    if control_difference_definition is None
                    else dict(control_difference_definition)
                ),
            }
        )
    for index, transition in enumerate(transitions):
        describe_transition = getattr(transition, "describe", None)
        if not callable(describe_transition):
            continue
        descriptor = describe_transition(context.horizon)
        if not isinstance(descriptor, TermDescriptor):
            continue
        row = _term_descriptor_identity(descriptor)
        # 与 reporting 的 duck-type 约定一致：覆盖为带序号的 transition id。
        row["id"] = f"transition:{index}:{type(transition).__name__}"
        terms.append(row)
    return {
        "horizon": int(context.horizon),
        "horizon_full": int(context.horizon_full),
        "motion_phase": phase_name,
        "terminal_schedule": {
            "pos_err": float(pos_err),
            "sigmoid_weight": float(schedule_weight),
            "q_p_scale": float(q_p_scale),
            "q_v_scale": float(q_v_scale),
        },
        "r_schedule": _r_schedule_identity(r_schedule),
        "terms": tuple(terms),
        "effective_weights": {
            "R": float(effort_weight),
            "Q_velocity": float(q_velocity),
            "terminal_Q_p": tuple(float(value) for value in np.asarray(q_p_mat, dtype=np.float64).ravel()),
            "terminal_Q_v": tuple(float(value) for value in np.asarray(q_v_mat, dtype=np.float64).ravel()),
            "normal_weight": float(normal_weight),
            "W_du": float(q_control_difference),
            "W_acc": float(q_acceleration),
            "tcp_soft": {
                "enabled": bool(tcp_soft_threshold is not None or tcp_soft_weight > 0.0),
                "weight": float(tcp_soft_weight),
                "threshold": None if tcp_soft_threshold is None else float(tcp_soft_threshold),
            },
            "qdot_limit": {
                "enabled": bool(qdot_limit_weight > 0.0),
                "weight": float(qdot_limit_weight),
                **(
                    {
                        "ratio": (
                            None
                            if qdot_limit_ratio is None
                            else float(qdot_limit_ratio)
                        ),
                        "raw_thresholds": tuple(
                            float(value) for value in qdot_limit_raw_thresholds
                        ),
                        "thresholds": tuple(
                            float(value) for value in qdot_limit_thresholds
                        ),
                    }
                    if qdot_limit_weight > 0.0
                    else {}
                ),
            },
        },
    }


def _tube_config_to_settings(tube_config: object) -> dict[str, object]:
    """把 TubeConfig（dataclass 或映射）投影为 settings 白名单子集。"""
    if tube_config is None:
        return {}
    if isinstance(tube_config, Mapping):
        raw: dict[str, object] = dict(tube_config)
    else:
        raw = {}
        for key in (*_TUBE_FLOAT_KEYS, "tube_cost_mode", "use_softmin_terminal"):
            if hasattr(tube_config, key):
                raw[key] = getattr(tube_config, key)
    allowed = set(_TUBE_FLOAT_KEYS) | {"tube_cost_mode", "use_softmin_terminal"}
    return {key: raw[key] for key in raw if key in allowed}


def env_joint_names(env: object) -> tuple[str, ...]:
    """从规划环境模型读取主动关节名（直接入口未显式绑定关节名时的缺省）。

    V12 生产路径由机器人 bundle 显式注入 joint_names；直接 MPC/do_replan
    入口没有 bundle 时，按模型前 nq 个关节名补全，保证两阶段工厂的
    prepare 与 build context 使用同一组名字（仅 tennis_hit 允许无外部参考）。

    Args:
        env: 规划环境（RobotEnv 协议；需 NQ 与 model 属性，缺模型时回退）。

    Returns:
        长度为 nq 的唯一关节名元组。

    Raises:
        ValueError: 环境未提供合法 NQ，或模型关节名不足/重复。
    """
    raw_nq = getattr(env, "NQ", None)
    if not isinstance(raw_nq, int) or raw_nq < 1:
        raise ValueError(f"env.NQ 非法，无法推导 joint_names：{raw_nq!r}")
    names: list[str] = []
    model = getattr(env, "model", None)
    joint_fn = getattr(model, "joint", None)
    if callable(joint_fn):
        for index in range(raw_nq):
            try:
                name = str(joint_fn(index).name)
            except (IndexError, AttributeError, TypeError):
                break
            names.append(name)
    if len(names) != raw_nq or len(set(names)) != len(names):
        names = [f"joint{index + 1}" for index in range(raw_nq)]
    return tuple(names)


def default_objective_spec() -> ObjectiveSpec:
    """返回缺省目标的规范化 spec（生产默认 ``tennis_hit``，无外部输入）。"""
    return normalize_objective_spec(
        ObjectiveSpec(
            id="tennis_hit", params=cast(Any, {}), spec_version=_SUPPORTED_SPEC_VERSION
        )
    )


def objective_settings_from_config(
    config: object,
    *,
    motion_weights: Mapping[str, object] | object | None = None,
    tube_config: object | None = None,
    cost_config: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """把运行期配置汇总为目标 settings 原始映射（交给唯一 normalize 入口）。

    接收 ``MPCConfig`` 等对象或 ``ResolvedV12Config.mpc_config`` 映射；只读取
    影响目标评分的静态参数，不复制 Task4 的运动权重公式（缺失时委托配置层
    :func:`src.sim.configuration.objectives.resolve_mpc_config_motion_weights`，
    并沿用直接 ``MPCConfig`` 调用者的原 ``config.cost_config`` 来源）。
    """
    config_is_mapping = isinstance(config, Mapping)
    config_map: Mapping[str, object] = (
        cast(Mapping[str, object], config) if config_is_mapping else {}
    )
    merged_cost: Mapping[str, object] | None = cost_config
    if merged_cost is None and not config_is_mapping:
        candidate = getattr(config, "cost_config", None)
        if isinstance(candidate, Mapping):
            merged_cost = candidate

    def _read(key: str, default: object = None) -> object:
        if config_is_mapping:
            return config_map.get(key, default)
        return getattr(config, key, default)

    def _pick(key: str, default: object) -> object:
        if merged_cost is not None and key in merged_cost:
            return merged_cost[key]
        if config_is_mapping:
            return config_map.get(key, default)
        return getattr(config, key, default)

    if motion_weights is None:
        motion_weights = _read("motion_weights", None)
    if motion_weights is None:
        if config_is_mapping:
            raise ValueError(
                "映射形式的配置未携带 motion_weights；请同时传入 motion_weights="
                "（ResolvedV12Config.cost_config['motion_weights']）"
            )
        # 延迟导入避免 objectives.factory 与 configuration.objectives 的
        # 导入期循环；换算公式只在配置层维护一份。
        from src.sim.configuration.objectives import (
            resolve_mpc_config_motion_weights,
        )

        dt = getattr(config, "dt", None)
        if dt is None:
            raise ValueError("config 缺少 dt，无法解析运动权重")
        motion_weights, _report = resolve_mpc_config_motion_weights(
            config,
            getattr(config, "cost_config", None),
            dt=float(dt),
        )
    if isinstance(motion_weights, Mapping):
        phases = {
            phase: dict(_as_mapping(motion_weights[phase], name=f"motion_weights.{phase}"))
            for phase in _PHASE_NAMES
        }
    else:
        phases = cast(Any, motion_weights).to_dict()

    resolved_tube = tube_config if tube_config is not None else _read("tube_cfg", None)
    if resolved_tube is None and merged_cost is not None:
        resolved_tube = merged_cost.get("tube")

    def _required(key: str) -> object:
        value = _pick(key, None)
        if value is None:
            raise ValueError(f"无法从配置读取目标静态参数 {key!r}")
        return value

    # 旧 do_replan 的终端基底优先级：cost_config 的 Q_p/Q_v（task YAML 透传）
    # 优先于 MPCConfig 的 Q_p_base/Q_v_base，最后回退 eye(3)。V12 的
    # Q_p_base=2×Q_p 由 configuration/resolution.py 在映射层完成，本工厂
    # 不得再次倍乘。
    _terminal_task_keys = {"Q_p_base": "Q_p", "Q_v_base": "Q_v"}

    def _terminal_base(key: str) -> np.ndarray | float:
        """读取终端基底；旧 do_replan 优先级 Q_p/Q_v → Q_p_base/Q_v_base → eye(3)。"""
        value = _pick(_terminal_task_keys[key], None)
        if value is None:
            value = _pick(key, None)
        if value is None:
            return np.eye(3, dtype=np.float64)
        array = np.asarray(value, dtype=np.float64)
        if array.shape == ():
            # 标量基底保持 Python float 形态，交给
            # normalize_objective_settings/_terminal_base_matrix 按标量处理。
            return float(array)
        return array

    settings: dict[str, object] = {
        "R": _require_finite_float(_required("R"), name="settings.R", minimum=0.0),
        "normal_weight": _require_finite_float(
            _required("normal_weight"), name="settings.normal_weight", minimum=0.0
        ),
        "Q_p_base": _terminal_base("Q_p_base"),
        "Q_v_base": _terminal_base("Q_v_base"),
        "terminal_schedule": {
            "Q_p_scale_far": _read("Q_p_scale_far", 5.0),
            "Q_v_scale_far": _read("Q_v_scale_far", 3.0),
            "Q_p_scale_near": _read("Q_p_scale_near", 8.0),
            "Q_v_scale_near": _read("Q_v_scale_near", 120.0),
            "sigmoid_center": _read("sigmoid_center", 0.10),
            "sigmoid_width": _read("sigmoid_width", 0.03),
        },
        "phases": phases,
        "r_decay": {
            "use_r_decay": bool(_read("use_r_decay", False)),
            "ratio": float(cast(Any, _read("r_decay_ratio", 0.40))),
        },
    }
    for weight_key, ratio_key, default_ratio in (
        ("Q_tcp_soft", "tcp_soft_ratio", 0.8),
        ("Q_qdot_limit", "qdot_limit_ratio", 0.8),
    ):
        weight = _pick(weight_key, None)
        if weight is None:
            continue
        settings[weight_key] = float(weight)  # type: ignore[arg-type]
        settings[ratio_key] = float(_pick(ratio_key, default_ratio))  # type: ignore[arg-type]
    tube_map = _tube_config_to_settings(resolved_tube)
    if tube_map:
        settings["tube"] = tube_map
    return settings
