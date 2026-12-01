"""阶段运动权重（motion weights）单次迁移与冻结。

旧口径的关节平滑权重 ``Q_qdot`` / ``Q_qddot`` / ``Q_du`` 与 far/mid/near
阶段倍率，在 V12 配置解析的最后一处（全部默认与覆盖合并、``dt`` 确定之后）
一次性折算为冻结的三阶段运动权重：

* ``Q_velocity = Q_qdot * m_dot + Q_qddot * m_ddot / dt**2``
  （旧 ``Q_qddot`` 实际惩罚 ``qdot/dt``，因此按 ``dt**2`` 折算为速度权重，
  不再把原权重解释成物理加速度权重）；
* ``Q_control_difference = Q_du * m_du``；
* ``Q_acceleration``：旧键迁移恒为 0（旧口径没有加速度基底）；新定义/快照
  允许显式非负有限值，本批生产默认仍为 0（离散加速度惩罚是否可用由
  ``DefaultObjectiveFactory.prepare`` 在运行时声明）。

迁移只发生在输入适配层：规范化快照带 :data:`MOTION_WEIGHTS_VERSION` 标记，
读取快照时不再迁移（幂等）。公式只有本模块一份——V12 配置解析、
直接 ``MPCConfig`` 调用者与旧 ``build_production_cost``（兼容/测试入口）调用者共用
:func:`resolve_motion_weights` / :func:`resolve_mpc_config_motion_weights`。

阶段划分沿用既有源码事实（``src/ilqt/replan_core.py`` 分阶段平滑度调度）：
``k_hit > 50`` 为 far、``k_hit > 20`` 为 mid、其余为 near，与
``MPCConfig.near_threshold`` 无关。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral, Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # 仅类型标注使用；运行期在函数内懒加载，避免拉高本层依赖。
    from src.ilqt.objectives.types import ObjectiveSpec

_LOGGER = logging.getLogger(__name__)

#: 阶段名（顺序固定为 far/mid/near，报告与快照按此顺序生成）。
PhaseName = Literal["far", "mid", "near"]

#: 规范化快照的版本标记；读取到该标记时不再迁移。
MOTION_WEIGHTS_VERSION = "motion-weights-v1"
#: 规范化快照在 ``cost_config`` 中的键。
MOTION_WEIGHTS_KEY = "motion_weights"
#: 规范化快照版本标记在 ``cost_config`` 中的键。
MOTION_WEIGHTS_VERSION_KEY = "motion_weights_version"

#: 三阶段顺序。
PHASE_NAMES: tuple[PhaseName, ...] = ("far", "mid", "near")

#: far 阶段起始击打步阈值（``k_hit > 50``）。
FAR_HIT_THRESHOLD = 50
#: mid 阶段起始击打步阈值（``k_hit > 20``）。
MID_HIT_THRESHOLD = 20

#: 新定义每个阶段必须完整的权重键。
PHASE_WEIGHT_FIELDS: tuple[str, ...] = (
    "Q_velocity",
    "Q_control_difference",
    "Q_acceleration",
)

#: 旧基底权重键：``(V12 配置键, MPCConfig 字段名)``。
LEGACY_BASE_KEYS: tuple[tuple[str, str], ...] = (
    ("Q_qdot", "Q_qdot_base"),
    ("Q_qddot", "Q_qddot_base"),
    ("Q_du", "Q_du_base"),
)

#: 旧阶段倍率键：``(倍率键, 对应权重名)``。
LEGACY_STAGE_KEYS: tuple[tuple[str, str], ...] = (
    ("Q_qdot_mult", "Q_velocity"),
    ("Q_qddot_mult", "Q_velocity"),
    ("Q_du_mult", "Q_control_difference"),
)

#: V12 解析中“旧平滑权重”的基线来源标签。
#:
#: 这些来源表示默认值或 V12 字面量，不是用户显式覆盖；只有其余来源
#: （如 ``task_overrides`` / R1D overlay / CLI）才算显式提供旧键。
BASELINE_SOURCE_LABELS: frozenset[str] = frozenset(
    {"default.yaml", "v5_active_hit.yaml", "mpc.yaml", "V12 字面量"}
)

#: 迁移报告使用的顶层公式说明。
MIGRATION_FORMULA = (
    "逐阶段：W_velocity = Q_qdot*m_dot + Q_qddot*m_ddot/dt^2；"
    "W_control_difference = Q_du*m_du；W_acceleration = 0（旧键迁移不产生加速度项）"
)

#: 权重来源类别（写入逐阶段迁移报告）。
_SOURCE_LEGACY = "legacy"
_SOURCE_NEW = "new"
_SOURCE_NORMALIZED = "normalized"


# ---------------------------------------------------------------------------
# 数值校验
# ---------------------------------------------------------------------------


def _require_number(value: Any, *, name: str) -> float:
    """校验为有限实数并返回 float。

    Args:
        value: 待校验值。
        name: 报错时展示的键路径。

    Returns:
        有限 float 值。

    Raises:
        ValueError: 不是实数或不是有限值。
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
            f"{name} 必须是有限数值，实际为 {value!r}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限数值，实际为 {value!r}")
    return result


def _require_nonneg(value: Any, *, name: str) -> float:
    """校验为大于等于 0 的有限实数。

    Args:
        value: 待校验值。
        name: 报错时展示的键路径。

    Returns:
        有限非负 float 值。

    Raises:
        ValueError: 不是有限实数或为负。
    """
    result = _require_number(value, name=name)
    if result < 0.0:
        raise ValueError(f"{name} 必须是大于等于 0 的有限数值，实际为 {value!r}")
    return result


def _require_dt(dt: Any) -> float:
    """校验时间步长为有限正数。

    Args:
        dt: 仿真步长。

    Returns:
        有限正 float 值。

    Raises:
        ValueError: 非实数、非有限或小于等于 0。
    """
    result = _require_number(dt, name="dt")
    if result <= 0.0:
        raise ValueError(f"dt 必须为有限正数（> 0），实际为 {dt!r}")
    return result


def _as_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    """校验为映射结构。

    Args:
        value: 待校验值。
        name: 报错时展示的键路径。

    Returns:
        原映射（只读使用）。

    Raises:
        ValueError: 不是映射。
    """
    if not isinstance(value, Mapping):
        raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
            f"{name} 必须是映射（mapping），实际为 {value!r}"
        )
    return value


# ---------------------------------------------------------------------------
# 冻结数据
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhaseMotionWeights:
    """单个阶段（far/mid/near）的冻结运动权重。

    Attributes:
        Q_velocity: 关节速度项权重（旧 ``Q_qdot`` 与 ``Q_qddot/dt**2`` 的折算和）。
        Q_control_difference: 控制变化率项权重（旧 ``Q_du`` 折算值）。
        Q_acceleration: 离散加速度项权重（生产默认 0；允许显式非负有限值，
            需要 T5 离散加速度惩罚可用才能生效）。
    """

    Q_velocity: float
    Q_control_difference: float
    Q_acceleration: float = 0.0

    def __post_init__(self) -> None:
        """校验并冻结权重（构建后不可变）。"""
        object.__setattr__(
            self,
            "Q_velocity",
            _require_nonneg(self.Q_velocity, name="Q_velocity"),
        )
        object.__setattr__(
            self,
            "Q_control_difference",
            _require_nonneg(
                self.Q_control_difference, name="Q_control_difference"
            ),
        )
        object.__setattr__(
            self,
            "Q_acceleration",
            _require_nonneg(self.Q_acceleration, name="Q_acceleration"),
        )

    def to_dict(self) -> dict[str, float]:
        """返回纯 float 字典（JSON 可序列化）。"""
        return {
            "Q_velocity": self.Q_velocity,
            "Q_control_difference": self.Q_control_difference,
            "Q_acceleration": self.Q_acceleration,
        }


@dataclass(frozen=True)
class MotionWeights:
    """三阶段冻结运动权重。

    Attributes:
        far: far 阶段（``k_hit > 50``）权重。
        mid: mid 阶段（``20 < k_hit <= 50``）权重。
        near: near 阶段（``k_hit <= 20``）权重。
    """

    far: PhaseMotionWeights
    mid: PhaseMotionWeights
    near: PhaseMotionWeights

    def __post_init__(self) -> None:
        """校验三阶段均存在且类型正确。"""
        for phase in PHASE_NAMES:
            value = getattr(self, phase)
            if not isinstance(value, PhaseMotionWeights):
                raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
                    f"MotionWeights.{phase} 必须是 PhaseMotionWeights，"
                    f"实际为 {type(value).__name__}"
                )

    def to_dict(self) -> dict[str, dict[str, float]]:
        """返回三阶段嵌套字典（JSON 可序列化）。"""
        return {phase: getattr(self, phase).to_dict() for phase in PHASE_NAMES}

    def for_hit_step(self, k_hit: int) -> PhaseMotionWeights:
        """按击打步选择阶段权重（生产阶段选择唯一入口）。

        Args:
            k_hit: 当前规划对应的击打步。

        Returns:
            对应阶段的 :class:`PhaseMotionWeights`。

        Raises:
            ValueError: ``k_hit`` 不是非负整数。
        """
        return getattr(self, select_motion_phase(k_hit))


@dataclass(frozen=True)
class PhaseWeightMigration:
    """单个阶段的迁移明细（输入、公式、结果）。

    Attributes:
        phase: 阶段名。
        Q_qdot: 迁移使用的旧速度权重（新定义/快照读取时为 None）。
        Q_qddot: 迁移使用的旧加速度近似权重。
        Q_du: 迁移使用的旧控制变化率权重。
        qdot_multiplier: ``Q_qdot`` 阶段倍率。
        qddot_multiplier: ``Q_qddot`` 阶段倍率。
        du_multiplier: ``Q_du`` 阶段倍率。
        Q_velocity: 迁移结果速度权重。
        Q_control_difference: 迁移结果控制变化率权重。
        Q_acceleration: 迁移结果加速度权重（恒 0）。
        velocity_formula: 速度权重公式与代入值。
        control_difference_formula: 控制变化率权重公式与代入值。
        acceleration_formula: 加速度权重说明。
        input_kind: 输入类别（legacy / new / normalized）。
    """

    phase: str
    Q_qdot: float | None
    Q_qddot: float | None
    Q_du: float | None
    qdot_multiplier: float | None
    qddot_multiplier: float | None
    du_multiplier: float | None
    Q_velocity: float
    Q_control_difference: float
    Q_acceleration: float
    velocity_formula: str
    control_difference_formula: str
    acceleration_formula: str
    input_kind: str

    def to_dict(self) -> dict[str, object]:
        """返回纯 Python 字典（JSON 可序列化）。"""
        return {
            "phase": self.phase,
            "Q_qdot": self.Q_qdot,
            "Q_qddot": self.Q_qddot,
            "Q_du": self.Q_du,
            "qdot_multiplier": self.qdot_multiplier,
            "qddot_multiplier": self.qddot_multiplier,
            "du_multiplier": self.du_multiplier,
            "Q_velocity": self.Q_velocity,
            "Q_control_difference": self.Q_control_difference,
            "Q_acceleration": self.Q_acceleration,
            "velocity_formula": self.velocity_formula,
            "control_difference_formula": self.control_difference_formula,
            "acceleration_formula": self.acceleration_formula,
            "input_kind": self.input_kind,
        }


@dataclass(frozen=True)
class WeightMigrationReport:
    """一次运动权重迁移的可审计报告。

    Attributes:
        migration_version: 迁移版本标记。
        dt: 迁移使用的仿真步长。
        formula: 顶层公式说明。
        phases: 逐阶段迁移明细（far/mid/near 顺序）。
        sources: 迁移实际消费的键来源（只读映射）。
        legacy_keys: 迁移消费的旧键路径。
        already_normalized: 是否直接读取规范化快照（未迁移）。
    """

    migration_version: str
    dt: float
    formula: str
    phases: tuple[PhaseWeightMigration, ...]
    sources: Mapping[str, str]
    legacy_keys: tuple[str, ...]
    already_normalized: bool

    def to_dict(self) -> dict[str, object]:
        """返回纯 Python 字典（JSON 可序列化）。"""
        return {
            "migration_version": self.migration_version,
            "dt": self.dt,
            "formula": self.formula,
            "phases": [phase.to_dict() for phase in self.phases],
            "sources": dict(self.sources),
            "legacy_keys": list(self.legacy_keys),
            "already_normalized": self.already_normalized,
        }


# ---------------------------------------------------------------------------
# 阶段选择
# ---------------------------------------------------------------------------


def select_motion_phase(k_hit: int) -> PhaseName:
    """按击打步选择阶段名（沿用 replan 分阶段平滑度调度规则）。

    源码事实：``src/ilqt/replan_core.py`` 中 ``k_hit_new > 50`` 取
    ``smooth_far``、``> 20`` 取 ``smooth_mid``、其余取 ``smooth_near``；
    与 ``MPCConfig.near_threshold`` 无关。

    Args:
        k_hit: 当前规划对应的击打步。

    Returns:
        ``"far"`` / ``"mid"`` / ``"near"``。

    Raises:
        ValueError: 不是非负整数。
    """
    if isinstance(k_hit, bool) or not isinstance(k_hit, Integral):
        raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
            f"k_hit 必须为非负整数，实际为 {k_hit!r}"
        )
    value = int(k_hit)
    if value < 0:
        raise ValueError(f"k_hit 必须为非负整数，实际为 {k_hit!r}")
    if value > FAR_HIT_THRESHOLD:
        return "far"
    if value > MID_HIT_THRESHOLD:
        return "mid"
    return "near"


# ---------------------------------------------------------------------------
# 解析与迁移
# ---------------------------------------------------------------------------


def _parse_new_phase_weights(
    raw: Any, phase: str
) -> PhaseMotionWeights:
    """解析新定义中单个阶段的三键权重。

    Args:
        raw: 阶段映射。
        phase: 阶段名。

    Returns:
        校验后的阶段权重。

    Raises:
        ValueError: 缺键、未知键或权重非法。
    """
    mapping = _as_mapping(raw, name=f"motion_weights.{phase}")
    unknown = sorted(str(key) for key in mapping if str(key) not in PHASE_WEIGHT_FIELDS)
    if unknown:
        raise ValueError(
            f"motion_weights.{phase} 含未知权重键 {unknown}"
            f"（只允许 {list(PHASE_WEIGHT_FIELDS)}）"
        )
    missing = [field for field in PHASE_WEIGHT_FIELDS if field not in mapping]
    if missing:
        raise ValueError(
            f"motion_weights.{phase} 缺少权重键 {missing}"
            "（三阶段必须三键完整）"
        )
    return PhaseMotionWeights(
        Q_velocity=_require_nonneg(
            mapping["Q_velocity"], name=f"motion_weights.{phase}.Q_velocity"
        ),
        Q_control_difference=_require_nonneg(
            mapping["Q_control_difference"],
            name=f"motion_weights.{phase}.Q_control_difference",
        ),
        Q_acceleration=_require_nonneg(
            mapping["Q_acceleration"],
            name=f"motion_weights.{phase}.Q_acceleration",
        ),
    )


def _parse_new_motion_weights(raw: Any) -> dict[PhaseName, PhaseMotionWeights]:
    """解析完整的新定义三阶段权重。

    Args:
        raw: ``cost.motion_weights`` 映射。

    Returns:
        三阶段权重字典。

    Raises:
        ValueError: 阶段未知/缺失或权重非法。
    """
    mapping = _as_mapping(raw, name=MOTION_WEIGHTS_KEY)
    unknown = sorted(str(key) for key in mapping if str(key) not in PHASE_NAMES)
    if unknown:
        raise ValueError(
            f"{MOTION_WEIGHTS_KEY} 含未知阶段 {unknown}"
            f"（只允许 {list(PHASE_NAMES)}）"
        )
    missing = [phase for phase in PHASE_NAMES if phase not in mapping]
    if missing:
        raise ValueError(
            f"{MOTION_WEIGHTS_KEY} 必须完整提供 far/mid/near 三个阶段，"
            f"缺少 {missing}"
        )
    return {
        phase: _parse_new_phase_weights(mapping[phase], phase)
        for phase in PHASE_NAMES
    }


def _legacy_present_keys(cost: Mapping[str, Any]) -> tuple[str, ...]:
    """返回 cost 中实际出现的旧平滑键路径（不判断来源）。"""
    paths: list[str] = []
    for v12_name, mpc_name in LEGACY_BASE_KEYS:
        if v12_name in cost:
            paths.append(f"cost.{v12_name}")
        if mpc_name in cost:
            paths.append(f"cost.{mpc_name}")
    stage_weights = cost.get("stage_weights")
    if isinstance(stage_weights, Mapping):
        for phase in PHASE_NAMES:
            phase_raw = stage_weights.get(phase)
            if not isinstance(phase_raw, Mapping):
                continue
            for mult_key, _ in LEGACY_STAGE_KEYS:
                if mult_key in phase_raw:
                    paths.append(f"cost.stage_weights.{phase}.{mult_key}")
    return tuple(paths)


def _explicit_legacy_keys(
    cost: Mapping[str, Any], sources: Mapping[str, str]
) -> tuple[str, ...]:
    """返回用户显式提供的旧平滑键路径（基线来源不算显式）。"""
    explicit: list[str] = []
    for path in _legacy_present_keys(cost):
        source = sources.get(path)
        if source is not None and source not in BASELINE_SOURCE_LABELS:
            explicit.append(path)
    return tuple(explicit)


def _read_legacy_bases(
    cost: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, str]]:
    """读取旧基底权重（V12 名或 MPCConfig 字段名，二选一）。

    Args:
        cost: 代价配置映射。

    Returns:
        ``(基底值, 键路径)``，键为 V12 名（``Q_qdot``/``Q_qddot``/``Q_du``）。

    Raises:
        ValueError: 缺少基底或同一权重同时出现两种命名。
    """
    values: dict[str, float] = {}
    paths: dict[str, str] = {}
    missing: list[str] = []
    for v12_name, mpc_name in LEGACY_BASE_KEYS:
        present = [name for name in (v12_name, mpc_name) if name in cost]
        if len(present) == 2:
            raise ValueError(
                f"cost 同时提供 {v12_name} 与 {mpc_name}"
                "（同一权重的两种命名必须二选一）"
            )
        if not present:
            missing.append(v12_name)
            continue
        name = present[0]
        values[v12_name] = _require_nonneg(cost[name], name=f"cost.{name}")
        paths[v12_name] = f"cost.{name}"
    if missing:
        raise ValueError(
            f"缺少旧平滑权重 {missing}（旧键仅用于输入适配层，"
            "新配置请改用 cost.motion_weights）"
        )
    return values, paths


def _read_stage_multipliers(
    cost: Mapping[str, Any],
) -> tuple[dict[PhaseName, tuple[float, float, float]], dict[str, str]]:
    """读取 far/mid/near 三阶段旧倍率。

    Args:
        cost: 代价配置映射。

    Returns:
        ``(逐阶段倍率, 键路径)``；倍率顺序为 ``(qdot, qddot, du)``。

    Raises:
        ValueError: 缺少阶段映射或倍率键。
    """
    stage_weights = cost.get("stage_weights")
    if not isinstance(stage_weights, Mapping):
        raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
            "缺少 cost.stage_weights 阶段倍率（旧键迁移需要 far/mid/near "
            "三阶段倍率）"
        )
    multipliers: dict[PhaseName, tuple[float, float, float]] = {}
    paths: dict[str, str] = {}
    for phase in PHASE_NAMES:
        raw = stage_weights.get(phase)
        mapping = _as_mapping(raw, name=f"cost.stage_weights.{phase}")
        missing = [key for key, _ in LEGACY_STAGE_KEYS if key not in mapping]
        if missing:
            raise ValueError(
                f"cost.stage_weights.{phase} 缺少倍率键 {missing}"
            )
        multiplier_values = []
        for key, _ in LEGACY_STAGE_KEYS:
            multiplier_values.append(
                _require_number(
                    mapping[key], name=f"cost.stage_weights.{phase}.{key}"
                )
            )
            paths[f"cost.stage_weights.{phase}.{key}"] = (
                f"cost.stage_weights.{phase}.{key}"
            )
        multipliers[phase] = (
            multiplier_values[0],
            multiplier_values[1],
            multiplier_values[2],
        )
    return multipliers, paths


def _velocity_formula(
    qdot: float | None,
    qddot: float | None,
    m_dot: float | None,
    m_ddot: float | None,
    dt: float,
    result: float,
) -> str:
    """生成逐阶段速度权重公式文本。"""
    return (
        "Q_velocity = Q_qdot*m_dot + Q_qddot*m_ddot/dt^2 = "
        f"{qdot!r}*{m_dot!r} + {qddot!r}*{m_ddot!r}/{dt!r}^2 = {result!r}"
    )


def _control_difference_formula(
    qdu: float | None, m_du: float | None, result: float
) -> str:
    """生成逐阶段控制变化率权重公式文本。"""
    return (
        "Q_control_difference = Q_du*m_du = "
        f"{qdu!r}*{m_du!r} = {result!r}"
    )


def _collect_motion_weights_sources(
    sources: Mapping[str, str], *, include_legacy: bool, cost: Mapping[str, Any]
) -> dict[str, str]:
    """收集迁移实际消费的键来源（只保留存在的来源路径）。"""
    collected: dict[str, str] = {}
    candidates: list[str] = []
    if include_legacy:
        candidates.extend(_legacy_present_keys(cost))
        candidates.extend(
            [f"cost.{v12_name}" for v12_name, _ in LEGACY_BASE_KEYS]
        )
    candidates.extend(
        [
            f"cost.{MOTION_WEIGHTS_KEY}",
            f"cost.{MOTION_WEIGHTS_VERSION_KEY}",
        ]
    )
    for path in candidates:
        if path in collected:
            continue
        source = sources.get(path)
        if source is not None:
            collected[path] = source
    # 新定义/快照通常以叶子键形式记录来源（覆盖层逐键写 sources）
    for path in sorted(sources):
        if path.startswith(f"cost.{MOTION_WEIGHTS_KEY}."):
            collected[path] = sources[path]
    return collected


def _build_report(
    *,
    dt: float,
    phases: tuple[PhaseWeightMigration, ...],
    sources: Mapping[str, str],
    legacy_keys: tuple[str, ...],
    already_normalized: bool,
    formula: str = MIGRATION_FORMULA,
) -> WeightMigrationReport:
    """组装迁移报告（来源转为只读映射）。"""
    return WeightMigrationReport(
        migration_version=MOTION_WEIGHTS_VERSION,
        dt=dt,
        formula=formula,
        phases=phases,
        sources=MappingProxyType(dict(sources)),
        legacy_keys=legacy_keys,
        already_normalized=already_normalized,
    )


def _motion_weights_from_phases(
    phases: Mapping[PhaseName, PhaseMotionWeights],
) -> MotionWeights:
    """由阶段字典构造冻结 :class:`MotionWeights`。"""
    return MotionWeights(
        far=phases["far"], mid=phases["mid"], near=phases["near"]
    )


def _resolve_from_normalized(
    cost: Mapping[str, Any], dt: float
) -> tuple[MotionWeights, WeightMigrationReport]:
    """读取规范化快照（不再迁移）。"""
    version = cost[MOTION_WEIGHTS_VERSION_KEY]
    if version != MOTION_WEIGHTS_VERSION:
        raise ValueError(
            f"不支持的 motion_weights 版本：{version!r}"
            f"（当前只支持 {MOTION_WEIGHTS_VERSION!r}）"
        )
    if MOTION_WEIGHTS_KEY not in cost:
        raise ValueError(
            f"cost 含 {MOTION_WEIGHTS_VERSION_KEY} 但缺少 "
            f"{MOTION_WEIGHTS_KEY} 规范化快照"
        )
    phases = _parse_new_motion_weights(cost[MOTION_WEIGHTS_KEY])
    phase_reports = tuple(
        PhaseWeightMigration(
            phase=phase,
            Q_qdot=None,
            Q_qddot=None,
            Q_du=None,
            qdot_multiplier=None,
            qddot_multiplier=None,
            du_multiplier=None,
            Q_velocity=phases[phase].Q_velocity,
            Q_control_difference=phases[phase].Q_control_difference,
            Q_acceleration=phases[phase].Q_acceleration,
            velocity_formula="Q_velocity = 直接读取规范化快照（无迁移）",
            control_difference_formula=(
                "Q_control_difference = 直接读取规范化快照（无迁移）"
            ),
            acceleration_formula="Q_acceleration = 直接读取规范化快照（无迁移）",
            input_kind=_SOURCE_NORMALIZED,
        )
        for phase in PHASE_NAMES
    )
    report = _build_report(
        dt=dt,
        phases=phase_reports,
        sources={},
        legacy_keys=(),
        already_normalized=True,
    )
    _LOGGER.info(
        "运动权重读取规范化快照：version=%s dt=%.6g",
        MOTION_WEIGHTS_VERSION,
        dt,
    )
    return _motion_weights_from_phases(phases), report


def _resolve_from_new_definition(
    cost: Mapping[str, Any], dt: float
) -> tuple[MotionWeights, WeightMigrationReport]:
    """读取新定义 ``cost.motion_weights``（无迁移）。"""
    phases = _parse_new_motion_weights(cost[MOTION_WEIGHTS_KEY])
    phase_reports = tuple(
        PhaseWeightMigration(
            phase=phase,
            Q_qdot=None,
            Q_qddot=None,
            Q_du=None,
            qdot_multiplier=None,
            qddot_multiplier=None,
            du_multiplier=None,
            Q_velocity=phases[phase].Q_velocity,
            Q_control_difference=phases[phase].Q_control_difference,
            Q_acceleration=phases[phase].Q_acceleration,
            velocity_formula="Q_velocity = 直接读取新定义（无迁移）",
            control_difference_formula=(
                "Q_control_difference = 直接读取新定义（无迁移）"
            ),
            acceleration_formula="Q_acceleration = 直接读取新定义（无迁移）",
            input_kind=_SOURCE_NEW,
        )
        for phase in PHASE_NAMES
    )
    report = _build_report(
        dt=dt,
        phases=phase_reports,
        sources={},
        legacy_keys=(),
        already_normalized=False,
    )
    return _motion_weights_from_phases(phases), report


def _resolve_from_legacy(
    cost: Mapping[str, Any], sources: Mapping[str, str], dt: float
) -> tuple[MotionWeights, WeightMigrationReport]:
    """旧平滑键单次迁移（公式唯一实现）。"""
    bases, base_paths = _read_legacy_bases(cost)
    multipliers, stage_paths = _read_stage_multipliers(cost)
    qdot = bases["Q_qdot"]
    qddot = bases["Q_qddot"]
    qdu = bases["Q_du"]
    converted: dict[PhaseName, PhaseMotionWeights] = {}
    phase_reports: list[PhaseWeightMigration] = []
    for phase in PHASE_NAMES:
        m_dot, m_ddot, m_du = multipliers[phase]
        # 旧 Q_qddot 实际惩罚 qdot/dt，故按 dt² 折算为速度权重。
        w_velocity = qdot * m_dot + qddot * m_ddot / (dt * dt)
        w_control_difference = qdu * m_du
        phase_weights = PhaseMotionWeights(
            Q_velocity=w_velocity,
            Q_control_difference=w_control_difference,
            Q_acceleration=0.0,
        )
        converted[phase] = phase_weights
        phase_reports.append(
            PhaseWeightMigration(
                phase=phase,
                Q_qdot=qdot,
                Q_qddot=qddot,
                Q_du=qdu,
                qdot_multiplier=m_dot,
                qddot_multiplier=m_ddot,
                du_multiplier=m_du,
                Q_velocity=phase_weights.Q_velocity,
                Q_control_difference=phase_weights.Q_control_difference,
                Q_acceleration=phase_weights.Q_acceleration,
                velocity_formula=_velocity_formula(
                    qdot, qddot, m_dot, m_ddot, dt, phase_weights.Q_velocity
                ),
                control_difference_formula=_control_difference_formula(
                    qdu, m_du, phase_weights.Q_control_difference
                ),
                acceleration_formula=(
                    "Q_acceleration = 0（旧键迁移不推导离散加速度项）"
                ),
                input_kind=_SOURCE_LEGACY,
            )
        )

    consumed_sources: dict[str, str] = {}
    for path in (*base_paths.values(), *stage_paths.values()):
        if path in sources:
            consumed_sources[path] = sources[path]
    legacy_keys = tuple(base_paths.values()) + tuple(stage_paths.values())
    report = _build_report(
        dt=dt,
        phases=tuple(phase_reports),
        sources=consumed_sources,
        legacy_keys=legacy_keys,
        already_normalized=False,
    )
    _LOGGER.info(
        "运动权重单次迁移：dt=%.6g Q_qdot=%.6g Q_qddot=%.6g Q_du=%.6g "
        "W_velocity=%s",
        dt,
        qdot,
        qddot,
        qdu,
        [converted[phase].Q_velocity for phase in PHASE_NAMES],
    )
    return _motion_weights_from_phases(converted), report


def resolve_motion_weights(
    cost: Mapping[str, object],
    sources: Mapping[str, str],
    dt: float,
) -> tuple[MotionWeights, WeightMigrationReport]:
    """把合并后的代价配置解析为冻结三阶段运动权重（单次迁移入口）。

    优先级：

    1. 带版本标记的规范化快照（``cost.motion_weights_version``）→ 直接读取，
       不再迁移（幂等）；
    2. 新定义 ``cost.motion_weights``（三阶段必须完整）→ 直接读取；若旧键
       同时被用户显式提供（来源不在基线集合）则拒绝，避免双源；
    3. 旧平滑键（``Q_qdot``/``Q_qddot``/``Q_du`` + far/mid/near 倍率）→
       按唯一公式迁移一次。

    Args:
        cost: 已合并全部默认与覆盖的代价配置映射。
        sources: 键路径 → 来源标签（用于识别“显式旧键”与审计）。
        dt: 已确定的仿真步长。

    Returns:
        ``(冻结三阶段权重, 可审计迁移报告)``。

    Raises:
        ValueError: ``dt`` 非法、新旧定义混用、未知/缺失键、NaN/Inf 或负权重。
    """
    dt_value = _require_dt(dt)

    if MOTION_WEIGHTS_VERSION_KEY in cost:
        weights, report = _resolve_from_normalized(cost, dt_value)
        return weights, _build_report(
            dt=dt_value,
            phases=report.phases,
            sources=_collect_motion_weights_sources(
                sources, include_legacy=False, cost=cost
            ),
            legacy_keys=(),
            already_normalized=True,
        )

    if MOTION_WEIGHTS_KEY in cost:
        explicit_legacy = _explicit_legacy_keys(cost, sources)
        if explicit_legacy:
            raise ValueError(
                "同时显式提供旧平滑权重 "
                f"{list(explicit_legacy)} 与 cost.motion_weights 新定义；"
                "旧键仅用于输入适配层，新配置下不得与旧键同时指定（避免双源）"
            )
        weights, report = _resolve_from_new_definition(cost, dt_value)
        return weights, _build_report(
            dt=dt_value,
            phases=report.phases,
            sources=_collect_motion_weights_sources(
                sources, include_legacy=False, cost=cost
            ),
            legacy_keys=(),
            already_normalized=False,
        )

    return _resolve_from_legacy(cost, sources, dt_value)


def resolve_mpc_config_motion_weights(
    config: object,
    cost_config: Mapping[str, object] | None = None,
    *,
    dt: float,
) -> tuple[MotionWeights, WeightMigrationReport]:
    """从 ``MPCConfig`` 字段（或旧 ``cost_config`` 覆盖）派生三阶段权重。

    供直接 ``MPCConfig`` 调用者（真机 runner / 旧 ``build_production_cost``
    兼容调用链，非 V12 生产路径）复用 :func:`resolve_motion_weights` 的唯一公式：

    * 基底权重：``cost_config`` 的 ``Q_qdot_base``/``Q_qddot_base``/
      ``Q_du_base``（也接受 V12 名 ``Q_qdot`` 等）优先，否则读
      ``config.Q_qdot_base`` 等字段；
    * 阶段倍率：``cost_config`` 的 ``smooth_<phase>`` 优先，否则读
      ``config.smooth_<phase>``；
    * 若 ``cost_config`` 已是规范化快照（含 ``motion_weights_version``）
      或新定义，则直接读取、不再迁移。

    Args:
        config: ``MPCConfig`` 或含同名属性的对象。
        cost_config: 旧 ``cost_config`` 覆盖映射（可选）。
        dt: 生效仿真步长（必填，避免与 config.dt 双源歧义）。

    Returns:
        ``(冻结三阶段权重, 迁移报告)``。

    Raises:
        ValueError: 缺少基底/倍率，或迁移校验失败。
    """
    overrides: dict[str, object] = (
        {} if cost_config is None else dict(cost_config)
    )
    if (
        MOTION_WEIGHTS_VERSION_KEY in overrides
        or MOTION_WEIGHTS_KEY in overrides
    ):
        return resolve_motion_weights(overrides, {}, dt)

    legacy: dict[str, object] = {}
    synthetic_sources: dict[str, str] = {}
    for v12_name, mpc_name in LEGACY_BASE_KEYS:
        if v12_name in overrides:
            legacy[v12_name] = overrides[v12_name]
            synthetic_sources[f"cost.{v12_name}"] = "cost_config"
            continue
        if mpc_name in overrides:
            legacy[v12_name] = overrides[mpc_name]
            synthetic_sources[f"cost.{v12_name}"] = "cost_config"
            continue
        base_value = getattr(config, mpc_name, None)
        if base_value is not None:
            legacy[v12_name] = base_value
            synthetic_sources[f"cost.{v12_name}"] = "MPCConfig"

    stage_weights: dict[str, object] = {}
    for phase in PHASE_NAMES:
        phase_raw: object = overrides.get(f"smooth_{phase}")
        phase_source = "cost_config"
        if phase_raw is None:
            nested = overrides.get("stage_weights")
            if isinstance(nested, Mapping):
                phase_raw = nested.get(phase)
        if phase_raw is None:
            phase_raw = getattr(config, f"smooth_{phase}", None)
            phase_source = "MPCConfig"
        stage_weights[phase] = phase_raw
        if isinstance(phase_raw, Mapping):
            for mult_key, _ in LEGACY_STAGE_KEYS:
                synthetic_sources[
                    f"cost.stage_weights.{phase}.{mult_key}"
                ] = phase_source
    legacy["stage_weights"] = stage_weights
    return resolve_motion_weights(legacy, synthetic_sources, dt)


def normalized_motion_weights_snapshot(
    weights: MotionWeights,
) -> dict[str, object]:
    """构造带版本标记的规范化快照（写入 ``cost_config``）。

    Args:
        weights: 冻结三阶段权重。

    Returns:
        ``{"motion_weights": {...}, "motion_weights_version": "..."}``。
    """
    if not isinstance(weights, MotionWeights):
        raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
            "weights 必须是 MotionWeights，"
            f"实际为 {type(weights).__name__}"
        )
    return {
        MOTION_WEIGHTS_KEY: weights.to_dict(),
        MOTION_WEIGHTS_VERSION_KEY: MOTION_WEIGHTS_VERSION,
    }


def is_normalized_motion_weights_snapshot(
    cost: Mapping[str, object],
) -> bool:
    """判断映射是否为带版本标记的规范化运动权重快照。

    Args:
        cost: 代价配置或快照映射。

    Returns:
        是否同时含版本标记与三阶段权重。
    """
    if not isinstance(cost, Mapping):
        return False
    return (
        cost.get(MOTION_WEIGHTS_VERSION_KEY) == MOTION_WEIGHTS_VERSION
        and isinstance(cost.get(MOTION_WEIGHTS_KEY), Mapping)
    )


# ---------------------------------------------------------------------------
# 目标（objective）配置壳解析
# ---------------------------------------------------------------------------


def resolve_objective_spec(
    cost_config: Mapping[str, object] | None,
) -> ObjectiveSpec | None:
    """从 ``cost_config`` 解析目标配置壳 ``cost.objective``。

    壳只允许 ``spec_version`` / ``id`` / ``params`` 三个键，严格 schema 校验
    （内置 ID、参数白名单、权重范围等）由
    :func:`src.ilqt.objectives.factory.objective_spec_from_mapping` 统一执行，
    本函数只负责取子映射与错误包装。``cost_config`` 为 None 或未提供
    ``objective`` 子映射时返回 None（保持旧配置语义）。

    Args:
        cost_config: 已合并的代价配置映射（可含 ``objective`` 子映射）。

    Returns:
        解析后的冻结 :class:`ObjectiveSpec`；未配置时为 None。

    Raises:
        ValueError: ``cost_config``/``objective`` 不是映射，或壳内容非法。
    """
    if cost_config is None:
        return None
    if not isinstance(cost_config, Mapping):
        raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
            f"cost_config 必须是映射（mapping），实际为 {cost_config!r}"
        )
    raw = cost_config.get("objective")
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(  # noqa: TRY004 - 配置层统一用 ValueError
            f"cost.objective 必须是映射（mapping），实际为 {raw!r}"
        )
    from src.ilqt.objectives.factory import objective_spec_from_mapping

    try:
        return objective_spec_from_mapping(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"cost.objective 解析失败：{exc}") from exc
