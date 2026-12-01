"""统一规划目标的报告与证据冻结（T8）。

本模块只做纯数据整理：把目标规格/输入快照/构建上下文/规划目标/求解诊断
转换为 JSON-safe、可规范化哈希、不可变的 :class:`ObjectiveReport`，并提供
身份哈希工具、内存证据记录器与产物层入口。

职责边界：

- 不接触环境、不执行规划、不写文件（报告是纯内存快照）；
- 报告只允许有限 JSON 标量/容器与 ``np.ndarray``（数组转描述块），
  拒绝 env/callable/任意对象、object dtype 与非有限数值；
- 缺失事实保持 ``None``/"unknown" 并记入 ``unknown_fields``，不补填；
- 同一输入事实的重复构建给出逐位一致的 mapping 与哈希。

报告字段语义与 ``docs`` 中的目标/求解器合同保持一致；本模块不重新定义数学。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from src.ilqt.objectives.types import (
    FrozenDict,
    ObjectiveBuildContext,
    ObjectiveInputs,
    ObjectiveSpec,
    declared_term_definitions,
)

if TYPE_CHECKING:
    from src.ilqt.objectives.core import PlanningObjective
    from src.ilqt.solver import SolveDiagnostics

__all__ = [
    "OPTIMIZATION_STATE_VALUES",
    "ObjectiveEvidenceRecorder",
    "ObjectiveReport",
    "build_objective_report",
    "canonical_json_bytes",
    "freeze_report_value",
    "instance_identity_hash",
    "objective_report_to_mapping",
    "parameter_identity_hash",
    "sha256_hex",
]

#: 报告 schema 版本（结构性变更时递增）。
SCHEMA_VERSION: int = 1

#: ``optimization_state`` 允许的词表（由 reporting 内部按 status/实际求解推导）。
OPTIMIZATION_STATE_VALUES: frozenset[str] = frozenset(
    {"optimized", "not_run", "failed", "unknown"}
)

#: status → optimization_state 的“已实际求解”词表。
_OPTIMIZED_STATUSES: frozenset[str] = frozenset({"ok", "degraded", "optimized"})

#: 参与实例身份哈希的上下文标量字段（顺序固定，不含路径/数组轨迹）。
#: ``horizon_full`` 与 ``nq/nx/nu`` 会影响实际生效的 R 调度与项维度，
#: 必须参与实例身份，否则仅调度窗口不同时报告无法区分两个真实目标实例。
_CONTEXT_IDENTITY_FIELDS: tuple[str, ...] = (
    "dt",
    "actuator_mode",
    "horizon",
    "horizon_full",
    "nq",
    "nx",
    "nu",
    "request_step",
    "k_hit",
    "ablation_mode",
    "joint_names",
)

#: 参与 Tube 身份摘要的已知字段（HittingTube 合同；缺失字段跳过）。
_TUBE_IDENTITY_FIELDS: tuple[str, ...] = (
    "k_candidates",
    "p_racket_des",
    "v_racket_des",
    "n_racket_des",
    "p_ball",
    "v_ball",
    "weights",
    "best_k",
)


# ── 冻结与 canonical JSON ──────────────────────────────────────────────


def _finite_float(value: object, *, name: str) -> float:
    """把数值规范化为有限 Python float（非有限值拒绝）。"""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} 必须是有限数值，实际 {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} 必须是有限数值，实际 {out!r}")
    return out


def _deep_tuple(value: object) -> object:
    """把嵌套 list 递归转换为 tuple（冻结容器的内部表示，阻断原地修改）。"""
    if isinstance(value, list):
        return tuple(_deep_tuple(item) for item in value)
    return value


def _freeze_array(value: np.ndarray, *, name: str) -> FrozenDict:
    """把 ndarray 转成 ``{shape, dtype, values}`` 描述块（不保留活动数组引用）。"""
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError(
            f"{name} 不允许 object dtype 数组：报告只接受数值数组"
            f"（实际 dtype={array.dtype!r}）"
        )
    kind = array.dtype.kind
    if kind == "b" or kind in "iu":
        values = array.tolist()
    elif kind == "f":
        if array.size and not bool(np.isfinite(array).all()):
            raise ValueError(f"{name} 数组含 NaN/Inf：报告只接受有限数值")
        values = array.tolist()
    else:
        raise TypeError(
            f"{name} 的数组 dtype={array.dtype!r} 不受支持："
            "只允许 bool/int/float 数值数组"
        )
    return FrozenDict(
        {
            "shape": tuple(int(size) for size in array.shape),
            "dtype": str(array.dtype),
            "values": _deep_tuple(values),
        }
    )


def _freeze_mapping(value: Mapping[object, object], *, name: str) -> FrozenDict:
    """递归冻结字符串键映射（保持 dict 语义，阻断所有原地写操作）。"""
    frozen: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} 的键必须是字符串，实际 {key!r}")
        if not key:
            raise ValueError(f"{name} 不得使用空字符串键")
        frozen[key] = _freeze_report_value(item, name=f"{name}.{key}")
    return FrozenDict(frozen)


def _freeze_report_value(value: object, *, name: str) -> object:
    """递归复制并冻结单个值（内部实现，错误信息带完整路径）。"""
    if value is None:
        return None
    if isinstance(value, str):
        return str(value)
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _finite_float(value, name=name)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _finite_float(value, name=name)
    if isinstance(value, np.ndarray):
        return _freeze_array(value, name=name)
    if callable(value):
        raise TypeError(
            f"{name} 不允许 callable：报告必须是可序列化的冻结数据，"
            "不接受函数或任意可调用对象"
        )
    if isinstance(value, (Path, bytes, bytearray, memoryview)):
        raise TypeError(
            f"{name} 不允许路径/字节（{type(value).__name__}）："
            "报告不保存来源路径或原始字节"
        )
    if isinstance(value, Mapping):
        return _freeze_mapping(value, name=name)
    if isinstance(value, Sequence):
        return tuple(
            _freeze_report_value(child, name=f"{name}[{index}]")
            for index, child in enumerate(value)
        )
    raise TypeError(
        f"{name} 含不支持的对象类型 {type(value).__name__}：报告只允许 None/"
        "bool/int/有限 float/str/Sequence/Mapping/数值 ndarray，不接受 env/"
        "任意对象/set"
    )


def freeze_report_value(value: object, name: str) -> object:
    """递归复制并冻结报告值（JSON-safe 快照，禁止活动数组引用）。

    允许的叶子/容器：``None``、``bool``、``int``、有限 ``float``、``str``、
    ``Sequence``、``Mapping``（键必须为非空字符串）与 ``np.ndarray``；
    数组被转换为 ``{"shape", "dtype", "values"}`` 描述块（``shape`` 与
    ``values`` 均为递归 tuple，不保留原数组引用也不允许原地修改）。
    ``np`` 标量规范化为对应 Python 标量。

    Args:
        value: 待冻结的任意报告值。
        name: 错误信息中的字段路径名（嵌套时以 ``.``/``[i]`` 展开）。

    Returns:
        递归冻结结果：Mapping 为 :class:`FrozenDict`，Sequence 为 tuple，
        标量为 Python 标量；数组描述块的 ``values`` 为嵌套 tuple。

    Raises:
        TypeError: 含 callable/env 等任意对象、bytes/Path、object dtype 数组、
            非字符串映射键或不受支持的集合类型。
        ValueError: 数值非有限（NaN/Inf）或映射键为空字符串。
    """
    if not isinstance(name, str) or not name:
        raise TypeError("name 必须是非空字符串（用于错误路径）")
    return _freeze_report_value(value, name=name)


def _json_native(value: object) -> object:
    """把冻结值转换为纯 Python dict/list 标量树（深拷贝，可 json.dumps）。"""
    if isinstance(value, Mapping):
        native: dict[str, object] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"冻结映射的键必须是字符串，实际 {key!r}")
            native[key] = _json_native(child)
        return native
    if isinstance(value, (list, tuple)):
        return [_json_native(child) for child in value]
    if isinstance(value, np.ndarray):
        return _json_native(_freeze_array(value, name="value"))
    if isinstance(value, np.generic):
        return _json_native(value.item())
    return value


def canonical_json_bytes(value: object) -> bytes:
    """返回值的规范化 JSON 字节（键排序、紧凑分隔、禁止 NaN/Inf）。

    先经 :func:`freeze_report_value` 递归复制/规范化，再以
    ``sort_keys=True``、``separators=(",", ":")``、``allow_nan=False`` 编码；
    UTF-8 输出。相同事实（与字典插入顺序无关）得到逐位相同字节。

    Args:
        value: 待规范化的报告值（Maping/序列/标量）。

    Returns:
        紧凑 UTF-8 JSON 字节。

    Raises:
        TypeError: 含不可序列化对象（同 :func:`freeze_report_value`）。
        ValueError: 含 NaN/Inf。
    """
    frozen = freeze_report_value(value, "value")
    text = json.dumps(
        frozen,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def sha256_hex(value: object) -> str:
    """返回值的规范化 SHA256 小写十六进制摘要（基于 canonical JSON 字节）。"""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


# ── 身份哈希 ──────────────────────────────────────────────────────────


def _optional_int(value: object, *, name: str, minimum: int | None = None) -> int | None:
    """把可选整数规范化为 Python int（bool 不算整数）。"""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} 必须是整数（bool 不算），实际 {type(value).__name__}")
    if isinstance(value, (int, np.integer)):
        out = int(value)
    else:
        raise TypeError(f"{name} 必须是整数，实际 {type(value).__name__}")
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，实际 {out}")
    return out


def _normalize_policy(policy: object) -> dict[str, object]:
    """把 policy 规范化为 ``{far_plan_policy, solver_step_policy}``（缺失写 None）。"""
    if policy is None:
        return {"far_plan_policy": None, "solver_step_policy": None}
    normalized: dict[str, object] = {}
    if isinstance(policy, Mapping):
        for key in ("far_plan_policy", "solver_step_policy"):
            normalized[key] = policy.get(key)
    else:
        for key in ("far_plan_policy", "solver_step_policy"):
            normalized[key] = getattr(policy, key, None)
    for key, value in normalized.items():
        if value is not None and not isinstance(value, str):
            raise TypeError(
                f"policy.{key} 必须是字符串或 None，实际 {type(value).__name__}"
            )
    return normalized


def parameter_identity_hash(inputs: ObjectiveInputs | None) -> str | None:
    """计算目标参数身份哈希（只来自 ``inputs.describe()``）。

    ``describe()`` 已把来源路径替换为 ``role + sha256``、把数组规范化为
    ``shape/dtype/values``，因此参数字典顺序与输入文件路径都不影响结果；
    参数值或输入内容变化必然改变哈希。

    Args:
        inputs: 冻结的回合目标输入；准备阶段失败前可为 ``None``。

    Returns:
        64 字符小写 SHA256；``inputs`` 为 ``None`` 时返回 ``None``（不伪造）。
    """
    if inputs is None:
        return None
    describe = getattr(inputs, "describe", None)
    if not callable(describe):
        raise TypeError(
            "parameter_identity_hash 需要 ObjectiveInputs（含 describe()），"
            f"实际 {type(inputs).__name__}"
        )
    return sha256_hex(describe())


def _context_identity(context: object) -> dict[str, object]:
    """提取参与实例身份哈希的上下文标量字段（缺失属性写 None）。"""
    return {name: getattr(context, name, None) for name in _CONTEXT_IDENTITY_FIELDS}


def _target_identity(context: object) -> dict[str, object] | None:
    """提取实际终端目标标识（p_hit/v_hit/n_des；全缺失时返回 None）。"""
    target_id = getattr(context, "target_id", None)
    values = {
        "p_hit": getattr(context, "p_hit", None),
        "v_hit": getattr(context, "v_hit", None),
        "n_des": getattr(context, "n_des", None),
    }
    if target_id is None and all(value is None for value in values.values()):
        return None
    return {"id": target_id, **values}


def _tube_identity(context: object) -> dict[str, object] | None:
    """提取 Tube 内容标识（已知字段内容摘要 + best_k + 候选数；无 Tube 为 None）。"""
    tube = getattr(context, "tube", None)
    if tube is None:
        return None
    known: dict[str, object] = {}
    for name in _TUBE_IDENTITY_FIELDS:
        if hasattr(tube, name):
            known[name] = getattr(tube, name)
    if not known:
        tube_id = getattr(context, "tube_id", getattr(tube, "tube_id", None))
        if tube_id is None:
            return None
        return {"id": tube_id}
    best_k = _optional_int(getattr(tube, "best_k", None), name="tube.best_k")
    candidate_count: int | None = None
    if "k_candidates" in known:
        candidate_count = int(np.asarray(known["k_candidates"]).size)
    return {
        "id": getattr(context, "tube_id", getattr(tube, "tube_id", None)),
        "sha256": sha256_hex(known),
        "best_k": best_k,
        "candidate_count": candidate_count,
    }


def instance_identity_hash(
    inputs: ObjectiveInputs | None,
    context: ObjectiveBuildContext | None,
    *,
    policy: object | None = None,
    reference_window: int | None = None,
    objective: object | None = None,
) -> str | None:
    """计算目标实例身份哈希（参数身份 + 本请求上下文/目标/Tube/策略/窗口/目标声明）。

    参与哈希的上下文量：``dt/actuator_mode/horizon/horizon_full/nq/nx/nu/
    request_step/k_hit/ablation_mode/joint_names``、实际终端目标
    （``p_hit/v_hit/n_des``）、Tube 内容摘要（已知字段的 SHA256、``best_k``、
    候选数）、``policy``（``far_plan_policy/solver_step_policy``）、绝对窗口
    起点 ``reference_window``，以及目标声明的实际有效项与调度
    （``local_cost.describe()`` 行、控制差分/转移项声明、可选
    ``describe_effective()``）。文件路径与字典插入顺序不影响结果；活动状态
    数组与 env 不参与哈希。

    Args:
        inputs: 冻结的回合目标输入。
        context: 单次请求的构建上下文。
        policy: 可选策略映射/对象；只读取两个策略字段（缺失写 None）。
        reference_window: 参考窗口绝对起点（回合控制步）；无参考时为 ``None``。
        objective: 可选的规划目标实例；传入后可区分同一上下文下不同有效调度/
            权重的真实目标实例。

    Returns:
        64 字符小写 SHA256；``inputs`` 或 ``context`` 为 ``None`` 时返回
        ``None``（准备前失败，不伪造身份）。
    """
    if inputs is None or context is None:
        return None
    parameter_hash = parameter_identity_hash(inputs)
    window = _optional_int(reference_window, name="reference_window", minimum=0)
    payload = {
        "parameter_identity_hash": parameter_hash,
        "context": _context_identity(context),
        "target": _target_identity(context),
        "tube": _tube_identity(context),
        "policy": _normalize_policy(policy),
        "reference_window": window,
    }
    if objective is not None:
        payload["objective"] = _objective_identity(objective, context)
    return sha256_hex(payload)


# ── 报告数据合同 ──────────────────────────────────────────────────────


def _optional_bool(value: object, *, name: str) -> bool | None:
    """把可选布尔规范化为 Python bool（None 保留为未知）。"""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise TypeError(f"{name} 必须是 bool 或 None，实际 {type(value).__name__}")


def _optional_text(value: object, *, name: str) -> str | None:
    """把可选文本规范化为 Python str（None 保留为未知）。"""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{name} 必须是 str 或 None，实际 {type(value).__name__}")
    return value


def _required_text(value: object, *, name: str) -> str:
    """校验必填文本字段。"""
    if not isinstance(value, str):
        raise TypeError(f"{name} 必须是 str，实际 {type(value).__name__}")
    return value


def _finite_or_none(value: object, *, name: str) -> float | None:
    """把可选数值规范化为有限 Python float（None 保留为未知）。"""
    if value is None:
        return None
    return _finite_float(value, name=name)


def _freeze_float_mapping(value: object, *, name: str) -> FrozenDict:
    """冻结 ``Mapping[str, float]``（值为有限数值；非 Mapping 明确报错）。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} 必须是字符串键映射，实际 {type(value).__name__}")
    frozen: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"{name} 的键必须是非空字符串，实际 {key!r}")
        frozen[key] = _finite_float(item, name=f"{name}.{key}")
    return FrozenDict(frozen)


def _freeze_mapping_field(value: object, *, name: str) -> FrozenDict:
    """冻结字符串键映射字段（递归 JSON-safe）。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} 必须是字符串键映射，实际 {type(value).__name__}")
    return _freeze_mapping(value, name=name)


def _freeze_mapping_tuple(value: object, *, name: str) -> tuple[FrozenDict, ...]:
    """冻结 Mapping 元组字段（如 sources/terms）。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} 必须是 Mapping 序列，实际 {type(value).__name__}")
    items: list[FrozenDict] = []
    for index, item in enumerate(value):
        items.append(_freeze_mapping_field(item, name=f"{name}[{index}]"))
    return tuple(items)


def _freeze_text_tuple(value: object, *, name: str) -> tuple[str, ...]:
    """冻结字符串元组字段（如 gradient_methods）。"""
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise TypeError(f"{name} 必须是字符串序列，实际 {type(value).__name__}")
    return tuple(_required_text(item, name=f"{name}[{index}]") for index, item in enumerate(value))


@dataclass(frozen=True)
class ObjectiveReport:
    """单次规划目标的不可变报告（JSON-safe，可哈希，可序列化进产物）。

    所有 mapping 字段在构造时递归冻结，数组被转换为描述块；``to_mapping()``
    每次返回独立的纯 Python ``dict`` 深拷贝。字段默认值保证旧调用方可以只传
    少量字段构造报告；缺失事实保持 ``None``/"unknown"。

    Attributes:
        schema_version: 报告 schema 版本。
        spec_id: 目标 ID（缺失时为空字符串并记入 ``unknown_fields``）。
        spec_version: 目标外壳版本；准备前失败时为 ``None``。
        formula_version: 目标公式版本；无输入时为 ``None``。
        parameter_identity_hash: 参数身份哈希。
        instance_identity_hash: 实例身份哈希。
        sources: 输入来源摘要 ``({"role","sha256"}, ...)``。
        terms: 目标项报告行（id/role/enabled/weight_values/weight_shape/
            units/gradient_method/hessian_method）。
        effective_weights: 各项有效权重汇总 ``{term_id: {enabled,
            weight_values, weight_shape}}``。
        gradient_methods: 出现的梯度来源说明（去重、保序）。
        hessian_methods: 出现的 Hessian 来源说明（去重、保序）。
        curvature_contract: 曲率合同声明。
        curvature_corrections: 求解器曲率修正次数。
        curvature_correction_norm_max: 曲率修正范数上界。
        requested_backend: 请求的求解后端。
        actual_backend: 实际使用的求解后端。
        backend_reason: 后端选择/回退原因。
        optimization_state: 优化状态（optimized/not_run/failed/unknown）。
        usable: 是否存在有效候选。
        converged: 是否达到收敛判据。
        termination: 求解终止码（solver.TERMINATION_VALUES）。
        stationarity_kind: 驻点判据来源。
        projected_gradient_norm: 投影梯度范数。
        initial_cost: 初始总成本。
        final_cost: 最终总成本（真实求解值）。
        cost_breakdown: 最终成本分项（兼容旧字段）。
        initial_cost_breakdown: 初始成本分项。
        final_cost_breakdown: 最终成本分项。
        cost_scope: 成本口径（默认 solver_rollout）。
        descent_check: 前向下降检查口径。
        acceptance_reason: 候选接受/拒绝原因。
        solver_control_hash: 求解器控制哈希。
        installed_source_hash: 安装源代码哈希。
        postprocess: 后处理描述映射。
        postprocess_cost: 后处理成本（未知为 None）。
        control_origin: 控制量来源。
        source_offset: 回合绝对起点偏移。
        reference: 参考输入摘要（sources/window_start/has_source）。
        context: 构建上下文摘要（dt/actuator_mode/horizon/request_step/
            k_hit/joint_names/ablation_mode）。
        policy: 策略摘要（far_plan_policy/solver_step_policy）。
        status: 规划状态（原样记录，词表由调用方约定）。
        reason: 状态原因/失败原因。
        unknown_fields: 构建时无法观测的事实字段名（不补填）。
        nominal_feasible: 标称轨迹是否可行（诊断透传）。
        feasibility_scope: 可行性检查范围（诊断透传）。
        clipped_steps: 被裁剪的步数（诊断透传）。
        regularization_retries: 正则化重试次数（诊断透传）。
        candidate_cost: 候选成本（诊断透传）。
        candidate_accepted: 候选是否被接受（诊断透传）。
        linearization: 线性化方式（诊断透传）。
        iterations_requested: 请求的迭代次数（诊断透传）。
    """

    schema_version: int = 1
    spec_id: str = ""
    spec_version: int | None = None
    formula_version: str | None = None
    parameter_identity_hash: str | None = None
    instance_identity_hash: str | None = None
    sources: tuple[Mapping[str, object], ...] = ()
    terms: tuple[Mapping[str, object], ...] = ()
    effective_weights: Mapping[str, object] = field(default_factory=FrozenDict)
    gradient_methods: tuple[str, ...] = ()
    hessian_methods: tuple[str, ...] = ()
    curvature_contract: str = "unknown"
    curvature_corrections: int = 0
    curvature_correction_norm_max: float = 0.0
    requested_backend: str = "unknown"
    actual_backend: str = "unknown"
    backend_reason: str | None = None
    optimization_state: str = "unknown"
    usable: bool | None = None
    converged: bool | None = None
    termination: str | None = None
    stationarity_kind: str | None = None
    projected_gradient_norm: float | None = None
    initial_cost: float | None = None
    final_cost: float | None = None
    cost_breakdown: Mapping[str, float] = field(
        default_factory=cast("Callable[[], Mapping[str, float]]", FrozenDict)
    )
    initial_cost_breakdown: Mapping[str, float] = field(
        default_factory=cast("Callable[[], Mapping[str, float]]", FrozenDict)
    )
    final_cost_breakdown: Mapping[str, float] = field(
        default_factory=cast("Callable[[], Mapping[str, float]]", FrozenDict)
    )
    cost_scope: str = "solver_rollout"
    descent_check: str | None = None
    acceptance_reason: str | None = None
    solver_control_hash: str | None = None
    installed_source_hash: str | None = None
    postprocess: Mapping[str, object] | None = None
    postprocess_cost: float | None = None
    control_origin: str = "unknown"
    source_offset: int | None = None
    reference: Mapping[str, object] = field(default_factory=FrozenDict)
    context: Mapping[str, object] = field(default_factory=FrozenDict)
    policy: Mapping[str, object] = field(default_factory=FrozenDict)
    status: str = "unknown"
    reason: str | None = None
    unknown_fields: tuple[str, ...] = ()
    nominal_feasible: bool | None = None
    feasibility_scope: str | None = None
    clipped_steps: int | None = None
    regularization_retries: int | None = None
    candidate_cost: float | None = None
    candidate_accepted: bool | None = None
    linearization: str | None = None
    iterations_requested: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "schema_version", _optional_int(self.schema_version, name="schema_version", minimum=1)
        )
        object.__setattr__(self, "spec_id", _required_text(self.spec_id, name="spec_id"))
        object.__setattr__(
            self,
            "spec_version",
            _optional_int(self.spec_version, name="spec_version", minimum=1),
        )
        object.__setattr__(
            self,
            "formula_version",
            _optional_text(self.formula_version, name="formula_version"),
        )
        for field_name in ("parameter_identity_hash", "instance_identity_hash"):
            object.__setattr__(
                self,
                field_name,
                _optional_text(getattr(self, field_name), name=field_name),
            )
        object.__setattr__(self, "sources", _freeze_mapping_tuple(self.sources, name="sources"))
        object.__setattr__(self, "terms", _freeze_mapping_tuple(self.terms, name="terms"))
        object.__setattr__(
            self,
            "effective_weights",
            _freeze_mapping_field(self.effective_weights, name="effective_weights"),
        )
        object.__setattr__(
            self, "gradient_methods", _freeze_text_tuple(self.gradient_methods, name="gradient_methods")
        )
        object.__setattr__(
            self, "hessian_methods", _freeze_text_tuple(self.hessian_methods, name="hessian_methods")
        )
        object.__setattr__(
            self, "curvature_contract", _required_text(self.curvature_contract, name="curvature_contract")
        )
        object.__setattr__(
            self,
            "curvature_corrections",
            _optional_int(self.curvature_corrections, name="curvature_corrections", minimum=0),
        )
        object.__setattr__(
            self,
            "curvature_correction_norm_max",
            _finite_float(self.curvature_correction_norm_max, name="curvature_correction_norm_max"),
        )
        for field_name in ("requested_backend", "actual_backend", "control_origin"):
            object.__setattr__(self, field_name, _required_text(getattr(self, field_name), name=field_name))
        object.__setattr__(self, "backend_reason", _optional_text(self.backend_reason, name="backend_reason"))
        optimization_state = _required_text(self.optimization_state, name="optimization_state")
        if optimization_state not in OPTIMIZATION_STATE_VALUES:
            raise ValueError(
                "optimization_state 只允许 "
                f"{sorted(OPTIMIZATION_STATE_VALUES)}，实际 {optimization_state!r}"
            )
        object.__setattr__(self, "optimization_state", optimization_state)
        object.__setattr__(self, "usable", _optional_bool(self.usable, name="usable"))
        object.__setattr__(self, "converged", _optional_bool(self.converged, name="converged"))
        object.__setattr__(self, "termination", _optional_text(self.termination, name="termination"))
        object.__setattr__(
            self,
            "stationarity_kind",
            _optional_text(self.stationarity_kind, name="stationarity_kind"),
        )
        object.__setattr__(
            self,
            "projected_gradient_norm",
            _finite_or_none(self.projected_gradient_norm, name="projected_gradient_norm"),
        )
        object.__setattr__(self, "initial_cost", _finite_or_none(self.initial_cost, name="initial_cost"))
        object.__setattr__(self, "final_cost", _finite_or_none(self.final_cost, name="final_cost"))
        object.__setattr__(
            self, "cost_breakdown", _freeze_float_mapping(self.cost_breakdown, name="cost_breakdown")
        )
        object.__setattr__(
            self,
            "initial_cost_breakdown",
            _freeze_float_mapping(self.initial_cost_breakdown, name="initial_cost_breakdown"),
        )
        object.__setattr__(
            self,
            "final_cost_breakdown",
            _freeze_float_mapping(self.final_cost_breakdown, name="final_cost_breakdown"),
        )
        object.__setattr__(self, "cost_scope", _required_text(self.cost_scope, name="cost_scope"))
        object.__setattr__(self, "descent_check", _optional_text(self.descent_check, name="descent_check"))
        object.__setattr__(
            self, "acceptance_reason", _optional_text(self.acceptance_reason, name="acceptance_reason")
        )
        object.__setattr__(
            self, "solver_control_hash", _optional_text(self.solver_control_hash, name="solver_control_hash")
        )
        object.__setattr__(
            self,
            "installed_source_hash",
            _optional_text(self.installed_source_hash, name="installed_source_hash"),
        )
        if self.postprocess is not None:
            object.__setattr__(
                self, "postprocess", _freeze_mapping_field(self.postprocess, name="postprocess")
            )
        object.__setattr__(
            self, "postprocess_cost", _finite_or_none(self.postprocess_cost, name="postprocess_cost")
        )
        object.__setattr__(
            self, "source_offset", _optional_int(self.source_offset, name="source_offset", minimum=0)
        )
        object.__setattr__(self, "reference", _freeze_mapping_field(self.reference, name="reference"))
        object.__setattr__(self, "context", _freeze_mapping_field(self.context, name="context"))
        object.__setattr__(self, "policy", _freeze_mapping_field(self.policy, name="policy"))
        object.__setattr__(self, "status", _required_text(self.status, name="status"))
        object.__setattr__(self, "reason", _optional_text(self.reason, name="reason"))
        object.__setattr__(
            self, "unknown_fields", _freeze_text_tuple(self.unknown_fields, name="unknown_fields")
        )
        object.__setattr__(
            self, "nominal_feasible", _optional_bool(self.nominal_feasible, name="nominal_feasible")
        )
        object.__setattr__(
            self, "feasibility_scope", _optional_text(self.feasibility_scope, name="feasibility_scope")
        )
        object.__setattr__(
            self, "clipped_steps", _optional_int(self.clipped_steps, name="clipped_steps", minimum=0)
        )
        object.__setattr__(
            self,
            "regularization_retries",
            _optional_int(self.regularization_retries, name="regularization_retries", minimum=0),
        )
        object.__setattr__(self, "candidate_cost", _finite_or_none(self.candidate_cost, name="candidate_cost"))
        object.__setattr__(
            self, "candidate_accepted", _optional_bool(self.candidate_accepted, name="candidate_accepted")
        )
        object.__setattr__(self, "linearization", _optional_text(self.linearization, name="linearization"))
        object.__setattr__(
            self,
            "iterations_requested",
            _optional_int(self.iterations_requested, name="iterations_requested", minimum=0),
        )

    def to_mapping(self) -> dict[str, object]:
        """返回报告字段的纯 Python mapping 深拷贝（JSON-safe，修改不影响报告）。"""
        mapping: dict[str, object] = {}
        for report_field in fields(self):
            mapping[report_field.name] = _json_native(getattr(self, report_field.name))
        return mapping


def objective_report_to_mapping(
    report: ObjectiveReport | Mapping[str, object],
) -> dict[str, object]:
    """把报告（或已序列化的 mapping）转换为 JSON-safe 深拷贝 dict（产物层入口）。

    Args:
        report: :class:`ObjectiveReport` 实例，或其 ``to_mapping()`` 结果等 mapping。

    Returns:
        纯 Python ``dict`` 深拷贝；外部修改不影响输入对象。

    Raises:
        TypeError: 既不是 ObjectiveReport 也不是字符串键 Mapping。
    """
    if isinstance(report, ObjectiveReport):
        return report.to_mapping()
    if isinstance(report, Mapping):
        native = _json_native(freeze_report_value(report, "report"))
        if not isinstance(native, dict):
            raise TypeError("objective_report_to_mapping 的 mapping 转换结果必须是 dict")
        return native
    raise TypeError(
        "objective_report_to_mapping 只接受 ObjectiveReport 或字符串键 Mapping，"
        f"实际 {type(report).__name__}"
    )


# ── 报告构建 ──────────────────────────────────────────────────────────


def _descriptor_field(descriptor: object, name: str, default: object) -> object:
    """读取目标项描述字段（TermDescriptor 属性或 Mapping 键）。"""
    if isinstance(descriptor, Mapping):
        return descriptor.get(name, default)
    return getattr(descriptor, name, default)


def _float_values(value: object, *, name: str) -> list[float]:
    """把序列/数组权重规范化为有限 float list。"""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError(f"{name} 不允许 object dtype 数组")
        return [float(item) for item in np.asarray(value, dtype=np.float64).reshape(-1)]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} 必须是数值序列，实际 {type(value).__name__}")
    return [
        _finite_float(item, name=f"{name}[{index}]") for index, item in enumerate(value)
    ]


def _int_values(value: object, *, name: str) -> list[int]:
    """把序列/数组形状规范化为 int list。"""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError(f"{name} 不允许 object dtype 数组")
        return [int(item) for item in np.asarray(value).reshape(-1)]
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} 必须是整数序列，实际 {type(value).__name__}")
    resolved: list[int] = []
    for index, item in enumerate(value):
        item_name = f"{name}[{index}]"
        item_int = _optional_int(item, name=item_name)
        if item_int is None:
            raise TypeError(f"{item_name} 不得为 None")
        resolved.append(item_int)
    return resolved


def _text_value(value: object, *, name: str, default: str) -> str:
    """读取非空文本；缺失/空串回退到 default。"""
    if value is None:
        return default
    if not isinstance(value, str):
        raise TypeError(f"{name} 必须是字符串，实际 {type(value).__name__}")
    return value or default


def _effective_definition_value(value: object, *, name: str) -> object | None:
    """把项声明的实际生效定义规范化为 JSON 安全的冻结映射（None 保持 None）。"""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} 必须是 Mapping 或 None，实际 {type(value).__name__}")
    return freeze_report_value(value, name)


def _term_descriptor_mapping(descriptor: object) -> dict[str, object]:
    """把 TermDescriptor 转换为报告行（id/role/enabled/权重/单位/求导方法/有效定义）。"""
    term_id = _descriptor_field(descriptor, "id", None)
    if not isinstance(term_id, str) or not term_id:
        raise TypeError(
            "目标项描述缺少非空字符串 id："
            f"实际 {type(descriptor).__name__}"
        )
    enabled = _optional_bool(_descriptor_field(descriptor, "enabled", True), name=f"{term_id}.enabled")
    if enabled is None:
        raise TypeError(f"{term_id}.enabled 不得为 None")
    return {
        "id": term_id,
        "role": _text_value(_descriptor_field(descriptor, "role", None), name=f"{term_id}.role", default="unknown"),
        "enabled": enabled,
        "weight_values": _float_values(
            _descriptor_field(descriptor, "weight_values", ()), name=f"{term_id}.weight_values"
        ),
        "weight_shape": _int_values(
            _descriptor_field(descriptor, "weight_shape", ()), name=f"{term_id}.weight_shape"
        ),
        "units": _text_value(_descriptor_field(descriptor, "units", None), name=f"{term_id}.units", default="unknown"),
        "gradient_method": _text_value(
            _descriptor_field(descriptor, "gradient_method", None),
            name=f"{term_id}.gradient_method",
            default="unknown",
        ),
        "hessian_method": _text_value(
            _descriptor_field(descriptor, "hessian_method", None),
            name=f"{term_id}.hessian_method",
            default="unknown",
        ),
        "effective_definition": _effective_definition_value(
            _descriptor_field(descriptor, "effective_definition", None),
            name=f"{term_id}.effective_definition",
        ),
    }


def _control_difference_weight_values(weights: np.ndarray) -> list[float]:
    """控制差分有效权重内容。

    各步各维一致为同一标量 ``s``（矩阵恒等于 ``s·I``）时返回 ``[s]``；
    非各向同性时返回全部逐步矩阵元素展平值，保证报告可查完整矩阵内容
    （实例身份哈希随内容变化，不再只有形状）。
    """
    if weights.ndim < 2 or weights.shape[-1] != weights.shape[-2] or weights.shape[-1] == 0:
        return []
    dim = int(weights.shape[-1])
    matrices = weights.reshape(-1, dim, dim)
    diagonal = np.diagonal(matrices, axis1=1, axis2=2)
    scalar = float(diagonal[0, 0])
    expected = np.eye(dim, dtype=np.float64) * scalar
    if bool(np.allclose(matrices, expected, rtol=0.0, atol=1e-12)):
        return [scalar]
    return [float(value) for value in weights.reshape(-1)]


def _control_difference_enabled(penalty: object, weights: np.ndarray, horizon: int | None) -> bool:
    """判断控制差分项在给定窗口内是否生效（优先用惩罚自身 is_active 判据）。"""
    is_active = getattr(penalty, "is_active", None)
    if horizon is not None and callable(is_active):
        try:
            return bool(is_active(horizon))
        except (TypeError, ValueError):
            pass
    if weights.ndim >= 1 and weights.shape[0] > 1:
        return bool(np.any(weights[1:] != 0.0))
    return False


def _control_difference_term_mapping(
    penalty: object, *, horizon: int | None
) -> dict[str, object]:
    """把控制差分惩罚转换为报告行（完整权重内容 + 有效定义 + 精确求导方法）。"""
    raw_weights = getattr(penalty, "weights", None)
    if raw_weights is None:
        raise TypeError(f"控制差分项缺少 weights 属性：实际 {type(penalty).__name__}")
    weights = np.asarray(raw_weights, dtype=np.float64)
    if not bool(np.isfinite(weights).all()):
        raise ValueError("控制差分项权重含 NaN/Inf：报告只接受有限数值")
    return {
        "id": "control_difference",
        "role": "control_difference",
        "enabled": _control_difference_enabled(penalty, weights, horizon),
        "weight_values": _control_difference_weight_values(weights),
        "weight_shape": [int(size) for size in weights.shape],
        "units": "quadratic_weight",
        "gradient_method": _text_value(
            getattr(penalty, "gradient_method", None),
            name="control_difference.gradient_method",
            default="unknown",
        ),
        "hessian_method": _text_value(
            getattr(penalty, "hessian_method", None),
            name="control_difference.hessian_method",
            default="unknown",
        ),
        "effective_definition": _effective_definition_value(
            getattr(penalty, "effective_definition", None),
            name="control_difference.effective_definition",
        ),
    }


def _transition_term_mapping(
    term: object, index: int, *, horizon: int | None
) -> dict[str, object]:
    """构建单个转移项报告行（只读项自身声明的 ``describe(horizon)``）。

    转移惩罚按 T5 合同声明 ``describe(horizon) -> TermDescriptor``；本函数
    duck-type 调用它并覆盖唯一 id 为 ``transition:{index}:{TypeName}``。
    未声明 describe 时如实记录 unknown（空权重），不读私有属性、不伪造权重。
    """
    term_id = f"transition:{index}:{type(term).__name__}"
    describe = getattr(term, "describe", None)
    if horizon is not None and callable(describe):
        row = _term_descriptor_mapping(describe(horizon))
        row["id"] = term_id
        row["role"] = "transition"
        return row
    enabled = True
    is_active = getattr(term, "is_active", None)
    if horizon is not None and callable(is_active):
        try:
            enabled = bool(is_active(horizon))
        except (TypeError, ValueError):
            enabled = True
    return {
        "id": term_id,
        "role": "transition",
        "enabled": enabled,
        "weight_values": [],
        "weight_shape": [],
        "units": "unknown",
        "gradient_method": "unknown",
        "hessian_method": "unknown",
        "effective_definition": None,
    }


def _curvature_contract_of(objective: object, context: object | None) -> str:
    """读取目标曲率合同（有上下文时按 requirements(horizon) 判定，缺失为 unknown）。"""
    horizon = getattr(context, "horizon", None)
    requirements = getattr(objective, "requirements", None)
    if callable(requirements) and isinstance(horizon, int):
        requirement_result = requirements(horizon)
        contract = getattr(requirement_result, "curvature_contract", None)
        if isinstance(contract, str) and contract:
            return contract
    local_cost = getattr(objective, "local_cost", None)
    contract = getattr(local_cost, "curvature_contract", None)
    if isinstance(contract, str) and contract:
        return contract
    return "unknown"


def _collect_methods(rows: list[dict[str, object]], key: str) -> tuple[str, ...]:
    """按出现顺序对报告行的求导方法去重。"""
    methods: list[str] = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, str) and value and value not in methods:
            methods.append(value)
    return tuple(methods)


def _build_terms(
    objective: object, context: object | None
) -> tuple[tuple[dict[str, object], ...], dict[str, object]]:
    """构建 terms 行与 effective_weights 汇总。

    覆盖目标声明的全部项：running/terminal 局部项、控制差分项与转移项；
    不使用目标 ID 分支，也不读取私有属性。
    """
    local_cost = getattr(objective, "local_cost", None)
    describe = getattr(local_cost, "describe", None)
    if not callable(describe):
        raise TypeError(
            "objective.local_cost 必须实现 LocalCost.describe()，"
            f"实际 {type(local_cost).__name__}"
        )
    descriptors = describe()
    if isinstance(descriptors, (str, bytes)) or not isinstance(descriptors, Sequence):
        raise TypeError(
            f"local_cost.describe() 必须返回 TermDescriptor 序列，实际 {type(descriptors).__name__}"
        )
    rows: list[dict[str, object]] = [
        _term_descriptor_mapping(descriptor) for descriptor in descriptors
    ]
    declared = declared_term_definitions(local_cost)
    if declared:
        for row in rows:
            row_id = str(row["id"])
            if row["effective_definition"] is None and row_id in declared:
                row["effective_definition"] = _effective_definition_value(
                    declared[row_id], name=f"{row_id}.effective_definition"
                )
    horizon = getattr(context, "horizon", None)
    horizon_int = horizon if isinstance(horizon, int) else None
    control_difference = getattr(objective, "control_difference", None)
    if control_difference is not None:
        rows.append(_control_difference_term_mapping(control_difference, horizon=horizon_int))
    transitions = getattr(objective, "transitions", ())
    if transitions is not None:
        for index, term in enumerate(transitions):
            rows.append(_transition_term_mapping(term, index, horizon=horizon_int))
    effective: dict[str, object] = {}
    for row in rows:
        effective[str(row["id"])] = {
            "enabled": row["enabled"],
            "weight_values": tuple(cast(Any, row["weight_values"])),
            "weight_shape": tuple(cast(Any, row["weight_shape"])),
        }
    return tuple(rows), effective


def _objective_identity(objective: object, context: object | None) -> dict[str, object]:
    """提取参与实例身份哈希的目标声明事实（项/权重/有效调度；无活动数组）。

    只消费目标公开声明的 ``describe()``/``describe_effective()`` 数据；
    缺失有效身份时记 ``None``，不读取私有属性、不补造调度的具体数值。
    """
    rows, effective_weights = _build_terms(objective, context)
    describe_effective = getattr(objective, "describe_effective", None)
    effective_identity: object | None = None
    if callable(describe_effective):
        declared = describe_effective()
        if declared is not None and not isinstance(declared, Mapping):
            raise TypeError(
                "objective.describe_effective() 必须返回 Mapping 或 None，"
                f"实际 {type(declared).__name__}"
            )
        effective_identity = declared
    return {
        "terms": rows,
        "effective_weights": effective_weights,
        "describe_effective": effective_identity,
    }


def _diag_value(diagnostics: object | None, key: str, default: object = None) -> object:
    """从 SolveDiagnostics 或 diagnostics Mapping 中读取一个键（缺失回退 default）。"""
    if diagnostics is None:
        return default
    if isinstance(diagnostics, Mapping):
        return diagnostics.get(key, default)
    return getattr(diagnostics, key, default)


def _validate_termination(value: object) -> str:
    """校验终止码属于 solver.TERMINATION_VALUES 词表。"""
    if not isinstance(value, str):
        raise TypeError(f"termination 必须是字符串，实际 {type(value).__name__}")
    from src.ilqt.solver import TERMINATION_VALUES

    if value not in TERMINATION_VALUES:
        raise ValueError(
            f"termination={value!r} 不在 solver.TERMINATION_VALUES 词表中："
            f"{sorted(TERMINATION_VALUES)}"
        )
    return value


def _diagnostics_indicate_solve(diagnostics: object | None) -> bool:
    """判断 diagnostics 是否表明求解器实际运行过（用于 optimization_state 推导）。"""
    if diagnostics is None:
        return False
    for key in ("usable", "converged", "termination", "candidate_cost", "iterations_requested"):
        if _diag_value(diagnostics, key) is not None:
            return True
    return False


def _derive_optimization_state(status: str, diagnostics: object | None) -> str:
    """按 status 与实际求解情况推导 optimization_state（不因 usable=False 改词）。"""
    explicit = _diag_value(diagnostics, "optimization_state")
    if explicit is not None:
        if not isinstance(explicit, str):
            raise TypeError(
                f"diagnostics.optimization_state 必须是字符串，实际 {type(explicit).__name__}"
            )
        return explicit
    normalized = status.strip().lower()
    if normalized in _OPTIMIZED_STATUSES:
        return "optimized"
    if normalized == "not_run":
        return "not_run"
    if normalized == "failed":
        return "failed"
    if normalized == "unreachable":
        return "failed" if _diagnostics_indicate_solve(diagnostics) else "not_run"
    return "unknown"


def build_objective_report(
    spec: ObjectiveSpec | None,
    inputs: ObjectiveInputs | None,
    context: ObjectiveBuildContext | None,
    objective: PlanningObjective | None,
    diagnostics: SolveDiagnostics | Mapping[str, object] | None,
    status: str,
    reason: str | None,
) -> ObjectiveReport:
    """构建单次规划目标的可序列化报告（缺失事实保持 unknown，不补填）。

    Args:
        spec: 规范化目标外壳；为 ``None`` 时回退使用 ``inputs.spec``。
        inputs: 本回合冻结输入；准备前失败可为 ``None``。
        context: 单次请求构建上下文；准备工作失败可为 ``None``。
        objective: 规划目标实例；构建失败可为 ``None``。
        diagnostics: 求解诊断（:class:`SolveDiagnostics` 或等价 mapping）；
            未求解可为 ``None``；Mapping 额外支持 initial_cost/final_cost/
            cost_breakdown/初始末成本分项/requested_backend/actual_backend/
            backend_reason/optimization_state/solver_control_hash/
            installed_source_hash/postprocess/postprocess_cost/control_origin/
            source_offset/cost_scope/iterations_requested/far_plan_policy/
            solver_step_policy 等键。
        status: 规划状态（原样记录，词表由调用方约定）。
        reason: 状态原因/失败原因。

    Returns:
        冻结的 :class:`ObjectiveReport`。

    Raises:
        TypeError: 参数类型非法（如 diagnostics 既非诊断对象也非 Mapping）。
        ValueError: 终止码不在 solver 词表、optimization_state/术语非法等。
    """
    if not isinstance(status, str):
        raise TypeError(f"status 必须是字符串，实际 {type(status).__name__}")
    # 显式 spec 优先；未提供时回退 inputs.spec（准备前失败两者都可能缺失）。
    effective_spec = spec if spec is not None else (inputs.spec if inputs is not None else None)
    if diagnostics is not None and not isinstance(diagnostics, Mapping) and not hasattr(
        diagnostics, "usable"
    ):
        raise TypeError(
            "diagnostics 必须是 SolveDiagnostics 或 Mapping（或 None），"
            f"实际 {type(diagnostics).__name__}"
        )

    spec_id = ""
    spec_version: int | None = None
    if effective_spec is not None:
        spec_id_value = getattr(effective_spec, "id", None)
        if isinstance(spec_id_value, str):
            spec_id = spec_id_value
        spec_version = _optional_int(
            getattr(effective_spec, "spec_version", None),
            name="spec_version",
            minimum=1,
        )
    formula_version = _optional_text(
        getattr(inputs, "formula_version", None), name="formula_version"
    ) if inputs is not None else None
    parameter_hash = parameter_identity_hash(inputs)
    policy = _normalize_policy(
        {
            "far_plan_policy": _diag_value(diagnostics, "far_plan_policy"),
            "solver_step_policy": _diag_value(diagnostics, "solver_step_policy"),
        }
    )
    reference_window = _optional_int(
        getattr(context, "request_step", None) if context is not None else None,
        name="reference_window",
        minimum=0,
    )
    instance_hash = instance_identity_hash(
        inputs,
        context,
        policy=policy,
        reference_window=reference_window,
        objective=objective,
    )

    known_sources = tuple(
        {"role": snapshot.role, "sha256": snapshot.sha256} for snapshot in inputs.sources
    ) if inputs is not None else ()
    if known_sources:
        reference: dict[str, object] = {
            "sources": [dict(source) for source in known_sources],
            "window_start": reference_window,
            "has_source": True,
        }
    else:
        reference = {"sources": [], "window_start": None, "has_source": False}

    context_mapping: dict[str, object] = {}
    if context is not None:
        context_mapping = {
            "dt": context.dt,
            "actuator_mode": context.actuator_mode,
            "horizon": context.horizon,
            "horizon_full": context.horizon_full,
            "nq": context.nq,
            "nx": context.nx,
            "nu": context.nu,
            "request_step": context.request_step,
            "k_hit": context.k_hit,
            "joint_names": list(context.joint_names),
            "ablation_mode": context.ablation_mode,
        }

    terms: tuple[dict[str, object], ...] = ()
    effective_weights: dict[str, object] = {}
    curvature_contract = "unknown"
    if objective is not None:
        terms, effective_weights = _build_terms(objective, context)
        curvature_contract = _curvature_contract_of(objective, context)

    termination_value = _diag_value(diagnostics, "termination")
    termination = None if termination_value is None else _validate_termination(termination_value)
    usable = _optional_bool(_diag_value(diagnostics, "usable"), name="usable")
    converged = _optional_bool(_diag_value(diagnostics, "converged"), name="converged")
    backend = _optional_text(_diag_value(diagnostics, "backend"), name="backend")
    actual_backend = _optional_text(
        _diag_value(diagnostics, "actual_backend"), name="actual_backend"
    ) or backend or "unknown"
    requested_backend = (
        _optional_text(_diag_value(diagnostics, "requested_backend"), name="requested_backend")
        or "unknown"
    )
    cost_scope = (
        _optional_text(_diag_value(diagnostics, "cost_scope"), name="cost_scope")
        or "solver_rollout"
    )
    control_origin = (
        _optional_text(_diag_value(diagnostics, "control_origin"), name="control_origin")
        or "unknown"
    )
    raw_cost_breakdown = _diag_value(diagnostics, "cost_breakdown")
    raw_initial_breakdown = _diag_value(diagnostics, "initial_cost_breakdown")
    raw_final_breakdown = _diag_value(diagnostics, "final_cost_breakdown")
    if raw_cost_breakdown is None:
        # 旧兼容字段不得用空值掩盖已存在的初/末分项：优先映射最终分项，
        # 其次初始分项（求解器真实历史始终保留在独立字段中）。
        if raw_final_breakdown is not None:
            raw_cost_breakdown = raw_final_breakdown
        elif raw_initial_breakdown is not None:
            raw_cost_breakdown = raw_initial_breakdown

    unknown_fields: list[str] = []
    if effective_spec is None:
        unknown_fields.extend(("spec_id", "spec_version"))
    if inputs is None:
        unknown_fields.extend(
            ("formula_version", "parameter_identity_hash", "instance_identity_hash", "sources")
        )
    if context is None:
        unknown_fields.extend(("instance_identity_hash", "context"))
    if objective is None:
        unknown_fields.extend(
            (
                "terms",
                "effective_weights",
                "gradient_methods",
                "hessian_methods",
                "curvature_contract",
            )
        )
    if diagnostics is None:
        unknown_fields.extend(
            (
                "diagnostics",
                "usable",
                "converged",
                "termination",
                "stationarity_kind",
                "projected_gradient_norm",
                "actual_backend",
                "initial_cost",
                "final_cost",
            )
        )
    deduplicated: dict[str, None] = {}
    for field_name in unknown_fields:
        deduplicated.setdefault(field_name, None)

    return ObjectiveReport(
        schema_version=SCHEMA_VERSION,
        spec_id=spec_id,
        spec_version=spec_version,
        formula_version=formula_version,
        parameter_identity_hash=parameter_hash,
        instance_identity_hash=instance_hash,
        sources=known_sources,
        terms=terms,
        effective_weights=effective_weights,
        gradient_methods=_collect_methods(list(terms), "gradient_method"),
        hessian_methods=_collect_methods(list(terms), "hessian_method"),
        curvature_contract=curvature_contract,
        curvature_corrections=_optional_int(
            _diag_value(diagnostics, "curvature_corrections", 0),
            name="curvature_corrections",
            minimum=0,
        )
        or 0,
        curvature_correction_norm_max=_finite_float(
            _diag_value(diagnostics, "curvature_correction_norm_max", 0.0),
            name="curvature_correction_norm_max",
        ),
        requested_backend=requested_backend,
        actual_backend=actual_backend,
        backend_reason=_optional_text(
            _diag_value(diagnostics, "backend_reason"), name="backend_reason"
        ),
        optimization_state=_derive_optimization_state(status, diagnostics),
        usable=usable,
        converged=converged,
        termination=termination,
        stationarity_kind=_optional_text(
            _diag_value(diagnostics, "stationarity_kind"), name="stationarity_kind"
        ),
        projected_gradient_norm=_finite_or_none(
            _diag_value(diagnostics, "projected_gradient_norm"),
            name="projected_gradient_norm",
        ),
        initial_cost=_finite_or_none(
            _diag_value(diagnostics, "initial_cost"), name="initial_cost"
        ),
        final_cost=_finite_or_none(_diag_value(diagnostics, "final_cost"), name="final_cost"),
        cost_breakdown=cast(
            "Mapping[str, float]",
            _freeze_float_mapping(raw_cost_breakdown, name="cost_breakdown")
            if raw_cost_breakdown is not None
            else FrozenDict(),
        ),
        initial_cost_breakdown=cast(
            "Mapping[str, float]",
            _freeze_float_mapping(raw_initial_breakdown, name="initial_cost_breakdown")
            if raw_initial_breakdown is not None
            else FrozenDict(),
        ),
        final_cost_breakdown=cast(
            "Mapping[str, float]",
            _freeze_float_mapping(raw_final_breakdown, name="final_cost_breakdown")
            if raw_final_breakdown is not None
            else FrozenDict(),
        ),
        cost_scope=cost_scope,
        descent_check=_optional_text(
            _diag_value(diagnostics, "descent_check"), name="descent_check"
        ),
        acceptance_reason=_optional_text(
            _diag_value(diagnostics, "acceptance_reason"), name="acceptance_reason"
        ),
        solver_control_hash=_optional_text(
            _diag_value(diagnostics, "solver_control_hash"), name="solver_control_hash"
        ),
        installed_source_hash=_optional_text(
            _diag_value(diagnostics, "installed_source_hash"), name="installed_source_hash"
        ),
        postprocess=cast(
            "Mapping[str, object] | None", _diag_value(diagnostics, "postprocess")
        ),
        postprocess_cost=_finite_or_none(
            _diag_value(diagnostics, "postprocess_cost"), name="postprocess_cost"
        ),
        control_origin=control_origin,
        source_offset=_optional_int(
            _diag_value(diagnostics, "source_offset"), name="source_offset", minimum=0
        ),
        reference=reference,
        context=context_mapping,
        policy=policy,
        status=status,
        reason=reason,
        unknown_fields=tuple(deduplicated),
        nominal_feasible=_optional_bool(
            _diag_value(diagnostics, "nominal_feasible"), name="nominal_feasible"
        ),
        feasibility_scope=_optional_text(
            _diag_value(diagnostics, "feasibility_scope"), name="feasibility_scope"
        ),
        clipped_steps=_optional_int(
            _diag_value(diagnostics, "clipped_steps"), name="clipped_steps", minimum=0
        ),
        regularization_retries=_optional_int(
            _diag_value(diagnostics, "regularization_retries"),
            name="regularization_retries",
            minimum=0,
        ),
        candidate_cost=_finite_or_none(
            _diag_value(diagnostics, "candidate_cost"), name="candidate_cost"
        ),
        candidate_accepted=_optional_bool(
            _diag_value(diagnostics, "candidate_accepted"), name="candidate_accepted"
        ),
        linearization=_optional_text(
            _diag_value(diagnostics, "linearization"), name="linearization"
        ),
        iterations_requested=_optional_int(
            _diag_value(diagnostics, "iterations_requested"),
            name="iterations_requested",
            minimum=0,
        ),
    )


# ── 单回合内存证据记录器 ──────────────────────────────────────────────

_RECORDER_SCHEMA_VERSION: int = 1


def _freeze_record_mapping(value: Mapping[object, object], *, name: str) -> FrozenDict:
    """冻结记录映射（子值支持内嵌 ObjectiveReport 的递归序列化）。"""
    frozen: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"{name} 的键必须是非空字符串，实际 {key!r}")
        frozen[key] = _freeze_record_value(item, name=f"{name}.{key}")
    return FrozenDict(frozen)


def _freeze_record_value(value: object, *, name: str) -> object:
    """冻结记录值；ObjectiveReport 实例先转换为 mapping（记录不得携带活跃对象）。"""
    if isinstance(value, ObjectiveReport):
        return freeze_report_value(value.to_mapping(), name=name)
    if isinstance(value, Mapping):
        return _freeze_record_mapping(value, name=name)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_record_value(child, name=f"{name}[{index}]")
            for index, child in enumerate(value)
        )
    return _freeze_report_value(value, name=name)


class ObjectiveEvidenceRecorder:
    """单回合主线程内的目标证据记录器（纯内存、无 IO、无锁、无时间戳）。

    入口对记录做深拷贝 + JSON 冻结，``snapshot()`` 每次返回全量独立深拷贝，
    因此外部修改传入 dict 或 snapshot 均不影响内部证据。记录键集合宽松：
    不认识的键原样保留（产物层按需读取），不做严格 schema 校验。

    内部结构（``snapshot()`` 同构）::

        {
            "schema_version": 1,
            "plan_attempts": [...],
            "accepted_plans": [...],
            "consumed": [...],
            "diagnostics": {"schema_version": 1, "entries": [...]},
            "execution_calls": [
                {"call_id": 0, "record": {...}, "status": "started"
                 | "completed" | "failed",
                 "error_type": None | str, "error_message": None | str},
                ...
            ],
        }
    """

    def __init__(self) -> None:
        self._plan_attempts: list[FrozenDict] = []
        self._accepted_plans: list[FrozenDict] = []
        self._consumed: list[FrozenDict] = []
        self._diagnostics: list[FrozenDict] = []
        self._execution_calls: list[dict[str, object]] = []
        self._next_call_id: int = 0

    @staticmethod
    def _freeze_record(record: object, *, name: str) -> FrozenDict:
        """深拷贝并冻结一条记录（必须是字符串键 Mapping）。"""
        if not isinstance(record, Mapping):
            raise TypeError(f"{name} 必须是字符串键 Mapping，实际 {type(record).__name__}")
        frozen = _freeze_record_value(record, name=name)
        if not isinstance(frozen, FrozenDict):
            raise TypeError(f"{name} 冻结结果必须是映射")
        return frozen

    def record_plan_attempt(self, record: Mapping[str, object]) -> None:
        """记录一次规划尝试（入口深拷贝，外部修改不影响内部）。"""
        self._plan_attempts.append(self._freeze_record(record, name="record_plan_attempt"))

    def accept_plan(self, record: Mapping[str, object]) -> None:
        """记录一次被接受的规划（入口深拷贝，追加新副本）。"""
        self._accepted_plans.append(self._freeze_record(record, name="accept_plan"))

    def record_consumed(self, record: Mapping[str, object]) -> None:
        """记录一次已消费的控制量/计划（入口深拷贝）。"""
        self._consumed.append(self._freeze_record(record, name="record_consumed"))

    def record_diagnostic(self, record: Mapping[str, object]) -> None:
        """记录一条单回合诊断快照（入口深拷贝 + JSON 冻结，保持调用顺序）。"""
        self._diagnostics.append(self._freeze_record(record, name="record_diagnostic"))

    def begin_execute(self, record: Mapping[str, object]) -> int:
        """开始一次执行调用并返回自增 ``call_id``（从 0 开始）。"""
        frozen = self._freeze_record(record, name="begin_execute")
        call_id = self._next_call_id
        self._next_call_id += 1
        self._execution_calls.append(
            {
                "call_id": call_id,
                "record": frozen,
                "status": "started",
                "error_type": None,
                "error_message": None,
            }
        )
        return call_id

    def _execution_call(self, call_id: int) -> dict[str, object]:
        """按 ``call_id`` 查找执行调用记录；不存在时抛 KeyError。"""
        normalized = _optional_int(call_id, name="call_id", minimum=0)
        if normalized is None:
            raise KeyError("call_id 不得为 None")
        for entry in self._execution_calls:
            if entry["call_id"] == normalized:
                return entry
        raise KeyError(
            f"未知的 call_id={normalized}：只有 begin_execute 返回的 id 才有效"
        )

    def complete_execute(self, call_id: int) -> None:
        """标记执行调用完成；未知 id 抛 KeyError，重复完成抛 ValueError。"""
        entry = self._execution_call(call_id)
        status = entry["status"]
        if status != "started":
            raise ValueError(
                f"call_id={call_id} 已处于终态 {status!r}，不可重复完成"
            )
        entry["status"] = "completed"
        # 执行器是否真正完成物理动作不由 runner 观测，故明确记 unknown，
        # 不据 status=completed 推断物理结果（B3/T8 合同）。
        entry["physical_outcome"] = "unknown"

    def fail_execute(self, call_id: int, error_type: str, error_message: str) -> None:
        """标记执行调用失败并记录错误类型/消息；未知 id/重复失败明确报错。"""
        normalized_error_type = _required_text(error_type, name="error_type")
        if not normalized_error_type:
            raise ValueError("error_type 不得为空字符串")
        normalized_error_message = _required_text(error_message, name="error_message")
        entry = self._execution_call(call_id)
        status = entry["status"]
        if status != "started":
            raise ValueError(
                f"call_id={call_id} 已处于终态 {status!r}，不可重复标记失败"
            )
        entry["status"] = "failed"
        # 抛错路径无法判定物理执行结果，合同要求显式记 unknown。
        entry["physical_outcome"] = "unknown"
        entry["error_type"] = normalized_error_type
        entry["error_message"] = normalized_error_message

    def snapshot(self) -> dict[str, object]:
        """返回全量证据的独立深拷贝（JSON-safe；修改结果不影响内部）。"""
        return {
            "schema_version": _RECORDER_SCHEMA_VERSION,
            "plan_attempts": [_json_native(record) for record in self._plan_attempts],
            "accepted_plans": [_json_native(record) for record in self._accepted_plans],
            "consumed": [_json_native(record) for record in self._consumed],
            "diagnostics": {
                "schema_version": _RECORDER_SCHEMA_VERSION,
                "entries": [_json_native(record) for record in self._diagnostics],
            },
            "execution_calls": [
                {
                    "call_id": entry["call_id"],
                    "record": _json_native(entry["record"]),
                    "status": entry["status"],
                    # 物理执行结果由执行器决定，runner 只能观测到调用状态；
                    # 未判定时保持 unknown（B3/T8 合同）。
                    "physical_outcome": entry.get("physical_outcome", "unknown"),
                    "error_type": entry["error_type"],
                    "error_message": entry["error_message"],
                }
                for entry in self._execution_calls
            ],
        }
