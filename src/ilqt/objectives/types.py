"""统一规划目标的数据合同与公开协议。

本模块只定义不可变数据合同、公开 Protocol 与通用校验工具，
不依赖 ``cost``/``factory``/``controller``/``sim`` 模块，避免
``cost.py ↔ objectives`` 形成循环导入（设计文档第一阶段）。

数学约定（与 ``docs/rm65_mpc_ilqr_core.md`` 一致，公式只在该文档维护）：

- 对外轨迹布局：``X`` 为 ``(N+1, NX)``，``U`` 为 ``(N, NU)``；
- 运行/终端导数分别为 ``StageD = (lx, lu, lxx, lux, luu)`` 与
  ``TerminalD = (lx, lxx)``；
- 控制记忆增广后状态 ``z = [x, p]``，``p`` 维度与 ``u`` 相同，
  ``p_(k+1) = u_k``、``p_0 = 0``。

公开接口只承诺本模块与 ``core`` 中出现的类型；求解器内部缓冲
（Riccati 缓冲、诊断构造器）不属于第三方扩展接口。
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeAlias, runtime_checkable

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from src.ilqt.objectives.core import PlanningObjective
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.ilqt.tube_types import HittingTube

#: 求解器/目标接口统一的 float64 数组类型。
F64 = NDArray[np.float64]

#: 运行阶段导数块顺序：(lx, lu, lxx, lux, luu)。
StageD = tuple[F64, F64, F64, F64, F64]

#: 终端阶段导数块顺序：(lx, lxx)。
TerminalD = tuple[F64, F64]

#: 目标项角色（报告/描述用）。
TermRole = Literal["running", "terminal", "control_difference", "transition"]

#: 曲率合同声明（psd_local_model | general_symmetric）。
CurvatureContract = Literal["psd_local_model", "general_symmetric"]

#: 对称性校验的相对/绝对容差（只用于声明数据一致性，不放大求解器判据）。
_SYMMETRY_TOL = 1e-10


@dataclass(frozen=True)
class TermDescriptor:
    """单个目标项的描述数据（报告只读取这里声明的字段）。

    Attributes:
        id: 唯一稳定标识（由 CompositeCost / PlanningObjective 统一分配）。
        role: 运行/终端/控制差分/转移项角色。
        enabled: 该项是否参与当前目标计值。
        weight_values: 可序列化数值权重元组（未声明时为空元组）。
        weight_shape: 权重形状元组（未声明时为空元组）。
        units: 权重单位说明（物理/无量纲/自定义）。
        gradient_method: 梯度来源说明（解析/差分/GN 等）。
        hessian_method: Hessian 来源说明（解析/GN/weighted-GN 等）。
        effective_definition: 该项实际生效的完整数学定义（权重矩阵内容、
            阈值/动态限位、积分/求导方法等）；未声明有效定义时为 ``None``，
            报告与实例身份如实记为 unknown/Null，不补造数值。
    """

    id: str
    role: TermRole
    enabled: bool
    weight_values: tuple[float, ...]
    weight_shape: tuple[int, ...]
    units: str
    gradient_method: str
    hessian_method: str
    effective_definition: FrozenJsonMapping | None = None

    def __post_init__(self) -> None:
        definition = self.effective_definition
        if definition is None:
            return
        if not isinstance(definition, Mapping):
            raise TypeError(
                f"TermDescriptor({self.id}).effective_definition 必须是 "
                f"Mapping 或 None，实际 {type(definition).__name__}"
            )
        object.__setattr__(
            self,
            "effective_definition",
            freeze_json_mapping(
                definition, name=f"TermDescriptor({self.id}).effective_definition"
            ),
        )


@dataclass(frozen=True)
class ObjectiveRequirements:
    """目标对求解器的能力需求（求解器据此选择后端与状态判据）。

    Attributes:
        needs_control_augmentation: 是否需要控制记忆增广状态 ``z=[x,p]``。
        needs_full_fd: 是否需要完整有限差分动力学（转移/加速度项等）。
        supports_cpp: 是否满足原 C++ 局部内核的前置条件。
        curvature_contract: 曲率合同声明；自定义目标默认 general_symmetric。
        reasons: 决策理由（报告/诊断用，不参与数学）。
    """

    needs_control_augmentation: bool
    needs_full_fd: bool
    supports_cpp: bool
    curvature_contract: CurvatureContract
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SolverReadyProblem:
    """目标预处理后的求解问题（内部构造；不承诺第三方扩展）。

    所有数组都是独立快照（写保护），不随外部输入或局部项的
    Flyweight 缓冲变化。

    Attributes:
        Z: 增广/物理状态轨迹；未增广时即 ``X``，形状 ``(N+1, NX)``。
        As: 各步状态雅可比（增广后维度同步变化）。
        Bs: 各步控制雅可比（增广后维度同步变化）。
        stage_derivatives: 各步阶段导数（增广后维度同步变化）。
        terminal_derivatives: 终端导数（增广后维度同步变化）。
        physical_nx: 物理状态维数 NX（增广前的模型状态维）。
        control_memory_enabled: 是否启用控制记忆增广。
    """

    Z: F64
    As: tuple[F64, ...]
    Bs: tuple[F64, ...]
    stage_derivatives: tuple[StageD, ...]
    terminal_derivatives: TerminalD
    physical_nx: int
    control_memory_enabled: bool


@runtime_checkable
class LocalCost(Protocol):
    """纯局部目标接口（求解器只依赖这三/四参数契约）。

    与 ``components/protocols.py`` 中项级四参数协议不同：这里的实现
    已把 FK 上下文、权重与时间索引封装好，求解器只按步调用。
    """

    def running_cost(self, x: F64, u: F64, k: int) -> float:
        """计算第 k 步运行代价 l_k(x, u)。"""
        ...

    def running_derivatives(self, x: F64, u: F64, k: int) -> StageD:
        """计算第 k 步运行导数 (lx, lu, lxx, lux, luu)。"""
        ...

    def terminal_cost(self, x: F64) -> float:
        """计算终端代价 l_N(x)。"""
        ...

    def terminal_derivatives(self, x: F64) -> TerminalD:
        """计算终端导数 (lx, lxx)。"""
        ...

    def breakdown(self, X: F64, U: F64) -> dict[str, float]:
        """按项 ID 分解整条轨迹的局部代价（诊断/报告用）。"""
        ...

    def describe(self) -> tuple[TermDescriptor, ...]:
        """返回局部项描述元组（报告只读取声明字段）。"""
        ...


@runtime_checkable
class TransitionPenalty(Protocol):
    """跨步转移惩罚协议（本阶段只定义，生产装配由后续任务接入）。

    数学形式：``f_k(x_k, u_k, x_(k+1))``，对第 k 步阶段导数有贡献。
    参数数组均为 float64，``k`` 为窗口内步索引。

    协议只要求 ``cost`` 与 ``quadraticize`` 两个方法（M4）。可选声明
    ``is_active(horizon) -> bool`` 用于在权重全零时自证"不生效"，从而
    保持 Python 后端能力；未声明该方法的合规项被视为生效（需要完整 FD），
    :class:`~src.ilqt.objectives.core.PlanningObjective` 会保守按 full-FD
    处理，不要求插件实现未声明的接口。
    """

    def cost(self, x: F64, u: F64, x_next: F64, k: int) -> float:
        """计算第 k 个转移项代价。"""
        ...

    def quadraticize(
        self, x: F64, u: F64, x_next: F64, A: F64, B: F64, k: int
    ) -> StageD:
        """返回该项对第 k 步阶段导数的贡献 (lx, lu, lxx, lux, luu)。"""
        ...


# ── 通用校验工具（统一入口；错误信息带 term ID / k / 期望维度）──


def as_float64(value: object, *, name: str) -> F64:
    """把输入规范化为 float64 连续数组；拒绝 object/complex 等非法 dtype。

    Args:
        value: 任意类数组输入。
        name: 错误信息中使用的字段名。

    Returns:
        C 连续的 float64 数组（不保证拷贝；消费方需要快照时另行复制）。

    Raises:
        ValueError: 输入 dtype 不是有限实数类型（如 object/complex/字符串）。
    """
    arr = np.asarray(value)
    kind = arr.dtype.kind
    if kind in {"O", "c", "U", "S", "V", "M", "m"}:
        raise ValueError(
            f"{name} 必须是有限实数数组（float/int），实际 dtype={arr.dtype!r}"
        )
    if kind not in {"b", "i", "u", "f"}:
        raise ValueError(
            f"{name} 不支持的 dtype={arr.dtype!r}；只接受有限实数数组"
        )
    out = np.ascontiguousarray(arr, dtype=np.float64)
    if out.size and not bool(np.isfinite(out).all()):
        raise ValueError(f"{name} 含 NaN/Inf，目标合同只接受有限数值")
    return out


def require_shape(arr: F64 | np.ndarray, shape: tuple[int, ...], *, name: str) -> None:
    """校验数组形状；失败信息包含期望/实际维度。

    Args:
        arr: 待校验数组。
        shape: 期望形状。
        name: 错误信息字段名（含 term ID / k）。

    Raises:
        ValueError: 形状不匹配。
    """
    actual = tuple(int(v) for v in arr.shape)
    if actual != tuple(shape):
        raise ValueError(f"{name} 形状错误：期望 {tuple(shape)}，实际 {actual}")


def require_symmetric(arr: F64, *, name: str) -> None:
    """校验方阵 Hessian 块对称；非对称输入直接失败。"""
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{name} 必须是方阵，实际形状 {tuple(arr.shape)}")
    if arr.size == 0:
        return
    scale = max(1.0, float(np.max(np.abs(arr))))
    asym = float(np.max(np.abs(arr - arr.T)))
    if asym > _SYMMETRY_TOL * scale:
        raise ValueError(
            f"{name} 必须对称（Hessian 合同）：最大非对称量 {asym:.3e} "
            f"> 容差 {_SYMMETRY_TOL * scale:.3e}"
        )


def validate_stage_derivatives(
    derivatives: object, *, term_id: str, k: int, nx: int, nu: int
) -> StageD:
    """校验并规范化一组运行阶段导数 (lx, lu, lxx, lux, luu)。

    Args:
        derivatives: 待校验的五元组。
        term_id: 目标项 ID（错误信息定位用）。
        k: 步索引。
        nx: 状态维数。
        nu: 控制维数。

    Returns:
        规范化后的五元组（float64 连续数组，尚未复制为快照）。

    Raises:
        ValueError: 维度/有限性/对称性不满足合同。
    """
    lx: Any
    lu: Any
    lxx: Any
    lux: Any
    luu: Any
    try:
        lx, lu, lxx, lux, luu = derivatives  # type: ignore[misc]
    except (TypeError, ValueError) as exc:  # 元素数不对
        raise ValueError(
            f"{term_id} k={k} 运行导数必须是 5 元组 (lx,lu,lxx,lux,luu)，"
            f"实际 {type(derivatives).__name__}"
        ) from exc
    lx_a = as_float64(lx, name=f"{term_id} k={k} lx")
    lu_a = as_float64(lu, name=f"{term_id} k={k} lu")
    lxx_a = as_float64(lxx, name=f"{term_id} k={k} lxx")
    lux_a = as_float64(lux, name=f"{term_id} k={k} lux")
    luu_a = as_float64(luu, name=f"{term_id} k={k} luu")
    require_shape(lx_a, (nx,), name=f"{term_id} k={k} lx")
    require_shape(lu_a, (nu,), name=f"{term_id} k={k} lu")
    require_shape(lxx_a, (nx, nx), name=f"{term_id} k={k} lxx")
    require_shape(lux_a, (nu, nx), name=f"{term_id} k={k} lux")
    require_shape(luu_a, (nu, nu), name=f"{term_id} k={k} luu")
    require_symmetric(lxx_a, name=f"{term_id} k={k} lxx")
    require_symmetric(luu_a, name=f"{term_id} k={k} luu")
    return (lx_a, lu_a, lxx_a, lux_a, luu_a)


def validate_terminal_derivatives(
    derivatives: object, *, term_id: str, nx: int
) -> TerminalD:
    """校验并规范化终端导数 (lx, lxx)。

    Args:
        derivatives: 待校验二元组。
        term_id: 目标项 ID。
        nx: 状态维数。

    Returns:
        规范化后的二元组。

    Raises:
        ValueError: 维度/有限性/对称性不满足合同。
    """
    lx: Any
    lxx: Any
    try:
        lx, lxx = derivatives  # type: ignore[misc]
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{term_id} 终端导数必须是 2 元组 (lx,lxx)，"
            f"实际 {type(derivatives).__name__}"
        ) from exc
    lx_a = as_float64(lx, name=f"{term_id} terminal lx")
    lxx_a = as_float64(lxx, name=f"{term_id} terminal lxx")
    require_shape(lx_a, (nx,), name=f"{term_id} terminal lx")
    require_shape(lxx_a, (nx, nx), name=f"{term_id} terminal lxx")
    require_symmetric(lxx_a, name=f"{term_id} terminal lxx")
    return lx_a, lxx_a


def copy_frozen(arr: F64) -> F64:
    """复制数组并设置写保护（作为不随外部修改变化的快照）。"""
    out = np.array(arr, dtype=np.float64, order="C", copy=True)
    out.setflags(write=False)
    return out


def validate_trajectory(
    X: object, U: object
) -> tuple[F64, F64, int, int, int]:
    """校验并规范化 (X, U) 轨迹布局。

    Args:
        X: 状态轨迹 ``(N+1, NX)``。
        U: 控制轨迹 ``(N, NU)``。

    Returns:
        ``(X, U, N, NX, NU)``，数组为 float64 连续视图/拷贝。

    Raises:
        ValueError: 维度、形状、有限性或 N=0 不满足合同。
    """
    Xa = as_float64(X, name="X")
    Ua = as_float64(U, name="U")
    if Xa.ndim != 2 or Ua.ndim != 2:
        raise ValueError(
            f"轨迹必须是二维数组：X 期望 (N+1,NX)，U 期望 (N,NU)；"
            f"实际 X.ndim={Xa.ndim}, U.ndim={Ua.ndim}"
        )
    n_controls = int(Ua.shape[0])
    if n_controls < 1:
        raise ValueError("控制窗口长度 N=0 被拒绝：规划目标至少需要 1 个控制步")
    if int(Xa.shape[0]) != n_controls + 1:
        raise ValueError(
            f"X 行数必须为 N+1：N={n_controls}，期望 {n_controls + 1} 行，"
            f"实际 {Xa.shape[0]} 行"
        )
    nx, nu = int(Xa.shape[1]), int(Ua.shape[1])
    if nx < 1 or nu < 1:
        raise ValueError(f"状态/控制维数必须为正：NX={nx}, NU={nu}")
    return Xa, Ua, n_controls, nx, nu


# ── 第二阶段：目标工厂输入/上下文合同（ObjectiveSpec → Inputs → Factory）──
#
# 设计约束（objective-refactor-plan.md Task6）：
# - ObjectiveInputs 是“每回合不可变事实”的唯一载体，其 describe() 是参数身份
#   的唯一事实来源；路径只作为来源定位，数学身份只看输入内容 SHA256；
# - ObjectiveBuildContext 是“每次规划构建”的只读动态快照，不携带 settings
#   （settings 已在 Inputs 中冻结，避免两份权威）；
# - 冻结容器只允许有限 JSON 标量与递归容器；data 类映射额外允许复制后只读的
#   float64 数组；拒绝任意对象/env/callable/路径/字节（路径只出现在 source_path）。

#: 冻结容器允许的 JSON 标量叶子值域。
FrozenJsonScalar: TypeAlias = bool | int | float | str | None


class FrozenDict(dict[str, object]):
    """冻结映射：阻断全部原地写操作，供 Inputs/Spec/Context 递归容器使用。

    只应由 :func:`freeze_json_mapping` / :func:`freeze_data_mapping` 构造。
    保持 ``dict`` 语义（JSON 可序列化、与普通 dict 相等），便于 describe()
    产物与报告层直接复用；内容（含只读数组）在冻结后不再变化，因此
    ``copy``/``deepcopy`` 直接返回自身是安全的。
    """

    __slots__ = ()

    def _reject(self, *args: object, **kwargs: object) -> None:
        raise TypeError(
            "冻结映射不可修改：目标输入合同要求在构造时一次性冻结，"
            "需要新快照请重新调用 freeze_json_mapping/freeze_data_mapping"
        )

    __setitem__ = _reject  # type: ignore[assignment]
    __delitem__ = _reject  # type: ignore[assignment]
    clear = _reject  # type: ignore[assignment]
    pop = _reject  # type: ignore[assignment]
    popitem = _reject  # type: ignore[assignment]
    setdefault = _reject  # type: ignore[assignment]
    update = _reject  # type: ignore[assignment]
    __ior__ = _reject  # type: ignore[assignment]

    def __copy__(self) -> FrozenDict:
        """冻结内容不可变，拷贝直接返回自身。"""
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> FrozenDict:
        """冻结内容不可变（数组写保护），深拷贝直接返回自身。"""
        del memo
        return self


#: 冻结 JSON 映射（spec.params 等的运行期具体类型为 :class:`FrozenDict`）。
FrozenJsonMapping: TypeAlias = FrozenDict

#: 冻结数据映射（settings/limits/data：额外允许复制后只读 float64 数组）。
FrozenDataMapping: TypeAlias = FrozenDict

#: 冻结 JSON 值（递归容器为 tuple / FrozenDict）。
FrozenJsonValue: TypeAlias = (
    bool | int | float | str | None | tuple["FrozenJsonValue", ...] | FrozenDict
)

#: 冻结数据值（在 JSON 值基础上额外允许只读 float64 数组）。
FrozenDataValue: TypeAlias = (
    bool
    | int
    | float
    | str
    | None
    | F64
    | tuple["FrozenDataValue", ...]
    | FrozenDict
)


def _finite_float(
    value: float, *, name: str, allow_nonfinite: bool = False
) -> float:
    """把数值规范化为 Python float（默认要求有限）。

    ``allow_nonfinite=True`` 仅用于限位快照这类语义上允许 ``inf``（无上限）
    的数据映射；目标 JSON 参数/报告仍必须有限。
    """
    out = float(value)
    if np.isnan(out):
        raise ValueError(f"{name} 不允许 NaN，实际 {out!r}")
    if np.isinf(out):
        if not allow_nonfinite:
            raise ValueError(f"{name} 必须是有限数值，实际 {out!r}")
        if out < 0.0:
            raise ValueError(
                f"{name} 只允许正 Inf 表示无上限，不允许负 Inf，实际 {out!r}"
            )
    return out


def _freeze_mapping(
    value: Mapping[str, object],
    *,
    name: str,
    allow_arrays: bool,
    allow_nonfinite: bool = False,
) -> FrozenDict:
    """递归冻结字符串键映射（内部实现，错误信息带完整路径）。"""
    frozen: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise TypeError(f"{name} 的键必须是非空字符串，实际 {key!r}")
        frozen[key] = _freeze_value(
            item,
            name=f"{name}.{key}",
            allow_arrays=allow_arrays,
            allow_nonfinite=allow_nonfinite,
        )
    return FrozenDict(frozen)


def _freeze_value(
    value: object,
    *,
    name: str,
    allow_arrays: bool,
    allow_nonfinite: bool = False,
) -> object:
    """递归冻结单个值（标量/容器；data 映射额外允许 float64 数组）。"""
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _finite_float(value, name=name, allow_nonfinite=allow_nonfinite)
    if isinstance(value, np.generic):
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return _finite_float(
                float(value), name=name, allow_nonfinite=allow_nonfinite
            )
        if isinstance(value, np.str_):
            return str(value)
        raise TypeError(
            f"{name} 不允许 numpy 标量 dtype={value.dtype!r}："
            "只接受有限 JSON 标量/容器"
        )
    if isinstance(value, np.ndarray):
        if not allow_arrays:
            raise TypeError(
                f"{name} 不允许数组：JSON 参数只接受有限标量/容器；"
                "数组只能出现在 data 类映射（Inputs.settings/Context.limits/快照 data）"
            )
        if value.dtype != np.float64:
            raise TypeError(
                f"{name} 只允许 float64 数组（目标合同要求显式 float64），"
                f"实际 dtype={value.dtype!r}"
            )
        out = np.array(value, dtype=np.float64, order="C", copy=True)
        if out.size and not bool(np.isfinite(out).all()):
            if not allow_nonfinite:
                raise ValueError(f"{name} 含 NaN/Inf，目标合同只接受有限数值")
            if bool(np.isnan(out).any()):
                raise ValueError(
                    f"{name} 不允许 NaN（只允许正 Inf 表示无上限）"
                )
            if bool(np.isneginf(out).any()):
                raise ValueError(
                    f"{name} 不允许负 Inf（只允许正 Inf 表示无上限）"
                )
        out.setflags(write=False)
        return out
    if callable(value):
        raise TypeError(
            f"{name} 不允许 callable：目标输入必须是可哈希/可序列化的冻结数据，"
            "不接受函数或任意可调用对象"
        )
    if isinstance(value, (Path, bytes, bytearray, memoryview)):
        raise TypeError(
            f"{name} 不允许路径/字节：路径只能作为输入来源 source_path，"
            "原始字节只能放在 ObjectiveInputSnapshot.raw_bytes"
        )
    if isinstance(value, Mapping):
        return _freeze_mapping(
            value,
            name=name,
            allow_arrays=allow_arrays,
            allow_nonfinite=allow_nonfinite,
        )
    if isinstance(value, (tuple, list)):
        frozen_items = tuple(
            _freeze_value(
                child,
                name=f"{name}[{index}]",
                allow_arrays=allow_arrays,
                allow_nonfinite=allow_nonfinite,
            )
            for index, child in enumerate(value)
        )
        return frozen_items
    raise TypeError(
        f"{name} 含不支持的对象类型 {type(value).__name__}：只允许有限 JSON 标量/"
        "递归容器（data 类映射另允许只读 float64 数组），不接受 env/任意对象"
    )


def freeze_json_mapping(
    value: Mapping[str, object], *, name: str = "mapping"
) -> FrozenJsonMapping:
    """递归冻结 JSON 映射（只允许有限标量 + tuple/list/Mapping 容器）。

    Args:
        value: 待冻结的字符串键映射。
        name: 错误信息中的字段名（带嵌套路径）。

    Returns:
        递归不可变的 :class:`FrozenDict`；嵌套序列规范化为 tuple。

    Raises:
        TypeError: 顶层不是 Mapping、键非字符串，或含 callable/路径/任意对象。
        ValueError: 数值非有限（NaN/Inf）。
    """
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{name} 必须是字符串键映射（Mapping），实际 {type(value).__name__}"
        )
    return _freeze_mapping(value, name=name, allow_arrays=False)


def freeze_data_mapping(
    value: Mapping[str, object],
    *,
    name: str = "mapping",
    allow_nonfinite: bool = False,
) -> FrozenDataMapping:
    """递归冻结数据映射（在 JSON 基础上额外允许只读 float64 数组）。

    数组在冻结时复制并设置写保护，外部对原数组的修改不影响快照；
    只接受 float64 dtype，其他 dtype/object 数组一律拒绝。

    Args:
        value: 待冻结的字符串键映射。
        name: 错误信息中的字段名（带嵌套路径）。

    Returns:
        递归不可变的 :class:`FrozenDict`，数组为复制后的只读 float64 快照。

    Raises:
        TypeError: 顶层不是 Mapping、键非字符串、非法 dtype，或含任意对象。
        ValueError: 数值非有限（NaN/Inf）。
    """
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{name} 必须是字符串键映射（Mapping），实际 {type(value).__name__}"
        )
    return _freeze_mapping(
        value,
        name=name,
        allow_arrays=True,
        allow_nonfinite=allow_nonfinite,
    )


def _require_non_empty_str(value: object, *, name: str) -> str:
    """校验非空字符串字段。"""
    if not isinstance(value, str):
        raise TypeError(f"{name} 必须是字符串，实际 {type(value).__name__}")
    if not value:
        raise ValueError(f"{name} 不得为空字符串")
    return value


def _require_int(value: object, *, name: str, minimum: int | None = None) -> int:
    """校验整数字段（bool 不算整数），可选下界。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} 必须是整数（bool 不算），实际 {type(value).__name__}")
    out = int(value)
    if minimum is not None and out < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，实际 {out}")
    return out


def _collect_term_definitions(
    local_cost: object, collected: dict[str, FrozenJsonMapping]
) -> None:
    """递归收集局部代价项公开声明的有效定义（内部实现）。

    组合项（如 ``CompositeCost``）若同时公开 ``running_terms``/``terminal_terms``
    且顺序与 ``describe()`` 一一对应，则优先读取项对象自身的
    ``effective_definition``；顺序不一致时不猜测对应关系，只采用描述符自身
    声明。Tube 包装通过公开 ``base_cost`` 递归收集基础项定义。
    """
    if local_cost is None:
        return
    describe = getattr(local_cost, "describe", None)
    descriptors: list[TermDescriptor] = []
    if callable(describe):
        described = describe()
        if isinstance(described, (list, tuple)):
            descriptors = [
                descriptor
                for descriptor in described
                if isinstance(descriptor, TermDescriptor)
            ]
    running = getattr(local_cost, "running_terms", None)
    terminal = getattr(local_cost, "terminal_terms", None)
    terms: list[object] = []
    if isinstance(running, (list, tuple)) and isinstance(terminal, (list, tuple)):
        candidate_terms: list[object] = [*running, *terminal]
        if len(candidate_terms) == len(descriptors):
            terms = candidate_terms
    for index, descriptor in enumerate(descriptors):
        definition: object | None = None
        if terms:
            definition = getattr(terms[index], "effective_definition", None)
        if definition is None:
            definition = descriptor.effective_definition
        if definition is None:
            continue
        if isinstance(definition, FrozenDict):
            collected[descriptor.id] = definition
            continue
        if isinstance(definition, Mapping):
            collected[descriptor.id] = freeze_json_mapping(
                definition, name=f"effective_definition[{descriptor.id}]"
            )
            continue
        raise TypeError(
            f"{type(local_cost).__name__} 的项 {descriptor.id} 声明的 "
            "effective_definition 必须是 Mapping 或 None，"
            f"实际 {type(definition).__name__}"
        )
    base_cost = getattr(local_cost, "base_cost", None)
    if base_cost is not None and base_cost is not local_cost:
        _collect_term_definitions(base_cost, collected)


def declared_term_definitions(local_cost: object) -> dict[str, FrozenJsonMapping]:
    """收集局部代价各类项公开声明的“实际生效定义”（按项 id 索引）。

    报告（``reporting``）与实例身份（``factory`` 的 describe_effective）
    统一经此入口消费，避免两处各自猜测私有属性。项必须通过公开
    ``effective_definition``（项对象属性或 ``TermDescriptor`` 字段）声明
    自身实际生效的数学定义；未声明时不出现在返回映射中，由调用方如实
    记录 ``None``/unknown。

    Args:
        local_cost: 局部代价（``LocalCost`` 协议对象；可为 Tube 包装，
            通过公开 ``base_cost`` 递归）。

    Returns:
        项 id → 递归冻结的有效定义映射（``FrozenJsonMapping``）。

    Raises:
        TypeError: 项声明的 effective_definition 不是映射。
    """
    collected: dict[str, FrozenJsonMapping] = {}
    _collect_term_definitions(local_cost, collected)
    return collected


@dataclass(frozen=True, slots=True)
class ObjectiveSpec:
    """可序列化的目标选择外壳（不含目标专属字段）。

    Attributes:
        id: 目标 ID（内置解析只允许 ``tennis_hit``/``tennis_joint_reference``；
            自定义目标由研究入口显式注入工厂，不进入内置白名单）。
        params: 目标参数（递归冻结 JSON 映射；目标专属校验在
            :func:`src.ilqt.objectives.factory.normalize_objective_spec` 分派）。
        spec_version: 外壳版本（当前只支持 1）。
    """

    id: str
    params: FrozenJsonMapping
    spec_version: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "id", _require_non_empty_str(self.id, name="ObjectiveSpec.id")
        )
        object.__setattr__(
            self,
            "spec_version",
            _require_int(
                self.spec_version, name="ObjectiveSpec.spec_version", minimum=1
            ),
        )
        if not isinstance(self.params, Mapping):
            raise TypeError(
                "ObjectiveSpec.params 必须是字符串键映射，"
                f"实际 {type(self.params).__name__}"
            )
        object.__setattr__(
            self,
            "params",
            freeze_json_mapping(self.params, name="ObjectiveSpec.params"),
        )


@dataclass(frozen=True, slots=True)
class ObjectiveInputSnapshot:
    """单个声明输入文件的一次读取快照（字节 + 哈希 + 解析值）。

    同一回合内只读取一次；``data`` 是解析后的冻结数据（不含路径），
    ``raw_bytes`` 保留原始字节用于复核，``sha256`` 必须与字节内容一致。

    Attributes:
        role: 输入角色（如 ``joint_reference``；同一 Inputs 内唯一）。
        source_path: 来源路径（只用于定位/报告来源，不参与数学身份）。
        sha256: ``raw_bytes`` 的 SHA256 小写十六进制（64 字符）。
        raw_bytes: 一次读取的原始字节（复核用）。
        data: 解析后的冻结数据映射（可含只读 float64 数组）。
    """

    role: str
    source_path: Path
    sha256: str
    raw_bytes: bytes
    data: FrozenDataMapping

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "role", _require_non_empty_str(self.role, name="ObjectiveInputSnapshot.role")
        )
        if isinstance(self.source_path, bytes):
            raise TypeError("ObjectiveInputSnapshot.source_path 不得为 bytes")
        try:
            path = Path(self.source_path)
        except TypeError as exc:
            raise TypeError(
                "ObjectiveInputSnapshot.source_path 必须是 pathlib.Path（或路径字符串），"
                f"实际 {type(self.source_path).__name__}"
            ) from exc
        if not str(path):
            raise ValueError("ObjectiveInputSnapshot.source_path 不得为空")
        object.__setattr__(self, "source_path", path)
        if not isinstance(self.raw_bytes, (bytes, bytearray)):
            raise TypeError(
                "ObjectiveInputSnapshot.raw_bytes 必须是 bytes，"
                f"实际 {type(self.raw_bytes).__name__}"
            )
        raw = bytes(self.raw_bytes)
        object.__setattr__(self, "raw_bytes", raw)
        if not isinstance(self.sha256, str):
            raise TypeError(
                "ObjectiveInputSnapshot.sha256 必须是字符串，"
                f"实际 {type(self.sha256).__name__}"
            )
        digest = hashlib.sha256(raw).hexdigest()
        if self.sha256 != digest:
            raise ValueError(
                "ObjectiveInputSnapshot.sha256 与 raw_bytes 内容不一致："
                f"声明 {self.sha256!r}，实际 {digest!r}（快照可能被篡改或构造错误）"
            )
        if not isinstance(self.data, Mapping):
            raise TypeError(
                "ObjectiveInputSnapshot.data 必须是字符串键映射，"
                f"实际 {type(self.data).__name__}"
            )
        object.__setattr__(
            self,
            "data",
            freeze_data_mapping(self.data, name="ObjectiveInputSnapshot.data"),
        )


def _describe_json_value(value: object, *, name: str) -> object:
    """把冻结值规范化为 JSON-safe 结构（数组 → shape/dtype/values 字典）。"""
    if isinstance(value, np.ndarray):
        return {
            "shape": [int(v) for v in value.shape],
            "dtype": str(value.dtype),
            "values": value.tolist(),
        }
    if isinstance(value, Mapping):
        return {
            str(key): _describe_json_value(child, name=f"{name}.{key}")
            for key, child in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [
            _describe_json_value(child, name=f"{name}[{index}]")
            for index, child in enumerate(value)
        ]
    if isinstance(value, np.generic):
        scalar = value.item()
        return _describe_json_value(scalar, name=name)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return _finite_float(value, name=name)
    raise TypeError(
        f"{name} 含不可描述的对象类型 {type(value).__name__}："
        "describe 只接受冻结数据（JSON 标量/容器/只读数组）"
    )


@dataclass(frozen=True, slots=True)
class ObjectiveInputs:
    """每回合不可变的目标输入事实（参数 + 公式版本 + 有效 settings + 输入快照）。

    ``describe()`` 是参数身份的唯一事实来源：它只使用冻结后的实际参数、
    有效 settings 与输入内容 SHA256，不含来源路径；因此字典顺序、路径变化
    不影响数学身份，而参数或输入内容变化必然改变 describe 结果。

    Attributes:
        spec: 规范化后的目标规格（目标专属缺省值已显式填充）。
        formula_version: 目标公式版本（由实现写入，非用户开关）。
        settings: 本回合有效 settings（含 ``robot`` 身份）。
        sources: 声明输入快照元组（角色唯一；无输入时为空元组）。
    """

    spec: ObjectiveSpec
    formula_version: str
    settings: FrozenDataMapping
    sources: tuple[ObjectiveInputSnapshot, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.spec, ObjectiveSpec):
            raise TypeError(
                "ObjectiveInputs.spec 必须是 ObjectiveSpec，"
                f"实际 {type(self.spec).__name__}"
            )
        object.__setattr__(
            self,
            "formula_version",
            _require_non_empty_str(
                self.formula_version, name="ObjectiveInputs.formula_version"
            ),
        )
        if not isinstance(self.settings, Mapping):
            raise TypeError(
                "ObjectiveInputs.settings 必须是字符串键映射，"
                f"实际 {type(self.settings).__name__}"
            )
        object.__setattr__(
            self,
            "settings",
            freeze_data_mapping(self.settings, name="ObjectiveInputs.settings"),
        )
        raw_sources = self.sources
        if isinstance(raw_sources, (str, bytes)) or not isinstance(
            raw_sources, Sequence
        ):
            raise TypeError(
                "ObjectiveInputs.sources 必须是 ObjectiveInputSnapshot 序列，"
                f"实际 {type(raw_sources).__name__}"
            )
        sources = tuple(raw_sources)
        roles: set[str] = set()
        for snapshot in sources:
            if not isinstance(snapshot, ObjectiveInputSnapshot):
                raise TypeError(
                    "ObjectiveInputs.sources 元素必须是 ObjectiveInputSnapshot，"
                    f"实际 {type(snapshot).__name__}"
                )
            if snapshot.role in roles:
                raise ValueError(
                    f"ObjectiveInputs.sources 角色重复：{snapshot.role!r} 出现多次"
                )
            roles.add(snapshot.role)
        object.__setattr__(self, "sources", sources)

    def describe(self) -> FrozenJsonMapping:
        """生成参数/输入身份的唯一规范化描述（JSON-safe 冻结映射）。

        结构固定为 ``id/spec_version/params/formula_version/settings/sources``：

        - ``params`` 中由 ``settings["input_bindings"]`` 绑定的参数替换为
          ``{"role": 角色, "sha256": 对应输入内容哈希}``（不含路径）；
        - ``settings`` 去掉保留键 ``input_bindings`` 后递归描述（数组规范化为
          ``{"shape","dtype","values"}``）；
        - ``sources`` 只含 ``role`` 与 ``sha256``，按角色排序（不含路径）。

        Returns:
            冻结 JSON 映射；相同输入事实的重复调用逐位相等。

        Raises:
            TypeError: settings 中的保留键或绑定结构非法。
            ValueError: 绑定引用了不存在的参数或输入角色。
        """
        bindings = self.settings.get("input_bindings", FrozenDict())
        if not isinstance(bindings, Mapping):
            raise TypeError(
                "ObjectiveInputs.settings['input_bindings'] 必须是参数名→角色名的映射，"
                f"实际 {type(bindings).__name__}"
            )
        sources_by_role = {snapshot.role: snapshot for snapshot in self.sources}
        params: dict[str, object] = dict(self.spec.params)
        for param_name, role in bindings.items():
            if not isinstance(param_name, str) or not isinstance(role, str):
                raise TypeError(
                    "ObjectiveInputs.settings['input_bindings'] 的键/值必须是字符串，"
                    f"实际 {param_name!r}->{role!r}"
                )
            if param_name not in params:
                raise ValueError(
                    f"输入绑定引用了不存在的参数：params 缺少 {param_name!r}"
                )
            snapshot = sources_by_role.get(role)
            if snapshot is None:
                raise ValueError(
                    f"输入绑定引用了不存在的角色：sources 缺少 role={role!r}"
                )
            params[param_name] = {"role": role, "sha256": snapshot.sha256}
        settings_section = {
            key: value
            for key, value in self.settings.items()
            if key != "input_bindings"
        }
        described = {
            "id": self.spec.id,
            "spec_version": self.spec.spec_version,
            "params": _describe_json_value(params, name="params"),
            "formula_version": self.formula_version,
            "settings": _describe_json_value(
                settings_section, name="settings"
            ),
            "sources": [
                {"role": snapshot.role, "sha256": snapshot.sha256}
                for snapshot in sorted(self.sources, key=lambda item: item.role)
            ],
        }
        return freeze_json_mapping(described, name="ObjectiveInputs.describe()")


def _seal_arrays(obj: object, *, seen: set[int]) -> None:
    """递归把拷贝对象中的 ndarray 设置为写保护（deepcopy 后的冻结处理）。"""
    if isinstance(obj, np.ndarray):
        if obj.flags.writeable:
            obj.setflags(write=False)
        return
    if obj is None or isinstance(obj, (bool, int, float, str, bytes)):
        return
    obj_id = id(obj)
    if obj_id in seen:
        return
    seen.add(obj_id)
    if is_dataclass(obj) and not isinstance(obj, type):
        for spec_field in fields(obj):
            _seal_arrays(getattr(obj, spec_field.name), seen=seen)
        return
    if isinstance(obj, Mapping):
        for child in obj.values():
            _seal_arrays(child, seen=seen)
        return
    if isinstance(obj, (tuple, list)):
        for child in obj:
            _seal_arrays(child, seen=seen)
        return
    if hasattr(obj, "__dict__"):
        for child in vars(obj).values():
            _seal_arrays(child, seen=seen)


def _freeze_tube(tube: object | None) -> object | None:
    """深拷贝候选化击球管道并冻结其中数组（不保存控制器/环境引用）。"""
    if tube is None:
        return None
    copied = copy.deepcopy(tube)
    _seal_arrays(copied, seen=set())
    return copied


@dataclass(frozen=True, slots=True)
class ObjectiveBuildContext:
    """单次目标构建的只读动态快照（每次 ``__call__`` 独占一份）。

    字段全部必填（无缺省值），避免装配链静默丢字段；数组在构造时复制并
    写保护，``tube`` 深拷贝并冻结数组。settings 不在本快照中——它属于
    :class:`ObjectiveInputs`（每回合冻结一次），本快照只承载每请求变化的量。

    Attributes:
        request_step: 请求对应的回合绝对控制步（线性化起点）。
        dt: 控制步长（秒）。
        horizon: 本请求规划窗口步数 N。
        horizon_full: 本请求完整击球窗口步数（>= horizon）。
        nq: 关节维数。
        nx: 状态维数（通常 2*nq）。
        nu: 控制维数。
        joint_names: 关节顺序（长度必须等于 nq）。
        actuator_mode: ``"torque"`` 或 ``"position"``。
        k_hit: 击球剩余步数（用于运动权重阶段选择）。
        x_current: 当前状态快照，形状 (nx,)。
        p_hit: 终端击球位置目标，形状 (3,)（对应生产 p_terminal，含随挥偏移）。
        p_schedule: 终端权重调度的未偏移击球目标，形状 (3,)（对应生产
            ``p_hit_new``：含空间扰动/候选重选，不含随挥偏移）；阶段权重按
            ``||FK(x_current) - p_schedule||`` 计算。keyword-only 必填。
        v_hit: 终端击球速度目标，形状 (3,)（对应生产 v_terminal）。
        n_des: 终端期望法向量，形状 (3,)。
        tube: 候选化击球管道（无 Tube 时为 None；深拷贝并冻结数组）。
        ablation_mode: Tube 消融模式（合法性由装配层校验）。
        limits: 本回合规划限位快照（如 max_tcp_speed/qdot_max）。
    """

    request_step: int
    dt: float
    horizon: int
    horizon_full: int
    nq: int
    nx: int
    nu: int
    joint_names: tuple[str, ...]
    actuator_mode: str
    k_hit: int
    x_current: F64
    p_hit: F64
    p_schedule: F64 = field(kw_only=True)
    v_hit: F64
    n_des: F64
    tube: HittingTube | None
    ablation_mode: str
    limits: FrozenDataMapping

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "request_step",
            _require_int(self.request_step, name="ObjectiveBuildContext.request_step", minimum=0),
        )
        if isinstance(self.dt, bool) or not isinstance(
            self.dt, (int, float, np.integer, np.floating)
        ):
            raise TypeError(
                "ObjectiveBuildContext.dt 必须是有限数值，"
                f"实际 {type(self.dt).__name__}"
            )
        dt = _finite_float(float(self.dt), name="ObjectiveBuildContext.dt")
        if dt <= 0.0:
            raise ValueError(f"ObjectiveBuildContext.dt 必须 > 0，实际 {dt!r}")
        object.__setattr__(self, "dt", dt)
        horizon = _require_int(
            self.horizon, name="ObjectiveBuildContext.horizon", minimum=1
        )
        horizon_full = _require_int(
            self.horizon_full, name="ObjectiveBuildContext.horizon_full", minimum=1
        )
        if horizon > horizon_full:
            raise ValueError(
                "ObjectiveBuildContext.horizon 不得大于 horizon_full："
                f"horizon={horizon}, horizon_full={horizon_full}"
            )
        object.__setattr__(self, "horizon", horizon)
        object.__setattr__(self, "horizon_full", horizon_full)
        nq = _require_int(self.nq, name="ObjectiveBuildContext.nq", minimum=1)
        nx = _require_int(self.nx, name="ObjectiveBuildContext.nx", minimum=1)
        nu = _require_int(self.nu, name="ObjectiveBuildContext.nu", minimum=1)
        object.__setattr__(self, "nq", nq)
        object.__setattr__(self, "nx", nx)
        object.__setattr__(self, "nu", nu)
        raw_names = self.joint_names
        if isinstance(raw_names, str) or not isinstance(raw_names, Sequence):
            raise TypeError(
                "ObjectiveBuildContext.joint_names 必须是字符串序列，"
                f"实际 {type(raw_names).__name__}"
            )
        names = tuple(
            _require_non_empty_str(name, name=f"ObjectiveBuildContext.joint_names[{i}]")
            for i, name in enumerate(raw_names)
        )
        if len(names) != nq:
            raise ValueError(
                "ObjectiveBuildContext.joint_names 长度必须等于 nq："
                f"实际 {len(names)} 个名字，nq={nq}"
            )
        if len(set(names)) != len(names):
            raise ValueError(
                f"ObjectiveBuildContext.joint_names 不得重复：{names}"
            )
        object.__setattr__(self, "joint_names", names)
        mode = _require_non_empty_str(
            self.actuator_mode, name="ObjectiveBuildContext.actuator_mode"
        )
        if mode not in ("torque", "position"):
            raise ValueError(
                "ObjectiveBuildContext.actuator_mode 只支持 'torque'/'position'，"
                f"实际 {mode!r}"
            )
        object.__setattr__(self, "actuator_mode", mode)
        object.__setattr__(
            self,
            "k_hit",
            _require_int(self.k_hit, name="ObjectiveBuildContext.k_hit", minimum=0),
        )
        x_current = as_float64(self.x_current, name="ObjectiveBuildContext.x_current")
        require_shape(
            x_current, (nx,), name="ObjectiveBuildContext.x_current"
        )
        object.__setattr__(self, "x_current", copy_frozen(x_current))
        for field_name in ("p_hit", "p_schedule", "v_hit", "n_des"):
            vector = as_float64(
                getattr(self, field_name),
                name=f"ObjectiveBuildContext.{field_name}",
            )
            require_shape(
                vector, (3,), name=f"ObjectiveBuildContext.{field_name}"
            )
            object.__setattr__(self, field_name, copy_frozen(vector))
        object.__setattr__(self, "tube", _freeze_tube(self.tube))
        object.__setattr__(
            self,
            "ablation_mode",
            _require_non_empty_str(
                self.ablation_mode, name="ObjectiveBuildContext.ablation_mode"
            ),
        )
        if not isinstance(self.limits, Mapping):
            raise TypeError(
                "ObjectiveBuildContext.limits 必须是字符串键映射，"
                f"实际 {type(self.limits).__name__}"
            )
        object.__setattr__(
            self,
            "limits",
            freeze_data_mapping(
                self.limits,
                name="ObjectiveBuildContext.limits",
                # 限位语义允许 inf = 无上限（例如显式 max_tcp=0 清除 TCP 限速）；
                # 该映射只进入目标构建 context，不进入报告 JSON。
                allow_nonfinite=True,
            ),
        )


@runtime_checkable
class ObjectiveFactory(Protocol):
    """目标工厂协议：``prepare`` 每回合一次，``__call__`` 每次规划构建一份目标。

    生命周期约束（objective-refactor-plan.md Task6）：

    - ``prepare`` 在创建 controller/episode 时调用一次：校验/规范化参数、
      读取声明输入文件一次并冻结为 :class:`ObjectiveInputs`；不加载模型、
      不持有活动环境；
    - ``__call__`` 在每次规划时调用：只使用 Inputs + 本请求
      :class:`ObjectiveBuildContext` + 线程独占 env 构建一个新的
      :class:`PlanningObjective`；不重复 prepare、不缓存回合状态；
    - 工厂对象本身无回合可变状态，两个并发构建实例不得共享可写缓冲。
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
        """每回合一次：校验目标规格、冻结有效 settings 并读取声明输入。"""
        ...

    def __call__(
        self,
        inputs: ObjectiveInputs,
        context: ObjectiveBuildContext,
        env: RobotEnv,
    ) -> PlanningObjective:
        """每次规划一次：用本回合 Inputs 与本请求 context 构建目标实例。"""
        ...
