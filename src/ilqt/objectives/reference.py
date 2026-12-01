"""第二目标（``tennis_joint_reference``）的关节参考输入快照与参考项。

本模块只负责“参考轨迹”这一层，不负责配置解析、工厂装配与产物写盘：

- :func:`load_joint_reference`：对参考 YAML **只读取一次字节**，对加载时字节
  计算 sha256，再解析为 :class:`~src.ilqt.objectives.types.ObjectiveInputSnapshot`；
  后续回合内不再读盘。参考轨迹按**回合绝对控制步**定义，``q_ref`` 第 0 行
  对应回合绝对控制步 0。
- :class:`JointReference`：由快照构造的纯内存视图（不再次解析/YAML/读盘），
  :meth:`JointReference.window` 只做原始行切片 ``[start_step, start_step+horizon]``，
  返回只读 ``(N+1, NQ)``；不插值、不补帧，``dt`` 或关节名顺序不符、覆盖不足
  一律报错。
- :class:`JointReferenceRunningTerm` / :class:`JointReferenceTerminalTerm`：
  实现项级 ``RunningTerm``/``TerminalTerm`` 协议（``needs_fk=False``），分别为
  ``0.5*Qr*Σ_{k=0..N-1}||q_k-q_ref,k||²`` 与 ``0.5*Qf*||q_N-q_ref,N||²``，
  导数手算解析式（``l_x=Q*(q-q_ref)``、``l_xx=Q``）。

参考项作为 ``CompositeCost`` 的额外终端项时必须与击球终端显式区分：调用方
通过 ``CompositeCost(..., hit_term=击球项)`` 装配，参考项出现在
``extra_terminal_terms`` 中，softmin 分支（``TubeHittingCostWrapper``）会把它
逐项累加而不是吞掉。本模块自身不 import ``cost``/``tube_cost`` 的运行期对象
（导数容器在方法内延迟导入），避免 ``objectives`` 与 ``cost`` 的导入环。
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import yaml  # type: ignore[import-untyped]  # PyYAML 无类型存根

from src.ilqt.objectives.types import (
    F64,
    FrozenJsonMapping,
    ObjectiveInputSnapshot,
    freeze_data_mapping,
    freeze_json_mapping,
)

if TYPE_CHECKING:
    from src.ilqt.cost import RunningDerivatives, TerminalDerivatives

__all__ = [
    "JOINT_REFERENCE_ROLE",
    "JOINT_REFERENCE_SCHEMA_VERSION",
    "JointReference",
    "JointReferenceRunningTerm",
    "JointReferenceTerminalTerm",
    "load_joint_reference",
    "load_joint_reference_from_bytes",
]

_LOGGER = logging.getLogger(__name__)

#: 参考输入在 ``ObjectiveInputs.sources`` 与产物快照中的输入角色名。
JOINT_REFERENCE_ROLE: str = "joint_reference"

#: 参考 YAML 的 ``schema_version``（当前只接受 1）。
JOINT_REFERENCE_SCHEMA_VERSION: int = 1

_REQUIRED_KEYS: frozenset[str] = frozenset(
    {"schema_version", "dt", "joint_names", "q_ref"}
)

#: ``dt`` 匹配容差：只吸收浮点表示噪声（如 0.02 与 0.020000000000000004），
#: 不做近似换算/插值；任何真实不同的 dt 都必须报错。
_DT_ABS_TOLERANCE: float = 1e-12


# ---------------------------------------------------------------------------
# 校验工具（纯函数，加载与内存视图共用）
# ---------------------------------------------------------------------------


def _frozen_copy(array: np.ndarray) -> F64:
    """返回 C 连续、写保护的 float64 拷贝（修改不影响快照）。"""
    frozen = np.array(array, dtype=np.float64, order="C", copy=True)
    frozen.setflags(write=False)
    return frozen


def _require_int(value: Any, *, name: str, minimum: int) -> int:
    """校验整数参数（显式拒绝 bool/浮点）。"""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} 必须是整数，实际为 {type(value).__name__}")
    result = int(value)
    if result < minimum:
        raise ValueError(f"{name} 必须 >= {minimum}，实际为 {result}")
    return result


def _require_dt(value: Any, *, name: str = "dt") -> float:
    """校验有限正浮点 dt（显式拒绝 bool/字符串/NaN/inf）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} 必须是浮点数，实际为 {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} 必须是有限正数，实际为 {value!r}")
    return result


def _require_joint_names(value: Any, *, name: str = "joint_names") -> tuple[str, ...]:
    """校验关节名序列：非空、元素为非空字符串、无重复（顺序即语义）。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"{name} 必须是字符串序列，实际为 {type(value).__name__}")
    names = tuple(str(item) for item in value)
    if not names:
        raise ValueError(f"{name} 不能为空")
    for item in names:
        if not item or item != item.strip():
            raise ValueError(f"{name} 含非法关节名：{item!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"{name} 含重复关节名：{names!r}")
    return names


def _require_q_ref_rows(value: Any, *, name: str, nq: int) -> F64:
    """校验 q_ref：二维、每行长度 = 关节数、元素为有限实数（拒绝 bool/字符串）。"""
    if not isinstance(value, list):
        raise TypeError(f"{name} 必须是二维行列表，实际为 {type(value).__name__}")
    if not value:
        raise ValueError(f"{name} 至少包含一行（回合绝对控制步 0）")
    rows: list[list[float]] = []
    for row_index, row in enumerate(value):
        if not isinstance(row, list):
            raise TypeError(
                f"{name} 必须是二维行列表：第 {row_index} 行实际为 "
                f"{type(row).__name__}"
            )
        if len(row) != nq:
            raise ValueError(
                f"{name} 列宽与 joint_names 不匹配：第 {row_index} 行有 "
                f"{len(row)} 列，joint_names 有 {nq} 个"
            )
        parsed_row: list[float] = []
        for column_index, item in enumerate(row):
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                raise TypeError(
                    f"{name}[{row_index}][{column_index}] 必须是实数，"
                    f"实际为 {type(item).__name__}"
                )
            parsed_row.append(float(item))
        rows.append(parsed_row)
    array = np.asarray(rows, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含 NaN/Inf；参考轨迹必须是有限值")
    return array


def _require_window_array(value: Any, *, name: str) -> F64:
    """校验已切片窗口 ``(N+1, NQ)``（N>=1）并返回写保护拷贝。"""
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须可转换为 float64 二维数组：{exc}") from exc
    if array.ndim != 2:
        raise ValueError(f"{name} 必须是二维 (N+1, NQ) 数组，实际 ndim={array.ndim}")
    if array.shape[0] < 2:
        raise ValueError(f"{name} 至少需要 2 行（horizon >= 1），实际 {array.shape[0]}")
    if array.shape[1] < 1:
        raise ValueError(f"{name} 的 NQ 必须 >= 1，实际 {array.shape[1]}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含 NaN/Inf")
    return _frozen_copy(array)


def _sha256_window(array: np.ndarray) -> str:
    """对参考窗口内容计算确定性 sha256（构造期一次计算，不读文件）。

    Args:
        array: 参考窗口 ``(N+1, NQ)``（或其中一行）的 float64 数组。

    Returns:
        小写十六进制 sha256；对内容相同的数组恒定，与来源路径/加载方式无关。
    """
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _parse_reference_document(
    raw_bytes: bytes,
    *,
    source_path: Path | None,
) -> tuple[dict[str, Any], str]:
    """解析参考字节为中性 data 字典，返回 ``(data, sha256)``。

    只解析一次；``data`` 中的 ``q_ref`` 是写保护 float64 数组。哈希对
    **加载时的原始字节**计算，因此同内容不同路径的重定位语义哈希不变。

    Args:
        raw_bytes: 参考 YAML 的原始字节（调用方只读一次）。
        source_path: 来源路径（仅用于错误信息/快照来源节，不参与解析）。

    Returns:
        ``(data, sha256)``；``data`` 含 schema_version/dt/joint_names/q_ref。

    Raises:
        ValueError: 字节非 UTF-8 / YAML 非法 / 结构或数值违反合同。
    """
    if not isinstance(raw_bytes, bytes):
        raise TypeError(f"raw_bytes 必须是 bytes，实际为 {type(raw_bytes).__name__}")
    if not raw_bytes:
        raise ValueError("参考输入为空文件")
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"参考输入不是 UTF-8 文本：{exc}") from exc
    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"参考输入 YAML 解析失败：{exc}") from exc
    if not isinstance(parsed, Mapping):
        raise TypeError(
            "参考输入根节点必须是映射（mapping），实际为 "
            f"{type(parsed).__name__}"
        )
    keys = set(parsed.keys())
    unknown = keys - _REQUIRED_KEYS
    if unknown:
        raise ValueError(f"参考输入含未知键：{sorted(str(key) for key in unknown)}")
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"参考输入缺少必需键：{sorted(missing)}")

    schema_version = parsed["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise TypeError(
            f"schema_version 必须是整数，实际为 {type(schema_version).__name__}"
        )
    if schema_version != JOINT_REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            "参考输入 schema_version 不受支持："
            f"{schema_version!r}（只接受 {JOINT_REFERENCE_SCHEMA_VERSION}）"
        )

    dt = _require_dt(parsed["dt"])
    joint_names = _require_joint_names(parsed["joint_names"])
    q_ref = _require_q_ref_rows(parsed["q_ref"], name="q_ref", nq=len(joint_names))
    data: dict[str, Any] = {
        "schema_version": JOINT_REFERENCE_SCHEMA_VERSION,
        "dt": dt,
        "joint_names": joint_names,
        "q_ref": _frozen_copy(q_ref),
    }
    _LOGGER.debug(
        "关节参考输入解析完成：source=%s rows=%d nq=%d dt=%s sha256=%s",
        source_path,
        q_ref.shape[0],
        q_ref.shape[1],
        dt,
        sha256,
    )
    return data, sha256


#: 从产物快照（无源文件路径）重建时的来源占位路径；只用于来源诊断，
#: 不参与数学身份，也不做任何 IO。
_ARTIFACT_SNAPSHOT_SOURCE: Path = Path("<artifact-snapshot-joint-reference>")


def _snapshot_from_reference_bytes(
    raw_bytes: bytes,
    *,
    source_path: Path | None,
) -> ObjectiveInputSnapshot:
    """由参考字节构造输入快照（加载入口与产物重建入口共用）。"""
    resolved_source = (
        Path(source_path) if source_path is not None else _ARTIFACT_SNAPSHOT_SOURCE
    )
    data, sha256 = _parse_reference_document(
        raw_bytes, source_path=resolved_source
    )
    return ObjectiveInputSnapshot(
        role=JOINT_REFERENCE_ROLE,
        source_path=resolved_source,
        sha256=sha256,
        raw_bytes=raw_bytes,
        data=freeze_data_mapping(data),
    )


# ---------------------------------------------------------------------------
# 公开加载入口
# ---------------------------------------------------------------------------


def load_joint_reference(path: Path) -> ObjectiveInputSnapshot:
    """加载关节参考 YAML，返回带加载时字节/哈希的输入快照。

    本函数是**唯一**允许读取参考源文件的位置：只调用一次 ``read_bytes()``，
    先对字节计算 sha256，再解析；不插值、不补帧、不读第二次。解析失败直接
    抛错（调用方不得降级为普通击球目标）。快照的 ``raw_bytes``/``sha256`` 是
    写盘侧“中性数据”的唯一权威来源，产物层不得再回读当前路径。

    Args:
        path: 参考 YAML 路径。

    Returns:
        ``ObjectiveInputSnapshot``：role=``joint_reference``、加载时 raw_bytes、
        字节 sha256 与解析后的 data。

    Raises:
        FileNotFoundError: 源文件不存在。
        ValueError: 文件内容违反参考输入合同。
    """
    source_path = Path(path)
    raw_bytes = source_path.read_bytes()  # 唯一一次读盘
    return _snapshot_from_reference_bytes(raw_bytes, source_path=source_path)


def load_joint_reference_from_bytes(
    raw_bytes: bytes,
    *,
    source_path: Path | None = None,
) -> ObjectiveInputSnapshot:
    """由产物快照中的原始字节重建关节参考输入快照。

    供回放/产物侧在**源文件已删除**时从快照 ``raw_bytes`` 重建目标使用；
    不读盘。``source_path`` 只用于来源诊断（可为 None，表示来源是产物快照）。

    Args:
        raw_bytes: 加载时保存的参考 YAML 原始字节。
        source_path: 可选来源路径（仅诊断，不参与解析/哈希）。

    Returns:
        与 :func:`load_joint_reference` 同构的输入快照。
    """
    return _snapshot_from_reference_bytes(
        raw_bytes, source_path=Path(source_path) if source_path is not None else None
    )


# ---------------------------------------------------------------------------
# 纯内存参考视图
# ---------------------------------------------------------------------------


class JointReference:
    """关节参考的纯内存视图（不拥有第二份权威内容）。

    ``snapshot`` 携带加载时的原始字节与 sha256，是唯一权威来源；本视图只
    持有其解析值的只读切片。构造后不再读盘、不再 YAML 解析。
    """

    __slots__ = ("_dt", "_joint_names", "_q_ref", "_snapshot")

    def __init__(
        self,
        snapshot: ObjectiveInputSnapshot,
        *,
        dt: float,
        joint_names: tuple[str, ...],
        q_ref: F64,
    ) -> None:
        """内部构造入口；生产代码请用 :meth:`from_snapshot`。

        受信快照的 ``data["q_ref"]`` 已是只读 float64 C 连续数组（快照构造
        时已校验有限性/哈希），此处直接共享该只读数组、不再复制；只有调用方
        传入可写/非标准布局数组时才校验有限性并复制为写保护快照。
        """
        self._snapshot = snapshot
        self._dt = _require_dt(dt)
        self._joint_names = _require_joint_names(joint_names)
        array = np.asarray(q_ref, dtype=np.float64)
        if array.ndim != 2:
            raise ValueError(f"q_ref 必须是二维数组，实际 ndim={array.ndim}")
        if array.shape[1] != len(self._joint_names):
            raise ValueError(
                "q_ref 列宽与 joint_names 不匹配："
                f"{array.shape[1]} != {len(self._joint_names)}"
            )
        if array.dtype != np.float64 or not array.flags.c_contiguous or array.flags.writeable:
            if not np.all(np.isfinite(array)):
                raise ValueError("q_ref 含 NaN/Inf")
            array = _frozen_copy(array)
        self._q_ref = array

    @classmethod
    def from_snapshot(cls, snapshot: ObjectiveInputSnapshot) -> JointReference:
        """由输入快照构造纯内存参考视图（不读盘、不再次 YAML 解析）。

        只做内存内的字段校验与写保护拷贝；``source_path`` 不再被访问，因此
        同一回合内删改源文件不影响本视图。

        Args:
            snapshot: :func:`load_joint_reference` 返回的输入快照。

        Returns:
            只读参考视图。

        Raises:
            TypeError: ``snapshot`` 不是 ``ObjectiveInputSnapshot`` 或 data 非法。
            ValueError: role/哈希/字段违反合同。
        """
        if not isinstance(snapshot, ObjectiveInputSnapshot):
            raise TypeError(
                "from_snapshot 只接受 ObjectiveInputSnapshot，实际为 "
                f"{type(snapshot).__name__}"
            )
        if str(snapshot.role) != JOINT_REFERENCE_ROLE:
            raise ValueError(
                "输入角色不是关节参考："
                f"{snapshot.role!r}（期望 {JOINT_REFERENCE_ROLE!r}）"
            )
        # 快照在构造时已一次性校验 sha256 与 data 有限性（ObjectiveInputSnapshot
        # 的 __post_init__）；本视图每次请求只做字段复核并共享只读 q_ref，
        # 不重复哈希/全量扫描/复制，避免重规划期重复全量拷贝（A-P6）。
        data = snapshot.data
        if not isinstance(data, Mapping):
            raise TypeError(
                f"输入快照 data 必须是映射，实际为 {type(data).__name__}"
            )
        missing = _REQUIRED_KEYS - set(data.keys())
        if missing:
            raise ValueError(f"输入快照 data 缺少键：{sorted(missing)}")
        schema_version = data["schema_version"]
        if schema_version != JOINT_REFERENCE_SCHEMA_VERSION:
            raise ValueError(
                f"输入快照 schema_version 不受支持：{schema_version!r}"
            )
        dt = _require_dt(data["dt"])
        joint_names = _require_joint_names(data["joint_names"])
        q_ref = np.asarray(data["q_ref"], dtype=np.float64)
        return cls(snapshot=snapshot, dt=dt, joint_names=joint_names, q_ref=q_ref)

    # ── 只读访问 ──

    @property
    def snapshot(self) -> ObjectiveInputSnapshot:
        """加载时的输入快照（字节/sha256 权威来源）。"""
        return self._snapshot

    @property
    def dt(self) -> float:
        """参考轨迹采样周期（秒），必须与请求窗口的 dt 一致。"""
        return self._dt

    @property
    def joint_names(self) -> tuple[str, ...]:
        """关节名顺序（与状态向量 ``x[:NQ]`` 的列顺序一致）。"""
        return self._joint_names

    @property
    def q_ref(self) -> F64:
        """完整参考轨迹 ``(总帧数, NQ)``（只读；第 0 行=回合绝对控制步 0）。"""
        return self._q_ref

    @property
    def rows(self) -> int:
        """参考轨迹总帧数（有效绝对控制步 0..rows-1）。"""
        return int(self._q_ref.shape[0])

    # ── 窗口切片 ──

    def window(
        self,
        start_step: int,
        horizon: int,
        dt: float,
        joint_names: tuple[str, ...],
    ) -> F64:
        """按回合绝对控制步切片，返回只读 ``(horizon+1, NQ)`` 参考窗口。

        取原始第 ``start_step .. start_step+horizon`` 行（含两端），不做插值
        或补帧；``start_step + horizon >= rows`` 时明确报错。

        Args:
            start_step: 窗口首帧对应的回合绝对控制步（>= 0）。
            horizon: 控制窗口长度 N（>= 1），窗口含 N+1 帧。
            dt: 请求窗口的采样周期；必须与参考输入一致。
            joint_names: 请求窗口的关节名顺序；必须与参考输入完全一致。

        Returns:
            只读 float64 数组 ``(horizon+1, NQ)``。

        Raises:
            TypeError: 参数类型非法。
            ValueError: dt/关节顺序不一致，或参考覆盖不足（缺帧）。
        """
        start = _require_int(start_step, name="start_step", minimum=0)
        steps = _require_int(horizon, name="horizon", minimum=1)
        request_dt = _require_dt(dt, name="dt")
        if not math.isclose(
            request_dt, self._dt, rel_tol=0.0, abs_tol=_DT_ABS_TOLERANCE
        ):
            raise ValueError(
                "参考 dt 与请求 dt 不一致：参考输入 dt="
                f"{self._dt!r}，请求 dt={request_dt!r}；不插值/不换算"
            )
        requested_names = _require_joint_names(joint_names)
        if requested_names != self._joint_names:
            raise ValueError(
                "关节名顺序与参考输入不一致：请求 "
                f"{requested_names!r}，参考 {self._joint_names!r}"
            )
        end = start + steps  # 窗口末帧（含）的行索引
        if end >= self.rows:
            raise ValueError(
                "参考轨迹覆盖不足（缺帧）：窗口需要原始第 "
                f"{start}..{end} 行（共 {steps + 1} 帧），参考只有 {self.rows} 帧；"
                "不插值/不补帧"
            )
        # 只返回只读切片视图（不复制）：底层是快照构造时冻结的只读数组，
        # 切片天然只读；调用方需要可写数据时应自行 copy。
        window = self._q_ref[start : end + 1]
        window.setflags(write=False)
        return window


# ---------------------------------------------------------------------------
# 参考项（项级 RunningTerm / TerminalTerm）
# ---------------------------------------------------------------------------


def _require_weight(value: Any, *, name: str, positive: bool) -> float:
    """校验权重：有限；``positive=True`` 时要求 >0，否则要求 >=0。"""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} 必须是实数，实际为 {type(value).__name__}")
    weight = float(value)
    if not math.isfinite(weight):
        raise ValueError(f"{name} 必须有限，实际为 {value!r}")
    if positive and weight <= 0.0:
        raise ValueError(f"{name} 必须 > 0，实际为 {weight!r}")
    if not positive and weight < 0.0:
        raise ValueError(f"{name} 必须 >= 0，实际为 {weight!r}")
    return weight


def _state_joint_positions(x: Any, *, nq: int, name: str = "x") -> F64:
    """从完整臂状态 ``[q(NQ), qdot(NQ)]`` 取关节位置并做维度/有限性校验。"""
    array = np.asarray(x, dtype=np.float64)
    if array.ndim != 1 or array.size != 2 * nq:
        raise ValueError(
            f"{name} 必须是 (2*NQ,) = ({2 * nq},) 的臂状态，实际形状为 "
            f"{array.shape}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含 NaN/Inf")
    return array[:nq]


class JointReferenceRunningTerm:
    """关节参考运行项（实现项级 ``RunningTerm`` 协议，无需 FK）。

    数学形式（整条窗口）::

        J_run = 0.5 * Qr * Σ_{k=0..N-1} ||q_k - q_ref[start_step+k]||²

    项级接口按单步返回：``running_cost(x,u,k,fk) = 0.5*Qr*||q_k-q_ref_k||²``，
    由 ``CompositeCost``/``PlanningObjective`` 对 ``k`` 求和得到上式。
    导数手算：``l_x[:NQ] = Qr*(q-q_ref_k)``、``l_xx[:NQ,:NQ] = Qr*I``，其余
    状态/控制块为零。
    """

    #: 只跟踪关节位置，不需要正运动学。
    needs_fk: bool = False
    #: 诊断/报告用元数据（``CompositeCost.describe`` 读取）。
    units: str = "rad"
    gradient_method: str = "analytic"
    hessian_method: str = "analytic"
    weight_shape: tuple[int, ...] = ()

    def __init__(self, q_ref_window: Any, weight: float) -> None:
        """构造运行项。

        Args:
            q_ref_window: 只读参考窗口 ``(N+1, NQ)``（来自
                :meth:`JointReference.window`）；行 k 为阶段 k 的参考。
            weight: 运行权重 ``Qr``，必须有限且 > 0。

        Raises:
            ValueError: 窗口形状/数值非法或权重非法。
        """
        self._q_ref = _require_window_array(q_ref_window, name="q_ref_window")
        self._nq = int(self._q_ref.shape[1])
        self._weight = _require_weight(weight, name="Qr(reference_weight)", positive=True)
        self.weight_values: tuple[float, ...] = (self._weight,)
        # 窗口内容摘要：构造期算一次并缓存，报告/实例身份直接复用（不读文件、
        # 不重算回合；窗口写保护保证缓存不会与内容失配）。
        self._window_sha256 = _sha256_window(self._q_ref)

    @property
    def weight(self) -> float:
        """运行权重 ``Qr``。"""
        return self._weight

    @property
    def horizon(self) -> int:
        """窗口控制步数 N。"""
        return int(self._q_ref.shape[0]) - 1

    @property
    def q_ref_window(self) -> F64:
        """只读参考窗口 ``(N+1, NQ)``。"""
        return self._q_ref

    @property
    def effective_definition(self) -> FrozenJsonMapping:
        """实际持有窗口的公开声明（报告/实例身份消费）。

        声明覆盖本项实际持有的 ``(N+1, NQ)`` 参考窗口：运行项在全部 N 个
        阶段使用行 ``0..N-1``；内容摘要 ``window_sha256`` 在构造时对窗口
        数组字节计算一次并缓存，不读文件、不重算回合。
        """
        return freeze_json_mapping(
            {
                "kind": "quadratic_joint_reference",
                "role": "running",
                "formula": "0.5*Qr*sum_{k=0..N-1}||q_k - q_ref_k||^2",
                "window_shape": tuple(int(size) for size in self._q_ref.shape),
                "horizon": self.horizon,
                "stage_row_count": self.horizon,
                "stage_rows": f"0..{self.horizon - 1}",
                "weight": self._weight,
                "weight_application": f"all {self.horizon} running stages",
                "units": self.units,
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
                "window_sha256": self._window_sha256,
                "window_sha256_definition": (
                    "sha256(np.ascontiguousarray(q_ref_window).tobytes())，"
                    "构造时计算一次"
                ),
            },
            name="JointReferenceRunningTerm.effective_definition",
        )

    def _stage_index(self, k: Any) -> int:
        """把阶段索引规范化为窗口内行号 ``0..N-1``。"""
        if k is None:
            raise ValueError(
                "关节参考运行项需要显式阶段索引 k（不能为 None；避免取错参考行）"
            )
        index = _require_int(k, name="k", minimum=0)
        if index >= self.horizon:
            raise ValueError(
                f"运行阶段索引 {index} 越界：窗口只有 {self.horizon} 个控制步参照"
                "（终端参考帧由终端项使用）"
            )
        return index

    def running_cost(self, x: Any, u: Any, k: Any, fk: Any = None) -> float:
        """单步运行代价 ``0.5*Qr*||q_k-q_ref,k||²``。"""
        q = _state_joint_positions(x, nq=self._nq)
        index = self._stage_index(k)
        dq = q - self._q_ref[index]
        return 0.5 * self._weight * float(dq @ dq)

    def running_derivatives(
        self, x: Any, u: Any, k: Any, fk: Any = None
    ) -> RunningDerivatives:
        """单步运行导数（解析式手算；``l_u/l_ux/l_uu`` 恒为零）。"""
        from src.ilqt.cost import RunningDerivatives

        state = np.asarray(x, dtype=np.float64)
        q = _state_joint_positions(state, nq=self._nq)
        control = np.asarray(u, dtype=np.float64)
        if control.ndim != 1:
            raise ValueError(f"u 必须是一维控制向量，实际形状为 {control.shape}")
        if not np.all(np.isfinite(control)):
            raise ValueError("u 含 NaN/Inf")
        index = self._stage_index(k)
        residual = q - self._q_ref[index]

        nx = int(state.size)
        nu = int(control.size)
        l_x = np.zeros(nx, dtype=np.float64)
        l_x[: self._nq] = self._weight * residual
        l_xx = np.zeros((nx, nx), dtype=np.float64)
        l_xx[: self._nq, : self._nq] = self._weight * np.eye(self._nq)
        return RunningDerivatives(
            l_x=l_x,
            l_u=np.zeros(nu, dtype=np.float64),
            l_xx=l_xx,
            l_ux=np.zeros((nu, nx), dtype=np.float64),
            l_uu=np.zeros((nu, nu), dtype=np.float64),
        )


class JointReferenceTerminalTerm:
    """关节参考终端项（实现项级 ``TerminalTerm`` 协议，无需 FK）。

    数学形式（窗口末帧）::

        J_term = 0.5 * Qf * ||q_N - q_ref[start_step+N]||²

    导数手算：``l_x[:NQ] = Qf*(q_N-q_ref,N)``、``l_xx[:NQ,:NQ] = Qf*I``。
    ``Qf=0`` 合法：项仍然存在（不被 softmin 吞掉、可被描述/分解），只是数值
    贡献为零——用于“只跟踪运行参考”的消融。
    """

    #: 只跟踪关节位置，不需要正运动学。
    needs_fk: bool = False
    #: 诊断/报告用元数据（``CompositeCost.describe`` 读取）。
    units: str = "rad"
    gradient_method: str = "analytic"
    hessian_method: str = "analytic"
    weight_shape: tuple[int, ...] = ()

    def __init__(self, q_ref_window: Any, weight: float) -> None:
        """构造终端项。

        Args:
            q_ref_window: 只读参考窗口 ``(N+1, NQ)``；末行即终端参考。
            weight: 终端权重 ``Qf``，必须有限且 >= 0。

        Raises:
            ValueError: 窗口形状/数值非法或权重非法。
        """
        self._q_ref = _require_window_array(q_ref_window, name="q_ref_window")
        self._nq = int(self._q_ref.shape[1])
        self._weight = _require_weight(
            weight, name="Qf(terminal_reference_weight)", positive=False
        )
        self.weight_values: tuple[float, ...] = (self._weight,)
        # 窗口/终端参考帧内容摘要：构造期各算一次并缓存（不读文件、不重算回合）。
        self._window_sha256 = _sha256_window(self._q_ref)
        self._terminal_reference_sha256 = _sha256_window(self._q_ref[-1])

    @property
    def weight(self) -> float:
        """终端权重 ``Qf``。"""
        return self._weight

    @property
    def terminal_reference(self) -> F64:
        """终端参考帧 ``q_ref[start_step+N]``（只读 (NQ,) 视图）。"""
        view = self._q_ref[-1]
        view.setflags(write=False)
        return view

    @property
    def effective_definition(self) -> FrozenJsonMapping:
        """实际持有窗口的公开声明（报告/实例身份消费）。

        声明覆盖本项实际持有的 ``(N+1, NQ)`` 参考窗口：终端项只使用末行
        ``q_ref_N``；``window_sha256``/``terminal_reference_sha256`` 在构造时
        对数组字节各计算一次并缓存，不读文件、不重算回合。
        """
        horizon = int(self._q_ref.shape[0]) - 1
        return freeze_json_mapping(
            {
                "kind": "quadratic_joint_reference",
                "role": "terminal",
                "formula": "0.5*Qf*||q_N - q_ref_N||^2",
                "window_shape": tuple(int(size) for size in self._q_ref.shape),
                "horizon": horizon,
                "stage_row_count": 1,
                "stage_rows": str(horizon),
                "terminal_row_index": horizon,
                "weight": self._weight,
                "weight_application": "terminal last row only",
                "units": self.units,
                "gradient_method": self.gradient_method,
                "hessian_method": self.hessian_method,
                "window_sha256": self._window_sha256,
                "terminal_reference_sha256": self._terminal_reference_sha256,
                "window_sha256_definition": (
                    "sha256(np.ascontiguousarray(q_ref_window).tobytes())，"
                    "构造时计算一次"
                ),
            },
            name="JointReferenceTerminalTerm.effective_definition",
        )

    def terminal_cost(self, x: Any, fk: Any = None) -> float:
        """终端代价 ``0.5*Qf*||q_N-q_ref,N||²``。"""
        q = _state_joint_positions(x, nq=self._nq)
        dq = q - self._q_ref[-1]
        return 0.5 * self._weight * float(dq @ dq)

    def terminal_derivatives(self, x: Any, fk: Any = None) -> TerminalDerivatives:
        """终端导数（解析式手算）。"""
        from src.ilqt.cost import TerminalDerivatives

        state = np.asarray(x, dtype=np.float64)
        q = _state_joint_positions(state, nq=self._nq)
        residual = q - self._q_ref[-1]
        nx = int(state.size)
        l_x = np.zeros(nx, dtype=np.float64)
        l_x[: self._nq] = self._weight * residual
        l_xx = np.zeros((nx, nx), dtype=np.float64)
        l_xx[: self._nq, : self._nq] = self._weight * np.eye(self._nq)
        return TerminalDerivatives(l_x=l_x, l_xx=l_xx)
