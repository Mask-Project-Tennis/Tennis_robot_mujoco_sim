"""证据数组的存储转换、空历史规范化、形状校验与 NPZ 加载。

``_load_npz_arrays`` 保持运行期 ``np.load(..., allow_pickle=False)``
属性调用，以兼容旧 facade 的 ``np.load`` monkeypatch seam。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from scripts.exp.tuning_evidence.errors import EvidenceIntegrityError
from src.sim.episode.assessment.records import EvaluationEvidence

# ---------------------------------------------------------------------------
# 证据数组与事件编解码
# ---------------------------------------------------------------------------


def _to_storage_array(value: Any, *, name: str) -> np.ndarray:
    """把历史/限位转换为可存 NPZ 的 ndarray，保持 dtype/shape。"""
    if isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        try:
            array = np.asarray(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"证据数组 {name} 无法转换为 ndarray：{exc}") from exc
    else:
        raise TypeError(
            f"证据数组 {name} 必须是 ndarray 或序列：{type(value).__name__}"
        )
    if array.dtype.kind in "OUSV" or array.dtype.kind == "M":
        raise ValueError(f"证据数组 {name} 的 dtype 不支持：{array.dtype}")
    if not (np.issubdtype(array.dtype, np.number) or array.dtype == np.bool_):
        raise ValueError(f"证据数组 {name} 的 dtype 非数值：{array.dtype}")
    return array


def _array_values_of_evidence(
    evidence: EvaluationEvidence,
) -> dict[str, Any]:
    """按 NPZ 键读取 EvaluationEvidence 的九个数组字段。"""
    return {
        "X": evidence.x_history,
        "U": evidence.u_history,
        "ball_pos": evidence.ball_pos_history,
        "ball_vel": evidence.ball_vel_history,
        "TCP": evidence.tcp_speed_history,
        "tau": evidence.tau_history,
        "q_lower": evidence.q_lower,
        "q_upper": evidence.q_upper,
        "qdot_max": evidence.qdot_max,
    }


def _written_history_width(name: str, *, nq: int, nu: int) -> int | None:
    """返回写盘历史字段的存储列宽；TCP 保持一维、非历史字段返回 ``None``。

    ``X``/``U``/``tau``/``ball_pos``/``ball_vel`` 在 NPZ 中以二维
    ``(帧数, 列宽)`` 独立数组存储，列宽由 nq/nu 和字段角色唯一确定。
    ``TCP`` 按合同保持一维 ``(帧数,)``，``q_lower``/``q_upper``/``qdot_max``
    是单帧限位向量，均不参与空历史规范化。
    """
    if name == "X":
        return 2 * nq
    if name in ("U", "tau"):
        return nu
    if name in ("ball_pos", "ball_vel"):
        return 3
    return None


def _normalize_empty_history(
    array: np.ndarray, *, name: str, nq: int, nu: int
) -> np.ndarray:
    """把合法的一维空历史规范化为明确的二维存储形状（仅写端执行）。

    生产侧零执行步的 ``U_history=[]``/``tau_history=[]`` 经
    ``_as_float_array`` 得到一维 ``(0,)``，其列宽本身不可判定（E01）。写盘时
    按字段角色和 nq/nu 把它规范化为 ``(0, 列宽)`` 的独立二维数组；返回的是
    新数组，借用自 ``EvaluationEvidence`` 的原输入对象保持不变。非空数组、
    已是二维的空数组以及 TCP/限位字段一律原样返回：``(1,0)``、``(0,错误列数)``
    和维度不明的空数组仍由 ``_validate_array_shapes`` 严格拒绝，不做补零或
    reshape。

    Args:
        array: 经 ``_to_storage_array`` 转换后的待存数组。
        name: 证据数组名（``READ_EVIDENCE_ARRAY_NAMES`` 之一）。
        nq: 广义坐标维数。
        nu: 控制维数。

    Returns:
        可写入 NPZ 的数组；仅一维空历史会被替换为新构造的二维空数组。
    """
    width = _written_history_width(name, nq=nq, nu=nu)
    if width is None:
        return array
    if array.size == 0 and array.ndim == 1:
        return np.zeros((0, width), dtype=array.dtype)
    return array


def _validate_array_shapes(
    arrays: Mapping[str, np.ndarray], *, nq: int, nu: int, what: str
) -> None:
    """严格校验数组维数与 nq/nu/字段角色一致（空历史也必须维度明确）。

    写端在调用本函数前会先把合法一维空历史规范化为二维存储（见
    ``_normalize_empty_history``）；读端不做任何规范化，因此 ``(0,)`` 冒充
    历史数组、``(1,0)``、``(0,错误列数)`` 或维度不明的数组都会被拒绝。
    """
    for name, array in arrays.items():
        if name == "X":
            width = 2 * nq
            if array.ndim != 2 or array.shape[1] != width:
                raise ValueError(f"{what} X 形状必须为 (N,{width})：{array.shape}")
        elif name == "U":
            if array.ndim != 2 or array.shape[1] != nu:
                raise ValueError(f"{what} U 形状必须为 (N,{nu})：{array.shape}")
        elif name == "tau":
            if array.ndim != 2 or array.shape[1] != nu:
                raise ValueError(f"{what} tau 形状必须为 (N,{nu})：{array.shape}")
        elif name in ("q_lower", "q_upper", "qdot_max"):
            if array.ndim != 1 or array.shape[0] != nq:
                raise ValueError(
                    f"{what} {name} 形状必须为 ({nq},)：{array.shape}"
                )
        elif name in ("ball_pos", "ball_vel"):
            if array.ndim != 2 or array.shape[1] != 3:
                raise ValueError(
                    f"{what} {name} 形状必须为 (N,3)：{array.shape}"
                )
        elif name == "TCP":
            if array.ndim != 1:
                raise ValueError(f"{what} TCP 必须是一维数组：{array.shape}")


def _load_npz_arrays(
    path: Path, *, expected_names: Sequence[str]
) -> dict[str, np.ndarray]:
    """以 ``allow_pickle=False`` 读取 NPZ，并核对键集合完全一致。"""
    import zipfile

    expected = set(expected_names)
    try:
        with np.load(path, allow_pickle=False) as data:
            if not isinstance(data, np.lib.npyio.NpzFile):
                raise EvidenceIntegrityError("evidence.npz 不是 NPZ 文件")
            available = set(data.files)
            if available != expected:
                raise EvidenceIntegrityError(
                    "evidence.npz 数组键集合与 presence 标志不一致："
                    f"缺少 {sorted(expected - available)}，"
                    f"多出 {sorted(available - expected)}"
                )
            arrays = {name: np.array(data[name], copy=True) for name in expected_names}
    except EvidenceIntegrityError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile) as exc:
        raise EvidenceIntegrityError(
            f"evidence.npz 无法以 allow_pickle=False 读取：{exc}"
        ) from exc
    return arrays
