# ruff: noqa: TRY004
# _read_json 对 JSON 顶层非对象保持 ValueError（既有错误契约，不改为 TypeError）。

"""产物基础编码能力：哈希、行尾归一化、JSON 规范化与资产集合摘要（S1）。

函数体从 :mod:`src.sim.artifacts.serialization` 原样迁入，行为、签名与
错误语义不变；``serialization`` 仍以同一对象重导出这些名称，旧导入路径
保持可用。本模块只依赖标准库、NumPy 与 :mod:`src.sim.artifacts.types`，
不向高层实现模块回边。依赖图位置：``types ← encoding``。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from src.sim.artifacts.types import EOL_NORMALIZED_ROLES


def _sha256_bytes(data: bytes) -> str:
    """计算字节串的 SHA-256 十六进制摘要。"""
    return hashlib.sha256(data).hexdigest()
def _sha256_file(path: Path) -> str:
    """计算文件的 SHA-256 十六进制摘要。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
def _is_eol_normalized_role(role: str) -> bool:
    """判断角色是否按 LF 归一化计算哈希。"""
    return role in EOL_NORMALIZED_ROLES
def _read_normalized_text(path: Path) -> bytes:
    """读取文本配置文件并把 CRLF 归一化为 LF（其余字节保持不变）。"""
    return Path(path).read_bytes().replace(b"\r\n", b"\n")
def _role_file_digest(path: Path, role: str) -> str:
    """按角色规则计算配置/模型文件的 SHA-256（文本角色归一化行尾）。

    Args:
        path: 待哈希文件。
        role: 快照角色（``robot_profile`` / ``runtime`` / ``task`` /
            ``racket`` / ``model``）。

    Returns:
        十六进制摘要；文本角色对 LF 归一化后的字节求哈希，其余角色
        直接对原始字节求哈希。
    """
    if _is_eol_normalized_role(role):
        return _sha256_bytes(_read_normalized_text(path))
    return _sha256_file(path)
def _jsonable(value: Any) -> Any:
    """递归把 numpy/Path/Mapping 等转成 JSON 可序列化对象。

    非有限浮点（``nan`` / ``inf``）统一转成 ``None``：失败回合里
    ``min_dist`` / ``pos_error`` 等可能为 ``inf``，直接序列化会触发
    ``json.dumps(..., allow_nan=False)`` 的 ``ValueError``。
    """
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_jsonable(v) for v in value)
    return value
def _canonical_json(value: Any) -> str:
    """生成稳定的（排序键、紧凑、禁用 NaN）JSON 文本，用于哈希。"""
    return json.dumps(
        _jsonable(value),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
def _assets_digest(entries: Sequence[Mapping[str, Any]]) -> str:
    """把依赖资产（相对路径 + sha256，排序）聚合为 canonical JSON 的 sha256。"""
    canonical = [
        {
            "relative_path": str(entry["relative_path"]),
            "sha256": str(entry["sha256"]),
        }
        for entry in sorted(entries, key=lambda item: str(item["relative_path"]))
    ]
    return hashlib.sha256(_canonical_json(canonical).encode("utf-8")).hexdigest()
def _read_json(path: Path) -> dict[str, Any]:
    """读取 UTF-8 JSON 文件并断言顶层为对象。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"JSON 顶层必须是对象：{path}")
    return data
