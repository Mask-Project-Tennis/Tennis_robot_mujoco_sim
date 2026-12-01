"""配置对象与 JSON 可序列化字典的往返编解码（S1）。

函数体从 :mod:`src.sim.artifacts.serialization` 原样迁入，行为、签名与
错误语义不变；``serialization`` 仍以同一对象重导出这两个名称。本模块
依赖 :mod:`src.sim.artifacts.encoding` 的 ``_jsonable`` 与 :mod:`types`
的字段契约常量；``config_from_dict`` 内保留 ``ResolvedV12Config`` 的
函数内延迟导入（跨包加载时机与原实现一致）。依赖图位置：
``types ← encoding ← config_codec``。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from src.sim.artifacts.encoding import _jsonable
from src.sim.artifacts.types import (
    _CONFIG_ARRAY_FIELDS,
    _CONFIG_PATH_FIELDS,
)


def config_to_dict(config: Any) -> dict[str, Any]:
    """把 ``ResolvedV12Config`` 序列化为 JSON 可序列化字典。"""
    payload: dict[str, Any] = {}
    for field in fields(config):
        value = getattr(config, field.name)
        if field.name in _CONFIG_PATH_FIELDS:
            payload[field.name] = None if value is None else str(Path(value))
        elif field.name in _CONFIG_ARRAY_FIELDS:
            payload[field.name] = None if value is None else _jsonable(value)
        elif field.name == "sources":
            payload[field.name] = {str(k): str(v) for k, v in value.items()}
        elif field.name == "explicit_options":
            payload[field.name] = sorted(str(v) for v in value)
        elif field.name == "objective_spec":
            # 目标壳（T6）在 resolved 配置中以 ObjectiveSpec 对象保存；
            # 产物只落中性 JSON 外壳（spec_version/id/params），不写实现类型。
            payload[field.name] = (
                None
                if value is None
                else {
                    "spec_version": int(value.spec_version),
                    "id": str(value.id),
                    "params": _jsonable(dict(value.params)),
                }
            )
        else:
            payload[field.name] = _jsonable(value)
    return payload
def config_from_dict(payload: Mapping[str, Any]) -> Any:
    """由 :func:`config_to_dict` 的字典重建 ``ResolvedV12Config``。"""
    from src.sim.configuration.types import ResolvedV12Config  # 延迟导入避免环

    kwargs: dict[str, Any] = {}
    for field in fields(ResolvedV12Config):
        if field.name not in payload:
            continue
        value = payload[field.name]
        if field.name in _CONFIG_PATH_FIELDS:
            kwargs[field.name] = None if value is None else Path(value)
        elif field.name in _CONFIG_ARRAY_FIELDS:
            kwargs[field.name] = None if value is None else np.asarray(value, dtype=float)
        elif field.name == "explicit_options":
            kwargs[field.name] = frozenset(value)
        elif field.name == "objective_spec":
            # 产物层只消费中性 JSON 壳；ObjectiveSpec 解析由
            # ResolvedV12Config.__post_init__ 完成（artifacts 不 import 目标层）。
            kwargs[field.name] = value
        else:
            kwargs[field.name] = value
    return ResolvedV12Config(**kwargs)
