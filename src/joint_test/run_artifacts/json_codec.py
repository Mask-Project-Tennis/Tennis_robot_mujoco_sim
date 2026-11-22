"""严格 JSON 序列化辅助（C4 依赖根的纯数据变换层）。

本模块只依赖标准库与 NumPy，不导入 ``run_artifacts`` 其他模块，供
:mod:`persistence` 与 :mod:`normalization` 共同使用，避免二者形成运行期
隐式回边。``_json_safe`` 由旧 facade ``src.joint_test.artifacts`` 同对象重导出。
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import Enum
from numbers import Integral, Real
from typing import Any

import numpy as np


def _json_safe(value: object) -> Any:
    """递归转为严格 JSON 可序列化值；非有限浮点直接拒绝。

    合法 ``None`` 保持为 ``null``；NaN/±Inf 是非法指标值，序列化边界必须
    显式拒绝并走失败路径，绝不静默转成 null（否则会写出"合法 null +
    metric_status=valid"的自相矛盾指标）。
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.integer, Integral)):
        return int(value)
    if isinstance(value, (float, np.floating, Real)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(
                f"JSON 序列化拒绝非有限浮点: {number!r}"
                "（非有限数值不能写入指标）"
            )
        return number
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON 映射的键必须是字符串，得到 {key!r}")
            result[key] = _json_safe(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"JSON 不支持的类型: {type(value)!r}")
