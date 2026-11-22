"""运行产物模块兼容 facade（实现位于 :mod:`src.joint_test.run_artifacts`）。

本文件不再包含实现，只把 C4 的 10 个公开对象按同一对象转发；另外显式重导出
历史测试/捕获脚本依赖的模块级名字（``datetime``/``subprocess``/
``_write_json_atomic``/``_json_safe``）。其中 ``datetime`` 与
``_write_json_atomic`` 是受支持的历史 monkeypatch seam：本模块的
``_FacadeModule.__setattr__`` 会把这两个名字的赋值同步到基础 seam 模块
:mod:`src.joint_test.run_artifacts.seams`，实现层只读取该 seam，不在运行期反查
本 facade（依赖方向：实现层 ← facade）。
"""

from __future__ import annotations

import subprocess  # noqa: F401  # 兼容重导出：测试 patch artifacts.subprocess
import sys
from datetime import (  # noqa: F401  # 兼容重导出：测试 patch artifacts.datetime
    datetime,
    timezone,
)
from types import ModuleType
from typing import Any

from src.joint_test.run_artifacts import seams
from src.joint_test.run_artifacts.context import RunContext, create_run
from src.joint_test.run_artifacts.contracts import (
    ANALYSIS_CONTRACT_VERSION,
    CONFIG_FILE_NAME,
    MANIFEST_FILE_NAME,
    MANIFEST_SCHEMA,
    METRICS_FILE_NAME,
    PointContext,
)
from src.joint_test.run_artifacts.metadata import (
    build_point_plan_entry,
    build_run_metadata,
)
from src.joint_test.run_artifacts.persistence import (  # noqa: F401  # 兼容重导出
    _json_safe,
    _write_json_atomic,
)

# 实现层默认原子写函数（seam 为 None 时使用）。单独捕获一份引用，用于把
# monkeypatch 还原时的赋值归一为 seam 默认状态，避免 facade/seam 状态漂移。
_DEFAULT_WRITE_JSON_ATOMIC: Any = _write_json_atomic

# 受支持的历史注入点：对它们的模块属性赋值会被同步到基础 seam。
_SEAM_NAMES: frozenset[str] = frozenset({"datetime", "_write_json_atomic"})


class _FacadeModule(ModuleType):
    """facade 模块类型：把历史注入点的赋值同步到底层 seam 模块。"""

    def __setattr__(self, name: str, value: Any) -> None:
        """同步 seam 名称的新值到底层 seam，然后写入 facade 模块自身。

        Args:
            name: 被赋值的模块属性名。
            value: 新值；``datetime`` 期望时间类，``_write_json_atomic`` 期望
                原子写函数（实现层也接受 ``None`` 表示回退默认实现）。

        Note:
            ``_write_json_atomic`` 被还原为实现层默认函数时，seam 归一为
            ``None``（二者语义等价），避免 monkeypatch 还原后 seam 与“默认”
            状态不一致；其余情况按赋值原样同步。
        """
        if name in _SEAM_NAMES:
            if name == "datetime":
                seams.datetime = value
            else:
                seams.write_json_atomic = (
                    None
                    if value is _DEFAULT_WRITE_JSON_ATOMIC
                    else value
                )
        super().__setattr__(name, value)


__all__ = [
    "ANALYSIS_CONTRACT_VERSION",
    "CONFIG_FILE_NAME",
    "MANIFEST_FILE_NAME",
    "MANIFEST_SCHEMA",
    "METRICS_FILE_NAME",
    "PointContext",
    "RunContext",
    "build_point_plan_entry",
    "build_run_metadata",
    "create_run",
]

# 让 facade 在 monkeypatch 模块属性时把新对象同步到基础 seam。
sys.modules[__name__].__class__ = _FacadeModule
