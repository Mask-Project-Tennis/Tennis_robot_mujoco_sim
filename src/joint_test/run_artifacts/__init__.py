"""joint_test 运行产物深模块包（C4）。

公开 10 个契约对象由 :mod:`src.joint_test.artifacts` 兼容 facade 同对象转发：
5 个公开常量、``PointContext``/``RunContext`` 两个类型、
``build_point_plan_entry``/``build_run_metadata``/``create_run`` 三个函数。

依赖方向：``contracts/normalization/metadata/persistence/provenance ← context ← facade``；
导入本包不产生目录/模型/文件副作用。
"""

from __future__ import annotations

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
