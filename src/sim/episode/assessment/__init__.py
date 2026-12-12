"""episode 评价证据最小契约包（E1）。

本包只做**轻量**导出：``__init__`` 仅从 :mod:`src.sim.episode.assessment.records`
导出冻结类型与类型别名，不急切导入 ``evidence``/``scoring``/``recovery``，
也不导入 MuJoCo 或任何阶段实现。因此 ``import src.sim.episode.assessment``
不会加载模型、启动仿真或写文件，可被纯评分/离线消费者安全使用。

完整评价入口（capture → score）由后续切片在 ``evidence``/``scoring`` 中提供；
调用方需要时显式导入对应子模块。
"""

from __future__ import annotations

from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    FloatArray,
    RecoveryOutcome,
    ScalarHistory,
    VectorHistory,
)

__all__ = [
    "ContactEvidence",
    "EvaluationEvidence",
    "FloatArray",
    "RecoveryOutcome",
    "ScalarHistory",
    "VectorHistory",
]
