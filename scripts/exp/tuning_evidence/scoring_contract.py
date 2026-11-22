"""评分契约（C2 依赖根：唯一 import ``src.sim.episode.assessment.scoring`` 的模块）。

``store`` 与 ``verify`` 都经本模块取得评分契约与重评分入口，避免二者因
``assessment.scoring`` 导入位置不同而形成运行期隐式回边；同时保持评分规则
只有一份事实来源（不复制、不改写）。

对外稳定接口仍是 ``tuning_evidence`` 包的 33 个公开名；本模块属于内部实现层。
"""

from __future__ import annotations

from src.sim.episode.assessment.scoring import (
    EVALUATION_SCHEMA,
    INDEX_CONVENTION,
    evaluate_evidence,
    evaluate_unreachable,
)


def index_convention_contract() -> dict[str, str]:
    """返回评分契约 ``index_convention`` 的独立副本（单一事实来源）。"""
    return dict(INDEX_CONVENTION)


__all__ = [
    "EVALUATION_SCHEMA",
    "INDEX_CONVENTION",
    "evaluate_evidence",
    "evaluate_unreachable",
    "index_convention_contract",
]
