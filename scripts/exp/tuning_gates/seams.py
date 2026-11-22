"""可变 seam 引用：承接旧 facade 上可被 monkeypatch 的实现内全局名。

F 模块的测试会在旧 facade 上替换 ``collect_code_identity`` /
``installed_environment`` / ``build_candidate_manifest`` 三个名字。迁移到包后，
实现模块必须经本模块的可变引用调用这些名字（而不是本地 from-import 绑定），
旧 facade 的 ``__setattr__`` 垫片则把替换同步到这里，从而保持历史 patch 语义。

- ``collect_code_identity``：初始即 schema 实现。
- ``installed_environment`` / ``build_candidate_manifest``：定义在
  :mod:`scripts.exp.tuning_gates.identity`，由该模块在末尾回填。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    collect_code_identity as _schema_collect_code_identity,
)


def _unfilled_installed_environment() -> dict[str, str]:
    """回填前的占位实现：被调用说明包导入顺序被破坏。"""
    raise RuntimeError("seam installed_environment 尚未由 identity 模块回填")


def _unfilled_build_candidate_manifest(campaign: Any) -> dict[str, Any]:
    """回填前的占位实现：被调用说明包导入顺序被破坏。"""
    raise RuntimeError("seam build_candidate_manifest 尚未由 identity 模块回填")


collect_code_identity: Callable[..., Any] = _schema_collect_code_identity
installed_environment: Callable[[], dict[str, str]] = _unfilled_installed_environment
build_candidate_manifest: Callable[[Any], dict[str, Any]] = _unfilled_build_candidate_manifest
