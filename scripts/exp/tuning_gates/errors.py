"""阶段门禁异常体系。

所有门禁失败统一抛 :class:`GateError`（``ValueError`` 子类，兼容既有捕获方）；
:class:`PhaseNotClosedError` 只由阶段决策写抛；:class:`FreezeError` 覆盖全部
冻结/清单/身份错误。层级与 F 实现完全一致。
"""

from __future__ import annotations


class GateError(ValueError):
    """阶段门禁的通用失败；调用方不得吞掉后继续晋级。"""

class PhaseNotClosedError(GateError):
    """阶段存在 missing/invalid/interrupted/unknown 记录，不能晋级。"""

class FreezeError(GateError):
    """Q0 冻结记录缺失、不完整或证据不可验证。"""
