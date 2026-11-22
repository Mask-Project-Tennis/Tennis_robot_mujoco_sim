"""调参证据链的异常层级：证据完整性/不完整/身份冲突与运行判定冲突。

层级与消息文本属于行为合同：``EvidenceError`` 及其子类是 ``ValueError``
子类，``AttemptResolutionError`` 直接继承 ``ValueError``；两棵根类都带
``error_kind = "artifact_integrity_error"`` 类属性。
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------


class EvidenceError(ValueError):
    """证据编解码/校验错误基类。

    ``error_kind`` 固定为 ``"artifact_integrity_error"``：任何证据损坏都必须
    阻断 phase 闭合，不能降级为普通失败。
    """

    error_kind = "artifact_integrity_error"


class EvidenceIntegrityError(EvidenceError):
    """证据文件缺失、摘要不符、schema 不支持或内容自相矛盾。"""


class EvidenceIncompleteError(EvidenceError):
    """证据存在但缺少可重评分所需的必要数组/字段。"""


class EvidenceIdentityError(EvidenceError):
    """证据/输入记录/运行判定与任务身份不一致（身份冲突必须抛错）。"""


class AttemptResolutionError(ValueError):
    """运行判定记录损坏或违反不可变契约。"""

    error_kind = "artifact_integrity_error"

# 兼容 shim：异常类 __module__ 固定为旧路径，保持 pickle/traceback 与基线一致。
_FACADE_MODULE_NAME = "scripts.exp.r1d_tuning_evidence"
for _error_cls in (
    EvidenceError,
    EvidenceIntegrityError,
    EvidenceIncompleteError,
    EvidenceIdentityError,
    AttemptResolutionError,
):
    _error_cls.__module__ = _FACADE_MODULE_NAME
del _error_cls
