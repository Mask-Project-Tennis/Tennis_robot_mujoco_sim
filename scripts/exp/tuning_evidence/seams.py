"""受支持运行期 patch seam 的单一可变引用点（C2 实现包内部）。

旧路径 ``scripts.exp.r1d_tuning_evidence._utc_now_text`` 是历史捕获脚本
（C0/F-baseline ``capture.py``）使用的 monkeypatch seam。实现模块不在 import
期固化该名字，而是经本模块在调用期取值；旧 facade 的
``_FacadeModule.__setattr__`` 会把对 ``_utc_now_text`` 的赋值同步到本模块，
从而保持 patch 语义，同时避免「实现包 → 旧 facade」的反向 import 边。
"""

from __future__ import annotations

from scripts.exp.tuning_evidence.codec import _utc_now_text

__all__ = ["_utc_now_text"]
