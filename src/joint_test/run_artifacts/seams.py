"""基础 seam：旧 facade 受支持的运行期注入点在这里集中声明。

历史代码把 ``src.joint_test.artifacts.datetime`` 与
``src.joint_test.artifacts._write_json_atomic`` 当作 monkeypatch seam：测试会整体
替换时间类或原子写函数。实现层不再在运行期反查旧 facade，而是只读取本模块：

- ``datetime``：时间来源，默认 stdlib :class:`datetime.datetime`；测试可替换为
  ``datetime`` 子类以固定时间。
- ``write_json_atomic``：原子写覆盖函数，默认 ``None`` 表示使用
  :mod:`persistence` 的实现层默认写入器。

旧 facade 的 ``_FacadeModule.__setattr__`` 在收到这两个名字的赋值时，把新对象
同步写入本模块；因此依赖方向保持“实现层 ← facade”，实现层既不在 import 期固化
注入点，也不通过 ``sys.modules`` 或延迟 import 查找 facade。本模块只依赖标准库，
导入时不读写文件、不加载模型。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime as _datetime_class
from pathlib import Path
from typing import Any

# 时间来源 seam：默认是 stdlib datetime 类。这里用别名导入写注解，避免
# ``datetime: type[datetime] = datetime`` 触发 PLW0127（自赋值）告警。
datetime: type[_datetime_class] = _datetime_class

# 原子写 seam：None 表示使用实现层默认 ``persistence._write_json_atomic``；
# 非 None 时必须满足 ``(Path, Mapping[str, Any]) -> None`` 的写函数签名。
write_json_atomic: Callable[[Path, Mapping[str, Any]], None] | None = None
