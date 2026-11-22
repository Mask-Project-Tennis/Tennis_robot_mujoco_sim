"""持久化层：原子写、运行 ID/目录生成与文件账本校验。

``_write_json_atomic`` 与时间来源是历史 monkeypatch seam，但本模块不再在
运行期反查旧 facade：旧 facade ``src.joint_test.artifacts`` 收到相应赋值时会把
新对象同步到基础 seam 模块 :mod:`seams`，本模块的 ``_now_utc``/``_atomic_write``
只读取 :mod:`seams`（依赖方向：实现层 ← facade）。严格 JSON 序列化辅助
``_json_safe`` 位于 :mod:`json_codec`（依赖根纯数据变换层），本模块与
:mod:`normalization` 共同引用，避免二者形成运行期隐式回边。
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.joint_test.run_artifacts import seams as _seams
from src.joint_test.run_artifacts.contracts import (
    _RUN_ID_MAX_ATTEMPTS,
    _SAFE_NAME_PATTERN,
)
from src.joint_test.run_artifacts.json_codec import _json_safe
from src.joint_test.run_artifacts.normalization import _require_non_empty_str


def _validate_files_mapping(
    files: Mapping[str, str] | None,
    *,
    run_path: Path,
    label: str,
    scope_dir: Path,
) -> dict[str, str]:
    """校验显式文件映射并把路径规范化为相对运行目录 POSIX 路径。"""
    if files is None:
        return {}
    if not isinstance(files, Mapping):
        raise TypeError(f"{label} 必须是映射或 None，得到 {type(files)!r}")
    result: dict[str, str] = {}
    for key, value in files.items():
        key_text = _require_non_empty_str(key, f"{label} 的键")
        if key_text == "metrics":
            raise ValueError(f"{label} 不允许使用保留键 'metrics'")
        if key_text in result:
            raise ValueError(f"{label} 含重复键 {key_text!r}")
        normalized_path, _ = _validate_relative_file(
            run_path,
            value,
            label=f"{label}[{key_text}]",
            scope_dir=scope_dir,
        )
        result[key_text] = normalized_path
    return result


def _validate_relative_file(
    run_path: Path,
    value: object,
    *,
    label: str,
    scope_dir: Path | None = None,
) -> tuple[str, Path]:
    """校验相对文件路径：单级相对、位于运行目录内、文件存在。"""
    text = _require_non_empty_str(value, label)
    if "\\" in text:
        raise ValueError(f"{label} 不接受反斜杠路径: {text!r}")
    raw = Path(text)
    if raw.is_absolute():
        raise ValueError(f"{label} 必须是相对路径: {text!r}")
    if any(part in ("..", "") for part in raw.parts):
        raise ValueError(f"{label} 不允许路径穿越: {text!r}")
    run_resolved = run_path.resolve()
    resolved = (run_resolved / raw).resolve()
    try:
        relative = resolved.relative_to(run_resolved)
    except ValueError as exc:
        raise ValueError(
            f"{label} 路径不在运行目录内: {text!r}"
        ) from exc
    if scope_dir is not None:
        scope_resolved = scope_dir.resolve()
        try:
            resolved.relative_to(scope_resolved)
        except ValueError as exc:
            raise ValueError(
                f"{label} 路径不在对应目录内: {text!r}"
            ) from exc
    if not resolved.is_file():
        raise ValueError(f"{label} 文件不存在或不是普通文件: {text!r}")
    return relative.as_posix(), resolved


# ── JSON 序列化与原子写 ──


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """同目录临时文件 + os.replace 原子写入严格 JSON。"""
    safe_payload = _json_safe(payload)
    text = json.dumps(
        safe_payload, ensure_ascii=False, indent=2, allow_nan=False
    )
    temp_path = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


# ── 运行身份与代码来源 ──


def _utc_now_iso() -> str:
    """当前 UTC 时间 ISO-8601 字符串（秒精度，Z 后缀）。"""
    return (
        _now_utc()
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _require_run_id(value: object) -> str:
    """校验显式运行 ID 为单级安全名称。"""
    if not isinstance(value, str):
        raise TypeError(f"run_id 必须是字符串，得到 {type(value)!r}")
    if not _SAFE_NAME_PATTERN.fullmatch(value):
        raise ValueError(
            "run_id 只能是单级安全名称（字母数字开头，允许 . _ -，"
            f"不含路径分隔符），得到 {value!r}"
        )
    return value


def _create_auto_run_dir(output_root: Path) -> tuple[Path, str]:
    """自动生成 UTC 时间 + uuid4 的运行 ID，并排他创建目录。"""
    for _ in range(_RUN_ID_MAX_ATTEMPTS):
        candidate = (
            f"{_now_utc().strftime('%Y%m%dT%H%M%S')}Z-"
            f"{uuid.uuid4().hex}"
        )
        run_path = output_root / candidate
        try:
            run_path.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return run_path, candidate
    raise RuntimeError(
        f"连续 {_RUN_ID_MAX_ATTEMPTS} 次生成运行 ID 均冲突，拒绝继续"
    )


# ── 兼容 seam：只读基础 seam（旧 facade 把 monkeypatch 赋值同步到这里） ──


def _now_utc() -> datetime:
    """读取基础 seam 的时间来源（测试可经旧 facade 注入固定时间类）。"""
    return _seams.datetime.now(timezone.utc)


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    """原子写 seam：优先使用基础 seam 注入的写函数，默认走本模块实现。"""
    writer = _seams.write_json_atomic
    if writer is None:
        writer = _write_json_atomic
    writer(path, payload)
