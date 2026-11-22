"""C-R1-01：运行产物兼容 facade 的 seam 同步与单向依赖回归测试。

本文件守护 C4 拆分后的旧入口 monkeypatch 语义和依赖方向：

- 旧入口时间注入：patch ``src.joint_test.artifacts.datetime`` 必须经基础 seam
  影响 ``create_run`` 的自动 run_id 与 ``created_at_utc``。
- 旧入口写盘注入：patch ``artifacts._write_json_atomic`` 必须经基础 seam 生效；
  写盘失败时首异常 OSError 原样抛出且失败运行不提交状态文件，还原后仍可正常
  创建运行。
- 单向依赖防退化：AST 扫描 ``src/joint_test/run_artifacts`` 实现包，禁止
  ``sys.modules`` 反查、``_legacy_facade`` 名字与对旧 facade 的 import；并确认
  ``seams`` 模块存在、``persistence`` 在运行期只读 seam。
- 公开面保持：facade 的 10 个公开对象与实现包重导出对象 ``is`` 相同。

全部测试只写 ``tmp_path``，不写仓库 ``results/``；仅读取仓库内既有分析配置。
"""
from __future__ import annotations

import ast
import datetime as _datetime
import json
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

from src.joint_test import artifacts
from src.joint_test import run_artifacts as implementation
from src.joint_test.run_artifacts import persistence, seams
from src.joint_test.types import AnalysisConfig

# 旧 facade 的模块名（实现层禁止 import 的目标）。
_LEGACY_FACADE_MODULE = "src.joint_test.artifacts"

# 固定时间注入后应得到的自动 run_id 前缀与清单创建时间。
_FIXED_RUN_ID_PREFIX = "20261122T120000Z-"
_FIXED_CREATED_AT = "2026-11-22T12:00:00Z"


class _FixedDatetime(_datetime.datetime):
    """固定 UTC 时间的 datetime 替身，用于验证旧入口时间注入经 seam 生效。"""

    @classmethod
    def now(cls, tz: _datetime.tzinfo | None = None) -> _FixedDatetime:
        """返回固定秒级时间（保留调用方传入的时区，匹配 datetime.now 语义）。"""
        return cls(2026, 11, 22, 12, 0, 0, tzinfo=tz)


def _output_options() -> dict[str, bool]:
    """返回五项输出开关全部关闭的完整映射。"""
    return {
        "save_npz": False,
        "save_csv": False,
        "save_png": False,
        "print_metrics": False,
        "realtime_plot": False,
    }


def _metadata() -> dict[str, Any]:
    """构造 single 模式的合法运行级元数据（空计划，不加载模型/不跑仿真）。"""
    return artifacts.build_run_metadata(
        mode="single",
        plan=[],
        output_options=_output_options(),
        base_q=[0.0] * 6,
        analysis_config=asdict(AnalysisConfig.from_yaml()),
    )


def _read_manifest(run_path: Path) -> dict[str, Any]:
    """读取运行目录下的 manifest.json 并断言顶层是映射。"""
    payload: object = json.loads(
        (run_path / artifacts.MANIFEST_FILE_NAME).read_text(encoding="utf-8")
    )
    assert isinstance(payload, dict)
    return payload


def _targets_legacy_facade(module_name: str) -> bool:
    """判断 import 目标是否为旧 facade 模块（含其子模块前缀）。"""
    return module_name == _LEGACY_FACADE_MODULE or module_name.startswith(
        _LEGACY_FACADE_MODULE + "."
    )


def _attribute_chain(node: ast.AST) -> list[str]:
    """把 ``a.b.c`` 形式的属性访问还原为名字链；非 Name 起点返回空列表。"""
    parts: list[str] = []
    current: ast.AST = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return []
    parts.append(current.id)
    return list(reversed(parts))


def _implementation_sources() -> list[Path]:
    """返回 ``run_artifacts`` 实现包顶层的全部 ``*.py`` 源文件。"""
    module_file = persistence.__file__
    assert module_file is not None
    return sorted(Path(module_file).resolve().parent.glob("*.py"))


def test_facade_datetime_injection_controls_auto_run_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """旧入口注入 datetime 后，自动 run_id 与清单创建时间使用注入时间。"""
    monkeypatch.setattr(artifacts, "datetime", _FixedDatetime)
    # facade 赋值必须先同步到基础 seam，实现层才能读到同一注入对象。
    assert seams.datetime is _FixedDatetime

    metadata = _metadata()
    first = artifacts.create_run(tmp_path / "runs", metadata)
    second = artifacts.create_run(tmp_path / "runs", metadata)

    assert first.run_id.startswith(_FIXED_RUN_ID_PREFIX)
    assert second.run_id.startswith(_FIXED_RUN_ID_PREFIX)
    assert first.run_id != second.run_id
    assert first.path != second.path
    first_manifest = _read_manifest(first.path)
    assert first_manifest["run_id"] == first.run_id
    assert first_manifest["created_at_utc"] == _FIXED_CREATED_AT


def test_facade_writer_injection_receives_config_and_manifest(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """旧入口注入写函数后，config 与 manifest 两次落盘都经过注入对象。"""
    original = artifacts._write_json_atomic
    written: list[Path] = []

    def _recording_write(path: Path, payload: Any) -> None:
        """记录目标路径后转交实现层默认写入器。"""
        written.append(path)
        original(path, payload)

    monkeypatch.setattr(artifacts, "_write_json_atomic", _recording_write)
    assert seams.write_json_atomic is _recording_write

    context = artifacts.create_run(tmp_path / "runs", _metadata())

    assert sorted(path.name for path in written) == [
        artifacts.CONFIG_FILE_NAME,
        artifacts.MANIFEST_FILE_NAME,
    ]
    assert (context.path / artifacts.MANIFEST_FILE_NAME).is_file()


def test_facade_write_failure_injection_preserves_first_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """写盘失败注入：首异常 OSError 不被吞掉，且失败运行不提交状态文件。"""
    output_root = tmp_path / "runs"

    def _failing_write(path: Path, payload: Any) -> None:
        """模拟磁盘写满：任何写盘都直接失败。"""
        raise OSError("模拟磁盘写满")

    with monkeypatch.context() as patch:
        patch.setattr(artifacts, "_write_json_atomic", _failing_write)
        assert seams.write_json_atomic is _failing_write
        with pytest.raises(OSError, match="模拟磁盘写满") as excinfo:
            artifacts.create_run(output_root, _metadata())
        # 首异常必须原样是 OSError，而不是被包装/吞掉后的其他异常。
        assert excinfo.type is OSError

    # monkeypatch 退出后 seam 归一为默认（None），代码可继续正常写盘。
    assert seams.write_json_atomic is None
    committed = [path for path in output_root.rglob("*") if path.is_file()]
    assert committed == [], f"失败运行留下了已提交文件: {committed}"

    context = artifacts.create_run(output_root, _metadata())
    assert (context.path / artifacts.MANIFEST_FILE_NAME).is_file()
    assert (context.path / artifacts.CONFIG_FILE_NAME).is_file()


def test_seam_defaults_and_facade_compat_reexports() -> None:
    """seam 默认为标准库时间与默认写函数，facade 兼容重导出与实现层同对象。"""
    assert seams.datetime is _datetime.datetime
    assert seams.write_json_atomic is None
    assert artifacts.datetime is _datetime.datetime
    assert artifacts._write_json_atomic is persistence._write_json_atomic
    assert artifacts._json_safe is persistence._json_safe
    assert artifacts.subprocess is subprocess


def test_implementation_package_avoids_reverse_facade_lookup() -> None:
    """AST 门禁：实现包不得用 sys.modules/``_legacy_facade``/旧 facade import。"""
    sources = _implementation_sources()
    source_names = {path.name for path in sources}
    assert "seams.py" in source_names
    assert "persistence.py" in source_names

    violations: list[str] = []
    for path in sources:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "modules"
                and _attribute_chain(node)[:1] == ["sys"]
            ):
                violations.append(f"{path.name}: 使用 sys.modules")
            if isinstance(
                node,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ) and node.name == "_legacy_facade":
                violations.append(f"{path.name}: 定义 _legacy_facade")
            if isinstance(node, ast.Name) and node.id == "_legacy_facade":
                violations.append(f"{path.name}: 引用 _legacy_facade")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "sys":
                        violations.append(f"{path.name}: import sys")
                    if _targets_legacy_facade(alias.name):
                        violations.append(f"{path.name}: import 旧 facade")
            if isinstance(node, ast.ImportFrom):
                module_name = node.module or ""
                if module_name == "sys":
                    violations.append(f"{path.name}: from sys import ...")
                if _targets_legacy_facade(module_name):
                    violations.append(f"{path.name}: from 旧 facade import ...")

    assert violations == [], "实现层出现反向依赖旧 facade 的痕迹: " + "; ".join(
        violations
    )


def test_persistence_reads_seams_instead_of_legacy_facade() -> None:
    """persistence 在运行期只读包内 seam，而不是反查旧 facade。"""
    module_file = persistence.__file__
    assert module_file is not None
    source = Path(module_file).read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(module_file))
    chains = {tuple(_attribute_chain(node)) for node in ast.walk(tree)}

    assert ("_seams", "datetime") in chains
    assert ("_seams", "write_json_atomic") in chains
    imported_seams = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "src.joint_test.run_artifacts"
        and any(alias.name == "seams" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert imported_seams, "persistence 必须从包内引入 seams 模块"
    assert "seams" in vars(implementation)


def test_facade_public_names_are_same_objects() -> None:
    """facade 的 10 个公开对象与实现包重导出对象全部是同一对象。"""
    assert len(artifacts.__all__) == 10
    assert set(artifacts.__all__) == set(implementation.__all__)
    for name in artifacts.__all__:
        assert getattr(artifacts, name) is getattr(implementation, name), name
