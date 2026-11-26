"""R1D 机体子包迁移契约（旧路径 facade ↔ ``src.real.r1d`` 新实现）。

本文件锁定 unitree-real-readiness-v1 / S2 切片的结构契约：

1. 旧路径（``src.real.r1d_*``、``src.real.unitree_r1d_interface``、
   ``src.real.diagnostics``）逐符号转发新包同一对象，不复制实现；
2. 旧路径公开符号的 ``__module__`` 指向新实现模块（对象身份可追溯）；
3. facade 内无 ``class``/``def`` 定义、无 ``import *``（AST 静态检查）；
4. 新包 import 零副作用：不加载 SDK/MuJoCo、不启动线程、不建 DDS 通道；
5. 深度敏感契约：``_git_commit_sha()`` 的仓库根定位（``src/real/r1d``
   上三级）与 writing 纯导入白名单语义。

全部用例离线运行：不启动驱动/线程、不连接设备、不加载 SDK、不写产物。
"""

from __future__ import annotations

import ast
import importlib
import inspect
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PYTHON_TIMEOUT_S = 120

# 旧路径兼容 facade → 新包实现模块（本切片 13 个入口）
_MODULE_MAP: dict[str, str] = {
    "src.real.r1d_types": "src.real.r1d.r1d_types",
    "src.real.r1d_config": "src.real.r1d.r1d_config",
    "src.real.r1d_command_policy": "src.real.r1d.r1d_command_policy",
    "src.real.r1d_mapping": "src.real.r1d.r1d_mapping",
    "src.real.r1d_state_buffer": "src.real.r1d.r1d_state_buffer",
    "src.real.r1d_transport": "src.real.r1d.r1d_transport",
    "src.real.r1d_factory": "src.real.r1d.r1d_factory",
    "src.real.r1d_diagnostics": "src.real.r1d.r1d_diagnostics",
    "src.real.unitree_r1d_interface": "src.real.r1d.unitree_r1d_interface",
    "src.real.diagnostics": "src.real.r1d.diagnostics",
    "src.real.diagnostics.records": "src.real.r1d.diagnostics.records",
    "src.real.diagnostics.evaluation": "src.real.r1d.diagnostics.evaluation",
    "src.real.diagnostics.writing": "src.real.r1d.diagnostics.writing",
}

# 新包内模块 import 期禁止出现的第三方/平台模块前缀（SDK 只允许函数内延迟 import）
_LAZY_ONLY_IMPORT_PREFIXES = ("unitree_sdk2py", "cyclonedds", "mujoco")
# 新包不得依赖的 RM65 机体实现（旧路径 facade 或新 rm65 子包都算）
_FORBIDDEN_RM65_MODULES = frozenset(
    {
        "src.real.config",
        "src.real.robot_interface",
        "src.real.fake_robot",
        "src.real.safety_monitor",
        "src.real.runner_factory",
        "src.real.real_runner",
        "src.real.robot_executor",
        "src.real.safety_adapter",
        "src.real.torque_to_position",
        "src.real.replay_pipeline",
    }
)
_FORBIDDEN_RM65_PREFIXES = ("src.real.rm65", "src.real.trajectory_", "scripts")

# writing 模块的模块级 import 白名单（纯数据层 + 标准库；见门禁测试）
_WRITING_EXPECTED_IMPORTS = frozenset(
    {
        "__future__",
        "collections.abc",
        "csv",
        "json",
        "numpy",
        "pathlib",
        "src.real.r1d.diagnostics.records",
        "src.real.r1d.r1d_types",
        "typing",
    }
)

# writing 禁止的时钟/Git/驱动/网络/SDK 依赖（与门禁测试同语义，逐条保留）
_WRITING_FORBIDDEN_MODULES = frozenset(
    {
        "datetime",
        "git",
        "socket",
        "subprocess",
        "time",
        "unitree_sdk2py",
        "cyclonedds",
        "src.real.r1d.r1d_diagnostics",
        "src.real.r1d.unitree_r1d_interface",
        "src.real.unitree_r1d_interface",
    }
)


def _defined_names(source: str) -> set[str]:
    """AST 收集模块顶层定义/赋值名（不执行模块体）。"""
    tree = ast.parse(source)
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


def _module_imports(source: str) -> set[str]:
    """AST 收集模块级（含函数内）``import``/``from ... import`` 的模块名。"""
    tree = ast.parse(source)
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def _top_level_imports(source: str) -> set[str]:
    """AST 只收集模块顶层 import 目标（不含函数内延迟 import）。"""
    tree = ast.parse(source)
    modules: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def _top_level_defined_classes_and_functions(source: str) -> set[str]:
    """AST 收集模块顶层函数/类名（用于 ``__module__`` 可追溯检查）。"""
    tree = ast.parse(source)
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    }


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    """在仓库根以独立子进程执行代码（隔离 import 缓存，避免假阳性）。"""
    env = {**os.environ, "PYTHONPATH": str(_REPO_ROOT)}
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(_REPO_ROOT),
        timeout=_PYTHON_TIMEOUT_S,
        check=False,
    )


@pytest.mark.parametrize(
    ("legacy_name", "new_name"),
    sorted(_MODULE_MAP.items()),
    ids=sorted(_MODULE_MAP),
)
def test_legacy_facade_forwards_same_objects(
    legacy_name: str, new_name: str
) -> None:
    """旧路径每个符号与新实现同对象（facade 不复制、不重新计算常量）。"""
    legacy = importlib.import_module(legacy_name)
    new = importlib.import_module(new_name)

    # 新实现顶层定义（含 ``__all__`` 里重导出的公开符号）必须全部出现在 facade。
    # ``__all__`` 是字面量列表，facade 为满足排序规则会重建同内容列表，故不要求
    # 列表对象同一（内容等价由文件末尾断言），只要求其中符号逐个同对象。
    expected = _defined_names(inspect.getsource(new)) - {"__all__"}
    expected.update(getattr(new, "__all__", ()))
    for name in sorted(expected):
        assert hasattr(legacy, name), f"{legacy_name} 缺少符号 {name}"
        assert getattr(legacy, name) is getattr(new, name), (
            f"{legacy_name}.{name} 与新实现不是同一对象"
        )

    # facade 命名空间的每个非 dunder 名字都必须转发到新实现同一对象；
    # 包 facade 的子模块属性（records/evaluation/writing）是旧路径 facade 模块
    # 对象本身，按定义不可能与新包子模块同对象，由各自模块用例单独覆盖。
    for name, legacy_object in vars(legacy).items():
        if name.startswith("__") and name.endswith("__"):
            continue
        if isinstance(legacy_object, ModuleType):
            continue
        assert hasattr(new, name), f"{new_name} 缺少 facade 转发的 {name}"
        assert getattr(new, name) is legacy_object, (
            f"{legacy_name}.{name} 不是新实现的转发（疑似复制实现）"
        )

    if hasattr(new, "__all__"):
        # ``__all__`` 是声明式字面量：facade 为满足排序规则会重建同内容列表，
        # 因此比较集合内容（符号逐个同对象已在上方断言），不要求列表对象/顺序相同。
        assert set(legacy.__all__) == set(new.__all__)


@pytest.mark.parametrize(
    ("legacy_name", "new_name"),
    sorted(_MODULE_MAP.items()),
    ids=sorted(_MODULE_MAP),
)
def test_legacy_symbols_module_attr_points_to_new_package(
    legacy_name: str, new_name: str
) -> None:
    """旧路径取到的函数/类 ``__module__`` 指向新实现模块（可追溯）。"""
    legacy = importlib.import_module(legacy_name)
    new = importlib.import_module(new_name)
    defined = _top_level_defined_classes_and_functions(inspect.getsource(new))
    for name in sorted(defined):
        assert getattr(new, name).__module__ == new_name, (
            f"{new_name}.{name} 的 __module__ 异常"
        )
        assert getattr(legacy, name).__module__ == new_name, (
            f"{legacy_name}.{name} 的 __module__ 未指向新包"
        )
    if defined:
        return
    # 纯重导出模块（包 __init__）没有自身 def/class：要求仍暴露 __all__，
    # 其符号同一性由用例 1 逐符号覆盖。
    assert hasattr(new, "__all__"), f"{new_name} 既无顶层 def 也无 __all__"


@pytest.mark.parametrize(
    "legacy_name",
    sorted(_MODULE_MAP),
    ids=sorted(_MODULE_MAP),
)
def test_legacy_facade_has_no_second_implementation(legacy_name: str) -> None:
    """facade 只有转发：AST 内无 class/def，无 ``import *``，来源限新包。"""
    legacy = importlib.import_module(legacy_name)
    tree = ast.parse(inspect.getsource(legacy))
    for node in ast.walk(tree):
        assert not isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
        ), f"{legacy_name} 内出现实现定义"
        if isinstance(node, ast.Import | ast.ImportFrom):
            assert not any(alias.name == "*" for alias in node.names), (
                f"{legacy_name} 使用了 import *"
            )
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            assert module == "__future__" or module.startswith("src.real.r1d"), (
                f"{legacy_name} 从非新包位置导入：{module}"
            )


def test_package_init_does_not_aggregate_submodules() -> None:
    """``src.real.r1d`` 包 ``__init__`` 只写职责说明，不聚合再导出（防环）。"""
    init_path = _REPO_ROOT / "src" / "real" / "r1d" / "__init__.py"
    tree = ast.parse(init_path.read_text(encoding="utf-8"))
    assert len(tree.body) == 1, "包 __init__ 只允许一个模块 docstring"
    assert isinstance(tree.body[0], ast.Expr), tree.body[0]
    assert isinstance(tree.body[0].value, ast.Constant)
    assert isinstance(tree.body[0].value.value, str)
    package: ModuleType = importlib.import_module("src.real.r1d")
    assert package.__doc__ is not None and "R1D" in package.__doc__


def test_new_package_import_has_no_side_effects() -> None:
    """新包（含旧 facade 路径）import 后无 SDK/MuJoCo/线程/DDS 副作用。"""
    code = (
        "import sys\n"
        "import threading\n"
        "import src.real.r1d\n"
        "import src.real.r1d.r1d_factory\n"
        "import src.real.r1d.r1d_diagnostics\n"
        "import src.real.r1d.unitree_r1d_interface\n"
        "import src.real.r1d.diagnostics\n"
        "import src.real.r1d_transport\n"
        "import src.real.r1d_diagnostics\n"
        "banned = [m for m in sys.modules\n"
        "          if m == 'unitree_sdk2py' or m.startswith('unitree_sdk2py.')\n"
        "          or m == 'cyclonedds' or m.startswith('cyclonedds.')\n"
        "          or m == 'mujoco' or m.startswith('mujoco.')]\n"
        "assert not banned, banned\n"
        "assert threading.active_count() == 1, threading.enumerate()\n"
        "print('MIGRATION_PURE_OK')\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, f"stderr={result.stderr}"
    assert "MIGRATION_PURE_OK" in result.stdout


def test_new_package_source_has_no_forbidden_imports() -> None:
    """新包源文件不依赖 RM65/scripts；SDK/MuJoCo 只允许函数内延迟 import。"""
    package_root = _REPO_ROOT / "src" / "real" / "r1d"
    sources = sorted(package_root.rglob("*.py"))
    assert sources, f"未找到新包源文件：{package_root}"
    for path in sources:
        source = path.read_text(encoding="utf-8")
        relative = path.relative_to(_REPO_ROOT)
        imports = _module_imports(source)
        for module in imports:
            assert module not in _FORBIDDEN_RM65_MODULES, (
                f"{relative} 依赖 RM65 实现模块 {module}"
            )
            assert not module.startswith(_FORBIDDEN_RM65_PREFIXES), (
                f"{relative} 依赖被禁止模块 {module}"
            )
        # SDK/MuJoCo 只允许函数内延迟 import（r1d_transport._load_sdk_bundle）
        for module in _top_level_imports(source):
            assert not module.startswith(_LAZY_ONLY_IMPORT_PREFIXES), (
                f"{relative} 在模块顶层 import {module}（破坏懒加载）"
            )


def test_git_commit_sha_matches_repository_head() -> None:
    """``_git_commit_sha()`` 的仓库根定位（src/real/r1d 上三级）正确。"""
    from src.real.r1d.r1d_diagnostics import _git_commit_sha

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=_PYTHON_TIMEOUT_S,
        check=False,
    )
    assert head.returncode == 0, head.stderr
    expected_sha = head.stdout.strip()
    assert len(expected_sha) == 40, expected_sha
    assert _git_commit_sha() == expected_sha


def test_writing_module_import_whitelist_semantics() -> None:
    """writing 新实现只 import 纯数据层；旧 facade 转发同一批对象与模块。"""
    new_writing = importlib.import_module("src.real.r1d.diagnostics.writing")
    legacy_writing = importlib.import_module("src.real.diagnostics.writing")
    new_source = inspect.getsource(new_writing)

    assert _module_imports(new_source) == _WRITING_EXPECTED_IMPORTS
    assert not (_module_imports(new_source) & _WRITING_FORBIDDEN_MODULES)
    # 实现内部以模块属性方式调用（测试按旧路径字符串 patch csv/np/json 的前提）
    assert "csv.writer(" in new_source
    assert "np.savez(" in new_source
    assert "json.dump(" in new_source
    # 旧 facade 暴露同一 csv/np/json 模块对象，字符串 patch 可落到共享对象
    for module_name in ("csv", "json", "np"):
        assert getattr(legacy_writing, module_name) is getattr(
            new_writing, module_name
        )
    assert legacy_writing.build_summary is new_writing.build_summary
    assert legacy_writing.write_raw_artifacts is new_writing.write_raw_artifacts
    assert legacy_writing.write_summary is new_writing.write_summary
