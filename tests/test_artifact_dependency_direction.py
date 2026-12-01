"""A1 产物依赖方向与导入顺序契约测试（S2）。

对应 ``artifacts-dependency-v1`` plan.md 的 S2 切片，覆盖：

* ``test_artifact_dependency_graph_is_acyclic``：静态收集 ``src/sim/artifacts``
  实现模块（types/transaction/encoding/config_codec/source_paths/serialization/
  dependencies/snapshot/validation/materialization/replay/consumer_io）的显式
  运行期导入边并断言无环；S1 改动前 ``serialization ↔ dependencies`` 必须构成
  红证据。
* ``test_foundations_do_not_import_high_layers``：encoding/config_codec/
  source_paths 不得向 transaction/dependencies/serialization/snapshot/validation/
  materialization/replay/consumer_io、旧 facade、``episode.execution`` 回边；
  dependencies 不得导入 serialization；不得从包聚合入口取重导出名；非字面量
  动态导入一律违规。
* ``test_dependency_scanner_examples``：在 ``tmp_path`` 造合成模块，验证扫描器
  对模块级/函数内/相对/聚合入口/动态字面量/TYPE_CHECKING 与 else 分支/
  非字面量动态导入/环检测的识别能力。
* ``test_artifact_import_orders``：独立子进程分别“第一个 import”三个基础模块、
  transaction、serialization、dependencies、consumer_io、旧 facade，断言导入
  成功、不提前加载旧 facade 与 ``episode.execution``，并执行配置往返与基础摘要。
* ``test_no_aggregate_reexport_edges``：真实实现模块不得从包聚合入口取重导出名。

静态 AST 分析只证明显式 import 结构，不能证明全部运行时行为；因此保留独立
子进程导入测试作为补充，非字面量动态导入一律报违规而不是静默放过。
"""

from __future__ import annotations

import ast
import importlib.util
import itertools
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARTIFACTS_DIR = ROOT / "src" / "sim" / "artifacts"
ARTIFACTS_PACKAGE = "src.sim.artifacts"
LEGACY_FACADE = "src.sim.episode_artifacts"
EXECUTION_MODULE = "src.sim.episode.execution"

# artifacts 实现模块（排除 __init__.py 聚合入口与 src/sim/episode_artifacts.py 旧 facade）。
IMPLEMENTATION_MODULES: tuple[str, ...] = (
    "types",
    "transaction",
    "encoding",
    "config_codec",
    "source_paths",
    "serialization",
    "dependencies",
    "snapshot",
    "validation",
    "materialization",
    "replay",
    "consumer_io",
)
FOUNDATION_MODULES: tuple[str, ...] = ("encoding", "config_codec", "source_paths")
# 基础模块运行时不得依赖的上层模块。README 合同明确包含 B2 ``transaction``
# （基础层不得 import 事务层）；``consumer_io`` 是依赖 transaction 的消费者侧
# 入口，属最上层，基础层同样不得反向依赖。
HIGH_LAYER_MODULES: tuple[str, ...] = (
    "dependencies",
    "serialization",
    "snapshot",
    "validation",
    "materialization",
    "replay",
    "transaction",
    "consumer_io",
)
# 所有实现模块（含基础模块）运行时都禁止依赖的包外入口。
# 旧实现对基础模块之外的高层模块漏检，E01/A01 改为全实现模块统一检查。
FORBIDDEN_EXTERNAL_TARGETS: frozenset[str] = frozenset(
    {LEGACY_FACADE, EXECUTION_MODULE}
)

_SHA256_ABC = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

# 子进程导入顺序契约：“第一个 import”的模块列表。
_FIRST_IMPORT_MODULES: tuple[str, ...] = (
    f"{ARTIFACTS_PACKAGE}.encoding",
    f"{ARTIFACTS_PACKAGE}.config_codec",
    f"{ARTIFACTS_PACKAGE}.source_paths",
    f"{ARTIFACTS_PACKAGE}.transaction",
    f"{ARTIFACTS_PACKAGE}.serialization",
    f"{ARTIFACTS_PACKAGE}.dependencies",
    f"{ARTIFACTS_PACKAGE}.consumer_io",
    LEGACY_FACADE,
)


@dataclass(frozen=True)
class ImportReference:
    """一条 import 引用（或字面量动态导入）的可定位记录。

    ``type_only`` 表示位于 ``TYPE_CHECKING`` 纯类型分支；``aggregate_name``
    表示从 ``src.sim.artifacts`` 包聚合入口导入的重导出名（非子模块）；
    ``imported_names`` 保留 ``from X import y`` 的 y，便于识别
    ``from src.sim.episode import execution`` 这类写法。
    """

    source: str
    target: str
    lineno: int
    statement: str
    type_only: bool = False
    aggregate_name: str | None = None
    imported_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class NonLiteralDynamicImport:
    """非字面量动态导入：静态分析无法解析目标，按规则一律报违规。"""

    source: str
    lineno: int
    statement: str
    type_only: bool


@dataclass(frozen=True)
class ModuleScan:
    """单个模块的扫描结果。"""

    module: str
    references: tuple[ImportReference, ...]
    non_literal_dynamic: tuple[NonLiteralDynamicImport, ...]


def _module_short_name(full_name: str) -> str:
    """取模块全名的最后一段（``src.sim.artifacts.serialization`` → ``serialization``）。"""
    return full_name.rsplit(".", 1)[-1]


def _artifact_module_short_name(target: str) -> str | None:
    """目标是 artifacts 子包内模块时返回短名；包聚合入口或外部模块返回 None。"""
    prefix = f"{ARTIFACTS_PACKAGE}."
    if not target.startswith(prefix):
        return None
    head = target[len(prefix):].split(".", 1)[0]
    return head or None


def _single_line(source: str, node: ast.AST) -> str:
    """提取节点源码并压成单行，失败信息里可直接定位语句。"""
    segment = ast.get_source_segment(source, node)
    text = segment if segment is not None else ast.unparse(node)
    return " ".join(text.split())[:200]


def _type_checking_aliases(tree: ast.Module) -> tuple[frozenset[str], frozenset[str]]:
    """收集模块内 ``TYPE_CHECKING`` 的本地名与 ``typing`` 模块别名。"""
    type_checking_names: set[str] = set()
    typing_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "typing":
                    typing_names.add(alias.asname or "typing")
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module == "typing"
            and node.level == 0
        ):
            for alias in node.names:
                if alias.name == "TYPE_CHECKING":
                    type_checking_names.add(alias.asname or "TYPE_CHECKING")
    return frozenset(type_checking_names), frozenset(typing_names)


def _is_type_checking_test(
    test: ast.expr,
    type_checking_names: AbstractSet[str],
    typing_names: AbstractSet[str],
) -> bool:
    """判断 if 条件是否为 TYPE_CHECKING 守卫（支持别名与 typing.TYPE_CHECKING）。"""
    if isinstance(test, ast.Name):
        return test.id in type_checking_names
    if isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING":
        return isinstance(test.value, ast.Name) and test.value.id in typing_names
    return False


def _iter_nodes_with_guard(
    node: ast.AST,
    *,
    type_only: bool,
    type_checking_names: AbstractSet[str],
    typing_names: AbstractSet[str],
) -> Iterator[tuple[ast.AST, bool]]:
    """深度优先遍历 AST，并标记节点是否位于 TYPE_CHECKING 的纯类型分支内。

    ``if TYPE_CHECKING:`` 的 body 标记为纯类型分支；其 ``else`` 分支仍是
    运行期代码，后续 import 继续计入运行期图。
    """
    yield node, type_only
    if (
        isinstance(node, ast.If)
        and not type_only
        and _is_type_checking_test(node.test, type_checking_names, typing_names)
    ):
        for child in node.body:
            yield from _iter_nodes_with_guard(
                child,
                type_only=True,
                type_checking_names=type_checking_names,
                typing_names=typing_names,
            )
        for child in node.orelse:
            yield from _iter_nodes_with_guard(
                child,
                type_only=False,
                type_checking_names=type_checking_names,
                typing_names=typing_names,
            )
        return
    for child in ast.iter_child_nodes(node):
        yield from _iter_nodes_with_guard(
            child,
            type_only=type_only,
            type_checking_names=type_checking_names,
            typing_names=typing_names,
        )


def _dynamic_import_names(tree: ast.Module) -> tuple[frozenset[str], frozenset[str]]:
    """收集 importlib 模块别名与 ``import_module`` 函数名（含 as 别名）。"""
    importlib_names: set[str] = {"importlib"}
    import_module_names: set[str] = {"import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_names.add(alias.asname or "importlib")
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module == "importlib"
            and node.level == 0
        ):
            for alias in node.names:
                if alias.name == "import_module":
                    import_module_names.add(alias.asname or "import_module")
    return frozenset(importlib_names), frozenset(import_module_names)


def _dynamic_import_kind(
    call: ast.Call,
    importlib_names: AbstractSet[str],
    import_module_names: AbstractSet[str],
) -> str | None:
    """识别 ``importlib.import_module(...)`` / ``__import__(...)`` 调用。"""
    func = call.func
    if isinstance(func, ast.Name):
        if func.id == "__import__":
            return "__import__"
        if func.id in import_module_names:
            return "import_module"
        return None
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id in importlib_names
    ):
        return "import_module"
    return None


def _literal_dynamic_target(call: ast.Call) -> str | None:
    """动态导入首参是字符串字面量时返回模块名，否则返回 None。"""
    if not call.args:
        return None
    first = call.args[0]
    if isinstance(first, ast.Constant) and isinstance(first.value, str):
        return first.value
    return None


def _literal_import_package(call: ast.Call) -> str | None:
    """取 ``import_module`` 的 package 字面量（第二位置参数或 ``package=``）。

    package 不是字符串字面量时返回 None，由调用方按不可静态解析处理。
    """
    if len(call.args) >= 2:
        second = call.args[1]
        if isinstance(second, ast.Constant) and isinstance(second.value, str):
            return second.value
        return None
    for keyword in call.keywords:
        if (
            keyword.arg == "package"
            and isinstance(keyword.value, ast.Constant)
            and isinstance(keyword.value.value, str)
        ):
            return keyword.value.value
    return None


def _resolve_literal_dynamic_target(call: ast.Call, kind: str) -> str | None:
    """解析动态导入的首参字面量目标；相对 ``import_module`` 做有限解析。

    只处理 ``importlib.import_module`` 首参为字符串字面量且以 ``.`` 开头的
    有限相对形式：package 取自第二位置参数或 ``package=`` 关键字且必须是
    字符串字面量，再用 ``importlib.util.resolve_name`` 解析成绝对模块名。
    package 缺失、非字面量或解析失败（如越过顶层包）时返回 None，调用方
    按现有“不可静态解析的动态导入”规则报违规，而不是静默保留相对名。
    """
    literal_target = _literal_dynamic_target(call)
    if literal_target is None:
        return None
    if kind != "import_module" or not literal_target.startswith("."):
        return literal_target
    package = _literal_import_package(call)
    if package is None:
        return None
    try:
        return importlib.util.resolve_name(literal_target, package)
    except (ImportError, TypeError, ValueError):
        return None


def _resolve_relative_module(module: str, level: int, target: str | None) -> str:
    """把相对导入解析为绝对模块名；越界时返回空串。"""
    parts = module.split(".")
    if level <= 0 or level >= len(parts):
        return ""
    base_parts = parts[: len(parts) - level]
    if target:
        base_parts = [*base_parts, *target.split(".")]
    return ".".join(base_parts)


def _collect_import_targets(
    node: ast.Import | ast.ImportFrom,
    module: str,
    known_artifact_modules: AbstractSet[str],
) -> list[tuple[str, str | None, tuple[str, ...]]]:
    """解析 import 语句，返回 ``(目标模块全名, 聚合重导出名, 导入名列表)``。

    处理绝对/相对导入、``from pkg import child``（child 为 artifacts 子模块时
    记为子模块边，否则记为聚合重导出名）以及函数/类内 import。
    """
    targets: list[tuple[str, str | None, tuple[str, ...]]] = []
    if isinstance(node, ast.Import):
        for alias in node.names:
            targets.append((alias.name, None, ()))
        return targets

    imported_names = tuple(alias.name for alias in node.names)
    if node.level:
        base = _resolve_relative_module(module, node.level, node.module)
        if not base:
            return []
        if node.module is None:
            for alias in node.names:
                if alias.name in known_artifact_modules and base == ARTIFACTS_PACKAGE:
                    targets.append((f"{base}.{alias.name}", None, (alias.name,)))
                else:
                    aggregate = alias.name if base == ARTIFACTS_PACKAGE else None
                    targets.append((base, aggregate, (alias.name,)))
        else:
            targets.append((base, None, imported_names))
        return targets

    base = node.module or ""
    if base == ARTIFACTS_PACKAGE:
        for alias in node.names:
            if alias.name in known_artifact_modules:
                targets.append((f"{base}.{alias.name}", None, (alias.name,)))
            else:
                targets.append((base, alias.name, (alias.name,)))
    else:
        targets.append((base, None, imported_names))
    return targets


def scan_source(source: str, module: str) -> ModuleScan:
    """扫描单个模块源码，返回显式 import 引用与非字面量动态导入。"""
    tree = ast.parse(source, filename=f"<{module}>")
    type_checking_names, typing_names = _type_checking_aliases(tree)
    importlib_names, import_module_names = _dynamic_import_names(tree)
    references: list[ImportReference] = []
    non_literal_dynamic: list[NonLiteralDynamicImport] = []
    for node, type_only in _iter_nodes_with_guard(
        tree,
        type_only=False,
        type_checking_names=type_checking_names,
        typing_names=typing_names,
    ):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            statement = _single_line(source, node)
            for target, aggregate_name, imported_names in _collect_import_targets(
                node, module, frozenset(IMPLEMENTATION_MODULES)
            ):
                references.append(
                    ImportReference(
                        source=module,
                        target=target,
                        lineno=node.lineno,
                        statement=statement,
                        type_only=type_only,
                        aggregate_name=aggregate_name,
                        imported_names=imported_names,
                    )
                )
        elif isinstance(node, ast.Call):
            kind = _dynamic_import_kind(node, importlib_names, import_module_names)
            if kind is None:
                continue
            statement = _single_line(source, node)
            literal_target = _resolve_literal_dynamic_target(node, kind)
            if literal_target is None:
                non_literal_dynamic.append(
                    NonLiteralDynamicImport(
                        source=module,
                        lineno=node.lineno,
                        statement=statement,
                        type_only=type_only,
                    )
                )
            else:
                references.append(
                    ImportReference(
                        source=module,
                        target=literal_target,
                        lineno=node.lineno,
                        statement=statement,
                        type_only=type_only,
                    )
                )
    return ModuleScan(
        module=module,
        references=tuple(references),
        non_literal_dynamic=tuple(non_literal_dynamic),
    )


def scan_module_file(path: Path, module: str | None = None) -> ModuleScan:
    """读取并扫描模块文件；``module`` 缺省时按 artifacts 包名推导。"""
    resolved_module = module or f"{ARTIFACTS_PACKAGE}.{path.stem}"
    return scan_source(path.read_text(encoding="utf-8"), resolved_module)


def scan_artifact_package(artifacts_dir: Path = ARTIFACTS_DIR) -> dict[str, ModuleScan]:
    """扫描 artifacts 目录下已存在的实现模块（缺失文件跳过，由检查函数报红）。"""
    scans: dict[str, ModuleScan] = {}
    for name in IMPLEMENTATION_MODULES:
        path = artifacts_dir / f"{name}.py"
        if path.is_file():
            scans[name] = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.{name}")
    return scans


def build_runtime_graph(
    scans: Mapping[str, ModuleScan],
    modules: Sequence[str] = IMPLEMENTATION_MODULES,
) -> dict[str, tuple[str, ...]]:
    """构建实现模块短名之间的运行期导入图。

    只保留运行期边：TYPE_CHECKING 纯类型分支与包聚合重导出名不计入图。
    """
    module_set = set(modules)
    edges: dict[str, set[str]] = {name: set() for name in modules}
    for key, scan in scans.items():
        source = key if key in module_set else _module_short_name(scan.module)
        if source not in edges:
            continue
        for reference in scan.references:
            if reference.type_only or reference.aggregate_name is not None:
                continue
            target = _artifact_module_short_name(reference.target)
            if target in module_set:
                edges[source].add(target)
    return {name: tuple(sorted(targets)) for name, targets in edges.items()}


def find_import_cycles(graph: Mapping[str, Sequence[str]]) -> list[list[str]]:
    """用三色 DFS 检测有向图环，返回闭合环路径列表（首尾节点相同）。"""
    color: dict[str, int] = {node: 0 for node in graph}
    stack: list[str] = []
    cycles: list[list[str]] = []
    seen: set[tuple[str, ...]] = set()

    def visit(node: str) -> None:
        color[node] = 1
        stack.append(node)
        for next_node in graph.get(node, ()):
            if next_node not in color:
                color[next_node] = 0
            if color[next_node] == 0:
                visit(next_node)
            elif color[next_node] == 1:
                cycle = stack[stack.index(next_node):] + [next_node]
                key = tuple(cycle)
                if key not in seen:
                    seen.add(key)
                    cycles.append(cycle)
        stack.pop()
        color[node] = 2

    for node in graph:
        if color[node] == 0:
            visit(node)
    return cycles


def _format_cycles(
    cycles: Sequence[Sequence[str]],
    scans: Mapping[str, ModuleScan],
) -> str:
    """把环格式化为带模块与行号的失败信息，便于直接定位源码。"""
    blocks: list[str] = []
    for cycle in cycles:
        details: list[str] = []
        for source, target in itertools.pairwise(cycle):
            scan = scans.get(source)
            linenos = [
                str(reference.lineno)
                for reference in (scan.references if scan is not None else ())
                if not reference.type_only
                and reference.aggregate_name is None
                and _artifact_module_short_name(reference.target) == target
            ]
            location = (
                f"{source}.py:{','.join(linenos)}" if linenos else f"{source}.py"
            )
            details.append(f"{source} -> {target}（{location}）")
        blocks.append("环路径：" + " -> ".join(cycle) + "\n  边定位：" + "；".join(details))
    return "\n".join(blocks)


def _aggregate_reexport_names() -> frozenset[str]:
    """读取 artifacts 包 ``__init__`` 从子模块重导出的名字集合。"""
    path = ARTIFACTS_DIR / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            f"{ARTIFACTS_PACKAGE}."
        ):
            for alias in node.names:
                names.add(alias.asname or alias.name)
    return frozenset(names)


def _forbidden_external_target(
    reference: ImportReference,
    forbidden: AbstractSet[str],
) -> str | None:
    """判断引用是否指向被禁止的包外模块（含 ``from pkg import child`` 形式）。"""
    if reference.target in forbidden:
        return reference.target
    if reference.target == "src.sim.episode" and "execution" in reference.imported_names:
        return EXECUTION_MODULE
    if reference.target == "src.sim" and "episode_artifacts" in reference.imported_names:
        return LEGACY_FACADE
    return None


def _aggregate_import_violation(
    module: str,
    reference: ImportReference,
    aggregate_names: AbstractSet[str],
) -> str | None:
    """判断一条引用是否经包聚合入口导入名称；违规时返回可直接定位的描述。

    ``aggregate_names`` 为 ``artifacts/__init__.py`` 从子模块重导出的名字集合。
    另外 ``from src.sim.artifacts import *`` 记 ``aggregate_name == "*"``，
    它不在重导出名集合中，但同样无法静态确认导入名，按违规拒绝。
    """
    if reference.aggregate_name is None:
        return None
    if reference.aggregate_name == "*":
        return (
            f"{module}.py:{reference.lineno} 从包聚合入口 star import，"
            f"无法静态确认导入名：{reference.statement}"
        )
    if reference.aggregate_name in aggregate_names:
        return (
            f"{module}.py:{reference.lineno} 从包聚合入口取重导出名 "
            f"{reference.aggregate_name!r}：{reference.statement}"
        )
    return None


def _collect_dependency_violations(
    scans: Mapping[str, ModuleScan],
    aggregate_names: AbstractSet[str],
) -> list[str]:
    """检查依赖方向约束，返回违规描述列表（空列表表示通过）。

    覆盖包聚合入口导入、所有实现模块（含基础模块）的包外禁入入口、
    基础模块向高层模块回边、dependencies 回边 serialization，以及不可
    静态解析的动态导入。
    """
    violations: list[str] = []
    for module, scan in scans.items():
        for reference in scan.references:
            if reference.type_only:
                continue
            location = f"{module}.py:{reference.lineno}"
            aggregate_violation = _aggregate_import_violation(
                module, reference, aggregate_names
            )
            if aggregate_violation is not None:
                violations.append(aggregate_violation)
                continue
            if reference.aggregate_name is not None:
                continue
            if reference.target == ARTIFACTS_PACKAGE:
                violations.append(
                    f"{location} 直接 import 包聚合入口：{reference.statement}"
                )
                continue
            short_name = _artifact_module_short_name(reference.target)
            # 包外禁入入口对所有实现模块生效（不只在基础模块分支内），
            # 运行期引用（含函数内/相对/字面量动态导入）统一受检。
            forbidden = _forbidden_external_target(
                reference, FORBIDDEN_EXTERNAL_TARGETS
            )
            if forbidden is not None:
                violations.append(
                    f"{location} 实现模块依赖被禁止入口 {forbidden!r}："
                    f"{reference.statement}"
                )
                continue
            if (
                module in FOUNDATION_MODULES
                and short_name in HIGH_LAYER_MODULES
            ):
                violations.append(
                        f"{location} 基础模块向高层模块回边 {reference.target!r}："
                        f"{reference.statement}"
                    )
            if module == "dependencies" and short_name == "serialization":
                violations.append(
                    f"{location} dependencies 仍导入 serialization："
                    f"{reference.statement}"
                )
        for dynamic in scan.non_literal_dynamic:
            if dynamic.type_only:
                continue
            violations.append(
                f"{module}.py:{dynamic.lineno} 非字面量动态导入无法静态验证，"
                f"按规则一律违规：{dynamic.statement}"
            )
    return violations


def _collect_aggregate_violations(
    scans: Mapping[str, ModuleScan],
    aggregate_names: AbstractSet[str],
) -> list[str]:
    """检查真实/合成模块是否经包聚合入口导入名称，返回违规描述列表。"""
    violations: list[str] = []
    for module, scan in scans.items():
        for reference in scan.references:
            if reference.type_only:
                continue
            violation = _aggregate_import_violation(module, reference, aggregate_names)
            if violation is not None:
                violations.append(violation)
    return violations


def test_artifact_dependency_graph_is_acyclic() -> None:
    """artifacts 实现模块的显式运行期导入图必须无环。"""
    scans = scan_artifact_package()
    graph = build_runtime_graph(scans)

    unexpected_files = sorted(
        path.stem
        for path in ARTIFACTS_DIR.glob("*.py")
        if path.stem not in IMPLEMENTATION_MODULES and path.stem != "__init__"
    )
    assert not unexpected_files, (
        "artifacts 目录出现未纳管模块文件（依赖方向检查未覆盖）："
        + ", ".join(unexpected_files)
    )

    cycles = find_import_cycles(graph)
    assert not cycles, (
        "artifacts 实现模块存在显式运行期导入环"
        "（S1 改动前 serialization ↔ dependencies 预期红）：\n"
        + _format_cycles(cycles, scans)
        + "\n完整运行期导入图："
        + repr(graph)
    )


def test_foundations_do_not_import_high_layers() -> None:
    """基础模块不得向高层回边；dependencies 不得回边 serialization。"""
    scans = scan_artifact_package()
    missing = [name for name in FOUNDATION_MODULES if name not in scans]
    assert not missing, (
        "缺少基础模块文件（S1 尚未完成时预期红）："
        + ", ".join(f"{ARTIFACTS_PACKAGE}.{name}" for name in missing)
        + f"；扫描目录：{ARTIFACTS_DIR}"
    )

    aggregate_names = _aggregate_reexport_names()
    violations = _collect_dependency_violations(scans, aggregate_names)

    assert not violations, "依赖方向违规：\n" + "\n".join(
        f"- {violation}" for violation in violations
    )


def _write_synthetic_module(
    tmp_path: Path,
    filename: str,
    source: str,
) -> Path:
    """在 tmp_path 写一个合成模块文件并返回路径。"""
    path = tmp_path / filename
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    return path


def test_dependency_scanner_examples(tmp_path: Path) -> None:
    """用合成模块验证扫描器对各类 import 形式与环检测的识别能力。"""
    # 1) 模块级回边：from pkg import submodule 与 from submodule import name。
    path = _write_synthetic_module(
        tmp_path,
        "module_level.py",
        """
        from src.sim.artifacts import serialization
        from src.sim.artifacts.serialization import _sha256_bytes
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.dependencies")
    runtime_graph = build_runtime_graph({scan.module: scan})
    assert runtime_graph[_module_short_name(scan.module)] == ("serialization",)

    # 2) 函数内回边（延迟导入）同样构成运行期边。
    path = _write_synthetic_module(
        tmp_path,
        "function_level.py",
        """
        def build_payload():
            from src.sim.artifacts.serialization import build_episode_payload
            return build_episode_payload
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.dependencies")
    assert any(
        not reference.type_only
        and _artifact_module_short_name(reference.target) == "serialization"
        for reference in scan.references
    )
    assert scan.references[0].lineno == 3

    # 3) 相对导入：from . import X / from .X import y / from . import 重导出名。
    path = _write_synthetic_module(
        tmp_path,
        "relative_imports.py",
        """
        from . import serialization
        from .serialization import _read_json
        from . import config_to_dict
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.dependencies")
    assert [reference.target for reference in scan.references] == [
        f"{ARTIFACTS_PACKAGE}.serialization",
        f"{ARTIFACTS_PACKAGE}.serialization",
        ARTIFACTS_PACKAGE,
    ]
    assert [reference.aggregate_name for reference in scan.references if reference.aggregate_name] == [
        "config_to_dict"
    ]

    # 4) 聚合入口：子模块导入算模块边，重导出名单独记录（可判违规）。
    path = _write_synthetic_module(
        tmp_path,
        "aggregate_entry.py",
        """
        from src.sim.artifacts import serialization
        from src.sim.artifacts import config_from_dict
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.snapshot")
    submodule_reference, reexport_reference = scan.references
    assert submodule_reference.target == f"{ARTIFACTS_PACKAGE}.serialization"
    assert submodule_reference.aggregate_name is None
    assert reexport_reference.target == ARTIFACTS_PACKAGE
    assert reexport_reference.aggregate_name == "config_from_dict"
    assert _artifact_module_short_name(reexport_reference.target) is None

    # 5) 字面量动态导入：importlib.import_module(...) 与 __import__(...)。
    path = _write_synthetic_module(
        tmp_path,
        "dynamic_literal.py",
        """
        import importlib
        importlib.import_module("src.sim.artifacts.serialization")
        __import__("src.sim.artifacts.dependencies")
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.replay")
    dynamic_targets = [
        reference.target
        for reference in scan.references
        if not reference.type_only and reference.target.startswith(f"{ARTIFACTS_PACKAGE}.")
    ]
    assert dynamic_targets == [
        f"{ARTIFACTS_PACKAGE}.serialization",
        f"{ARTIFACTS_PACKAGE}.dependencies",
    ]
    assert not scan.non_literal_dynamic

    # 6) TYPE_CHECKING（含别名）只记类型边；else 分支仍算运行期边。
    path = _write_synthetic_module(
        tmp_path,
        "type_checking.py",
        """
        from __future__ import annotations

        import typing as t
        from typing import TYPE_CHECKING

        if TYPE_CHECKING:
            from src.sim.artifacts.serialization import build_episode_payload
        else:
            from src.sim.artifacts.dependencies import _assets_section

        if t.TYPE_CHECKING:
            from src.sim.artifacts.replay import build_replay_bundle
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.snapshot")
    type_only_targets = [
        reference.target for reference in scan.references if reference.type_only
    ]
    runtime_artifact_targets = [
        reference.target
        for reference in scan.references
        if not reference.type_only
        and reference.target.startswith(f"{ARTIFACTS_PACKAGE}.")
    ]
    assert type_only_targets == [
        f"{ARTIFACTS_PACKAGE}.serialization",
        f"{ARTIFACTS_PACKAGE}.replay",
    ]
    assert runtime_artifact_targets == [f"{ARTIFACTS_PACKAGE}.dependencies"]
    runtime_graph = build_runtime_graph({scan.module: scan})
    assert runtime_graph[_module_short_name(scan.module)] == ("dependencies",)

    # 7) 非字面量动态导入：无法静态解析，必须单独报违规。
    path = _write_synthetic_module(
        tmp_path,
        "dynamic_non_literal.py",
        """
        import importlib
        module_name = "src.sim.artifacts.serialization"
        importlib.import_module(module_name)
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.replay")
    assert len(scan.non_literal_dynamic) == 1
    dynamic = scan.non_literal_dynamic[0]
    assert "import_module(module_name)" in dynamic.statement
    assert dynamic.type_only is False
    assert not [
        reference
        for reference in scan.references
        if not reference.type_only
        and reference.target.startswith(f"{ARTIFACTS_PACKAGE}.")
    ]

    # 8) 环检测：合成 serialization ↔ dependencies 环必须被报告；无环返回空。
    cycle_graph = {
        "serialization": ("dependencies",),
        "dependencies": ("serialization",),
        "types": (),
    }
    cycles = find_import_cycles(cycle_graph)
    assert len(cycles) == 1
    assert cycles[0][0] == cycles[0][-1]
    assert set(cycles[0]) == {"serialization", "dependencies"}
    assert find_import_cycles({"a": ("b",), "b": ("c",), "c": ()}) == []


def test_relative_dynamic_import_examples(tmp_path: Path) -> None:
    """相对字面量动态导入按 package 有限解析为绝对目标并参与环/回边判定。"""
    # 1) package 为第二位置参数：dependencies → serialization 生成模块边。
    path = _write_synthetic_module(
        tmp_path,
        "relative_dynamic_positional.py",
        """
        import importlib
        importlib.import_module(".serialization", "src.sim.artifacts")
        """,
    )
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.dependencies")
    assert [
        reference.target
        for reference in scan.references
        if reference.target.startswith(f"{ARTIFACTS_PACKAGE}.")
    ] == [f"{ARTIFACTS_PACKAGE}.serialization"]
    assert not scan.non_literal_dynamic
    runtime_graph = build_runtime_graph({scan.module: scan})
    assert runtime_graph["dependencies"] == ("serialization",)

    # 2) package= 关键字写法同样解析为绝对目标。
    path = _write_synthetic_module(
        tmp_path,
        "relative_dynamic_keyword.py",
        """
        from importlib import import_module
        import_module(".serialization", package="src.sim.artifacts")
        """,
    )
    keyword_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.encoding")
    assert [
        reference.target
        for reference in keyword_scan.references
        if reference.target.startswith(f"{ARTIFACTS_PACKAGE}.")
    ] == [f"{ARTIFACTS_PACKAGE}.serialization"]
    assert not keyword_scan.non_literal_dynamic

    # 3) 多级相对名沿用 importlib.util.resolve_name 的有限解析语义。
    path = _write_synthetic_module(
        tmp_path,
        "relative_dynamic_multi_dot.py",
        """
        import importlib
        importlib.import_module(
            "..serialization", "src.sim.artifacts.dependencies"
        )
        """,
    )
    multi_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.dependencies")
    assert [
        reference.target
        for reference in multi_scan.references
        if reference.target.startswith(f"{ARTIFACTS_PACKAGE}.")
    ] == [f"{ARTIFACTS_PACKAGE}.serialization"]

    # 4) 合成 serialization 反向依赖 dependencies 后，依赖图能判出环。
    path = _write_synthetic_module(
        tmp_path,
        "serialization_back_edge.py",
        """
        from . import dependencies
        """,
    )
    serialization_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.serialization")
    graph = build_runtime_graph(
        {scan.module: scan, serialization_scan.module: serialization_scan}
    )
    assert graph["dependencies"] == ("serialization",)
    assert graph["serialization"] == ("dependencies",)
    cycles = find_import_cycles(graph)
    assert len(cycles) == 1
    assert set(cycles[0]) == {"dependencies", "serialization"}


def test_relative_dynamic_import_unresolvable(tmp_path: Path) -> None:
    """相对动态导入的 package 缺失/非字面量/越界时按不可解析动态导入报违规。"""
    cases: tuple[tuple[str, str], ...] = (
        (
            "missing_package.py",
            'import importlib\nimportlib.import_module(".serialization")\n',
        ),
        (
            "non_literal_package_positional.py",
            (
                'import importlib\npackage = "src.sim.artifacts"\n'
                'importlib.import_module(".serialization", package)\n'
            ),
        ),
        (
            "non_literal_package_keyword.py",
            (
                'import importlib\npackage = "src.sim.artifacts"\n'
                'importlib.import_module(".serialization", package=package)\n'
            ),
        ),
        (
            "beyond_top_level.py",
            (
                'import importlib\n'
                'importlib.import_module("....serialization", "src.sim.artifacts")\n'
            ),
        ),
        (
            "non_literal_target.py",
            (
                'import importlib\nname = ".serialization"\n'
                'importlib.import_module(name, "src.sim.artifacts")\n'
            ),
        ),
    )
    aggregate_names = _aggregate_reexport_names()
    for filename, source in cases:
        path = _write_synthetic_module(tmp_path, filename, source)
        scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.dependencies")
        unresolved_targets = [
            reference.target
            for reference in scan.references
            if reference.target.startswith(".")
            or reference.target.startswith(f"{ARTIFACTS_PACKAGE}.")
        ]
        assert not unresolved_targets, f"{filename}：{unresolved_targets}"
        assert len(scan.non_literal_dynamic) == 1, (
            f"{filename}：{scan.non_literal_dynamic}"
        )
        violations = _collect_dependency_violations(
            {_module_short_name(scan.module): scan}, aggregate_names
        )
        assert len(violations) == 1, f"{filename}：{violations}"
        assert "非字面量动态导入无法静态验证" in violations[0]


def test_relative_dynamic_import_direction_is_rejected(tmp_path: Path) -> None:
    """相对动态导入生成的依赖边必须被生产依赖方向检查拒绝。"""
    aggregate_names = _aggregate_reexport_names()

    # dependencies 相对动态导入 serialization：违反“dependencies 不回边”。
    path = _write_synthetic_module(
        tmp_path,
        "dynamic_dependencies_to_serialization.py",
        """
        import importlib
        importlib.import_module(".serialization", "src.sim.artifacts")
        """,
    )
    dependencies_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.dependencies")
    violations = _collect_dependency_violations(
        {_module_short_name(dependencies_scan.module): dependencies_scan},
        aggregate_names,
    )
    assert len(violations) == 1, violations
    assert "dependencies 仍导入 serialization" in violations[0]

    # encoding 相对动态导入 serialization：违反“基础模块不得向高层回边”。
    path = _write_synthetic_module(
        tmp_path,
        "dynamic_foundation_to_high_layer.py",
        '''
        import importlib
        importlib.import_module(".serialization", package="src.sim.artifacts")
        ''',
    )
    foundation_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.encoding")
    violations = _collect_dependency_violations(
        {_module_short_name(foundation_scan.module): foundation_scan},
        aggregate_names,
    )
    assert len(violations) == 1, violations
    assert "基础模块向高层模块回边" in violations[0]


def test_aggregate_star_import_is_rejected(tmp_path: Path) -> None:
    """聚合入口 star import 被记录，并被聚合入口约束真实拒绝（不是仅记录）。"""
    aggregate_names = _aggregate_reexport_names()
    assert "*" not in aggregate_names

    # 1) 绝对形式 from src.sim.artifacts import *：记录 + 生产检查拒绝。
    path = _write_synthetic_module(
        tmp_path,
        "aggregate_star_absolute.py",
        """
        from src.sim.artifacts import *
        """,
    )
    absolute_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.snapshot")
    assert len(absolute_scan.references) == 1
    reference = absolute_scan.references[0]
    assert reference.target == ARTIFACTS_PACKAGE
    assert reference.aggregate_name == "*"
    scans = {_module_short_name(absolute_scan.module): absolute_scan}
    aggregate_violations = _collect_aggregate_violations(scans, aggregate_names)
    assert len(aggregate_violations) == 1, aggregate_violations
    assert "star import" in aggregate_violations[0]
    dependency_violations = _collect_dependency_violations(scans, aggregate_names)
    assert len(dependency_violations) == 1, dependency_violations
    assert "star import" in dependency_violations[0]

    # 2) 相对形式 from . import * 同样判违规。
    path = _write_synthetic_module(
        tmp_path,
        "aggregate_star_relative.py",
        """
        from . import *
        """,
    )
    relative_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.snapshot")
    assert [ref.aggregate_name for ref in relative_scan.references] == ["*"]
    violations = _collect_aggregate_violations(
        {_module_short_name(relative_scan.module): relative_scan}, aggregate_names
    )
    assert len(violations) == 1, violations
    assert "star import" in violations[0]

    # 3) 其他包的 star import 不在本约束范围内，必须不被扩大误报。
    path = _write_synthetic_module(
        tmp_path,
        "other_package_star.py",
        """
        from os.path import *
        """,
    )
    other_scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.snapshot")
    assert (
        _collect_aggregate_violations(
            {_module_short_name(other_scan.module): other_scan}, aggregate_names
        )
        == []
    )


# A01：所有实现模块的运行期包外禁入引用必须被拒绝。覆盖模块级/函数内、
# 绝对/相对/从父包 import 子模块、字面量动态导入，以及旧 facade 与
# episode.execution 两类禁用入口。
_FORBIDDEN_EXTERNAL_PROBES: tuple[tuple[str, str, str], ...] = (
    (
        "legacy_facade_module_level",
        "from src.sim import episode_artifacts",
        LEGACY_FACADE,
    ),
    (
        "legacy_facade_function_level",
        (
            "def load_episode():\n"
            "    from src.sim.episode_artifacts import load_episode_artifacts\n"
            "    return load_episode_artifacts"
        ),
        LEGACY_FACADE,
    ),
    (
        "execution_module_level_absolute",
        "from src.sim.episode import execution",
        EXECUTION_MODULE,
    ),
    (
        "execution_function_level_relative",
        (
            "def run_round():\n"
            "    from ..episode import execution\n"
            "    return execution"
        ),
        EXECUTION_MODULE,
    ),
    (
        "execution_direct_import",
        "from src.sim.episode.execution import run_v12_episode",
        EXECUTION_MODULE,
    ),
    (
        "legacy_facade_literal_dynamic",
        (
            "import importlib\n"
            'importlib.import_module("src.sim.episode_artifacts")'
        ),
        LEGACY_FACADE,
    ),
    (
        "execution_literal_dynamic_dunder",
        '__import__("src.sim.episode.execution")',
        EXECUTION_MODULE,
    ),
)


@pytest.mark.parametrize("module", IMPLEMENTATION_MODULES)
@pytest.mark.parametrize(
    ("probe", "source", "forbidden"),
    _FORBIDDEN_EXTERNAL_PROBES,
    ids=[probe for probe, _, _ in _FORBIDDEN_EXTERNAL_PROBES],
)
def test_all_implementation_modules_reject_forbidden_external_edges(
    tmp_path: Path,
    module: str,
    probe: str,
    source: str,
    forbidden: str,
) -> None:
    """每个实现模块的包外禁入引用都必须被拒绝并给出源/行号/目标。"""
    path = _write_synthetic_module(tmp_path, f"{module}_{probe}.py", source + "\n")
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.{module}")
    violations = _collect_dependency_violations(
        {module: scan}, _aggregate_reexport_names()
    )
    assert len(violations) == 1, f"{module}/{probe} 违规数不符：{violations}"
    message = violations[0]
    # 报错必须含源模块、行号与目标入口，便于直接定位源码。
    assert message.startswith(f"{module}.py:"), message
    assert forbidden in message, message
    lineno = int(message.split(":", 1)[1].split(" ", 1)[0])
    assert lineno >= 1, message
    assert "实现模块依赖被禁止入口" in message, message


def _collect_for_module(tmp_path: Path, filename: str, module: str, source: str) -> list[str]:
    """写合成模块并调用生产依赖方向检查入口，返回违规列表。"""
    path = _write_synthetic_module(tmp_path, filename, source)
    scan = scan_module_file(path, f"{ARTIFACTS_PACKAGE}.{module}")
    return _collect_dependency_violations({module: scan}, _aggregate_reexport_names())


def test_type_only_and_legal_dependencies_remain_allowed(tmp_path: Path) -> None:
    """正例：serialization→dependencies、TYPE_CHECKING 类型边与合法引用放行。"""
    # 1) serialization 函数内 import dependencies._assets_section 是既有合法边。
    violations = _collect_for_module(
        tmp_path,
        "serialization_to_dependencies_legal.py",
        "serialization",
        "def build_episode_payload():\n"
        "    from src.sim.artifacts.dependencies import _assets_section\n"
        "    return _assets_section\n",
    )
    assert violations == [], violations

    # 2) 纯 TYPE_CHECKING 类型边放行（不构成运行期依赖），else 运行期分支仍拒绝。
    type_only_source = (
        "from typing import TYPE_CHECKING\n"
        "\n"
        "if TYPE_CHECKING:\n"
        "    from src.sim.episode.types import V12EpisodeResult\n"
    )
    violations = _collect_for_module(
        tmp_path,
        "type_only_legal.py",
        "snapshot",
        type_only_source,
    )
    assert violations == [], violations
    violations = _collect_for_module(
        tmp_path,
        "type_only_with_runtime_else.py",
        "snapshot",
        type_only_source + "else:\n    from ..episode import execution\n",
    )
    assert len(violations) == 1, violations
    assert "snapshot.py:" in violations[0]
    assert EXECUTION_MODULE in violations[0]

    # 3) 合法基础引用（materialization → validation/encoding）继续放行。
    violations = _collect_for_module(
        tmp_path,
        "legal_foundation_refs.py",
        "materialization",
        "from src.sim.artifacts.validation import _resolved_model_path\n"
        "from src.sim.artifacts.encoding import _read_json\n",
    )
    assert violations == [], violations

    # 4) 非字面量动态导入拒绝策略不退化。
    violations = _collect_for_module(
        tmp_path,
        "non_literal_dynamic_still_rejected.py",
        "replay",
        "import importlib\n"
        'module_name = "src.sim.artifacts.serialization"\n'
        "importlib.import_module(module_name)\n",
    )
    assert len(violations) == 1, violations
    assert "非字面量动态导入无法静态验证" in violations[0]


def _import_order_probe(module: str) -> subprocess.CompletedProcess[str]:
    """构造“第一个 import 指定模块”的子进程探针并返回执行结果。"""
    legacy_check = ""
    if module != LEGACY_FACADE:
        legacy_check = (
            "legacy_loaded = [\n"
            "    name for name in sys.modules\n"
            f"    if name == {LEGACY_FACADE!r}\n"
            "]\n"
            "assert not legacy_loaded, legacy_loaded\n"
        )
    code = (
        "import sys\n"
        f"import {module}\n"
        "execution_loaded = [\n"
        "    name for name in sys.modules\n"
        f"    if name == {EXECUTION_MODULE!r}\n"
        "]\n"
        "assert not execution_loaded, execution_loaded\n"
        + legacy_check
        + "from src.sim.artifacts import config_from_dict, config_to_dict\n"
        "from src.sim.artifacts.encoding import _sha256_bytes\n"
        "from src.sim.configuration.resolution import resolve_v12_config\n"
        "config = resolve_v12_config()\n"
        "dumped = config_to_dict(config)\n"
        "restored = config_from_dict(dumped)\n"
        "assert config_to_dict(restored) == dumped\n"
        f"assert _sha256_bytes(b'abc') == {_SHA256_ABC!r}\n"
        "print('ok')\n"
    )
    environment = {**os.environ, "PYTHONUTF8": "1"}
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )


@pytest.mark.parametrize("module", _FIRST_IMPORT_MODULES)
def test_artifact_import_orders(module: str) -> None:
    """分别“第一个 import”各模块：导入成功且不提前加载旧/执行层。"""
    completed = _import_order_probe(module)
    assert completed.returncode == 0, (
        f"首 import {module} 失败（returncode={completed.returncode}）：\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    assert completed.stdout.strip() == "ok", completed.stdout


def test_no_aggregate_reexport_edges() -> None:
    """真实实现模块不得从包聚合入口取重导出名。"""
    scans = scan_artifact_package()
    aggregate_names = _aggregate_reexport_names()
    violations = _collect_aggregate_violations(scans, aggregate_names)
    assert not violations, "存在经包聚合入口的重导出名 import：\n" + "\n".join(
        f"- {violation}" for violation in violations
    )


# ---------------------------------------------------------------------------
# B2/T7：产物层只消费“中性数据合同”，不得反向依赖目标/回合/控制器实现
# ---------------------------------------------------------------------------

#: 产物实现模块运行期导入禁止指向的层（目标实现、回合编排、控制器/工厂）。
#: 输入快照以 ``role/sha256/raw_bytes`` 中性数据传入，产物层不知道
#: ``joint_reference`` 等目标语义，因此不得 import 目标或回合/控制实现。
_FORBIDDEN_ARTIFACT_RUNTIME_PREFIXES: tuple[str, ...] = (
    "src.ilqt",
    "src.sim.episode",
    "src.sim.mpc_controller",
    "src.sim.v12_episode",
    "src.sim.episode_artifacts",
)


def test_artifacts_do_not_import_objective_or_episode_layers() -> None:
    """artifacts 运行期导入不得指向目标/回合/控制器层（TYPE_CHECKING 边除外）。"""
    scans = scan_artifact_package()
    assert set(scans) == set(IMPLEMENTATION_MODULES), (
        "artifacts 目录存在未纳管模块或缺少实现模块："
        f"{sorted(set(IMPLEMENTATION_MODULES) - set(scans))}"
    )
    violations: list[str] = []
    for module_name, scan in scans.items():
        for reference in scan.references:
            if reference.type_only:
                continue
            for prefix in _FORBIDDEN_ARTIFACT_RUNTIME_PREFIXES:
                if reference.target == prefix or reference.target.startswith(
                    f"{prefix}."
                ):
                    violations.append(
                        f"{module_name}.py:{reference.lineno} "
                        f"{reference.statement} -> {reference.target}"
                    )
    assert not violations, (
        "产物实现模块出现逆向依赖（只能消费中性数据合同）："
        + "; ".join(violations)
    )
