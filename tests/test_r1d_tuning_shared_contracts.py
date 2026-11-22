"""R3 共享契约：模块依赖方向（AST 全扫描）、facade 同对象与候选矩阵防漂移。

本文件把 PT-R3-06 的“双向依赖消除”固化为可执行契约：

- 用 AST 全扫描五个共享模块（``schema``/``candidates``/``gates``/``cases``/
  ``extractor``）的模块级导入与函数内延迟导入。其中 ``gates`` 已迁为深子包
  ``scripts.exp.tuning_gates``，扫描覆盖包内全部递归实现模块与旧路径兼容
  facade ``scripts.exp.r1d_tuning_gates``，断言实际依赖图恰为
  ``cases → gates → candidates → schema``（``cases`` 允许转发 ``candidates``，
  ``extractor`` 只消费 ``schema``/``gates``），不存在 ``gates → cases``、
  ``candidates → cases/gates``、``schema → cases/gates`` 等反向边与环；
- 断言 ``cases`` 对 ``candidates`` 的 6 个被搬移符号是同一对象（facade 不是
  第二份实现）；
- 复用 B1 ``tests/test_r1d_tuning_candidates.py`` 的固定矩阵常量逐项对照，
  防止改 import 时顺带改变候选 ID/顺序/哈希；
- 用合成 AST 负例证明门禁不是“镜像实现”：facade/未来嵌套子模块反向导入
  ``cases``/``extractor``，或出现动态/相对导入，必须被同一套 helper 检出。

测试只做静态解析与内存计算：不创建 MuJoCo 环境、不跑 campaign、不写 ``results/``。
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import (
    r1d_tuning_candidates,
    r1d_tuning_cases,
    r1d_tuning_schema,
    tuning_gates,
)
from scripts.exp.r1d_tuning_schema import (
    MODES,
    load_campaign,
    sha256_payload,
)
from scripts.extract import extract_r1d_tuning_results

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"

#: 五个共享模块的短名 → 完整模块名。
MODULE_NAMES: dict[str, str] = {
    "schema": "scripts.exp.r1d_tuning_schema",
    "candidates": "scripts.exp.r1d_tuning_candidates",
    "gates": "scripts.exp.tuning_gates",
    "cases": "scripts.exp.r1d_tuning_cases",
    "extractor": "scripts.extract.extract_r1d_tuning_results",
}
#: 短名 → 源文件（运行期取真实 ``__file__``，避免复制路径）。
_MODULES: dict[str, ModuleType] = {
    "schema": r1d_tuning_schema,
    "candidates": r1d_tuning_candidates,
    "gates": tuning_gates,
    "cases": r1d_tuning_cases,
    "extractor": extract_r1d_tuning_results,
}
MODULE_PATHS: dict[str, Path] = {
    key: Path(module.__file__) for key, module in _MODULES.items()
}
#: ``gates`` 是深子包：包内全部模块聚合为同一个共享模块节点；其余为单文件。
MODULE_PACKAGE_DIRS: dict[str, Path] = {
    "gates": MODULE_PATHS["gates"].parent,
}
#: 旧路径兼容 facade 的完整模块名 → 共享模块短名：消费方仍可经旧入口
#: import（同一对象转发），依赖图必须把这类导入解析回被迁移的共享模块。
MODULE_FACADE_ALIASES: dict[str, str] = {
    "scripts.exp.r1d_tuning_gates": "gates",
}
#: 完整模块名（含旧 facade 路径）→ 共享模块短名，供导入目标解析。
NAME_TO_KEY = {full_name: key for key, full_name in MODULE_NAMES.items()}
NAME_TO_KEY.update(MODULE_FACADE_ALIASES)
#: 额外纳入扫描的源文件：旧兼容 facade 不在包目录内，只扫包会漏掉其导入。
MODULE_EXTRA_FILES: dict[str, tuple[Path, ...]] = {
    "gates": (REPO_ROOT / "scripts/exp/r1d_tuning_gates.py",),
}

#: 允许的实际依赖图（导入方 → 被导入方）：schema 无内部依赖；candidates
#: 只依赖 schema；gates 依赖 schema + candidates；cases 依赖 schema +
#: candidates + gates（gates 为函数内延迟导入）；extractor 只依赖 schema +
#: gates（下游公共消费方，不得直接读 cases/candidates）。
EXPECTED_EDGES: dict[str, frozenset[str]] = {
    "schema": frozenset(),
    "candidates": frozenset({"schema"}),
    "gates": frozenset({"schema", "candidates"}),
    "cases": frozenset({"schema", "candidates", "gates"}),
    "extractor": frozenset({"schema", "gates"}),
}

#: 必须被拒绝的反向/跨界边（显式断言，失败信息比整图差异更直观）。
FORBIDDEN_EDGES: frozenset[tuple[str, str]] = frozenset(
    {
        ("schema", "candidates"),
        ("schema", "gates"),
        ("schema", "cases"),
        ("schema", "extractor"),
        ("candidates", "gates"),
        ("candidates", "cases"),
        ("candidates", "extractor"),
        ("gates", "cases"),
        ("gates", "extractor"),
        ("cases", "extractor"),
        ("extractor", "candidates"),
        ("extractor", "cases"),
    }
)

#: 允许保留的“函数内延迟导入”边：gates 消费候选生成器（避免 import 期
#: 依赖环但依赖方向真实），cases 消费 gates（P2–P4 决策与 P0 冻结校验按需
#: 加载；cases → gates 是允许边）。其余模块不得出现延迟导入来掩盖回边。
EXPECTED_DEFERRED_EDGES: frozenset[tuple[str, str]] = frozenset(
    {("gates", "candidates"), ("cases", "gates")}
)

#: cases facade 必须与 candidates 同对象的 6 个被搬移符号。
MOVED_SYMBOLS = (
    "CANDIDATE_GENERATOR_VERSION",
    "CandidateGenerationError",
    "generate_candidates",
    "resolve_mode_config",
    "_json_value",
    "_validate_resolved_candidate",
)

_DYNAMIC_IMPORT_NAMES = frozenset({"__import__", "exec", "eval", "compile"})
_DYNAMIC_IMPORT_ATTRS = frozenset({"import_module", "load_module"})


def _parse_sources(module_key: str) -> list[tuple[Path, ast.Module]]:
    """解析共享模块源码，返回 ``(来源路径, AST)`` 列表（去重、排序稳定）。

    ``gates`` 递归聚合包内全部 ``*.py`` 并并入 :data:`MODULE_EXTRA_FILES`
    （旧 facade）；来源路径供覆盖/负例测试断言“实际扫了哪些文件”。
    """
    paths: list[Path] = []
    package_dir = MODULE_PACKAGE_DIRS.get(module_key)
    if package_dir is None:
        paths.append(MODULE_PATHS[module_key])
    else:
        paths.extend(package_dir.rglob("*.py"))
    paths.extend(MODULE_EXTRA_FILES.get(module_key, ()))
    unique_paths = sorted({path.resolve() for path in paths})
    return [
        (path, ast.parse(path.read_text(encoding="utf-8"))) for path in unique_paths
    ]


def _parse_all(module_key: str) -> list[ast.Module]:
    """解析共享模块源码为 AST 列表（深子包递归聚合 + 旧兼容 facade）。"""
    return [tree for _path, tree in _parse_sources(module_key)]


def _real_tree_map() -> dict[str, list[ast.Module]]:
    """真实扫描：五个共享模块短名 → AST 列表。"""
    return {key: _parse_all(key) for key in MODULE_NAMES}


def _resolve_target(module_name: str) -> str | None:
    """把导入目标（含子模块形式）解析成五模块短名；非共享模块返回 None。"""
    for full_name, key in NAME_TO_KEY.items():
        if module_name == full_name or module_name.startswith(full_name + "."):
            return key
    return None


def _iter_imports(
    tree: ast.Module,
) -> Iterator[tuple[str, bool, str]]:
    """遍历全部 import（含函数内），产出 ``(目标模块, 是否延迟, 原始写法)``。

    处理 ``import a.b``、``from scripts.exp import r1d_tuning_x`` 与
    ``from scripts.exp.r1d_tuning_x import 名字`` 三类写法；相对导入单独以
    ``level>0`` 标记（本契约要求共享模块不得使用相对导入）。
    """
    # 栈元素携带“祖先是否位于函数内”标记：函数体内嵌在 try/if 中的 import
    # 也必须被判为延迟导入，否则会掩盖真实依赖边。
    stack: list[tuple[ast.AST, bool]] = [(tree, False)]
    while stack:
        node, deferred = stack.pop()
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name, deferred, alias.name
            continue
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                yield "." * node.level + base, deferred, ast.unparse(node)
                continue
            yield base, deferred, ast.unparse(node)
            for alias in node.names:
                yield f"{base}.{alias.name}", deferred, ast.unparse(node)
            continue
        child_deferred = deferred or isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
        )
        for child in ast.iter_child_nodes(node):
            stack.append((child, child_deferred))


def _edges_from_trees(
    trees: Mapping[str, list[ast.Module]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """从 ``模块短名 → AST 列表`` 计算 ``(全部共享边, 延迟共享边)``。

    只产出传入键之间的边；负例测试可传入合成树（如 facade 风格源码），
    验证检出的边确实进入 :data:`FORBIDDEN_EDGES` 判定。
    """
    edges: dict[str, set[str]] = {key: set() for key in trees}
    deferred_edges: dict[str, set[str]] = {key: set() for key in trees}
    for source, source_trees in trees.items():
        for tree in source_trees:
            for target_name, deferred, _raw in _iter_imports(tree):
                target = _resolve_target(target_name)
                if target is None or target == source:
                    continue
                edges[source].add(target)
                if deferred:
                    deferred_edges[source].add(target)
    return edges, deferred_edges


def _module_edges() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """真实扫描五个共享模块，返回 ``(全部共享边, 延迟共享边)``。"""
    return _edges_from_trees(_real_tree_map())


def _has_cycle(edges: dict[str, set[str]]) -> list[str] | None:
    """在共享模块图上做 DFS 找环；返回环路径或 None。"""
    state: dict[str, int] = {}
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 1
        stack.append(node)
        for dependency in sorted(edges.get(node, ())):
            if state.get(dependency, 0) == 1:
                start = stack.index(dependency)
                return stack[start:] + [dependency]
            if state.get(dependency, 0) == 0:
                cycle = visit(dependency)
                if cycle is not None:
                    return cycle
        stack.pop()
        state[node] = 2
        return None

    for key in MODULE_NAMES:
        if state.get(key, 0) == 0:
            cycle = visit(key)
            if cycle is not None:
                return cycle
    return None


def _forbidden_edge_offenders(
    edges: Mapping[str, set[str]],
) -> list[tuple[str, str]]:
    """返回落在 :data:`FORBIDDEN_EDGES` 中的违规边（``(导入方, 被导入方)``）。"""
    return sorted(
        (source, target)
        for source, targets in edges.items()
        for target in targets
        if (source, target) in FORBIDDEN_EDGES
    )


def _format_edges(offenders: Iterable[tuple[str, str]]) -> str:
    """把违规边格式化为 ``gates → cases`` 形式，便于失败信息定位。"""
    return "、".join(f"{source} → {target}" for source, target in offenders)


def _dynamic_import_offenders(
    trees: Mapping[str, list[ast.Module]],
) -> list[str]:
    """返回动态导入违规项（``模块短名: 调用名``）；动态导入无法静态核验方向。"""
    offenders: list[str] = []
    for key, key_trees in trees.items():
        for tree in key_trees:
            for node in ast.walk(tree):
                func = node.func if isinstance(node, ast.Call) else None
                if isinstance(func, ast.Name) and func.id in _DYNAMIC_IMPORT_NAMES:
                    offenders.append(f"{key}: {func.id}")
                elif (
                    isinstance(func, ast.Attribute)
                    and func.attr in _DYNAMIC_IMPORT_ATTRS
                ):
                    offenders.append(f"{key}: {func.attr}")
    return offenders


def _relative_import_offenders(
    trees: Mapping[str, list[ast.Module]],
) -> list[str]:
    """返回相对导入违规项（``模块短名: 源码写法``）；共享模块要求绝对导入。"""
    offenders: list[str] = []
    for key, key_trees in trees.items():
        for tree in key_trees:
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level > 0:
                    offenders.append(f"{key}: {ast.unparse(node)}")
    return offenders


def _import_refs(trees: list[ast.Module]) -> list[str]:
    """收集源码中全部 import 目标字符串（供动态导入检查复用）。"""
    return [
        raw for tree in trees for _target, _deferred, raw in _iter_imports(tree)
    ]


def test_shared_module_graph_matches_expected_edges() -> None:
    """实际 import 图（含函数内延迟导入）必须恰为期望的有向无环图。"""
    edges, _deferred = _module_edges()
    actual = {
        source: frozenset(targets) for source, targets in edges.items()
    }
    assert actual == EXPECTED_EDGES, (
        "共享模块依赖图漂移：\n"
        f"实际={ {key: sorted(value) for key, value in actual.items()} }\n"
        f"期望={ {key: sorted(value) for key, value in EXPECTED_EDGES.items()} }"
    )


def test_shared_module_graph_has_no_forbidden_edges() -> None:
    """禁止的反向/跨界边必须一条都不存在（尤其 gates → cases 回边）。"""
    edges, _deferred = _module_edges()
    offenders = _forbidden_edge_offenders(edges)
    assert offenders == [], f"检出禁止边：{_format_edges(offenders)}"


def test_shared_module_graph_is_acyclic() -> None:
    """五模块依赖图不得出现环（含延迟导入边）。"""
    edges, _deferred = _module_edges()
    cycle = _has_cycle(edges)
    assert cycle is None, f"共享模块 import 图存在环：{' → '.join(cycle or [])}"


def test_only_expected_deferred_imports_exist() -> None:
    """函数内延迟导入只允许 gates→candidates 与 cases→gates 两条边。

    延迟导入可以避免 import 期环，但不得用来掩盖真实反向依赖；这里逐条
    核验延迟边集合，若新增其他延迟边即失败。
    """
    _edges, deferred = _module_edges()
    actual = frozenset(
        (source, target)
        for source, targets in deferred.items()
        for target in targets
    )
    assert actual == EXPECTED_DEFERRED_EDGES, (
        f"延迟导入边漂移：实际={sorted(actual)} "
        f"期望={sorted(EXPECTED_DEFERRED_EDGES)}"
    )


def test_shared_modules_have_no_relative_imports() -> None:
    """共享模块统一使用绝对导入，禁止相对导入（含 gates facade/递归实现）。"""
    offenders = _relative_import_offenders(_real_tree_map())
    assert offenders == [], f"相对导入违规：{offenders}"


def test_shared_modules_have_no_dynamic_import() -> None:
    """动态导入无法静态核验方向，五模块中不得出现（含 gates facade）。"""
    offenders = _dynamic_import_offenders(_real_tree_map())
    assert offenders == [], f"动态导入违规：{offenders}"


def test_facade_style_gates_tree_detects_forbidden_edges() -> None:
    """负例：facade 风格源码反向 import cases 时，gates → cases 必须被检出。

    合成顶层导入与函数内延迟导入两种写法，证明 ``_edges_from_trees`` 检出的
    边会进入 :data:`FORBIDDEN_EDGES` 判定，而非只镜像真实扫描结果。
    """
    top_tree = ast.parse("from scripts.exp import r1d_tuning_cases\n")
    deferred_tree = ast.parse(
        "def _load_cases():\n"
        "    from scripts.exp import r1d_tuning_cases\n"
        "    return r1d_tuning_cases\n"
    )
    edges, _deferred = _edges_from_trees({"gates": [top_tree, deferred_tree]})
    offenders = _forbidden_edge_offenders(edges)
    assert ("gates", "cases") in offenders, (
        f"gates → cases 未被 FORBIDDEN_EDGES 判定捕获：{_format_edges(offenders)}"
    )
    # 延迟语义：顶层导入不计入延迟边，函数内导入才计入。
    _top_edges, top_deferred = _edges_from_trees({"gates": [top_tree]})
    _func_edges, func_deferred = _edges_from_trees({"gates": [deferred_tree]})
    assert top_deferred["gates"] == set()
    assert func_deferred["gates"] == {"cases"}


def test_nested_gates_subpackage_tree_detects_forbidden_edges() -> None:
    """负例：未来新包嵌套子模块 import extractor 时 gates → extractor 被检出。"""
    nested_tree = ast.parse(
        "from scripts.extract import extract_r1d_tuning_results\n"
    )
    edges, _deferred = _edges_from_trees({"gates": [nested_tree]})
    assert "extractor" in edges["gates"], (
        "嵌套实现树未解析出 gates → extractor 边："
        f"{ {key: sorted(value) for key, value in edges.items()} }"
    )
    offenders = _forbidden_edge_offenders(edges)
    assert ("gates", "extractor") in offenders, (
        "gates → extractor 未被 FORBIDDEN_EDGES 判定捕获："
        f"{_format_edges(offenders)}"
    )


def test_gates_scan_covers_facade_and_recursive_package() -> None:
    """真实 gates 扫描覆盖旧 facade + 包内全部实现模块，且两类导入干净。

    合成树证明动态/相对导入检查可检出违规（非空转）：动态
    ``importlib.import_module``（目标为 cases）与 ``from .. import`` 相对写法
    均须命中；真实扫描（含 facade 与递归实现）两者均为空。
    """
    dynamic_tree = ast.parse(
        "import importlib\n"
        'importlib.import_module("scripts.exp.r1d_tuning_cases")\n'
    )
    relative_tree = ast.parse(
        "def _load_cases():\n"
        "    from .. import r1d_tuning_cases\n"
        "    return r1d_tuning_cases\n"
    )
    synthetic = {"gates": [dynamic_tree, relative_tree]}
    assert _dynamic_import_offenders(synthetic), "动态导入负例未被检出"
    assert _relative_import_offenders(synthetic), "相对导入负例未被检出"

    parsed = _parse_sources("gates")
    assert len(_parse_all("gates")) == len(parsed), "_parse_all 与 _parse_sources 来源不一致"
    sources = {path for path, _tree in parsed}
    facade_path = (REPO_ROOT / "scripts/exp/r1d_tuning_gates.py").resolve()
    expected_sources = {facade_path} | {
        path.resolve()
        for path in MODULE_PACKAGE_DIRS["gates"].rglob("*.py")
    }
    assert sources == expected_sources, (
        "gates 扫描来源与“旧 facade + 包内递归实现”不符："
        f"缺失={sorted(map(str, expected_sources - sources))}，"
        f"多余={sorted(map(str, sources - expected_sources))}"
    )
    facade_docstring = next(
        ast.get_docstring(tree) or "" for path, tree in parsed
        if path == facade_path
    )
    assert "兼容 facade" in facade_docstring, (
        "旧 facade 未被真实解析（模块 docstring 缺少“兼容 facade”）"
    )
    assert _dynamic_import_offenders(_real_tree_map()) == []
    assert _relative_import_offenders(_real_tree_map()) == []


def test_gates_does_not_import_cases_for_candidate_generation() -> None:
    """候选生成/gates 侧不得再出现 cases 引用（PT-R3-06 消费接线完成）。"""
    refs = _import_refs(_parse_all("gates"))
    assert [ref for ref in refs if "r1d_tuning_cases" in ref] == []


def test_cases_facade_reexports_candidates_objects() -> None:
    """cases 保留兼容 facade：6 个被搬移符号必须与 candidates 同一对象。"""
    for name in MOVED_SYMBOLS:
        facade = getattr(r1d_tuning_cases, name)
        canonical = getattr(r1d_tuning_candidates, name)
        assert facade is canonical, f"cases.{name} 不是 candidates 的同一对象"


def _load_b1_candidates_test() -> ModuleType:
    """加载 B1 候选固定矩阵测试，复用其固定 ID/哈希/聚合常量。"""
    path = Path(__file__).with_name("test_r1d_tuning_candidates.py")
    module_name = "_r3_b1_candidate_constants"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_candidate_matrix_matches_b1_frozen_constants() -> None:
    """候选入口接线后，两模式 48 组候选的 ID/顺序/哈希与 B1 基线一致。"""
    b1 = _load_b1_candidates_test()
    campaign = load_campaign(CONFIG_PATH)
    generated = r1d_tuning_candidates.generate_candidates(campaign)
    assert set(generated) == set(MODES)
    for mode in MODES:
        candidates = generated[mode]
        assert [candidate.candidate_id for candidate in candidates] == list(
            b1._EXPECTED_IDS[mode]
        )
        payloads = [candidate.to_dict() for candidate in candidates]
        assert [sha256_payload(payload) for payload in payloads] == list(
            b1._EXPECTED_HASHES[mode]
        )
        assert sha256_payload(payloads) == b1._EXPECTED_AGGREGATE[mode]
