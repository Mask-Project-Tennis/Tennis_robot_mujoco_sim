"""R3 共享契约：模块依赖方向（AST 全扫描）、facade 同对象与候选矩阵防漂移。

本文件把 PT-R3-06 的“双向依赖消除”固化为可执行契约：

- 用 AST 全扫描五个共享模块（``schema``/``candidates``/``gates``/``cases``/
  ``extractor``）的模块级导入与函数内延迟导入，断言实际依赖图恰为
  ``cases → gates → candidates → schema``（``cases`` 允许转发 ``candidates``，
  ``extractor`` 只消费 ``schema``/``gates``），不存在 ``gates → cases``、
  ``candidates → cases/gates``、``schema → cases/gates`` 等反向边与环；
- 断言 ``cases`` 对 ``candidates`` 的 6 个被搬移符号是同一对象（facade 不是
  第二份实现）；
- 复用 B1 ``tests/test_r1d_tuning_candidates.py`` 的固定矩阵常量逐项对照，
  防止改 import 时顺带改变候选 ID/顺序/哈希。

测试只做静态解析与内存计算：不创建 MuJoCo 环境、不跑 campaign、不写
``results/``。
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import (
    r1d_tuning_candidates,
    r1d_tuning_cases,
    r1d_tuning_gates,
    r1d_tuning_schema,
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
    "gates": "scripts.exp.r1d_tuning_gates",
    "cases": "scripts.exp.r1d_tuning_cases",
    "extractor": "scripts.extract.extract_r1d_tuning_results",
}
#: 短名 → 源文件（运行期取真实 ``__file__``，避免复制路径）。
_MODULES: dict[str, ModuleType] = {
    "schema": r1d_tuning_schema,
    "candidates": r1d_tuning_candidates,
    "gates": r1d_tuning_gates,
    "cases": r1d_tuning_cases,
    "extractor": extract_r1d_tuning_results,
}
MODULE_PATHS: dict[str, Path] = {
    key: Path(module.__file__) for key, module in _MODULES.items()
}
NAME_TO_KEY = {name: key for key, name in MODULE_NAMES.items()}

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


def _parse(module_key: str) -> ast.Module:
    """解析共享模块源码为 AST。"""
    return ast.parse(MODULE_PATHS[module_key].read_text(encoding="utf-8"))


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


def _module_edges() -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    """返回 ``(全部共享边, 延迟共享边)``，均为 导入方短名 → 被导入方短名。"""
    edges: dict[str, set[str]] = {key: set() for key in MODULE_NAMES}
    deferred_edges: dict[str, set[str]] = {
        key: set() for key in MODULE_NAMES
    }
    for source, tree in ((key, _parse(key)) for key in MODULE_NAMES):
        for target_name, deferred, _raw in _iter_imports(tree):
            target = _resolve_target(target_name)
            if target is None or target == source:
                continue
            edges[source].add(target)
            if deferred:
                deferred_edges[source].add(target)
    return edges, deferred_edges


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


def _import_refs(tree: ast.Module) -> list[str]:
    """收集源码中全部 import 目标字符串（供动态导入检查复用）。"""
    return [raw for _target, _deferred, raw in _iter_imports(tree)]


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
    found = sorted(
        (source, target)
        for source, targets in edges.items()
        for target in targets
        if (source, target) in FORBIDDEN_EDGES
    )
    assert found == []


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
    """共享模块统一使用绝对导入，禁止相对导入。"""
    offenders: list[str] = []
    for key in MODULE_NAMES:
        for node in ast.walk(_parse(key)):
            if isinstance(node, ast.ImportFrom) and node.level > 0:
                offenders.append(f"{key}: {ast.unparse(node)}")
    assert offenders == []


def test_shared_modules_have_no_dynamic_import() -> None:
    """动态导入无法静态核验方向，五模块中不得出现。"""
    offenders: list[str] = []
    for key in MODULE_NAMES:
        tree = _parse(key)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if isinstance(func, ast.Name) and func.id in _DYNAMIC_IMPORT_NAMES:
                offenders.append(f"{key}: {func.id}")
            elif (
                isinstance(func, ast.Attribute)
                and func.attr in _DYNAMIC_IMPORT_ATTRS
            ):
                offenders.append(f"{key}: {func.attr}")
    assert offenders == []


def test_gates_does_not_import_cases_for_candidate_generation() -> None:
    """候选生成/gates 侧不得再出现 cases 引用（PT-R3-06 消费接线完成）。"""
    refs = _import_refs(_parse("gates"))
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
