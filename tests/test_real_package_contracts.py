"""S3 集成契约门禁：真机包拆分后的依赖方向、消费者导入、导入副作用与兼容边。

本文件是 A2/A3 阶段的集成门禁，全部离线、确定性、不依赖任何 SDK：

1. 静态依赖方向（含函数内 import）：两机体子包互不依赖，通用层不反向依赖机体包，
   ``src/`` 不 import ``scripts/``；
2. 生产消费者已切到新规范路径，只保留已列明的 A2 兼容边；
3. 28 个旧模块 facade 与实现模块共享同一对象（``is`` 相同，无第二份实现）；
4. 不同导入顺序下无 SDK/线程/模型加载/写盘副作用；
5. 缺 SDK 环境下全部 ``src.real`` 模块可导入且 SDK 符号保持惰性；
6. 无硬件 CLI 从非仓库 cwd 可跑 ``--help``，非法参数走既有错误码；
7. 模型路径/默认配置/Git provenance 不随 cwd 漂移；
8. 历史 monkeypatch 契约（facade 模块属性、``time``/``csv``/``np``/``json`` 共享）
   在运行期仍然生效。

测试本身只读仓库，不写仓库外文件（临时目录由 pytest 管理）。
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

# 仓库根：本文件位于 <repo>/tests/ 下。
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
PYTHON: str = sys.executable

# ── 迁移模块清单（S1：RM65 15 个，S2：R1D 9 个 + diagnostics 包 4 个，共 28 个）──
_RM65_IMPL_MODULES: tuple[str, ...] = (
    "config",
    "fake_robot",
    "real_runner",
    "replay_pipeline",
    "robot_executor",
    "robot_interface",
    "runner_factory",
    "safety_adapter",
    "safety_monitor",
    "torque_to_position",
    "trajectory_recorder",
    "trajectory_safety",
    "trajectory_sink",
    "trajectory_source",
    "trajectory_types",
)
_R1D_IMPL_MODULES: tuple[str, ...] = (
    "r1d_command_policy",
    "r1d_config",
    "r1d_diagnostics",
    "r1d_factory",
    "r1d_mapping",
    "r1d_state_buffer",
    "r1d_transport",
    "r1d_types",
    "unitree_r1d_interface",
)
_DIAGNOSTICS_IMPL_MODULES: tuple[str, ...] = (
    "",  # 包 __init__：旧包 ``src.real.diagnostics`` ↔ 新包 ``src.real.r1d.diagnostics``
    "records",
    "evaluation",
    "writing",
)

# 旧路径（迁移前的模块全名），供静态扫描判定。
_LEGACY_RM65_MODULES: frozenset[str] = frozenset(
    f"src.real.{name}" for name in _RM65_IMPL_MODULES
)
_LEGACY_R1D_MODULES: frozenset[str] = frozenset(
    f"src.real.{name}" for name in _R1D_IMPL_MODULES
) | frozenset({"src.real.diagnostics"})
_LEGACY_ALL_MODULES: frozenset[str] = _LEGACY_RM65_MODULES | _LEGACY_R1D_MODULES

# 顶层通用模块（两机体共用，保持原位、不迁移）。
_GENERIC_REAL_MODULES: frozenset[str] = frozenset(
    {
        "src.real.adaptive_timer",
        "src.real.ball_perceiver",
        "src.real.ball_sensor",
        "src.real.perception_adapter",
        "src.real.resample_strategy",
        "src.real.robot_arm_protocol",
    }
)

# 旧 facade 模块 → 新实现模块（28 条，S1/S2 迁移结果）。
_FACADE_TARGETS: dict[str, str] = {
    **{f"src.real.{name}": f"src.real.rm65.{name}" for name in _RM65_IMPL_MODULES},
    **{f"src.real.{name}": f"src.real.r1d.{name}" for name in _R1D_IMPL_MODULES},
    **{
        (f"src.real.diagnostics.{name}" if name else "src.real.diagnostics"): (
            f"src.real.r1d.diagnostics.{name}" if name else "src.real.r1d.diagnostics"
        )
        for name in _DIAGNOSTICS_IMPL_MODULES
    },
}

# 允许保留的旧路径导入（A2 历史 monkeypatch 兼容边）：实现模块在函数内经旧 facade
# 解析被 patch 的全局，消费者按旧路径延迟导入，使历史 patch 继续影响真实生产调用。
_ALLOWED_LEGACY_CONSUMER_IMPORTS: frozenset[tuple[str, str]] = frozenset(
    {
        ("src/real/rm65/runner_factory.py", "src.real.fake_robot"),
        ("src/real/rm65/runner_factory.py", "src.real.robot_interface"),
        ("src/real/rm65/replay_pipeline.py", "src.real.replay_pipeline"),
        ("src/real/rm65/runner_factory.py", "src.real.runner_factory"),
        ("src/real/r1d/r1d_transport.py", "src.real.r1d_transport"),
        # 历史 monkeypatch 契约：真机后端经旧 facade 延迟导入 SafetyMonitor
        # （tests/test_joint_tracking_cli_artifacts.py 的 R6.2 替身 patch 依赖此边）。
        ("scripts/tools/joint_tracking_test.py", "src.real.safety_monitor"),
        # 历史 monkeypatch 契约（C1-ST02）：诊断 finalize 经旧 facade 延迟解析
        # ``_git_commit_sha`` / ``datetime``，使拆分前对旧路径的 patch 继续影响
        # 真实产物（与 rm65/runner_factory.py 的 A2 边同构）。
        ("src/real/r1d/r1d_diagnostics.py", "src.real.r1d_diagnostics"),
    }
)

# A2 兼容边台账：实现模块 × 旧 facade × 该模块在函数内解析的历史 patch 目标。
# 每次调用都经旧 facade 重新解析，因此对旧模块属性的 monkeypatch 生效。
_A2_COMPAT_EDGES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "src/real/rm65/replay_pipeline.py",
        "src.real.replay_pipeline",
        ("SafetyMonitor", "pre_motion"),
    ),
    (
        "src/real/rm65/runner_factory.py",
        "src.real.runner_factory",
        ("load_mujoco_model", "load_validated_rm65_binding"),
    ),
    ("src/real/r1d/r1d_transport.py", "src.real.r1d_transport", ("_build_lowcmd",)),
    # 诊断 finalize 的 Git SHA / UTC 时钟历史 patch 契约（C1-ST02）。
    (
        "src/real/r1d/r1d_diagnostics.py",
        "src.real.r1d_diagnostics",
        ("_git_commit_sha", "datetime"),
    ),
    # 诊断快照/评估/摘要/写盘历史 patch 契约（C2-ST01）：实现模块在
    # ``_snapshot_records`` / ``finalize`` / ``_write_artifacts`` 调用点经旧
    # facade 运行期解析这 5 个符号，使拆分前测试对旧路径的 monkeypatch 继续
    # 影响真实 finalize、raw 写盘与快照隔离路径。
    (
        "src/real/r1d/r1d_diagnostics.py",
        "src.real.r1d_diagnostics",
        (
            "snapshot_records",
            "evaluate_diagnostic",
            "build_summary",
            "write_raw_artifacts",
            "write_summary",
        ),
    ),
)

# 判定"某个导入是否命中禁项"：模块名精确命中，或落在某个包前缀之下。
def _matches(
    target: str,
    *,
    prefixes: Sequence[str] = (),
    exact: frozenset[str] | set[str] = frozenset(),
) -> bool:
    """判断导入目标是否命中禁项（精确模块名或包前缀）。

    Args:
        target: 被检查的模块全名。
        prefixes: 包前缀元组，命中 ``prefix`` 或 ``prefix.`` 开头即算命中。
        exact: 精确匹配的模块名集合。

    Returns:
        命中返回 True。
    """
    if target in exact:
        return True
    return any(target == prefix or target.startswith(prefix + ".") for prefix in prefixes)


# ── 静态扫描工具 ──────────────────────────────────────────────────────────────
def _relative_path(path: Path) -> str:
    """返回相对仓库根的 posix 路径（解析符号链接后），便于断言消息定位。"""
    return path.resolve().relative_to(REPO_ROOT).as_posix()


def _lexical_relative_path(path: Path) -> str:
    """返回扫描时的词法相对路径（不解析符号链接），用于包归属判定。"""
    return path.relative_to(REPO_ROOT).as_posix()


def _diagnostic_relative_path(path: Path) -> str:
    """返回解析符号链接后的相对路径，用于失败消息与允许清单定位。

    与 ``_relative_path`` 同义；独立函数名让扫描事实中的“词法来源”和
    “诊断路径”在调用处一眼可辨，避免再次把两者混用。
    """
    return _relative_path(path)


def _python_files(root: Path) -> list[Path]:
    """递归列出目录下全部 ``.py`` 文件（跳过 ``__pycache__``）。"""
    return sorted(
        path
        for path in root.rglob("*.py")
        if "__pycache__" not in path.parts
    )


def _module_path(module_name: str) -> Path:
    """由模块全名定位源文件（包取 ``__init__.py``）。"""
    base = REPO_ROOT / module_name.replace(".", "/")
    package_init = base / "__init__.py"
    if package_init.is_file():
        return package_init
    return base.with_suffix(".py")


def _textual_import_targets(source: str) -> list[tuple[int, str]]:
    """AST 解析失败时的文本兜底扫描（历史脚本可能存在 3.11 无法解析的语法）。

    接收已读取的源码字符串，兜底路径不再重复读文件；扫描语义与修改前一致。

    Args:
        source: 已按 UTF-8 解码的源码文本。

    Returns:
        ``(行号, 模块全名)`` 列表；相对导入不参与判定。
    """
    import re

    pattern = re.compile(
        r"^\s*(?:from\s+([A-Za-z_][\w.]*)\s+import|import\s+([A-Za-z_][\w.]*))"
    )
    targets: list[tuple[int, str]] = []
    for lineno, line in enumerate(source.splitlines(), start=1):
        match = pattern.match(line)
        if not match:
            continue
        module = match.group(1) or match.group(2)
        if module:
            targets.append((lineno, module))
    return targets


def _absolute_import_targets_with_status(
    path: Path,
) -> tuple[list[tuple[int, str]], bool]:
    """抽取绝对导入目标，并返回是否 AST 解析成功。

    历史脚本允许存在 Python 3.11 无法解析的源码（如 3.12 f-string 语法），
    此时退化为文本扫描而不是让契约测试报错；解析失败清单由独立用例锁定，
    避免迁移模块本身的语法错误被静默放过。
    """
    source = path.read_text(encoding="utf-8-sig")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return _textual_import_targets(source), False

    targets: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                targets.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            module = node.module
            targets.append((node.lineno, module))
            if module in {"src.real", "src.real.rm65", "src.real.r1d"}:
                for alias in node.names:
                    targets.append((node.lineno, f"{module}.{alias.name}"))
    return targets, True


@dataclass(frozen=True)
class _ImportScanRecord:
    """单个 Python 文件的静态导入扫描事实（冻结记录，供多条规则复用）。

    Attributes:
        relative_path: 解析符号链接后的相对仓库根路径，用于失败消息定位与
            允许清单匹配（与人工在消息里看到的真实目标位置一致）。
        lexical_path: 扫描时的词法相对路径（不解析符号链接），用于判定文件
            所属包/目录；符号链接不得改变包归属，否则可绕过依赖方向门禁。
        parsed: AST 是否解析成功；False 表示走了文本兜底扫描。
        targets: ``(行号, 绝对导入模块全名)`` 元组，已含包内别名合成目标。
    """

    relative_path: str
    lexical_path: str
    parsed: bool
    targets: tuple[tuple[int, str], ...]


def _collect_import_scan_facts() -> tuple[_ImportScanRecord, ...]:
    """一次性扫描 ``src/`` 与 ``scripts/`` 全部 Python 文件，返回冻结导入事实。

    每条记录同时保留词法来源路径与诊断路径：包归属、通用模块索引等语义判断
    使用 ``lexical_path``；失败消息与允许清单使用 ``relative_path``。记录不承载
    可变 AST 对象；多条扫描规则共享本函数的返回值，但各自独立过滤与断言。

    Returns:
        按（``src/`` 先、``scripts/`` 后，内部按路径排序）排列的冻结记录元组。
    """
    records: list[_ImportScanRecord] = []
    for root in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
        for path in _python_files(root):
            targets, parsed = _absolute_import_targets_with_status(path)
            records.append(
                _ImportScanRecord(
                    relative_path=_diagnostic_relative_path(path),
                    lexical_path=_lexical_relative_path(path),
                    parsed=parsed,
                    targets=tuple(targets),
                )
            )
    return tuple(records)


@pytest.fixture(scope="module")
def import_scan_facts() -> tuple[_ImportScanRecord, ...]:
    """模块作用域 fixture：整个测试模块只执行一次全量扫描/解析。"""
    return _collect_import_scan_facts()


def _parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    """构造 AST 子节点 → 父节点映射，用于判断 import 是否在函数体内。"""
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    return parents


# Python 3.11 无法解析、但属于基点提交历史存量的脚本允许清单。
# 原唯一项 ``scripts/exp/run_robustness_batch_v2.py`` 在基点提交（2429a16）即存在，
# 其表头使用 Python 3.12 才合法的 f-string（``f"{'时间\空间':>10s}"``），扫描时
# 退化为文本匹配；该存量语法债已由 repo-cleanup-and-governance-v1 的 S1 改为
# 先赋变量再格式化（``corner_label``），全仓现均可解析，故允许清单为空。
# 若出现新的不可解析 Python 文件，本用例会失败。
_UNPARSEABLE_SCRIPT_ALLOWLIST: frozenset[str] = frozenset()


def test_import_scan_fallback_limited_to_preexisting_files(
    import_scan_facts: tuple[_ImportScanRecord, ...],
) -> None:
    """语法不可解析的文件必须仅限基点提交即存在的历史脚本。"""
    unparseable: set[str] = {
        record.relative_path for record in import_scan_facts if not record.parsed
    }
    assert unparseable == set(_UNPARSEABLE_SCRIPT_ALLOWLIST), (
        "出现新的不可解析 Python 文件（可能是本次迁移引入的语法错误）："
        f"{sorted(unparseable - set(_UNPARSEABLE_SCRIPT_ALLOWLIST))}"
    )


# ── 1. 静态依赖方向 ──────────────────────────────────────────────────────────
def _rm65_dependency_violations(
    facts: Sequence[_ImportScanRecord],
) -> list[str]:
    """按词法归属返回 RM65 子包中违规依赖 R1D 的 import 定位列表。

    Args:
        facts: 共享的冻结扫描记录（包归属使用 ``lexical_path``）。

    Returns:
        形如 ``"<诊断路径>:<行号> -> <目标>"`` 的违规列表；空列表表示通过。
    """
    forbidden_prefixes = (
        "src.real.r1d",
        "src.real.diagnostics",
        "unitree_r1d",
        "scripts",
        "tests",
    )
    violations: list[str] = []
    for record in facts:
        if not record.lexical_path.startswith("src/real/rm65/"):
            continue
        for lineno, target in record.targets:
            if _matches(
                target,
                prefixes=forbidden_prefixes,
                exact=_LEGACY_R1D_MODULES | {"src.real.r1d"},
            ):
                violations.append(f"{record.relative_path}:{lineno} -> {target}")
    return violations


def _r1d_dependency_violations(
    facts: Sequence[_ImportScanRecord],
) -> list[str]:
    """按词法归属返回 R1D 子包中违规依赖 RM65 的 import 定位列表。"""
    violations: list[str] = []
    for record in facts:
        if not record.lexical_path.startswith("src/real/r1d/"):
            continue
        for lineno, target in record.targets:
            if _matches(
                target,
                prefixes=("src.real.rm65", "scripts", "tests"),
                exact=_LEGACY_RM65_MODULES | {"src.real.rm65"},
            ):
                violations.append(f"{record.relative_path}:{lineno} -> {target}")
    return violations


def _generic_real_records_by_lexical_path(
    facts: Sequence[_ImportScanRecord],
) -> dict[str, _ImportScanRecord]:
    """以词法路径为键索引共享扫描记录（符号链接不改变通用模块归属）。"""
    return {record.lexical_path: record for record in facts}


def _generic_dependency_violations(
    facts: Sequence[_ImportScanRecord],
) -> list[str]:
    """按词法归属返回通用层模块违规依赖机体包的 import 定位列表。

    Raises:
        AssertionError: 任一通用模块在扫描事实中缺失（保持原失败定位）。
    """
    records_by_path = _generic_real_records_by_lexical_path(facts)
    violations: list[str] = []
    for module_name in sorted(_GENERIC_REAL_MODULES):
        relative_path = module_name.replace(".", "/") + ".py"
        if relative_path not in records_by_path:
            raise AssertionError(f"通用模块缺失：{module_name}")
        record = records_by_path[relative_path]
        for lineno, target in record.targets:
            if _matches(
                target,
                prefixes=("src.real.rm65", "src.real.r1d", "src.real.diagnostics"),
                exact=_LEGACY_ALL_MODULES,
            ):
                violations.append(f"{record.relative_path}:{lineno} -> {target}")
    return violations


def _src_scripts_violations(
    facts: Sequence[_ImportScanRecord],
) -> list[str]:
    """按词法归属返回 ``src/``（``src/real/`` 之外）反向依赖 scripts 的违规。"""
    violations: list[str] = []
    for record in facts:
        if not record.lexical_path.startswith("src/"):
            continue
        if record.lexical_path.split("/")[:2] == ["src", "real"]:
            continue
        for lineno, target in record.targets:
            if _matches(target, prefixes=("scripts",), exact={"scripts"}):
                violations.append(f"{record.relative_path}:{lineno} -> {target}")
    return violations


def test_rm65_package_has_no_r1d_dependency(
    import_scan_facts: tuple[_ImportScanRecord, ...],
) -> None:
    """RM65 子包（含函数内 import）不得引用 R1D 实现或旧 R1D 路径。"""
    violations = _rm65_dependency_violations(import_scan_facts)
    assert violations == [], "RM65 子包违规依赖 R1D：\n" + "\n".join(violations)


def test_r1d_package_has_no_rm65_dependency(
    import_scan_facts: tuple[_ImportScanRecord, ...],
) -> None:
    """R1D 子包（含函数内 import）不得引用 RM65 实现或旧 RM65 路径。"""
    violations = _r1d_dependency_violations(import_scan_facts)
    assert violations == [], "R1D 子包违规依赖 RM65：\n" + "\n".join(violations)


def test_generic_real_layer_does_not_import_body_packages(
    import_scan_facts: tuple[_ImportScanRecord, ...],
) -> None:
    """通用层（6 个通用模块 + 包 ``__init__``）不得 import 任一机体实现。"""
    violations = _generic_dependency_violations(import_scan_facts)
    records_by_path = _generic_real_records_by_lexical_path(import_scan_facts)
    init_relative_path = "src/real/__init__.py"
    init_record = records_by_path.get(init_relative_path)
    assert init_record is not None, f"通用模块缺失：{init_relative_path}"
    assert init_record.targets == (), (
        "src/real/__init__.py 不得聚合导入子包或实现模块（避免导入期副作用）"
    )
    assert violations == [], "通用层违规依赖机体包：\n" + "\n".join(violations)


def test_src_does_not_import_scripts(
    import_scan_facts: tuple[_ImportScanRecord, ...],
) -> None:
    """``src/``（除 ``src/real/`` 由上一用例覆盖）不得 import ``scripts``。"""
    violations = _src_scripts_violations(import_scan_facts)
    assert violations == [], "src/ 反向依赖 scripts/：\n" + "\n".join(violations)


@pytest.mark.parametrize("rule", ("rm65", "r1d", "src", "generic"))
def test_scan_rules_classify_by_lexical_origin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rule: str,
) -> None:
    """扫描规则必须按词法来源判断包归属，诊断路径仅用于失败定位。

    构造“词法路径位于受控子包、解析后落在别处”的替身文件（与符号链接
    ``src/real/rm65/shared.py -> src/utils/shared.py`` 的语义一致），确认
    四条规则在符号链接场景仍能检出违规，且消息使用解析后的诊断路径。
    """
    repository = tmp_path / "repo"
    (repository / "src" / "real").mkdir(parents=True)
    (repository / "scripts").mkdir(parents=True)
    lexical_to_diagnostic: dict[str, str] = {}
    sources: dict[str, str] = {}

    if rule == "rm65":
        lexical = "src/real/rm65/shared.py"
        sources[lexical] = "import src.real.r1d\n"
        lexical_to_diagnostic[lexical] = "src/utils/shared.py"
    elif rule == "r1d":
        lexical = "src/real/r1d/shared.py"
        sources[lexical] = "import src.real.rm65\n"
        lexical_to_diagnostic[lexical] = "src/utils/shared.py"
    elif rule == "src":
        lexical = "src/custom/link.py"
        sources[lexical] = "import scripts.foo\n"
        lexical_to_diagnostic[lexical] = "src/real/r1d/shared.py"
    elif rule == "generic":
        for module_name in _GENERIC_REAL_MODULES:
            relative = module_name.replace(".", "/") + ".py"
            sources[relative] = ""
        sources["src/real/ball_perceiver.py"] = "import src.real.rm65\n"
        sources["src/real/__init__.py"] = ""
        lexical = "src/real/ball_perceiver.py"
        lexical_to_diagnostic[lexical] = "src/utils/ball_perceiver.py"
    else:  # pragma: no cover - 参数化集合固定
        raise AssertionError(f"未知规则：{rule}")

    for relative, source in sources.items():
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")

    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", repository)

    def fake_diagnostic_relative_path(path: Path) -> str:
        """模拟符号链接解析：受控路径返回解析目标，其余保持词法路径。"""
        lexical_path = path.relative_to(repository).as_posix()
        return lexical_to_diagnostic.get(lexical_path, lexical_path)

    monkeypatch.setattr(
        sys.modules[__name__],
        "_diagnostic_relative_path",
        fake_diagnostic_relative_path,
    )

    facts = _collect_import_scan_facts()
    diagnostic_path = lexical_to_diagnostic[lexical]
    if rule == "rm65":
        violations = _rm65_dependency_violations(facts)
        expected_target = "src.real.r1d"
        message = "RM65 子包违规依赖 R1D：\n"
    elif rule == "r1d":
        violations = _r1d_dependency_violations(facts)
        expected_target = "src.real.rm65"
        message = "R1D 子包违规依赖 RM65：\n"
    elif rule == "src":
        violations = _src_scripts_violations(facts)
        expected_target = "scripts.foo"
        message = "src/ 反向依赖 scripts/：\n"
    else:
        violations = _generic_dependency_violations(facts)
        expected_target = "src.real.rm65"
        message = "通用层违规依赖机体包：\n"

    assert violations == [f"{diagnostic_path}:1 -> {expected_target}"], message
    record = next(item for item in facts if item.lexical_path == lexical)
    assert record.lexical_path == lexical
    assert record.relative_path == diagnostic_path


# ── 2. 生产消费者已切新路径 ───────────────────────────────────────────────────
def test_only_allowlisted_legacy_consumer_imports_remain(
    import_scan_facts: tuple[_ImportScanRecord, ...],
) -> None:
    """``src/``、``scripts/`` 中旧迁移路径 import 只允许列明的兼容边。"""
    violations: list[str] = []
    for record in import_scan_facts:
        rel = record.relative_path
        for lineno, target in record.targets:
            if not _matches(
                target,
                prefixes=("src.real.diagnostics",),
                exact=_LEGACY_ALL_MODULES,
            ):
                continue
            if (rel, target) not in _ALLOWED_LEGACY_CONSUMER_IMPORTS:
                violations.append(f"{rel}:{lineno} -> {target}")
    assert violations == [], (
        "生产消费者仍在使用旧迁移路径（应改新包路径）：\n" + "\n".join(violations)
    )


def test_runner_factory_keeps_legacy_lazy_imports_for_monkeypatch() -> None:
    """A2 兼容边：``rm65/runner_factory.py`` 函数内保留两条旧路径 lazy import。"""
    path = REPO_ROOT / "src" / "real" / "rm65" / "runner_factory.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parents = _parent_map(tree)
    found: dict[str, ast.ImportFrom] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module not in {"src.real.fake_robot", "src.real.robot_interface"}:
            continue
        found[node.module] = node
        ancestors = []
        current: ast.AST | None = node
        while current in parents:
            current = parents[current]
            ancestors.append(current)
        assert any(
            isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef))
            for ancestor in ancestors
        ), f"{node.module} 的兼容 import 必须留在函数内（不得提升到模块级）"

    assert set(found) == {"src.real.fake_robot", "src.real.robot_interface"}, (
        "A2 兼容边缺失：runner_factory.py 必须保留 FakeRobot/RobotInterface 的懒导入"
    )
    assert [alias.name for alias in found["src.real.fake_robot"].names] == ["FakeRobot"]
    assert [alias.name for alias in found["src.real.robot_interface"].names] == [
        "RobotInterface"
    ]


@pytest.mark.parametrize(
    ("rel_path", "legacy_module", "symbols"),
    _A2_COMPAT_EDGES,
    ids=[edge[0].rsplit("/", 1)[-1] for edge in _A2_COMPAT_EDGES],
)
def test_impl_resolves_a2_compat_symbols_through_legacy_facade(
    rel_path: str, legacy_module: str, symbols: tuple[str, ...]
) -> None:
    """A2 兼容边：实现模块在函数内经旧 facade 解析历史 patch 目标。"""
    import importlib

    path = REPO_ROOT / rel_path
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    parents = _parent_map(tree)
    found: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.ImportFrom) or node.module != legacy_module:
            continue
        ancestor = parents.get(node)
        inside_function = False
        while ancestor is not None:
            if isinstance(ancestor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside_function = True
                break
            ancestor = parents.get(ancestor)
        assert inside_function, (
            f"{rel_path} 对 {legacy_module} 的兼容 import 必须留在函数内"
            f"（不得提升到模块级，否则 patch 生效时机不可靠）"
        )
        found.update(alias.name for alias in node.names)

    missing = set(symbols) - found
    assert not missing, f"{rel_path} 缺少 A2 兼容边解析：{sorted(missing)}"

    # 旧 facade 与新实现是同一批对象（兼容边不引入第二份实现）
    legacy = importlib.import_module(legacy_module)
    for symbol in symbols:
        assert hasattr(legacy, symbol), f"{legacy_module} 缺少 {symbol}"


# ── 3. facade 同一对象核对（28 个迁移模块）────────────────────────────────────
def test_facade_symbols_forward_identical_objects() -> None:
    """28 个旧模块 facade 逐符号转发同一对象，``__module__`` 指向新包。"""
    import importlib

    assert len(_FACADE_TARGETS) == 28, "迁移模块清单应恰好 28 个"

    problems: list[str] = []
    for facade_name, impl_name in sorted(_FACADE_TARGETS.items()):
        facade = importlib.import_module(facade_name)
        impl = importlib.import_module(impl_name)
        if facade is impl:
            problems.append(f"{facade_name} 与实现模块是同一文件（应在旧路径新建 facade）")

        path = _module_path(facade_name)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        definitions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if definitions:
            problems.append(f"{facade_name} 含函数/类定义，疑似第二份实现")

        forwarded: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == impl_name:
                for alias in node.names:
                    if alias.asname != alias.name:
                        problems.append(
                            f"{facade_name} 的 {alias.name} 未写成 'X as X' 转发"
                        )
                    forwarded.append(alias.name)
        if not forwarded:
            problems.append(f"{facade_name} 未找到来自 {impl_name} 的转发导入")

        for name in forwarded:
            if not hasattr(impl, name):
                problems.append(f"{impl_name} 缺少符号 {name}")
                continue
            facade_obj = getattr(facade, name)
            impl_obj = getattr(impl, name)
            if facade_obj is not impl_obj:
                problems.append(f"{facade_name}.{name} 与实现不是同一对象")
                continue
            module_attr = getattr(facade_obj, "__module__", None)
            if not isinstance(module_attr, str):
                continue
            # 定义归属不得落在旧 facade/旧迁移模块上；凡位于 ``src.real.`` 下，
            # 必须是新子包（rm65 / r1d）或顶层通用模块。跨模块再导出
            # （如 r1d_diagnostics 转发 unitree_r1d_interface 的符号）是允许的。
            is_legacy_definition = _matches(
                module_attr,
                prefixes=("src.real.diagnostics",),
                exact=_LEGACY_ALL_MODULES,
            ) or module_attr == facade_name
            in_new_package = (
                module_attr.startswith(("src.real.rm65", "src.real.r1d"))
                or module_attr in _GENERIC_REAL_MODULES
            )
            if is_legacy_definition or (
                module_attr.startswith("src.real.") and not in_new_package
            ):
                problems.append(
                    f"{facade_name}.{name} 的 __module__={module_attr} "
                    "未指向新包（可能仍是旧 facade 定义或缺少迁移）"
                )

    assert problems == [], "facade 转发核对失败：\n" + "\n".join(problems)


# ── 4. 导入顺序无副作用（子进程）──────────────────────────────────────────────
# 子进程脚本：预置"缺 SDK"元路径拦截器与"禁止模型加载"spy，再按给定顺序 import，
# 最后汇报 sys.modules/线程数/写盘情况；任何 import 期副作用都会体现在 JSON 里。
_SIDE_EFFECT_TEMPLATE = """\
import importlib
import json
import sys
import threading
from pathlib import Path

import src.utils.mujoco_loader as _loader

_loader_calls = []


def _forbid_model_load(*args, **kwargs):
    _loader_calls.append(1)
    raise AssertionError("import 期不得加载 MuJoCo 模型")


_loader.load_mujoco_model = _forbid_model_load

_BLOCKED_ROOTS = {"unitree_sdk2py", "Robotic_Arm", "rm_robot_interface"}
_sdk_attempts = []


class _SdkBlocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _BLOCKED_ROOTS:
            _sdk_attempts.append(fullname)
            raise ModuleNotFoundError(fullname)
        return None


sys.meta_path.insert(0, _SdkBlocker())

for _name in __TARGETS__:
    importlib.import_module(_name)

_payload = {
    "sdk_modules": sorted(n for n in sys.modules if n.split(".")[0] in _BLOCKED_ROOTS),
    "sdk_attempts": _sdk_attempts,
    "threads": threading.active_count(),
    "model_load_calls": len(_loader_calls),
    # 说明：``src.real.rm65.replay_pipeline`` 在基点提交（2429a16）就模块级依赖
    # ``src.ilqt.planning_env``（纯计算模块，不加载 MuJoCo 模型），属既有设计而非
    # 本次迁移引入的副作用；这里只禁模型/环境装配模块与 scripts/tests 反向依赖。
    "heavy_modules": sorted(
        n for n in sys.modules
        if n in {"src.robot.rm65_env", "src.robot.model_building"}
        or n.startswith("scripts.")
        or n.startswith("tests.")
    ),
    "cwd_files": sorted(p.name for p in Path.cwd().iterdir()),
    "has_rm65": "src.real.rm65" in sys.modules,
    "has_r1d": "src.real.r1d" in sys.modules,
}
print(json.dumps(_payload))
"""

_IMPORT_ORDER_CASES: tuple[tuple[str, tuple[str, ...], dict[str, bool]], ...] = (
    (
        "仅顶层包",
        ("src.real",),
        {"has_rm65": False, "has_r1d": False},
    ),
    (
        "子包优先",
        ("src.real.rm65", "src.real.r1d"),
        {"has_rm65": True, "has_r1d": True},
    ),
    (
        "旧 facade 优先",
        (
            "src.real.config",
            "src.real.safety_monitor",
            "src.real.real_runner",
            "src.real.r1d_config",
            "src.real.r1d_diagnostics",
            "src.real.diagnostics.writing",
            "src.real.unitree_r1d_interface",
        ),
        {"has_rm65": True, "has_r1d": True},
    ),
    (
        "顶层包再子包",
        ("src.real", "src.real.rm65.replay_pipeline", "src.real.r1d.diagnostics"),
        {"has_rm65": True, "has_r1d": True},
    ),
    (
        "先 r1d 后 rm65",
        (
            "src.real.r1d.diagnostics.evaluation",
            "src.real.r1d.r1d_transport",
            "src.real.rm65.replay_pipeline",
            "src.real.rm65.safety_monitor",
        ),
        {"has_rm65": True, "has_r1d": True},
    ),
)


def _subprocess_env(*, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """构造子进程环境：以仓库根为唯一 PYTHONPATH，禁用字节码写盘。"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    env.pop("PYTHONHOME", None)
    if extra:
        env.update(extra)
    return env


def _run_python(
    code: str,
    *,
    cwd: Path,
    extra_env: Mapping[str, str] | None = None,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    """以绝对解释器路径执行一段 Python 代码（子进程导入副作用探测）。"""
    return subprocess.run(
        [PYTHON, "-c", code],
        cwd=str(cwd),
        env=_subprocess_env(extra=extra_env),
        capture_output=True,
        check=False,
        text=True,
        timeout=timeout,
    )


def _parse_payload(proc: subprocess.CompletedProcess[str]) -> dict[str, object]:
    """解析子进程 stdout 的 JSON 载荷；失败时把 stderr 带进断言消息。"""
    assert proc.returncode == 0, f"子进程失败：\n{proc.stdout}\n{proc.stderr}"
    return json.loads(proc.stdout)


@pytest.mark.parametrize(
    ("order_name", "targets", "expected"),
    _IMPORT_ORDER_CASES,
    ids=[case[0] for case in _IMPORT_ORDER_CASES],
)
def test_import_order_has_no_side_effects(
    order_name: str,
    targets: tuple[str, ...],
    expected: dict[str, bool],
    tmp_path: Path,
) -> None:
    """不同导入顺序下：无 SDK、无线程、无模型加载、无写盘。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    mpl_config = tmp_path / "mpl"
    script = _SIDE_EFFECT_TEMPLATE.replace("__TARGETS__", repr(list(targets)))
    proc = _run_python(
        script, cwd=cwd, extra_env={"MPLCONFIGDIR": str(mpl_config)}
    )
    payload = _parse_payload(proc)

    assert payload["sdk_modules"] == [], f"{order_name}：import 期加载了 SDK"
    assert payload["sdk_attempts"] == [], f"{order_name}：import 期尝试导入 SDK"
    assert payload["threads"] == 1, f"{order_name}：import 期启动了线程"
    assert payload["model_load_calls"] == 0, f"{order_name}：import 期加载了模型"
    assert payload["heavy_modules"] == [], f"{order_name}：import 期拉了重模块"
    assert payload["cwd_files"] == [], f"{order_name}：import 期在 cwd 写盘"
    for key, expected_value in expected.items():
        assert payload[key] is expected_value, (
            f"{order_name}：{key} 期望 {expected_value}，实际 {payload[key]}"
        )


_ALL_MODULES_TEMPLATE = """\
import importlib
import json
import pkgutil
import sys
import threading
from pathlib import Path

import src.real as _package
import src.utils.mujoco_loader as _loader

_loader_calls = []


def _forbid_model_load(*args, **kwargs):
    _loader_calls.append(1)
    raise AssertionError("import 期不得加载 MuJoCo 模型")


_loader.load_mujoco_model = _forbid_model_load

_BLOCKED_ROOTS = {"unitree_sdk2py", "Robotic_Arm", "rm_robot_interface"}
_sdk_attempts = []


class _SdkBlocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in _BLOCKED_ROOTS:
            _sdk_attempts.append(fullname)
            raise ModuleNotFoundError(fullname)
        return None


sys.meta_path.insert(0, _SdkBlocker())

_names = sorted(
    module.name for module in pkgutil.walk_packages(_package.__path__, "src.real.")
)
_failures = []
for _name in _names:
    try:
        importlib.import_module(_name)
    except Exception as exc:  # noqa: BLE001 - 汇总所有导入失败
        _failures.append(f"{_name}: {type(exc).__name__}: {exc}")

_generic = __GENERIC__
_payload = {
    "module_count": len(_names),
    "failures": _failures,
    "generic_present": sorted(n for n in _generic if n in sys.modules),
    "sdk_modules": sorted(n for n in sys.modules if n.split(".")[0] in _BLOCKED_ROOTS),
    "sdk_attempts": _sdk_attempts,
    "threads": threading.active_count(),
    "model_load_calls": len(_loader_calls),
    "cwd_files": sorted(p.name for p in Path.cwd().iterdir()),
}
print(json.dumps(_payload))
"""


def test_all_real_modules_import_without_sdk(tmp_path: Path) -> None:
    """缺 SDK 环境下全部 ``src.real`` 模块可导入，SDK/模型/线程/写盘均无副作用。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    mpl_config = tmp_path / "mpl"
    script = _ALL_MODULES_TEMPLATE.replace(
        "__GENERIC__", repr(sorted(_GENERIC_REAL_MODULES))
    )
    proc = _run_python(
        script, cwd=cwd, extra_env={"MPLCONFIGDIR": str(mpl_config)}
    )
    payload = _parse_payload(proc)

    assert payload["failures"] == [], "缺 SDK 导入失败：\n" + "\n".join(
        payload["failures"]
    )
    assert payload["module_count"] >= 60, (
        f"src.real 模块数量异常：{payload['module_count']}（应覆盖全部实现与 facade）"
    )
    assert payload["generic_present"] == sorted(_GENERIC_REAL_MODULES), (
        "通用层 6 个模块必须可导入"
    )
    assert payload["sdk_modules"] == []
    assert payload["sdk_attempts"] == [], "import 期存在 SDK 导入尝试（惰性契约被破坏）"
    assert payload["threads"] == 1
    assert payload["model_load_calls"] == 0
    assert payload["cwd_files"] == []


# ── 5. CLI 无副作用与 cwd 独立性（非仓库 cwd）─────────────────────────────────
_CLI_HELP_CASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("scripts/run_real_robot.py", ()),
    ("scripts/replay_trajectory.py", ()),
    ("scripts/trajectory_studio.py", ()),
    ("scripts/tools/inspect_trajectory.py", ()),
    ("scripts/tools/test_unitree_r1d.py", ()),
    ("scripts/tools/bench_r1d_transport_publish.py", ()),
    ("scripts/tools/joint_tracking_test.py", ()),
)


def _run_script(
    relative_path: str,
    args: Sequence[str],
    *,
    cwd: Path,
    extra_env: Mapping[str, str] | None = None,
    timeout: float = 180.0,
) -> subprocess.CompletedProcess[str]:
    """从给定 cwd 以绝对路径运行仓库内脚本（CLI 契约探测）。"""
    return subprocess.run(
        [PYTHON, str(REPO_ROOT / relative_path), *args],
        cwd=str(cwd),
        env=_subprocess_env(extra=extra_env),
        capture_output=True,
        check=False,
        text=True,
        timeout=timeout,
    )


@pytest.mark.parametrize(
    ("relative_path", "extra_args"),
    _CLI_HELP_CASES,
    ids=[case[0] for case in _CLI_HELP_CASES],
)
def test_cli_help_from_non_repo_cwd(
    relative_path: str,
    extra_args: tuple[str, ...],
    tmp_path: Path,
) -> None:
    """无硬件 CLI 从非仓库 cwd 跑 ``--help``：退出码 0、无 traceback、无写盘。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    mpl_config = tmp_path / "mpl"
    proc = _run_script(
        relative_path,
        ["--help", *extra_args],
        cwd=cwd,
        extra_env={"MPLCONFIGDIR": str(mpl_config)},
    )
    assert proc.returncode == 0, (
        f"{relative_path} --help 退出码 {proc.returncode}\n{proc.stderr[-4000:]}"
    )
    assert "Traceback" not in proc.stderr, f"{relative_path} --help 泄漏 traceback"
    assert [p.name for p in cwd.iterdir()] == [], f"{relative_path} --help 在 cwd 写盘"


def test_cli_invalid_argument_keeps_existing_error_code(tmp_path: Path) -> None:
    """非法参数走 argparse 既有错误码（2），且不泄漏 traceback。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    mpl_config = tmp_path / "mpl"
    proc = _run_script(
        "scripts/run_real_robot.py",
        ["--definitely-not-a-real-flag"],
        cwd=cwd,
        extra_env={"MPLCONFIGDIR": str(mpl_config)},
    )
    assert proc.returncode == 2, (
        f"非法参数退出码应为 2，实际 {proc.returncode}\n{proc.stderr[-4000:]}"
    )
    assert "Traceback" not in proc.stderr
    assert "unrecognized arguments" in proc.stderr
    assert [p.name for p in cwd.iterdir()] == []


_CONNECT_IMPORT_TEMPLATE = """\
import json
import sys
import threading

import scripts.tools.test_real_robot._connect as helper

_BLOCKED_ROOTS = {"unitree_sdk2py", "Robotic_Arm", "rm_robot_interface"}
_payload = {
    "helpers": {
        name: callable(getattr(helper, name, None))
        for name in (
            "load_and_connect",
            "init_algo",
            "pre_motion_check",
            "home_to_pose",
            "safe_disconnect",
        )
    },
    "sdk_modules": sorted(n for n in sys.modules if n.split(".")[0] in _BLOCKED_ROOTS),
    "threads": threading.active_count(),
}
print(json.dumps(_payload))
"""


def test_connect_helper_import_does_not_touch_hardware(tmp_path: Path) -> None:
    """``_connect`` 仅 import 不连接硬件：helper 可调用、无 SDK 加载、无线程。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    proc = _run_python(_CONNECT_IMPORT_TEMPLATE, cwd=cwd)
    payload = _parse_payload(proc)
    assert payload["sdk_modules"] == [], "_connect 导入期加载了 SDK"
    assert payload["threads"] == 1, "_connect 导入期启动了线程"
    helpers = payload["helpers"]
    assert isinstance(helpers, dict)
    assert all(helpers.values()), f"_connect 缺少 helper 函数：{helpers}"


# ── 6. 路径与 provenance 不随 cwd 漂移 ────────────────────────────────────────
_PROVENANCE_TEMPLATE = """\
import json
import subprocess
from pathlib import Path

import src.real.rm65.replay_pipeline as replay_pipeline
import src.real.rm65.runner_factory as runner_factory
import src.real.r1d.r1d_diagnostics as r1d_diagnostics

_expected_sha = subprocess.run(
    ["git", "rev-parse", "HEAD"],
    cwd=__REPO_ROOT__,
    capture_output=True,
    text=True,
    check=True,
).stdout.strip()

_payload = {
    "model_path": str(runner_factory._RM65_MODEL_PATH),
    "model_exists": runner_factory._RM65_MODEL_PATH.is_file(),
    "config_path": str(replay_pipeline._DEFAULT_CONFIG_PATH),
    "config_exists": replay_pipeline._DEFAULT_CONFIG_PATH.is_file(),
    "sha": r1d_diagnostics._git_commit_sha(),
    "expected_sha": _expected_sha,
    "cwd_files": sorted(p.name for p in Path.cwd().iterdir()),
}
print(json.dumps(_payload))
"""


def _git_head_sha() -> str:
    """读取当前工作树 HEAD 提交 SHA（与 provenance 实现同源）。"""
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def test_paths_and_provenance_are_cwd_independent(tmp_path: Path) -> None:
    """模型路径/默认配置/Git SHA 从非仓库 cwd 仍指向本工作树。"""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    expected_sha = _git_head_sha()
    script = _PROVENANCE_TEMPLATE.replace("__REPO_ROOT__", repr(str(REPO_ROOT)))
    proc = _run_python(script, cwd=cwd)
    payload = _parse_payload(proc)

    assert payload["model_path"] == str(
        (REPO_ROOT / "src" / "robot" / "rm65_model.xml").resolve()
    )
    assert payload["model_exists"] is True
    assert payload["config_path"] == str(
        (REPO_ROOT / "configs" / "real_robot.yaml").resolve()
    )
    assert payload["config_exists"] is True
    assert payload["sha"] == expected_sha
    assert payload["expected_sha"] == expected_sha
    assert payload["cwd_files"] == []


def test_git_sha_stable_from_repo_and_non_repo_cwd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``_git_commit_sha()`` 在仓库 cwd 与非仓库 cwd 下返回同一 HEAD SHA。"""
    from src.real.r1d import r1d_diagnostics

    expected_sha = _git_head_sha()
    assert r1d_diagnostics._git_commit_sha() == expected_sha
    monkeypatch.chdir(tmp_path)
    assert r1d_diagnostics._git_commit_sha() == expected_sha


# ── 7. 历史 monkeypatch 兼容边运行期断言 ─────────────────────────────────────
def test_fake_robot_facade_patch_is_used_by_mock_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """patch ``src.real.fake_robot.FakeRobot`` 后 mock 工厂真实路径使用替身。"""
    import numpy as np

    from src.real.rm65.config import RealRobotConfig
    from src.real.rm65.runner_factory import INIT_Q, build_robot_arm
    from src.robot.robot_profile import (
        default_rm65_profile_path,
        load_robot_profile,
    )

    class _SpyFakeRobot:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.args = args
            self.kwargs = kwargs

    monkeypatch.setattr("src.real.fake_robot.FakeRobot", _SpyFakeRobot)
    profile = load_robot_profile(default_rm65_profile_path())
    arm = build_robot_arm(
        RealRobotConfig(), profile=profile, mock=True, init_q=INIT_Q
    )
    assert isinstance(arm, _SpyFakeRobot)
    assert isinstance(arm.kwargs["init_q"], np.ndarray)


def test_robot_interface_facade_patch_is_used_by_real_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """patch ``src.real.robot_interface.RobotInterface`` 后真机工厂使用替身。"""
    from src.real.rm65 import runner_factory
    from src.real.rm65.config import RealRobotConfig
    from src.real.rm65.runner_factory import INIT_Q
    from src.robot.robot_profile import (
        default_rm65_profile_path,
        load_robot_profile,
    )

    class _SpyRobotInterface:
        def __init__(self, config: object) -> None:
            self.config = config

    # 仅替换绑定布局校验，避免契约测试加载 MuJoCo 模型；驱动构造仍走真实分支。
    monkeypatch.setattr(
        runner_factory, "validate_rm65_runtime", lambda profile, binding: None
    )
    monkeypatch.setattr(
        "src.real.robot_interface.RobotInterface", _SpyRobotInterface
    )
    profile = load_robot_profile(default_rm65_profile_path())
    arm = runner_factory.build_robot_arm(
        RealRobotConfig(),
        profile=profile,
        mock=False,
        init_q=INIT_Q,
        binding=object(),
    )
    assert isinstance(arm, _SpyRobotInterface)


def test_time_module_reexport_patch_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """facade 与实现共享同一 ``time`` 模块对象，字符串 patch 两侧同时生效。"""
    import time as time_module

    import src.real.real_runner as old_real_runner
    import src.real.rm65.real_runner as new_real_runner
    import src.real.rm65.robot_interface as new_robot_interface
    import src.real.robot_interface as old_robot_interface

    assert old_real_runner.time is time_module
    assert new_real_runner.time is time_module
    assert old_robot_interface.time is time_module
    assert new_robot_interface.time is time_module

    def _noop_sleep(seconds: float) -> None:
        return None

    def _fake_perf_counter() -> float:
        return 0.0

    monkeypatch.setattr("src.real.real_runner.time.sleep", _noop_sleep)
    monkeypatch.setattr(
        "src.real.robot_interface.time.perf_counter", _fake_perf_counter
    )
    assert new_real_runner.time.sleep is _noop_sleep
    assert new_robot_interface.time.perf_counter is _fake_perf_counter


def test_diagnostics_writing_module_patch_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``src.real.diagnostics.writing`` 重导出 csv/np/json，patch 后实现模块同生效。"""
    import csv as csv_module
    import json as json_module

    import numpy as np

    import src.real.diagnostics.writing as old_writing
    import src.real.r1d.diagnostics.writing as new_writing

    assert old_writing.csv is csv_module
    assert new_writing.csv is csv_module
    assert old_writing.np is np
    assert new_writing.np is np
    assert old_writing.json is json_module
    assert new_writing.json is json_module

    def _fake_csv_writer(*args: object, **kwargs: object) -> object:
        return object()

    def _fake_savez(*args: object, **kwargs: object) -> None:
        return None

    def _fake_json_dump(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(
        "src.real.diagnostics.writing.csv.writer", _fake_csv_writer
    )
    monkeypatch.setattr(
        "src.real.diagnostics.writing.np.savez", _fake_savez
    )
    monkeypatch.setattr(
        "src.real.diagnostics.writing.json.dump", _fake_json_dump
    )
    assert new_writing.csv.writer is _fake_csv_writer
    assert new_writing.np.savez is _fake_savez
    assert new_writing.json.dump is _fake_json_dump
