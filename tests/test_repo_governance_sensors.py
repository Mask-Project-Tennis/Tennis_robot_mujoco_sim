"""仓库治理静态传感器测试（S2）。

本文件把可机器判定、过去只靠自然语言反复叮嘱的仓库治理红线固化为确定性、离线、
零物理仿真推进的静态测试（总运行时间目标 < 3 秒）。每项传感器对应一条治理规范
（来源：``AGENTS.md``「事实来源与边界」「编码规范」、
``docs/agent_maintainability_governance.md`` §5–§8、``skills/file_management.md``
与设计规格 §4.2）：

1. ``test_mujoco_from_xml_path_only_in_loader``：MuJoCo 模型必须统一经
   ``src/utils/mujoco_loader.py::load_mujoco_model()`` 加载（Windows 非 ASCII 路径
   兼容，且加载前清理 MuJoCo 3.9 资产缓存），因此只有该模块允许出现
   ``.from_xml_path(...)`` 调用。
2. ``test_src_never_imports_scripts_and_packages_have_init``：依赖方向
   ``src/`` 不得反向导入 ``scripts/``（含函数内延迟导入）；``src/`` 下凡直接含
   ``.py`` 的目录都必须是正规包（``__init__.py`` 齐全）。
3. ``test_all_subpackage_compatibility_facades_share_object_identity``：12 组非
   ``src.real`` 子包兼容 facade 必须与实现包共享同一对象（``is`` 相同），禁止第二份
   实现；``src.real`` 的 28 条兼容路径由 ``tests/test_real_package_contracts.py``
   专项守护，此处不重复复制注册表。
4. ``test_tracked_markdown_links_and_doc_reachability``：被跟踪 Markdown（排除第三方
   ``assets/``，并跳过围栏代码块）必须相对链接可解析、无 ``#L<数字>`` 行号锚点、
   活跃导航文档正文不得在反引号内用 ``src/....py:<数字>`` 脆弱行号定位；同时
   ``docs/`` 一级文档与模块 README 必须可达、``docs/superpowers/`` 不得被跟踪、
   ``.gitignore`` 不得保留冗余 ``result/``。
5. ``test_r1d_hardware_configs_enforce_null_until_verified_and_no_provisional``：
   R1D 硬件配置在 ``verified: false`` 时未知字段必须显式 ``null``（禁止
   ``provisional_fields`` / ``simulation_only: true`` 代填），同时为 G3/G4 实测后
   ``verified: true`` 回填实测值保留向前兼容。校验逻辑抽成纯内存辅助函数
   ``_validate_hardware_config``，本文件另用合成 dict 覆盖正/反边界。

所有 ``.py`` 文件统一用 ``encoding="utf-8-sig"`` 读取，以兼容历史上含 UTF-8 BOM
的归档脚本（如 ``scripts/archive/exp/run_tcp_limit_experiment_v2.py``）。
"""

from __future__ import annotations

import ast
import functools
import importlib
import re
import subprocess
import sys
import types
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath

import yaml  # type: ignore[import-untyped]  # PyYAML 无类型存根，精确抑制避免新增 mypy 基线失败项

# 仓库根：本文件位于 <repo>/tests/ 下；facade 传感器需要从仓库根导入 src/scripts 包。
REPO_ROOT: Path = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# 唯一允许调用 ``.from_xml_path(...)`` 的加载器模块（仓库相对 POSIX 路径）。
_MUJOCO_LOADER_MODULE: str = "src/utils/mujoco_loader.py"

# 12 组非 src.real 子包兼容 facade：(新实现包, 旧兼容 facade)。
# 说明：src.real 的 28 条兼容路径由 tests/test_real_package_contracts.py 专项守护，
# 此处不重复复制其注册表（避免两份事实来源漂移）。
_FACADE_GROUPS: tuple[tuple[str, str], ...] = (
    ("src.robot.model_assets", "src.robot.model_factory"),
    ("src.robot.model_building", "src.robot.model_factory"),
    ("src.sim.configuration", "src.sim.v12_config"),
    ("src.sim.episode", "src.sim.v12_episode"),
    ("src.sim.artifacts", "src.sim.episode_artifacts"),
    ("src.sim.robot_adapters", "src.sim.v12_robot_adapter"),
    ("scripts.exp.tuning_evidence", "scripts.exp.r1d_tuning_evidence"),
    ("scripts.exp.tuning_gates", "scripts.exp.r1d_tuning_gates"),
    ("src.joint_test.run_artifacts", "src.joint_test.artifacts"),
    ("scripts.exp.paper_smoke", "scripts.exp.run_r1d_paper_smoke"),
    ("scripts.extract.paired_analysis", "scripts.extract.paired_stats"),
    ("scripts.plot.paper", "scripts.plot.paper_figs"),
)

# R1D 硬件配置（真实硬件参数唯一来源）：除顶层禁令外，还必须满足 verified→null 契约。
_R1D_HARDWARE_CONFIGS: tuple[str, ...] = (
    "configs/robots/r1d_hardware_left.yaml",
    "configs/robots/r1d_hardware_right.yaml",
)
# 验收/重演模板：只要求顶层不出现 provisional_fields / simulation_only: true。
_R1D_TEMPLATE_CONFIGS: tuple[str, ...] = (
    "configs/robots/r1d_acceptance_template.yaml",
    "configs/robots/r1d_replay_template.yaml",
)
# 未验证时必须是显式 None 的字段清单（硬编码自硬件配置字段契约）。
_CALIBRATION_NULL_FIELDS: tuple[str, ...] = ("joint_signs", "joint_offsets_rad")
_LIMIT_NULL_FIELDS: tuple[str, ...] = (
    "q_lower_rad",
    "q_upper_rad",
    "dq_limit_rad_s",
    "tau_limit_nm",
    "kp_nm_per_rad",
    "kd_nms_per_rad",
)

# “活跃导航/主文档”精确作用域：根文档、docs/ 一级文档、模块 README 与 skills/。
_ACTIVE_ROOT_DOCS: frozenset[str] = frozenset(
    {"AGENTS.md", "README.md", "README.zh-CN.md"}
)

# Markdown 解析模式：围栏代码块 / 行内代码 / 行内链接 / 外部 scheme / 行号定位。
# 开围栏捕获围栏字符与长度（可带 info string）；闭围栏要求同字符、长度不少于开启
# 长度且其后只有空白（CommonMark），避免 4 反引号块内的 ```python 提前闭合。
_FENCED_CODE_PATTERN = re.compile(r"^\s{0,3}(`{3,}|~{3,})(?P<info>.*)$")
_FENCED_CODE_CLOSE_PATTERN = re.compile(r"^\s{0,3}(`{3,}|~{3,})\s*$")
_INLINE_CODE_PATTERN = re.compile(r"`([^`\n]*)`")
_MARKDOWN_INLINE_LINK_PATTERN = re.compile(
    r"\[[^\]]*\]\(\s*(<[^<>]*>|[^()\s]+)(?:\s+[\"'][^\"']*[\"'])?\s*\)"
)
_EXTERNAL_LINK_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9+.\-]*:")
_FRAGILE_LINE_REFERENCE_PATTERN = re.compile(r"src/[^\s`]*\.py:\d")
_LINE_NUMBER_ANCHOR_PATTERN = re.compile(r"#L\d+")

# 相对链接越出仓库根时的哨兵（调用方应按违规处理，不回退到宿主文件系统检查）。
_OUT_OF_ROOT: str = "<out-of-root>"

# 允许链接到“存在但未纳入 Git 跟踪”的本地/产物目录（.gitignore 覆盖，不随仓库分发；
# 见 AGENTS.md「目录与模块索引」与 skills/file_management.md 的本地目录口径）。
_UNTRACKED_LOCAL_PREFIXES: tuple[str, ...] = (
    "paper/",
    "results/",
    "logs/",
    "experiment_data/",
    "docs/architecture/",
    "docs/superpowers/",
    "assets/",
    "plans/",
    "reference/",
    "resource/",
)


def _relative_to_repo(path: Path) -> str:
    """把仓库内绝对路径转换为仓库相对 POSIX 路径字符串。

    Args:
        path: 仓库内文件或目录的绝对路径。

    Returns:
        以 ``/`` 分隔的仓库相对路径。
    """
    return path.relative_to(REPO_ROOT).as_posix()


def _iter_python_files(*roots: str) -> list[Path]:
    """遍历仓库内若干根目录下的全部 ``.py`` 文件（排除任意 ``__pycache__``）。

    Args:
        *roots: 仓库相对根目录名，例如 ``"src"``、``"scripts"``。

    Returns:
        按路径排序的绝对路径列表。
    """
    files: list[Path] = []
    for root in roots:
        base = REPO_ROOT / root
        assert base.is_dir(), f"仓库缺少目录 {root!r}，AST 静态传感器无法扫描"
        files.extend(
            path for path in base.rglob("*.py") if "__pycache__" not in path.parts
        )
    return sorted(files)


@functools.lru_cache(maxsize=None)
def _parse_python_file(path: Path) -> tuple[ast.Module | None, str | None]:
    """以 ``utf-8-sig`` 解析单个 ``.py`` 文件；语法错误转成可操作治理违规描述。

    解析结果在进程内缓存，供测试 1（``src`` + ``scripts``）与测试 2（``src``）
    复用同一份语法树，避免重复解析近 500 个文件而拖慢一次测试运行。

    Args:
        path: 待解析的 Python 文件绝对路径。

    Returns:
        ``(语法树, None)``；解析失败时返回 ``(None, 违规描述)``。
    """
    try:
        source = path.read_text(encoding="utf-8-sig")
        return ast.parse(source, filename=str(path)), None
    except SyntaxError as error:
        return None, (
            f"{_relative_to_repo(path)}:{error.lineno}: ast.parse 失败"
            f"（{error.msg}）；AST 静态传感器要求全仓 Python 源码可被 Python 3.11 解析"
        )


def _module_public_symbols(
    module: types.ModuleType, *, use_dunder_all: bool
) -> set[str]:
    """返回模块的公开符号名集合。

    Args:
        module: 已导入的模块对象。
        use_dunder_all: 为 True 且模块定义了 ``__all__`` 时以 ``__all__`` 为准；
            否则取 ``vars(module)`` 中非下划线名。

    Returns:
        公开符号名集合。``vars()`` 回退分支会排除 import 机制挂到包对象上的子模块
        （例如 ``scripts.plot.paper.tables`` 子模块 vs facade 中同名 ``tables``
        函数）：子模块属性不是 facade 需要同对象转发的公开符号。
    """
    if use_dunder_all and hasattr(module, "__all__"):
        names = {str(name) for name in module.__all__}
    else:
        names = {name for name in vars(module) if not name.startswith("_")}
    return {
        name
        for name in names
        if not isinstance(getattr(module, name, None), types.ModuleType)
    }


def _collect_from_xml_path_problems(files: list[Path]) -> list[str]:
    """收集直接调用 ``.from_xml_path(...)`` 的违规项（仅允许加载器模块）。

    Args:
        files: 待扫描的 Python 文件绝对路径列表。

    Returns:
        逐条违规描述；空列表表示通过。
    """
    problems: list[str] = []
    for path in files:
        tree, parse_error = _parse_python_file(path)
        if tree is None:
            problems.append(parse_error or f"{_relative_to_repo(path)}: 无法解析")
            continue
        relative_path = _relative_to_repo(path)
        if relative_path == _MUJOCO_LOADER_MODULE:
            continue
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "from_xml_path"
            ):
                problems.append(
                    f"{relative_path}:{node.lineno}: 直接调用 .from_xml_path(...)；"
                    "必须改用 src/utils/mujoco_loader.py 的 load_mujoco_model()"
                    "（Windows 非 ASCII 路径兼容 + 资产缓存清理）"
                )
    return problems


def _collect_scripts_import_problems(files: list[Path]) -> list[str]:
    """收集 ``src/`` 反向导入 ``scripts/`` 的违规项（覆盖函数内延迟导入）。

    Args:
        files: 待扫描的 ``src/`` Python 文件绝对路径列表。

    Returns:
        逐条违规描述；空列表表示通过。
    """
    problems: list[str] = []
    for path in files:
        tree, parse_error = _parse_python_file(path)
        if tree is None:
            problems.append(parse_error or f"{_relative_to_repo(path)}: 无法解析")
            continue
        relative_path = _relative_to_repo(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            for module in modules:
                if module == "scripts" or module.startswith("scripts."):
                    problems.append(
                        f"{relative_path}:{node.lineno}: 违反依赖方向，"
                        f"src/ 导入 {module!r}（src/ 不得依赖 scripts/）"
                    )
    return problems


@functools.lru_cache(maxsize=None)
def _read_repository_text(relative_path: str) -> str:
    """以 ``utf-8-sig`` 读取仓库内文本文件（进程内缓存，供多断言复用）。

    Args:
        relative_path: 仓库相对 POSIX 路径。

    Returns:
        文件全文。
    """
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8-sig")


def _tracked_markdown_files() -> list[str]:
    """用 ``git ls-files`` 取得全部被跟踪 Markdown（去重并保持 git 顺序）。

    Returns:
        仓库相对 POSIX 路径列表。

    Raises:
        AssertionError: git 命令失败时直接失败（给出可操作信息，不静默跳过）。
    """
    completed = subprocess.run(
        ["git", "ls-files", "-z", "*.md", "**/*.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "git ls-files 失败，无法枚举被跟踪 Markdown："
        + completed.stderr.decode("utf-8", "replace")
    )
    unique: list[str] = []
    seen: set[str] = set()
    for item in completed.stdout.decode("utf-8").split("\0"):
        if item and item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


@functools.lru_cache(maxsize=None)
def _tracked_repository_files() -> frozenset[str]:
    """用 ``git ls-files`` 取得仓库全部被跟踪文件路径集合（进程内缓存）。

    Returns:
        仓库相对 POSIX 路径集合（供“存在但未被跟踪的临时文件”检查复用）。

    Raises:
        AssertionError: git 命令失败时直接失败（给出可操作信息，不静默跳过）。
    """
    completed = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    assert completed.returncode == 0, (
        "git ls-files 失败，无法枚举被跟踪文件："
        + completed.stderr.decode("utf-8", "replace")
    )
    return frozenset(
        item for item in completed.stdout.decode("utf-8").split("\0") if item
    )


def _iter_markdown_content_lines(text: str) -> Iterator[tuple[int, str]]:
    """迭代 Markdown 非围栏代码块正文行（含未闭合围栏容错）。

    围栏由 ``` 或 ~~~ 开启/关闭。闭合严格按 CommonMark：与开启同字符、长度不少于
    开启长度、且其后只有空白（info string 不允许出现在闭合行）。这样 4 反引号块内
    的 ```python 不会提前闭合。未闭合围栏按“其后全部为代码”处理，避免把围栏内的
    示例路径误判为正式引用。

    Args:
        text: Markdown 全文。

    Yields:
        ``(行号, 行文本)``；行号从 1 开始。
    """
    fence_character: str | None = None
    fence_length = 0
    for line_number, line in enumerate(text.splitlines(), start=1):
        if fence_character is None:
            opening = _FENCED_CODE_PATTERN.match(line)
            if opening is not None:
                fence_character = opening.group(1)[0]
                fence_length = len(opening.group(1))
                continue
            yield line_number, line
            continue
        closing = _FENCED_CODE_CLOSE_PATTERN.match(line)
        if (
            closing is not None
            and closing.group(1)[0] == fence_character
            and len(closing.group(1)) >= fence_length
        ):
            fence_character = None
            fence_length = 0


def _iter_markdown_link_targets(text: str) -> Iterator[tuple[int, str]]:
    """迭代 Markdown 正文行内链接目标。

    Args:
        text: Markdown 全文。

    Yields:
        ``(行号, 原始链接目标)``。
    """
    for line_number, line in _iter_markdown_content_lines(text):
        for match in _MARKDOWN_INLINE_LINK_PATTERN.finditer(line):
            target = match.group(1)
            if target.startswith("<") and target.endswith(">"):
                target = target[1:-1]
            yield line_number, target


def _is_external_markdown_link(target: str) -> bool:
    """判断链接目标是否无需做仓库文件存在性检查。

    Args:
        target: Markdown 链接目标原文。

    Returns:
        外部 URL（任意 scheme）、协议相对 URL 或纯 ``#anchor`` 时为 True。
    """
    return (
        bool(_EXTERNAL_LINK_PATTERN.match(target))
        or target.startswith("//")
        or target.startswith("#")
    )


def _resolve_markdown_link(source: str, target: str) -> str | None:
    """把 Markdown 链接目标解析为仓库相对 POSIX 路径。

    Args:
        source: 链接所在文件的仓库相对 POSIX 路径。
        target: Markdown 链接目标原文（可能带 ``#fragment`` 或 ``?query``）。

    Returns:
        - 外部 URL、纯锚点或空目标：None（无需检查）；
        - 相对路径或仓库根相对路径：规范化后的仓库相对 POSIX 路径；
        - 越出仓库根的路径：``_OUT_OF_ROOT`` 哨兵（调用方按违规处理）。
    """
    if not target or _is_external_markdown_link(target):
        return None
    path_part = target.split("#", 1)[0].split("?", 1)[0]
    if not path_part:
        return None
    if path_part.startswith("/"):
        candidate = PurePosixPath(path_part.lstrip("/"))
    else:
        candidate = PurePosixPath(source).parent / path_part
    parts: list[str] = []
    for part in candidate.parts:
        if part in ("", "."):
            continue
        if part == "..":
            if not parts:
                return _OUT_OF_ROOT
            parts.pop()
            continue
        parts.append(part)
    return "/".join(parts)


def _is_allowed_untracked_local_link(relative_path: str) -> bool:
    """判断相对链接目标是否位于本地/产物目录（允许“存在但未被 Git 跟踪”）。

    这些目录被 ``.gitignore`` 覆盖、不随仓库分发，文档对它们的说明性链接不应因为
    目标未入库而失败；其余目录下的文件链接必须已纳入 Git 跟踪。

    Args:
        relative_path: 仓库相对 POSIX 路径（链接目标解析结果）。

    Returns:
        位于 ``_UNTRACKED_LOCAL_PREFIXES`` 前缀（或目录本身）之下时为 True。
    """
    return any(
        relative_path == prefix.rstrip("/") or relative_path.startswith(prefix)
        for prefix in _UNTRACKED_LOCAL_PREFIXES
    )


def _is_active_governance_doc(relative_path: str) -> bool:
    """判断文件是否为“活跃导航/主文档”（脆弱行号定位禁令的精确作用域）。

    作用域精确定义为：根 ``AGENTS.md``/``README*.md``、``docs/`` 下一级 ``*.md``、
    ``src/**/README.md``、``scripts/**/README.md``、``skills/*.md``。
    ``docs/experiments/`` 与 ``docs/history/`` 属历史溯源材料，不在集合内，
    本传感器不得误伤其中的行号纪事。

    Args:
        relative_path: 仓库相对 POSIX 路径。

    Returns:
        属于活跃文档作用域时为 True。
    """
    if relative_path in _ACTIVE_ROOT_DOCS:
        return True
    if relative_path.startswith("docs/") and relative_path.count("/") == 1:
        return True
    if relative_path.endswith("/README.md") and relative_path.startswith(
        ("src/", "scripts/")
    ):
        return True
    if (
        relative_path.startswith("skills/")
        and relative_path.count("/") == 1
        and relative_path.endswith(".md")
    ):
        return True
    return False


def test_mujoco_from_xml_path_only_in_loader() -> None:
    """MuJoCo 模型只能经 ``load_mujoco_model()`` 加载。

    治理依据：``AGENTS.md``「跨平台注意事项」要求所有
    ``mujoco.MjModel.from_xml_path()`` 调用替换为
    ``src/utils/mujoco_loader.py::load_mujoco_model()``（Windows 非 ASCII 路径复制
    到 ASCII 临时目录；加载前清空 MuJoCo 3.9 资产缓存）。本测试 AST 扫描
    ``src/**/*.py`` 与 ``scripts/**/*.py``，只允许加载器模块自身出现
    ``.from_xml_path(...)`` 调用。
    """
    problems = _collect_from_xml_path_problems(_iter_python_files("src", "scripts"))
    assert not problems, (
        "MuJoCo 模型加载入口治理违规：\n" + "\n".join(f"- {item}" for item in problems)
    )


def test_src_never_imports_scripts_and_packages_have_init() -> None:
    """``src/`` 不得反向导入 ``scripts/``，且源码目录必须是正规包。

    治理依据：``AGENTS.md``「可维护性子包」声明依赖方向
    ``types ← 实现模块 ← facade``、``src/`` 不得 import ``scripts/``；
    ``skills/file_management.md`` 要求新建 Python 包目录必须创建 ``__init__.py``。
    导入检查覆盖整棵 AST（含函数内延迟导入），因为运行期回边同样破坏分层。
    """
    src_files = _iter_python_files("src")
    problems = _collect_scripts_import_problems(src_files)
    python_directories = sorted({path.parent for path in src_files})
    for directory in python_directories:
        if not (directory / "__init__.py").is_file():
            problems.append(
                f"{_relative_to_repo(directory)}/: 目录直接包含 .py 文件但缺少 "
                "__init__.py（文件管理规范：包目录必须创建 __init__.py）"
            )
    assert not problems, (
        "src 依赖方向/包结构治理违规：\n" + "\n".join(f"- {item}" for item in problems)
    )


def test_all_subpackage_compatibility_facades_share_object_identity() -> None:
    """12 组子包兼容 facade 必须与实现包共享同一对象。

    治理依据：``AGENTS.md``「兼容 facade」要求旧模块路径保留兼容入口时必须同对象
    转发（``is`` 相同），禁止第二份实现。本测试逐一导入新实现包与旧 facade，取
    新包公开符号（优先 ``__all__``）与 facade 公开符号的交集，断言交集非空、符号
    在两侧均真实存在（``__all__`` 声明与实际导出一致），且每个符号 ``is`` 相同。

    守护范围与分工：本测试覆盖 12 组**非** ``src.real`` 子包兼容 facade；
    ``src.real`` 的 28 条兼容路径由 ``tests/test_real_package_contracts.py`` 专项
    守护，``scripts.extract.paired_analysis`` 顶层的星号转发与历史导入方式另由
    ``tests/test_paired_analysis_imports.py`` 守护。三处注册表各自单一维护，不互相
    复制，避免事实来源漂移。
    """
    problems: list[str] = []
    for new_name, facade_name in _FACADE_GROUPS:
        try:
            new_package = importlib.import_module(new_name)
            facade = importlib.import_module(facade_name)
        except Exception as error:  # 导入失败本身就是治理违规，需转成可操作清单
            problems.append(
                f"{new_name} <-> {facade_name}: 导入失败（{error!r}）；"
                "兼容入口必须可导入"
            )
            continue
        new_symbols = _module_public_symbols(new_package, use_dunder_all=True)
        facade_symbols = _module_public_symbols(facade, use_dunder_all=False)
        shared_symbols = sorted(new_symbols & facade_symbols)
        if not shared_symbols:
            problems.append(
                f"{new_name} <-> {facade_name}: 公开符号交集为空"
                f"（新包 {len(new_symbols)} 个 / facade {len(facade_symbols)} 个）；"
                "facade 必须重导出实现包的符号"
            )
            continue
        for symbol in shared_symbols:
            # ``__all__`` 声明可能与实际导出漂移：先 hasattr 检查，缺失记入
            # problems，而不是让 AttributeError 打断整条治理清单。
            if not hasattr(new_package, symbol):
                problems.append(
                    f"{new_name}.{symbol}: 在 __all__ 中声明但模块未定义"
                    "（公开符号清单与实际导出不一致）"
                )
                continue
            if not hasattr(facade, symbol):
                problems.append(
                    f"{facade_name}.{symbol}: 新包已导出但 facade 未定义"
                    "（兼容入口必须重导出同一符号）"
                )
                continue
            new_object = getattr(new_package, symbol)
            facade_object = getattr(facade, symbol)
            if new_object is not facade_object:
                problems.append(
                    f"{new_name}.{symbol} is not {facade_name}.{symbol}："
                    f"对象 identity 不一致（{new_object!r} vs {facade_object!r}），"
                    "兼容入口必须同对象转发、禁止第二份实现"
                )
    assert not problems, (
        "子包兼容 facade 对象 identity 治理违规：\n"
        + "\n".join(f"- {item}" for item in problems)
    )


def test_tracked_markdown_links_and_doc_reachability() -> None:
    """被跟踪 Markdown 的链接、行号定位与文档可达性必须满足治理规范。

    覆盖设计规格 §4.2 第 4 项的全部子断言：
    ① 自有相对文件链接目标必须存在（排除第三方 ``assets/``，跳过围栏代码块）；
    ② 禁止 ``#L<数字>`` 行号锚点；
    ③ 活跃导航/主文档正文不得在反引号内用 ``src/....py:<数字>`` 脆弱行号定位；
    ④ ``docs/`` 一级文档必须被 ``docs/README.md`` 或 ``AGENTS.md`` 链接，模块 README
    必须至少有 1 条其它跟踪 Markdown 的入链；
    ⑤ ``docs/superpowers/`` 不得被跟踪，``.gitignore`` 不得保留冗余 ``result/``。
    """
    problems: list[str] = []
    tracked = _tracked_markdown_files()
    # 第三方资产（assets/rm_65/... 下的开源文档）存在大量上游断链，不是本仓库
    # 自有文档，治理传感器不扫描其正文，也不要求其可达。
    scanned_markdown = [path for path in tracked if not path.startswith("assets/")]

    # ① 相对文件链接目标存在性；同时收集“目标 -> 来源”入链关系供 ④ 使用。
    inbound_links: dict[str, set[str]] = {}
    for source in scanned_markdown:
        text = _read_repository_text(source)
        for line_number, target in _iter_markdown_link_targets(text):
            resolved = _resolve_markdown_link(source, target)
            if resolved is None:
                continue
            if resolved == _OUT_OF_ROOT:
                problems.append(
                    f"{source}:{line_number}: 相对链接目标不存在或越出仓库根"
                    f" -> {target!r}（解析为 {resolved!r}）"
                )
            else:
                absolute_target = REPO_ROOT / resolved
                if not absolute_target.exists():
                    problems.append(
                        f"{source}:{line_number}: 相对链接目标不存在或越出仓库根"
                        f" -> {target!r}（解析为 {resolved!r}）"
                    )
                elif absolute_target.is_file():
                    # 存在性不足以证明链接长期有效：未纳入 Git 跟踪的临时文件
                    # 不应成为文档依赖（本地/产物目录除外，见 _UNTRACKED_LOCAL_PREFIXES）。
                    if (
                        not _is_allowed_untracked_local_link(resolved)
                        and resolved not in _tracked_repository_files()
                    ):
                        problems.append(
                            f"{source}:{line_number}: 相对链接目标存在但未被 Git 跟踪"
                            f" -> {target!r}（解析为 {resolved!r}）；"
                            "临时/本地文件不得作为文档依赖，或先 git add 纳入跟踪"
                        )
            inbound_links.setdefault(resolved, set()).add(source)

    # ② 行号锚点禁令：``#L<数字>`` 在非围栏正文中一律视为脆弱定位。
    for source in scanned_markdown:
        for line_number, line in _iter_markdown_content_lines(
            _read_repository_text(source)
        ):
            if _LINE_NUMBER_ANCHOR_PATTERN.search(line):
                problems.append(
                    f"{source}:{line_number}: 禁止 #L<数字> 行号锚点；"
                    "改用符号/标题锚点定位"
                )

    # ③ 活跃文档中反引号内的 ``src/....py:<数字>`` 脆弱行号定位。
    for source in scanned_markdown:
        if not _is_active_governance_doc(source):
            continue
        for line_number, line in _iter_markdown_content_lines(
            _read_repository_text(source)
        ):
            for code_span in _INLINE_CODE_PATTERN.finditer(line):
                content = code_span.group(1)
                if _FRAGILE_LINE_REFERENCE_PATTERN.search(content):
                    problems.append(
                        f"{source}:{line_number}: 活跃文档出现脆弱行号定位 "
                        f"`{content}`；引用源码改用符号/模块名（治理规范 §7）"
                    )

    # ④a docs/ 一级文档必须从 docs/README.md 或 AGENTS.md 可达。
    navigation_targets: set[str] = set()
    for navigation in ("docs/README.md", "AGENTS.md"):
        for _line_number, target in _iter_markdown_link_targets(
            _read_repository_text(navigation)
        ):
            resolved = _resolve_markdown_link(navigation, target)
            if resolved is not None:
                navigation_targets.add(resolved)
    level_one_docs = [
        path
        for path in scanned_markdown
        if path.startswith("docs/") and path.count("/") == 1
    ]
    for document in level_one_docs:
        if document == "docs/README.md":
            continue
        if document not in navigation_targets:
            problems.append(
                f"{document}: docs/ 一级文档不可达；必须被 docs/README.md 或 "
                "AGENTS.md 链接（file_management 文档导航规则）"
            )

    # ④b 模块 README 必须有来自其它跟踪 Markdown 的入链（排除 scripts/archive/）。
    module_readmes = [
        path
        for path in scanned_markdown
        if path.endswith("/README.md")
        and path.startswith(("src/", "scripts/"))
        and not path.startswith("scripts/archive/")
    ]
    for readme in module_readmes:
        external_sources = inbound_links.get(readme, set()) - {readme}
        if not external_sources:
            problems.append(
                f"{readme}: 模块 README 0 入链（孤儿模块说明）；"
                "必须在 src/README.md、scripts/README.md 或上层 README 补入口链接"
            )

    # ⑤ 误跟踪的 docs/superpowers/ 与冗余 .gitignore result/ 收口。
    superpowers = subprocess.run(
        ["git", "ls-files", "-z", "docs/superpowers/"],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    if superpowers.returncode != 0:
        problems.append(
            "git ls-files docs/superpowers/ 失败："
            + superpowers.stderr.decode("utf-8", "replace")
        )
    elif superpowers.stdout.decode("utf-8").strip("\0"):
        tracked_superpowers = [
            item
            for item in superpowers.stdout.decode("utf-8").split("\0")
            if item
        ]
        problems.append(
            "docs/superpowers/ 下仍存在被 Git 跟踪的文件（过程资料不入库）："
            + ", ".join(tracked_superpowers)
        )
    gitignore_lines = [
        line.strip()
        for line in _read_repository_text(".gitignore").splitlines()
    ]
    if "result/" in gitignore_lines:
        problems.append(
            ".gitignore 仍包含冗余忽略项 result/；标准运行输出目录只有 results/，"
            "拼写误建的 result/ 不应被忽略规则长期保留"
        )

    assert not problems, (
        "Markdown 链接/行号定位/文档可达性治理违规（共 "
        f"{len(problems)} 项）：\n" + "\n".join(f"- {item}" for item in problems)
    )


def test_r1d_hardware_configs_enforce_null_until_verified_and_no_provisional() -> None:
    """R1D 硬件/验收/重演配置必须“未验证即 null”且不含 provisional 代填。

    治理依据：``AGENTS.md``「事实来源与边界」——未知硬件值显式 ``null``、禁止代填，
    仿真临时值（provisional）不得转述为真机权威数值。契约：
    - 4 个文件顶层均不得出现 ``provisional_fields``，也不得出现
      ``simulation_only: true``；
    - ``r1d_hardware_{left,right}.yaml`` 中 ``calibration.verified is False`` 时校准
      字段必须为 ``None``，``limits.verified is False`` 时限值六项必须为 ``None``；
    - 向前兼容：G3/G4 实测后置 ``verified: true`` 并回填实测非空值时必须放行，
      本测试不写死“永远只能为 null”。
    """
    problems: list[str] = []
    config_paths = _R1D_HARDWARE_CONFIGS + _R1D_TEMPLATE_CONFIGS
    for relative_path in config_paths:
        document = yaml.safe_load(_read_repository_text(relative_path))
        if not isinstance(document, Mapping):
            problems.append(
                f"{relative_path}: YAML 顶层必须是映射（当前 "
                f"{type(document).__name__}），否则无法执行字段契约"
            )
            continue
        require_sections = relative_path in _R1D_HARDWARE_CONFIGS
        for violation in _validate_hardware_config(
            document, require_sections=require_sections
        ):
            problems.append(f"{relative_path}: {violation}")
    assert not problems, (
        "R1D 硬件配置空值契约治理违规：\n"
        + "\n".join(f"- {item}" for item in problems)
    )


def _validate_hardware_config(
    data: Mapping[str, object], *, require_sections: bool
) -> list[str]:
    """纯内存校验 R1D 硬件配置的“未验证即 null”与无 provisional 契约。

    设计理由：R1-A7-D 阶段 4 在 G3/G4 现场冻结前，实物校准与实机限值必须是显式
    ``null``；``provisional_fields`` 或顶层 ``simulation_only: true`` 会把仿真临时值
    伪装成硬件权威值，永远禁止。向前兼容：``verified: true``（现场实测完成）时允许
    填入实测非空值，本函数不写死“只能为 null”。``verified`` 必须是真正布尔值，
    避免字符串 ``"false"`` 等真值把未验证配置误判为已验证而绕过 null 契约。

    Args:
        data: 已用 ``yaml.safe_load`` 解析的配置顶层映射。
        require_sections: True 表示真实硬件配置（left/right），必须存在
            ``calibration``/``limits`` 段并执行 verified→null 契约；验收/重演模板
            传 False，只检查顶层 provisional/simulation_only 禁令。

    Returns:
        违规描述列表；空列表表示通过。
    """
    problems: list[str] = []
    if "provisional_fields" in data:
        problems.append(
            "顶层出现 provisional_fields：未知硬件值必须显式 null，"
            "禁止用 provisional 字段代填"
        )
    if data.get("simulation_only") is True:
        problems.append(
            "顶层出现 simulation_only: true：仿真临时值不得写入"
            "硬件/验收/重演配置"
        )
    if not require_sections:
        return problems
    sections: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("calibration", _CALIBRATION_NULL_FIELDS, "实物校准"),
        ("limits", _LIMIT_NULL_FIELDS, "实机限值"),
    )
    for section_name, null_fields, section_label in sections:
        section = data.get(section_name)
        if not isinstance(section, Mapping):
            problems.append(
                f"缺少 {section_name} 段：硬件配置必须显式声明{section_label}状态"
            )
            continue
        verified = section.get("verified")
        if not isinstance(verified, bool):
            problems.append(
                f"{section_name}.verified 必须是布尔值（当前 {verified!r}）；"
                "缺失或非布尔值会绕过 null 契约"
            )
            continue
        if verified:
            # 向前兼容：现场实测已完成，允许填入实测非空值。
            continue
        for field_name in null_fields:
            if field_name not in section:
                problems.append(
                    f"{section_name}.{field_name} 缺失：verified: false 时"
                    "必须显式写成 null"
                )
            elif section[field_name] is not None:
                problems.append(
                    f"{section_name}.{field_name} 在 verified: false 时必须为 null"
                    f"（当前 {section[field_name]!r}）；未知硬件值禁止代填或"
                    "复制仿真 provisional 数值"
                )
    return problems


def test_validate_hardware_config_rejects_unverified_non_null_values() -> None:
    """边界：``verified: false`` 时出现非 null 校准/限值必须报违规。"""
    unverified_with_values: dict[str, object] = {
        "calibration": {
            "verified": False,
            "joint_signs": {"right_shoulder_pitch_joint": 1},
            "joint_offsets_rad": None,
        },
        "limits": {
            "verified": False,
            "q_lower_rad": [-0.1],
            "q_upper_rad": None,
            "dq_limit_rad_s": None,
            "tau_limit_nm": None,
            "kp_nm_per_rad": None,
            "kd_nms_per_rad": None,
        },
    }
    problems = _validate_hardware_config(
        unverified_with_values, require_sections=True
    )
    assert any("calibration.joint_signs" in item for item in problems), problems
    assert any("limits.q_lower_rad" in item for item in problems), problems
    assert len(problems) == 2, problems


def test_validate_hardware_config_accepts_verified_measured_values() -> None:
    """边界：``verified: true`` + 实测非空值必须放行（向前兼容 G3/G4）。"""
    measured: dict[str, object] = {
        "calibration": {
            "verified": True,
            "joint_signs": {"right_shoulder_pitch_joint": 1},
            "joint_offsets_rad": {"right_shoulder_pitch_joint": 0.012},
        },
        "limits": {
            "verified": True,
            "q_lower_rad": {"right_shoulder_pitch_joint": -2.09},
            "q_upper_rad": {"right_shoulder_pitch_joint": 2.09},
            "dq_limit_rad_s": {"right_shoulder_pitch_joint": 6.0},
            "tau_limit_nm": {"right_shoulder_pitch_joint": 60.0},
            "kp_nm_per_rad": {"right_shoulder_pitch_joint": 100.0},
            "kd_nms_per_rad": {"right_shoulder_pitch_joint": 2.0},
        },
    }
    assert _validate_hardware_config(measured, require_sections=True) == []
    # verified 为 true 但尚未回填实测值也合法（现场可能先冻结标志再填数）。
    empty_but_verified: dict[str, object] = {
        "calibration": {
            "verified": True,
            "joint_signs": None,
            "joint_offsets_rad": None,
        },
        "limits": {
            "verified": True,
            "q_lower_rad": None,
            "q_upper_rad": None,
            "dq_limit_rad_s": None,
            "tau_limit_nm": None,
            "kp_nm_per_rad": None,
            "kd_nms_per_rad": None,
        },
    }
    assert _validate_hardware_config(empty_but_verified, require_sections=True) == []


def test_validate_hardware_config_rejects_provisional_and_simulation_only() -> None:
    """边界：``provisional_fields`` 与顶层 ``simulation_only: true`` 永远禁止。"""
    provisional: dict[str, object] = {
        "provisional_fields": ["calibration.joint_signs"],
        "simulation_only": True,
    }
    problems = _validate_hardware_config(provisional, require_sections=False)
    assert any("provisional_fields" in item for item in problems), problems
    assert any("simulation_only" in item for item in problems), problems
    assert len(problems) == 2, problems
    # simulation_only: false 不违规（显式声明非仿真来源允许）。
    assert (
        _validate_hardware_config({"simulation_only": False}, require_sections=False)
        == []
    )


def test_validate_hardware_config_requires_hardware_sections() -> None:
    """边界：硬件配置缺段或 verified 非布尔必须报违规，模板不要求分段。"""
    problems = _validate_hardware_config({}, require_sections=True)
    assert any("calibration" in item for item in problems), problems
    assert any("limits" in item for item in problems), problems
    assert _validate_hardware_config({}, require_sections=False) == []

    invalid_verified: dict[str, object] = {
        "calibration": {"verified": "false"},
        "limits": {"verified": False},
    }
    problems = _validate_hardware_config(invalid_verified, require_sections=True)
    assert any("calibration.verified" in item for item in problems), problems
