"""活跃脚本不应有本地 YAML 工具定义（应从 src.utils.yaml_utils 导入）。

TDD RED 阶段：本测试文件在 Task 6 迁移完成前应当失败。
迁移完成后（所有活跃脚本从 yaml_utils 导入），本测试转为 GREEN 持续守卫。

两条规则共用模块作用域 fixture 一次性收集的事实：每个活跃脚本只扫描/读取一次，
规则仍按原有 substring 语义独立断言。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT / "scripts"

FORBIDDEN_PATTERNS = ["def load_config(", "def merge_configs("]

# 排除目录：scripts/tools/test_real_robot/ 下的 _connect.py 含领域专用的
# load_config（签名 config_path: str -> RealRobotConfig），它加载 RealRobotConfig
# 数据类而非 YAML dict，不是 yaml_utils.load_config 的重复定义，故排除。
EXCLUDED_DIRS = {"archive", "test_real_robot"}


@dataclass(frozen=True)
class _ScriptYamlFacts:
    """单个活跃脚本的 YAML 迁移事实（冻结记录，供两条规则复用）。

    Attributes:
        relative_path: 相对仓库根的路径字符串，保持原失败消息格式。
        forbidden_hits: 命中的禁用定义 substring，按 ``FORBIDDEN_PATTERNS`` 顺序。
        uses_yaml_helpers: 源码是否含 ``load_config``/``merge_configs`` 子串。
        has_yaml_utils_import: 源码是否含 ``yaml_utils import`` 子串。
    """

    relative_path: str
    forbidden_hits: tuple[str, ...]
    uses_yaml_helpers: bool
    has_yaml_utils_import: bool


def _collect_script_yaml_facts() -> tuple[_ScriptYamlFacts, ...]:
    """一次性扫描活跃脚本，收集两条规则所需的全部 YAML 迁移事实。

    每个文件只读取一次；返回冻结记录，不包含源码文本，规则不得修改记录内容。

    Returns:
        按脚本路径排序的冻结记录元组。
    """
    facts: list[_ScriptYamlFacts] = []
    for py in sorted(SCRIPTS_DIR.rglob("*.py")):
        if any(excluded in py.parts for excluded in EXCLUDED_DIRS):
            continue
        source = py.read_text(encoding="utf-8")
        facts.append(
            _ScriptYamlFacts(
                relative_path=str(py.relative_to(PROJECT)),
                forbidden_hits=tuple(
                    pattern for pattern in FORBIDDEN_PATTERNS if pattern in source
                ),
                uses_yaml_helpers=(
                    "load_config" in source or "merge_configs" in source
                ),
                has_yaml_utils_import="yaml_utils import" in source,
            )
        )
    return tuple(facts)


@pytest.fixture(scope="module")
def script_yaml_facts() -> tuple[_ScriptYamlFacts, ...]:
    """模块作用域 fixture：整个测试模块只扫描/读取 scripts/ 树一次。"""
    return _collect_script_yaml_facts()


def test_no_local_yaml_helpers_in_active_scripts(
    script_yaml_facts: tuple[_ScriptYamlFacts, ...],
) -> None:
    """非归档脚本不应有本地 load_config/merge_configs 定义（应迁移到 src.utils.yaml_utils）。"""
    violators: list[str] = [
        f"{record.relative_path}: 含 '{pattern}'"
        for record in script_yaml_facts
        for pattern in record.forbidden_hits
    ]
    assert not violators, (
        "以下非归档脚本仍有本地 YAML 工具定义（应迁移到 src.utils.yaml_utils）:\n"
        + "\n".join(violators)
    )


def test_active_scripts_import_yaml_from_utils(
    script_yaml_facts: tuple[_ScriptYamlFacts, ...],
) -> None:
    """引用 load_config/merge_configs 的活跃脚本必须从 src.utils.yaml_utils 导入。"""
    violators: list[str] = [
        f"{record.relative_path}: 引用 YAML 工具但未从 yaml_utils 导入"
        for record in script_yaml_facts
        if record.uses_yaml_helpers and not record.has_yaml_utils_import
    ]
    assert not violators, (
        "以下脚本引用 load_config/merge_configs 但未从 yaml_utils 导入:\n"
        + "\n".join(violators)
    )
