"""代码来源采集层：只读取工作树 HEAD SHA 与 dirty 状态，绝不写仓库。

工作树根探测使用本文件位置回退三级（``parents[3]``），与拆分前
``src/joint_test/artifacts.py`` 的 ``parents[2]`` 指向同一仓库根（包内多一层目录）。
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

from src.joint_test.run_artifacts.contracts import _GIT_TIMEOUT_S


def _collect_code_source() -> tuple[str | None, bool | None, str | None]:
    """从实际任务工作树只读获取 HEAD SHA 与 dirty 状态。

    Returns:
        ``(code_sha, code_dirty, code_source_error)``；读取失败时对应字段为
        None 并给出原因，绝不伪造 clean。
    """
    project_root = Path(__file__).resolve().parents[3]
    errors: list[str] = []
    code_sha = _git_rev_parse(project_root, errors)
    code_dirty = _git_status_dirty(project_root, errors)
    error_text = "；".join(errors) if errors else None
    return code_sha, code_dirty, error_text


def _run_git(
    project_root: Path, args: Sequence[str]
) -> subprocess.CompletedProcess[str]:
    """只读执行 git 子命令（不写仓库、不交互）。"""
    return subprocess.run(
        ["git", "-C", str(project_root), *args],
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_S,
        check=False,
    )


def _git_rev_parse(project_root: Path, errors: list[str]) -> str | None:
    """读取 git HEAD 完整 SHA。"""
    try:
        completed = _run_git(project_root, ["rev-parse", "HEAD"])
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"git rev-parse HEAD 执行异常: {exc}")
        return None
    if completed.returncode != 0:
        errors.append(
            "git rev-parse HEAD 失败（退出码 "
            f"{completed.returncode}）: {completed.stderr.strip()[:200]}"
        )
        return None
    candidate = completed.stdout.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", candidate):
        errors.append("git rev-parse HEAD 输出不是 40–64 位十六进制 SHA")
        return None
    return candidate


def _git_status_dirty(project_root: Path, errors: list[str]) -> bool | None:
    """读取工作树 dirty 状态（含未跟踪业务文件；忽略 .workflow 等忽略项）。"""
    try:
        completed = _run_git(
            project_root,
            ["status", "--porcelain", "--untracked-files=normal"],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"git status 执行异常: {exc}")
        return None
    if completed.returncode != 0:
        errors.append(
            "git status 失败（退出码 "
            f"{completed.returncode}）: {completed.stderr.strip()[:200]}"
        )
        return None
    return bool(
        [line for line in completed.stdout.splitlines() if line.strip()]
    )
