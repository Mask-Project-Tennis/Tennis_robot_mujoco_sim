"""H2 基点合同：冻结 e8416ef legacy checkout 身份与门禁的单元回归。

本文件是 B1/S2 历史验证迁移后的 H2 配套合同测试。旧版本维护 E1/E3 两套
“父提交合同”（父 HEAD + 父 execution.py SHA + 阶段环境变量
``EPISODE_ASSESSMENT_PHASE``）；H2 迁移后只保留**单一冻结基点**：

- 历史 checkout ``HEAD`` 必须精确等于
  ``e8416ef05e24a6757bbf778615ed07c17c79134f``；
- ``src/sim/episode/execution.py`` SHA256 必须等于
  ``ea42c9d8…``；``src/sim/episode/evaluation.py`` SHA256 必须等于
  ``4fe09548…``；
- 工作区必须干净，且必须用 ``git status --porcelain --untracked-files=all``
  完整展开未跟踪文件（防止仓库级 ``status.showUntrackedFiles=no`` 隐藏
  未跟踪源码后假通过）。

本文件不跑真实回合、不比较评分输出、不依赖 ``EPISODE_ASSESSMENT_LEGACY_BASE``
即可执行大部分用例；唯一需要历史 checkout 的用例
``test_real_legacy_base_identity_passes`` 在缺失环境变量时 **pytest.fail**
并给出清晰修法（绝不 skip）。真实评分差分在
``tests/test_episode_assessment_equivalence.py``（H2 主测试）中完成。

旧 nodeid → H1/H2 归属表（本文件历史版本的 14 个测试函数；H3 见
``tests/test_episode_assessment_current_behavior.py``）：

- ``test_default_phase_is_e1`` → 仅 H1（E1 阶段概念只属于历史整回合合同）。
- ``test_e3_phase_freezes_approved_parent`` → 仅 H1。
- ``test_unknown_or_blank_phase_fails_not_skips``（8 参数）→ 仅 H1；
  H2 对应替代是 ``test_missing_legacy_env_fails_not_skips`` /
  ``test_blank_legacy_env_fails_not_skips``（新环保留 fail-not-skip 语义）。
- ``test_clean_parent_accepted_for_both_phases``（2 参数）→ H2
  ``test_identity_accepts_clean_pinned_root`` + ``test_real_git_clean_status_*``。
- ``test_dirty_parent_rejected_for_both_phases``（2 参数）→ H2
  ``test_identity_rejects_dirty_status`` + 真实 git 已跟踪改动拒绝。
- ``test_unreadable_parent_status_rejected`` → H2
  ``test_identity_rejects_unreadable_status``。
- ``test_e1_rejects_identical_parent_new_execution`` → 仅 H1（E1 专属）。
- ``test_e3_allows_identical_parent_new_execution`` → 仅 H1（E3 专属）。
- ``test_e3_rejects_wrong_parent_head`` → H2
  ``test_identity_rejects_wrong_head``（钉死 e8416ef）。
- ``test_e3_rejects_wrong_parent_execution_sha`` → H2
  ``test_identity_rejects_wrong_execution_sha`` + 新增
  ``test_identity_rejects_wrong_evaluation_sha``。
- ``test_phase_execution_shas_match_approved_commit_objects`` → H2
  ``test_frozen_commit_objects_match_pinned_shas``（改为单个冻结提交的
  execution.py 与 evaluation.py 两个对象，不 skip）。
- ``test_real_git_clean_parent_passes_and_tracked_change_rejected`` → H2
  ``test_real_git_clean_status_passes_and_tracked_change_rejected``。
- ``test_real_git_untracked_shadow_module_rejected_by_default`` → H2
  ``test_real_git_untracked_shadow_module_rejected``。
- ``test_real_git_hidden_untracked_config_still_rejected`` → H2
  ``test_real_git_hidden_untracked_still_rejected``。

运行（cwd=实现 worktree，``$PY`` 为 conda 环境解释器）：

    EPISODE_ASSESSMENT_LEGACY_BASE=<ROOT>/.worktrees/r1d-sim-integrity-history \\
    PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -q \\
        tests/test_episode_assessment_equivalence.py \\
        tests/test_episode_assessment_baseline_contract.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

# ---------------------------------------------------------------------------
# H2 harness 加载（复用常量与身份校验，不复制实现）
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EQUIVALENCE_TEST = _REPO_ROOT / "tests" / "test_episode_assessment_equivalence.py"
_H2_MODULE_NAME = "_episode_assessment_h2_harness"


def _load_h2_module() -> ModuleType:
    """按路径加载 H2 equivalence 测试模块（注册 sys.modules 以便复用）。"""
    cached = sys.modules.get(_H2_MODULE_NAME)
    if cached is not None:
        return cached
    if not _EQUIVALENCE_TEST.is_file():
        pytest.fail(
            f"H2 harness 文件不存在：{_EQUIVALENCE_TEST}；本测试不得 skip。",
            pytrace=False,
        )
    spec = importlib.util.spec_from_file_location(
        _H2_MODULE_NAME, _EQUIVALENCE_TEST
    )
    if spec is None or spec.loader is None:  # pragma: no cover - 极端环境
        pytest.fail(
            f"无法为 {_EQUIVALENCE_TEST} 构造 import spec；本测试不得 skip。",
            pytrace=False,
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_H2_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 冻结身份常量（与 H2 harness 单一来源，测试显式钉死）
# ---------------------------------------------------------------------------

_LEGACY_HEAD = "e8416ef05e24a6757bbf778615ed07c17c79134f"
_LEGACY_EXECUTION_SHA = (
    "ea42c9d816c030f7b2fee409e72df901d698b3abc11c855267399f90b49ea3ab"
)
_LEGACY_EVALUATION_SHA = (
    "4fe09548811d829c365d6519f8cb51638aa76f1d858dcbe45f0134f2fd4653c9"
)
_LEGACY_BASE_ENV_VAR = "EPISODE_ASSESSMENT_LEGACY_BASE"
_OLD_BASE_ENV_VAR = "EPISODE_ASSESSMENT_BASE"
_REPO_MARKER = "src/sim/v12_episode.py"


# ---------------------------------------------------------------------------
# 真实 git 工具（不 mock status；使用隔离的用户级 git config）
# ---------------------------------------------------------------------------


@pytest.fixture()
def isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离用户级/系统级 git config，避免本机配置影响真实仓库用例。"""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _run_real_git(repo: Path, *args: str) -> str:
    """在临时真实仓库执行 git 命令并返回去尾换行 stdout；失败即 fail。"""
    completed = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(
            f"git {' '.join(args)} 失败（repo={repo}）：rc="
            f"{completed.returncode}\n{completed.stderr}",
            pytrace=False,
        )
    return completed.stdout.rstrip("\n")


def _init_real_git_repo(repo: Path) -> None:
    """初始化一个带仓库标记文件的最小真实 git 仓库并完成首次提交。"""
    repo.mkdir(parents=True, exist_ok=True)
    _run_real_git(repo, "init", "-q")
    _run_real_git(repo, "config", "user.email", "h2-contract@example.com")
    _run_real_git(repo, "config", "user.name", "H2 Contract")
    _run_real_git(repo, "config", "commit.gpgsign", "false")
    marker = repo / _REPO_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("# 仓库标记\n", encoding="utf-8")
    _run_real_git(repo, "add", ".")
    _run_real_git(repo, "commit", "-q", "-m", "init")


# ---------------------------------------------------------------------------
# 冻结提交对象校验
# ---------------------------------------------------------------------------


def _git_blob_sha(repo: Path, commit: str, relative: str) -> str:
    """返回 ``commit:relative`` blob 原始字节的 SHA256；失败即 fail（不 skip）。"""
    completed = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-p", f"{commit}:{relative}"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(
            f"无法读取冻结提交对象 {commit}:{relative}；"
            f"stderr={completed.stderr.decode('utf-8', 'replace')}；"
            "本测试不得 skip。",
            pytrace=False,
        )
    return hashlib.sha256(completed.stdout).hexdigest()


# ---------------------------------------------------------------------------
# 静态常量与冻结提交对象
# ---------------------------------------------------------------------------


def test_pinned_identity_constants_are_frozen() -> None:
    """H2 冻结身份常量必须与脚本内单一来源一致且取值固定。"""
    h2 = _load_h2_module()
    assert h2._LEGACY_HEAD == _LEGACY_HEAD
    assert h2._LEGACY_EXECUTION_SHA == _LEGACY_EXECUTION_SHA
    assert h2._LEGACY_EVALUATION_SHA == _LEGACY_EVALUATION_SHA
    assert h2._LEGACY_BASE_ENV_VAR == _LEGACY_BASE_ENV_VAR
    assert h2._OLD_BASE_ENV_VAR == _OLD_BASE_ENV_VAR
    assert h2._REPO_MARKER == _REPO_MARKER
    assert h2._LEGACY_REL_FILES == {
        "execution": "src/sim/episode/execution.py",
        "evaluation": "src/sim/episode/evaluation.py",
    }


def test_frozen_commit_objects_match_pinned_shas() -> None:
    """冻结提交内的 execution.py / evaluation.py 对象 SHA256 等于钉死常量。"""
    for relative, expected in (
        ("src/sim/episode/execution.py", _LEGACY_EXECUTION_SHA),
        ("src/sim/episode/evaluation.py", _LEGACY_EVALUATION_SHA),
    ):
        actual = _git_blob_sha(_REPO_ROOT, _LEGACY_HEAD, relative)
        assert actual == expected, (
            f"冻结提交 {_LEGACY_HEAD}:{relative} SHA256 不符："
            f"期望 {expected} 实际 {actual}"
        )


def test_frozen_commit_is_ancestor_of_current_head() -> None:
    """冻结提交必须是当前分支祖先（保证历史基点与当前实现同源）。"""
    completed = subprocess.run(
        [
            "git",
            "-C",
            str(_REPO_ROOT),
            "merge-base",
            "--is-ancestor",
            _LEGACY_HEAD,
            "HEAD",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(
            f"冻结提交 {_LEGACY_HEAD} 不是当前 HEAD 的祖先；"
            f"stderr={completed.stderr}；本测试不得 skip。",
            pytrace=False,
        )


def test_git_status_args_expand_untracked_files() -> None:
    """干净性检查必须显式 --untracked-files=all（不接受依赖用户配置）。"""
    h2 = _load_h2_module()
    assert "--untracked-files=all" in h2._GIT_STATUS_ARGS
    assert h2._GIT_STATUS_ARGS[0] == "status"
    assert "--porcelain" in h2._GIT_STATUS_ARGS


# ---------------------------------------------------------------------------
# 环境门禁：缺失/无效一律 fail，不 skip
# ---------------------------------------------------------------------------


def test_missing_legacy_env_fails_not_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺失 EPISODE_ASSESSMENT_LEGACY_BASE 必须 pytest.fail（含清晰修法）。"""
    h2 = _load_h2_module()
    monkeypatch.delenv(_LEGACY_BASE_ENV_VAR, raising=False)
    monkeypatch.delenv(_OLD_BASE_ENV_VAR, raising=False)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._require_legacy_base_root()
    message = str(excinfo.value)
    assert _LEGACY_BASE_ENV_VAR in message
    assert "skip" in message


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_legacy_env_fails_not_skips(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """空白环境变量值必须 fail（不 skip）。"""
    h2 = _load_h2_module()
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, raw)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._require_legacy_base_root()
    assert _LEGACY_BASE_ENV_VAR in str(excinfo.value)


def test_nonexistent_legacy_env_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """不存在的历史 checkout 路径必须 fail，不 skip。"""
    h2 = _load_h2_module()
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, str(tmp_path / "missing"))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._require_legacy_base_root()
    assert "不是已存在目录" in str(excinfo.value)


def test_base_without_repo_marker_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """缺少仓库标记的目录必须 fail，不 skip。"""
    h2 = _load_h2_module()
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, str(empty))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._require_legacy_base_root()
    assert _REPO_MARKER in str(excinfo.value)


def test_current_worktree_rejected_as_legacy_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """当前 worktree 不得作为 legacy 基点（差分无意义）。"""
    h2 = _load_h2_module()
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, str(_REPO_ROOT))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._require_legacy_base_root()
    assert "与当前 worktree 相同" in str(excinfo.value)


def test_old_env_var_not_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """旧 H1 变量 EPISODE_ASSESSMENT_BASE 不得被 H2 接受。"""
    h2 = _load_h2_module()
    monkeypatch.delenv(_LEGACY_BASE_ENV_VAR, raising=False)
    monkeypatch.setenv(_OLD_BASE_ENV_VAR, str(tmp_path))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._require_legacy_base_root()
    message = str(excinfo.value)
    assert _LEGACY_BASE_ENV_VAR in message
    assert _OLD_BASE_ENV_VAR in message


# ---------------------------------------------------------------------------
# 身份校验（fake git/sha：不触碰真实 checkout）
# ---------------------------------------------------------------------------


def _make_fake_root(tmp_path: Path) -> Path:
    """构造带仓库标记与两个评分源码文件的 fake root（不初始化 git）。"""
    root = tmp_path / "fake-legacy"
    marker = root / _REPO_MARKER
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("# marker\n", encoding="utf-8")
    execution = root / "src/sim/episode/execution.py"
    execution.parent.mkdir(parents=True, exist_ok=True)
    execution.write_text("# execution\n", encoding="utf-8")
    evaluation = root / "src/sim/episode/evaluation.py"
    evaluation.write_text("# evaluation\n", encoding="utf-8")
    return root


def _install_fake_git(
    monkeypatch: pytest.MonkeyPatch,
    h2: ModuleType,
    *,
    head: str | None = _LEGACY_HEAD,
    status: str | None = "",
) -> None:
    """替换 H2 harness 的只读 git 读取，模拟冻结/异常/不干净状态。"""

    def fake_git(root: Path, *args: str) -> str | None:
        if args and args[0] == "rev-parse":
            return head
        if args and args[0] == "status":
            return status
        raise AssertionError(f"fake git 未预期参数：{args!r}")

    monkeypatch.setattr(h2, "_git", fake_git)


def _install_fake_sha(
    monkeypatch: pytest.MonkeyPatch,
    h2: ModuleType,
    *,
    execution_sha: str = _LEGACY_EXECUTION_SHA,
    evaluation_sha: str = _LEGACY_EVALUATION_SHA,
) -> None:
    """替换 H2 harness 的 SHA256 读取，模拟源码漂移/正确冻结值。"""
    real_sha = h2._sha256_file

    def fake_sha(path: Path) -> str | None:
        name = Path(path).name
        if name == "execution.py":
            return execution_sha
        if name == "evaluation.py":
            return evaluation_sha
        return real_sha(path)

    monkeypatch.setattr(h2, "_sha256_file", fake_sha)


def test_identity_accepts_clean_pinned_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """干净 + 钉死 HEAD + 两源码 SHA 正确时身份校验通过。"""
    h2 = _load_h2_module()
    root = _make_fake_root(tmp_path)
    _install_fake_git(monkeypatch, h2)
    _install_fake_sha(monkeypatch, h2)
    h2._assert_legacy_base_identity(root)


def test_identity_rejects_wrong_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """HEAD 漂移必须 fail（错误信息含“HEAD 不符”）。"""
    h2 = _load_h2_module()
    root = _make_fake_root(tmp_path)
    _install_fake_git(monkeypatch, h2, head="0" * 40)
    _install_fake_sha(monkeypatch, h2)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_legacy_base_identity(root)
    assert "HEAD 不符" in str(excinfo.value)


def test_identity_rejects_wrong_execution_sha(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """execution.py 源码漂移必须 fail（错误信息含“execution.py SHA 不符”）。"""
    h2 = _load_h2_module()
    root = _make_fake_root(tmp_path)
    _install_fake_git(monkeypatch, h2)
    _install_fake_sha(
        monkeypatch, h2, execution_sha="f" * 64
    )
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_legacy_base_identity(root)
    assert "execution.py SHA 不符" in str(excinfo.value)


def test_identity_rejects_wrong_evaluation_sha(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """evaluation.py 源码漂移必须 fail（错误信息含“evaluation.py SHA 不符”）。"""
    h2 = _load_h2_module()
    root = _make_fake_root(tmp_path)
    _install_fake_git(monkeypatch, h2)
    _install_fake_sha(
        monkeypatch, h2, evaluation_sha="e" * 64
    )
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_legacy_base_identity(root)
    assert "evaluation.py SHA 不符" in str(excinfo.value)


def test_identity_rejects_dirty_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """工作区不干净必须 fail（错误信息含改动路径）。"""
    h2 = _load_h2_module()
    root = _make_fake_root(tmp_path)
    _install_fake_git(
        monkeypatch, h2, status=" M src/ilqt/solver.py"
    )
    _install_fake_sha(monkeypatch, h2)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_legacy_base_identity(root)
    message = str(excinfo.value)
    assert "干净基线" in message
    assert "src/ilqt/solver.py" in message


def test_identity_rejects_unreadable_status(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """git status 不可读必须 fail（不得当作干净基线）。"""
    h2 = _load_h2_module()
    root = _make_fake_root(tmp_path)
    _install_fake_git(monkeypatch, h2, status=None)
    _install_fake_sha(monkeypatch, h2)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_legacy_base_identity(root)
    message = str(excinfo.value)
    assert "无法读取" in message
    assert "status --porcelain" in message


def test_identity_requires_repo_marker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """缺少仓库标记的 root 不能通过身份校验。"""
    h2 = _load_h2_module()
    root = tmp_path / "no-marker"
    root.mkdir()
    _install_fake_git(monkeypatch, h2)
    _install_fake_sha(monkeypatch, h2)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_legacy_base_identity(root)
    assert _REPO_MARKER in str(excinfo.value)


# ---------------------------------------------------------------------------
# 真实 git 仓库回归（不 mock status）
# ---------------------------------------------------------------------------


def test_real_git_clean_status_passes_and_tracked_change_rejected(
    tmp_path: Path, isolated_git_config: None
) -> None:
    """真实 git：干净仓库通过；已跟踪改动被拒绝。"""
    h2 = _load_h2_module()
    repo = tmp_path / "repo"
    _init_real_git_repo(repo)
    h2._assert_clean_root_status(repo, "真实干净仓库")
    marker = repo / _REPO_MARKER
    marker.write_text("# 仓库标记（已改动）\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_clean_root_status(repo, "真实脏仓库")
    message = str(excinfo.value)
    assert "干净基线" in message
    assert _REPO_MARKER in message


def test_real_git_untracked_shadow_module_rejected(
    tmp_path: Path, isolated_git_config: None
) -> None:
    """真实 git：未跟踪的遮蔽模块被 --untracked-files=all 拒绝。"""
    h2 = _load_h2_module()
    repo = tmp_path / "repo"
    _init_real_git_repo(repo)
    shadow = repo / "src/ilqt/solver/__init__.py"
    shadow.parent.mkdir(parents=True, exist_ok=True)
    shadow.write_text("# 未跟踪遮蔽模块\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_clean_root_status(repo, "未跟踪遮蔽模块")
    message = str(excinfo.value)
    assert "src/ilqt/solver/__init__.py" in message
    assert "--untracked-files=all" in message


def test_real_git_hidden_untracked_still_rejected(
    tmp_path: Path, isolated_git_config: None
) -> None:
    """真实 git：仓库配置隐藏未跟踪后，显式展开参数仍拒绝该状态。"""
    h2 = _load_h2_module()
    repo = tmp_path / "repo"
    _init_real_git_repo(repo)
    shadow = repo / "src/ilqt/solver/__init__.py"
    shadow.parent.mkdir(parents=True, exist_ok=True)
    shadow.write_text("# 隐藏的未跟踪遮蔽模块\n", encoding="utf-8")
    _run_real_git(repo, "config", "status.showUntrackedFiles", "no")
    raw_status = _run_real_git(repo, "status", "--porcelain")
    assert raw_status == "", (
        "前置条件失败：仓库级 status.showUntrackedFiles=no 后裸 status "
        f"仍非空：{raw_status!r}"
    )
    with pytest.raises(pytest.fail.Exception) as excinfo:
        h2._assert_clean_root_status(repo, "隐藏未跟踪")
    message = str(excinfo.value)
    assert "src/ilqt/solver/__init__.py" in message
    assert "--untracked-files=all" in message


# ---------------------------------------------------------------------------
# 真实历史 checkout 身份（唯一需要 EPISODE_ASSESSMENT_LEGACY_BASE 的用例）
# ---------------------------------------------------------------------------


def test_real_legacy_base_identity_passes() -> None:
    """真实冻结历史 checkout 必须通过完整身份校验。

    缺失环境变量时 ``_require_legacy_base_root`` 会 pytest.fail 并给出
    清晰修法；本测试绝不 skip。
    """
    h2 = _load_h2_module()
    base = h2._require_legacy_base_root()
    h2._assert_legacy_base_identity(base)
