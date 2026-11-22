"""E3 阶段化差分基点合同回归（``EPISODE_ASSESSMENT_PHASE``：E1 默认 / E3）。

对 ``tests/test_episode_assessment_equivalence.py`` 内嵌的基点合同做单元回归：

- 默认阶段 ``E1`` 保持 S4 原合同：父 ``HEAD=7426776``、父 execution.py
  源码 SHA ``d74994f8…``，且当前 worktree 的 execution.py 必须已接线
  （父/新 SHA 不同，否则 fail 并提示等待 S3）。
- ``E3`` 阶段冻结已批准父提交 ``148a921``（E2d 最终提交）与其 execution.py
  源码 SHA ``ea42c9d8…``；允许业务 no_change 时父/新 execution.py 相同，
  但父 HEAD、父 execution.py SHA、物理/协议身份漂移一律 fail。
- 未知/空白阶段值必须 ``pytest.fail``，绝不 skip。
- 两个阶段的父 execution.py 常量必须能由 git 已批准 commit 对象重算核对，
  防止常量漂移；真实 8+1 回合比较逻辑不在本文件执行，成本秒级。

本文件只读 git 对象与模块内常量，不写源码、不跑真实回合。
- 真实 Git 仓库回归（E06）：只在 ``tmp_path`` 临时仓库里设置
  ``status.showUntrackedFiles=no`` 并制造未跟踪的模块遮蔽
  ``src/ilqt/solver/__init__.py``，断言父目录干净性门禁显式
  ``--untracked-files=all`` 仍拒绝；干净父通过、已跟踪改动拒绝。
  不 mock status 输出、不改用户全局 git config。
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EQUIVALENCE_TEST = _REPO_ROOT / "tests" / "test_episode_assessment_equivalence.py"
_PHASE_ENV_VAR = "EPISODE_ASSESSMENT_PHASE"

_E1_PARENT_HEAD = "74267764e92ac6a8c5b0407507c7b9576e94ad71"
_E1_PARENT_EXECUTION_SHA = (
    "d74994f853a3e0fa68c6659c7fcd7a073019fcba88256571aebf128ff9ed09fe"
)
_E3_PARENT_HEAD = "148a921fca64452cd9b551ff3c1313bdff454cef"
_E3_PARENT_EXECUTION_SHA = (
    "ea42c9d816c030f7b2fee409e72df901d698b3abc11c855267399f90b49ea3ab"
)


def _load_equivalence_module() -> ModuleType:
    """按文件路径加载等价测试模块，复用其内嵌阶段合同（不触发 pytest 收集）。"""
    spec = importlib.util.spec_from_file_location(
        "_episode_assessment_equivalence_contract_under_test",
        _EQUIVALENCE_TEST,
    )
    if spec is None or spec.loader is None:  # pragma: no cover - 文件缺失时
        pytest.fail(f"无法加载 {_EQUIVALENCE_TEST} 的模块规格", pytrace=False)
    module = importlib.util.module_from_spec(spec)
    # dataclass 需要能通过 sys.modules 解析模块注解，按唯一名注册后加载。
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def equivalence_module() -> ModuleType:
    """返回已加载的等价测试模块（供各合同回归复用）。"""
    return _load_equivalence_module()


def _git_blob_sha(repo_root: Path, commit: str, relative: str) -> str:
    """用 ``git cat-file -p <commit>:<path>`` 读取已批准 commit 中的 blob SHA。"""
    completed = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-p", f"{commit}:{relative}"],
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(
            f"git 无法读取 {commit}:{relative}（禁止 skip/回退到工作区文件）："
            f"{(completed.stderr or b'').decode('utf-8', 'replace')!r}",
            pytrace=False,
        )
    return hashlib.sha256(completed.stdout).hexdigest()


def test_default_phase_is_e1(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺省（未设置阶段变量）必须是 E1 原合同，且要求新 execution.py 已接线。"""
    monkeypatch.delenv(_PHASE_ENV_VAR, raising=False)
    contract = equivalence_module._resolve_baseline_contract()
    assert contract.phase == "E1"
    assert contract.parent_head == _E1_PARENT_HEAD
    assert contract.parent_execution_sha == _E1_PARENT_EXECUTION_SHA
    assert contract.require_new_execution is True


def test_e3_phase_freezes_approved_parent(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """E3 阶段必须冻结 E2d 已批准父提交，并允许父/新 execution.py 相同。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, "E3")
    contract = equivalence_module._resolve_baseline_contract()
    assert contract.phase == "E3"
    assert contract.parent_head == _E3_PARENT_HEAD
    assert contract.parent_execution_sha == _E3_PARENT_EXECUTION_SHA
    assert contract.require_new_execution is False


@pytest.mark.parametrize("raw", ["", "   ", "E2", "e3", "S4", "E3x", "E1E3"])
def test_unknown_or_blank_phase_fails_not_skips(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
) -> None:
    """未知/空白阶段值必须 pytest.fail（绝不 skip，也不静默退回默认）。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, raw)
    with pytest.raises(pytest.fail.Exception):
        equivalence_module._resolve_baseline_contract()


def _fake_git(
    *,
    parent_head: str,
    status_output: str | None,
    status_args: tuple[str, ...],
) -> tuple[Callable[[Path, str], str | None], list[tuple[Path, tuple[str, ...]]]]:
    """构造区分 ``rev-parse`` / ``status`` 的 ``_git`` 替身，并记录调用。"""
    calls: list[tuple[Path, tuple[str, ...]]] = []

    def fake_git(root: Path, *args: str) -> str | None:
        calls.append((root, args))
        if args == status_args:
            return status_output
        if args == ("rev-parse", "HEAD"):
            return parent_head
        raise AssertionError(f"precondition 不应调用未知 git 参数：{args!r}")

    return fake_git, calls


def _make_fake_sha_by_root(
    equivalence_module: ModuleType,
    *,
    parent_root: Path,
    new_root: Path,
    parent_execution_sha: str,
    new_execution_sha: str,
) -> Callable[[Path], str | None]:
    """构造按父/新 root 区分 execution.py SHA 的 ``_sha256_file`` 替身。"""
    protocol_sha = str(equivalence_module._PROTOCOL_SHA)
    identity_suffixes = tuple(
        relative.as_posix() for relative in equivalence_module._IDENTITY_REL_FILES
    )
    parent_prefix = parent_root.as_posix().rstrip("/") + "/"
    new_prefix = new_root.as_posix().rstrip("/") + "/"

    def fake_sha(path: Path) -> str | None:
        normalized = path.as_posix()
        if normalized.endswith("/src/sim/episode/execution.py"):
            if normalized.startswith(parent_prefix):
                return parent_execution_sha
            if normalized.startswith(new_prefix):
                return new_execution_sha
            return None
        if normalized.endswith("/src/sim/episode/evaluation_protocol.py"):
            return protocol_sha
        if normalized.endswith(identity_suffixes):
            return "identity-file-sha"
        return None

    return fake_sha


def _install_precondition_fakes(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    *,
    parent_root: Path,
    new_root: Path,
    parent_head: str,
    parent_execution_sha: str,
    new_execution_sha: str,
    status_output: str | None,
) -> list[tuple[Path, tuple[str, ...]]]:
    """安装 precondition 的 git/SHA 替身并返回 git 调用记录。"""
    monkeypatch.setattr(equivalence_module, "_REPO_ROOT", new_root)
    fake_git, calls = _fake_git(
        parent_head=parent_head,
        status_output=status_output,
        status_args=tuple(equivalence_module._GIT_STATUS_ARGS),
    )
    monkeypatch.setattr(equivalence_module, "_git", fake_git)
    monkeypatch.setattr(
        equivalence_module,
        "_sha256_file",
        _make_fake_sha_by_root(
            equivalence_module,
            parent_root=parent_root,
            new_root=new_root,
            parent_execution_sha=parent_execution_sha,
            new_execution_sha=new_execution_sha,
        ),
    )
    return calls


# ---------------------------------------------------------------------------
# 真实 Git 仓库回归（E06：父目录干净性不得依赖 status.showUntrackedFiles）
# ---------------------------------------------------------------------------


@pytest.fixture()
def isolated_git_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """隔离 Git 全局/系统配置，确保回归只依赖临时仓库自身配置。"""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def _run_real_git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """在真实临时仓库执行 Git 命令；失败直接 pytest.fail（不静默跳过）。"""
    completed = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    if completed.returncode != 0:
        pytest.fail(
            f"真实 Git 命令失败：git {' '.join(args)} @ {repo_root!r}\n"
            f"STDERR：{completed.stderr}",
            pytrace=False,
        )
    return completed


def _init_real_git_repo(root: Path) -> Path:
    """创建只含一个已提交 README 的真实 Git 仓库（临时目录+独立配置）。"""
    root.mkdir()
    _run_real_git(root, "init", "-q")
    (root / "README.md").write_text("parent baseline\n", encoding="utf-8")
    _run_real_git(root, "add", "--", "README.md")
    _run_real_git(
        root,
        "-c",
        "user.name=assessment-baseline-test",
        "-c",
        "user.email=assessment-baseline-test@example.invalid",
        "commit",
        "-q",
        "-m",
        "init",
    )
    return root


_UNTRACKED_SHADOW_REL = Path("src/ilqt/solver/__init__.py")


def _write_untracked_shadow(repo_root: Path) -> Path:
    """写入未跟踪源码以模拟模块遮蔽（``src/ilqt/solver/__init__.py``）。"""
    shadow = repo_root / _UNTRACKED_SHADOW_REL
    shadow.parent.mkdir(parents=True)
    shadow.write_text("# 未跟踪源码：模拟模块遮蔽\n", encoding="utf-8")
    return shadow


@pytest.mark.parametrize(
    ("phase", "parent_head", "parent_execution_sha", "new_execution_sha"),
    [
        ("E1", _E1_PARENT_HEAD, _E1_PARENT_EXECUTION_SHA, "a" * 64),
        ("E3", _E3_PARENT_HEAD, _E3_PARENT_EXECUTION_SHA, _E3_PARENT_EXECUTION_SHA),
    ],
)
def test_clean_parent_accepted_for_both_phases(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    phase: str,
    parent_head: str,
    parent_execution_sha: str,
    new_execution_sha: str,
) -> None:
    """干净父在 E1/E3 阶段都接受，且必须先读 status、只检查父目录。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, phase)
    contract = equivalence_module._resolve_baseline_contract()
    parent_root = tmp_path / "parent"
    new_root = tmp_path / "new"
    calls = _install_precondition_fakes(
        equivalence_module,
        monkeypatch,
        parent_root=parent_root,
        new_root=new_root,
        parent_head=parent_head,
        parent_execution_sha=parent_execution_sha,
        new_execution_sha=new_execution_sha,
        status_output="",
    )
    equivalence_module._assert_real_round_preconditions(parent_root, contract)
    assert calls[0] == (parent_root, equivalence_module._GIT_STATUS_ARGS)
    assert (parent_root, ("rev-parse", "HEAD")) in calls
    # 只检查父 checkout，不检查当前开发 worktree 的待审修改。
    assert all(root == parent_root for root, _ in calls)


@pytest.mark.parametrize(
    ("phase", "parent_head", "parent_execution_sha", "new_execution_sha"),
    [
        ("E1", _E1_PARENT_HEAD, _E1_PARENT_EXECUTION_SHA, "a" * 64),
        ("E3", _E3_PARENT_HEAD, _E3_PARENT_EXECUTION_SHA, _E3_PARENT_EXECUTION_SHA),
    ],
)
def test_dirty_parent_rejected_for_both_phases(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    phase: str,
    parent_head: str,
    parent_execution_sha: str,
    new_execution_sha: str,
) -> None:
    """父目录非身份文件被改动（具名 solver.py）必须 fail，不能只看 rev-parse。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, phase)
    contract = equivalence_module._resolve_baseline_contract()
    parent_root = tmp_path / "parent"
    new_root = tmp_path / "new"
    calls = _install_precondition_fakes(
        equivalence_module,
        monkeypatch,
        parent_root=parent_root,
        new_root=new_root,
        parent_head=parent_head,
        parent_execution_sha=parent_execution_sha,
        new_execution_sha=new_execution_sha,
        status_output=" M src/ilqt/solver.py",
    )
    with pytest.raises(pytest.fail.Exception) as excinfo:
        equivalence_module._assert_real_round_preconditions(parent_root, contract)
    message = str(excinfo.value)
    assert "干净基线" in message
    assert "src/ilqt/solver.py" in message
    # 失败原因必须是父 status 非空，而不是 HEAD/SHA 不符等错误原因假绿。
    assert "HEAD 不符" not in message
    assert "SHA 不符" not in message
    # status 检查在 rev-parse 之前，读取即拒绝。
    assert calls == [(parent_root, equivalence_module._GIT_STATUS_ARGS)]


def test_unreadable_parent_status_rejected(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """父 git status 读取失败（None）必须 fail，不得 skip 或忽略。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, "E3")
    contract = equivalence_module._resolve_baseline_contract()
    parent_root = tmp_path / "parent"
    new_root = tmp_path / "new"
    calls = _install_precondition_fakes(
        equivalence_module,
        monkeypatch,
        parent_root=parent_root,
        new_root=new_root,
        parent_head=_E3_PARENT_HEAD,
        parent_execution_sha=_E3_PARENT_EXECUTION_SHA,
        new_execution_sha=_E3_PARENT_EXECUTION_SHA,
        status_output=None,
    )
    with pytest.raises(pytest.fail.Exception) as excinfo:
        equivalence_module._assert_real_round_preconditions(parent_root, contract)
    message = str(excinfo.value)
    assert "无法读取" in message
    assert "status --porcelain" in message
    assert "skip" in message
    assert calls == [(parent_root, equivalence_module._GIT_STATUS_ARGS)]


def test_e1_rejects_identical_parent_new_execution(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """E1 阶段父/新 execution.py 相同必须 fail（保留 S3 接线门禁）。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, "E1")
    contract = equivalence_module._resolve_baseline_contract()
    parent_root = tmp_path / "parent"
    new_root = tmp_path / "new"
    _install_precondition_fakes(
        equivalence_module,
        monkeypatch,
        parent_root=parent_root,
        new_root=new_root,
        parent_head=_E1_PARENT_HEAD,
        parent_execution_sha=_E1_PARENT_EXECUTION_SHA,
        new_execution_sha=_E1_PARENT_EXECUTION_SHA,
        status_output="",
    )
    with pytest.raises(pytest.fail.Exception):
        equivalence_module._assert_real_round_preconditions(parent_root, contract)


def test_e3_allows_identical_parent_new_execution(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """E3 阶段父/新 execution.py 相同（业务 no_change）不得被门禁误杀。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, "E3")
    contract = equivalence_module._resolve_baseline_contract()
    parent_root = tmp_path / "parent"
    new_root = tmp_path / "new"
    _install_precondition_fakes(
        equivalence_module,
        monkeypatch,
        parent_root=parent_root,
        new_root=new_root,
        parent_head=_E3_PARENT_HEAD,
        parent_execution_sha=_E3_PARENT_EXECUTION_SHA,
        new_execution_sha=_E3_PARENT_EXECUTION_SHA,
        status_output="",
    )
    equivalence_module._assert_real_round_preconditions(parent_root, contract)


def test_e3_rejects_wrong_parent_head(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """E3 阶段父 HEAD 漂移必须 fail（不允许把错误父当成已批准 E2d）。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, "E3")
    contract = equivalence_module._resolve_baseline_contract()
    parent_root = tmp_path / "parent"
    new_root = tmp_path / "new"
    _install_precondition_fakes(
        equivalence_module,
        monkeypatch,
        parent_root=parent_root,
        new_root=new_root,
        parent_head="0" * 40,
        parent_execution_sha=_E3_PARENT_EXECUTION_SHA,
        new_execution_sha=_E3_PARENT_EXECUTION_SHA,
        status_output="",
    )
    with pytest.raises(pytest.fail.Exception, match="HEAD 不符"):
        equivalence_module._assert_real_round_preconditions(parent_root, contract)


def test_e3_rejects_wrong_parent_execution_sha(
    equivalence_module: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """E3 阶段父 execution.py SHA 被改动必须 fail（脏父/错 SHA 不放行）。"""
    monkeypatch.setenv(_PHASE_ENV_VAR, "E3")
    contract = equivalence_module._resolve_baseline_contract()
    parent_root = tmp_path / "parent"
    new_root = tmp_path / "new"
    _install_precondition_fakes(
        equivalence_module,
        monkeypatch,
        parent_root=parent_root,
        new_root=new_root,
        parent_head=_E3_PARENT_HEAD,
        parent_execution_sha="f" * 64,
        new_execution_sha=_E3_PARENT_EXECUTION_SHA,
        status_output="",
    )
    with pytest.raises(pytest.fail.Exception, match="execution.py SHA 不符"):
        equivalence_module._assert_real_round_preconditions(parent_root, contract)


def test_phase_execution_shas_match_approved_commit_objects(
    equivalence_module: ModuleType,
) -> None:
    """E1/E3 父 execution.py 常量必须能由已批准 commit 对象重算核对。"""
    for phase, entry in equivalence_module._PHASE_CONTRACTS.items():
        parent_head = str(entry["parent_head"])
        expected = str(entry["parent_execution_sha"])
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(_REPO_ROOT),
                "cat-file",
                "-e",
                f"{parent_head}^{{commit}}",
            ],
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            pytest.fail(
                f"{phase} 阶段父提交 {parent_head} 在仓库对象中不可用"
                "（禁止 skip）：请确认本 worktree 完整包含已批准历史。",
                pytrace=False,
            )
        actual = _git_blob_sha(
            _REPO_ROOT,
            parent_head,
            "src/sim/episode/execution.py",
        )
        assert actual == expected, (
            f"{phase} 阶段 execution.py 常量漂移：commit={parent_head} "
            f"对象重算={actual} 内嵌={expected}"
        )


# ---------------------------------------------------------------------------
# E06 真实 Git 仓库回归：父目录干净性检查不受 status.showUntrackedFiles 影响
# ---------------------------------------------------------------------------


def test_real_git_clean_parent_passes_and_tracked_change_rejected(
    equivalence_module: ModuleType,
    isolated_git_config: None,
    tmp_path: Path,
) -> None:
    """真实仓库：干净父通过；已跟踪文件改动必须被父目录门禁拒绝。"""
    parent_root = _init_real_git_repo(tmp_path / "parent")
    # 干净父（未跟踪文件集合为空）必须通过，不因残留临时文件误杀。
    equivalence_module._assert_clean_parent_status(parent_root)
    (parent_root / "README.md").write_text("tracked change\n", encoding="utf-8")
    with pytest.raises(pytest.fail.Exception) as excinfo:
        equivalence_module._assert_clean_parent_status(parent_root)
    message = str(excinfo.value)
    assert "干净基线" in message
    assert "README.md" in message


def test_real_git_untracked_shadow_module_rejected_by_default(
    equivalence_module: ModuleType,
    isolated_git_config: None,
    tmp_path: Path,
) -> None:
    """真实仓库默认配置：未跟踪源码遮蔽必须被父目录干净性门禁拒绝。"""
    parent_root = _init_real_git_repo(tmp_path / "parent_default")
    _write_untracked_shadow(parent_root)
    status = equivalence_module._git(parent_root, *equivalence_module._GIT_STATUS_ARGS)
    assert status is not None
    assert _UNTRACKED_SHADOW_REL.as_posix() in status
    with pytest.raises(pytest.fail.Exception) as excinfo:
        equivalence_module._assert_clean_parent_status(parent_root)
    message = str(excinfo.value)
    assert "干净基线" in message
    assert _UNTRACKED_SHADOW_REL.as_posix() in message
    assert "--untracked-files=all" in message


def test_real_git_hidden_untracked_config_still_rejected(
    equivalence_module: ModuleType,
    isolated_git_config: None,
    tmp_path: Path,
) -> None:
    """E06：仅临时仓库设置 status.showUntrackedFiles=no 也不得漏判未跟踪源码。"""
    parent_root = _init_real_git_repo(tmp_path / "parent_hidden")
    _run_real_git(parent_root, "config", "status.showUntrackedFiles", "no")
    _write_untracked_shadow(parent_root)
    # 旧实现（裸 `git status --porcelain`）会被仓库配置要求隐藏未跟踪文件而
    # 返回空串——这正是 E06 漏判的复现；修复不得依赖该配置。
    legacy_status = equivalence_module._git(parent_root, "status", "--porcelain")
    assert legacy_status == "", legacy_status
    # 显式 --untracked-files=all 的干净性门禁必须看到并拒绝。
    with pytest.raises(pytest.fail.Exception) as excinfo:
        equivalence_module._assert_clean_parent_status(parent_root)
    message = str(excinfo.value)
    assert "干净基线" in message
    assert _UNTRACKED_SHADOW_REL.as_posix() in message
    assert "--untracked-files=all" in message
    # 端到端：真实前置门禁在读取 HEAD/execution.py 之前就拒绝父目录。
    contract = equivalence_module._BaselineContract(
        phase="E3",
        parent_head=_E3_PARENT_HEAD,
        parent_execution_sha=_E3_PARENT_EXECUTION_SHA,
        require_new_execution=False,
        description="真实 Git 隐藏未跟踪文件回归",
    )
    with pytest.raises(pytest.fail.Exception) as gate_excinfo:
        equivalence_module._assert_real_round_preconditions(parent_root, contract)
    assert "干净基线" in str(gate_excinfo.value)
