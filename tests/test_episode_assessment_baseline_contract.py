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
"""

from __future__ import annotations

import hashlib
import importlib.util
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
) -> tuple[Callable[[Path, str], str | None], list[tuple[Path, tuple[str, ...]]]]:
    """构造区分 ``rev-parse`` / ``status`` 的 ``_git`` 替身，并记录调用。"""
    calls: list[tuple[Path, tuple[str, ...]]] = []

    def fake_git(root: Path, *args: str) -> str | None:
        calls.append((root, args))
        if args == ("status", "--porcelain"):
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
    assert calls[0] == (parent_root, ("status", "--porcelain"))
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
    assert calls == [(parent_root, ("status", "--porcelain"))]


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
    assert calls == [(parent_root, ("status", "--porcelain"))]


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
