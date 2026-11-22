"""R5 / PT-R5-02（SP05）：调参 CLI 入口与“显式准备前置 / 只校验”语义测试。

覆盖点（全部合成数据，不启动真实 campaign/SIM）：

- 干净 ``PYTHONPATH`` 下直接脚本与 ``python -m`` 两种入口的 ``--help`` 可用；
- 任务清单缺失时无论 ``--dry-run`` 还是真实运行都直接报错：不自动生成任务清单、
  不启动 worker；错误信息指向“用既有 ``materialize_campaign`` 在全新临时目录
  独立准备 → 再 ``--dry-run`` 只校验”的安全流程；
- 已物化 campaign 的 ``--dry-run`` 只校验，不产生 journal/results/attempt；
- P1+ 合法准备：由真实 ``gates.write_freeze`` 写出的完整合法冻结记录（真实
  schema 文档 + 真实摘要自校验）经真实 ``gates.validate_freeze`` 校验通过后，
  在全新临时目录生成阶段输入；冻结摘要漂移/坏记录被真实 validator 拒绝，
  且不落 tasks。冻结 loader/validator 均不被替换；
- 已存在且内容不一致的物化记录不被覆盖（幂等冲突明确报错）；
- ``main`` 正确把 CLI 参数传给 ``run_campaign``。

真实执行路径一律通过 monkeypatch ``_run_locked`` / ``run_episode_subprocess``
截断，本文件不会启动任何单回合进程。P1+ 冻结证据的真实端到端链路（物化 →
dry-run → worker → replay）见 ``tests/test_r1d_tuning_freeze_chain.py``。
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - 直接运行测试文件时兜底
    sys.path.insert(0, str(REPO_ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:  # pragma: no cover - 直接运行测试文件时兜底
    sys.path.insert(0, str(_TESTS_DIR))

# 复用真实冻结链测试的冻结写入器（真实 gates.write_freeze + 真实自校验）。
from test_r1d_tuning_freeze_chain import write_real_freeze

from scripts.exp import r1d_tuning_cases as cases
from scripts.exp import r1d_tuning_gates as gates
from scripts.exp import r1d_tuning_schema as schema
from scripts.exp import run_r1d_tuning as runner

CONFIG_PATH = REPO_ROOT / "configs/experiments/r1d_v12_tuning.yaml"
FAKE_CODE_IDENTITY = {
    "schema": "test",
    "files": {},
    "dirty": False,
    "git_commit": "test-commit",
}


@pytest.fixture(autouse=True)
def _pin_fake_code_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """把 P0 门禁的代码身份固定为测试身份（共享工作区通常不干净）。"""
    monkeypatch.setattr(
        gates,
        "collect_code_identity",
        lambda *args, **kwargs: dict(FAKE_CODE_IDENTITY),
        raising=False,
    )


def _local_campaign(tmp_path: Path) -> schema.CampaignConfig:
    """基于真实 campaign 配置构造写入临时 root 的测试 campaign。"""
    base = schema.load_campaign(CONFIG_PATH)
    return dataclasses.replace(
        base,
        code_identity=dict(FAKE_CODE_IDENTITY),
        paths={**base.paths, "root": str(tmp_path / "campaigns")},
    )


def _write_campaign_yaml(tmp_path: Path, campaign: schema.CampaignConfig) -> Path:
    """把 campaign 配置写到临时 YAML（与 materialize_campaign 的落盘格式一致）。"""
    path = tmp_path / "campaign.yaml"
    path.write_text(
        yaml.safe_dump(campaign.to_dict(), sort_keys=True, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def _tree(root: Path) -> list[str]:
    """返回目录树内全部条目的相对路径快照（用于断言“没有写任何东西”）。"""
    return sorted(str(path.relative_to(root)) for path in root.rglob("*"))


def _digest_tree(root: Path) -> dict[str, str]:
    """对目录树内普通文件求 sha256（用于断言“旧产物字节未被覆盖”）。"""
    digests: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digests[str(path.relative_to(root))] = hashlib.sha256(
                path.read_bytes()
            ).hexdigest()
    return digests


def _clean_entry_environment() -> dict[str, str]:
    """构造干净 PYTHONPATH 的子进程环境（只允许入口自身完成 bootstrap）。"""
    env = dict(os.environ)
    env.update(
        {
            "PYTHONPATH": "",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            "PYTHONUTF8": "1",
        }
    )
    return env


def _forbid_calls(monkeypatch: pytest.MonkeyPatch, *targets: Any) -> None:
    """把若干可调用对象替换为“禁止调用”哨兵（证明未启动 worker/未自动生成）。"""

    def _forbidden(name: str) -> Any:
        def _raise(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"SP05 显式准备前置：不应调用 {name}")

        return _raise

    for target in targets:
        owner, attribute = target
        monkeypatch.setattr(owner, attribute, _forbidden(attribute))


@pytest.fixture()
def materialized(tmp_path: Path) -> SimpleNamespace:
    """物化 P0 的临时 campaign（提供 config.yaml 与 tasks/P0.jsonl）。"""
    campaign = _local_campaign(tmp_path)
    summary = cases.materialize_campaign(campaign, "P0")
    root = Path(summary["root"])
    return SimpleNamespace(campaign=campaign, root=root, config_path=root / "config.yaml")


# ---------------------------------------------------------------------------
# 干净入口：直接脚本 与 python -m 两种方式
# ---------------------------------------------------------------------------


def test_direct_script_help_in_clean_environment() -> None:
    """干净 PYTHONPATH 下直接脚本 --help 必须可用。"""
    completed = subprocess.run(
        [sys.executable, "scripts/exp/run_r1d_tuning.py", "--help"],
        cwd=REPO_ROOT,
        env=_clean_entry_environment(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--dry-run" in completed.stdout


def test_module_entry_help_in_clean_environment() -> None:
    """干净 PYTHONPATH 下 python -m 入口 --help 必须可用。"""
    completed = subprocess.run(
        [sys.executable, "-m", "scripts.exp.run_r1d_tuning", "--help"],
        cwd=REPO_ROOT,
        env=_clean_entry_environment(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--dry-run" in completed.stdout


# ---------------------------------------------------------------------------
# 任务清单缺失：任何模式都显式报错，不生成、不启动
# ---------------------------------------------------------------------------


def test_dry_run_missing_task_lists_raises_without_generating(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--dry-run 在任务清单缺失时清晰报错，且绝不调用 materialize_campaign。"""
    campaign = _local_campaign(tmp_path)
    config_path = _write_campaign_yaml(tmp_path, campaign)
    before = _tree(tmp_path)
    _forbid_calls(
        monkeypatch,
        (cases, "materialize_campaign"),
        (runner, "_run_locked"),
        (runner, "run_episode_subprocess"),
    )

    return_code = runner.main(
        ["--config", str(config_path), "--phase", "P0", "--dry-run"]
    )
    assert return_code == 2
    captured = capsys.readouterr()
    assert "任务清单不存在" in captured.err
    assert "materialize_campaign" in captured.err
    assert "不会自动生成" in captured.err
    assert _tree(tmp_path) == before
    assert not (tmp_path / "campaigns").exists()


def test_real_run_missing_task_lists_raises_without_generating_or_starting(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实运行在任务清单缺失时同样报错：不生成、不启动 worker。"""
    campaign = _local_campaign(tmp_path)
    config_path = _write_campaign_yaml(tmp_path, campaign)
    before = _tree(tmp_path)
    _forbid_calls(
        monkeypatch,
        (cases, "materialize_campaign"),
        (runner, "_run_locked"),
        (runner, "run_episode_subprocess"),
    )

    return_code = runner.main(
        ["--config", str(config_path), "--phase", "P0", "--workers", "2"]
    )
    assert return_code == 2
    captured = capsys.readouterr()
    assert "任务清单不存在" in captured.err
    assert "materialize_campaign" in captured.err
    assert _tree(tmp_path) == before
    assert not (tmp_path / "campaigns").exists()


def test_dry_run_materialized_campaign_does_not_start(
    materialized: SimpleNamespace,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已物化 campaign 的 dry-run 通过校验但不产生 journal/results/attempt。"""
    _forbid_calls(
        monkeypatch,
        (runner, "_run_locked"),
        (runner, "run_episode_subprocess"),
    )
    return_code = runner.main(
        [
            "--config",
            str(materialized.config_path),
            "--phase",
            "P0",
            "--dry-run",
        ]
    )
    assert return_code == 0, capsys.readouterr().err
    root = materialized.root
    assert not (root / "journal.jsonl").exists()
    assert not (root / "results.csv").exists()
    assert not list((root / "raw").glob("*/attempt-*"))


# ---------------------------------------------------------------------------
# 显式准备前置的安全流程：独立 materialize_campaign → dry-run 只校验
# ---------------------------------------------------------------------------


def test_safe_prepared_campaign_passes_dry_run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """把 root 指向全新临时目录独立准备后，仅用 --dry-run 校验通过。"""
    campaign = _local_campaign(tmp_path)
    summary = cases.materialize_campaign(campaign, "P0")
    root = Path(summary["root"])
    config_path = root / "config.yaml"
    _forbid_calls(
        monkeypatch,
        (runner, "_run_locked"),
        (runner, "run_episode_subprocess"),
    )

    return_code = runner.main(
        ["--config", str(config_path), "--phase", "P0", "--dry-run"]
    )
    assert return_code == 0, capsys.readouterr().err
    assert (root / campaign.paths["tasks"] / "P0.jsonl").is_file()
    assert not (root / "journal.jsonl").exists()
    assert not list((root / "raw").glob("*/attempt-*"))


# ---------------------------------------------------------------------------
# P1+：真实合法冻结记录的合法准备与漂移拒绝（不替换 validator/loader）
# ---------------------------------------------------------------------------


def test_p1_legal_preparation_into_fresh_temp_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1+ 合法准备：真实合法冻结经真实校验后在全新临时目录生成阶段输入。"""
    campaign = _local_campaign(tmp_path)
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    freeze = write_real_freeze(campaign, monkeypatch, root=root)
    assert freeze == root / str(campaign.paths["reports"]) / "freeze.json"
    document = json.loads(freeze.read_text(encoding="utf-8"))
    assert document["schema"] == gates.FREEZE_SCHEMA
    assert set(document["checks"]) == set(gates.FREEZE_CHECKS)
    # 真实 validator（verify_current=True）而不是整函数 mock。
    validated = gates.validate_freeze(
        freeze,
        campaign_id=campaign.campaign_id,
        campaign=campaign,
        campaign_root=root,
        repo_root=REPO_ROOT,
        verify_current=True,
    )
    assert validated["campaign_id"] == campaign.campaign_id

    summary = cases.materialize_campaign(campaign, "P1")
    assert root == cases.campaign_root(campaign).resolve()
    assert summary["reused"] is False
    assert summary["task_count"] > 0
    tasks_path = root / campaign.paths["tasks"] / "P1.jsonl"
    assert tasks_path.is_file()
    assert len(schema.read_tasks(tasks_path)) == summary["task_count"]
    # 既有准备 API 只写阶段输入，不会触发调度 worker。
    assert not (root / "journal.jsonl").exists()
    assert not list((root / "raw").glob("*/attempt-*"))


def test_p1_preparation_rejects_freeze_drift(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1+ 冻结证据漂移时被真实 validator 拒绝，且不落 P1 tasks。"""
    campaign = _local_campaign(tmp_path)
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    freeze = write_real_freeze(campaign, monkeypatch, root=root)
    # 真实漂移：冻结引用的 P0 摘要文件被改写，摘要不再匹配。
    summary_path = root / str(campaign.paths["reports"]) / "P0_summary.json"
    summary_path.write_text(
        summary_path.read_text(encoding="utf-8") + "\n", encoding="utf-8"
    )
    with pytest.raises(gates.FreezeError, match="摘要"):
        gates.validate_freeze(
            freeze,
            campaign_id=campaign.campaign_id,
            campaign=campaign,
            campaign_root=root,
            repo_root=REPO_ROOT,
            verify_current=True,
        )
    with pytest.raises(ValueError, match="冻结记录"):
        cases.materialize_campaign(campaign, "P1")
    assert not (root / campaign.paths["tasks"] / "P1.jsonl").exists()
    assert not (root / "manifests" / "P1.materialized.json").exists()


def test_p1_preparation_rejects_invalid_freeze(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1+ 坏冻结文档（``{}``）被真实 validator 拒绝。"""
    campaign = _local_campaign(tmp_path)
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    freeze = root / str(campaign.paths["reports"]) / "freeze.json"
    freeze.parent.mkdir(parents=True, exist_ok=True)
    freeze.write_text("{}\n", encoding="utf-8")
    with pytest.raises(gates.FreezeError):
        gates.validate_freeze(
            freeze,
            campaign_id=campaign.campaign_id,
            campaign=campaign,
            campaign_root=root,
            repo_root=REPO_ROOT,
            verify_current=True,
        )
    with pytest.raises(ValueError, match="冻结"):
        cases.materialize_campaign(campaign, "P1")
    assert not (root / campaign.paths["tasks"] / "P1.jsonl").exists()


def test_existing_mismatched_materialization_not_overwritten(
    tmp_path: Path,
) -> None:
    """已存在且内容不一致的物化记录不被覆盖（幂等冲突明确报错）。"""
    campaign = _local_campaign(tmp_path)
    summary = cases.materialize_campaign(campaign, "P0")
    root = Path(summary["root"])
    before = _digest_tree(root)
    changed = dataclasses.replace(
        campaign,
        code_identity={**FAKE_CODE_IDENTITY, "git_commit": "other-commit"},
    )
    with pytest.raises(cases.MaterializationError, match="拒绝覆盖"):
        cases.materialize_campaign(changed, "P0")
    assert _digest_tree(root) == before


# ---------------------------------------------------------------------------
# CLI 参数传递
# ---------------------------------------------------------------------------


def test_main_plumbs_cli_arguments_to_run_campaign(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main 必须把 CLI 参数原样传给 run_campaign（不触发真实执行）。"""
    campaign = _local_campaign(tmp_path)
    config_path = _write_campaign_yaml(tmp_path, campaign)
    recorded: dict[str, Any] = {}

    def _fake_run_campaign(config: Any, **kwargs: Any) -> int:
        recorded["config"] = config
        recorded.update(kwargs)
        return 0

    monkeypatch.setattr(runner, "run_campaign", _fake_run_campaign)
    campaign_root = tmp_path / "root-override"

    return_code = runner.main(
        [
            "--config",
            str(config_path),
            "--phase",
            "P0",
            "--workers",
            "3",
            "--resume",
            "--dry-run",
            "--limit",
            "2",
            "--campaign-root",
            str(campaign_root),
        ]
    )
    assert return_code == 0
    assert recorded["phase"] == "P0"
    assert recorded["workers"] == 3
    assert recorded["resume"] is True
    assert recorded["dry_run"] is True
    assert recorded["limit"] == 2
    assert Path(recorded["campaign_root"]) == campaign_root


def test_runner_module_imports_share_object_identity() -> None:
    """模块入口导入的调度器与测试导入的是同一对象（不复制实现）。"""
    module = importlib.import_module("scripts.exp.run_r1d_tuning")
    assert module is runner
    assert module.run_campaign is runner.run_campaign
