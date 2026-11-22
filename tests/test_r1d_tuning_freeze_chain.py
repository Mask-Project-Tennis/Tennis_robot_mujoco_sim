"""RV2 残留 B：真实合法合成 P1 冻结链端到端验收（无真实回合）。

本文件是**真实链测试**（不是对冻结 loader/validator 的整函数 mock 单测）：

- ``freeze.json`` 是真实 schema 文档，由既有 ``gates.write_freeze`` 写出，
  内部会立即用真实 ``_validate_freeze_payload(verify_current=True)`` 自校验；
- 校验链全程真实：``gates.validate_freeze`` / ``gates.load_freeze_manifests`` /
  ``cases._validate_p0_freeze`` / ``gates.validate_phase_start`` 均不被替换；
- P0/P1 任务由真实 ``cases.materialize_campaign`` 物化；
- ``--dry-run`` 用禁止调用哨兵证明不启动 worker/Popen、不生成 attempt；
- worker 用真实 ``main``（真实执行前校验、真实 v2 writer、真实 completion），
  只把 ``run_v12_episode``（真实 MuJoCo 回合）替换为 fake——这是允许控制的
  外部边界，禁止真实回合；
- ``tuning_replay.load_tuning_replay`` 从保存配置/闭包重建，并与真实冻结记录
  逐条比对模型依赖摘要。

被允许控制的外部边界只有：``gates.collect_code_identity`` 返回测试固定身份
（理由：worktree 存在其他 owner 并发未提交改动，真实 git 身份必然 dirty，而
冻结门禁要求 dirty=False；该函数只负责采集环境事实，不参与冻结语义判断），
以及 ``run_v12_episode`` 的 fake 实现。冻结 loader/validator/决策校验保持真实。
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

# 复用同目录真实 worker 链测试的 campaign 物化与 fake 回合基础设施。
import test_r1d_tuning_worker_artifact_errors as artifact_errors
import test_r1d_tuning_worker_numerical as base

from scripts.exp import r1d_tuning_cases as cases
from scripts.exp import r1d_tuning_gates as gates
from scripts.exp import r1d_tuning_schema as schema
from scripts.exp import run_r1d_tuning as runner
from scripts.exp import tuning_replay

CONFIG_PATH = _REPO_ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml"

#: 测试固定代码身份：必须满足冻结门禁 ``dirty=False`` + 非空 ``git_commit``。
FAKE_CODE_IDENTITY: dict[str, Any] = {
    "schema": "test",
    "files": {},
    "dirty": False,
    "git_commit": "test-commit",
}


def _local_campaign(
    tmp_path: Path, *, reports: str | None = None
) -> schema.CampaignConfig:
    """把真实 campaign 配置重定向到临时根并使用测试固定身份。"""
    loaded = schema.load_campaign(CONFIG_PATH)
    paths = {**loaded.paths, "root": str(tmp_path / "campaigns")}
    if reports is not None:
        paths["reports"] = reports
    return dataclasses.replace(
        loaded,
        code_identity=dict(FAKE_CODE_IDENTITY),
        paths=paths,
    )


def _p0_tasks_path(root: Path, campaign: schema.CampaignConfig) -> Path:
    """返回 campaign 根内 P0 任务清单路径。"""
    return root / str(campaign.paths["tasks"]) / "P0.jsonl"


def _write_p0_summary(root: Path, campaign: schema.CampaignConfig) -> Path:
    """写一个真实存在的 P0 摘要文档（冻结记录引用的证据文件）。"""
    path = root / str(campaign.paths["reports"]) / "P0_summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        schema.atomic_write_json(
            path,
            {
                "schema": "r1d_tuning_summary_v1",
                "campaign_id": campaign.campaign_id,
                "phase": "P0",
                "phase_closed": False,
            },
        )
    return path


def _freeze_checks(root: Path, campaign: schema.CampaignConfig) -> dict[str, Any]:
    """构造七项真实通过的检查证据（全部指向真实 P0 任务清单）。"""
    tasks = _p0_tasks_path(root, campaign)
    assert tasks.is_file(), f"P0 任务清单不存在：{tasks}"
    tasks_rel = Path(campaign.paths["tasks"]) / "P0.jsonl"
    sha = schema.sha256_file(tasks)
    return {
        name: {
            "passed": True,
            "evidence": [{"path": tasks_rel.as_posix(), "sha256": sha}],
            "details": {"check": name},
        }
        for name in gates.FREEZE_CHECKS
    }


def write_real_freeze(
    campaign: schema.CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    root: Path | None = None,
    run_parameters: dict[str, Any] | None = None,
) -> Path:
    """对已物化 P0 的 campaign 写出真实合法冻结记录，返回 freeze 路径。

    只 patch ``gates.collect_code_identity``（外部环境采集边界）为 campaign
    携带的测试固定身份；``write_freeze`` 内部的固定输入/候选清单重建、checks
    证据摘要、``record_sha256`` 自校验全部走真实实现。

    Args:
        campaign: 已物化 P0 的 campaign 配置。
        monkeypatch: pytest monkeypatch（用于固定代码身份）。
        root: campaign 根（默认取 campaign.paths["root"]）。
        run_parameters: 冻结的运行参数（默认 workers=1/timeout_s=30）。

    Returns:
        冻结记录文件路径。
    """
    campaign_root = Path(root or cases.campaign_root(campaign))
    report_dir = campaign_root / str(campaign.paths["reports"])
    report_dir.mkdir(parents=True, exist_ok=True)
    p0_tasks = _p0_tasks_path(campaign_root, campaign)
    p0_summary = _write_p0_summary(campaign_root, campaign)
    monkeypatch.setattr(
        gates,
        "collect_code_identity",
        lambda *args, **kwargs: dict(campaign.code_identity),
    )
    fixed = gates.build_fixed_input_manifest(
        campaign, repo_root=_REPO_ROOT, campaign_root=campaign_root
    )
    candidate = gates.build_candidate_manifest(campaign)
    # 冻结运行参数必须与后续 ``--dry-run`` 的启动参数一致（P1 启动门禁要求
    # 完全相等），因此默认取 campaign 的默认 workers 与 timeout_s。
    params = (
        {
            "workers": int(campaign.workers_default),
            "timeout_s": float(campaign.timeout_s),
        }
        if run_parameters is None
        else dict(run_parameters)
    )
    freeze_path = report_dir / "freeze.json"
    gates.write_freeze(
        freeze_path,
        campaign_id=campaign.campaign_id,
        campaign=campaign,
        code_identity=dict(campaign.code_identity),
        fixed_input_manifest=fixed,
        candidate_manifest=candidate,
        p0_tasks_path=p0_tasks,
        p0_summary_path=p0_summary,
        checks=_freeze_checks(campaign_root, campaign),
        run_parameters=params,
        campaign_root=campaign_root,
        repo_root=_REPO_ROOT,
    )
    return freeze_path


def _forbid_dry_run_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """把 dry-run 绝不应触达的 worker/Popen 入口替换为抛错哨兵。"""

    def _forbidden(name: str) -> Any:
        def _raise(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError(f"dry-run 不应调用 {name}")

        return _raise

    monkeypatch.setattr(runner, "_run_locked", _forbidden("_run_locked"))
    monkeypatch.setattr(
        runner, "run_episode_subprocess", _forbidden("run_episode_subprocess")
    )
    monkeypatch.setattr(
        runner, "build_episode_command", _forbidden("build_episode_command")
    )


def _assert_no_run_artifacts(root: Path) -> None:
    """断言 campaign 根内没有调度/执行产物。"""
    assert not (root / "journal.jsonl").exists()
    assert not (root / "results.csv").exists()
    assert not list((root / "raw").glob("*/attempt-*"))


def _run_task(
    root: Path,
    tasks_path: Path,
    task: schema.TaskSpec,
    *,
    fake_run_v12_episode: Any,
) -> SimpleNamespace:
    """在指定 campaign 根内用真实 worker main 跑一个任务。"""
    campaign = SimpleNamespace(root=root, tasks_path=tasks_path)
    return base._run_worker(
        campaign=campaign,
        task=task,
        fake_run_v12_episode=fake_run_v12_episode,
    )


def _read_completion(attempt_dir: Path) -> dict[str, Any]:
    """读取 attempt 的 completion.json。"""
    path = attempt_dir / "completion.json"
    assert path.is_file(), base._completion_debug(attempt_dir)
    return json.loads(path.read_text(encoding="utf-8"))


def _tamper_real_freeze_closure(freeze_path: Path) -> None:
    """篡改真实冻结记录保存的模型依赖闭包摘要（并保持记录自洽）。

    通过“改固定输入清单 + 同步 manifests 引用/input_manifest_hash/
    record_sha256”模拟一份**文档层面仍自洽、但闭包内容已漂移**的冻结记录；
    这样 ``load_freeze_manifests`` 仍能读取它，回放必须靠与 v2 保存闭包的
    逐条比对才能发现漂移。
    """
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    fixed_ref = payload["manifests"]["fixed_input_manifest"]
    fixed_path = freeze_path.parents[1] / Path(*fixed_ref["path"].split("/"))
    fixed = json.loads(fixed_path.read_text(encoding="utf-8"))
    assert fixed["model_dependency"], "冻结固定输入清单缺少模型依赖闭包"
    fixed["model_dependency"][0]["sha256"] = "0" * 64
    fixed_path.write_text(
        json.dumps(fixed, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    payload["manifests"]["fixed_input_manifest"]["sha256"] = schema.sha256_file(
        fixed_path
    )
    payload["input_manifest_hash"] = schema.sha256_payload(fixed)
    payload["record_sha256"] = gates._payload_digest(
        payload, field="record_sha256"
    )
    freeze_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )


def test_legal_freeze_chain_prepare_dry_run_worker_and_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """合法冻结：真实 P1 物化 → dry-run 只校验 → 真实 worker → 真实回放。"""
    campaign = _local_campaign(tmp_path)
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    freeze_path = write_real_freeze(campaign, monkeypatch)

    # 真实冻结文档（不是 {}）：真实 schema + 真实摘要自校验通过。
    payload = json.loads(freeze_path.read_text(encoding="utf-8"))
    assert payload["schema"] == gates.FREEZE_SCHEMA
    assert payload["status"] == "passed"
    assert set(payload["checks"]) == set(gates.FREEZE_CHECKS)
    validated = gates.validate_freeze(
        freeze_path,
        campaign_id=campaign.campaign_id,
        campaign=campaign,
        campaign_root=root,
        repo_root=_REPO_ROOT,
        verify_current=True,
    )
    assert validated["campaign_id"] == campaign.campaign_id
    loaded = gates.load_freeze_manifests(freeze_path, campaign_root=root)
    assert loaded["fixed_input_manifest"]["campaign_id"] == campaign.campaign_id

    # 真实 P1 物化（不是 mock：走 _validate_p0_freeze + 真实冻结校验）。
    summary = cases.materialize_campaign(campaign, "P1")
    p1_count = int(summary["task_count"])
    assert p1_count > 0
    p1_tasks_path = root / str(campaign.paths["tasks"]) / "P1.jsonl"
    p1_tasks = schema.read_tasks(p1_tasks_path)
    assert len(p1_tasks) == p1_count

    # dry-run：只校验，不启动 worker/Popen，不生成 attempt/journal/results。
    _forbid_dry_run_workers(monkeypatch)
    config_path = root / "config.yaml"
    assert runner.main(
        ["--config", str(config_path), "--phase", "P1", "--dry-run"]
    ) == 0
    _assert_no_run_artifacts(root)
    assert not list((root / "raw").glob("*/attempt-*"))

    # 真实 worker（fake 回合）执行 P1 任务：真实冻结校验 + 真实 v2 产物。
    task = p1_tasks[0]
    record = _run_task(
        root,
        p1_tasks_path,
        task,
        fake_run_v12_episode=artifact_errors._make_fake_episode(mode="ok"),
    )
    assert record.returncode == 0, base._completion_debug(record.attempt_dir)
    completion = _read_completion(record.attempt_dir)
    assert completion["status"] == "ok"
    metadata = completion["execution_metadata"]
    assert metadata["validation_source"] == "freeze_manifest"
    assert metadata["v2_artifacts"] == {"written": True}
    for name in ("v12_episode", "v12_episode_npz", "v12_episode_snapshot"):
        assert name in completion["artifacts"]
    v2_dir = record.attempt_dir / "v12_episode"
    assert (v2_dir / "v12_episode.json").is_file()
    assert (v2_dir / "v12_episode.npz").is_file()
    assert (v2_dir / "snapshot" / "manifest.json").is_file()

    # 真实回放：从保存配置/闭包重建，且与真实冻结记录比对了依赖摘要。
    replay = tuning_replay.load_tuning_replay(record.attempt_dir)
    assert replay.task.phase == "P1"
    assert replay.summary["model_dependency_source"] == "freeze"
    assert replay.summary["planning_nominal"] is True
    assert replay.summary["model_dependency_count"] > 0
    assert replay.campaign_root == root.resolve()


def test_legal_freeze_chain_custom_reports_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """自定义 reports 目录：冻结写入/物化/worker 校验/回放全链使用该路径。"""
    campaign = _local_campaign(tmp_path, reports="custom_reports")
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    assert (root / "custom_reports").is_dir()
    freeze_path = write_real_freeze(campaign, monkeypatch)
    assert freeze_path == (root / "custom_reports" / "freeze.json")
    # 默认 reports 下没有冻结记录：写死 reports/freeze.json 的实现会在此失败。
    assert not (root / "reports" / "freeze.json").exists()

    summary = cases.materialize_campaign(campaign, "P1")
    assert int(summary["task_count"]) > 0
    p1_tasks_path = root / str(campaign.paths["tasks"]) / "P1.jsonl"
    task = schema.read_tasks(p1_tasks_path)[0]

    _forbid_dry_run_workers(monkeypatch)
    assert runner.main(
        [
            "--config",
            str(root / "config.yaml"),
            "--phase",
            "P1",
            "--dry-run",
        ]
    ) == 0
    _assert_no_run_artifacts(root)

    record = _run_task(
        root,
        p1_tasks_path,
        task,
        fake_run_v12_episode=artifact_errors._make_fake_episode(mode="ok"),
    )
    assert record.returncode == 0, base._completion_debug(record.attempt_dir)
    metadata = _read_completion(record.attempt_dir)["execution_metadata"]
    assert metadata["validation_source"] == "freeze_manifest"

    replay = tuning_replay.load_tuning_replay(record.attempt_dir)
    assert replay.summary["model_dependency_source"] == "freeze"
    assert replay.summary["planning_nominal"] is True


def test_bad_freeze_document_is_rejected_by_real_validator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """坏冻结文档（``{}``）被真实 validator 拒绝，P1 物化与准备不落地。"""
    campaign = _local_campaign(tmp_path)
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    monkeypatch.setattr(
        gates,
        "collect_code_identity",
        lambda *args, **kwargs: dict(campaign.code_identity),
    )
    freeze_path = root / str(campaign.paths["reports"]) / "freeze.json"
    freeze_path.parent.mkdir(parents=True, exist_ok=True)
    freeze_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(gates.FreezeError):
        gates.validate_freeze(
            freeze_path,
            campaign_id=campaign.campaign_id,
            campaign=campaign,
            campaign_root=root,
            repo_root=_REPO_ROOT,
            verify_current=True,
        )
    with pytest.raises(ValueError, match="冻结"):
        cases.materialize_campaign(campaign, "P1")
    assert not (root / str(campaign.paths["tasks"]) / "P1.jsonl").exists()
    assert not (root / "manifests" / "P1.materialized.json").exists()
    _assert_no_run_artifacts(root)


def test_freeze_drift_is_rejected_by_real_validator(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """冻结后 P0 摘要/代码身份漂移：真实 validator 与 P1 物化都必须拒绝。"""
    campaign = _local_campaign(tmp_path)
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    freeze_path = write_real_freeze(campaign, monkeypatch)
    summary_path = root / str(campaign.paths["reports"]) / "P0_summary.json"

    # 摘要漂移：P0 摘要被改写后，冻结记录引用的 sha256 不再匹配。
    original = summary_path.read_text(encoding="utf-8")
    summary_path.write_text(original + "\n", encoding="utf-8")
    with pytest.raises(gates.FreezeError, match="摘要"):
        gates.validate_freeze(
            freeze_path,
            campaign_id=campaign.campaign_id,
            campaign=campaign,
            campaign_root=root,
            repo_root=_REPO_ROOT,
            verify_current=True,
        )
    with pytest.raises(ValueError, match="冻结记录"):
        cases.materialize_campaign(campaign, "P1")
    assert not (root / str(campaign.paths["tasks"]) / "P1.jsonl").exists()
    summary_path.write_text(original, encoding="utf-8")

    # 代码身份漂移：当前采集身份与冻结身份不一致时必须拒绝。
    monkeypatch.setattr(
        gates,
        "collect_code_identity",
        lambda *args, **kwargs: {
            **dict(campaign.code_identity),
            "git_commit": "other-commit",
        },
    )
    with pytest.raises(gates.FreezeError, match="code_commit|代码身份"):
        gates.validate_freeze(
            freeze_path,
            campaign_id=campaign.campaign_id,
            campaign=campaign,
            campaign_root=root,
            repo_root=_REPO_ROOT,
            verify_current=True,
        )
    with pytest.raises(ValueError, match="冻结记录"):
        cases.materialize_campaign(campaign, "P1")
    assert not (root / str(campaign.paths["tasks"]) / "P1.jsonl").exists()


def test_replay_rejects_drift_against_real_freeze_closure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回放按真实冻结闭包校验：v2 保存闭包摘要漂移必须拒绝。"""
    campaign = _local_campaign(tmp_path)
    p0 = cases.materialize_campaign(campaign, "P0")
    root = Path(p0["root"])
    freeze_path = write_real_freeze(campaign, monkeypatch)
    cases.materialize_campaign(campaign, "P1")
    p1_tasks_path = root / str(campaign.paths["tasks"]) / "P1.jsonl"
    task = schema.read_tasks(p1_tasks_path)[0]
    record = _run_task(
        root,
        p1_tasks_path,
        task,
        fake_run_v12_episode=artifact_errors._make_fake_episode(mode="ok"),
    )
    assert record.returncode == 0, base._completion_debug(record.attempt_dir)
    replay = tuning_replay.load_tuning_replay(record.attempt_dir)
    assert replay.summary["model_dependency_source"] == "freeze"

    # 冻结闭包被篡改（文档仍自洽）→ load_freeze_manifests 仍可读，
    # 但回放与 v2 保存闭包逐条比对时必须拒绝。
    _tamper_real_freeze_closure(freeze_path)
    gates.load_freeze_manifests(freeze_path, campaign_root=root)
    with pytest.raises(tuning_replay.TuningReplayError, match="摘要漂移"):
        tuning_replay.load_tuning_replay(record.attempt_dir)
