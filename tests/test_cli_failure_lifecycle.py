"""B4/E-101+E-102：CLI 失败路径与 worker/调度器结束语义测试。

覆盖 S11 的 CLI/调度两层（均为轻量路径，不启动真实仿真回合）：
- ``scripts.rm65_mpc_v12.main``：运行期异常 → exit 1 + stderr 标记 +
  ``execution_failure.json``；产物写盘失败 → exit 1 且带审计记录；成功 → 0；
- R1D overlay 分派：写盘异常 → exit 1 + 记录；运行期参数/文件错误 → exit 2 +
  记录（保持既有参数错误语义）；
- 调参 worker（``_run_r1d_tuning_episode``）的 timeout/interrupted completion
  文件语义：不写伪成功 v2 产物、不覆盖既有 completion；
- 调度器（``run_r1d_tuning``）：``--fail-on-zero-success`` 默认关闭、零任务
  分支退出码与 summary、summary 单行 JSON 与 manifest 附加键。

所有用例使用 tmp_path / monkeypatch / capsys，不跑真实回合、不启动子进程。
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from scripts import rm65_mpc_v12 as cli
from scripts.exp import _run_r1d_tuning_episode as worker_module
from scripts.exp import run_r1d_tuning as scheduler_module
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    TaskSpec,
    compute_task_id,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
_R1D_PROFILE = REPO_ROOT / "configs" / "robots" / "r1d_right.yaml"


# ──────────────────────────────────────────────────────────────────────
# worker completion 文件语义（E-102）
# ──────────────────────────────────────────────────────────────────────
def _make_task() -> TaskSpec:
    """构造一个合法 v1 TaskSpec（只用于 completion 文件断言）。"""
    identity: dict[str, Any] = {
        "schema": TASK_SCHEMA_VERSION,
        "campaign_id": "camp-test",
        "phase": "P0",
        "mode": "torque",
        "candidate_id": "cand-1",
        "case_id": "case-1",
        "physics_condition_id": "nominal",
        "evaluation_protocol_hash": "e" * 64,
        "code_identity_hash": "c" * 64,
        "physics_model_hash": "p" * 64,
    }
    return TaskSpec(
        schema_version=TASK_SCHEMA_VERSION,
        task_id=compute_task_id(identity),
        campaign_id="camp-test",
        phase="P0",
        mode="torque",
        candidate_id="cand-1",
        case_id="case-1",
        physics_condition_id="nominal",
        evaluation_protocol_hash="e" * 64,
        code_identity_hash="c" * 64,
        physics_model_hash="p" * 64,
        identity=identity,
        argv=(),
        task_overrides={},
        effective_config={},
        ball_initial_state={},
        physics_condition={},
        evaluation_protocol={},
        inputs={},
    )


def _read_completion(attempt_dir: Path) -> dict[str, Any]:
    """读取 worker 写出的 completion.json。"""
    return json.loads((attempt_dir / "completion.json").read_text(encoding="utf-8"))


class TestWorkerCompletionLifecycle:
    """timeout / interrupted completion 的文件语义与拒绝覆盖。"""

    def test_timeout_completion_declares_no_artifacts(self, tmp_path: Path) -> None:
        """软超时 completion：status=timeout、无 v2/轨迹产物、metrics 带 timed_out。"""
        task = _make_task()
        attempt_dir = tmp_path / "attempt-0001"
        attempt_dir.mkdir()

        worker_module._write_timeout_completion(
            task=task,
            attempt_dir=attempt_dir,
            result=SimpleNamespace(metrics={"total_steps": 7, "safe_steps": 4}),
            started_utc="2026-01-01T00:00:00+00:00",
            started_perf=time.perf_counter(),
        )

        payload = _read_completion(attempt_dir)
        assert payload["schema_version"] == "r1d_tuning_attempt_v1"
        assert payload["status"] == "timeout"
        assert payload["failure_reason"] == "wall_timeout"
        assert payload["metrics"]["timed_out"] is True
        assert payload["metrics"]["total_steps"] == 7
        assert payload["metrics"]["safe_steps"] == 4
        assert payload["artifacts"] == {}
        assert payload["execution_metadata"]["v2_artifacts"] == {
            "written": False,
            "reason": "run_incomplete_soft_deadline",
        }
        # 不得声明任何已发布产物
        assert not (attempt_dir / "trajectory.npz").exists()
        assert not (attempt_dir / "v12_episode").exists()
        assert not (attempt_dir / "evaluation.json").exists()
        assert not (attempt_dir / "physics_snapshot.json").exists()

    def test_interrupted_completion_semantics(self, tmp_path: Path) -> None:
        """中断 completion：status=interrupted、允许 resume、无伪成功产物。"""
        task = _make_task()
        attempt_dir = tmp_path / "attempt-0001"
        attempt_dir.mkdir()

        worker_module._write_interrupted_completion(
            task=task,
            attempt_dir=attempt_dir,
            started_utc="2026-01-01T00:00:00+00:00",
            started_perf=time.perf_counter(),
        )

        payload = _read_completion(attempt_dir)
        assert payload["status"] == "interrupted"
        assert payload["failure_reason"] == "interrupted"
        assert payload["metrics"]["interrupted"] is True
        assert payload["execution_metadata"]["v2_artifacts"] == {
            "written": False,
            "reason": "cancelled",
        }
        assert not (attempt_dir / "trajectory.npz").exists()
        assert not (attempt_dir / "v12_episode").exists()

    def test_existing_completion_is_never_overwritten(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        """已有 completion 时 timeout/interrupted 均拒绝覆盖（保留首次声明）。"""
        task = _make_task()
        attempt_dir = tmp_path / "attempt-0001"
        attempt_dir.mkdir()
        worker_module._write_timeout_completion(
            task=task,
            attempt_dir=attempt_dir,
            result=SimpleNamespace(metrics={"total_steps": 1, "safe_steps": 1}),
            started_utc="2026-01-01T00:00:00+00:00",
            started_perf=time.perf_counter(),
        )
        first = _read_completion(attempt_dir)

        with caplog.at_level("ERROR"):
            worker_module._write_interrupted_completion(
                task=task,
                attempt_dir=attempt_dir,
                started_utc="2026-01-01T00:00:01+00:00",
                started_perf=time.perf_counter(),
            )

        assert _read_completion(attempt_dir) == first
        assert first["status"] == "timeout"
        assert "拒绝" in caplog.text


# ──────────────────────────────────────────────────────────────────────
# RM65 CLI：运行期异常 / 写盘失败 / 成功（E-101）
# ──────────────────────────────────────────────────────────────────────
def _cli_args(tmp_path: Path) -> SimpleNamespace:
    """构造 main() 使用的最小参数命名空间（其余字段由 main 直接读取）。"""
    return SimpleNamespace(
        log_level="INFO",
        task_overrides=None,
        sim_limits=False,
        dump_step_timing=False,
        dump_trajectory=None,
        dump_step_latencies=False,
    )


def _patch_cli_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    run_impl: Any,
) -> None:
    """把 cli.main 的解析/配置/运行期替换成轻量替身。"""
    args = _cli_args(tmp_path)
    fake_parser = SimpleNamespace(parse_args=lambda argv: args)

    class _FakeParserError(Exception):
        """占位：fake parser 不支持 error（main 不应走到这里）。"""

    def _unexpected_error(message: str) -> None:
        raise AssertionError(f"不应触发 parser.error：{message}")

    fake_parser.error = _unexpected_error  # type: ignore[attr-defined]
    monkeypatch.setattr(sys, "argv", ["rm65_mpc_v12.py"])
    monkeypatch.setattr(cli, "_build_parser", lambda: fake_parser)
    monkeypatch.setattr(cli, "_parse_task_overrides", lambda raw: {})
    monkeypatch.setattr(cli, "_dispatch_robot_selection", lambda parser, args_, argv: None)
    monkeypatch.setattr(
        cli,
        "_config_or_error",
        lambda parser, args_, argv: SimpleNamespace(
            robot_id="rm65", output_dir=str(tmp_path), dt=0.005, viewer=False
        ),
    )
    monkeypatch.setattr(cli, "_runtime_explicit_options", lambda parser, args_, argv: {})
    monkeypatch.setattr(cli, "run_v12_episode", run_impl)
    monkeypatch.setattr(cli, "_print_rm65_summary", lambda result: None)
    monkeypatch.setattr(cli, "_plot_rm65_episode", lambda config, result: None)


class TestRm65CliFailurePaths:
    """RM65 主入口失败退出码、stderr 标记与审计记录。"""

    def test_run_exception_exit_one_and_record(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """run_v12_episode 抛异常 → exit 1 + episode_failed 标记 + 记录文件。"""
        _patch_cli_main(
            monkeypatch,
            tmp_path,
            run_impl=lambda *args, **kwargs: (_ for _ in ()).throw(
                RuntimeError("boom")
            ),
        )

        with caplog.at_level("ERROR"), pytest.raises(SystemExit) as excinfo:
            cli.main()

        assert excinfo.value.code == 1
        record_path = tmp_path / "execution_failure.json"
        assert record_path.is_file()
        record = json.loads(record_path.read_text(encoding="utf-8"))
        assert record["schema"] == "r1d_episode_attempt_v1"
        assert record["outcome"] == "failed"
        assert record["failure_reason"] == "run_v12_episode"
        assert record["error"] == "RuntimeError: boom"
        assert record["artifact_committed"] is False
        assert record["record_kind"] == "cli_execution_failure"
        assert record["robot_id"] == "rm65"
        assert "episode_failed=true robot=rm65" in caplog.text

    def test_artifact_write_failure_exit_one(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """产物写盘失败 → 不静默成功，exit 1 并尽力写审计记录。"""
        _patch_cli_main(
            monkeypatch,
            tmp_path,
            run_impl=lambda *args, **kwargs: SimpleNamespace(
                metrics={}, config=SimpleNamespace(output_dir=str(tmp_path))
            ),
        )
        monkeypatch.setattr(
            cli,
            "write_episode_artifacts",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk full")),
        )

        with caplog.at_level("ERROR"), pytest.raises(SystemExit) as excinfo:
            cli.main()

        assert excinfo.value.code == 1
        record = json.loads(
            (tmp_path / "execution_failure.json").read_text(encoding="utf-8")
        )
        assert record["failure_reason"] == "artifact_write"
        assert record["error"] == "OSError: disk full"
        assert record["artifact_error_names"] == []
        assert "artifact_write_failed=true robot=rm65" in caplog.text

    def test_success_path_exit_zero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """成功路径正常返回（不抛 SystemExit），且不写失败记录。"""
        _patch_cli_main(
            monkeypatch,
            tmp_path,
            run_impl=lambda *args, **kwargs: SimpleNamespace(
                metrics={}, config=SimpleNamespace(output_dir=str(tmp_path))
            ),
        )
        monkeypatch.setattr(cli, "_write_rm65_episode_artifacts", lambda result: None)

        cli.main()

        assert not (tmp_path / "execution_failure.json").exists()


# ──────────────────────────────────────────────────────────────────────
# R1D overlay 分派失败路径（E-101）
# ──────────────────────────────────────────────────────────────────────
def _parse_r1d_overlay_args() -> Any:
    """用真实 parser 解析 R1D overlay 分派所需参数。"""
    parser = cli._build_parser()
    return parser, parser.parse_args(["--robot-config", str(_R1D_PROFILE)])


def _patch_overlay_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """替换 overlay 分派的配置/运行期/打印，保留写盘失败路径真实实现。"""
    monkeypatch.setattr(
        cli,
        "_config_or_error",
        lambda parser, args, argv: SimpleNamespace(output_dir=str(tmp_path)),
    )
    monkeypatch.setattr(cli, "_runtime_explicit_options", lambda parser, args, argv: {})
    monkeypatch.setattr(cli, "run_v12_episode", lambda config, **kwargs: SimpleNamespace())
    monkeypatch.setattr(cli, "_print_r1d_result", lambda payload, output_dir: None)
    monkeypatch.setattr(cli, "_view_r1d_overlay", lambda config, result: None)


class TestR1dOverlayDispatchFailure:
    """R1D overlay 分派：写盘失败 exit 1，运行期参数错误保持 exit 2。"""

    def test_overlay_artifact_write_failure_exit_one(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """write_v12_r1d_artifacts 抛 OSError → exit 1 + 记录。"""
        parser, args = _parse_r1d_overlay_args()
        _patch_overlay_dispatch(monkeypatch, tmp_path)
        monkeypatch.setattr(
            cli,
            "write_v12_r1d_artifacts",
            lambda result, output_dir: (_ for _ in ()).throw(OSError("disk full")),
        )

        with caplog.at_level("ERROR"), pytest.raises(SystemExit) as excinfo:
            cli._dispatch_robot_selection(parser, args, [])

        assert excinfo.value.code == 1
        record = json.loads(
            (tmp_path / "execution_failure.json").read_text(encoding="utf-8")
        )
        assert record["failure_reason"] == "artifact_write"
        assert record["robot_id"] == "unitree_r1d"
        assert "artifact_write_failed=true robot=unitree_r1d" in caplog.text

    def test_overlay_run_exception_keeps_exit_two(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """运行期参数/文件错误（ValueError）保留 exit 2，但仍写审计记录。"""
        parser, args = _parse_r1d_overlay_args()
        _patch_overlay_dispatch(monkeypatch, tmp_path)
        monkeypatch.setattr(
            cli,
            "run_v12_episode",
            lambda config, **kwargs: (_ for _ in ()).throw(ValueError("bad config")),
        )

        with caplog.at_level("ERROR"), pytest.raises(SystemExit) as excinfo:
            cli._dispatch_robot_selection(parser, args, [])

        assert excinfo.value.code == 2
        record = json.loads(
            (tmp_path / "execution_failure.json").read_text(encoding="utf-8")
        )
        assert record["failure_reason"] == "run_v12_episode"
        assert record["robot_id"] == "unitree_r1d"
        assert "episode_failed=true robot=unitree_r1d" in caplog.text


# ──────────────────────────────────────────────────────────────────────
# 调度器：summary / manifest / --fail-on-zero-success（E-102）
# ──────────────────────────────────────────────────────────────────────
def _make_scheduler_config() -> SimpleNamespace:
    """构造调度器测试用最小 campaign 配置（仅被 summary/manifest 读取）。"""
    return SimpleNamespace(
        campaign_id="camp-test",
        timeout_s=1.0,
        code_identity={},
        evaluation_protocol=SimpleNamespace(hash="h" * 64),
    )


def _patch_zero_task_campaign(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    planned: int,
    task_count: int,
) -> Path:
    """把 run_campaign 的清单/门禁/锁替换为内存替身。"""
    tasks_path = tmp_path / "tasks.jsonl"
    tasks_path.write_text("", encoding="utf-8")
    fake_tasks = [object() for _ in range(task_count)]

    monkeypatch.setattr(
        scheduler_module,
        "resolve_campaign_root",
        lambda config, campaign_root: tmp_path,
    )
    monkeypatch.setattr(
        scheduler_module,
        "phase_tasks_path",
        lambda config, root, phase: tasks_path,
    )
    monkeypatch.setattr(scheduler_module, "read_tasks", lambda path: list(fake_tasks))
    monkeypatch.setattr(scheduler_module, "_check_phase_inputs", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        scheduler_module,
        "_validate_phase_gates",
        lambda *args, **kwargs: ({}, {"task_count": planned}),
    )

    class _FakeCoordinatorLock:
        """替换真实排他锁（避免在 tmp_path 创建锁文件）。"""

        def __init__(self, root: Path) -> None:
            self.root = root

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *exc_info: object) -> bool:
            return False

    monkeypatch.setattr(scheduler_module, "CoordinatorLock", _FakeCoordinatorLock)
    return tasks_path


def _parse_single_summary(stdout: str) -> dict[str, Any]:
    """从 stdout 提取唯一的 summary 单行 JSON。"""
    lines = [line for line in stdout.splitlines() if line.strip()]
    assert len(lines) == 1, f"summary 必须是单行 JSON，实际输出 {lines!r}"
    return json.loads(lines[0])


class TestSchedulerSummary:
    """零任务/strict/dry-run 退出码与 summary 结构。"""

    def test_zero_attempt_default_exit_zero(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """零任务默认退出 0（兼容旧语义），summary 暴露 zero_attempted。"""
        _patch_zero_task_campaign(monkeypatch, tmp_path, planned=0, task_count=0)

        code = scheduler_module.run_campaign(
            _make_scheduler_config(), workers=1, resume=False, campaign_root=tmp_path
        )

        assert code == 0
        summary = _parse_single_summary(capsys.readouterr().out)
        assert summary["schema"] == "r1d_tuning_summary_v1"
        assert summary["event"] == "r1d_tuning_summary"
        assert summary["attempted"] == 0
        assert summary["succeeded"] == 0
        assert summary["zero_attempted"] is True
        assert summary["strict"] is False
        assert "dry_run" not in summary
        assert not (tmp_path / "manifest.json").exists()

    def test_zero_attempt_strict_exit_one(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """--fail-on-zero-success：零尝试返回 1。"""
        _patch_zero_task_campaign(monkeypatch, tmp_path, planned=0, task_count=0)

        code = scheduler_module.run_campaign(
            _make_scheduler_config(),
            workers=1,
            resume=False,
            campaign_root=tmp_path,
            fail_on_zero_success=True,
        )

        assert code == 1
        summary = _parse_single_summary(capsys.readouterr().out)
        assert summary["strict"] is True
        assert summary["zero_attempted"] is True

    def test_zero_attempt_strict_dry_run_exit_zero(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """dry-run 下 strict 不生效（未真正尝试，不应判失败）。"""
        _patch_zero_task_campaign(monkeypatch, tmp_path, planned=0, task_count=0)

        code = scheduler_module.run_campaign(
            _make_scheduler_config(),
            workers=1,
            resume=False,
            campaign_root=tmp_path,
            fail_on_zero_success=True,
            dry_run=True,
        )

        assert code == 0
        summary = _parse_single_summary(capsys.readouterr().out)
        assert summary["dry_run"] is True
        assert summary["strict"] is True

    def test_dry_run_with_planned_tasks_exit_zero(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """有计划任务但 dry-run：打印 dry_run summary 并返回 0。"""
        _patch_zero_task_campaign(monkeypatch, tmp_path, planned=2, task_count=2)

        code = scheduler_module.run_campaign(
            _make_scheduler_config(),
            workers=1,
            resume=False,
            campaign_root=tmp_path,
            dry_run=True,
        )

        assert code == 0
        summary = _parse_single_summary(capsys.readouterr().out)
        assert summary["dry_run"] is True
        assert summary["attempted"] == 0

    def test_build_summary_counts_mapping(self) -> None:
        """_build_summary 把 counts 映射成合同字段（failed/timeout/cancelled/...）。"""
        summary = scheduler_module._build_summary(
            _make_scheduler_config(),
            run_id="run-test",
            phase="P1",
            counts={
                "failed": 2,
                "timeout": 1,
                "interrupted": 3,
                "error": 4,
                "invalid": 5,
                "unknown": 6,
                "skipped": 7,
            },
            attempted=8,
            succeeded=2,
            strict=False,
            interrupted_run=True,
            cancelled_extra=2,
        )

        assert summary["failed"] == 2
        assert summary["timed_out"] == 1
        assert summary["cancelled"] == 5
        assert summary["error"] == 4
        assert summary["invalid"] == 5
        assert summary["unknown"] == 6
        assert summary["skipped_resumed"] == 7
        assert summary["zero_attempted"] is False
        assert summary["interrupted_run"] is True
        assert "dry_run" not in summary

    def test_print_summary_single_line_json(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """_print_summary 输出单行 JSON（供上层按行解析）。"""
        summary = scheduler_module._build_summary(
            _make_scheduler_config(),
            run_id="run-test",
            phase="P0",
            counts={},
            attempted=1,
            succeeded=1,
            strict=False,
        )

        scheduler_module._print_summary(summary)

        parsed = _parse_single_summary(capsys.readouterr().out)
        assert parsed == summary

    def test_fail_on_zero_success_flag_default_off(self) -> None:
        """--fail-on-zero-success 默认 False（strict 只能 opt-in）。"""
        args = scheduler_module._build_parser().parse_args(["--phase", "P1"])

        assert args.fail_on_zero_success is False


class TestSchedulerManifestSummary:
    """summary 作为 manifest 附加键（legacy manifest 不写 null）。"""

    def _write_manifest(self, tmp_path: Path, *, summary: dict[str, Any] | None) -> dict[str, Any]:
        tasks_path = tmp_path / "tasks.jsonl"
        tasks_path.write_text("", encoding="utf-8")
        tasks = [
            SimpleNamespace(candidate_id="cand-1", case_id="case-1", physics_condition_id="nominal")
            for _ in range(2)
        ]
        return scheduler_module._write_manifest(
            _make_scheduler_config(),
            tmp_path,
            "P0",
            tasks,
            tasks_path,
            {"failed": 0, "timeout": 0},
            run_id="run-test",
            workers=1,
            timeout_s=1.0,
            resume=False,
            limit=None,
            started_utc="2026-01-01T00:00:00+00:00",
            phase_start={},
            plan={"task_count": 2},
            summary=summary,
        )

    def test_summary_is_added_to_manifest(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """提供 summary 时 manifest 携带同一份摘要。"""
        summary = scheduler_module._build_summary(
            _make_scheduler_config(),
            run_id="run-test",
            phase="P0",
            counts={},
            attempted=2,
            succeeded=2,
            strict=False,
        )

        manifest = self._write_manifest(tmp_path, summary=summary)

        on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["schema"] == "r1d_tuning_run_manifest_v1"
        assert on_disk["summary"] == summary
        assert on_disk["candidate_ids"] == ["cand-1"]
        assert on_disk["case_ids"] == ["case-1"]
        assert on_disk["task_count"] == 2
        assert on_disk["planned_task_count"] == 2

    def test_manifest_without_summary_keeps_legacy_shape(self, tmp_path: Path) -> None:
        """未提供 summary 时不写该键（不写 null，保持 legacy 可判定）。"""
        manifest = self._write_manifest(tmp_path, summary=None)

        assert "summary" not in manifest
        on_disk = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
        assert "summary" not in on_disk
