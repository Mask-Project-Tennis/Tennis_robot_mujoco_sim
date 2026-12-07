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
from test_execution_evidence_runner import (
    _FakeExecutor,
    _FakeMPC,
    _FakePerception,
    _FakeSafety,
)

from scripts import rm65_mpc_v12 as cli
from scripts.exp import _run_r1d_tuning_episode as worker_module
from scripts.exp import run_r1d_tuning as scheduler_module
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION,
    TaskSpec,
    compute_task_id,
)
from src.ilqt.episode_runner import EpisodeRunner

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
        # B3/T9：产物入口已迁移到带目标输入快照的投影写盘函数。
        monkeypatch.setattr(
            cli,
            "write_episode_artifacts_with_projection",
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

    def test_failure_record_preserves_completed_execute_prefix(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        """真实 runner：两次 execute 完整返回、第三次抛错，失败旁路保留完成前缀。

        CLI 层用真实 ``EpisodeRunner``（内存替身组件）驱动，而不是用内存 hook
        伪证：先两次 ``execute`` 完整返回、第三次推进 fake 状态后抛
        ``RuntimeError``，断言写出的 ``execution_failure.json`` 的 objective
        证据恰含两次 completed + 一条 raised（status=failed）。
        """
        boom = RuntimeError("第三次 execute 失败")
        captured: dict[str, Any] = {}

        def _run_impl(config: Any, **kwargs: Any) -> Any:
            captured.update(kwargs)
            evidence = kwargs.get("objective_evidence")
            if evidence is not None:
                # 真实 episode 中 attempt/accepted 由 MPC/异步层写入；本用例
                # 走真实 EpisodeRunner 但无规划器，故按同一 recorder 合同预置
                # 一条带 hash 的规划证据，验证 CLI 失败旁路确实把目标实例 hash
                # 与已接受计划控制 hash 固化进 execution_failure.json。
                evidence.record_plan_attempt(
                    {
                        "plan_id": 0,
                        "request_step": 0,
                        "accepted_step": 0,
                        "generation": 0,
                        "outcome": "ok",
                        "control_origin": "solver",
                        "objective_id": "tennis_hit",
                        "formula_version": "2",
                        "far_plan_policy": "jt",
                        "solver_step_policy": "line_search",
                        "objective_report": {
                            "parameter_identity_hash": "target-hash-abc",
                            "instance_identity_hash": "instance-hash-def",
                        },
                    }
                )
                evidence.accept_plan(
                    {
                        "plan_id": 0,
                        "request_step": 0,
                        "accepted_step": 0,
                        "generation": 0,
                        "outcome": "ok",
                        "control_origin": "solver",
                        "objective_id": "tennis_hit",
                        "formula_version": "2",
                        "far_plan_policy": "jt",
                        "solver_step_policy": "line_search",
                        "accepted_prefix_len": 6,
                        "source_offset": 0,
                        "solver_control_hash": "solver-hash-abc",
                        "installed_source_hash": "installed-hash-def",
                    }
                )
            runner = EpisodeRunner(
                _FakeMPC(done_after=None),
                _FakePerception(),
                _FakeSafety(),
                _FakeExecutor(fail_on_call=3, fail_exc=boom),
                objective_evidence=kwargs.get("objective_evidence"),
            )
            return runner.run(max_steps=10, simulation_dt=0.005)

        _patch_cli_main(monkeypatch, tmp_path, run_impl=_run_impl)

        with caplog.at_level("ERROR"), pytest.raises(SystemExit) as excinfo:
            cli.main()

        # 普通异常退出合同：exit 1 且以原异常为 __cause__。
        assert excinfo.value.code == 1
        assert excinfo.value.__cause__ is boom
        # CLI 必须把同一 recorder 交给 run_v12_episode（而非事后另造空证据）。
        assert captured["objective_evidence"] is not None
        record = json.loads(
            (tmp_path / "execution_failure.json").read_text(encoding="utf-8")
        )
        objective = record["objective"]
        assert objective["schema_version"] == 1
        evidence = objective["evidence"]
        calls = evidence["execution_calls"]
        assert [call["call_id"] for call in calls] == [0, 1, 2]
        assert [call["status"] for call in calls] == [
            "completed",
            "completed",
            "failed",
        ]
        assert calls[2]["error_type"] == "RuntimeError"
        assert calls[2]["error_message"] == "第三次 execute 失败"
        assert [item["call_status"] for item in evidence["consumed"]] == [
            "called",
            "called",
            "called",
        ]
        # 执行器物理结果不可由 runner 观测：完成与抛错调用都明确记 unknown。
        assert [call["physical_outcome"] for call in calls] == [
            "unknown",
            "unknown",
            "unknown",
        ]
        # 失败旁路固化目标实例 hash 与已接受计划控制 hash（真实 episode 由
        # MPC/异步层写入 attempt/accepted；本用例用同一 recorder 合同预置）。
        assert record["target_identity_hash"] == "target-hash-abc"
        assert record["accepted_plan_hashes"] == [
            {
                "plan_id": 0,
                "solver_control_hash": "solver-hash-abc",
                "installed_source_hash": "installed-hash-def",
            }
        ]
        assert record["artifact_committed"] is False
        assert record["record_kind"] == "cli_execution_failure"
        assert record["robot_id"] == "rm65"
        assert record["failure_reason"] == "run_v12_episode"
        assert record["error"] == "RuntimeError: 第三次 execute 失败"
        assert "episode_failed=true robot=rm65" in caplog.text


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


# ══════════════════════════════════════════════════════════════════════
# S3 切片（MC-16/17/19）：未完整回合保留执行状态、prepare 早退结构化失败
# ══════════════════════════════════════════════════════════════════════
import dataclasses  # （S3 追加：构造带球初态的可执行任务替身）

_SAFETY_EVIDENCE_FIXTURE: dict[str, Any] = {
    "schema": "episode_safety_evidence_v1",
    "applicability": "applicable",
    "safety_stop_count": 1,
    "emergency_stop_count": 0,
    "initial_forbidden_contact": False,
    "observed_forbidden_contact_steps": 1,
    "sampling_complete": True,
    "observation_error": None,
    "incomplete_reasons": [],
}


def _early_stop_metrics(
    outcome: str,
    *,
    safety_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 prepare 早退回合的 metrics（零物理步、主阶段被取消/超时跳过）。"""
    timed_out = outcome == "timed_out"
    metrics: dict[str, Any] = {
        "total_steps": 0,
        "safe_steps": 0,
        "n_mpc_steps": 0,
        "post_hit_steps": 0,
        "timed_out": timed_out,
        "cancelled": outcome == "cancelled",
        "status": "error",
        "execution_outcome": outcome,
        "execution_stop_reason": "wall_timeout" if timed_out else "cancelled",
        "failure_reason": "wall_timeout" if timed_out else "cancelled",
        "stop_reason": "timeout" if timed_out else "cancelled",
        "post_hit_skipped_reason": "timeout" if timed_out else "cancelled",
        "evaluation_skipped_reason": "wall_timeout" if timed_out else "cancelled",
    }
    if safety_evidence is not None:
        # 注入执行状态后：安全事实优先，execution_outcome 提升为 failed，
        # 但 timed_out 事实与 post_hit_skipped_reason=timeout 必须同时保留。
        metrics["execution_outcome"] = "failed"
        metrics["execution_stop_reason"] = "observed_forbidden_contact"
        metrics["failure_reason"] = "observed_forbidden_contact"
        metrics["safety_evidence"] = dict(safety_evidence)
        metrics["safety_stop_count"] = 1
        metrics["emergency_stop_count"] = 0
    return metrics


def _partial_timeout_metrics() -> dict[str, Any]:
    """构造已跑部分物理步后软超时的 metrics（合法部分轨迹，沿既有 timeout）。"""
    return {
        "timed_out": True,
        "total_steps": 7,
        "safe_steps": 4,
        "execution_outcome": "failed",
        "status": "error",
        "execution_stop_reason": "observed_forbidden_contact",
        "failure_reason": "observed_forbidden_contact",
        "safety_evidence": dict(_SAFETY_EVIDENCE_FIXTURE),
        "safety_stop_count": 1,
        "emergency_stop_count": 0,
        "evaluation_skipped_reason": "wall_timeout",
    }


def _run_worker_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    result: Any,
) -> tuple[int, Path]:
    """以真实 worker ``main`` 跑一次受控假回合，返回退出码与 attempt 目录。"""
    task = dataclasses.replace(
        _make_task(),
        ball_initial_state={"p0": [0.0, 0.0, 0.0], "v0": [0.0, -5.0, 0.0]},
    )
    attempt_dir = tmp_path / "attempt-0001"
    attempt_dir.mkdir()
    prepared: dict[str, Any] = {
        "protocol": SimpleNamespace(),
        "validation_source": "unit-test",
        "input_validation_sha256": "0" * 64,
        "config": SimpleNamespace(output_dir=str(attempt_dir)),
        "physics_override": None,
    }
    monkeypatch.setattr(worker_module, "load_task", lambda *a, **k: task)
    monkeypatch.setattr(worker_module, "assert_task_executable", lambda task: None)
    monkeypatch.setattr(worker_module, "_validate_and_prepare", lambda *a, **k: prepared)
    monkeypatch.setattr(worker_module, "run_v12_episode", lambda *a, **k: result)
    returncode = worker_module.main(
        [
            "--tasks",
            str(tmp_path / "tasks.json"),
            "--task-id",
            task.task_id,
            "--attempt-dir",
            str(attempt_dir),
        ]
    )
    return returncode, attempt_dir


class TestWorkerTimeoutDiagnostics:
    """MC-16/17：软超时 completion 不得丢失执行/安全事实。"""

    def test_timeout_completion_preserves_execution_state(self, tmp_path: Path) -> None:
        """partial 软超时：status 仍 timeout，但安全原因与证据全部保留。"""
        attempt_dir = tmp_path / "attempt-0001"
        attempt_dir.mkdir()

        worker_module._write_timeout_completion(
            task=_make_task(),
            attempt_dir=attempt_dir,
            result=SimpleNamespace(metrics=_partial_timeout_metrics()),
            started_utc="2026-01-01T00:00:00+00:00",
            started_perf=time.perf_counter(),
        )

        payload = _read_completion(attempt_dir)
        # 调度层 timeout 分类必须保持：status 仍为 "timeout"。
        assert payload["status"] == "timeout"
        # 禁止接触 + 超时同现时不能只剩 timeout 诊断。
        assert payload["failure_reason"] == "observed_forbidden_contact"
        metrics = payload["metrics"]
        assert metrics["timed_out"] is True
        assert metrics["execution_outcome"] == "failed"
        assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
        assert metrics["safety_stop_count"] == 1
        assert metrics["emergency_stop_count"] == 0
        assert metrics["evaluation_skipped_reason"] == "wall_timeout"
        assert metrics["safety_evidence"]["applicability"] == "applicable"
        # 不提交任何完整产物。
        assert payload["artifacts"] == {}
        assert not (attempt_dir / "trajectory.npz").exists()
        assert not (attempt_dir / "v12_episode").exists()

    def test_partial_timeout_main_keeps_timeout_exit_zero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """已有部分物理步的软超时：main 仍返回 0（调度层 timeout 分类兼容）。"""
        result = SimpleNamespace(
            metrics=_partial_timeout_metrics(),
            evaluation=None,
        )

        returncode, attempt_dir = _run_worker_main(
            monkeypatch, tmp_path, result=result
        )

        assert returncode == 0
        payload = _read_completion(attempt_dir)
        assert payload["status"] == "timeout"
        assert payload["failure_reason"] == "observed_forbidden_contact"
        assert payload["metrics"]["execution_stop_reason"] == "observed_forbidden_contact"
        assert payload["artifacts"] == {}


class TestWorkerPrepareEarlyStop:
    """MC-19：prepare 取消/超时且未形成合法轨迹 → 结构化失败 + 非零退出。"""

    def test_cancelled_prepare_early_stop_returns_nonzero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """取消早退：status=failed、保留取消事实、无任何完整产物、退出码 1。"""
        result = SimpleNamespace(metrics=_early_stop_metrics("cancelled"))

        returncode, attempt_dir = _run_worker_main(
            monkeypatch, tmp_path, result=result
        )

        assert returncode == 1
        payload = _read_completion(attempt_dir)
        assert payload["status"] == "failed"
        assert payload["failure_reason"] == "cancelled"
        assert payload["metrics"]["execution_outcome"] == "cancelled"
        assert payload["metrics"]["execution_stop_reason"] == "cancelled"
        assert payload["metrics"]["cancelled"] is True
        assert payload["metrics"]["safe_complete_success"] is False
        assert payload["execution_metadata"]["v2_artifacts"] == {
            "written": False,
            "reason": "prepare_early_stop",
        }
        assert payload["execution_metadata"]["error_kind"] == "execution_error"
        assert payload["execution_metadata"]["error_stage"] == "prepare_early_stop"
        assert payload["artifacts"] == {}
        for name in (
            "trajectory.npz",
            "v12_episode",
            "evaluation.json",
            "physics_snapshot.json",
            "evidence.json",
        ):
            assert not (attempt_dir / name).exists(), f"早退不得写 {name}"

    def test_timeout_with_forbidden_contact_keeps_safety_and_timeout(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """禁止接触 × prepare 超时：超时分类独立成立，安全原因与证据不丢。"""
        result = SimpleNamespace(
            metrics=_early_stop_metrics(
                "timed_out", safety_evidence=_SAFETY_EVIDENCE_FIXTURE
            )
        )

        returncode, attempt_dir = _run_worker_main(
            monkeypatch, tmp_path, result=result
        )

        assert returncode == 1
        payload = _read_completion(attempt_dir)
        # 超时事实独立于 execution_outcome：安全失败（execution_outcome=failed）
        # 不能把 completion.status 拖成 failed，否则调度层会把超时误判成 error。
        assert payload["status"] == "timeout"
        assert payload["failure_reason"] == "observed_forbidden_contact"
        metrics = payload["metrics"]
        assert metrics["timed_out"] is True
        assert metrics["execution_outcome"] == "failed"
        assert metrics["execution_stop_reason"] == "observed_forbidden_contact"
        assert metrics["evaluation_skipped_reason"] == "wall_timeout"
        assert metrics["safety_stop_count"] == 1
        assert metrics["safety_evidence"]["safety_stop_count"] == 1
        assert metrics["safe_complete_success"] is False
        assert payload["execution_metadata"]["v2_artifacts"] == {
            "written": False,
            "reason": "prepare_early_stop",
        }
        assert payload["execution_metadata"]["error_kind"] == "execution_error"
        assert payload["execution_metadata"]["error_stage"] == "prepare_early_stop"
        assert payload["artifacts"] == {}

    def test_plain_timeout_prepare_early_stop_returns_nonzero(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """无安全事实的 prepare 超时：status=timeout 保留超时事实但退出码 1。"""
        result = SimpleNamespace(metrics=_early_stop_metrics("timed_out"))

        returncode, attempt_dir = _run_worker_main(
            monkeypatch, tmp_path, result=result
        )

        assert returncode == 1
        payload = _read_completion(attempt_dir)
        assert payload["status"] == "timeout"
        assert payload["failure_reason"] == "wall_timeout"
        assert payload["metrics"]["timed_out"] is True
        assert payload["metrics"]["execution_outcome"] == "timed_out"
        assert payload["metrics"]["execution_stop_reason"] == "wall_timeout"
        assert payload["metrics"]["evaluation_skipped_reason"] == "wall_timeout"
        assert payload["execution_metadata"]["v2_artifacts"] == {
            "written": False,
            "reason": "prepare_early_stop",
        }
        assert payload["artifacts"] == {}
        assert not (attempt_dir / "trajectory.npz").exists()
        assert not (attempt_dir / "v12_episode").exists()


def test_batch_parser_missing_result_line_is_error_not_miss() -> None:
    """MC-19：早退失败不打印占位结果行 → batch parser 记 no_result，不当 miss。"""
    from scripts.exp import batch_runner

    fields = batch_runner.parse_result_line(
        "prepare 早退未形成合法轨迹 task=t1 outcome=timed_out\n"
    )

    assert fields == {"error": "no_result"}
    assert "hit_type" not in fields
    assert "hit" not in fields


# ──────────────────────────────────────────────────────────────────────
# R1-E6/E7 CLI 边界：次级证据异常不覆盖原异常、prepare 失败落 attempt
# ──────────────────────────────────────────────────────────────────────
class _SecondaryFailEvidence:
    """包装真实记录器：``fail_execute`` 抛次级异常（E6 CLI 反例）。"""

    def __init__(self, inner: Any, exc: BaseException) -> None:
        self.inner = inner
        self._exc = exc

    def begin_execute(self, record: dict[str, object]) -> int:
        return self.inner.begin_execute(record)

    def complete_execute(self, call_id: int) -> None:
        self.inner.complete_execute(call_id)

    def fail_execute(self, call_id: int, error_type: str, error_message: str) -> None:
        raise self._exc

    def record_consumed(self, record: dict[str, object]) -> None:
        self.inner.record_consumed(record)


def _patch_cli_main_real_run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    config: Any,
) -> None:
    """把 cli.main 的解析/配置替换掉，但保留真实 ``run_v12_episode``。"""
    args = _cli_args(tmp_path)
    fake_parser = SimpleNamespace(parse_args=lambda argv: args)
    fake_parser.error = lambda message: (_ for _ in ()).throw(
        AssertionError(f"不应触发 parser.error：{message}")
    )
    monkeypatch.setattr(sys, "argv", ["rm65_mpc_v12.py"])
    monkeypatch.setattr(cli, "_build_parser", lambda: fake_parser)
    monkeypatch.setattr(cli, "_parse_task_overrides", lambda raw: {})
    monkeypatch.setattr(cli, "_dispatch_robot_selection", lambda parser, args_, argv: None)
    monkeypatch.setattr(cli, "_config_or_error", lambda parser, args_, argv: config)
    monkeypatch.setattr(cli, "_runtime_explicit_options", lambda parser, args_, argv: {})
    monkeypatch.setattr(cli, "_print_rm65_summary", lambda result: None)
    monkeypatch.setattr(cli, "_plot_rm65_episode", lambda config_, result: None)


def _rm65_config_with_missing_reference(tmp_path: Path) -> tuple[Any, Path]:
    """真实 RM65 配置：输出目录指向 tmp_path、目标引用不存在的文件。"""
    import argparse
    import dataclasses

    from src.ilqt.objectives.types import ObjectiveSpec
    from src.sim.configuration import resolve_v12_config

    missing = tmp_path / "missing_joint_reference.yaml"
    config = resolve_v12_config(argparse.Namespace(seed=42))
    config = dataclasses.replace(
        config,
        output_dir=str(tmp_path),
        objective_spec=ObjectiveSpec(
            id="tennis_joint_reference",
            params={"reference_path": str(missing)},
            spec_version=1,
        ),
    )
    return config, missing


def test_secondary_evidence_interrupt_keeps_original_cause(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """证据层 fail_execute 抛 KeyboardInterrupt：CLI 仍以原异常为 cause 退出 1。"""
    boom = RuntimeError("original execute")
    secondary = KeyboardInterrupt("secondary recorder")

    def _run_impl(config: Any, **kwargs: Any) -> Any:
        recorder = kwargs.get("objective_evidence")
        evidence = _SecondaryFailEvidence(recorder, secondary)
        executor = _FakeExecutor(fail_on_call=1, fail_exc=boom)
        runner = EpisodeRunner(
            _FakeMPC(done_after=None),
            _FakePerception(),
            _FakeSafety(),
            executor,
            objective_evidence=evidence,
        )
        return runner.run(max_steps=10, simulation_dt=0.005)

    _patch_cli_main(monkeypatch, tmp_path, run_impl=_run_impl)

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 1
    assert excinfo.value.__cause__ is boom
    record = json.loads(
        (tmp_path / "execution_failure.json").read_text(encoding="utf-8")
    )
    assert record["failure_reason"] == "run_v12_episode"
    assert record["error"] == "RuntimeError: original execute"
    assert record["error_type"] == "RuntimeError"
    assert record["artifact_committed"] is False


class _SnapshotInterruptEvidence:
    """证据记录器：``snapshot()`` 抛 KeyboardInterrupt（E6 CLI 反例）。

    该场景模拟失败旁路读取证据快照时被次级 Ctrl-C 打断：CLI 必须吞掉次级
    异常并保持原始运行期异常为 ``SystemExit.__cause__``。
    """

    def snapshot(self) -> dict[str, object]:
        raise KeyboardInterrupt("secondary snapshot")


def test_secondary_snapshot_interrupt_keeps_original_cause(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """失败旁路读取证据快照抛 KeyboardInterrupt：CLI 仍以原异常退出 1。"""
    boom = RuntimeError("original run failure")

    def _run_impl(config: Any, **kwargs: Any) -> Any:
        raise boom

    _patch_cli_main(monkeypatch, tmp_path, run_impl=_run_impl)
    monkeypatch.setattr(
        cli, "_new_objective_evidence", lambda: _SnapshotInterruptEvidence()
    )

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 1
    assert excinfo.value.__cause__ is boom
    record = json.loads(
        (tmp_path / "execution_failure.json").read_text(encoding="utf-8")
    )
    assert record["error_type"] == "RuntimeError"
    assert "objective" not in record


def test_prepare_failure_exit_one_and_objective_attempt_persisted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """真实缺 reference：CLI exit 1 且失败记录携带 failed prepare attempt。"""
    config, missing = _rm65_config_with_missing_reference(tmp_path)
    _patch_cli_main_real_run(monkeypatch, tmp_path, config=config)

    with pytest.raises(SystemExit) as excinfo:
        cli.main()

    assert excinfo.value.code == 1
    assert isinstance(excinfo.value.__cause__, FileNotFoundError)
    assert excinfo.value.__cause__.filename == str(missing)
    record = json.loads(
        (tmp_path / "execution_failure.json").read_text(encoding="utf-8")
    )
    assert record["outcome"] == "failed"
    assert record["failure_reason"] == "run_v12_episode"
    assert record["error_type"] == "FileNotFoundError"
    assert missing.name in record["error_message"]
    evidence = record["objective"]["evidence"]
    attempts = evidence["plan_attempts"]
    assert len(attempts) == 1
    attempt = attempts[0]
    assert attempt["status"] == "failed"
    assert attempt["outcome"] == "error"
    assert attempt["stage"] == "prepare"
    assert attempt["error_type"] == "FileNotFoundError"
    assert attempt["objective_id"] == "tennis_joint_reference"
    assert record["accepted_plan_hashes"] == []
    assert record["target_identity_hash"] is None
