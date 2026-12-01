"""R1-04 回归：CLI 入口消费结构化终止状态并以非零码退出。

覆盖三条真实入口路径（不是只测 helper）：

1. RM65 ``main()``：``result.metrics["execution_outcome"]`` 为
   failed/cancelled/timed_out（或兼容回退 ``timed_out``/``status=="error"``）
   时，产物照常写出，但随后 ``SystemExit(1)``；completed 未命中仍正常返回；
2. R1D overlay 分派：``_dispatch_robot_selection`` 在产物写出后返回 1；
3. R1D legacy 固定任务分派：旧 payload 的 ``episode.failure_reason`` 安全类
   原因返回 1；正常未命中 / ``ball_unreachable`` 仍返回 0。

测试全部 monkeypatch 掉真实仿真与产物写入，只验证 CLI 控制流与退出语义；
产物内容的真实 writer 路径由 ``tests/test_results_status_propagation.py`` 覆盖。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts import rm65_mpc_v12 as cli


def _cli_args(tmp_path: Path) -> SimpleNamespace:
    """构造 ``main()`` 需要的 argparse 结果（与既有 CLI 测试同源）。"""

    return SimpleNamespace(
        log_level="INFO",
        task_overrides=None,
        sim_limits=False,
        dump_step_timing=False,
        dump_trajectory=None,
        dump_step_latencies=False,
    )


def _fake_parser(args: SimpleNamespace) -> Any:
    """返回不真正解析参数的 parser 替身，``error`` 直接断言失败。"""

    def _error(message: str) -> None:
        raise AssertionError(f"parser.error 不应被调用: {message}")

    return SimpleNamespace(parse_args=lambda argv: args, error=_error)


def _patch_rm65_main(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    result: Any,
) -> list[Any]:
    """把 ``main()`` 的仿真/产物/打印依赖替换为可观测替身。

    Returns:
        记录产物写入调用的列表（断言“先写产物、再非零退出”）。
    """

    args = _cli_args(tmp_path)
    written: list[Any] = []
    monkeypatch.setattr(sys, "argv", ["rm65_mpc_v12.py"])
    monkeypatch.setattr(cli, "_build_parser", lambda: _fake_parser(args))
    monkeypatch.setattr(cli, "_parse_task_overrides", lambda raw: {})
    monkeypatch.setattr(cli, "_dispatch_robot_selection", lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "_config_or_error",
        lambda *a, **k: SimpleNamespace(
            robot_id="rm65", output_dir=str(tmp_path), dt=0.005, viewer=False
        ),
    )
    monkeypatch.setattr(cli, "_runtime_explicit_options", lambda *a, **k: {})
    monkeypatch.setattr(cli, "run_v12_episode", lambda *a, **k: result)
    monkeypatch.setattr(cli, "_print_rm65_summary", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_plot_rm65_episode", lambda *a, **k: None)
    monkeypatch.setattr(
        cli,
        "_write_rm65_episode_artifacts_with_failure_exit",
        lambda payload: written.append(payload),
    )
    return written


def _rm65_result(tmp_path: Path, metrics: dict[str, Any]) -> Any:
    """最小回合结果替身：main 只读 metrics 与 config，其余由替身消费。"""

    return SimpleNamespace(
        metrics=metrics,
        U=[],
        config=SimpleNamespace(output_dir=str(tmp_path)),
    )


@pytest.mark.parametrize(
    "metrics",
    [
        {"execution_outcome": "failed", "status": "error", "unreachable": False},
        {"execution_outcome": "cancelled", "status": "error", "unreachable": False},
        {"execution_outcome": "timed_out", "status": "error", "unreachable": False},
        # 兼容旧结果层：只有 timed_out 事实键时也要非零退出。
        {"timed_out": True, "unreachable": False},
        # 兼容旧结果层：只有 status=="error" 时也要非零退出。
        {"status": "error", "unreachable": False},
    ],
)
def test_rm65_main_exits_nonzero_after_writing_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    metrics: dict[str, Any],
) -> None:
    """终端失败状态：仍写产物，但 main 以 SystemExit(1) 结束。"""
    result = _rm65_result(tmp_path, metrics)
    written = _patch_rm65_main(monkeypatch, tmp_path, result=result)

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    # 合法部分轨迹的产物必须先写出，再以非零码退出。
    assert written == [result]


def test_rm65_main_completed_miss_returns_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """正常 completed 未命中不进失败分支：main 正常返回（exit 0 语义）。"""
    result = _rm65_result(
        tmp_path,
        {
            "execution_outcome": "completed",
            "status": "ok",
            "execution_stop_reason": None,
            "unreachable": False,
        },
    )
    written = _patch_rm65_main(monkeypatch, tmp_path, result=result)

    cli.main()  # 不抛 SystemExit 即成功

    assert written == [result]


def _overlay_args(tmp_path: Path) -> Any:
    """R1D overlay 分派所需的最小 args（走真实 parser 的默认值）。"""

    parser = cli._build_parser()
    return parser.parse_args(
        ["--robot-config", str(tmp_path / "r1d.yaml")]
    )


def _patch_overlay_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    result: Any,
    payload: dict[str, Any] | None = None,
) -> list[Path]:
    """替换 overlay 分支的配置解析/仿真/产物写入/打印。"""

    written: list[Path] = []
    monkeypatch.setattr(
        cli,
        "load_robot_profile",
        lambda path: SimpleNamespace(robot_id="unitree_r1d"),
    )
    monkeypatch.setattr(
        cli,
        "_config_or_error",
        lambda *a, **k: SimpleNamespace(output_dir=str(tmp_path)),
    )
    monkeypatch.setattr(cli, "_runtime_explicit_options", lambda *a, **k: {})
    monkeypatch.setattr(cli, "run_v12_episode", lambda *a, **k: result)
    monkeypatch.setattr(
        cli,
        "write_v12_r1d_artifacts",
        lambda res, out: (written.append(out) or (payload or {})),
    )
    monkeypatch.setattr(cli, "_print_r1d_result", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_view_r1d_overlay", lambda *a, **k: None)
    return written


def test_r1d_overlay_failed_returns_one_after_artifact_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1D overlay failed：产物写出后分派返回 1。"""
    result = SimpleNamespace(
        metrics={"execution_outcome": "failed", "status": "error"}
    )
    written = _patch_overlay_dispatch(monkeypatch, tmp_path, result=result)
    parser = cli._build_parser()
    args = _overlay_args(tmp_path)

    code = cli._dispatch_robot_selection(parser, args, [])

    assert code == 1
    assert written == [Path(tmp_path)]


def test_r1d_overlay_completed_returns_zero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1D overlay completed：分派返回 0。"""
    result = SimpleNamespace(
        metrics={"execution_outcome": "completed", "status": "ok"}
    )
    written = _patch_overlay_dispatch(monkeypatch, tmp_path, result=result)
    parser = cli._build_parser()
    args = _overlay_args(tmp_path)

    code = cli._dispatch_robot_selection(parser, args, [])

    assert code == 0
    assert written == [Path(tmp_path)]


def _legacy_args(tmp_path: Path) -> Any:
    """R1D legacy 固定任务模式 args：runtime/task 文件需要真实存在。"""

    runtime_path = tmp_path / "runtime.yaml"
    task_path = tmp_path / "task.yaml"
    runtime_path.write_text("{}", encoding="utf-8")
    task_path.write_text("{}", encoding="utf-8")
    parser = cli._build_parser()
    return parser.parse_args(
        [
            "--robot-config",
            str(tmp_path / "r1d.yaml"),
            "--runtime-config",
            str(runtime_path),
            "--sim-task-config",
            str(task_path),
        ]
    )


def _patch_legacy_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    payload: dict[str, Any],
) -> None:
    """替换 legacy 分支的 profile 加载/旧 runner/打印。"""

    monkeypatch.setattr(
        cli,
        "load_robot_profile",
        lambda path: SimpleNamespace(robot_id="unitree_r1d"),
    )
    monkeypatch.setattr(cli, "run_r1d_episode", lambda *a, **k: payload)
    monkeypatch.setattr(cli, "_print_r1d_result", lambda *a, **k: None)


@pytest.mark.parametrize(
    ("failure_reason", "expected_code"),
    [
        ("safety_filter_stop", 1),
        ("observed_forbidden_contact", 1),
        ("planner_error", 1),
        ("some_unexpected_runtime_error", 1),
        ("timed_out", 1),
        ("cancelled", 1),
        # 正常未命中：failure_reason=None，保持成功退出。
        (None, 0),
        # 不可达/未执行不算终端失败（与 R2 裁定一致）。
        ("ball_unreachable", 0),
    ],
)
def test_r1d_legacy_payload_terminal_mapping(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    failure_reason: str | None,
    expected_code: int,
) -> None:
    """旧 runner payload 的 failure_reason → 退出码映射。"""
    payload = {
        "side": "right",
        "hit": {"type": "miss", "step": -1},
        "episode": {
            "total_steps": 10,
            "safe_steps": 10,
            "failure_reason": failure_reason,
        },
    }
    _patch_legacy_dispatch(monkeypatch, tmp_path, payload=payload)
    parser = cli._build_parser()
    args = _legacy_args(tmp_path)

    code = cli._dispatch_robot_selection(parser, args, [])

    assert code == expected_code


def test_r1d_legacy_structured_keys_take_priority(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """旧 payload 若已携带结构化状态键，优先按它判定终端失败。"""
    payload = {
        "side": "right",
        "hit": {"type": "miss", "step": -1},
        "episode": {"total_steps": 1, "safe_steps": 0, "failure_reason": None},
        "execution_outcome": "timed_out",
    }
    _patch_legacy_dispatch(monkeypatch, tmp_path, payload=payload)
    parser = cli._build_parser()
    args = _legacy_args(tmp_path)

    code = cli._dispatch_robot_selection(parser, args, [])

    assert code == 1


# ══════════════════════════════════════════════════════════════════════
# R2-05：CLI 真实中断（KeyboardInterrupt）也必须留下 cancelled attempt 记录
# ══════════════════════════════════════════════════════════════════════


def _raise_keyboard_interrupt(message: str) -> Any:
    """构造实际抛出 ``KeyboardInterrupt`` 的替身函数。"""

    def _interrupt(*args: Any, **kwargs: Any) -> Any:
        raise KeyboardInterrupt(message)

    return _interrupt


def _read_attempt_record(output_dir: Path) -> dict[str, Any]:
    """读取并解析 CLI 中断时尽力写出的 ``execution_failure.json``。"""
    path = output_dir / "execution_failure.json"
    assert path.is_file(), f"缺少中断失败记录：{path}"
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_cancelled_attempt(
    record: dict[str, Any],
    *,
    robot_id: str,
    stage: str,
) -> None:
    """断言中断记录保留 cancelled 语义且明确声明没有完整产物。"""
    assert record["outcome"] == "cancelled"
    assert record["record_kind"] == "cli_execution_failure"
    assert record["robot_id"] == robot_id
    assert record["stage"] == stage
    assert record["error_type"] == "KeyboardInterrupt"
    assert record["artifacts_available"] is False
    assert record["artifact_committed"] is False


def test_rm65_main_records_cancelled_attempt_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """RM65 main：真实中断写 cancelled 记录、不写完整产物、原样重抛。"""
    result = _rm65_result(
        tmp_path,
        {"execution_outcome": "completed", "status": "ok"},
    )
    written = _patch_rm65_main(monkeypatch, tmp_path, result=result)
    monkeypatch.setattr(
        cli,
        "run_v12_episode",
        _raise_keyboard_interrupt("injected rm65 interrupt"),
    )

    with pytest.raises(KeyboardInterrupt):
        cli.main()

    record = _read_attempt_record(tmp_path)
    _assert_cancelled_attempt(
        record, robot_id="rm65", stage="run_v12_episode"
    )
    # 中断不产生完整 v2 产物，也不走成功写盘/退出码路径。
    assert written == []
    assert not (tmp_path / "v12_episode.json").exists()


def test_rm65_main_interrupt_record_write_failure_still_reraises(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """RM65 main：旁路记录写盘失败只记日志，KeyboardInterrupt 仍原样抛出。"""
    blocker = tmp_path / "output_file"
    blocker.write_text("不是目录", encoding="utf-8")
    result = _rm65_result(
        tmp_path,
        {"execution_outcome": "completed", "status": "ok"},
    )
    _patch_rm65_main(monkeypatch, tmp_path, result=result)
    monkeypatch.setattr(
        cli,
        "_config_or_error",
        lambda *a, **k: SimpleNamespace(
            robot_id="rm65", output_dir=str(blocker), dt=0.005, viewer=False
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_v12_episode",
        _raise_keyboard_interrupt("injected rm65 interrupt"),
    )

    with pytest.raises(KeyboardInterrupt):
        cli.main()

    # 写盘失败不改写输出路径/不吞原异常：普通文件保持原样。
    assert blocker.is_file()
    assert blocker.read_text(encoding="utf-8") == "不是目录"


def test_rm65_main_keyboard_interrupt_preserves_identity_and_evidence(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """RM65 main：中断对象原样传播，且取消记录携带 objective 证据快照。

    中断发生在任何执行调用之前，因此快照中的 ``execution_calls`` 与
    ``consumed`` 均为空；本用例只验证 CLI 确实把同一 recorder 的快照交给
    失败旁路（B3/T8 接线），不伪造执行事实。
    """
    interrupt = KeyboardInterrupt("injected rm65 interrupt identity")
    result = _rm65_result(
        tmp_path,
        {"execution_outcome": "completed", "status": "ok"},
    )
    _patch_rm65_main(monkeypatch, tmp_path, result=result)

    def _interrupt(*args: Any, **kwargs: Any) -> Any:
        raise interrupt

    monkeypatch.setattr(cli, "run_v12_episode", _interrupt)

    with pytest.raises(KeyboardInterrupt) as excinfo:
        cli.main()

    # 不包成 SystemExit、不换新异常：中断对象身份保持不变。
    assert excinfo.value is interrupt
    record = _read_attempt_record(tmp_path)
    _assert_cancelled_attempt(record, robot_id="rm65", stage="run_v12_episode")
    objective = record["objective"]
    assert objective["schema_version"] == 1
    evidence = objective["evidence"]
    assert evidence["execution_calls"] == []
    assert evidence["consumed"] == []
    # TODO(B3/T8 lead 集成)：physical_outcome=unknown 与目标/接受计划 hash 由
    # report 层补齐后在此追加断言；当前先按已落地的 recorder 快照字段断言。


def test_r1d_overlay_records_cancelled_attempt_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1D overlay：真实中断写 cancelled 记录、不写完整产物、原样重抛。"""
    written = _patch_overlay_dispatch(
        monkeypatch,
        tmp_path,
        result=SimpleNamespace(metrics={}),
    )
    monkeypatch.setattr(
        cli,
        "run_v12_episode",
        _raise_keyboard_interrupt("injected overlay interrupt"),
    )
    parser = cli._build_parser()
    args = _overlay_args(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        cli._dispatch_robot_selection(parser, args, [])

    record = _read_attempt_record(tmp_path)
    _assert_cancelled_attempt(
        record, robot_id="unitree_r1d", stage="run_v12_episode"
    )
    # 中断不写 overlay 产物、不伪造轨迹输入。
    assert written == []
    assert not (tmp_path / "v12_episode.json").exists()


def test_r1d_legacy_records_cancelled_attempt_on_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """R1D legacy fixed：真实中断写 cancelled 记录、不伪造产物、原样重抛。"""
    _patch_legacy_dispatch(monkeypatch, tmp_path, payload={})
    monkeypatch.setattr(
        cli,
        "run_r1d_episode",
        _raise_keyboard_interrupt("injected legacy interrupt"),
    )
    parser = cli._build_parser()
    args = _legacy_args(tmp_path)
    # 显式指定输出目录，让真实 ``_derive_r1d_output_dir`` 落到 tmp_path。
    args.output = str(tmp_path)

    with pytest.raises(KeyboardInterrupt):
        cli._dispatch_robot_selection(parser, args, [])

    record = _read_attempt_record(tmp_path)
    _assert_cancelled_attempt(
        record, robot_id="unitree_r1d", stage="run_r1d_episode"
    )
    assert not (tmp_path / "v12_episode.json").exists()


if __name__ == "__main__":  # pragma: no cover - 便于本地直接运行
    raise SystemExit(pytest.main([__file__]))


# ══════════════════════════════════════════════════════════════════════
# S3 切片 MC-19：prepare 取消/超时且未形成合法轨迹 → 结构化失败 + 非零退出
# ══════════════════════════════════════════════════════════════════════
def _prepare_early_stop_metrics(
    outcome: str,
    *,
    safety_evidence: dict[str, Any] | None = None,
    unreachable: bool = False,
) -> dict[str, Any]:
    """构造「零物理步 + 主阶段被取消/超时跳过」的 prepare 早退 metrics。"""
    timed_out = outcome == "timed_out"
    metrics: dict[str, Any] = {
        "execution_outcome": outcome,
        "status": "error",
        "execution_stop_reason": "wall_timeout" if timed_out else "cancelled",
        "failure_reason": "wall_timeout" if timed_out else "cancelled",
        "post_hit_skipped_reason": "timeout" if timed_out else "cancelled",
        "stop_reason": "timeout" if timed_out else "cancelled",
        "total_steps": 0,
        "safe_steps": 0,
        "timed_out": timed_out,
        "cancelled": outcome == "cancelled",
        "evaluation_skipped_reason": "wall_timeout" if timed_out else "cancelled",
        "unreachable": unreachable,
    }
    if safety_evidence is not None:
        metrics["execution_outcome"] = "failed"
        metrics["execution_stop_reason"] = "observed_forbidden_contact"
        metrics["failure_reason"] = "observed_forbidden_contact"
        metrics["safety_evidence"] = dict(safety_evidence)
        metrics["safety_stop_count"] = 1
        metrics["emergency_stop_count"] = 0
    return metrics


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


@pytest.mark.parametrize("outcome", ["cancelled", "timed_out"])
def test_rm65_prepare_early_stop_skips_v2_writer_and_result_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    outcome: str,
) -> None:
    """RM65：早退不退化为 v2 产物/占位结果行，只写结构化 attempt 失败记录。"""
    result = _rm65_result(tmp_path, _prepare_early_stop_metrics(outcome))
    written = _patch_rm65_main(monkeypatch, tmp_path, result=result)
    printed: list[str] = []
    monkeypatch.setattr(
        cli, "_print_rm65_summary", lambda *a, **k: printed.append("__RESULT__")
    )

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    assert written == [], "早退不得调用完整 v2 writer"
    assert printed == [], "早退不得打印占位 __RESULT__ 行"
    record = _read_attempt_record(tmp_path)
    assert record["record_kind"] == "cli_prepare_early_stop"
    assert record["robot_id"] == "rm65"
    assert record["stage"] == "prepare_early_stop"
    assert record["outcome"] == outcome
    assert record["artifacts_available"] is False
    assert record["artifact_committed"] is False
    assert record["execution_outcome"] == outcome
    assert record["execution_stop_reason"] == (
        "wall_timeout" if outcome == "timed_out" else "cancelled"
    )
    # C1-01：独立协作终止事实必须随 CLI 失败记录落盘（存在才写、False 也保留）。
    assert record["timed_out"] is (outcome == "timed_out")
    assert record["cancelled"] is (outcome == "cancelled")
    assert not (tmp_path / "v12_episode.json").exists()


def test_rm65_prepare_early_stop_with_unreachable_still_skips_v2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """早退 + 球不可达：仍按早退结构化失败处理，不得当成合法不可达 exit 0。"""
    result = _rm65_result(
        tmp_path,
        _prepare_early_stop_metrics("timed_out", unreachable=True),
    )
    written = _patch_rm65_main(monkeypatch, tmp_path, result=result)

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    assert written == []
    assert _read_attempt_record(tmp_path)["record_kind"] == "cli_prepare_early_stop"


def test_rm65_prepare_early_stop_keeps_forbidden_contact_over_timeout(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """禁止接触 × prepare 超时：结构化记录保留安全原因、超时事实与证据。"""
    result = _rm65_result(
        tmp_path,
        _prepare_early_stop_metrics(
            "timed_out", safety_evidence=_SAFETY_EVIDENCE_FIXTURE
        ),
    )
    written = _patch_rm65_main(monkeypatch, tmp_path, result=result)

    with pytest.raises(SystemExit) as exc_info:
        cli.main()

    assert exc_info.value.code == 1
    assert written == []
    record = _read_attempt_record(tmp_path)
    assert record["outcome"] == "failed"
    assert record["failure_reason"] == "observed_forbidden_contact"
    assert record["execution_stop_reason"] == "observed_forbidden_contact"
    assert record["safety_stop_count"] == 1
    assert record["safety_evidence"]["applicability"] == "applicable"
    # C1-01：安全原因优先时，独立超时事实仍必须保留在磁盘失败记录中。
    assert record["timed_out"] is True
    assert record["cancelled"] is False


def test_rm65_legal_unreachable_keeps_writing_artifacts_and_exit_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """合法不可达（已完成回合）：保留既有行为——写产物并正常返回。"""
    result = _rm65_result(
        tmp_path,
        {
            "execution_outcome": "completed",
            "status": "ok",
            "unreachable": True,
            "total_steps": 0,
            "safe_steps": 0,
            "failure_reason": "ball_unreachable",
            "post_hit_skipped_reason": "ball_unreachable",
            "serve": {"p0": [1.0, 2.0, 3.0], "v0": [0.0, -5.0, 0.0]},
        },
    )
    written = _patch_rm65_main(monkeypatch, tmp_path, result=result)

    cli.main()  # 不抛 SystemExit 即保持成功退出

    assert written == [result]


@pytest.mark.parametrize("outcome", ["cancelled", "timed_out"])
def test_r1d_overlay_prepare_early_stop_skips_v2_and_result_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    outcome: str,
) -> None:
    """R1D overlay：早退不写 overlay v2 产物、不打印 __R1D_RESULT__，返回 1。"""
    result = SimpleNamespace(
        metrics=_prepare_early_stop_metrics(outcome),
        U=[],
        config=SimpleNamespace(output_dir=str(tmp_path)),
    )
    written = _patch_overlay_dispatch(monkeypatch, tmp_path, result=result)
    printed: list[str] = []
    monkeypatch.setattr(
        cli,
        "_print_r1d_result",
        lambda *a, **k: printed.append("__R1D_RESULT__"),
    )
    parser = cli._build_parser()
    args = _overlay_args(tmp_path)

    code = cli._dispatch_robot_selection(parser, args, [])

    assert code == 1
    assert written == []
    assert printed == []
    record = _read_attempt_record(tmp_path)
    assert record["record_kind"] == "cli_prepare_early_stop"
    assert record["robot_id"] == "unitree_r1d"
    assert record["outcome"] == outcome
    assert not (tmp_path / "v12_episode.json").exists()
