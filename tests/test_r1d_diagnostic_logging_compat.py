"""R1D 诊断日志兼容（A07）：finalize 补记评估层新失败原因的 ERROR 日志。

拆分前阈值判定经 ``_DiagnosticCollector.fail()`` 先
``logger.error("诊断失败原因：%s", reason)`` 再追加原因；拆分后这些原因由纯
评估层 ``evaluate_diagnostic`` 生成，集成点 ``finalize()`` 必须补记同一
logger/level 的 ERROR 日志，且：

- 采集/停止阶段已由 ``fail()`` 记录的原因不重复记录；
- 重复文本按事件顺序逐条保留（不用 set 去重）；
- aborted 的中止说明与「内部错误」兜底原因不补记（拆分前也不经 ``fail()``）；
- 纯 evaluation/writing 层不写日志。

本文件全部使用固定合成记录 + 注入式收集器：fake 证据、不启动驱动/线程、
不连接设备、不加载 SDK。
"""

from __future__ import annotations

import ast
import inspect
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.real.r1d.diagnostics import evaluation as evaluation_module
from src.real.r1d.diagnostics import writing as writing_module
from src.real.r1d.r1d_diagnostics import (
    R1DDiagnosticConfig,
    _DiagnosticCollector,
)

_LOGGER_NAME = "src.real.r1d.r1d_diagnostics"
_SIGNS = (1, -1, 1, -1, 1, -1, 1)
_OFFSETS = (0.0, 0.05, -0.1, 0.2, -0.3, 0.4, 0.0)
_JOINT_COUNT = 7


# ---------------------------------------------------------------------------
# 固定合成证据构造（键与采集器私有行同构，测试专用数值）
# ---------------------------------------------------------------------------


def _read_only_config(**overrides: Any) -> R1DDiagnosticConfig:
    """构造 read_only 诊断配置（测试专用固定数值）。"""
    values: dict[str, Any] = {
        "mode": "read_only",
        "duration_s": 0.1,
        "sample_period_s": 0.02,
        "publish_deadline_s": 0.002,
        "hardware_config_path": "tests://hw_left.yaml",
        "hardware_config_sha256": "0" * 64,
        "side": "left",
    }
    values.update(overrides)
    return R1DDiagnosticConfig(**values)


def _tracking_config(**overrides: Any) -> R1DDiagnosticConfig:
    """构造 tracking 诊断配置（阈值收紧，便于稳定触发三类超限原因）。"""
    values: dict[str, Any] = {
        "mode": "tracking",
        "duration_s": 0.12,
        "send_period_s": 0.002,
        "selected_joint": 0,
        "amplitude_rad": 0.05,
        "frequency_hz": 1.0,
        "stop_confirm_dq_threshold": 0.05,
        "publish_deadline_s": 0.002,
        "tracking_error_limit_rad": 0.01,
        "stop_latency_limit_s": 0.1,
        "joint_signs": _SIGNS,
        "joint_offsets_rad": _OFFSETS,
        "hardware_config_path": "tests://hw_left.yaml",
        "hardware_config_sha256": "0" * 64,
        "side": "left",
    }
    values.update(overrides)
    return R1DDiagnosticConfig(**values)


def _vector(joint: int, value: float) -> np.ndarray:
    """构造 7 维模型序向量（仅指定关节非零）。"""
    array = np.zeros(_JOINT_COUNT, dtype=np.float64)
    array[joint] = value
    return array


def _publish_row(
    *,
    published_at: float,
    q_sdk: np.ndarray | None = None,
    kind: str = "active",
    success: bool = True,
    seq: int = 0,
) -> dict[str, Any]:
    """构造一条发布记录行（采集器 ``_publishes`` 行同构）。"""
    return {
        "seq": seq,
        "session_id": 1,
        "kind": kind,
        "published_at": published_at,
        "q_sdk": q_sdk,
        "mode_machine": 1,
        "success": success,
        "error": None if success else "fake publish failure",
    }


def _sample_row(
    *,
    received_at: float | None,
    sequence: int | None,
    q: np.ndarray | None,
    error: str | None = None,
) -> dict[str, Any]:
    """构造一条状态采样行（采集器 ``_samples`` 行同构）。"""
    return {
        "t": 0.0 if received_at is None else received_at,
        "q": q,
        "dq": None if q is None else np.zeros(_JOINT_COUNT, dtype=np.float64),
        "full_q": None,
        "full_dq": None,
        "received_at": received_at,
        "source_time": None,
        "sequence": sequence,
        "mode_machine": 1,
        "error": error,
        "model_error": None,
        "full_error": None,
    }


def _stop_info(
    *,
    requested: bool = True,
    requested_at_s: float | None = None,
    software_detected_at_s: float | None = None,
    feedback_below_threshold_at_s: float | None = None,
    stop_confirmed: bool | None = True,
    final_phase: str | None = "TRACKING",
    source: str | None = "diagnostic",
) -> dict[str, Any]:
    """构造停止信息字典（七键，与 ``StopInfo`` 契约同构）。"""
    return {
        "requested": requested,
        "requested_at_s": requested_at_s,
        "software_detected_at_s": software_detected_at_s,
        "feedback_below_threshold_at_s": feedback_below_threshold_at_s,
        "stop_confirmed": stop_confirmed,
        "final_phase": final_phase,
        "source": source,
    }


def _collector(
    config: R1DDiagnosticConfig,
    output_dir: Path,
    *,
    reasons: list[str] | None = None,
    completed_normally: bool = True,
    aborted: bool = False,
    aborted_reason: str | None = None,
    samples: list[dict[str, Any]] | None = None,
    publishes: list[dict[str, Any]] | None = None,
    stop_info: dict[str, Any] | None = None,
) -> _DiagnosticCollector:
    """构造注入了合成证据的收集器（不执行任何真实流程/线程）。"""
    collector = _DiagnosticCollector(config, output_dir)
    collector._completed_normally = completed_normally
    collector._aborted = aborted
    collector._aborted_reason = aborted_reason
    collector._reasons = list(reasons or [])
    collector._samples = list(samples or [])
    collector._publishes = list(publishes or [])
    collector._stop_info = _stop_info() if stop_info is None else dict(stop_info)
    return collector


def _error_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    """返回本模块 logger 在捕获窗口中产生的 ERROR 文本（不含 logger 前缀）。"""
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _LOGGER_NAME and record.levelno == logging.ERROR
    ]


def _tracking_evidence() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """构造同时触发 publish 超期/跟踪误差/停止延迟三条原因的合成证据。

    发布间隔 0.010s 超过 1.5×期限（0.003s）；SDK 侧目标跨度 0.05 rad 覆盖
    波形（不触发跨度原因）；配对反馈误差 0.05 rad 超 0.01 阈值；反馈侧停止
    延迟 0.5s 超 0.1s 阈值。
    """
    publishes = [
        _publish_row(published_at=0.0, q_sdk=_vector(0, 0.0), seq=1),
        _publish_row(published_at=0.01, q_sdk=_vector(0, 0.05), seq=2),
    ]
    samples = [
        _sample_row(received_at=0.001, sequence=1, q=_vector(0, 0.05)),
        _sample_row(received_at=0.011, sequence=2, q=_vector(0, 0.10)),
    ]
    stop_info = _stop_info(
        requested_at_s=0.0,
        software_detected_at_s=0.2,
        feedback_below_threshold_at_s=0.5,
    )
    return publishes, samples, stop_info


def _assert_summary_and_logs_aligned(
    summary: dict[str, Any], caplog: pytest.LogCaptureFixture, *, new_reason_count: int
) -> None:
    """断言 summary 尾部原因与 ERROR 日志逐条同文同序。"""
    reasons = list(summary["reasons"])
    assert len(reasons) == new_reason_count, reasons
    messages = _error_messages(caplog)
    assert messages == [f"诊断失败原因：{reason}" for reason in reasons]


# ---------------------------------------------------------------------------
# finalize 日志兼容
# ---------------------------------------------------------------------------


def test_three_evaluation_reasons_logged_in_order(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """三原因三日志：publish 超期/跟踪误差/停止延迟各记一条 ERROR 且顺序一致。"""
    publishes, samples, stop_info = _tracking_evidence()
    collector = _collector(
        _tracking_config(),
        tmp_path / "three",
        samples=samples,
        publishes=publishes,
        stop_info=stop_info,
    )
    with caplog.at_level(logging.ERROR):
        summary = collector.finalize()
    assert summary["verdict"] == "fail"
    _assert_summary_and_logs_aligned(summary, caplog, new_reason_count=3)
    assert "publish 间隔超期" in summary["reasons"][0]
    assert "跟踪误差超阈值" in summary["reasons"][1]
    assert "停止延迟超阈值" in summary["reasons"][2]


def test_existing_collection_reason_not_relogged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """既有采集原因（fail 已记录）不重复 ERROR，仅补记评估层新增原因。"""
    publishes, samples, stop_info = _tracking_evidence()
    existing = "驱动状态流中断（fake transport）：采集阶段已由 fail 记录"
    collector = _collector(
        _tracking_config(),
        tmp_path / "existing",
        reasons=[existing],
        samples=samples,
        publishes=publishes,
        stop_info=stop_info,
    )
    with caplog.at_level(logging.ERROR):
        summary = collector.finalize()
    assert summary["verdict"] == "fail"
    reasons = list(summary["reasons"])
    assert reasons[0] == existing
    assert len(reasons) == 4
    assert _error_messages(caplog) == [
        f"诊断失败原因：{reason}" for reason in reasons[1:]
    ]
    assert all(existing not in message for message in _error_messages(caplog))


def test_duplicate_text_preserved_by_event_order(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """重复文本按事件顺序追加：既有同文原因已记录，新增同文原因仍记一条。"""
    publishes = [
        _publish_row(published_at=0.0, seq=1),
        _publish_row(published_at=0.01, seq=2),
    ]
    overrun_reason = (
        "publish 间隔超期 1 次（判据 > 1.5×期限=0.002s，max=0.010000s）"
    )
    collector = _collector(
        _read_only_config(),
        tmp_path / "duplicate",
        reasons=[overrun_reason],
        publishes=publishes,
    )
    with caplog.at_level(logging.ERROR):
        summary = collector.finalize()
    assert summary["verdict"] == "fail"
    assert list(summary["reasons"]) == [overrun_reason, overrun_reason]
    messages = _error_messages(caplog)
    assert messages == [f"诊断失败原因：{overrun_reason}"]
    assert messages.count(messages[0]) == 1


def test_pass_emits_no_new_error_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """初始 pass（无评估层新原因）不产生任何 ERROR 日志。"""
    collector = _collector(_read_only_config(), tmp_path / "pass")
    with caplog.at_level(logging.ERROR):
        summary = collector.finalize()
    assert summary["verdict"] == "pass", summary["reasons"]
    assert _error_messages(caplog) == []


def test_aborted_does_not_relog_abort_message(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """aborted：中止说明由 abort() 记录，finalize 不补记任何 ERROR。"""
    collector = _collector(
        _read_only_config(),
        tmp_path / "aborted",
        completed_normally=False,
        aborted=True,
        aborted_reason="用户中断（Ctrl+C）",
    )
    with caplog.at_level(logging.ERROR):
        summary = collector.finalize()
    assert summary["verdict"] == "aborted"
    assert summary["reasons"] == ["中止：用户中断（Ctrl+C）"]
    assert _error_messages(caplog) == []


def test_artifact_write_failure_not_logged_as_evaluation_reason(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """写盘失败降级原因不是评估层原因，不补记 ERROR（保持拆分前语义）。"""
    import src.real.r1d_diagnostics as diagnostics_module

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("模拟写盘失败")

    monkeypatch.setattr(diagnostics_module, "write_summary", _boom)
    collector = _collector(_read_only_config(), tmp_path / "write-fail")
    with caplog.at_level(logging.ERROR):
        summary = collector.finalize()
    assert summary["verdict"] == "fail"
    assert "产物写盘失败（pass 结论降级为 fail）" in summary["reasons"][-1]
    assert _error_messages(caplog) == []


# ---------------------------------------------------------------------------
# 纯层无日志/无副作用
# ---------------------------------------------------------------------------


def _module_logging_imports(module: Any) -> list[str]:
    """返回模块全部 Import/ImportFrom 中与 logging 相关的名字（AST 只读检查）。"""
    tree = ast.parse(inspect.getsource(module))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            names.append(base)
            names.extend(f"{base}.{alias.name}" for alias in node.names)
    return [name for name in names if name.split(".")[0] == "logging"]


def test_pure_layers_import_no_logging() -> None:
    """纯 evaluation/writing 层不 import logging（日志只在旧集成边界）。"""
    assert _module_logging_imports(evaluation_module) == []
    assert _module_logging_imports(writing_module) == []


def test_evaluate_and_build_summary_emit_no_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """纯评估与摘要装配不产生任何日志（副作用只在 finalize 集成点）。"""
    from src.real.r1d.diagnostics.evaluation import evaluate_diagnostic
    from src.real.r1d.diagnostics.records import (
        DiagnosticProvenance,
        snapshot_records,
    )
    from src.real.r1d.diagnostics.writing import build_summary

    publishes, samples, stop_info = _tracking_evidence()
    records = snapshot_records(
        samples=samples,
        sends=(),
        publishes=publishes,
        status_events=(),
        stop_info=stop_info,
        reasons=(),
        notes=(),
        aborted=False,
        aborted_reason=None,
        completed_normally=True,
        shared_clock=True,
        full_state_available=True,
        frame_aligned=True,
    )
    config = _tracking_config()
    with caplog.at_level(logging.DEBUG):
        evaluation = evaluate_diagnostic(records, config)
        summary = build_summary(
            records,
            config,
            evaluation,
            DiagnosticProvenance(
                generated_at_utc="2026-11-22T00:00:00+00:00",
                code_sha="0" * 40,
                code_sha_error=None,
                sdk_version="fake-sdk",
                schema_version=1,
            ),
            send_accepted_code=0,
        )
    assert evaluation.verdict == "fail"
    assert len(evaluation.reasons) == 3
    assert summary["verdict"] == evaluation.verdict
    assert caplog.records == []
