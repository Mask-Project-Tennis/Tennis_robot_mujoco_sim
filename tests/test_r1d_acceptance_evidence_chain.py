"""B1 证据链端到端回归：fake/未知来源的生产验收尝试不得汇总为实机合格。

背景（B2 对抗审查 blocker B1）：生产代码一度没有任何「来源类别」写入点，
``summarize_attempts`` 把未声明来源的 attempt 当成实机合格。本文件用**真实生产
路径**（构造 fake 传输层 → ``run_r1d_acceptance`` → 落盘 → 只读汇总）复现该路径，
断言现在会被归为 unclassified/fake 而**不可能** qualified。

说明：本文件只做离线证据链回归，不代表任何实机验收；fake 传输层永远不是真机。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from test_r1d_acceptance import (  # 复用 S4 生产路径夹具（真实 run_r1d_acceptance）
    FakeClock,
    _EventTransport,
    _FeedWait,
    _make_context,
    _read_only_config,
)
from test_r1d_acceptance_tools import _load_script  # 复用既有脚本加载器

from src.real.r1d.acceptance import run_r1d_acceptance

# 以独立模块名加载只读汇总脚本（不执行 main，仅用 build_report 做关系判定）。
_SUMMARIZE = _load_script("summarize_attempts.py")

_PROVENANCE_KEYS = (
    "schema_version",
    "sdk_version",
    "sdk_identity_expected",
    "installed_sdk_version",
    "cyclonedds_version",
    "python_version",
    "platform_name",
    "code_dirty",
    "code_dirty_error",
    "evidence_kind",
    "sdk_observation",
)


class _DeclaredFakeTransport(_EventTransport):
    """显式自报 ``evidence_kind="fake"`` 的事件源替身（测试专用）。"""

    evidence_kind = "fake"


def _run_read_only_attempt(
    tmp_path: Path, *, transport: Any, attempt_name: str
) -> dict[str, Any]:
    """用真实生产路径跑一次 read_only 验收 attempt（离线 fake 传输层）。"""
    root = tmp_path / "attempts"
    root.mkdir(parents=True, exist_ok=True)
    clock = FakeClock()
    context = _make_context(tmp_path, transport=transport(clock))
    config = _read_only_config(context)
    summary = run_r1d_acceptance(
        context.arm,
        config,
        root / attempt_name,
        clock=clock,
        wait_until=_FeedWait(clock, context.transport),
    )
    return summary


def _read_summary(root: Path, attempt_name: str) -> dict[str, Any]:
    """读取落盘 summary（确认证据链来自尝试目录而非返回内存值）。"""
    path = root / attempt_name / "r1d_acceptance_summary.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_fake_transport_attempt_is_never_summarized_as_real(tmp_path: Path) -> None:
    """审查复现路径：fake 事件源 + 生产 run → 汇总必须 unclassified 且不合格。"""
    summary = _run_read_only_attempt(
        tmp_path,
        transport=_EventTransport,
        attempt_name="20261126T000000Z-read_only-left",
    )
    # 生产路径本身能 pass（fake 事件链自洽），但来源必须如实记为 fake。
    assert summary["verdict"] == "pass", summary["reasons"]
    provenance = summary["provenance"]
    for key in _PROVENANCE_KEYS:
        assert key in provenance, f"provenance 缺少 {key}"
    assert provenance["evidence_kind"] == "fake"
    assert provenance["installed_sdk_version"] is None  # 本机未安装真实 SDK

    on_disk = _read_summary(tmp_path / "attempts", "20261126T000000Z-read_only-left")
    assert on_disk["provenance"]["evidence_kind"] == "fake"

    report = _SUMMARIZE.build_report([tmp_path / "attempts"], expected_attempts=1)

    assert report["qualified"] is False
    assert report["exit_code"] != 0
    assert report["summary"]["real_attempts"] == 0
    assert report["summary"]["fake_attempts"] == 1
    reasons = [record["classification_reason"] for record in report["attempts"]]
    assert any("fake" in reason.lower() or "证据" in reason for reason in reasons), reasons


def test_declared_fake_transport_attempt_is_marked_fake(tmp_path: Path) -> None:
    """显式自报 fake 的传输层：provenance 记 fake，汇总按 fake 记录且不合格。"""
    summary = _run_read_only_attempt(
        tmp_path,
        transport=_DeclaredFakeTransport,
        attempt_name="20261126T000001Z-read_only-left",
    )
    assert summary["verdict"] == "pass", summary["reasons"]
    assert summary["provenance"]["evidence_kind"] == "fake"

    report = _SUMMARIZE.build_report([tmp_path / "attempts"], expected_attempts=1)

    assert report["qualified"] is False
    assert report["exit_code"] != 0
    assert report["summary"]["fake_attempts"] == 1
    assert report["summary"]["real_attempts"] == 0
    assert any("fake" in problem.lower() for problem in report["problems"]), report[
        "problems"
    ]


def test_attempt_provenance_records_environment_and_dirty_state(
    tmp_path: Path,
) -> None:
    """M5：provenance 必须记录可核验的代码/环境证据，而不是恒常量。"""
    summary = _run_read_only_attempt(
        tmp_path,
        transport=_EventTransport,
        attempt_name="20261126T000002Z-read_only-left",
    )
    provenance = summary["provenance"]

    assert provenance["python_version"]
    assert provenance["platform_name"]
    assert isinstance(provenance["code_dirty"], bool)
    assert provenance["code_dirty_error"] is None
    # 期望 SDK 身份与已安装版本分开记录：本机未安装 SDK 时不得伪造安装版本。
    assert provenance["sdk_identity_expected"]
    assert provenance["sdk_version"] == provenance["sdk_identity_expected"]
    assert provenance["installed_sdk_version"] is None
    assert provenance["evidence_kind"] == "fake"


# ---------------------------------------------------------------------------
# ST01（验收级）：真实 SdkR1DTransport 类 + fake SDK bundle → 来源必须是 fake
# ---------------------------------------------------------------------------


def test_real_sdk_transport_with_fake_bundle_is_classified_fake(
    tmp_path: Path,
) -> None:
    """ST01 端到端：用**真实传输层类**（fake SDK bundle）跑 read_only 验收。

    复现路径与生产一致：``SdkR1DTransport(bundle=fake)`` → ``build_r1d_arm`` →
    ``run_r1d_acceptance`` → 落盘 → ``build_report`` 只读汇总。断言证据来源按
    构造事实记为 ``fake``，汇总不得判为 qualified、不得计入实机尝试。
    """
    from test_r1d_transport import _deliver_state, _FakeSdk

    from src.real.r1d.r1d_transport import SdkR1DTransport

    clock = FakeClock()
    sdk = _FakeSdk()
    transport = SdkR1DTransport(
        dds_domain=0,
        network_interface="fake0",
        switcher_timeout_s=0.1,
        acquire_timeout_s=0.5,
        release_retry_interval_s=0.0,
        clock=clock,
        bundle=sdk.bundle(),
    )
    # 真实类 + fake bundle：来源类别必须是 fake（实例属性按构造事实设置）。
    assert type(transport) is SdkR1DTransport
    assert transport.evidence_kind == "fake"

    root = tmp_path / "attempts"
    root.mkdir(parents=True, exist_ok=True)
    context = _make_context(tmp_path, transport=transport, clock=clock)
    config = _read_only_config(context)

    tick = 0

    def _feed(target: float) -> None:
        nonlocal tick
        clock.now = max(float(clock.now), float(target))
        if not sdk.subscribers:
            return
        subscriber = sdk.subscribers[0]
        if subscriber.handler is None:
            return
        tick += 1
        _deliver_state(subscriber, tick=tick, mode_machine=7)

    summary = run_r1d_acceptance(
        context.arm,
        config,
        root / "20261126T000003Z-read_only-left",
        clock=clock,
        wait_until=_feed,
    )

    assert summary["verdict"] == "pass", summary["reasons"]
    provenance = summary["provenance"]
    assert provenance["evidence_kind"] == "fake"
    # R1D-R04：真实传输层构造参数同样被溯源（acquire_timeout_s/topics 来自实际构造）。
    parameters = provenance["driver_parameters"]
    assert parameters["acquire_timeout_s"] == 0.5
    transport_snapshot = parameters["transport"]
    assert transport_snapshot["type"] == "SdkR1DTransport"
    assert transport_snapshot["dds_domain"] == 0
    assert transport_snapshot["network_interface"] == "fake0"
    assert transport_snapshot["topics"]["lowcmd"]
    assert transport_snapshot["topics"]["lowstate"]
    # manifest 溯源与 fake 来源互不干扰。
    assert provenance["protocol_manifest_sha256"]
    on_disk = _read_summary(root, "20261126T000003Z-read_only-left")
    assert on_disk["provenance"]["evidence_kind"] == "fake"

    report = _SUMMARIZE.build_report([root], expected_attempts=1)

    assert report["qualified"] is False
    assert report["exit_code"] != 0
    assert report["summary"]["real_attempts"] == 0
    assert report["summary"]["fake_attempts"] == 1
