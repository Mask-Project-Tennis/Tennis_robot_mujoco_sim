"""R6.9：批量入口在 create_run 成功后的初始化失败必须收尾（不遗留 running）。

覆盖：plotter 构造被 KeyboardInterrupt 打断 → manifest aborted 且异常继续传播；
analyzer 构造抛 OSError → manifest failed 且原始异常继续传播；create_run 自身
失败时不得伪造任何运行目录/终态。全部用例使用 fake 后端与 tmp_path，不跑仿真。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.exp import run_rm65_joint_bandwidth as batch_impl
from src.joint_test.artifacts import MANIFEST_FILE_NAME
from src.joint_test.types import BackendType
from src.robot.constants import DT

_MINIMAL_DURATION_S = 0.02


def _minimal_batch_kwargs(output_root: Path) -> dict[str, Any]:
    """构造 fake 后端单关节单频点最小批量参数。"""
    return {
        "output_root": output_root,
        "joint_names": ("J2",),
        "frequencies_hz": (1.0,),
        "amplitude_rad": 0.02,
        "duration_s": _MINIMAL_DURATION_S,
        "dt": DT,
        "speed_ratio": 1.0,
        "backend": BackendType.FAKE,
        "joints": (2,),
        "save_npz": False,
        "save_csv": False,
        "save_png": False,
        "print_metrics": False,
    }


def _only_manifest(output_root: Path) -> tuple[Path, dict[str, Any]]:
    """返回输出根下唯一的运行目录与其 manifest。"""
    manifests = sorted(output_root.rglob(MANIFEST_FILE_NAME))
    assert len(manifests) == 1, f"应恰好存在一个 manifest，实际 {manifests}"
    return manifests[0].parent, json.loads(manifests[0].read_text("utf-8"))


def test_r69_plotter_init_keyboard_interrupt_marks_aborted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R6.9：plotter 构造被 KeyboardInterrupt 打断 → aborted 且继续传播。"""

    def _raise_keyboard_interrupt(*args: object, **kwargs: object) -> object:
        """模拟 plotter 构造期间的人工中断。"""
        raise KeyboardInterrupt

    monkeypatch.setattr(
        batch_impl, "ResultPlotter", _raise_keyboard_interrupt
    )
    with pytest.raises(KeyboardInterrupt):
        batch_impl.run_bandwidth_batch(**_minimal_batch_kwargs(tmp_path))
    run_dir, manifest = _only_manifest(tmp_path)
    assert manifest["status"] == "aborted", manifest
    assert "KeyboardInterrupt" in str(manifest["error"]), manifest
    assert not (run_dir / "results.csv").exists(), "未执行 sweep 不得产出汇总 CSV"


def test_r69_analyzer_init_exception_marks_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R6.9：analyzer 构造抛 OSError → failed 且原始异常继续传播。"""

    def _raise_os_error(*args: object, **kwargs: object) -> object:
        """模拟 analyzer 初始化失败。"""
        raise OSError("analyzer 初始化失败（测试注入）")

    monkeypatch.setattr(batch_impl, "MetricsAnalyzer", _raise_os_error)
    with pytest.raises(OSError, match="analyzer 初始化失败"):
        batch_impl.run_bandwidth_batch(**_minimal_batch_kwargs(tmp_path))
    _run_dir, manifest = _only_manifest(tmp_path)
    assert manifest["status"] == "failed", manifest
    assert "analyzer 初始化失败" in str(manifest["error"]), manifest


def test_r69_create_run_failure_leaves_no_run_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R6.9：create_run 自身失败时不得伪造收尾或运行目录。"""

    def _raise_create_run(*args: object, **kwargs: object) -> object:
        """模拟 create_run 写盘失败。"""
        raise OSError("运行目录创建失败（测试注入）")

    monkeypatch.setattr(batch_impl, "create_run", _raise_create_run)
    with pytest.raises(OSError, match="运行目录创建失败"):
        batch_impl.run_bandwidth_batch(**_minimal_batch_kwargs(tmp_path))
    assert not list(tmp_path.rglob(MANIFEST_FILE_NAME)), (
        "create_run 失败不得遗留任何 manifest"
    )
