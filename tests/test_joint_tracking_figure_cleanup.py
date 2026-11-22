"""R6.10：``ResultPlotter._save_figure`` 在任何失败路径都关闭 Figure（不泄漏画布）。

覆盖父目录 mkdir 失败、savefig 写盘失败与正常保存三条路径；
并确认失败/保存只关闭目标 Figure，不误关其他已打开 Figure。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from src.joint_test.plotter import ResultPlotter


def _make_plotter(tmp_path: Path) -> ResultPlotter:
    """构造输出到 tmp_path 的 Agg 绘图器（构造期会创建输出目录）。"""
    return ResultPlotter(tmp_path / "out", backend="Agg")


def _open_figure() -> Figure:
    """打开一个待保存的临时 Figure。"""
    figure, _axes = plt.subplots(figsize=(2.0, 2.0))
    return figure


def test_mkdir_failure_closes_figure(tmp_path: Path) -> None:
    """父路径被文件占用导致 mkdir 失败时，Figure 仍被关闭。"""
    plotter = _make_plotter(tmp_path)
    blocker = tmp_path / "blocker"
    blocker.write_text("不是目录", encoding="utf-8")
    figure = _open_figure()
    figure_number = figure.number
    with pytest.raises(OSError):
        plotter._save_figure(figure, blocker / "nested" / "figure.png")
    assert not plt.fignum_exists(figure_number), "mkdir 失败后 Figure 未关闭"


def test_savefig_failure_closes_figure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """savefig 写盘失败时，Figure 仍被关闭。"""
    plotter = _make_plotter(tmp_path)
    figure = _open_figure()
    figure_number = figure.number

    def _fail_savefig(self: Figure, *args: object, **kwargs: object) -> None:
        """模拟磁盘写入失败。"""
        raise OSError("PNG 写入失败（测试注入）")

    monkeypatch.setattr(Figure, "savefig", _fail_savefig)
    with pytest.raises(OSError, match="PNG 写入失败"):
        plotter._save_figure(figure, tmp_path / "figures" / "figure.png")
    assert not plt.fignum_exists(figure_number), "savefig 失败后 Figure 未关闭"


def test_normal_save_closes_target_and_keeps_other_figures(tmp_path: Path) -> None:
    """正常保存：写出 PNG、关闭目标 Figure，但不误关其他 Figure。"""
    plotter = _make_plotter(tmp_path)
    other = _open_figure()
    figure = _open_figure()
    figure_number = figure.number
    out_path = tmp_path / "figures" / "figure.png"
    try:
        plotter._save_figure(figure, out_path)
        assert out_path.is_file()
        assert out_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert not plt.fignum_exists(figure_number)
        assert plt.fignum_exists(other.number), "不得关闭其他 Figure"
    finally:
        plt.close(other)
