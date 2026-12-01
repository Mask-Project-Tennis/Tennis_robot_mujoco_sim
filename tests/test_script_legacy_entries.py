"""E11：Task 9 六个旧脚本入口的迁移分类与小规模行为证据。

本测试把 Task 9 Files 列出的六个入口逐一落到可执行断言上，并记录分类结论：

* 活跃入口（四个）：
  - 默认路径：``Q_joint=None`` 时旧在线关节跟踪本就是 no-op（历史无效目标），
    因此删除构造/注入，保留后摆暖启动 → 分类“移除历史无效目标”；
  - 显式注入路径：若仍尝试把脚本生成的 ``(horizon, NQ)`` 相对时序数据交给
    已退役 setter，必须得到可操作 ``ValueError``（合法拒绝，不静默成功、
    不补帧/插值）；
  - 有效参考：脚本本身不承接统一目标配置，V12 生产入口
    （``cost.objective`` → 工厂 prepare）必须能真正加载并冻结参考输入。
* 视频入口（两个）：旧在线参考构造已移除 → 分类“移除历史无效目标”，
  不得表述为已完成参考目标迁移（源码注释与调用点断言）。

测试不加载 MuJoCo、不运行仿真；参考文件使用临时目录中的最小合法 YAML。
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.ilqt.cost import CompositeCost
from src.ilqt.objectives.factory import (
    DEFAULT_OBJECTIVE_FACTORY,
    objective_settings_from_config,
)
from src.ilqt.objectives.reference import (
    JointReference,
    JointReferenceRunningTerm,
    load_joint_reference,
)
from src.sim.v12_config import resolve_v12_config

REPO_ROOT = Path(__file__).resolve().parents[1]

#: 活跃入口（脚本内不应再有已退役 setter 调用）。
ACTIVE_ENTRIES = (
    Path("scripts/rm65_evaluate.py"),
    Path("scripts/rm65_mpc_ilqr_5_5.py"),
    Path("scripts/sim/rm65_mpc_fast.py"),
    Path("scripts/sim/rm65_mpc_ilqr_5_7_python.py"),
)

#: 视频入口（属于“移除历史无效目标”，不是完成参考迁移）。
VIDEO_ENTRIES = (
    Path("scripts/run_20hits_video.py"),
    Path("scripts/video/render_hits.py"),
)

REFERENCE_DT = 0.01
REFERENCE_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


def _args(**overrides: object) -> argparse.Namespace:
    """构造只含所需字段的局部 argparse.Namespace（其余走 resolver 缺省）。"""
    return argparse.Namespace(**overrides)


def _write_reference(path: Path, *, rows: int, dt: float = REFERENCE_DT) -> Path:
    """写最小合法关节参考 YAML（绝对值 + 绝对时序，行 0 = 控制步 0）。"""
    q_ref = [[0.01 * float(step) for _ in REFERENCE_NAMES] for step in range(rows)]
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "dt": dt,
                "joint_names": list(REFERENCE_NAMES),
                "q_ref": q_ref,
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# 清单：六个入口的调用点分类
# ---------------------------------------------------------------------------


def test_active_entries_no_longer_call_retired_setters() -> None:
    """四个活跃入口不再调用已退役 setter（默认路径恢复可用）。"""
    for entry in ACTIVE_ENTRIES:
        source = (REPO_ROOT / entry).read_text(encoding="utf-8")
        assert ".set_q_des_traj(" not in source, f"{entry} 仍调用 set_q_des_traj"
        assert ".set_midpoint_target(" not in source, (
            f"{entry} 仍调用 set_midpoint_target"
        )
        # 删除旧在线参考后必须指向统一目标入口，避免被误读成“参考目标已迁移”。
        assert "tennis_joint_reference" in source, (
            f"{entry} 未说明统一关节参考入口，无法证明旧在线路径已移除"
        )


def test_video_entries_classified_as_removed_historical_target() -> None:
    """两个视频入口只移除历史无效目标，不冒充完成参考目标迁移。"""
    for entry in VIDEO_ENTRIES:
        source = (REPO_ROOT / entry).read_text(encoding="utf-8")
        assert ".set_q_des_traj(" not in source
        assert "已退役" in source
        assert "统一目标" in source
        assert "不再构造/注入" in source
    # run_20hits_video 另在终端代价位置说明统一关节参考入口。
    assert "tennis_joint_reference" in (
        REPO_ROOT / "scripts/run_20hits_video.py"
    ).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 合法拒绝：旧 (horizon, NQ) 相对时序数据不得被静默接入
# ---------------------------------------------------------------------------


def test_retired_setter_rejects_legacy_n_row_relative_reference() -> None:
    """旧 N 行相对时序数据交给 setter 时得到可操作错误（不静默成功）。"""
    # setter 在访问实例状态前无条件抛错，最小构造即可验证错误合同。
    cost = CompositeCost.__new__(CompositeCost)
    legacy = np.zeros((40, len(REFERENCE_NAMES)), dtype=np.float64)

    with pytest.raises(ValueError) as exc_info:
        cost.set_q_des_traj(legacy, Q_joint=None)
    message = str(exc_info.value)
    assert "已退役" in message
    assert "N+1" in message and "绝对时序" in message
    assert "绝对控制步 0" in message
    assert "补帧/插值" in message
    assert "tennis_joint_reference" in message
    assert "reference_path" in message

    with pytest.raises(ValueError, match="set_midpoint_target 已退役"):
        cost.set_midpoint_target(None, None)


# ---------------------------------------------------------------------------
# 有效参考：统一目标合同（绝对时序 N+1 帧）真实加载/切片/计值
# ---------------------------------------------------------------------------


def test_valid_absolute_reference_config_and_factory_freeze_input(
    tmp_path: Path,
) -> None:
    """V12 配置声明的参考目标经工厂 prepare 真实冻结为输入快照。"""
    resolved_min = resolve_v12_config(_args(), frozenset())
    dt = float(resolved_min.dt)
    reference_path = _write_reference(tmp_path / "joint_reference.yaml", rows=41, dt=dt)

    resolved = resolve_v12_config(
        _args(
            task_overrides={
                "cost.objective": {
                    "spec_version": 1,
                    "id": "tennis_joint_reference",
                    "params": {
                        "reference_path": str(reference_path),
                        "reference_weight": 5.0,
                        "terminal_reference_weight": 2.0,
                    },
                }
            }
        ),
        frozenset({"task_overrides"}),
    )
    assert resolved.objective_spec is not None
    assert resolved.objective_spec.id == "tennis_joint_reference"

    settings = objective_settings_from_config(
        resolved.mpc_config,
        motion_weights=resolved.cost_config["motion_weights"],
    )
    inputs = DEFAULT_OBJECTIVE_FACTORY.prepare(
        resolved.objective_spec,
        dt=resolved.dt,
        joint_names=REFERENCE_NAMES,
        actuator_mode=resolved.actuator_mode,
        settings=settings,
        base_dir=REPO_ROOT,
    )
    assert [snapshot.role for snapshot in inputs.sources] == ["joint_reference"]
    snapshot = inputs.sources[0]
    raw = reference_path.read_bytes()
    assert snapshot.sha256 == hashlib.sha256(raw).hexdigest()

    reference = JointReference.from_snapshot(snapshot)
    window = reference.window(
        start_step=0,
        horizon=40,
        dt=resolved.dt,
        joint_names=REFERENCE_NAMES,
    )
    assert window.shape == (41, len(REFERENCE_NAMES))
    # 行 k 就是绝对控制步 k 的参考值（无插值/重采样）。
    assert np.allclose(window[7], np.full(len(REFERENCE_NAMES), 0.07))

    # 参考项确实按参考窗口计值（不是只返回对象）。
    term = JointReferenceRunningTerm(window, weight=5.0)
    x_hit = np.concatenate([window[7], np.zeros(len(REFERENCE_NAMES))])
    assert term.running_cost(x_hit, np.zeros(6), 7) == pytest.approx(0.0)
    x_offset = x_hit.copy()
    x_offset[0] += 0.1
    assert term.running_cost(x_offset, np.zeros(6), 7) == pytest.approx(
        0.5 * 5.0 * 0.1**2
    )


def test_legacy_n_row_reference_rejected_with_actionable_error(
    tmp_path: Path,
) -> None:
    """只有 N 行（缺 horizon+1 帧）的数据被明确拒绝，提示不补帧/插值。"""
    reference_path = _write_reference(tmp_path / "legacy_n_rows.yaml", rows=40)
    snapshot = load_joint_reference(reference_path)
    reference = JointReference.from_snapshot(snapshot)
    with pytest.raises(ValueError) as exc_info:
        reference.window(
            start_step=0,
            horizon=40,
            dt=REFERENCE_DT,
            joint_names=REFERENCE_NAMES,
        )
    message = str(exc_info.value)
    assert "覆盖不足" in message
    assert "不插值/不补帧" in message

    # 覆盖不足的窗口必须由调用方显式处理，不得返回补帧后的 (N+1) 数组。
    with pytest.raises(ValueError, match="覆盖不足"):
        reference.window(
            start_step=1,
            horizon=40,
            dt=REFERENCE_DT,
            joint_names=REFERENCE_NAMES,
        )
