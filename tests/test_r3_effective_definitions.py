"""R3-E1 有效定义声明测试（RED→GREEN 反例锁定）。

覆盖集中审查 R3-architecture.md 中的两处“声明必须忠实于实际持有/计算”问题：

- R3-E1-A：``JointReferenceRunningTerm`` / ``JointReferenceTerminalTerm`` 缺少
  ``effective_definition``，报告中为 ``null``，且不同参考窗口得到**相同**的
  instance identity hash；窗口内容（决定成本）没有被任何声明/身份捕获。
- R3-E1-B：``SmoothnessTerm.effective_definition`` 把旧兼容语义
  ``qddot = qdot / dt``（``running_cost`` 的实际实现）误写为相邻差分
  ``(qdot_k - qdot_{k-1}) / dt``；声明与数学不一致。

测试只使用内存参考窗口（不读文件、不做整回合求 hash），并锁定 R2 已修复反例
由既有 ``tests/test_objective_reporting.py`` 覆盖（见文件末尾注释）。
"""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest

from src.ilqt.cost import CompositeCost
from src.ilqt.cost_terms import SmoothnessTerm
from src.ilqt.objectives.core import PlanningObjective
from src.ilqt.objectives.reference import (
    JointReferenceRunningTerm,
    JointReferenceTerminalTerm,
)
from src.ilqt.objectives.reporting import build_objective_report
from src.ilqt.objectives.types import (
    ObjectiveBuildContext,
    ObjectiveInputs,
    ObjectiveSpec,
)

#: 与生产参考窗口一致的维度（RM65：NQ=6, NX=12, NU=6）。
NQ = 6
NX = 12
NU = 6
#: 参考运行项覆盖的规划窗口步数 N（窗口为 (N+1, NQ)）。
HORIZON = 6

_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")


class _Env:
    """最小环境描述：``CompositeCost`` 只读取 NQ/NX/NU 类属性。"""

    NQ = NQ
    NX = NX
    NU = NU


def _make_inputs() -> ObjectiveInputs:
    """构造可直接用于报告的最小冻结输入（不含 joint_reference 快照）。"""
    return ObjectiveInputs(
        spec=ObjectiveSpec(id="joint_reference", params={}),
        formula_version="1.0",
        settings={},
        sources=(),
    )


def _make_context(horizon: int = HORIZON) -> ObjectiveBuildContext:
    """构造与目标窗口同一维度的单次构建上下文（N=horizon）。"""
    return ObjectiveBuildContext(
        request_step=0,
        dt=0.02,
        horizon=horizon,
        horizon_full=horizon,
        nq=NQ,
        nx=NX,
        nu=NU,
        joint_names=(
            "joint1",
            "joint2",
            "joint3",
            "joint4",
            "joint5",
            "joint6",
        ),
        actuator_mode="torque",
        k_hit=HORIZON - 1,
        x_current=np.zeros(NX),
        p_hit=np.array([0.3, 0.0, 0.2]),
        p_schedule=np.array([0.4, 0.0, 0.25]),
        v_hit=np.array([1.0, 0.0, 0.0]),
        n_des=np.array([0.0, 0.0, 1.0]),
        tube=None,
        ablation_mode="none",
        limits={},
    )


def _zero_trajectory() -> tuple[np.ndarray, np.ndarray]:
    """规划窗口内全零状态与控制（N=HORIZON）。"""
    return (
        np.zeros((HORIZON + 1, NX), dtype=np.float64),
        np.zeros((HORIZON, NU), dtype=np.float64),
    )


def _reference_combo(
    reference: float,
) -> tuple[np.ndarray, JointReferenceRunningTerm, JointReferenceTerminalTerm, PlanningObjective]:
    """构造窗口常值 ``reference`` 的运行+终端参考项目标。"""
    window = np.full((HORIZON + 1, NQ), reference, dtype=np.float64)
    running = JointReferenceRunningTerm(window, 2.0)
    terminal = JointReferenceTerminalTerm(window, 3.0)
    objective = PlanningObjective(CompositeCost(_Env(), [running], [terminal]))
    return window, running, terminal, objective


def _report_for(objective: PlanningObjective, horizon: int = HORIZON):
    """用同一份冻结输入/上下文构建目标报告（不读文件、不重算回合）。"""
    return build_objective_report(
        _make_inputs().spec,
        _make_inputs(),
        _make_context(horizon),
        objective,
        None,
        "not_run",
        None,
    )


def _sha256_array(array: np.ndarray) -> str:
    """独立复算数组内容摘要（与实现侧构造期摘要对照）。"""
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _term_rows(report) -> dict[str, dict[str, object]]:
    """把报告 mapping 的 terms 行按 id 索引。"""
    return {str(row["id"]): dict(row) for row in report.to_mapping()["terms"]}


# ---------------------------------------------------------------------------
# R3-E1-A：参考项必须声明实际持有的参考窗口（内容、形状、权重、作用方式）
# ---------------------------------------------------------------------------


def test_running_and_terminal_declare_held_reference_window() -> None:
    """运行/终端参考项声明窗口形状、内容摘要、权重与作用方式。"""
    window0, running0, terminal0, _ = _reference_combo(0.0)
    _, running1, terminal1, _ = _reference_combo(1.0)

    run_def0 = running0.effective_definition
    term_def0 = terminal0.effective_definition
    run_def1 = running1.effective_definition
    term_def1 = terminal1.effective_definition

    # 修复前：两个项没有 effective_definition（报告为 null）→ AttributeError RED。
    assert isinstance(run_def0, dict)
    assert isinstance(term_def0, dict)

    # 冻结容器（构造时一次冻结，调用方不可原地修改）。
    with pytest.raises(TypeError):
        run_def0["weight"] = 0.0  # type: ignore[index]

    # 角色与公式。
    assert run_def0["role"] == "running"
    assert term_def0["role"] == "terminal"
    assert run_def0["formula"] == "0.5*Qr*sum_{k=0..N-1}||q_k - q_ref_k||^2"
    assert term_def0["formula"] == "0.5*Qf*||q_N - q_ref_N||^2"

    # 窗口形状 / horizon / 参与行数：running 用全部 N 行，terminal 只用末行。
    expected_shape = (HORIZON + 1, NQ)
    for definition in (run_def0, term_def0, run_def1, term_def1):
        assert tuple(definition["window_shape"]) == expected_shape
        assert definition["horizon"] == HORIZON
    assert run_def0["stage_row_count"] == HORIZON
    assert term_def0["stage_row_count"] == 1
    assert term_def0["terminal_row_index"] == HORIZON

    # 权重与作用方式（running: 全部 N 个阶段；terminal: 仅末行）。
    assert run_def0["weight"] == pytest.approx(2.0)
    assert term_def0["weight"] == pytest.approx(3.0)
    assert "all" in str(run_def0["weight_application"]).lower()
    assert "last" in str(term_def0["weight_application"]).lower()

    # 单位与求导方法（与类属性声明一致）。
    assert run_def0["units"] == "rad"
    assert term_def0["units"] == "rad"
    assert run_def0["gradient_method"] == "analytic"
    assert run_def0["hessian_method"] == "analytic"
    assert term_def0["gradient_method"] == "analytic"
    assert term_def0["hessian_method"] == "analytic"

    # 内容摘要：确定性 sha256（构造期一次），且独立复算一致。
    assert _SHA256_HEX.match(str(run_def0["window_sha256"]))
    assert run_def0["window_sha256"] == _sha256_array(window0)
    assert term_def0["window_sha256"] == _sha256_array(window0)
    assert term_def0["terminal_reference_sha256"] == _sha256_array(window0[-1])

    # 窗口内容不同 → 摘要不同（成本不同必须反映在声明里）。
    assert run_def0["window_sha256"] != run_def1["window_sha256"]
    assert term_def0["window_sha256"] != term_def1["window_sha256"]


def test_reference_window_content_changes_instance_identity() -> None:
    """不同参考窗口 → 报告定义非空且 instance identity hash 不同。"""
    X, U = _zero_trajectory()
    _, _, _, objective0 = _reference_combo(0.0)
    _, _, _, objective1 = _reference_combo(1.0)

    # 真实成本：全零参考 0；全一参考 0.5*2*6*6 + 0.5*3*6 = 45。
    assert objective0.evaluate(X, U) == pytest.approx(0.0)
    assert objective1.evaluate(X, U) == pytest.approx(45.0)

    report0 = _report_for(objective0)
    report1 = _report_for(objective1)
    rows0 = _term_rows(report0)
    rows1 = _term_rows(report1)

    running_id = "running:0:JointReferenceRunningTerm"
    terminal_id = "terminal:0:JointReferenceTerminalTerm"
    for row in (rows0[running_id], rows1[running_id], rows0[terminal_id], rows1[terminal_id]):
        assert row["effective_definition"] is not None

    definition0 = rows0[running_id]["effective_definition"]
    definition1 = rows1[running_id]["effective_definition"]
    assert definition0["window_sha256"] != definition1["window_sha256"]
    assert rows0[terminal_id]["effective_definition"]["window_sha256"] != (
        rows1[terminal_id]["effective_definition"]["window_sha256"]
    )

    # 修复前两种窗口的 hash 相同（RED 反例）；修复后必须不同。
    assert report0.instance_identity_hash != report1.instance_identity_hash


# ---------------------------------------------------------------------------
# R3-E1-B：SmoothnessTerm 声明必须忠实于旧兼容语义 qddot = qdot / dt
# ---------------------------------------------------------------------------


def _smoothness_term() -> SmoothnessTerm:
    """Q_qddot 单开、dt=0.5：qdot=[0,1,...] 时 running_cost=12。"""
    return SmoothnessTerm(0.0, 1.0, 0.0, NQ=NQ, NX=NX, NU=NU, dt=0.5)


def _smoothness_state() -> np.ndarray:
    """k=1 的臂状态：q=0、qdot=1（每关节）。"""
    return np.concatenate([np.zeros(NQ, dtype=np.float64), np.ones(NQ, dtype=np.float64)])


def test_smoothness_definition_matches_running_cost_semantics() -> None:
    """声明 ``qddot = qdot/dt``，且真实成本/数学不因声明修正而改变。"""
    term = _smoothness_term()
    x = _smoothness_state()
    u = np.zeros(NU, dtype=np.float64)

    # 真实成本：qddot = 1/0.5 = 2 → 0.5*1*||qddot||² = 0.5*4*6 = 12。
    assert term.running_cost(x, u, 1, None) == pytest.approx(12.0)

    definition = term.effective_definition
    assert definition["qddot_definition"] == "qdot / dt"
    assert definition["cost_function"] == (
        "0.5*(Q_qdot_eff + Q_qddot_eff/dt^2)*||qdot||^2 "
        "+ 0.5*Q_du_eff*||u_k-u_{k-1}||^2"
    )
    assert definition["velocity_equivalent_weight"] == pytest.approx(4.0)
    serialized = json.dumps(dict(definition))
    assert "(qdot_k - qdot_{k-1})" not in serialized
    # dt 与有效权重仍被声明（报告向后兼容字段保留）。
    assert definition["dt"] == pytest.approx(0.5)
    assert definition["Q_qddot_effective"] == pytest.approx(1.0)
    assert definition["gradient_method"] == "analytic"
    assert definition["hessian_method"] == "analytic"

    # 访问声明不改变数值行为。
    assert term.running_cost(x, u, 1, None) == pytest.approx(12.0)


def test_smoothness_definition_reaches_objective_report() -> None:
    """CompositeCost→PlanningObjective→报告链路写出修正后的平滑定义。"""
    term = _smoothness_term()
    objective = PlanningObjective(CompositeCost(_Env(), [term], []))
    # k=0 状态零、k=1 状态 qdot=1：整条轨迹只有 k=1 的 qddot 项贡献 12。
    X = np.vstack(
        [
            np.zeros(NX, dtype=np.float64),
            np.concatenate([np.zeros(NQ), np.ones(NQ)]),
            np.zeros(NX, dtype=np.float64),
        ]
    )
    U = np.zeros((2, NU), dtype=np.float64)
    assert objective.evaluate(X, U) == pytest.approx(12.0)

    report = _report_for(objective, horizon=2)
    rows = _term_rows(report)
    row = rows["running:0:SmoothnessTerm"]
    definition = row["effective_definition"]
    assert definition is not None
    assert definition["qddot_definition"] == "qdot / dt"
    serialized = json.dumps(dict(definition))
    assert "(qdot_k - qdot_{k-1})" not in serialized
    assert definition["cost_function"] == term.effective_definition["cost_function"]

    # 真实成本与声明修复无关（数学不变，仅描述/身份更新）。
    assert objective.evaluate(X, U) == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# R3-E1-C：既有 R2 反例回归由 tests/test_objective_reporting.py 覆盖并保持绿：
# - QdotLimitTerm(qdot_max=1/2) cost 120/30 且 instance hash 不同；
# - ControlDifferencePenalty diag(1,2)/(2,3) cost 8/10 且 instance hash 不同。
# 该文件在 GREEN 阶段与其余目标相关测试一起运行。
# ---------------------------------------------------------------------------
