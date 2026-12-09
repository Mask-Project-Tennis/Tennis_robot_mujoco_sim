"""R1D 回合汇总（``r1d_runner._summarize``）失败原因判定的聚焦单元测试。

背景（S5 / B2-WP4）：旧实现的 failure_reason 判定把 MPC 层
``ball_unreachable`` 排在安全停止之前，且对「已发生真实 active 触球、控制器
正常结束、随后球飞离工作区」的正常收尾也上报 ``ball_unreachable``。这会
①掩盖安全事实（安全停止被不可达覆盖）、②把命中后的正常收尾误报为失败。

本文件只测 ``_summarize`` 的纯汇总逻辑：用手写 ``SimpleNamespace`` 假对象
构造最小输入（假 task/filled/SimComponent/MPCController），不启动环境、
不加载模型、不跑回合。真实回合链路由 ``tests/test_r1d_closed_loop.py``
的固定案例覆盖。

判定优先级（S5 冻结语义，顺序即优先级）：

1. ``metrics["error"]`` 原样字符串；
2. ``metrics["unsafe"]`` → ``"safety_filter_stop"``（安全优先；执行侧停止
   ``stop_reason="execution_stop"`` 不并入该标志，也不冒充安全拒绝）；
3. ``safe_steps < total_steps`` → ``"ball_state_unavailable"``；
4. ``mpc.planning_failed`` → ``"planner_error"``（规划异常终止不得被
   “曾 active 命中 + mpc_done”掩盖）；
5. ``active and mpc_done`` → ``None``（命中后球不可达属正常收尾，不误报）；
6. ``mpc.ball_unreachable`` → ``"ball_unreachable"``（未命中/未完成时如实上报）；
7. 其余保持原有 max_steps → ``None`` 语义。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from src.robot.runtime_parameters import SceneParameters
from src.sim.r1d_runner import _summarize

#: 右臂 7 关节名（顺序即控制序；仅用于产物序列化，不参与判定）。
_JOINT_NAMES = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

#: 构造假对象的统一 dt（秒）。
_DT = 0.005


def _make_task(*, max_steps: int = 900) -> SimpleNamespace:
    """构造最小假 SimTaskConfig（仅 ``_summarize`` 实际读取的字段）。"""
    return SimpleNamespace(
        robot_id="unitree_r1d",
        joint_names=_JOINT_NAMES,
        actuator_mode="torque",
        workspace_center=[-11.75, -0.9, 1.25],
        workspace_radius=0.80,
        initial_ball_position=[0.3, -0.6, 2.2],
        initial_ball_velocity=[-11.5, -0.3, 4.25],
        max_steps=max_steps,
    )


def _make_filled() -> SimpleNamespace:
    """构造最小假 RobotRuntimeParameters（含真实 ``SceneParameters``）。"""
    scene = SceneParameters(
        base_position=[-12.5, -0.8, 0.155],
        base_quaternion=[1.0, 0.0, 0.0, 0.0],
        torso_position=[-0.25, 0.0, 0.72],
        torso_half_size=[0.15, 0.20, 0.30],
    )
    return SimpleNamespace(scene=scene, provisional_fields=["dt", "init_q"])


def _make_component(*, active: bool, hit_step: int) -> SimpleNamespace:
    """构造最小假 SimComponent（接触/几何/限位指标均可观测）。"""
    if hit_step >= 0:
        p_ee = np.array([-11.813, -0.915, 1.204], dtype=np.float64)
        ball_pos = np.array([-11.769, -0.915, 1.232], dtype=np.float64)
        v_ee: float | None = 1.1
        ball_out_speed: float | None = 12.97
    else:
        p_ee = None
        ball_pos = None
        v_ee = None
        ball_out_speed = None
    return SimpleNamespace(
        active_contact=active,
        passive_contact=False,
        hit_step=hit_step,
        p_ee_at_hit=p_ee,
        ball_pos_at_hit=ball_pos,
        distances_history=np.array([0.9, 0.3], dtype=np.float64),
        v_ee_at_hit=v_ee,
        ball_out_speed=ball_out_speed,
        ball_out_vy=-0.36 if hit_step >= 0 else None,
        U_history=[np.zeros(7, dtype=np.float64)],
        max_qdot_ratio=0.25,
        max_tcp_speed=1.786,
        max_racket_face_speed=1.786,
    )


def _call_summarize(
    tmp_path: Path,
    *,
    active: bool = False,
    hit_step: int = -1,
    unsafe: bool = False,
    stop_reason: str | None = None,
    ball_unreachable: bool = False,
    planning_failed: bool = False,
    planning_error: str | None = None,
    error: str | None = None,
    total_steps: int = 222,
    safe_steps: int = 222,
    mpc_done: bool = True,
    max_steps: int = 900,
) -> dict[str, Any]:
    """用最小假输入直接调用 ``_summarize`` 并返回产物 dict。

    Args:
        tmp_path: 提供四个空输入文件（``_sha256_file`` 只读内容）。
        active: 是否发生真实主动触球。
        hit_step: 命中步（-1 表示未触球）。
        unsafe: 安全滤波是否拒绝导致停止（普通 Runner 返回的 metrics["unsafe"]）。
        stop_reason: Runner 停止原因（用于确认执行侧停止不冒充安全拒绝）。
        ball_unreachable: MPC 层是否 latch ``ball_unreachable``。
        planning_failed: 控制器是否可见规划失败（``outcome=error``）。
        planning_error: 规划失败文本（仅用于确认不被当作正常收尾）。
        error: ``metrics["error"]`` 值（None 表示无运行期异常）。
        total_steps: 已执行步数。
        safe_steps: 安全完成步数。
        mpc_done: 控制器是否正常结束。
        max_steps: 回合步数上限。

    Returns:
        ``_summarize`` 返回值（与 JSON 产物同构的 dict）。
    """
    inputs: dict[str, Path] = {}
    for name in ("profile", "runtime", "task", "model"):
        path = tmp_path / f"{name}.yaml"
        path.write_bytes(b"")
        inputs[name] = path
    return _summarize(
        task=_make_task(max_steps=max_steps),
        side="right",
        dt=_DT,
        seed=42,
        filled=_make_filled(),
        backend_info={"requested": "python", "effective": "python-fd"},
        profile_path=inputs["profile"],
        runtime_path=inputs["runtime"],
        task_path=inputs["task"],
        model_path=inputs["model"],
        sim_component=_make_component(active=active, hit_step=hit_step),
        mpc=SimpleNamespace(
            ball_unreachable=ball_unreachable,
            planning_failed=planning_failed,
            planning_error=planning_error,
        ),
        metrics={
            "error": error,
            "total_steps": total_steps,
            "safe_steps": safe_steps,
            "mpc_done": mpc_done,
            "unsafe": unsafe,
            "stop_reason": stop_reason,
            "first_plan_ms": 1.0,
        },
        wall_time_s=1.0,
    )


def test_post_hit_ball_unreachable_is_normal_completion(tmp_path: Path) -> None:
    """① active + mpc_done + ball_unreachable latch → failure_reason=None。

    命中后球飞出工作区，异步重规划 latch ``ball_unreachable`` 只是正常
    收尾语义，不得被汇总层误报为失败。
    """
    payload = _call_summarize(
        tmp_path,
        active=True,
        hit_step=209,
        mpc_done=True,
        ball_unreachable=True,
        unsafe=False,
        total_steps=222,
        safe_steps=222,
    )
    assert payload["hit"]["type"] == "active"
    assert payload["episode"]["failure_reason"] is None


def test_safety_stop_takes_priority_over_ball_unreachable(tmp_path: Path) -> None:
    """② 安全停止优先：metrics["unsafe"] + ball_unreachable → safety_filter_stop。

    安全事实不得被不可达等其它信号覆盖（否则同一回合的安全性质被隐藏）。
    """
    payload = _call_summarize(
        tmp_path,
        active=False,
        mpc_done=False,
        ball_unreachable=True,
        unsafe=True,
        total_steps=12,
        safe_steps=11,
    )
    assert payload["episode"]["failure_reason"] == "safety_filter_stop"


def test_error_string_preserved_before_safety(tmp_path: Path) -> None:
    """运行期异常原样上报（优先级最高，不被安全/不可达改写）。"""
    payload = _call_summarize(
        tmp_path,
        error="RuntimeError: boom",
        unsafe=True,
        ball_unreachable=True,
    )
    assert payload["episode"]["failure_reason"] == "RuntimeError: boom"


def test_ball_unreachable_reported_when_not_active(tmp_path: Path) -> None:
    """③ 未命中/未完成时 ball_unreachable 仍如实上报。"""
    payload = _call_summarize(
        tmp_path,
        active=False,
        mpc_done=False,
        ball_unreachable=True,
        unsafe=False,
        total_steps=180,
        safe_steps=180,
    )
    assert payload["hit"]["type"] == "miss"
    assert payload["episode"]["failure_reason"] == "ball_unreachable"


def test_ball_state_unavailable_when_safe_steps_incomplete(tmp_path: Path) -> None:
    """④ safe_steps < total_steps → ball_state_unavailable（球状态不可得）。"""
    payload = _call_summarize(
        tmp_path,
        active=False,
        mpc_done=False,
        ball_unreachable=False,
        unsafe=False,
        total_steps=222,
        safe_steps=100,
    )
    assert payload["episode"]["failure_reason"] == "ball_state_unavailable"


def test_planning_failed_not_masked_by_active_completion(tmp_path: Path) -> None:
    """规划异常终止：active + mpc_done 也不得被汇总为正常收尾。"""
    payload = _call_summarize(
        tmp_path,
        active=True,
        hit_step=93,
        mpc_done=True,
        planning_failed=True,
        planning_error="solver failure: diverged",
        ball_unreachable=False,
        unsafe=False,
        total_steps=101,
        safe_steps=101,
    )
    assert payload["hit"]["type"] == "active"
    assert payload["episode"]["failure_reason"] == "planner_error"


def test_planning_failed_reported_without_hit(tmp_path: Path) -> None:
    """未命中且规划异常终止：如实上报 planner_error。"""
    payload = _call_summarize(
        tmp_path,
        active=False,
        mpc_done=False,
        planning_failed=True,
        planning_error="solver failure: diverged",
        total_steps=40,
        safe_steps=40,
    )
    assert payload["hit"]["type"] == "miss"
    assert payload["episode"]["failure_reason"] == "planner_error"


def test_max_steps_completion_is_none(tmp_path: Path) -> None:
    """⑤ 无命中但正常走完（到 max_steps）→ failure_reason=None（原语义保留）。"""
    payload = _call_summarize(
        tmp_path,
        active=False,
        mpc_done=False,
        ball_unreachable=False,
        unsafe=False,
        total_steps=900,
        safe_steps=900,
        max_steps=900,
    )
    assert payload["episode"]["failure_reason"] is None


def test_execution_stop_is_not_reported_as_safety_filter_stop(
    tmp_path: Path,
) -> None:
    """执行侧停止（unsafe=False, stop_reason="execution_stop"）不冒充安全拒绝。

    执行侧停止与安全滤波拒绝是两类执行事实：真实执行停止时违例步计入
    ``total_steps`` 但不计入 ``safe_steps``（``total_steps = safe_steps + 1``）。
    旧摘要没有 execution_stop 的专用分类，可能显示为
    ``ball_state_unavailable``；本用例只确认执行停止不会被误报为
    ``safety_filter_stop``，不把其最终分类（旧语义或未来修复后的语义）
    冻结为正确语义。
    """
    payload = _call_summarize(
        tmp_path,
        active=False,
        mpc_done=False,
        unsafe=False,
        stop_reason="execution_stop",
        total_steps=12,
        safe_steps=11,
    )
    assert payload["episode"]["failure_reason"] != "safety_filter_stop"
