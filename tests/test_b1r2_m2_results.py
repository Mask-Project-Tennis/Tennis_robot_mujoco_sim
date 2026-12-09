"""B1R2-M2 行为回归：V12 结果表达的两项旧 ``r1d_runner`` 兼容语义。

覆盖两个真实缺陷（不是只测 helper）：

1. ``metrics["r1d_artifact"]["hit"]["racket_face_speed"]`` 必须是**首个**
   球拍接触事件的拍面速度事实（``SimComponent.v_ee_at_hit``），不得用
   全回合最大值冒充；``max_racket_face_speed`` 仍保留全回合最大事实。
2. 真实 active 命中 + 控制器正常结束（``mpc_done``）的回合，命中后球飞离
   工作区导致的 ``ball_unreachable`` latch 不得把 ``failure_reason`` 误报为
   任务失败；但真实执行安全停止/异常仍保留为失败。

测试用 fake prep/assembly/execution 走真实 ``build_result``，不加载
MuJoCo 模型；配置用真实 ``configs/robots/r1d_right.yaml`` 解析（不刷新
任何冻结数值）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.robot.runtime_parameters import SceneParameters
from src.sim.configuration.types import ResolvedV12Config
from src.sim.episode.results import build_result
from src.sim.v12_config import resolve_v12_config

ROOT = Path(__file__).resolve().parents[1]

#: R1D 右臂 7 关节名（顺序即控制序；首段前缀决定 artifact side）。
_JOINT_NAMES = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
_NQ = 7
_NU = 7
_NX = 14
_FRAMES = 3
_DT = 0.005

#: 旧 stage3 右固定案例冻结的 at-hit 拍面速度（docs 历史报告值）。
_OLD_AT_HIT_FACE_SPEED = 1.4862879500077117
#: 与 at-hit 不同的全回合最大值，用于证明二者不再互相冒充。
_MAX_FACE_SPEED = 1.6


class _FakeBundle:
    """最小 R1D bundle 替身：只提供 build_result 读取的字段。"""

    def __init__(self) -> None:
        self.robot_id = "unitree_r1d"
        self.joint_names = _JOINT_NAMES
        self.init_q = np.zeros(_NQ, dtype=np.float64)
        self._ball_qpos_start = 0
        self._ball_qvel_start = 0
        self.physics_identity = None
        # 真实 R1D 必有模型 bundle：提供真实模板路径与最小场景参数，
        # 使 artifact 的输入哈希/场景快照走真实文件读取（不是伪造路径）。
        scene = SceneParameters(
            base_position=[-12.5, -0.8, 0.155],
            base_quaternion=[1.0, 0.0, 0.0, 0.0],
            torso_position=[-0.25, 0.0, 0.72],
            torso_half_size=[0.15, 0.20, 0.30],
        )
        self.robot_model_bundle = SimpleNamespace(
            parameters=SimpleNamespace(
                scene=scene, provisional_fields=["dt", "init_q"]
            ),
            profile=SimpleNamespace(
                model_path=ROOT / "src" / "robot" / "r1d_model_right.xml"
            ),
            dependency_manifest=(),
        )
        self.racket = None

    def reset(self) -> None:
        """build_result 重建拍心轨迹前调用；fake 无状态可重置。"""


class _FakeExecution:
    """最小 R1D 执行环境替身（仅 FK 访问与维度事实）。"""

    NQ = _NQ
    NU = _NU
    NX = _NX
    dt = _DT

    def __init__(self) -> None:
        self.data = SimpleNamespace(
            qpos=np.zeros(_NX, dtype=np.float64),
            qvel=np.zeros(_NX, dtype=np.float64),
        )
        self._last_state = np.zeros(_NQ, dtype=np.float64)

    def set_arm_state(self, state: np.ndarray) -> None:
        """记录最近一次臂状态（轨迹重建只用它做固定 FK 桩）。"""
        self._last_state = np.asarray(state, dtype=np.float64).copy()

    def update_kinematics(self) -> None:
        """fake 无 MuJoCo 数据，无需刷新。"""

    def get_ee_pos(self) -> np.ndarray:
        """固定拍心位置（只用于轨迹数组，不参与终止判定）。"""
        return np.array([0.10, 0.20, 1.00], dtype=np.float64)

    def get_ee_vel(self) -> np.ndarray:
        """固定零末端速度，使 vel_error 可由固定事实推出。"""
        return np.zeros(3, dtype=np.float64)

    def get_arm_state(self) -> np.ndarray:
        """返回零臂状态（结果构造前读取终态）。"""
        return np.zeros(_NQ, dtype=np.float64)


class _FakeSimComponent:
    """最小 SimComponent 替身：history + 接触/击球汇总事实。"""

    def __init__(
        self,
        *,
        active: bool = True,
        hit_step: int = 2,
        v_ee_at_hit: float | None = _OLD_AT_HIT_FACE_SPEED,
        max_racket_face_speed: float = _MAX_FACE_SPEED,
    ) -> None:
        self.X_history = [
            np.full(_NX, 0.01 * index, dtype=np.float64)
            for index in range(_FRAMES + 1)
        ]
        self.U_history = [np.zeros(_NU, dtype=np.float64) for _ in range(_FRAMES)]
        self.ball_pos_history = [
            np.array([0.30 - 0.01 * index, 0.0, 1.00], dtype=np.float64)
            for index in range(_FRAMES + 1)
        ]
        self.ball_vel_history = [
            np.array([0.0, -5.0 + 0.1 * index, 0.0], dtype=np.float64)
            for index in range(_FRAMES + 1)
        ]
        self.distances_history = [0.50 - 0.01 * index for index in range(_FRAMES)]
        self.normal_align_history = [0.90 for _ in range(_FRAMES)]
        self.ball_near_history = [True for _ in range(_FRAMES)]
        self.tube_ready_history = [True for _ in range(_FRAMES)]
        self.pos_error_history = [0.01 for _ in range(_FRAMES)]
        self.hit_step = hit_step
        self.p_ee_at_hit = (
            np.array([0.10, 0.20, 1.00], dtype=np.float64)
            if hit_step >= 0 else None
        )
        self.ball_pos_at_hit = (
            np.array([0.30, 0.0, 1.00], dtype=np.float64)
            if hit_step >= 0 else None
        )
        self.v_ee_at_hit = v_ee_at_hit
        self.active_contact = active
        self.passive_contact = False
        self.max_qdot_ratio = 0.10
        self.max_tcp_speed = 0.20
        self.max_racket_face_speed = max_racket_face_speed
        self.ball_out_speed = 5.0 if hit_step >= 0 else None
        self.ball_out_vy = 1.0 if hit_step >= 0 else None

    def contact_summary(self) -> dict[str, Any]:
        """返回与真实 ``SimComponent.contact_summary`` 同键的扁平事实。"""
        hit = self.hit_step >= 0
        return {
            "physical_hit": hit,
            "physical_hit_type": "active" if hit else "miss",
            "physical_hit_step": self.hit_step if hit else None,
            "legacy_hit": hit,
            "legacy_hit_type": "active" if hit else "miss",
            "legacy_hit_rule": "physical" if hit else "miss",
            "physical_hit_rule": "physical" if hit else "miss",
            "legacy_vs_physical_divergence": None,
            "contact_events": [],
        }


def _config() -> ResolvedV12Config:
    """解析真实 R1D 右臂配置（不加载 MuJoCo 模型、不运行回合）。"""
    return resolve_v12_config(
        argparse.Namespace(robot_config=ROOT / "configs" / "robots" / "r1d_right.yaml"),
        frozenset({"--robot-config"}),
    )


def _make_prep(config: ResolvedV12Config) -> SimpleNamespace:
    """构造 ``build_result`` 读取的最小 ``prep`` 替身（R1D）。"""
    return SimpleNamespace(
        config=config,
        bundle=_FakeBundle(),
        execution=_FakeExecution(),
        robot_id="unitree_r1d",
        dt=_DT,
        total_steps=_FRAMES,
        k_hit_total=2,
        p_hit=np.zeros(3, dtype=np.float64),
        v_ball_hit=np.zeros(3, dtype=np.float64),
        n_des_single=np.zeros(3, dtype=np.float64),
        d_follow=np.array([-1.0, 0.0, 0.0], dtype=np.float64),
        hit_direction_source="fixed",
        v_hit_at_contact=np.zeros(3, dtype=np.float64),
        ablation_mode="full",
        shoulder_pos=np.zeros(3, dtype=np.float64),
        shoulder_pos_source="model:right_shoulder_pitch_Link",
        workspace_center=np.array([-11.75, -0.9, 1.25], dtype=np.float64),
        p_racket_init=np.zeros(3, dtype=np.float64),
        p0=np.zeros(3, dtype=np.float64),
        v0=np.array([0.0, -5.0, 0.0], dtype=np.float64),
        p0_real=np.zeros(3, dtype=np.float64),
        v0_real=np.array([0.0, -5.0, 0.0], dtype=np.float64),
        ball_speed_perturb_value=None,
        always_collision_value=False,
        hit_window=None,
        is_position_mode=False,
        serve_cfg={"mode": "fixed", "ball_speed": None},
        objective_inputs=None,
    )


def _make_assembly(
    sim_component: _FakeSimComponent,
    *,
    ball_unreachable: bool = True,
) -> SimpleNamespace:
    """构造 ``build_result`` 读取的最小 ``assembly`` 替身（R1D）。"""
    return SimpleNamespace(
        sim_component=sim_component,
        recorder=None,
        mpc=SimpleNamespace(ball_unreachable=ball_unreachable),
        backend={"solver": "test"},
        ball_radius=0.033,
        racket_radius=0.12,
        proximity_margin=0.05,
        safety=None,
    )


def _run_metrics(*, mpc_done: bool = True, with_safety_stop: bool = False) -> dict[str, Any]:
    """构造一次命中后正常结束回合的 run_metrics；可叠加真实安全停止事实。"""
    metrics: dict[str, Any] = {
        "total_steps": _FRAMES,
        "safe_steps": _FRAMES,
        "mpc_done": mpc_done,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    if with_safety_stop:
        metrics["execution_stop_reason"] = "x_wall_violation"
        metrics["stop_reason"] = "execution_stop"
    return metrics


def _build_result(
    sim_component: _FakeSimComponent,
    *,
    run_metrics: dict[str, Any] | None = None,
    ball_unreachable: bool = True,
) -> Any:
    """用真实 ``build_result`` 构造 R1D 结果对象。"""
    config = _config()
    return build_result(
        prep=_make_prep(config),
        assembly=_make_assembly(
            sim_component, ball_unreachable=ball_unreachable
        ),
        run_metrics=run_metrics or _run_metrics(),
        x_current=np.zeros(_NX, dtype=np.float64),
        t_total_start=0.0,
        t_mpc_end=0.01,
        post_hit_steps=0,
        post_hit_skipped_reason=None,
        dump_trajectory=None,
        main_budget=900,
    )


def test_artifact_at_hit_face_speed_uses_contact_event_fact() -> None:
    """artifact.hit.racket_face_speed 用 v_ee_at_hit，不用全回合最大值。"""
    result = _build_result(_FakeSimComponent())

    artifact = result.metrics["r1d_artifact"]
    assert artifact["hit"]["racket_face_speed"] == _OLD_AT_HIT_FACE_SPEED
    # max 字段仍是全回合最大值，且与 at-hit 不同（防互相冒充）。
    assert artifact["metrics"]["max_racket_face_speed"] == pytest.approx(
        _MAX_FACE_SPEED
    )
    assert result.metrics["max_racket_face_speed"] == pytest.approx(
        _MAX_FACE_SPEED
    )
    # 结果对象自身 at-hit 事实同样来自接触事件字段。
    assert result.v_ee_at_hit == _OLD_AT_HIT_FACE_SPEED


def test_artifact_no_contact_keeps_face_speed_none_and_max() -> None:
    """未发生接触：hit 面速度如实为 None，max 仍保留全回合最大值。"""
    component = _FakeSimComponent(active=False, hit_step=-1, v_ee_at_hit=None)
    result = _build_result(component)

    artifact = result.metrics["r1d_artifact"]
    assert artifact["hit"]["type"] == "miss"
    assert artifact["hit"]["racket_face_speed"] is None
    assert artifact["metrics"]["max_racket_face_speed"] == pytest.approx(
        _MAX_FACE_SPEED
    )


def test_artifact_hit_without_contact_speed_stays_none() -> None:
    """已记录 hit_step 但缺 at-hit 速度事实时不得伪造最大值。"""
    component = _FakeSimComponent(hit_step=2, v_ee_at_hit=None)
    result = _build_result(component)

    artifact = result.metrics["r1d_artifact"]
    assert artifact["hit"]["racket_face_speed"] is None


def test_active_hit_done_with_ball_unreachable_is_not_failure() -> None:
    """active 命中 + mpc_done：命中后球不可达属正常收尾，不误报失败。"""
    result = _build_result(
        _FakeSimComponent(), run_metrics=_run_metrics(), ball_unreachable=True
    )

    assert result.metrics["failure_reason"] is None
    artifact = result.metrics["r1d_artifact"]
    assert artifact["episode"]["failure_reason"] is None


def test_active_hit_with_real_safety_stop_stays_failed() -> None:
    """真实执行安全停止优先：即使曾 active 命中仍保留失败原因。"""
    result = _build_result(
        _FakeSimComponent(),
        run_metrics=_run_metrics(with_safety_stop=True),
        ball_unreachable=True,
    )

    assert result.metrics["failure_reason"] == "x_wall_violation"
    assert result.metrics["r1d_artifact"]["episode"]["failure_reason"] == (
        "x_wall_violation"
    )
