"""R3-05 / R2-06 / R2-03：真实过滤器的独立克隆物理 oracle 与负向变异证明。

本文件不 mock 任何安全/物理能力：
- 执行环境为 ``build_r1d_environments`` 构造的真实 R1D 执行环境（含 runtime
  注入的关节阻尼/armature），并显式配置 torque / position 模式；
- 限值为 ``RobotLimits.from_runtime_parameters`` 的真实配置阈值
  （qdot_max/qddot_max/torque_max/max_tcp_speed 均不放大）；
- 过滤器为真实 ``PredictiveSafetyFilter``（timed braking continuation 契约），
  以只读 spy 子类记录其真实内部步进，不 mock ``strict_braking_check`` 的 True；
- 真实 ``RecoveryWindow.for_braking_continuation(n, T)`` 与真实
  ``SimComponent.prediction_facts``（active 相位携带真实 k_hit，其余 None）。

R3-05 的核心：**独立克隆 oracle**。预测器 trace 只作为"被比较对象"，不作为
行为决策输入。对每个被测场景：

1. 用 ``clone_prediction_environment`` 克隆真实执行环境，并在克隆中绑定真实
   ``SimComponent``（真实 MuJoCo 物理、真实接触/反弹/硬判定路径）；
2. 候选一步的控制由**克隆自身状态**按各相位原控制律重算：
   waiting=``SimComponent.wait_hold_control``；active=真实 accepted plan 行；
   policy_stop/planner_failure=``SimComponent.stop_braking_control``；
   recovery=``recovery.py::_hold_control``（原公式、runtime kp/kd）；
   再按过滤器层 1 的原始 ``apply_control_beta(..., 1.0)`` + ctrlrange 投影；
3. 续段 ``T-n-1`` 步逐步从克隆状态重算原制动律 ``stop_braking_control``
   （不做记录回放），并按 R1-06 事实：仅 active 候选步携带真实 k_hit，
   其余相位与续段 ``k_hit=None``；
4. 碰撞门控由克隆自身球/拍状态调用原 ``collision_gate_enabled`` 重算；
5. 接触/反弹/硬判定走克隆真实物理路径与真实 ``strict_braking_check``
   （独立 query 环境，k_hit_remaining=None，不放宽容差）；
6. 与预测器记录逐步逐位比较 q/dq、球 pos/vel、门控、首次接触/反弹、以及
   每步 strict 硬判定原因；不一致时报出首个差异步与关键值。

覆盖矩阵：
- ``test_real_filter_phase_candidate_and_braking_continuation_clone_oracle``：
  waiting/active/policy_stop/recovery × torque/position 的候选一步 + 制动续段；
- ``test_braking_continuation_first_contact_clone_oracle``：制动续段中首次接触与反弹；
- ``test_zero_tail_window_single_continuation``：zero-tail（T-n=1）与非法窗口；
- ``test_safety_boundary_pass_and_reject_adjacent``：真实阈值临界两侧通过/拒绝相邻；
- ``test_real_phase_switch_and_stale_window_fail_closed``：真实阶段切换
  （waiting→active accepted_plan 行→计划耗尽→policy_stop 制动续段）与旧窗口 fail-closed；
- ``test_negative_mutation_braking_control_detected_by_clone_oracle``：向预测器真实
  被使用的 ``_braking_control_for`` 注入 +0.001 rad，独立 oracle 必须报出首个差异步
  （同时验证未变异的基线场景通过、路径确实被使用，避免 Codex unused-path 探针误判）；
- ``test_run_timed_prepares_active_with_real_k_hit``：真实 EpisodeRunner.run_timed 的
  accepted_plan 边界在 filter 准备时为 active 且 k_hit 为真实值（R2-03）。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

import src.ilqt.components.predictive_safety as safety_module
from src.ilqt.components.execution_physics import (
    ActuatorGravityPolicy,
    collision_gate_enabled,
    refresh_kinematic_queries,
)
from src.ilqt.components.predictive_safety import (
    PredictiveSafetyFilter,
    RecoveryWindow,
    clone_prediction_environment,
)
from src.ilqt.components.sim_component import SimComponent
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.plan_timing import TimingExperimentSpec
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.robot_limits import strict_braking_check as _REAL_STRICT
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.tube_types import TubeConfig
from src.ilqt.utils import apply_control_beta
from src.perception.types import BallEstimate
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.env_factory import build_r1d_environments
from src.sim.episode.assembly import InitialResponse
from src.sim.episode.assessment.recovery import _hold_control
from src.sim.episode.post_hit import post_hit_hold_control
from src.sim.sim_config import load_sim_task_config

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASES = ("waiting", "active", "policy_stop", "recovery")
MODES = ("torque", "position")
FAR_BALL_POS = np.array([-6.0, 3.0, 2.5])
FAR_BALL_VEL = np.array([0.5, -0.2, -0.1])
NQ = 7
NU = 7
N_STEPS = 1
TOTAL_STEPS = 8
REAL_K_HIT = 6
# 真实 accepted plan 的有限行数：前两行被 active 相位消费，之后计划耗尽切换制动。
ACCEPTED_PLAN_LENGTH = 2
# 各相位候选控制律：planned=True 走 prepare+execute，False 走 execute_unplanned。
_UNPLANNED_CONTROL_SOURCES = {
    "waiting": "startup_hold",
    "policy_stop": "policy_stop",
    "planner_failure": "planner_failure",
}
_PLANNED_PHASES = frozenset({"active", "recovery"})


# ---------------------------------------------------------------------------
# 真实场景/环境/限值夹具
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_r1d() -> SimpleNamespace:
    """构造真实 R1D 执行环境（runtime 注入关节阻尼/armature）与场景参数。"""
    profile = load_robot_profile(REPO_ROOT / "configs" / "robots" / "r1d_right.yaml")
    parameters = load_runtime_parameters(
        REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_right.yaml", profile
    )
    task = load_sim_task_config(REPO_ROOT / "configs" / "r1d_sim_right.yaml", profile)
    environments = build_r1d_environments(profile, parameters, task)
    env = environments.execution
    # 执行环境由场景装配，这里取回同一 TennisSceneBundle 事实来源。
    scene = env._scene
    return SimpleNamespace(
        env=env, scene=scene, parameters=parameters, profile=profile, task=task
    )


def _configure_mode(env: Any, parameters: Any, mode: str) -> None:
    """按模式配置真实执行器的驱动方式并复位。"""
    if mode == "position":
        env.configure_actuator_mode(
            "position",
            np.asarray(parameters.kp, dtype=np.float64),
            np.asarray(parameters.kd, dtype=np.float64),
        )
        env.configure_feedforward(True)
    else:
        env.configure_actuator_mode("torque")
        env.configure_feedforward(False)
    env.reset()


def _prepare_case(
    real: SimpleNamespace,
    mode: str,
    *,
    qvel: np.ndarray | None = None,
    ball_pos: np.ndarray = FAR_BALL_POS,
    ball_vel: np.ndarray = FAR_BALL_VEL,
) -> np.ndarray:
    """把真实执行环境复位到统一初始态，返回冻结的 q_hold。"""
    env = real.env
    _configure_mode(env, real.parameters, mode)
    q = np.asarray(real.scene.robot.parameters.init_q, dtype=np.float64).copy()
    qd = np.zeros(NQ, dtype=np.float64) if qvel is None else np.asarray(qvel, dtype=np.float64)
    env.set_arm_state(np.concatenate([q, qd]))
    env.update_kinematics()
    env.set_ball_state(np.asarray(ball_pos, dtype=np.float64), np.asarray(ball_vel, dtype=np.float64))
    env.update_kinematics()
    return q


def _make_limits(real: SimpleNamespace) -> RobotLimits:
    """真实配置阈值（禁止放大 qdot/qddot 等上限）。"""
    return RobotLimits.from_runtime_parameters(
        real.scene.robot.parameters, real.env.control_range
    )


def _dof_indices(env: Any) -> tuple[int, ...]:
    """按绑定序取主动关节 dof 地址（恢复保持律需要）。"""
    joint_ids = np.asarray(env.model.actuator_trnid[:NU, 0], dtype=np.int64)
    return tuple(int(env.model.jnt_dofadr[int(j)]) for j in joint_ids)


def _recovery_hold_control(
    real: SimpleNamespace,
    mode: str,
    q_ref: np.ndarray,
    arm_state: np.ndarray,
    *,
    env: Any = None,
) -> np.ndarray:
    """调用 ``run_recovery_hold`` 使用的真实保持控制律（runtime kp/kd、q_ref 冻结）。

    ``env`` 缺省为 live 执行环境；独立克隆 oracle 会传入克隆环境以在克隆状态上
    重算同一公式（``_hold_control`` 依赖执行环境的 MjModel/MjData 做 RNE）。
    """
    execution = real.env if env is None else env
    prep = SimpleNamespace(
        is_position_mode=(mode == "position"),
        execution=execution,
        bundle=SimpleNamespace(
            hold_kp=np.asarray(real.parameters.kp, dtype=np.float64),
            hold_kd=np.asarray(real.parameters.kd, dtype=np.float64),
            active_dof_indices=_dof_indices(execution),
        ),
    )
    return np.asarray(
        _hold_control(
            prep=prep,
            q_ref=np.asarray(q_ref, dtype=np.float64),
            arm_state=np.asarray(arm_state, dtype=np.float64),
            nq=NQ,
            nu=NU,
        ),
        dtype=np.float64,
    )


def _make_component(
    real: SimpleNamespace,
    limits: RobotLimits,
    mode: str,
    *,
    physical_step: int = N_STEPS,
    env: Any = None,
) -> SimComponent:
    """真实 SimComponent（执行目标由各用例经 prepare_execution_step 交付）。"""
    execution = real.env if env is None else env
    component = SimComponent(
        env=execution,
        robot_limits=limits,
        init_q=np.asarray(real.scene.robot.parameters.init_q, dtype=np.float64).copy(),
        is_position_mode=(mode == "position"),
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=float(execution.dt),
        always_collision=False,
        ball_geom_id=real.scene.ball_geom_id,
        racket_geom_ids=tuple(real.scene.racket_geom_ids),
    )
    # 测试脚手架：把执行物理步计数放在指定边界（prepare 校验 n<=物理步）。
    component._physical_step = int(physical_step)
    component.enable_timed_phase_contract()
    return component


def _execution_target(k_hit: int = REAL_K_HIT) -> ExecutionTarget:
    """构造 accepted plan 的执行目标（数值与旧假 MPC 事实逐字一致）。"""
    return ExecutionTarget(
        k_hit=int(k_hit),
        p_hit=np.array([0.3, 0.0, 1.0], dtype=np.float64),
        n_des=np.array([1.0, 0.0, 0.0], dtype=np.float64),
    )


def _prepare_phase(
    component: SimComponent,
    phase: str,
    *,
    physical_step: int,
    k_hit: int = REAL_K_HIT,
) -> None:
    """在安全滤波前交付本步相位与执行目标（S2 唯一准备入口）。

    ACTIVE 携带真实 k_hit 的执行目标；等待/策略停止/规划失败/恢复相位
    显式交付 ``None``（执行端不回退到旧控制器窗口猜测）。
    """
    target = _execution_target(k_hit) if phase == "active" else None
    component.prepare_execution_step(
        target, phase=phase, physical_step=int(physical_step)
    )


def _tail_control_factory(real: SimpleNamespace, mode: str):
    """与 assembly._build_recovery_tail_control 同源的续段保持控制（真实 post_hit_hold_control）。"""
    env = real.env
    control_bounds = np.asarray(env.control_range, dtype=np.float64).copy()
    position = mode == "position"
    gravity_policy = None if position else ActuatorGravityPolicy()

    def _tail_control(arm_state: np.ndarray, *, env: Any = None) -> np.ndarray:
        policy_env = env if env is not None else env_outer
        gravity = None if position else gravity_policy(policy_env, arm_state)
        return post_hit_hold_control(
            np.asarray(arm_state, dtype=np.float64),
            is_position_mode=position,
            nq=NQ,
            control_bounds=control_bounds,
            gravity=gravity,
        )

    env_outer = env
    return _tail_control


class _RecordingFilter(PredictiveSafetyFilter):
    """只读 spy：记录真实过滤器内部候选/续段步进、事实与 strict 调用。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.trace: list[dict[str, Any]] = []
        self.groups: list[dict[str, Any]] = []
        self.facts_log: list[dict[str, Any]] = []
        self.strict_log: list[dict[str, Any]] = []

    def filter(self, u_cmd: np.ndarray, arm_state: np.ndarray):
        facts = self._prediction_facts()
        self.facts_log.append(
            {"k_hit": facts.k_hit, "step": int(facts.step), "ball_was_hit": bool(facts.ball_was_hit)}
        )
        return super().filter(u_cmd, arm_state)

    def _evaluate_candidate(self, u_try, arm_state, ws, window):
        group = {
            "trace_start": len(self.trace),
            "strict_start": len(self.strict_log),
            "safe": None,
            "reason": None,
        }
        self.groups.append(group)
        passed, reason = super()._evaluate_candidate(u_try, arm_state, ws, window)
        group["safe"] = bool(passed)
        group["reason"] = str(reason)
        group["trace_end"] = len(self.trace)
        group["strict_end"] = len(self.strict_log)
        return passed, reason

    def _advance_main_step(self, ws, u_try, *, index, ball_pre, enable_collision=None):
        enable = (
            self._gate_for_index(ws, index)
            if enable_collision is None
            else bool(enable_collision)
        )
        x_prev = np.asarray(ws.env.get_arm_state(), dtype=np.float64).copy()
        u_copy = np.asarray(u_try, dtype=np.float64).copy()
        ball_pre_copy = np.asarray(ball_pre, dtype=np.float64).copy()
        x_next = super()._advance_main_step(
            ws, u_try, index=index, ball_pre=ball_pre, enable_collision=enable_collision
        )
        self.trace.append(
            {
                "kind": "main",
                "index": int(index),
                "u": u_copy,
                "enable": bool(enable),
                "x_prev": x_prev,
                "ball_pre": ball_pre_copy,
                "x_next": np.asarray(x_next, dtype=np.float64).copy(),
                "ball_p1": np.asarray(ws.env.get_ball_pos(), dtype=np.float64).copy(),
                "ball_v1": np.asarray(ws.ball_velocity(), dtype=np.float64).copy(),
                "hit_after": bool(ws.ball_was_hit),
            }
        )
        return x_next


def _make_filter(
    real: SimpleNamespace,
    limits: RobotLimits,
    mode: str,
    *,
    require_window: bool = True,
    filter_cls: type[_RecordingFilter] | None = None,
) -> _RecordingFilter:
    """真实 PredictiveSafetyFilter（X 墙关闭，其余按装配语义：真实续段保持控制）。"""
    env = real.env
    cls = _RecordingFilter if filter_cls is None else filter_cls
    return cls(
        env=env,
        robot_limits=limits,
        is_position_mode=(mode == "position"),
        arm_nq=NQ,
        enable_x_wall=False,
        contact_checker=None,
        recovery_tail_control=_tail_control_factory(real, mode),
        require_recovery_window=require_window,
        gravity_control=None if mode == "position" else ActuatorGravityPolicy(),
    )


def _bind_filter(component: SimComponent, filt: _RecordingFilter) -> None:
    filt.bind_execution_physics(component)
    filt.set_timed_braking_continuation(True)


def _install_strict_recorder(filt: _RecordingFilter, monkeypatch: pytest.MonkeyPatch) -> None:
    """包装真实 strict_braking_check：记录输入与真实判定结果，不改变判定。"""

    def recorded(x_prev, x_next, u_try, limits, dt, k_hit_remaining=99, env=None, actuator_mode=0):
        reason = _REAL_STRICT(
            x_prev,
            x_next,
            u_try,
            limits,
            dt,
            k_hit_remaining=k_hit_remaining,
            env=env,
            actuator_mode=actuator_mode,
        )
        filt.strict_log.append(
            {
                "x_prev": np.asarray(x_prev, dtype=np.float64).copy(),
                "x_next": np.asarray(x_next, dtype=np.float64).copy(),
                "u": np.asarray(u_try, dtype=np.float64).copy(),
                "k_hit_remaining": k_hit_remaining,
                "actuator_mode": int(actuator_mode),
                "reason": reason,
            }
        )
        return reason

    monkeypatch.setattr(safety_module, "strict_braking_check", recorded)


# ---------------------------------------------------------------------------
# 真实控制律来源（场景给定；不作为 oracle 行为决策的"记录值输入"）
# ---------------------------------------------------------------------------


def _accepted_plan_rows(mode: str, q_hold: np.ndarray) -> list[np.ndarray]:
    """构造真实有限 accepted plan 控制行（逐行独立、可被 active 相位消费）。

    position 模式：目标角=保持角+小偏置（行本身是位置目标）；
    torque 模式：小力矩偏置。两模式都保持远球、低速、limit 内，
    使真实 strict/tcp 检查有意义但安全（不放大任何限值）。
    """
    if mode == "position":
        offsets = np.array([1.0e-3, -5.0e-4, 4.0e-4, -3.0e-4, 2.0e-4, -1.0e-4, 5.0e-4])
        base = np.asarray(q_hold, dtype=np.float64).copy()
        return [base + offsets * float(index + 1) for index in range(ACCEPTED_PLAN_LENGTH)]
    torques = np.array([2.0e-3, -1.0e-3, 5.0e-4, -5.0e-4, 3.0e-4, -2.0e-4, 1.0e-3])
    return [torques * float(index + 1) for index in range(ACCEPTED_PLAN_LENGTH)]


def _phase_candidate_control(
    component: SimComponent,
    real: SimpleNamespace,
    mode: str,
    phase: str,
    q_hold: np.ndarray,
    plan_row: np.ndarray | None,
) -> np.ndarray:
    """按相位取真实执行控制律（filter 的输入 u_cmd）：
    - waiting：``SimComponent.wait_hold_control``（startup/wait 保持）；
    - active：真实 accepted plan 的有限行（有限计划来源）；
    - policy_stop / planner_failure：``SimComponent.stop_braking_control``（既有制动律）；
    - recovery：``run_recovery_hold`` 使用的 ``_hold_control``（runtime kp/kd、q_ref 冻结）。
    """
    arm_state = np.asarray(component.get_arm_state(), dtype=np.float64).copy()
    if phase == "waiting":
        return np.asarray(component.wait_hold_control(arm_state, q_hold=q_hold), dtype=np.float64)
    if phase == "active":
        if plan_row is None:
            raise AssertionError("active 相位必须提供真实 accepted plan 行")
        return np.asarray(plan_row, dtype=np.float64).copy()
    if phase in ("policy_stop", "planner_failure"):
        return np.asarray(component.stop_braking_control(arm_state), dtype=np.float64)
    if phase == "recovery":
        # q_ref 在恢复入口冻结；这里给 q_hold 一个固定小偏差以体现"固定参考"语义。
        return _recovery_hold_control(
            real, mode, np.asarray(q_hold, dtype=np.float64) + 0.005, arm_state
        )
    raise AssertionError(f"未知相位: {phase}")


# ---------------------------------------------------------------------------
# 独立克隆物理 oracle（R3-05 核心）
# ---------------------------------------------------------------------------


class _CloneOracle:
    """独立克隆执行 oracle：行为决策全部从克隆自身状态由原控制律/原物理重算。

    预测器 trace 只被本类作为"被比较对象"接收，不作为控制/门控/物理输入。
    """

    def __init__(
        self,
        real: SimpleNamespace,
        mode: str,
        limits: RobotLimits,
        *,
        start_physical_step: int,
    ) -> None:
        self._real = real
        self._mode = str(mode)
        self._limits = limits
        self._start_physical_step = int(start_physical_step)
        # 1) 独立克隆执行环境（观测/估计/observer 已剥离，只保留真实物理）。
        self._env = clone_prediction_environment(real.env)
        # 2) 真实执行器绑定克隆环境（构造不 reset，不破坏克隆初始态）。
        self._component = _make_component(
            real,
            limits,
            mode,
            env=self._env,
            physical_step=self._start_physical_step,
        )
        # 3) 独立 query 环境：仅用于真实 strict_braking_check 的 TCP 查询。
        self._query_env = clone_prediction_environment(real.env)
        # 4) 克隆入口数据快照：续段预演从同一入口态重新起步（与预测器 ws.reset 同义）。
        self._snapshot = mujoco.MjData(self._env.model)
        mujoco.mj_copyData(self._snapshot, self._env.model, self._env.data)
        self._control_range = np.asarray(self._env.control_range, dtype=np.float64).copy()

    # -- 入口重置 ---------------------------------------------------------
    def reset(self) -> np.ndarray:
        """把克隆恢复到过滤器入口态（臂 + 球 + 碰撞门控事实）。"""
        mujoco.mj_copyData(self._env.data, self._env.model, self._snapshot)
        self._env.set_arm_collision(True)
        for name in ("_cached_ball_state", "_jacp_cache", "_jacr_cache"):
            setattr(self._env, name, None)
        self._component.ball_was_hit = False
        self._component._physical_step = self._start_physical_step
        self._component._prepared_step_phase = None
        self._component._prepared_physical_step = None
        self._component._prepared_target = None
        refresh_kinematic_queries(self._env)
        return np.asarray(self._env.get_arm_state(), dtype=np.float64).copy()

    # -- 原控制律（克隆状态重算） -----------------------------------------
    def _project_candidate(self, raw: np.ndarray, arm_state: np.ndarray) -> np.ndarray:
        """过滤器层 1 的原始投影：apply_control_beta(beta=1) + ctrlrange 裁剪。"""
        q = np.asarray(arm_state, dtype=np.float64)[:NQ].copy()
        projected = np.asarray(
            apply_control_beta(
                np.asarray(raw, dtype=np.float64), q, 1.0, self._mode == "position"
            ),
            dtype=np.float64,
        )
        return np.clip(projected, self._control_range[:, 0], self._control_range[:, 1])

    def candidate_control(
        self, phase: str, q_hold: np.ndarray, plan_row: np.ndarray | None
    ) -> np.ndarray:
        """在克隆状态上按相位原控制律重算候选控制（不读预测器记录控制向量）。"""
        arm_state = np.asarray(self._env.get_arm_state(), dtype=np.float64).copy()
        if phase == "waiting":
            raw = self._component.wait_hold_control(arm_state, q_hold=q_hold)
        elif phase == "active":
            if plan_row is None:
                raise AssertionError("active 相位必须提供真实 accepted plan 行")
            raw = np.asarray(plan_row, dtype=np.float64)
        elif phase in ("policy_stop", "planner_failure"):
            raw = self._component.stop_braking_control(arm_state)
        elif phase == "recovery":
            raw = _recovery_hold_control(
                self._real,
                self._mode,
                np.asarray(q_hold, dtype=np.float64) + 0.005,
                arm_state,
                env=self._env,
            )
        else:
            raise AssertionError(f"未知相位: {phase}")
        return self._project_candidate(np.asarray(raw, dtype=np.float64), arm_state)

    def braking_control(self) -> np.ndarray:
        """续段每步原制动律：从克隆当前状态调用 ``stop_braking_control``。"""
        arm_state = np.asarray(self._env.get_arm_state(), dtype=np.float64).copy()
        raw = np.asarray(self._component.stop_braking_control(arm_state), dtype=np.float64)
        return np.clip(raw, self._control_range[:, 0], self._control_range[:, 1])

    # -- 原门控（克隆自身球/拍状态） ---------------------------------------
    def _gate(self, k_hit: int | None) -> bool:
        """碰撞门控：克隆自身球/拍状态 + 原 ``collision_gate_enabled``。"""
        refresh_kinematic_queries(self._env)
        distance = float(
            np.linalg.norm(
                np.asarray(self._env.get_ee_pos(), dtype=np.float64)
                - np.asarray(self._env.get_ball_pos(), dtype=np.float64)
            )
        )
        return bool(
            collision_gate_enabled(
                ball_was_hit=bool(self._component.ball_was_hit),
                always_collision=False,
                k_hit=k_hit,
                distance=distance,
            )
        )

    # -- 一步真实物理 + 真实硬判定 -----------------------------------------
    def _advance(
        self,
        u_cmd: np.ndarray,
        *,
        phase: str,
        k_hit: int | None,
        planned: bool,
    ) -> dict[str, Any]:
        """在克隆中执行真实一步，并独立重算门控与真实 strict 硬判定。"""
        self._env_prev = np.asarray(self._env.get_arm_state(), dtype=np.float64).copy()
        enable = self._gate(k_hit)
        physical_step = int(self._component._physical_step)
        u = np.asarray(u_cmd, dtype=np.float64).copy()
        if planned:
            target = (
                _execution_target(int(k_hit)) if phase == "active" else None
            )
            self._component.prepare_execution_step(
                target, phase=phase, physical_step=physical_step
            )
            self._component.execute(u)
        else:
            self._component.execute_unplanned(
                u,
                control_source=_UNPLANNED_CONTROL_SOURCES[phase],
                physical_step=physical_step,
            )
        x_next = np.asarray(self._env.get_arm_state(), dtype=np.float64).copy()
        ball_p1 = np.asarray(self._env.get_ball_pos(), dtype=np.float64).copy()
        ball_v1 = np.asarray(self._env.get_ball_vel(), dtype=np.float64).copy()
        hit_after = bool(self._component.ball_was_hit)
        # 真实硬判定：独立 query 环境、timed 契约 k_hit_remaining=None（不放宽容差）。
        strict_reason = _REAL_STRICT(
            self._env_prev,
            x_next,
            u,
            self._limits,
            float(self._env.dt),
            k_hit_remaining=None,
            env=self._query_env,
            actuator_mode=int(self._env.actuator_mode),
        )
        return {
            "u": u,
            "enable": enable,
            "x_prev": self._env_prev,
            "x_next": x_next,
            "ball_p1": ball_p1,
            "ball_v1": ball_v1,
            "hit_after": hit_after,
            "strict": strict_reason,
            "physical_step": physical_step,
        }

    # -- 两个 replay 原语 ---------------------------------------------------
    @staticmethod
    def _phase_k_hit(phase: str) -> int | None:
        return REAL_K_HIT if phase == "active" else None

    def replay_candidate(
        self, phase: str, q_hold: np.ndarray, plan_row: np.ndarray | None
    ) -> dict[str, Any]:
        """独立重算并执行候选一步（从过滤器入口态起）。"""
        self.reset()
        u = self.candidate_control(phase, q_hold, plan_row)
        return self._advance(
            u,
            phase=phase,
            k_hit=self._phase_k_hit(phase),
            planned=phase in _PLANNED_PHASES,
        )

    def replay_continuation(
        self,
        phase: str,
        q_hold: np.ndarray,
        plan_row: np.ndarray | None,
        window: RecoveryWindow,
    ) -> list[dict[str, Any]]:
        """独立重算有限制动续段：候选一步 + 其后 T-n-1 步原制动律。"""
        steps = [self.replay_candidate(phase, q_hold, plan_row)]
        for _ in range(1, int(window.remaining_main_steps)):
            steps.append(
                self._advance(
                    self.braking_control(),
                    phase="policy_stop",
                    k_hit=None,
                    planned=False,
                )
            )
        return steps


# ---------------------------------------------------------------------------
# 逐位比较协议：预测器记录 vs 独立克隆 oracle
# ---------------------------------------------------------------------------

_STEP_FIELDS = ("u", "enable", "x_prev", "x_next", "ball_p1", "ball_v1", "hit_after")
_BOOL_FIELDS = frozenset({"enable", "hit_after"})


def _step_mismatches(
    recorded_steps: list[dict[str, Any]], oracle_steps: list[dict[str, Any]]
) -> list[tuple[int, str, Any, Any]]:
    """逐步逐字段比较，返回 [(step_index, field, predictor_value, oracle_value)]。"""
    mismatches: list[tuple[int, str, Any, Any]] = []
    for index, (recorded, oracle) in enumerate(zip(recorded_steps, oracle_steps)):
        for field in _STEP_FIELDS:
            expected = recorded[field]
            actual = oracle[field]
            if field in _BOOL_FIELDS:
                if bool(actual) != bool(expected):
                    mismatches.append((index, field, bool(expected), bool(actual)))
                continue
            expected_array = np.asarray(expected, dtype=np.float64)
            actual_array = np.asarray(actual, dtype=np.float64)
            if expected_array.shape != actual_array.shape or not np.array_equal(
                expected_array, actual_array
            ):
                mismatches.append((index, field, expected_array.copy(), actual_array.copy()))
    return mismatches


def _format_mismatch(recorded: Any, oracle: Any) -> str:
    recorded_array = np.asarray(recorded, dtype=np.float64)
    oracle_array = np.asarray(oracle, dtype=np.float64)
    if recorded_array.shape != oracle_array.shape:
        return f"shape {recorded_array.shape} != {oracle_array.shape}"
    delta = float(np.max(np.abs(recorded_array - oracle_array)))
    return (
        f"predictor={recorded_array.tolist()} oracle={oracle_array.tolist()} "
        f"max_abs_delta={delta:.3e}"
    )


def _assert_clone_oracle_matches(
    recorded_steps: list[dict[str, Any]],
    recorded_strict: list[dict[str, Any]],
    oracle_steps: list[dict[str, Any]],
    *,
    context: str,
) -> None:
    """断言独立克隆 oracle 与预测器记录逐步逐位一致（不放宽容差）。"""
    assert len(recorded_steps) == len(oracle_steps), (
        f"{context}: 步数不一致 predictor={len(recorded_steps)} oracle={len(oracle_steps)}"
    )
    mismatches = _step_mismatches(recorded_steps, oracle_steps)
    if mismatches:
        index, field, expected, actual = mismatches[0]
        raise AssertionError(
            f"{context}: 独立克隆 oracle 检出首个差异 step={index} field={field}: "
            f"{_format_mismatch(expected, actual)}; 差异总数={len(mismatches)}"
        )
    assert len(recorded_strict) == len(oracle_steps), (
        f"{context}: strict 记录数不一致 predictor={len(recorded_strict)} "
        f"oracle={len(oracle_steps)}"
    )
    for index, (event, oracle_step) in enumerate(zip(recorded_strict, oracle_steps)):
        if event["k_hit_remaining"] is not None:
            raise AssertionError(
                f"{context}: timed braking continuation 下不得使用击球窗口豁免 "
                f"step={index} k_hit_remaining={event['k_hit_remaining']}"
            )
        if event["reason"] != oracle_step["strict"]:
            raise AssertionError(
                f"{context}: 独立克隆 oracle 硬判定差异 step={index}: "
                f"predictor={event['reason']} oracle={oracle_step['strict']}"
            )


def _verify_group_with_clone_oracle(
    real: SimpleNamespace,
    limits: RobotLimits,
    mode: str,
    phase: str,
    q_hold: np.ndarray,
    plan_row: np.ndarray | None,
    window: RecoveryWindow,
    recorded_steps: list[dict[str, Any]],
    recorded_strict: list[dict[str, Any]],
    *,
    context: str,
) -> None:
    """对一组（候选一步 + 续段）做候选/续段两段独立克隆 oracle 对照。"""
    assert recorded_steps, f"{context}: 没有真实候选步进记录"
    candidate_oracle = _CloneOracle(
        real, mode, limits, start_physical_step=int(window.physical_step)
    )
    candidate_steps = [candidate_oracle.replay_candidate(phase, q_hold, plan_row)]
    _assert_clone_oracle_matches(
        recorded_steps[0:1],
        recorded_strict[0:1],
        candidate_steps,
        context=f"{context}/candidate",
    )
    continuation_oracle = _CloneOracle(
        real, mode, limits, start_physical_step=int(window.physical_step)
    )
    continuation_steps = continuation_oracle.replay_continuation(
        phase, q_hold, plan_row, window
    )
    _assert_clone_oracle_matches(
        recorded_steps[1:],
        recorded_strict[1:],
        continuation_steps,
        context=f"{context}/continuation",
    )
    # 有限恢复预演会 ws.reset() 后从候选控制重新起步：续段首步与候选步同源。
    np.testing.assert_array_equal(candidate_steps[0]["x_next"], continuation_steps[0]["x_next"])
    np.testing.assert_array_equal(
        candidate_steps[0]["ball_p1"], continuation_steps[0]["ball_p1"]
    )
    np.testing.assert_array_equal(
        candidate_steps[0]["ball_v1"], continuation_steps[0]["ball_v1"]
    )


# ---------------------------------------------------------------------------
# 用例 1：四阶段 × 两模式，候选一步 + 既有制动到 T 的独立克隆对照
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("phase", PHASES)
def test_real_filter_phase_candidate_and_braking_continuation_clone_oracle(
    real_r1d: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, mode: str, phase: str
) -> None:
    """真实 filter 四阶段两模式的候选一步与后续制动续段由独立克隆重算并逐步对照。"""
    q_hold = _prepare_case(real_r1d, mode)
    limits = _make_limits(real_r1d)
    plan_row = _accepted_plan_rows(mode, q_hold)[0]

    component = _make_component(real_r1d, limits, mode, physical_step=N_STEPS)
    _prepare_phase(component, phase, physical_step=N_STEPS)
    arm_state = component.get_arm_state()
    u_cmd = _phase_candidate_control(component, real_r1d, mode, phase, q_hold, plan_row)

    filt = _make_filter(real_r1d, limits, mode)
    _bind_filter(component, filt)
    _install_strict_recorder(filt, monkeypatch)
    window = RecoveryWindow.for_braking_continuation(
        physical_step=N_STEPS, total_steps=TOTAL_STEPS
    )
    assert window.remaining_main_steps == TOTAL_STEPS - N_STEPS
    assert window.remaining_post_hit_steps == 0
    filt.set_recovery_window(window)

    live_arm = np.asarray(real_r1d.env.get_arm_state(), dtype=np.float64).copy()
    live_ball = np.asarray(real_r1d.env.get_ball_state()[0], dtype=np.float64).copy()
    _safe_u, safe = filt.filter(u_cmd, arm_state)
    assert safe is True, f"真实配置下 {mode}/{phase} 候选应通过: {filt.last_stop_reason}"
    assert filt.last_stop_reason is None

    # 预测/过滤不得写坏 live 执行环境。
    np.testing.assert_array_equal(
        np.asarray(real_r1d.env.get_arm_state(), dtype=np.float64), live_arm
    )
    np.testing.assert_array_equal(
        np.asarray(real_r1d.env.get_ball_state()[0], dtype=np.float64), live_ball
    )

    # 相位事实：active 携带真实 k_hit，其余相位 None（真实 SimComponent.prediction_facts）。
    assert len(filt.facts_log) == 1
    facts = filt.facts_log[0]
    assert facts["step"] == N_STEPS
    assert facts["ball_was_hit"] is False
    expected_k_hit = REAL_K_HIT if phase == "active" else None
    assert facts["k_hit"] == expected_k_hit

    # 候选一步 + 后续 T-n 步既有制动。
    assert len(filt.trace) == 1 + (TOTAL_STEPS - N_STEPS)
    assert len(filt.strict_log) == len(filt.trace)
    candidate = filt.trace[0]
    continuation = filt.trace[1:]
    assert candidate["kind"] == "main" and candidate["index"] == 0
    np.testing.assert_array_equal(candidate["x_prev"], live_arm)
    np.testing.assert_array_equal(continuation[0]["x_prev"], candidate["x_prev"])
    # 候选步与续段首步从同一初始态出发、同一候选控制与门控 → 预测轨迹必须逐位一致。
    np.testing.assert_array_equal(continuation[0]["u"], candidate["u"])
    np.testing.assert_array_equal(candidate["x_next"], continuation[0]["x_next"])
    np.testing.assert_array_equal(candidate["ball_v1"], continuation[0]["ball_v1"])

    # 远球场景无接触：门控允许；k_hit<=10/None 通道恒允许，且无击球反弹。
    assert all(rec["enable"] is True for rec in filt.trace)
    assert all(rec["hit_after"] is False for rec in filt.trace)

    # timed braking continuation：所有 strict 判定不得使用击球窗口豁免。
    assert all(event["k_hit_remaining"] is None for event in filt.strict_log)

    # R3-05：独立克隆 oracle 重算候选与续段，逐步逐位对照（含门控/硬判定）。
    _verify_group_with_clone_oracle(
        real_r1d,
        limits,
        mode,
        phase,
        q_hold,
        plan_row,
        window,
        filt.trace,
        filt.strict_log,
        context=f"{mode}/{phase}",
    )


# ---------------------------------------------------------------------------
# 用例 2：制动续段中首次接触（预测接触 + 克隆独立复现反弹）
# ---------------------------------------------------------------------------


def test_braking_continuation_first_contact_clone_oracle(
    real_r1d: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """position 模式下把球放到拍面前方，验证续段首次接触与反弹由克隆独立复现。"""
    mode = "position"
    q_hold = _prepare_case(real_r1d, mode)
    env = real_r1d.env
    ee_pos = np.asarray(env.get_ee_pos(), dtype=np.float64).copy()
    ee_normal = np.asarray(env.get_ee_normal(), dtype=np.float64).copy()
    env.set_ball_state(ee_pos + ee_normal * 0.06, -ee_normal * 2.0)
    env.update_kinematics()

    limits = _make_limits(real_r1d)
    component = _make_component(real_r1d, limits, mode, physical_step=N_STEPS)
    _prepare_phase(component, "waiting", physical_step=N_STEPS)
    arm_state = component.get_arm_state()
    u_cmd = np.asarray(component.wait_hold_control(arm_state, q_hold=q_hold), dtype=np.float64)

    filt = _make_filter(real_r1d, limits, mode)
    _bind_filter(component, filt)
    _install_strict_recorder(filt, monkeypatch)
    window = RecoveryWindow.for_braking_continuation(
        physical_step=N_STEPS, total_steps=TOTAL_STEPS
    )
    filt.set_recovery_window(window)
    _safe_u, safe = filt.filter(u_cmd, arm_state)
    assert safe is True, f"近球场景候选应通过: {filt.last_stop_reason}"

    hits = [bool(rec["hit_after"]) for rec in filt.trace]
    assert True in hits, "续段预测没有检测到球—拍接触"
    first_hit = hits.index(True)
    assert 1 <= first_hit < len(filt.trace), "首次接触必须发生在候选步之后的制动续段"
    hit_step = filt.trace[first_hit]
    previous = filt.trace[first_hit - 1]
    # 反弹事实：命中步之前的球速与命中后球速不同。
    assert not np.array_equal(hit_step["ball_v1"], hit_step["ball_pre"])
    assert not np.array_equal(hit_step["ball_v1"], previous["ball_v1"])
    # 命中后后续步不得再次触发换速（ball_was_hit 锁存）。
    assert all(bool(rec["hit_after"]) for rec in filt.trace[first_hit:])

    # 克隆 oracle 必须独立复现同一首次接触步与反弹后球速（逐位）。
    _verify_group_with_clone_oracle(
        real_r1d,
        limits,
        mode,
        "waiting",
        q_hold,
        None,
        window,
        filt.trace,
        filt.strict_log,
        context="first-contact",
    )


# ---------------------------------------------------------------------------
# 用例 3：zero-tail（T-n=1）与非法窗口
# ---------------------------------------------------------------------------


def test_zero_tail_window_single_continuation(
    real_r1d: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-n=1 时续段只剩单步（候选本身），并验证 T<=n 的非法窗口拒绝。"""
    mode = "position"
    q_hold = _prepare_case(real_r1d, mode)
    limits = _make_limits(real_r1d)
    component = _make_component(real_r1d, limits, mode, physical_step=N_STEPS)
    _prepare_phase(component, "waiting", physical_step=N_STEPS)
    arm_state = component.get_arm_state()
    u_cmd = np.asarray(component.wait_hold_control(arm_state, q_hold=q_hold), dtype=np.float64)

    window = RecoveryWindow.for_braking_continuation(
        physical_step=N_STEPS, total_steps=N_STEPS + 1
    )
    assert window.remaining_main_steps == 1
    assert window.remaining_post_hit_steps == 0
    with pytest.raises(ValueError):
        RecoveryWindow.for_braking_continuation(physical_step=N_STEPS, total_steps=N_STEPS)

    filt = _make_filter(real_r1d, limits, mode)
    _bind_filter(component, filt)
    _install_strict_recorder(filt, monkeypatch)
    filt.set_recovery_window(window)
    _safe_u, safe = filt.filter(u_cmd, arm_state)
    assert safe is True
    assert len(filt.trace) == 2  # 候选预测一步 + 续段单步（复用候选控制）
    assert len(filt.strict_log) == 2
    assert window.remaining_main_steps == 1 and len(filt.trace[1:]) == 1
    _verify_group_with_clone_oracle(
        real_r1d,
        limits,
        mode,
        "waiting",
        q_hold,
        None,
        window,
        filt.trace,
        filt.strict_log,
        context="zero-tail",
    )


# ---------------------------------------------------------------------------
# 用例 4：真实阈值下安全临界两侧（同控制小扰动 → pass/reject 相邻）
# ---------------------------------------------------------------------------


def test_safety_boundary_pass_and_reject_adjacent(
    real_r1d: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真实 q 上限临界：同一真实制动控制，状态小扰动得到相邻 pass/reject。

    真实 ``strict_braking_check`` 先检查 q 上下界。取 R1D 第 6 关节（小惯性、
    TCP 杠杆 0.0486 m，q_upper 由 runtime 配置给出）在真实上界两侧各约
    5e-4~1e-4 rad，同一 ``stop_braking_control``（policy_stop 相位真实候选律）
    下界内一侧通过、界外一侧被真实阈值拒绝（原因 ``q upper bound violated,
    joint=6``），不放大任何限值；两侧都由独立克隆 oracle 复核。
    """
    mode = "torque"
    _prepare_case(real_r1d, mode)
    limits = _make_limits(real_r1d)
    joint = 6
    upper = float(limits.q_upper[joint])
    offsets = (-5e-4, 1e-4)
    init_q = np.asarray(real_r1d.scene.robot.parameters.init_q, dtype=np.float64).copy()

    def run_at(offset: float) -> tuple[SimComponent, _RecordingFilter, bool, str | None]:
        env = real_r1d.env
        q = init_q.copy()
        q[joint] = upper + float(offset)
        env.set_arm_state(np.concatenate([q, np.zeros(NQ, dtype=np.float64)]))
        env.update_kinematics()
        env.set_ball_state(FAR_BALL_POS, FAR_BALL_VEL)
        env.update_kinematics()
        phase = "policy_stop"
        component = _make_component(real_r1d, limits, mode, physical_step=N_STEPS)
        _prepare_phase(component, phase, physical_step=N_STEPS)
        arm_state = component.get_arm_state()
        u_cmd = np.asarray(component.stop_braking_control(arm_state), dtype=np.float64)
        filt = _make_filter(real_r1d, limits, mode)
        _bind_filter(component, filt)
        _install_strict_recorder(filt, monkeypatch)
        filt.set_recovery_window(
            RecoveryWindow.for_braking_continuation(
                physical_step=N_STEPS, total_steps=N_STEPS + 1
            )
        )
        _, safe = filt.filter(u_cmd, arm_state)
        return component, filt, bool(safe), filt.last_stop_reason

    inside = run_at(offsets[0])
    assert inside[3] is None
    assert inside[2] is True, "真实上界内的小扰动必须通过完整验证"
    assert inside[1].trace and inside[1].groups and inside[1].groups[0]["safe"] is True
    _verify_group_with_clone_oracle(
        real_r1d,
        limits,
        mode,
        "policy_stop",
        init_q,
        None,
        RecoveryWindow.for_braking_continuation(
            physical_step=N_STEPS, total_steps=N_STEPS + 1
        ),
        inside[1].trace,
        inside[1].strict_log,
        context="boundary-inside",
    )

    outside = run_at(offsets[1])
    assert outside[2] is False, "真实上界外的小扰动必须被拒绝"
    reason = str(outside[3] or "")
    assert f"q upper bound violated, joint={joint}" in reason, reason
    assert abs(offsets[1] - offsets[0]) <= 1e-3, "两侧仅相差真实限界上的小幅状态扰动"
    # 界外首个候选（真实 u_xsafe）由独立克隆 oracle 复核真实 hard 判定原因。
    assert outside[1].trace, "界外也必须产生真实候选预测记录"
    assert outside[1].strict_log, "界外也必须产生真实 strict 记录"
    outside_oracle = _CloneOracle(real_r1d, mode, limits, start_physical_step=N_STEPS)
    outside_candidate = [outside_oracle.replay_candidate("policy_stop", init_q, None)]
    _assert_clone_oracle_matches(
        outside[1].trace[0:1],
        outside[1].strict_log[0:1],
        outside_candidate,
        context="boundary-outside/candidate",
    )
    passed, strict_reason = outside[1].strict_log[0]["reason"]
    assert passed is False
    assert f"q upper bound violated, joint={joint}" in str(strict_reason)


# ---------------------------------------------------------------------------
# 用例 5：真实阶段切换（waiting→active accepted_plan→计划耗尽→制动）与旧窗口 fail-closed
# ---------------------------------------------------------------------------


def test_real_phase_switch_and_stale_window_fail_closed(
    real_r1d: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """同一真实 filter 依次切换四相位；相邻边界不得复用旧窗口（fail-closed）。

    真实来源切换：waiting 保持 → active 消费 accepted plan 行 0/1 → 有限计划耗尽后
    切换 policy_stop 制动续段；每一步的候选与续段都由独立克隆 oracle 复核。
    """
    mode = "position"
    q_hold = _prepare_case(real_r1d, mode)
    limits = _make_limits(real_r1d)
    plan_rows = _accepted_plan_rows(mode, q_hold)
    assert len(plan_rows) == ACCEPTED_PLAN_LENGTH
    component = _make_component(real_r1d, limits, mode, physical_step=8)
    filt = _make_filter(real_r1d, limits, mode)
    _bind_filter(component, filt)
    _install_strict_recorder(filt, monkeypatch)

    # 真实有限 accepted plan：行 0/1 被 active 消费，随后计划耗尽 → policy_stop。
    schedule: list[tuple[str, np.ndarray | None, int, int | None]] = [
        ("waiting", None, 0, None),
        ("active", plan_rows[0], 1, 0),
        ("active", plan_rows[1], 2, 1),
        ("policy_stop", None, 3, None),
    ]
    consumed_plan_indices: list[int] = []
    expected_facts: list[Any] = []
    for phase, plan_row, physical_step, plan_index in schedule:
        _prepare_phase(component, phase, physical_step=physical_step)
        arm_state = component.get_arm_state()
        u_cmd = _phase_candidate_control(component, real_r1d, mode, phase, q_hold, plan_row)
        if plan_index is not None:
            consumed_plan_indices.append(plan_index)
        filt.set_recovery_window(
            RecoveryWindow.for_braking_continuation(
                physical_step=physical_step, total_steps=TOTAL_STEPS
            )
        )
        _, safe = filt.filter(u_cmd, arm_state)
        assert safe is True, f"{phase}@{physical_step} 相位候选应通过: {filt.last_stop_reason}"
        expected_facts.append(REAL_K_HIT if phase == "active" else None)

    # accepted plan → 耗尽 → 制动的顺序事实。
    assert consumed_plan_indices == [0, 1]
    assert [entry["k_hit"] for entry in filt.facts_log] == expected_facts
    assert [entry["step"] for entry in filt.facts_log] == [0, 1, 2, 3]
    assert len(filt.groups) == len(schedule)
    assert all(group["safe"] is True for group in filt.groups)

    # 逐组独立克隆 oracle：候选一步 + T-n 制动续段（含计划耗尽后的纯制动续段）。
    for group, (phase, plan_row, physical_step, _plan_index) in zip(filt.groups, schedule):
        steps = filt.trace[group["trace_start"] : group["trace_end"]]
        strict = filt.strict_log[group["strict_start"] : group["strict_end"]]
        _verify_group_with_clone_oracle(
            real_r1d,
            limits,
            mode,
            phase,
            q_hold,
            plan_row,
            RecoveryWindow.for_braking_continuation(
                physical_step=physical_step, total_steps=TOTAL_STEPS
            ),
            steps,
            strict,
            context=f"switch/{phase}@{physical_step}",
        )

    # 旧窗口（physical_step 已消费）再次设置：必须被识别为 stale 并 fail-closed。
    filt.set_recovery_window(
        RecoveryWindow.for_braking_continuation(physical_step=0, total_steps=TOTAL_STEPS)
    )
    assert filt._invalid_recovery_window_reason is not None
    assert "stale" in str(filt._invalid_recovery_window_reason)
    _prepare_phase(component, "waiting", physical_step=3)
    _, safe = filt.filter(
        np.asarray(component.wait_hold_control(component.get_arm_state(), q_hold=q_hold)),
        component.get_arm_state(),
    )
    assert safe is False
    assert filt.last_stop_reason is not None


# ---------------------------------------------------------------------------
# 用例 7：负向变异证明 —— 独立 oracle 能揭错（且变异路径真实被使用）
# ---------------------------------------------------------------------------


class _CountingBrakingFilter(_RecordingFilter):
    """统计真实 ``_braking_control_for`` 调用次数，证明变异路径确实被使用。"""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.brake_calls = 0

    def _braking_control_for(self, ws, arm_state):
        self.brake_calls += 1
        return super()._braking_control_for(ws, arm_state)


class _MutatedBrakingFilter(_CountingBrakingFilter):
    """负向变异：真实续段制动律输出 +0.001 rad（position 模式真实被使用路径）。"""

    def _braking_control_for(self, ws, arm_state):
        control = super()._braking_control_for(ws, arm_state)
        return np.asarray(control, dtype=np.float64) + 0.001


def test_negative_mutation_braking_control_detected_by_clone_oracle(
    real_r1d: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """向预测器真实被使用的 ``_braking_control_for`` 注入 +0.001 rad，oracle 必须报错。

    对照 Codex ``clone-oracle-mutation-probe`` / ``unused-path-probe`` 语义：
    - 选定 T-n=7 的 waiting 续段路径，``_braking_control_for`` 真实调用 main-1=6 次；
    - 未变异基线场景必须通过独立 oracle 对照（无假阳性）；
    - 变异后候选步不受影响，但续段首个制动步（续段 index=1）必须被检出差异。
    """
    mode = "position"
    phase = "waiting"
    q_hold = _prepare_case(real_r1d, mode)
    limits = _make_limits(real_r1d)

    def run(real, filter_cls) -> tuple[_RecordingFilter, RecoveryWindow]:
        component = _make_component(real, limits, mode, physical_step=N_STEPS)
        _prepare_phase(component, phase, physical_step=N_STEPS)
        arm_state = component.get_arm_state()
        u_cmd = _phase_candidate_control(
            component, real, mode, phase, q_hold, plan_row=None
        )
        filt = _make_filter(real, limits, mode, filter_cls=filter_cls)
        _bind_filter(component, filt)
        _install_strict_recorder(filt, monkeypatch)
        window = RecoveryWindow.for_braking_continuation(
            physical_step=N_STEPS, total_steps=TOTAL_STEPS
        )
        filt.set_recovery_window(window)
        _, safe = filt.filter(u_cmd, arm_state)
        assert safe is True, f"变异/基线场景候选应通过: {filt.last_stop_reason}"
        return filt, window

    # 基线：真实路径被使用且独立 oracle 全绿。
    baseline, baseline_window = run(real_r1d, _CountingBrakingFilter)
    assert baseline_window.remaining_main_steps == TOTAL_STEPS - N_STEPS
    assert baseline.brake_calls == baseline_window.remaining_main_steps - 1, (
        "变异路径未被真实使用，负向证明无效（unused-path 教训）: "
        f"brake_calls={baseline.brake_calls}"
    )
    baseline_oracle = _CloneOracle(
        real_r1d, mode, limits, start_physical_step=int(baseline_window.physical_step)
    )
    baseline_continuation = baseline_oracle.replay_continuation(
        phase, q_hold, None, baseline_window
    )
    _assert_clone_oracle_matches(
        baseline.trace[1:],
        baseline.strict_log[1:],
        baseline_continuation,
        context="mutation/baseline-continuation",
    )

    # 变异：与基线完全相同的真实环境/输入，仅续段制动律 +0.001 rad。
    mutated, mutated_window = run(real_r1d, _MutatedBrakingFilter)
    assert mutated_window == baseline_window
    assert mutated.brake_calls == baseline.brake_calls, "变异路径调用次数必须与基线一致"
    # 候选步不经过 `_braking_control_for`，变异前后候选预测必须一致且与 oracle 一致。
    _assert_clone_oracle_matches(
        mutated.trace[0:1],
        mutated.strict_log[0:1],
        [
            _CloneOracle(
                real_r1d, mode, limits, start_physical_step=int(baseline_window.physical_step)
            ).replay_candidate(phase, q_hold, None)
        ],
        context="mutation/candidate",
    )
    # 独立 oracle 必须检出差异：首个差异 = 续段 index 1（第一个制动步）的 u（+0.001 rad）。
    mismatches = _step_mismatches(mutated.trace[1:], baseline_continuation)
    assert mismatches, "独立克隆 oracle 未检出 +0.001 rad 变异（负向证明失败）"
    first_index, first_field, predictor_value, oracle_value = mismatches[0]
    assert first_index == 1, f"首个差异应出现在第一个制动续段步，实际 index={first_index}"
    assert first_field == "u", f"首个差异字段应为控制量，实际 {first_field}"
    np.testing.assert_allclose(
        np.asarray(predictor_value, dtype=np.float64)
        - np.asarray(oracle_value, dtype=np.float64),
        0.001,
        rtol=0.0,
        atol=1e-12,
    )
    assert any(
        index == 1 and field == "x_next" for index, field, _a, _b in mismatches
    ), "变异控制必须导致克隆 q/dq 轨迹差异（x_next）"

    # 完整断言路径必须抛出含首个差异步与字段的可读错误（交付给 reviewer 的证据形态）。
    with pytest.raises(AssertionError) as excinfo:
        _assert_clone_oracle_matches(
            mutated.trace[1:],
            mutated.strict_log[1:],
            baseline_continuation,
            context="mutation/mutated-continuation",
        )
    message = str(excinfo.value)
    assert "step=1" in message and "field=u" in message, message


# ---------------------------------------------------------------------------
# 用例 6：R2-03 真实 runner→SimComponent→filter 集成的 accepted_plan 边界
# ---------------------------------------------------------------------------


class _TimedFakePerception:
    """固定远球的感知替身（只替代感知输入，物理仍由真实 SimComponent 推进）。"""

    def __init__(self) -> None:
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def get_ball_state(self, *, step: int = 0):
        return FAR_BALL_POS.copy(), FAR_BALL_VEL.copy()

    def observe(self, step: int = 0, *, now: float = 0.0) -> None:
        """接纳本步观测（测试替身：无滤波，只记录步/时刻）。"""
        del step, now

    def get_ball_estimate(
        self, step: int = 0, *, state_at: float = 0.0
    ) -> BallEstimate | None:
        """返回纯读估计（测试替身：把固定球态映射为 BallEstimate）。"""
        state = self.get_ball_state(step=step)
        if state is None:
            return None
        position, velocity = state
        return BallEstimate(
            sample_id=(0, int(step)),
            observed_at=float(state_at),
            state_at=float(state_at),
            position=np.asarray(position, dtype=np.float64).copy(),
            velocity=np.asarray(velocity, dtype=np.float64).copy(),
            source="truth",
        )


class _TimedFakeMpc:
    """已接纳计划的最小控制器替身：保留真实 _k_hit/_p_hit/_n_des 事实。"""

    def __init__(self) -> None:
        self._k_hit = REAL_K_HIT
        self._p_hit = np.array([0.3, 0.0, 1.0], dtype=np.float64)
        self._n_des = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.timed_has_accepted_plan = True
        self.timed_stop_reason: str | None = None
        self.ball_unreachable = False
        self.activations: list[tuple[float, dict[str, Any]]] = []
        self.step_calls: list[int] = []

    def activate_timed_serving(self, release_runtime_s: float, **kwargs: Any) -> None:
        self.activations.append((float(release_runtime_s), dict(kwargs)))

    def accept_timed_result(self, result: Any, **kwargs: Any) -> str:
        return "applied"

    def execution_target_snapshot(self) -> ExecutionTarget:
        """公开只读目标快照（与 step 返回目标同一事实）。"""
        return _execution_target(self._k_hit)

    def step(self, ball_pos, ball_vel, arm_state, *, physical_step: int):
        self.step_calls.append(int(physical_step))
        self._k_hit = REAL_K_HIT
        return SimpleNamespace(
            phase="near",
            control_source="accepted_plan",
            plan_id=int(physical_step) + 1,
            accepted_buffer_index=0,
            # position 模式：目标角=当前角，安全保持。
            u_cmd=np.asarray(arm_state[:NQ], dtype=np.float64).copy(),
            # S2：timed ACTIVE 只消费本步结果携带的正式执行目标。
            execution_target=self.execution_target_snapshot(),
        )

    def stop(self) -> None:
        return None


def _make_timed_response(mpc: _TimedFakeMpc) -> InitialResponse:
    """真实 InitialResponse 承载轻量首响应事实（S2：不再自建协议替身）。"""
    return InitialResponse(
        target=SimpleNamespace(initial_hitting_tube=None),
        mpc=mpc,
        request=SimpleNamespace(),
        result=SimpleNamespace(),
        outcome="ok",
        release_runtime_s=0.0,
        preparation_wall_s=0.0,
    )


class _RecordingComponent(SimComponent):
    """只读 spy：记录真实 prepare_execution_step 的相位与准备时 prediction_facts。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.prepare_log: list[dict[str, Any]] = []

    def prepare_execution_step(
        self,
        target: ExecutionTarget | None,
        *,
        phase: str | None = None,
        physical_step: int | None = None,
    ) -> None:
        super().prepare_execution_step(
            target, phase=phase, physical_step=physical_step
        )
        facts = self.prediction_facts()
        self.prepare_log.append(
            {
                "phase": str(phase),
                "physical_step": (
                    None if physical_step is None else int(physical_step)
                ),
                "k_hit": facts.k_hit,
                "facts_step": int(facts.step),
            }
        )


def test_run_timed_prepares_active_with_real_k_hit(real_r1d: SimpleNamespace) -> None:
    """真实 run_timed：accepted_plan 边界在 filter 准备时 phase=active 且 k_hit 真实。"""
    mode = "position"
    _prepare_case(real_r1d, mode)
    limits = _make_limits(real_r1d)
    mpc = _TimedFakeMpc()
    component = _RecordingComponent(
        env=real_r1d.env,
        robot_limits=limits,
        init_q=np.asarray(real_r1d.scene.robot.parameters.init_q, dtype=np.float64).copy(),
        is_position_mode=True,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=float(real_r1d.env.dt),
        always_collision=False,
        ball_geom_id=real_r1d.scene.ball_geom_id,
        racket_geom_ids=tuple(real_r1d.scene.racket_geom_ids),
    )
    filt = _make_filter(real_r1d, limits, mode)
    _bind_filter(component, filt)
    perception = _TimedFakePerception()
    # S2：timed 生产装配以 Runner(mpc=None) 开始，候选只由首响应保管。
    runner = EpisodeRunner(mpc=None, perception=perception, safety=filt, executor=component)

    timing = TimingExperimentSpec(
        prepare_wait_s=None,
        first_response_delay_s=0.0,
        replan_delay_cycle_s=(0.0,),
        exhaustion_policy="stop",
    )
    metrics = runner.run_timed(
        response=_make_timed_response(mpc),
        timing=timing,
        serve_runtime_s=0.0,
        observation_steps=4,
        main_cutoff_step=4,
        plan_deadline_step=2,
        dt=float(real_r1d.env.dt),
    )

    # 真实执行物理推进 4 步且无安全拒绝。
    assert metrics["served"] is True
    assert metrics["total_steps"] == 4
    assert metrics["safe_steps"] == 4
    assert metrics["unsafe"] is False
    # R2-11：控制未正常终态、观察窗口到顶 → stop_reason=max_steps 且 mpc_done=False。
    assert metrics["stop_reason"] == "max_steps"
    assert metrics["mpc_done"] is False

    # R2-03：真实 SimComponent 在 filter 准备时看到 ACTIVE 与真实 k_hit（两个以上边界）。
    active_prepared = [entry for entry in component.prepare_log if entry["phase"] == "active"]
    assert len(active_prepared) >= 2, f"accepted_plan 边界不足: {component.prepare_log}"
    assert all(entry["k_hit"] == REAL_K_HIT for entry in active_prepared)
    assert all(entry["facts_step"] == entry["physical_step"] for entry in active_prepared)
    assert all(entry["phase"] != "waiting" for entry in active_prepared)
    # filter 侧同样看到真实 k_hit（ACTIVE 每步都不得退化为 None）。
    assert len(filt.facts_log) == 4
    assert all(entry["k_hit"] == REAL_K_HIT for entry in filt.facts_log)

    # 控制来源与时间边界（R2-05：serve + n*dt）。
    trace = metrics["timed_control_trace"]
    assert len(trace) == 4
    assert all(entry["control_source"] == "accepted_plan" for entry in trace)
    assert all(
        abs(float(entry["runtime_s"]) - index * float(real_r1d.env.dt)) < 1e-12
        for index, entry in enumerate(trace)
    )
    assert mpc.step_calls == [0, 1, 2, 3]
