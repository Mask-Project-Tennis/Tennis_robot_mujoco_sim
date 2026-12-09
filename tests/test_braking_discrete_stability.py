"""B1R2-M1：制动/保持阻尼律的与原增益一致的隐式离散实现测试。

历史背景与单位（B1R 的错误实现已在 B1R2 纠正）：
- 原始连续制动律为 ``u = -k*qdot + g(q)``（k=20，击打后保持段 k=10），
  其中 ``k`` 的单位是广义力矩阻尼系数 N·m·s/rad，**不是** 1/s 的速度
  衰减率；``g(q)`` 是关节空间重力广义力（不含科氏/离心项）。
- B1R 的 ``discrete_damping_control`` 用标量 ``qdot*exp(-k*dt)`` 实现，
  等价于 ``tau = bias + M@((exp(-k*dt)-1)/dt*qdot)``：dt→0 时趋于
  ``bias - M*k*qdot``，既改写了 k 的单位，又额外抵消了完整偏置
  （含科氏/离心），不是“同一增益的离散实现”。
- B1R2 改为原连续律的隐式 Euler 离散：``(M + dt*K) qdot_next =
  M qdot - dt*C(q,qdot)``，其中 ``K=k*I``、``C`` 由同一执行模型的
  偏置与纯重力之差给出；施加力矩为 ``tau = -K*qdot_next + g(q)``。
  dt→0 严格回到 ``-k*qdot + g``；质量阵/耦合进入离散动力学；力矩本身
  不显式补偿科氏项；隐式格式对**冻结质量阵、K=k*I、无显式耦合项、未饱和的
  该阻尼子问题**在任意正 dt 下离散特征值位于单位圆内、形式稳定；全机器人
  闭环仍含显式科氏/离心项、关节非线性、饱和与执行器积分器，不等同全系统
  任意 dt 稳定。

本测试的 oracle 全部用 MuJoCo 原始数组独立构造（不调用被测 helper 的
内部推理）：``mj_forward`` 取 ``qfrc_bias`` 与 ``mj_fullM``，直接解上式
并与真实执行环境单步结果核对。旧实现（3e31a44）下这些断言为红。

运行：``python -m pytest tests/test_braking_discrete_stability.py -q``
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from src.ilqt.components.execution_physics import (
    ActuatorGravityPolicy,
    ExecutionPhysicsFacts,
    discrete_damping_control,
    gravity_control_feedforward,
)
from src.ilqt.components.predictive_safety import (
    PredictiveSafetyFilter,
    RecoveryWindow,
    braking_control,
)
from src.ilqt.robot_limits import RobotLimits
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.episode.post_hit import post_hit_hold_control
from src.sim.profile_sim_env import ProfileSimEnv
from src.sim.sim_config import load_sim_task_config
from src.sim.tennis_scene import build_tennis_scene

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXED_CANDIDATE = np.array(
    [0.2995, -0.0291, -0.3804, 0.2147, 0.2559, 0.2282, -0.0268], dtype=np.float64
)
BRAKING_RATE = 20.0
POST_HIT_RATE = 10.0


class _FactsView:
    """最小执行物理视图：只提供 filter 需要的 prediction_facts。"""

    def __init__(self, *, k_hit: int = 210, step: int = 0) -> None:
        self._facts = ExecutionPhysicsFacts(
            k_hit=int(k_hit),
            step=int(step),
            ball_was_hit=False,
            always_collision=False,
            ball_geom_id=-1,
            racket_geom_ids=(),
        )

    def prediction_facts(self) -> ExecutionPhysicsFacts:
        """返回固定预测事实（真实比赛场景 k_hit=210、物理步 0）。"""
        return self._facts


class _R1DHarness:
    """独立构建的 R1D 右臂执行环境 + 限位（不触碰其他测试的缓存环境）。"""

    def __init__(self) -> None:
        profile = load_robot_profile(
            REPO_ROOT / "configs" / "robots" / "r1d_right.yaml"
        )
        task = load_sim_task_config(
            REPO_ROOT / "configs" / "r1d_sim_right.yaml", profile
        )
        raw = load_runtime_parameters(
            REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_right.yaml", profile
        )
        self.scene = build_tennis_scene(profile, raw, task)
        self.env = ProfileSimEnv(self.scene)
        self.env.set_initial_ball_state(
            task.initial_ball_position, task.initial_ball_velocity
        )
        self.limits = RobotLimits.from_runtime_parameters(
            self.scene.robot.parameters, self.env.control_range
        )
        self.nq = int(self.env.NQ)
        self.qpos_idx = np.asarray(self.env._qpos_indices, dtype=np.int64)
        self.qvel_idx = np.asarray(self.env._qvel_indices, dtype=np.int64)


@pytest.fixture(scope="module")
def harness() -> _R1DHarness:
    """模块级真实 R1D 右臂执行环境。"""
    return _R1DHarness()


@pytest.fixture(scope="module")
def arm_ctrl_scale(harness: _R1DHarness) -> np.ndarray:
    """独立解析臂执行器 ``gear*gain``（广义力矩 = scale * ctrl）。"""
    model = harness.env.model
    scales = np.zeros(harness.nq, dtype=np.float64)
    used = np.zeros(harness.nq, dtype=bool)
    joint_qpos_adr = model.jnt_qposadr
    for act in range(int(model.nu)):
        if int(model.actuator_trntype[act]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            raise AssertionError(f"R1D 执行器 {act} 不是 joint transmission")
        joint = int(model.actuator_trnid[act, 0])
        qpos_addr = int(joint_qpos_adr[joint])
        matches = np.flatnonzero(harness.qpos_idx == qpos_addr)
        assert matches.size == 1
        local = int(matches[0])
        assert not used[local]
        used[local] = True
        scales[local] = float(model.actuator_gear[act, 0]) * float(
            model.actuator_gainprm[act, 0]
        )
    assert used.all()
    return scales


def _mj_terms(
    harness: _R1DHarness, state: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用 MuJoCo 原始数组独立计算 ``(M_arm, bias(q,qdot), g(q))``。

    ``bias`` 是带当前速度的 ``qfrc_bias``（含科氏/离心与重力），``g`` 是
    速度置零后的同一量（纯重力）。不修改输入环境。
    """
    env = harness.env
    model, data = env.model, env.data
    nq = harness.nq
    scratch = mujoco.MjData(model)

    def _bias_with(qd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mujoco.mj_copyData(scratch, model, data)
        scratch.qpos[harness.qpos_idx] = np.asarray(state[:nq], dtype=np.float64)
        scratch.qvel[:] = 0.0
        scratch.qvel[harness.qvel_idx] = np.asarray(qd, dtype=np.float64)
        scratch.qacc[:] = 0.0
        scratch.qfrc_applied[:] = 0.0
        mujoco.mj_forward(model, scratch)
        bias = np.asarray(scratch.qfrc_bias[harness.qvel_idx], dtype=np.float64).copy()
        full_m = np.zeros((int(model.nv), int(model.nv)), dtype=np.float64)
        mujoco.mj_fullM(model, full_m, scratch.qM)
        m_arm = full_m[np.ix_(harness.qvel_idx, harness.qvel_idx)].copy()
        return bias, m_arm

    bias, m_arm = _bias_with(np.asarray(state[nq:], dtype=np.float64))
    gravity, _ = _bias_with(np.zeros(nq, dtype=np.float64))
    return m_arm, bias, gravity


def _reference_ctrl(
    harness: _R1DHarness,
    state: np.ndarray,
    *,
    damping_rate: float,
    scale: np.ndarray,
    dt: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """独立 oracle：返回 ``(ctrl, qdot_next, M, g, scale)``。

    实现原始连续律 ``u=-k*qdot+g`` 的隐式 Euler 离散：
    ``(M + dt*K) qdot_next = M qdot - dt*(bias - g)``，
    ``ctrl = (-K*qdot_next + g)/scale``。
    """
    nq = harness.nq
    step_dt = float(harness.env.dt if dt is None else dt)
    qd = np.asarray(state[nq:], dtype=np.float64)
    m_arm, bias, gravity = _mj_terms(harness, state)
    coriolis = bias - gravity
    k_mat = float(damping_rate) * np.eye(nq)
    qd_next = np.linalg.solve(
        m_arm + step_dt * k_mat, m_arm @ qd - step_dt * coriolis
    )
    tau = -k_mat @ qd_next + gravity
    scale_arr = np.asarray(scale, dtype=np.float64)
    return tau / scale_arr, qd_next, m_arm, gravity, scale_arr


def _build_safety(harness: _R1DHarness, *, k_hit: int = 210) -> Any:
    """按生产装配同构构造恢复窗口开启的 PredictiveSafetyFilter。"""
    env = harness.env
    policy = ActuatorGravityPolicy()
    is_position_mode = False
    control_bounds = np.asarray(env.control_range, dtype=np.float64)

    def tail_control(arm_state: np.ndarray, *, env: Any = None) -> np.ndarray:
        policy_env = env if env is not None else harness.env
        gravity = policy(policy_env, arm_state)
        return post_hit_hold_control(
            arm_state,
            is_position_mode=is_position_mode,
            nq=int(policy_env.NQ),
            control_bounds=control_bounds,
            gravity=gravity,
            env=policy_env,
        )

    safety = PredictiveSafetyFilter(
        env,
        harness.limits,
        is_position_mode=is_position_mode,
        arm_nq=int(env.NQ),
        enable_x_wall=False,
        contact_checker=None,
        recovery_tail_control=tail_control,
        require_recovery_window=True,
        gravity_control=policy,
    )
    safety.bind_execution_physics(_FactsView(k_hit=k_hit, step=0))
    safety.set_recovery_window(
        RecoveryWindow(
            physical_step=0, remaining_main_steps=900, remaining_post_hit_steps=20
        )
    )
    return safety


def _state_with_speeds(
    harness: _R1DHarness, speeds: np.ndarray, *, q: np.ndarray | None = None
) -> np.ndarray:
    """以当前（或给定）关节角构造带指定关节速度的臂状态。"""
    if q is None:
        q = np.asarray(harness.env.get_arm_state(), dtype=np.float64)[: harness.nq]
    return np.concatenate(
        [np.asarray(q, dtype=np.float64).copy(), np.asarray(speeds, dtype=np.float64)]
    )


def _clip_to_control_box(env: Any, ctrl: np.ndarray) -> np.ndarray:
    """按执行控制盒裁剪（与真实执行命令一致）。"""
    bounds = np.asarray(env.control_range, dtype=np.float64)
    return np.clip(ctrl, bounds[:, 0], bounds[:, 1])


# ---------------------------------------------------------------------------
# 行为契约（原 B1R 新增测试保留其外部可观察断言）
# ---------------------------------------------------------------------------
def test_candidate_accepted_with_900_budget(harness: _R1DHarness) -> None:
    """900 主段预算下普通候选必须通过恢复验证（不得仅靠制动兜底）。"""
    harness.env.reset()
    safety = _build_safety(harness, k_hit=210)
    _safe_u, is_safe = safety.filter(FIXED_CANDIDATE, harness.env.get_arm_state())
    assert is_safe is True
    assert safety.last_stop_reason is None
    assert safety.verified_braking_count == 0


def test_disturbed_state_accepted_with_900_budget(harness: _R1DHarness) -> None:
    """带 wrist 速度扰动的状态在完整 900 步恢复验证下应被接受。"""
    harness.env.reset()
    nq = harness.nq
    x = np.asarray(harness.env.get_arm_state(), dtype=np.float64).copy()
    x[nq + 5] = 0.5
    x[nq + 6] = 0.5
    safety = _build_safety(harness, k_hit=210)
    _safe_u, is_safe = safety.filter(FIXED_CANDIDATE, x)
    assert is_safe is True
    assert safety.last_stop_reason is None


def test_discrete_braking_static_hold_matches_gravity(harness: _R1DHarness) -> None:
    """静止时离散制动与控制空间重力前馈一致，且 200 步保持不动。"""
    env = harness.env
    env.reset()
    nq = harness.nq
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    gravity = gravity_control_feedforward(env, x0)
    u0 = braking_control(x0, is_position_mode=False, nq=nq, env=env)
    np.testing.assert_allclose(u0, gravity, atol=1e-12)
    q = x0[:nq].copy()
    for _ in range(200):
        u = braking_control(
            env.get_arm_state(), is_position_mode=False, nq=nq, env=env
        )
        env.step(_clip_to_control_box(env, u))
    q_end = np.asarray(env.get_arm_state(), dtype=np.float64)[:nq]
    np.testing.assert_allclose(q_end, q, atol=1e-9)


# ---------------------------------------------------------------------------
# M1 独立 oracle：单位/连续极限/惯量耦合/稳定离散
# ---------------------------------------------------------------------------
def test_implementation_matches_independent_implicit_reference(
    harness: _R1DHarness, arm_ctrl_scale: np.ndarray
) -> None:
    """helper 输出与独立隐式 Euler oracle 一致，且实际单步与目标同速。"""
    env = harness.env
    nq = harness.nq
    env.reset()
    state = _state_with_speeds(
        harness, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5])
    )
    reference_ctrl, qd_next, _m_arm, _gravity, _scale = _reference_ctrl(
        harness, state, damping_rate=BRAKING_RATE, scale=arm_ctrl_scale
    )
    actual = discrete_damping_control(
        env, state, damping_rate=BRAKING_RATE
    )
    np.testing.assert_allclose(actual, reference_ctrl, atol=1e-10)

    # 真实执行环境单步：MuJoCo 积分结果与隐式目标速度一致（同源/同模型）。
    env.reset()
    env.set_arm_state(state)
    env.step(_clip_to_control_box(env, actual))
    after = np.asarray(env.get_arm_state(), dtype=np.float64)
    np.testing.assert_allclose(after[nq:], qd_next, atol=1e-9)

    # 非单位惯量/关节耦合必须进入离散动力学：不能是标量 exp(-k*dt) 衰减。
    scalar = np.exp(-BRAKING_RATE * float(env.dt)) * state[nq:]
    assert float(np.max(np.abs(qd_next - scalar))) > 0.05


def test_continuous_limit_recovers_original_torque_law(
    harness: _R1DHarness, arm_ctrl_scale: np.ndarray
) -> None:
    """dt→0 时输出力矩必须回到原连续律 ``-k*qdot + g``，而不是 ``bias-k*qdot``。"""
    harness.env.reset()
    qd = np.array([1.0, -0.5, 0.8, -0.3, 0.6, 1.2, -0.9], dtype=np.float64)
    state = _state_with_speeds(harness, qd)

    class _DtView:
        """只替换 dt 的真实模型视图（物理数组/索引来自真实环境）。"""

        def __init__(self, env: Any, dt: float) -> None:
            self.model = env.model
            self.data = env.data
            self.dt = dt
            self._qpos_indices = env._qpos_indices
            self._qvel_indices = env._qvel_indices

    _m_arm, bias, gravity = _mj_terms(harness, state)
    coriolis = bias - gravity
    assert float(np.max(np.abs(coriolis))) > 0.05  # 该状态确有非零耦合速度项
    expected_limit = (-BRAKING_RATE * qd + gravity) / arm_ctrl_scale
    wrong_bias_form = (bias - BRAKING_RATE * qd) / arm_ctrl_scale
    errors = []
    for dt in (1e-4, 1e-6, 1e-8):
        view = _DtView(harness.env, dt)
        actual = discrete_damping_control(view, state, damping_rate=BRAKING_RATE)
        errors.append(float(np.max(np.abs(actual - expected_limit))))
    # 误差随 dt 一阶收敛到原连续律（比值 ≳ 50，末值远小于饱和量级）。
    assert errors[0] > 40.0 * errors[1]
    assert errors[1] > 80.0 * errors[2]
    assert errors[-1] < 5e-3
    # 不得把完整偏置（含科氏/离心）当成重力补偿：两者差异必须显著。
    assert float(np.max(np.abs(actual - wrong_bias_form))) > 0.05


def test_implicit_law_uses_configuration_dependent_inertia(
    harness: _R1DHarness, arm_ctrl_scale: np.ndarray
) -> None:
    """不同构型（不同质量阵）下隐式目标速度不同，均与独立 oracle 一致。"""
    harness.env.reset()
    q_init = np.asarray(harness.env.get_arm_state(), dtype=np.float64)[: harness.nq]
    q_alt = q_init.copy()
    q_alt[3] = 1.1  # elbow 构型变化 → M 改变
    speeds = np.array([0.3, -0.2, 0.25, -0.1, 0.2, 0.4, -0.3], dtype=np.float64)
    results = []
    for q in (q_init, q_alt):
        state = _state_with_speeds(harness, speeds, q=q)
        reference_ctrl, qd_next, m_arm, _gravity, _scale = _reference_ctrl(
            harness, state, damping_rate=BRAKING_RATE, scale=arm_ctrl_scale
        )
        actual = discrete_damping_control(
            harness.env, state, damping_rate=BRAKING_RATE
        )
        np.testing.assert_allclose(actual, reference_ctrl, atol=1e-10)
        results.append((qd_next, np.diag(m_arm)))
    (qd_a, m_a), (qd_b, m_b) = results
    assert float(np.max(np.abs(m_a - m_b))) > 1e-2  # 两构型惯量确实不同
    assert float(np.max(np.abs(qd_a - qd_b))) > 1e-3  # 离散目标随惯量改变


def test_braking_stability_and_limits_under_implicit_law(
    harness: _R1DHarness,
) -> None:
    """带速度扰动的真实环境 400 步制动收敛、限位保持，不出现饱和极限环。"""
    env = harness.env
    env.reset()
    nq = harness.nq
    x0 = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    x0[nq + 5] = 0.5
    x0[nq + 6] = 0.5
    env.set_arm_state(x0)
    q0 = x0[:nq].copy()
    qdot_hist: list[np.ndarray] = []
    q_hist: list[np.ndarray] = []
    for _ in range(400):
        state = np.asarray(env.get_arm_state(), dtype=np.float64)
        u = braking_control(state, is_position_mode=False, nq=nq, env=env)
        env.step(_clip_to_control_box(env, u))
        after = np.asarray(env.get_arm_state(), dtype=np.float64)
        qdot_hist.append(after[nq:].copy())
        q_hist.append(after[:nq].copy())
    qdot_arr = np.asarray(qdot_hist)
    q_arr = np.asarray(q_hist)
    assert float(np.abs(qdot_arr[-50:]).max()) < 1e-3
    assert float(np.abs(qdot_arr).max()) <= 0.51
    # wrist_pitch 位移有界（不应出现显式离散阻尼的饱和漂移）。
    assert float(np.abs(q_arr[:, 5] - q0[5]).max()) < 0.02
    assert float(np.abs(q_arr[:, 6] - q0[6]).max()) < 0.02


def test_legacy_braking_law_kept_for_fake_env() -> None:
    """无真实模型的替身环境仍走 -20*qdot+gravity（历史契约不变）。"""
    q = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float64)
    qdot = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6], dtype=np.float64)
    gravity = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64)
    u = braking_control(
        np.concatenate([q, qdot]),
        is_position_mode=False,
        nq=6,
        gravity=gravity,
    )
    np.testing.assert_allclose(u, -20.0 * qdot + gravity, atol=1e-12)


def test_real_violation_is_rejected_by_filter(harness: _R1DHarness) -> None:
    """真实超限状态：恢复验证必须拒绝，不得返回未经验证的制动命令。"""
    env = harness.env
    env.reset()
    nq = harness.nq
    x = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    x[5] = 0.5315  # 接近 q_upper[5]=0.5326
    x[nq + 5] = 5.0  # 大正向速度，持续制动仍会越限
    env.set_arm_state(x)
    safety = _build_safety(harness, k_hit=210)
    _u, is_safe = safety.filter(FIXED_CANDIDATE, x)
    assert is_safe is False
    assert safety.last_stop_reason is not None or safety.verified_braking_count == 0
