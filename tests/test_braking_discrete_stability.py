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
  M qdot + dt*(f - b)``，其中 ``K=k*I``、``f`` 为关节空间补偿力矩
  （默认 ``f=g(q)``，注入时 ``f=S*g_ctrl``）、``b`` 为同一执行模型的带速度
  广义偏置；再施加 ``tau = f - K*qdot_next`` 并按 gear*gain 映射 ctrl。
  dt→0 严格回到 ``-k*qdot + f``（默认 ``f=g(q)`` 即原连续律）；质量阵/耦合
  进入离散动力学；力矩本身不显式补偿科氏项；注入补偿不等于模型重力时
  ``b-f`` 是偏置残差，静止 ``qdot=0`` 一般不再保持（仅 ``f=g(q)`` 时保持）。
  隐式格式对**冻结质量阵、K=k*I、无显式耦合项、未饱和的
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

import src.ilqt.components.predictive_safety as predictive_safety_module
import src.sim.episode.execution_safety as execution_safety_module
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
from src.sim.episode.execution_safety import ExecutionSafetyFacts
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
    harness: _R1DHarness, state: np.ndarray, *, env: Any | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """用 MuJoCo 原始数组独立计算 ``(M_arm, bias(q,qdot), g(q))``。

    ``bias`` 是带当前速度的 ``qfrc_bias``（含科氏/离心与重力），``g`` 是
    速度置零后的同一量（纯重力）。``env`` 可传入某个隔离克隆（同一模型、
    不同 MjData 快照）；不修改输入环境。
    """
    target = harness.env if env is None else env
    model, data = target.model, target.data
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


#: 注入策略相对模型重力的固定确定性偏移：使“调用后丢弃返回值”可被数值断言捕获。
_INJECTED_GRAVITY_OFFSET = np.array(
    [0.31, -0.47, 0.22, 0.63, -0.18, 0.41, -0.29], dtype=np.float64
)


def _independent_injected_control(
    harness: _R1DHarness,
    env: Any,
    arm_state: np.ndarray,
    gravity_control: np.ndarray,
    *,
    damping_rate: float,
    scale: np.ndarray,
    dt: float | None = None,
) -> np.ndarray:
    """独立公式核对注入补偿下的隐式离散制动（不调用被测 helper）。

    复用 :func:`_mj_terms` 的 MuJoCo 原始数组（``mj_forward``/``mj_fullM``），
    显式以 ``f = scale*g_ctrl`` 取代模型重力：``(M+dt*K) qdot_next =
    M qdot - dt*(bias - f)``，``tau = f - K*qdot_next``，``ctrl = tau/scale``。
    """
    nq = harness.nq
    step_dt = float(env.dt if dt is None else dt)
    qd = np.asarray(arm_state[nq:], dtype=np.float64)
    m_arm, bias, _gravity = _mj_terms(
        harness, np.asarray(arm_state, dtype=np.float64), env=env
    )
    scale_arr = np.asarray(scale, dtype=np.float64)
    f = scale_arr * np.asarray(gravity_control, dtype=np.float64)
    bias_residual = bias - f
    k_mat = float(damping_rate) * np.eye(nq)
    qd_next = np.linalg.solve(
        m_arm + step_dt * k_mat, m_arm @ qd - step_dt * bias_residual
    )
    tau = f - k_mat @ qd_next
    return tau / scale_arr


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


# ---------------------------------------------------------------------------
# 注入策略合同：控制空间重力数组必须进入隐式离散的两处
# ---------------------------------------------------------------------------
# 单自由度真实 MuJoCo 模型（非单位 gear=2、重力、非零速度），全部期望值
# 由原始数组独立计算，不调用被测 helper 的内部推理。
_SMALL_MODEL_XML = """
<mujoco model="damping-small">
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <geom name="g0" type="capsule" size="0.02" fromto="0 0 0 0 0 -0.25" mass="1.3"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m0" joint="j0" gear="2" ctrllimited="false"/>
  </actuator>
</mujoco>
"""


class _TinySingleJointEnv:
    """最小真实 MuJoCo 单自由度环境（非单位 gear，供 S1 独立 oracle 用）。"""

    def __init__(self, *, dt: float = 0.002) -> None:
        self.model = mujoco.MjModel.from_xml_string(_SMALL_MODEL_XML)
        self.data = mujoco.MjData(self.model)
        self.dt = float(dt)
        self.NQ = 1
        self.NU = 1
        self.NX = 2
        self._qpos_indices = np.array([0], dtype=np.int64)
        self._qvel_indices = np.array([0], dtype=np.int64)


def _tiny_terms(
    env: _TinySingleJointEnv, state: np.ndarray
) -> tuple[float, float, float]:
    """独立 MuJoCo 数组计算 ``(M, bias(q,qdot), g(q))``，不调用被测 helper。"""
    model, data = env.model, env.data
    scratch = mujoco.MjData(model)

    def _terms(qd: float) -> tuple[float, float]:
        mujoco.mj_copyData(scratch, model, data)
        scratch.qpos[0] = float(state[0])
        scratch.qvel[:] = 0.0
        scratch.qvel[0] = float(qd)
        scratch.qacc[:] = 0.0
        scratch.qfrc_applied[:] = 0.0
        mujoco.mj_forward(model, scratch)
        full_m = np.zeros((int(model.nv), int(model.nv)), dtype=np.float64)
        mujoco.mj_fullM(model, full_m, scratch.qM)
        return float(scratch.qfrc_bias[0]), float(full_m[0, 0])

    bias, mass = _terms(float(state[1]))
    gravity, _ = _terms(0.0)
    return mass, bias, gravity


def _tiny_reference_ctrl(
    env: _TinySingleJointEnv,
    state: np.ndarray,
    *,
    damping_rate: float,
    gravity_ctrl: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """独立 oracle：``(M+dtK)v_next=Mv+dt(f-b)``、``tau=f-Kv_next``、``ctrl=tau/S``。

    ``f`` 是关节空间补偿力矩：注入时 ``f=S*gravity_ctrl``，未注入时取模型
    纯重力 ``g(q)``；``S=gear*gain``。
    """
    mass, bias, gravity = _tiny_terms(env, state)
    dt = float(env.dt)
    gear = float(env.model.actuator_gear[0, 0])
    gain = float(env.model.actuator_gainprm[0, 0])
    scale = gear * gain
    f = gravity if gravity_ctrl is None else scale * float(gravity_ctrl[0])
    v_next = (mass * float(state[1]) + dt * (f - bias)) / (
        mass + dt * float(damping_rate)
    )
    tau = f - float(damping_rate) * v_next
    return np.array([tau / scale], dtype=np.float64), v_next


def test_gravity_control_enters_velocity_solve_and_torque_output() -> None:
    """相同真实 env/state、两个不同补偿：f 必须同时进入速度解与输出力矩。"""
    env = _TinySingleJointEnv()
    state = np.array([0.7, 0.9], dtype=np.float64)
    comp_a = np.array([3.5], dtype=np.float64)
    comp_b = np.array([-2.0], dtype=np.float64)

    out_a = discrete_damping_control(
        env, state, damping_rate=BRAKING_RATE, gravity_control=comp_a
    )
    out_b = discrete_damping_control(
        env, state, damping_rate=BRAKING_RATE, gravity_control=comp_b
    )
    expected_a, v_next_a = _tiny_reference_ctrl(
        env, state, damping_rate=BRAKING_RATE, gravity_ctrl=comp_a
    )
    expected_b, v_next_b = _tiny_reference_ctrl(
        env, state, damping_rate=BRAKING_RATE, gravity_ctrl=comp_b
    )
    np.testing.assert_allclose(out_a, expected_a, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(out_b, expected_b, rtol=0.0, atol=1e-12)
    assert abs(out_a[0] - out_b[0]) > 1.0
    assert abs(v_next_a - v_next_b) > 1e-2

    default = discrete_damping_control(env, state, damping_rate=BRAKING_RATE)
    expected_default, _ = _tiny_reference_ctrl(
        env, state, damping_rate=BRAKING_RATE, gravity_ctrl=None
    )
    np.testing.assert_allclose(default, expected_default, rtol=0.0, atol=1e-12)
    # 注入不同补偿必须改变输出，而不是被内部模型重力静默覆盖。
    assert abs(out_a[0] - default[0]) > 1.0


def test_gravity_control_validated_at_single_boundary() -> None:
    """注入数组在唯一边界验证 shape/finite，非法输入显式拒绝。"""
    env = _TinySingleJointEnv()
    state = np.array([0.3, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="gravity_control"):
        discrete_damping_control(
            env, state, damping_rate=BRAKING_RATE,
            gravity_control=np.array([1.0, 2.0], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="gravity_control"):
        discrete_damping_control(
            env, state, damping_rate=BRAKING_RATE,
            gravity_control=np.array([float("nan")], dtype=np.float64),
        )
    with pytest.raises(ValueError, match="gravity_control"):
        discrete_damping_control(
            env, state, damping_rate=BRAKING_RATE,
            gravity_control=np.zeros((1, 1), dtype=np.float64),
        )


def test_braking_control_passes_injected_gravity_into_discrete_path(
    harness: _R1DHarness,
) -> None:
    """``braking_control`` 真实模型分支必须把控制空间 gravity 透传给唯一制动律。"""
    env = harness.env
    env.reset()
    nq = harness.nq
    state = _state_with_speeds(
        harness, np.array([0.1, -0.2, 0.05, 0.0, 0.3, 0.4, -0.1])
    )
    gravity_a = gravity_control_feedforward(env, state) + 0.7
    gravity_b = gravity_control_feedforward(env, state) - 1.3
    out_a = braking_control(
        state, is_position_mode=False, nq=nq, env=env, gravity=gravity_a
    )
    out_b = braking_control(
        state, is_position_mode=False, nq=nq, env=env, gravity=gravity_b
    )
    expected_a = discrete_damping_control(
        env, state, damping_rate=BRAKING_RATE, gravity_control=gravity_a
    )
    expected_b = discrete_damping_control(
        env, state, damping_rate=BRAKING_RATE, gravity_control=gravity_b
    )
    np.testing.assert_allclose(out_a, expected_a, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(out_b, expected_b, rtol=0.0, atol=1e-10)
    assert float(np.max(np.abs(out_a - out_b))) > 0.1


def test_post_hit_hold_control_passes_injected_gravity_into_discrete_path(
    harness: _R1DHarness,
) -> None:
    """``post_hit_hold_control`` 真实模型分支必须消费传入的 gravity（k=10 不变）。"""
    env = harness.env
    env.reset()
    nq = harness.nq
    state = _state_with_speeds(
        harness, np.array([0.2, -0.1, 0.15, 0.0, 0.25, 0.5, -0.2])
    )
    gravity_a = gravity_control_feedforward(env, state) + 0.5
    out = post_hit_hold_control(
        state, is_position_mode=False, nq=nq, gravity=gravity_a, env=env
    )
    expected = discrete_damping_control(
        env, state, damping_rate=POST_HIT_RATE, gravity_control=gravity_a
    )
    np.testing.assert_allclose(out, expected, rtol=0.0, atol=1e-10)


def test_static_state_with_injected_model_gravity_matches_default() -> None:
    """静止且注入值等于模型重力补偿时，注入路径与默认路径一致（退化语义）。"""
    env = _TinySingleJointEnv()
    state = np.array([0.4, 0.0], dtype=np.float64)
    default = discrete_damping_control(env, state, damping_rate=BRAKING_RATE)
    injected = discrete_damping_control(
        env, state, damping_rate=BRAKING_RATE, gravity_control=default
    )
    np.testing.assert_allclose(injected, default, rtol=0.0, atol=1e-12)


def test_static_state_with_injected_zero_compensation_is_not_hold() -> None:
    """静止但注入 ``f=0`` 时一般 ``qdot_next≠0``、``ctrl≠0``（文档条件语义）。"""
    env = _TinySingleJointEnv()
    state = np.array([0.4, 0.0], dtype=np.float64)
    zeros = np.zeros(1, dtype=np.float64)
    ctrl = discrete_damping_control(
        env, state, damping_rate=BRAKING_RATE, gravity_control=zeros
    )
    expected_ctrl, v_next = _tiny_reference_ctrl(
        env, state, damping_rate=BRAKING_RATE, gravity_ctrl=zeros
    )
    np.testing.assert_allclose(ctrl, expected_ctrl, rtol=0.0, atol=1e-12)
    assert abs(v_next) > 1e-3
    assert abs(float(ctrl[0])) > 1e-3


# ---------------------------------------------------------------------------
# 真实模型下策略调用次数/正确 env-state/异常与拒事实
# ---------------------------------------------------------------------------
class _RecordingGravityPolicy:
    """记录 ``(env, arm_state)`` 与返回值；返回值=模型重力+固定确定性偏移。

    偏移使返回值明显区别于模型默认重力：上层若调用后丢弃该值，
    数值断言与独立公式核对会暴露，而不是被“策略恰好返回默认值”掩盖。
    可注入异常用于验证既有 fail-closed/传播路径。
    """

    def __init__(self, offset: np.ndarray | None = None) -> None:
        self.inner = ActuatorGravityPolicy()
        self.offset = (
            _INJECTED_GRAVITY_OFFSET.copy()
            if offset is None
            else np.asarray(offset, dtype=np.float64).copy()
        )
        self.calls: list[tuple[Any, np.ndarray]] = []
        self.returns: list[np.ndarray] = []
        self.error: Exception | None = None

    def __call__(self, env: Any, arm_state: np.ndarray) -> np.ndarray:
        if self.error is not None:
            raise self.error
        state = np.asarray(arm_state, dtype=np.float64).copy()
        self.calls.append((env, state))
        value = np.asarray(self.inner(env, state), dtype=np.float64) + self.offset
        self.returns.append(value.copy())
        return value


class _BrakingHandoffSpy:
    """包装模块级 ``braking_control``，记录实际交接的 env/state/gravity/结果。

    只观察不改变数值；用于锁定上层调用一次策略、精确传参并消费返回值。
    """

    def __init__(self, original: Any) -> None:
        self._original = original
        self.calls: list[dict[str, Any]] = []

    def __call__(
        self,
        arm_state: np.ndarray,
        *,
        is_position_mode: bool,
        nq: int,
        gravity: np.ndarray | None = None,
        env: Any | None = None,
        scratch: Any | None = None,
    ) -> np.ndarray:
        result = self._original(
            arm_state,
            is_position_mode=is_position_mode,
            nq=nq,
            gravity=gravity,
            env=env,
            scratch=scratch,
        )
        self.calls.append(
            {
                "arm_state": np.asarray(arm_state, dtype=np.float64).copy(),
                "gravity": (
                    None
                    if gravity is None
                    else np.asarray(gravity, dtype=np.float64).copy()
                ),
                "env": env,
                "result": np.asarray(result, dtype=np.float64).copy(),
            }
        )
        return result


def _arm_fingerprint(env: Any) -> dict[str, Any]:
    """live 执行环境只读指纹（S2 隔离断言）。"""
    data = env.data
    return {
        "qpos": np.array(data.qpos, copy=True),
        "qvel": np.array(data.qvel, copy=True),
        "ctrl": np.array(data.ctrl, copy=True),
        "time": float(data.time),
        "ncon": int(data.ncon),
    }


def _assert_fingerprint_unchanged(before: dict[str, Any], after: dict[str, Any]) -> None:
    for key, value in before.items():
        other = after[key]
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(value, other, err_msg=key)
        else:
            assert value == other, key


def _build_safety_with_policy(
    harness: _R1DHarness, policy: Any, *, k_hit: int = 210
) -> Any:
    """按生产同构构造注入给定重力策略的 filter（尾段保持不调用该策略）。"""
    env = harness.env

    def tail_control(arm_state: np.ndarray, *, env: Any = None) -> np.ndarray:
        policy_env = harness.env if env is None else env
        return post_hit_hold_control(
            arm_state,
            is_position_mode=False,
            nq=int(policy_env.NQ),
            control_bounds=np.asarray(policy_env.control_range, dtype=np.float64),
            env=policy_env,
        )

    safety = PredictiveSafetyFilter(
        env,
        harness.limits,
        is_position_mode=False,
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


def test_filter_consumes_policy_gravity_on_live_emergency_braking(
    harness: _R1DHarness,
    arm_ctrl_scale: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """公有 filter 的 live 紧急制动必须恰一次调用策略并消费其返回值。"""
    env = harness.env
    env.reset()
    nq = harness.nq
    recorder = _RecordingGravityPolicy()
    safety = _build_safety_with_policy(harness, recorder)
    spy = _BrakingHandoffSpy(predictive_safety_module.braking_control)
    monkeypatch.setattr(predictive_safety_module, "braking_control", spy)
    x = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    x[5] = 0.5315
    x[nq + 5] = 5.0
    env.set_arm_state(x)
    before = _arm_fingerprint(env)

    u_cmd, is_safe = safety.filter(FIXED_CANDIDATE, x)
    after = _arm_fingerprint(env)

    assert is_safe is False
    assert safety.last_stop_reason is not None
    assert safety.emergency_stop_count >= 1
    _assert_fingerprint_unchanged(before, after)

    live_handoffs = [call for call in spy.calls if call["env"] is safety._env]
    assert live_handoffs, "live 紧急制动必须经唯一离散律交接"
    assert len(recorder.calls) == len(live_handoffs), (
        "每次 live 制动请求必须恰调用注入策略一次，实际 "
        f"{len(recorder.calls)} 次策略 / {len(live_handoffs)} 次交接"
    )
    for index, handoff in enumerate(live_handoffs):
        policy_env, policy_state = recorder.calls[index]
        assert policy_env is handoff["env"] is safety._env
        np.testing.assert_array_equal(policy_state, handoff["arm_state"])
        np.testing.assert_array_equal(recorder.returns[index], handoff["gravity"])
        expected = _independent_injected_control(
            harness,
            handoff["env"],
            handoff["arm_state"],
            handoff["gravity"],
            damping_rate=BRAKING_RATE,
            scale=arm_ctrl_scale,
        )
        np.testing.assert_allclose(handoff["result"], expected, rtol=0.0, atol=1e-10)
    np.testing.assert_array_equal(u_cmd, live_handoffs[-1]["result"])
    ignored_return = _independent_injected_control(
        harness,
        env,
        live_handoffs[-1]["arm_state"],
        gravity_control_feedforward(env, live_handoffs[-1]["arm_state"]),
        damping_rate=BRAKING_RATE,
        scale=arm_ctrl_scale,
    )
    assert float(np.max(np.abs(u_cmd - ignored_return))) > 0.1, (
        "丢弃策略返回值（回退模型重力）应产生明显不同的 live 制动命令"
    )


def test_filter_consumes_policy_gravity_in_workspace_braking(
    harness: _R1DHarness,
    arm_ctrl_scale: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """900 预算有限恢复续段的制动必须恰一次调用策略（正确 workspace env-state）。"""
    env = harness.env
    env.reset()
    recorder = _RecordingGravityPolicy()
    safety = _build_safety_with_policy(harness, recorder)
    spy = _BrakingHandoffSpy(predictive_safety_module.braking_control)
    monkeypatch.setattr(predictive_safety_module, "braking_control", spy)
    state = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    before = _arm_fingerprint(env)

    _u_cmd, is_safe = safety.filter(FIXED_CANDIDATE, state)
    after = _arm_fingerprint(env)

    assert is_safe is True
    assert safety.verified_braking_count == 0
    _assert_fingerprint_unchanged(before, after)
    workspace_handoffs = [
        call
        for call in spy.calls
        if call["env"] is not None and call["env"] is not safety._env
    ]
    assert len(workspace_handoffs) >= 10, (
        "900 预算有限恢复续段应多次经唯一离散律交接，实际 "
        f"{len(workspace_handoffs)} 次"
    )
    assert len(recorder.calls) == len(workspace_handoffs), (
        "每次 workspace 制动请求必须恰调用注入策略一次，实际 "
        f"{len(recorder.calls)} 次策略 / {len(workspace_handoffs)} 次交接"
    )
    workspace_env = workspace_handoffs[0]["env"]
    assert all(call["env"] is workspace_env for call in workspace_handoffs)
    assert not any(env_used is safety._env for env_used, _ in recorder.calls), (
        "预测/恢复制动不得绑定 live 环境"
    )
    for index, handoff in enumerate(workspace_handoffs):
        policy_env, policy_state = recorder.calls[index]
        assert policy_env is handoff["env"] is workspace_env
        np.testing.assert_array_equal(policy_state, handoff["arm_state"])
        np.testing.assert_array_equal(recorder.returns[index], handoff["gravity"])
    samples = (0, len(workspace_handoffs) // 2, len(workspace_handoffs) - 1)
    for index in samples:
        handoff = workspace_handoffs[index]
        expected = _independent_injected_control(
            harness,
            handoff["env"],
            handoff["arm_state"],
            handoff["gravity"],
            damping_rate=BRAKING_RATE,
            scale=arm_ctrl_scale,
        )
        np.testing.assert_allclose(handoff["result"], expected, rtol=0.0, atol=1e-10)
    sample_handoff = workspace_handoffs[len(workspace_handoffs) // 2]
    ignored_return = _independent_injected_control(
        harness,
        workspace_env,
        sample_handoff["arm_state"],
        gravity_control_feedforward(workspace_env, sample_handoff["arm_state"]),
        damping_rate=BRAKING_RATE,
        scale=arm_ctrl_scale,
    )
    assert float(np.max(np.abs(sample_handoff["result"] - ignored_return))) > 0.1, (
        "丢弃策略返回值（回退模型重力）应产生明显不同的 workspace 制动命令"
    )


def test_filter_policy_exception_fails_closed(harness: _R1DHarness) -> None:
    """注入策略抛异常必须沿既有 fail-closed 拒绝，绝不静默回退模型默认重力。"""
    env = harness.env
    env.reset()
    recorder = _RecordingGravityPolicy()
    recorder.error = RuntimeError("gravity policy boom")
    safety = _build_safety_with_policy(harness, recorder)
    state = np.asarray(env.get_arm_state(), dtype=np.float64).copy()

    u_cmd, is_safe = safety.filter(FIXED_CANDIDATE, state)

    assert is_safe is False
    assert safety.last_stop_reason is not None
    assert "RuntimeError" in safety.last_stop_reason
    assert safety.emergency_stop_count >= 1
    np.testing.assert_array_equal(u_cmd, np.zeros(int(env.NU)))


def test_repair_initial_sequence_consumes_policy_on_isolated_env(
    harness: _R1DHarness,
    arm_ctrl_scale: np.ndarray,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """初值修复的制动必须恰一次调用策略、用隔离克隆/正确状态且实际消费选择值。"""
    env = harness.env
    env.reset()
    nu = int(env.NU)
    recorder = _RecordingGravityPolicy()
    facts = ExecutionSafetyFacts(
        env,
        harness.limits,
        is_position_mode=False,
        enable_x_wall=False,
        gravity_control=recorder,
    )
    spy = _BrakingHandoffSpy(execution_safety_module.braking_control)
    monkeypatch.setattr(execution_safety_module, "braking_control", spy)
    state = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    state[5] = 0.5315
    env.set_arm_state(state)
    before = _arm_fingerprint(env)
    u_max = np.asarray(env.control_range, dtype=np.float64)[:, 1]
    U_init = np.tile(u_max, (4, 1)).astype(np.float64)

    repaired = facts.repair_initial_sequence(state, U_init)
    after = _arm_fingerprint(env)

    assert repaired is not None
    assert repaired.shape == (4, nu)
    bounds = np.asarray(env.control_range, dtype=np.float64)
    assert np.all(repaired >= bounds[:, 0] - 1e-12)
    assert np.all(repaired <= bounds[:, 1] + 1e-12)
    _assert_fingerprint_unchanged(before, after)

    kin = facts._kin
    handoffs = spy.calls
    assert handoffs, "带越限初态的修复必须经唯一离散律交接"
    assert len(recorder.calls) == len(handoffs), (
        "每次初值修复制动请求必须恰调用注入策略一次，实际 "
        f"{len(recorder.calls)} 次策略 / {len(handoffs)} 次交接"
    )
    for index, handoff in enumerate(handoffs):
        policy_env, policy_state = recorder.calls[index]
        assert policy_env is handoff["env"] is kin, "初值修复必须在隔离克隆环境上取策略值"
        np.testing.assert_array_equal(policy_state, handoff["arm_state"])
        np.testing.assert_array_equal(recorder.returns[index], handoff["gravity"])
        expected = _independent_injected_control(
            harness,
            handoff["env"],
            handoff["arm_state"],
            handoff["gravity"],
            damping_rate=BRAKING_RATE,
            scale=arm_ctrl_scale,
        )
        np.testing.assert_allclose(handoff["result"], expected, rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(recorder.calls[0][1], state, rtol=0.0, atol=1e-12)

    # 实际消费 selected 值：被替换行必须是“策略制动值（裁剪）与 U_init 的 beta 组合”。
    lo, hi = bounds[:, 0], bounds[:, 1]
    clipped_u0 = np.clip(U_init, lo, hi)
    brake_options = [np.clip(handoff["result"], lo, hi) for handoff in handoffs]
    different_rows = np.flatnonzero(np.any(repaired != clipped_u0, axis=1))
    assert different_rows.size >= 1, "带越限初态的修复必须替换至少一行"
    row = int(different_rows[0])
    betas = (0.8, 0.6, 0.4, 0.2, 0.0)
    best_error = np.inf
    matched = False
    for u_brake in brake_options:
        for beta in betas:
            candidate = np.clip(
                beta * clipped_u0[row] + (1.0 - beta) * u_brake, lo, hi
            )
            error = float(np.max(np.abs(candidate - repaired[row])))
            best_error = min(best_error, error)
            if error <= 1e-12:
                matched = True
    assert matched, (
        f"修复行 {row} 未包含注入策略制动值的任何 beta 组合，最小偏差 {best_error!r}"
    )


def test_repair_initial_sequence_policy_exception_propagates(
    harness: _R1DHarness,
) -> None:
    """初值修复的策略异常必须沿既有错误路径传播，不被静默吞掉或回退默认重力。"""
    env = harness.env
    env.reset()
    recorder = _RecordingGravityPolicy()
    recorder.error = RuntimeError("gravity policy boom")
    facts = ExecutionSafetyFacts(
        env,
        harness.limits,
        is_position_mode=False,
        enable_x_wall=False,
        gravity_control=recorder,
    )
    state = np.asarray(env.get_arm_state(), dtype=np.float64).copy()
    state[5] = 0.5315
    env.set_arm_state(state)
    u_max = np.asarray(env.control_range, dtype=np.float64)[:, 1]
    U_init = np.tile(u_max, (4, 1)).astype(np.float64)

    with pytest.raises(RuntimeError, match="gravity policy boom"):
        facts.repair_initial_sequence(state, U_init)
