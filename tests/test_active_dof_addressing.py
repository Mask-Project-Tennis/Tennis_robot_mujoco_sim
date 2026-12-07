"""PT-R1-01：主动关节 dof 地址（不得用 ``[:nu]`` 前缀切片）回归测试。

R1D 执行模型 ``nv=13``：球自由关节 dof ``0..5``、主动关节 dof ``6..12``。
旧实现按 ``[:nu]`` 前缀取 ``qfrc_actuator`` / ``qfrc_applied`` 与 ``mj_rne``
偏置，会把球 dof 的分量混入执行层 ``tau_history`` 与恢复保持前馈。本文件用
最小 fake 环境与小规模 MjModel（不加载真实模型、不跑完整回合）固定：

* ``V12RobotBundle.active_dof_indices`` 由绑定导出，长度/范围/重复校验；
* ``SimComponent.tau_history`` 按绑定主动 dof 地址取力（含非连续顺序）；
* 旧直接构造路径从已有环境绑定 / MuJoCo 执行器传动推导地址；
* 解析优先级：显式参数 > 环境绑定 > 模型事实，且合法地址原样保留；
* 缺事实（无显式/绑定/模型事实）必须拒绝，不得静默回退 ``[:nu]`` 前缀；
* 非法地址矩阵：负值/越界/重复/非整数（含布尔）/指向球自由关节；
* 恢复保持力矩模式前馈按主动 dof 地址取 ``mj_rne`` 偏置；
* 位置模式不依赖 dof 地址。
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.tube_types import TubeConfig
from src.sim.episode.assessment.recovery import _hold_control
from src.sim.v12_robot_adapter import V12RobotBundle

_NQ = 7
_NU = 7
_NV = 13
# R1D 执行模型：球自由关节 dof 0..5 在前，主动关节 dof 6..12 在后。
_ACTIVE_DOF_INDICES = (6, 7, 8, 9, 10, 11, 12)

# 小规模执行模型：自由球关节在前 + 两条铰链（主动关节 dof 6,7）。
_PROBE_XML = """
<mujoco model="active_dof_probe">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="ball" pos="0 0 2">
      <freejoint name="ball_free"/>
      <geom name="ball" size="0.03"/>
    </body>
    <body name="base">
      <joint name="j1" type="hinge" axis="0 1 0"/>
      <geom size="0.04"/>
      <body name="link2" pos="0.2 0 0">
        <joint name="j2" type="hinge" axis="0 1 0"/>
        <geom pos="0.1 0 0" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-50 50"/>
    <motor name="m2" joint="j2" ctrlrange="-50 50"/>
  </actuator>
</mujoco>
"""


# ── 最小 fake：SimComponent 执行环境（R1D 布局）──────────────────────


class _FakeData:
    """只暴露 SimComponent.execute 读取的字段。"""

    def __init__(self, nv: int) -> None:
        self.ncon = 0
        self.contact: list[Any] = []
        self.xpos = np.zeros((2, 3), dtype=np.float64)
        self.qfrc_actuator = np.zeros(nv, dtype=np.float64)
        self.qfrc_applied = np.zeros(nv, dtype=np.float64)


class _FakeR1DExecutionEnv:
    """R1D 布局执行环境替身（球 dof 0..5、主动关节 dof 6..12）。"""

    def __init__(self, *, with_binding: bool = True) -> None:
        self.NQ = _NQ
        self.NU = _NU
        self.NV = _NV
        self.dt = 0.005
        self.model = SimpleNamespace(nv=_NV)
        self.data = _FakeData(_NV)
        if with_binding:
            self.binding = SimpleNamespace(qvel_indices=_ACTIVE_DOF_INDICES)
        self.control_range = np.tile(
            np.array([-100.0, 100.0], dtype=np.float64), (_NU, 1),
        )
        self._state = np.zeros(2 * _NQ, dtype=np.float64)
        self._ball_pos = np.array([0.3, 0.0, 1.0], dtype=np.float64)

    def update_kinematics(self) -> None:
        return None

    def get_ball_pos(self) -> np.ndarray:
        return self._ball_pos.copy()

    def get_ball_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_normal(self) -> np.ndarray:
        return np.array([0.0, -1.0, 0.0], dtype=np.float64)

    def get_racket_face_speed(self) -> float:
        return 0.0

    def set_arm_collision(self, enabled: bool) -> None:
        self.collision = bool(enabled)

    def step_full(
        self, u_cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nq = int(self.NQ)
        self._state[:nq] = np.asarray(u_cmd[:nq], dtype=np.float64)
        return (
            self._state.copy(),
            self._ball_pos.copy(),
            np.zeros(3, dtype=np.float64),
        )


def _default_target() -> ExecutionTarget:
    """构造真实接受窗口的最小执行目标（数值与旧假 MPC 事实逐字一致）。

    执行端不再持有/私读规划器对象；本目标的 k_hit/p_hit/n_des 与旧
    ``SimpleNamespace(_k_hit=50, _p_hit=..., _n_des=...)`` 逐字相同。
    """
    return ExecutionTarget(
        k_hit=50,
        p_hit=np.array([0.30, 0.0, 1.00], dtype=np.float64),
        n_des=np.array([0.0, -1.0, 0.0], dtype=np.float64),
    )


def _prepare_step(sim: SimComponent) -> None:
    """在 execute 前交付本步执行目标（S2：execute 必须有未被消费的 prepare）。"""
    sim.prepare_execution_step(_default_target())


def _sim(env: Any, active_dof_indices: tuple[int, ...] | None = None) -> SimComponent:
    """构造被测 SimComponent（只传可选 dof 地址，构造不再接收 MPC）。"""
    kwargs: dict[str, Any] = {}
    if active_dof_indices is not None:
        kwargs["active_dof_indices"] = active_dof_indices
    return SimComponent(
        env=env,
        robot_limits=SimpleNamespace(
            qdot_max=np.full(int(env.NU), 10.0, dtype=np.float64),
        ),
        init_q=np.zeros(int(env.NQ), dtype=np.float64),
        is_position_mode=False,
        hard_x_body_ids=[],
        initial_hitting_tube=None,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        **kwargs,
    )


def _fill_effort(env: Any) -> tuple[np.ndarray, np.ndarray]:
    """写入可区分的广义力：球 dof 用大哨兵值，主动 dof 用递增小值。"""
    actuator = np.array(
        [1000.0 + i for i in range(_NV)], dtype=np.float64,
    )
    applied = np.array(
        [2000.0 + i for i in range(_NV)], dtype=np.float64,
    )
    env.data.qfrc_actuator[:] = actuator
    env.data.qfrc_applied[:] = applied
    return actuator, applied


def _probe_env(
    *,
    binding: tuple[int, ...] | None = None,
) -> _FakeR1DExecutionEnv:
    """构造小规模模型事实执行环境（球 dof 0..5 在前，主动 dof 6,7）。

    Args:
        binding: 可选的绑定 dof 地址；``None`` 表示环境没有绑定属性
            （仅模型事实可用）。

    Returns:
        NQ=NU=2、model 为真实小规模 MjModel 的执行环境替身。
    """
    model = mujoco.MjModel.from_xml_string(_PROBE_XML)
    env = _FakeR1DExecutionEnv(with_binding=False)
    env.NQ = 2
    env.NU = 2
    env.NV = int(model.nv)
    env.model = model
    env.data = _FakeData(int(model.nv))
    env.control_range = np.tile(
        np.array([-50.0, 50.0], dtype=np.float64), (2, 1),
    )
    env._state = np.zeros(4, dtype=np.float64)
    if binding is not None:
        env.binding = SimpleNamespace(qvel_indices=binding)
    return env


# ── 1. SimComponent.tau_history：按绑定主动 dof 地址取力 ──────────────


def test_effort_excludes_ball_and_inactive_dofs() -> None:
    """tau_history 不得混入球/非主动 dof 的广义力（旧前缀切片会混入）。"""
    env = _FakeR1DExecutionEnv()
    actuator, applied = _fill_effort(env)
    sim = _sim(env)
    _prepare_step(sim)
    sim.execute(np.zeros(_NU, dtype=np.float64))

    assert len(sim.tau_history) == 1
    expected = actuator[list(_ACTIVE_DOF_INDICES)] + applied[list(_ACTIVE_DOF_INDICES)]
    np.testing.assert_array_equal(sim.tau_history[0], expected)


def test_effort_uses_non_contiguous_binding_order() -> None:
    """显式地址按绑定顺序取力，容许非连续/非升序 dof 地址。"""
    env = _FakeR1DExecutionEnv(with_binding=False)
    actuator, applied = _fill_effort(env)
    mapping = (12, 7, 10, 6, 11, 9, 8)
    sim = _sim(env, active_dof_indices=mapping)
    _prepare_step(sim)
    sim.execute(np.zeros(_NU, dtype=np.float64))

    expected = actuator[list(mapping)] + applied[list(mapping)]
    np.testing.assert_array_equal(sim.tau_history[0], expected)


def test_effort_derives_active_dofs_from_env_binding() -> None:
    """未显式传地址时，直接构造路径从已有环境绑定推导 dof 地址。"""
    env = _FakeR1DExecutionEnv()
    actuator, applied = _fill_effort(env)
    sim = _sim(env)
    _prepare_step(sim)
    sim.execute(np.zeros(_NU, dtype=np.float64))

    expected = actuator[list(_ACTIVE_DOF_INDICES)] + applied[list(_ACTIVE_DOF_INDICES)]
    np.testing.assert_array_equal(sim.tau_history[0], expected)


def test_effort_derives_active_dofs_from_model_actuators() -> None:
    """无绑定属性时，从执行器传动目标关节推导主动 dof 地址。"""
    env = _probe_env()
    actuator = np.array([300.0 + i for i in range(env.NV)], dtype=np.float64)
    applied = np.array([500.0 + i for i in range(env.NV)], dtype=np.float64)
    env.data.qfrc_actuator[:] = actuator
    env.data.qfrc_applied[:] = applied
    sim = _sim(env)
    _prepare_step(sim)
    sim.execute(np.zeros(2, dtype=np.float64))

    expected = actuator[[6, 7]] + applied[[6, 7]]
    np.testing.assert_array_equal(sim.tau_history[0], expected)


def test_explicit_addresses_override_env_binding() -> None:
    """显式地址优先于环境绑定；两者都不得被模型解析覆盖。"""
    env = _FakeR1DExecutionEnv()
    actuator, applied = _fill_effort(env)
    mapping = (12, 7, 10, 6, 11, 9, 8)
    sim = _sim(env, active_dof_indices=mapping)
    _prepare_step(sim)
    sim.execute(np.zeros(_NU, dtype=np.float64))

    expected = actuator[list(mapping)] + applied[list(mapping)]
    np.testing.assert_array_equal(sim.tau_history[0], expected)
    binding_expected = (
        actuator[list(_ACTIVE_DOF_INDICES)] + applied[list(_ACTIVE_DOF_INDICES)]
    )
    assert not np.array_equal(expected, binding_expected)


def test_binding_overrides_model_facts() -> None:
    """绑定顺序优先于模型执行器顺序（模型为 6,7，绑定为 7,6）。"""
    env = _probe_env(binding=(7, 6))
    actuator = np.array(
        [300.0 + i for i in range(env.NV)], dtype=np.float64,
    )
    applied = np.array(
        [500.0 + i for i in range(env.NV)], dtype=np.float64,
    )
    env.data.qfrc_actuator[:] = actuator
    env.data.qfrc_applied[:] = applied
    sim = _sim(env)
    _prepare_step(sim)
    sim.execute(np.zeros(2, dtype=np.float64))

    expected = actuator[[7, 6]] + applied[[7, 6]]
    np.testing.assert_array_equal(sim.tau_history[0], expected)
    model_order = actuator[[6, 7]] + applied[[6, 7]]
    assert not np.array_equal(expected, model_order)


# ── 1b. 缺事实/非法地址：信息不足必须拒绝，不得前缀回退 ─────────────


def test_missing_addressing_facts_are_rejected() -> None:
    """无显式地址、无真实绑定、无可验证模型事实 → 拒绝构造。"""
    env = _FakeR1DExecutionEnv(with_binding=False)  # model 只有 nv=13
    with pytest.raises(ValueError, match="active_dof_indices") as exc_info:
        _sim(env)
    message = str(exc_info.value)
    assert "无法确定主动关节 dof 地址" in message
    assert "_FakeR1DExecutionEnv" in message
    assert "binding" in message


def test_missing_model_and_binding_are_rejected() -> None:
    """环境连 model 都没有时同样拒绝，不得回退前缀。"""
    env = _FakeR1DExecutionEnv(with_binding=False)
    del env.model
    with pytest.raises(ValueError, match="active_dof_indices"):
        _sim(env)


def test_incomplete_model_facts_are_rejected() -> None:
    """模型事实不完整（只有 actuator_trnid、缺 jnt_dofadr）→ 拒绝。"""
    env = _FakeR1DExecutionEnv(with_binding=False)
    env.model = SimpleNamespace(
        nv=_NV,
        actuator_trnid=np.zeros((_NU, 2), dtype=int),
    )
    with pytest.raises(ValueError, match="模型事实不完整"):
        _sim(env)


@pytest.mark.parametrize(
    ("mapping", "match"),
    [
        ((6, 7, 8, 9, 10, 11), "长度"),
        ((6, 7, 8, 9, 10, 11, 13), "越界"),
        ((6, 7, 8, 9, 10, 11, -1), "不得为负"),
        ((6, 7, 8, 9, 10, 11, 11), "重复"),
        ((6.0, 7, 8, 9, 10, 11, 12), "非整数"),
        ((6, 7, 8, 9, 10, 11, True), "非整数"),
    ],
)
def test_explicit_active_dofs_reject_illegal_indices(
    mapping: tuple[Any, ...],
    match: str,
) -> None:
    """显式地址非法矩阵：长度/越界/负值/重复/非整数（含布尔）。"""
    env = _FakeR1DExecutionEnv(with_binding=False)  # nv=13
    with pytest.raises(ValueError, match=match):
        _sim(env, active_dof_indices=mapping)  # type: ignore[arg-type]


def test_binding_active_dofs_reject_ball_addresses() -> None:
    """绑定地址指向球自由关节 dof 时拒绝（模型事实可判定非执行器 dof）。"""
    env = _probe_env(binding=(0, 1))  # 0/1 为球自由关节 dof
    with pytest.raises(ValueError, match="球自由关节"):
        _sim(env)


@pytest.mark.parametrize(
    ("binding", "match"),
    [
        ((6,), "长度"),
        ((6, 7, 6), "长度"),
        ((6, 6), "重复"),
        ((6.0, 7.0), "非整数"),
        ((6, 9), "越界"),
        ((7, -1), "不得为负"),
    ],
)
def test_binding_active_dofs_reject_illegal_indices(
    binding: tuple[Any, ...],
    match: str,
) -> None:
    """绑定地址非法矩阵：长度/重复/非整数/越界/负值同样拒绝。"""
    env = _probe_env(binding=binding)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=match):
        _sim(env)


def test_explicit_active_dofs_reject_ball_addresses() -> None:
    """显式地址指向球自由关节 dof 时拒绝（不得采信调用方任意地址）。"""
    env = _probe_env()  # 模型主动 dof 6,7；0,1 为球 dof
    with pytest.raises(ValueError, match="球自由关节"):
        _sim(env, active_dof_indices=(0, 1))


# ── 2. V12RobotBundle.active_dof_indices：只读、来源绑定、校验 ────────


def _bundle(
    *,
    qvel_indices: tuple[int, ...],
    nu: int = _NU,
    nv: int = _NV,
) -> V12RobotBundle:
    """构造只关心主动 dof 地址的 V12RobotBundle（其余字段为最小事实）。"""
    return V12RobotBundle(
        robot_id="unitree_r1d",
        joint_names=tuple(f"joint_{i}" for i in range(nu)),
        execution=SimpleNamespace(NU=nu, model=SimpleNamespace(nv=nv)),
        planning=SimpleNamespace(),
        robot_limits=SimpleNamespace(),
        init_q=np.zeros(nu, dtype=np.float64),
        geometry=SimpleNamespace(),
        protected_contacts=(),
        x_wall=SimpleNamespace(),
        planning_env_factory=lambda: SimpleNamespace(),
        _qvel_indices=tuple(qvel_indices),
    )


def test_bundle_active_dof_indices_follows_binding() -> None:
    """bundle 暴露的 dof 地址来自绑定 qvel_indices（R1D 为 6..12）。"""
    bundle = _bundle(qvel_indices=_ACTIVE_DOF_INDICES)
    assert bundle.active_dof_indices == _ACTIVE_DOF_INDICES
    with pytest.raises(AttributeError):
        bundle.active_dof_indices = (0, 1, 2, 3, 4, 5, 6)  # type: ignore[misc]


@pytest.mark.parametrize(
    "qvel_indices",
    [
        (6, 7, 8, 9, 10, 11),  # 长度与 NU 不符
        (6, 7, 8, 9, 10, 11, 13),  # 越界（nv=13）
        (6, 7, 8, 9, 10, 11, 11),  # 重复地址
    ],
)
def test_bundle_active_dof_indices_rejects_bad_mapping(
    qvel_indices: tuple[int, ...],
) -> None:
    """绑定地址不合法时拒绝暴露（不得静默截断/回退前缀）。"""
    bundle = _bundle(qvel_indices=qvel_indices)
    with pytest.raises(ValueError):
        _ = bundle.active_dof_indices


# ── 3. 恢复保持（力矩模式）：前馈按主动 dof 地址取 mj_rne 偏置 ────────


def _recovery_prep(
    *,
    active_dof_indices: tuple[int, ...] | None,
    is_position_mode: bool = False,
) -> tuple[SimpleNamespace, mujoco.MjModel, mujoco.MjData]:
    """构造恢复保持所需的最小 prep（小模型 nv=8，主动 dof 6,7）。"""
    model = mujoco.MjModel.from_xml_string(_PROBE_XML)
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qpos[2] = 2.0
    data.qpos[7] = 0.4
    data.qpos[8] = -0.3
    mujoco.mj_forward(model, data)
    bundle_kwargs: dict[str, Any] = {
        "hold_kp": np.full(2, 10.0, dtype=np.float64),
        "hold_kd": np.zeros(2, dtype=np.float64),
    }
    if active_dof_indices is not None:
        bundle_kwargs["active_dof_indices"] = active_dof_indices
    prep = SimpleNamespace(
        is_position_mode=is_position_mode,
        bundle=SimpleNamespace(**bundle_kwargs),
        execution=SimpleNamespace(model=model, data=data, NQ=2, NU=2),
    )
    return prep, model, data


def _reference_bias(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """独立参考：同一 qpos/qvel 下 zero-qacc 的 RNE 偏置（全部 dof）。"""
    reference = mujoco.MjData(model)
    reference.qpos[:] = data.qpos
    reference.qvel[:] = data.qvel
    mujoco.mj_forward(model, reference)
    reference.qacc[:] = 0.0
    bias = np.zeros(int(model.nv), dtype=np.float64)
    mujoco.mj_rne(model, reference, 0, bias)
    return bias


def test_recovery_bias_uses_active_dofs() -> None:
    """力矩恢复前馈按主动 dof 6,7 取偏置；旧前缀会误用球 dof 0,1。"""
    prep, model, data = _recovery_prep(active_dof_indices=(6, 7))
    q_ref = np.array([0.55, -0.10], dtype=np.float64)
    arm_state = np.array([0.40, -0.30, 0.0, 0.0], dtype=np.float64)

    control = _hold_control(
        prep=prep, q_ref=q_ref, arm_state=arm_state, nq=2, nu=2,
    )

    bias = _reference_bias(model, data)
    expected = (
        10.0 * (q_ref - arm_state[:2])
        - 0.0 * arm_state[2:]
        + bias[[6, 7]]
    )
    ctrl_range = np.asarray(model.actuator_ctrlrange[:2], dtype=np.float64)
    expected = np.clip(expected, ctrl_range[:, 0], ctrl_range[:, 1])
    np.testing.assert_allclose(control, expected, rtol=0.0, atol=1e-12)
    # 球 dof 偏置与主动 dof 偏置必须可区分，否则本测试无鉴别力。
    assert not np.allclose(bias[[0, 1]], bias[[6, 7]])


def test_recovery_bias_respects_binding_order() -> None:
    """前馈按绑定顺序（可为非升序）取主动 dof 偏置。"""
    prep, model, data = _recovery_prep(active_dof_indices=(7, 6))
    q_ref = np.array([0.55, -0.10], dtype=np.float64)
    arm_state = np.array([0.40, -0.30, 0.0, 0.0], dtype=np.float64)
    control = _hold_control(
        prep=prep, q_ref=q_ref, arm_state=arm_state, nq=2, nu=2,
    )
    bias = _reference_bias(model, data)
    expected = 10.0 * (q_ref - arm_state[:2]) + bias[[7, 6]]
    ctrl_range = np.asarray(model.actuator_ctrlrange[:2], dtype=np.float64)
    expected = np.clip(expected, ctrl_range[:, 0], ctrl_range[:, 1])
    np.testing.assert_allclose(control, expected, rtol=0.0, atol=1e-12)


def test_recovery_position_mode_does_not_need_active_dofs() -> None:
    """位置模式直接返回目标角，不依赖 dof 地址（不因缺失而失败）。"""
    prep, _model, _data = _recovery_prep(
        active_dof_indices=None, is_position_mode=True,
    )
    q_ref = np.array([0.1, 0.2], dtype=np.float64)
    control = _hold_control(
        prep=prep,
        q_ref=q_ref,
        arm_state=np.zeros(4, dtype=np.float64),
        nq=2,
        nu=2,
    )
    np.testing.assert_array_equal(control, q_ref)


def test_recovery_torque_mode_requires_active_dofs() -> None:
    """力矩模式缺少冻结主动 dof 地址时给出明确错误，不得静默前缀回退。"""
    prep, _model, _data = _recovery_prep(active_dof_indices=None)
    with pytest.raises(ValueError, match="active_dof_indices"):
        _hold_control(
            prep=prep,
            q_ref=np.array([0.1, 0.2], dtype=np.float64),
            arm_state=np.zeros(4, dtype=np.float64),
            nq=2,
            nu=2,
        )


# R1D 同构最小执行模型：球自由关节在前 + 7 条铰链（nq=14, nv=13, nu=7）。
_R1D_RECOVERY_XML = """
<mujoco model="r1d_active_dof_probe">
  <compiler angle="radian"/>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="ball" pos="0 0 2">
      <freejoint name="ball_free"/>
      <geom name="ball" size="0.03"/>
    </body>
    <body name="base">
      <geom size="0.04"/>
      <body name="l1" pos="0.2 0 0">
        <joint name="j1" type="hinge" axis="0 1 0"/>
        <geom pos="0.1 0 0" size="0.03"/>
        <body name="l2" pos="0.2 0 0">
          <joint name="j2" type="hinge" axis="0 1 0"/>
          <geom pos="0.1 0 0" size="0.03"/>
          <body name="l3" pos="0.2 0 0">
            <joint name="j3" type="hinge" axis="0 1 0"/>
            <geom pos="0.1 0 0" size="0.03"/>
            <body name="l4" pos="0.2 0 0">
              <joint name="j4" type="hinge" axis="0 1 0"/>
              <geom pos="0.1 0 0" size="0.03"/>
              <body name="l5" pos="0.2 0 0">
                <joint name="j5" type="hinge" axis="0 1 0"/>
                <geom pos="0.1 0 0" size="0.03"/>
                <body name="l6" pos="0.2 0 0">
                  <joint name="j6" type="hinge" axis="0 1 0"/>
                  <geom pos="0.1 0 0" size="0.03"/>
                  <body name="l7" pos="0.2 0 0">
                    <joint name="j7" type="hinge" axis="0 1 0"/>
                    <geom pos="0.1 0 0" size="0.03"/>
                  </body>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" ctrlrange="-50 50"/>
    <motor name="m2" joint="j2" ctrlrange="-50 50"/>
    <motor name="m3" joint="j3" ctrlrange="-50 50"/>
    <motor name="m4" joint="j4" ctrlrange="-50 50"/>
    <motor name="m5" joint="j5" ctrlrange="-50 50"/>
    <motor name="m6" joint="j6" ctrlrange="-50 50"/>
    <motor name="m7" joint="j7" ctrlrange="-50 50"/>
  </actuator>
</mujoco>
"""


def _r1d_recovery_prep() -> tuple[mujoco.MjModel, mujoco.MjData, SimpleNamespace]:
    """R1D 同构执行模型上的恢复保持 prep（nv=13：球 dof 0..5、主动 dof 6..12）。"""
    model = mujoco.MjModel.from_xml_string(_R1D_RECOVERY_XML)
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qpos[2] = 2.0
    data.qpos[7:] = np.linspace(0.05, 0.35, 7)
    mujoco.mj_forward(model, data)
    prep = SimpleNamespace(
        is_position_mode=False,
        bundle=SimpleNamespace(
            hold_kp=np.full(7, 10.0, dtype=np.float64),
            hold_kd=np.full(7, 0.5, dtype=np.float64),
            active_dof_indices=tuple(range(6, 13)),
        ),
        execution=SimpleNamespace(model=model, data=data, NQ=7, NU=7),
    )
    return model, data, prep


def test_recovery_bias_uses_r1d_nv13_active_dofs() -> None:
    """R1D 同构 nv=13：前馈偏置只取主动 dof 6..12，旧前缀会混入球 dof。"""
    model, data, prep = _r1d_recovery_prep()
    q_ref = np.linspace(0.10, 0.70, 7)
    arm_state = np.concatenate(
        [np.linspace(0.05, 0.65, 7), np.full(7, 0.2, dtype=np.float64)]
    )
    control = _hold_control(
        prep=prep, q_ref=q_ref, arm_state=arm_state, nq=7, nu=7,
    )

    bias = _reference_bias(model, data)
    ctrl_range = np.asarray(model.actuator_ctrlrange[:7], dtype=np.float64)
    feedback = 10.0 * (q_ref - arm_state[:7]) - 0.5 * arm_state[7:]
    expected = np.clip(
        feedback + bias[list(range(6, 13))], ctrl_range[:, 0], ctrl_range[:, 1],
    )
    np.testing.assert_allclose(control, expected, rtol=0.0, atol=1e-12)
    # 鉴别力：旧 `[:nu]` 前缀（球 dof 0..5 + 主动 dof 6）与正确结果不同。
    prefix = np.clip(feedback + bias[:7], ctrl_range[:, 0], ctrl_range[:, 1])
    assert not np.allclose(control, prefix)
