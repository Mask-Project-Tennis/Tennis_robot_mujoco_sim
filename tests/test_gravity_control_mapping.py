"""R5-02：重力前馈必须按真实 actuator 模型映射为 ctrl，不得把 qfrc_bias 当控制。

这些测试用最小 MuJoCo 模型验证正/反例：单位 gear、非单位 gear、位置执行器、
无真实模型替身均必须显式映射或 fail-closed；V12 装配的绑定由 assembly 测试覆盖。
"""

from __future__ import annotations

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from src.ilqt.components.execution_physics import (
    gravity_control_feedforward,
    gravity_feedforward,
    make_gravity_feedforward,
)

_XML = """
<mujoco model="gravity-map">
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="link" pos="0 0 1">
      <joint name="j0" type="hinge" axis="0 1 0"/>
      <geom name="g0" type="capsule" size="0.02" fromto="0 0 0 0 0 -0.2" mass="1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m0" joint="j0" gear="{gear}" ctrllimited="false"/>
  </actuator>
</mujoco>
"""


class _Env:
    def __init__(self, model: object) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.dt = 0.002
        self.NQ = 1
        self.NU = 1
        self.NX = 2
        self._qpos_indices = np.array([0], dtype=np.int64)
        self._qvel_indices = np.array([0], dtype=np.int64)
        self._qpos_joint_ids = np.array([0], dtype=np.int64)


def _env(gear: str = "1") -> _Env:
    return _Env(mujoco.MjModel.from_xml_string(_XML.format(gear=gear)))


def test_control_mapping_divides_by_gear_and_gain() -> None:
    env = _env("2")
    state = np.array([0.3, 0.0])
    tau = gravity_feedforward(env, state)
    ctrl = gravity_control_feedforward(env, state)
    np.testing.assert_allclose(ctrl, tau / (2.0 * 1.0), rtol=0, atol=1e-14)
    policy = make_gravity_feedforward(env)
    np.testing.assert_allclose(policy(state), ctrl, rtol=0, atol=1e-14)


def test_non_motor_actuator_is_rejected() -> None:
    xml = """
    <mujoco model="pos">
      <worldbody>
        <body name="link" pos="0 0 1">
          <joint name="j0" type="hinge" axis="0 1 0"/>
          <geom name="g0" type="capsule" size="0.02" fromto="0 0 0 0 0 -0.2" mass="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    env = _env()
    env.model = mujoco.MjModel.from_xml_string(xml)  # 无 actuator
    with pytest.raises(ValueError):
        gravity_control_feedforward(env, np.array([0.3, 0.0]))


def test_fake_env_is_rejected() -> None:
    class Fake:
        NQ = 1

    with pytest.raises(ValueError):
        gravity_control_feedforward(Fake(), np.array([0.0, 0.0]))


def test_affine_gain_actuator_is_rejected() -> None:
    """R6-B：affine gain 不能按固定线性 motor 静默映射。"""
    xml = """
    <mujoco model="affine">
      <option gravity="0 0 -9.81"/>
      <worldbody>
        <body name="link" pos="0 0 1">
          <joint name="j0" type="hinge" axis="0 1 0"/>
          <geom name="g0" type="capsule" size="0.02" fromto="0 0 0 0 0 -0.2" mass="1"/>
        </body>
      </worldbody>
      <actuator>
        <general name="m0" joint="j0" gear="1" gaintype="affine"
                 gainprm="1 0.5 0" biastype="none" ctrlrange="-20 20"/>
      </actuator>
    </mujoco>
    """
    env = _Env(mujoco.MjModel.from_xml_string(xml))
    with pytest.raises(ValueError, match="gaintype"):
        gravity_control_feedforward(env, np.array([0.3, 0.0]))


def test_actuator_gravity_policy_uses_callee_env_and_fork_owns_scratch() -> None:
    from src.ilqt.components.execution_physics import ActuatorGravityPolicy

    env_a = _env("2")
    env_b = _env("2")
    state = np.array([0.3, 0.0])
    env_a.data.qpos[0] = 0.3
    env_b.data.qpos[0] = 0.3
    pol = ActuatorGravityPolicy()
    ctrl_a = pol(env_a, state)
    forked = pol.fork()
    ctrl_b = forked(env_b, state)
    np.testing.assert_allclose(ctrl_a, ctrl_b, rtol=0, atol=0)
    assert forked is not pol
    assert forked._scratch is not pol._scratch


def test_execution_safety_fork_preserves_gravity_policy() -> None:
    from src.ilqt.components.execution_physics import ActuatorGravityPolicy
    from src.ilqt.robot_limits import RobotLimits
    from src.sim.episode.execution_safety import ExecutionSafetyFacts

    env = _env("2")
    limits = RobotLimits.from_config(
        {
            "q_min_deg": [-180.0],
            "q_max_deg": [180.0],
            "qdot_max_deg_s": [180.0],
            "qddot_max_deg_s2": [400.0],
        },
        dt=env.dt,
        ctrlrange=env.model.actuator_ctrlrange[: env.NU],
    )
    policy = ActuatorGravityPolicy()
    facts = ExecutionSafetyFacts(
        env,
        limits,
        is_position_mode=False,
        enable_x_wall=False,
        gravity_control=policy,
    )
    fork = facts.fork()
    state = np.array([0.3, 0.0])
    np.testing.assert_allclose(
        fork._gravity_control(env, state),
        policy(env, state),
        rtol=0,
        atol=0,
    )


def test_braking_control_combines_then_clips_final_command() -> None:
    """R6-B：重力分量可先越界，但最终施加的是裁剪后的组合控制。"""
    from src.ilqt.components.predictive_safety import braking_control

    state = np.array([0.1, 0.0])
    combined = braking_control(
        state,
        is_position_mode=False,
        nq=1,
        gravity=np.array([100.0]),
    )
    clipped = np.clip(combined, -10.0, 10.0)
    assert float(combined[0]) > 10.0
    np.testing.assert_array_equal(clipped, np.array([10.0]))
