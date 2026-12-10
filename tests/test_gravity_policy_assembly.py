"""R6-B：生产装配的重力策略必须在 safety 与 worker fork 上保持语义一致。

真实 RM65 V12 准备/装配（短 horizon）路径上验证：filter 与 execution facts
共享同一未绑定 live 环境的策略对象；工厂 fork 出的 facts 保留策略且拥有
独立 scratch；无注入历史 API 不改行为由既有 test_multi_robot_safety 覆盖。
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("mujoco")


def _production_assembly() -> Any:
    from src.sim.episode.assembly import assemble_episode
    from tests.test_execution_x_wall_stop import _production_prep

    return assemble_episode(_production_prep())


def test_assembly_shares_gravity_policy_with_worker_fork() -> None:
    assembly = _production_assembly()
    safety = assembly.safety
    policy = getattr(safety, "_gravity_control", None)
    assert policy is not None
    assert hasattr(policy, "fork")
    factory = getattr(assembly.mpc, "_execution_safety_factory", None)
    assert callable(factory)
    facts = factory()
    forked_policy = getattr(facts, "_gravity_control", None)
    assert forked_policy is not None
    state = np.asarray(assembly.sim_component._env.get_arm_state(), dtype=np.float64)
    main = policy(assembly.sim_component._env, state)
    fork = forked_policy(assembly.sim_component._env, state)
    np.testing.assert_allclose(main, fork, rtol=0, atol=0)
    assert forked_policy._scratch is not policy._scratch


def test_recovery_tail_control_accepts_isolated_prediction_env() -> None:
    """R6-B：预测/恢复注入的尾段控制必须能用隔离环境计算重力。"""
    import copy

    import mujoco

    from src.ilqt.components.execution_physics import (
        ActuatorGravityPolicy,
    )
    from src.sim.episode.assembly import _build_recovery_tail_control
    from src.sim.episode.post_hit import post_hit_hold_control
    from tests.test_execution_x_wall_stop import _production_prep

    prep = _production_prep()
    assembly = _production_assembly()
    execution = assembly.sim_component._env
    assert not prep.is_position_mode

    tail_control = _build_recovery_tail_control(prep, execution)
    state = np.asarray(execution.get_arm_state(), dtype=np.float64).copy()

    isolated = copy.copy(execution)
    isolated.data = mujoco.MjData(isolated.model)
    mujoco.mj_copyData(isolated.data, isolated.model, execution.data)
    isolated._scratch = mujoco.MjData(isolated.model)

    live_side = np.asarray(tail_control(state), dtype=np.float64)
    isolated_side = np.asarray(
        tail_control(state, env=isolated), dtype=np.float64
    )
    np.testing.assert_array_equal(live_side, isolated_side)

    policy = ActuatorGravityPolicy()
    expected = post_hit_hold_control(
        state,
        is_position_mode=False,
        nq=int(execution.NQ),
        control_bounds=np.asarray(execution.control_range, dtype=np.float64),
        gravity=policy(isolated, state),
    )
    np.testing.assert_array_equal(isolated_side, expected)
    # 隔离环境只作为重力计算输入，调用后 live 状态与隔离状态都不变。
    np.testing.assert_array_equal(
        np.asarray(execution.get_arm_state(), dtype=np.float64), state
    )
    np.testing.assert_array_equal(
        np.asarray(isolated.data.qpos, dtype=np.float64),
        np.asarray(execution.data.qpos, dtype=np.float64),
    )


def test_real_async_worker_gets_independent_semantic_policy() -> None:
    """R6-B：真实 V12 装配 + 真实异步线程下，worker facts 的隔离重力策略成立。"""
    import dataclasses

    from src.sim.episode.assembly import assemble_episode
    from tests.test_execution_x_wall_stop import _production_prep

    prep = _production_prep()
    # 异步开关由准备阶段解析出的 ``prep.mpc_cfg`` 生效；改 config 副本无效。
    prep = dataclasses.replace(
        prep, mpc_cfg=dict(prep.mpc_cfg, async_mode=True)
    )
    assembly = assemble_episode(prep)
    mpc = assembly.mpc
    base_factory = getattr(mpc, "_execution_safety_factory", None)
    assert callable(base_factory)
    created: list[Any] = []

    def recording_factory() -> Any:
        facts = base_factory()
        created.append(facts)
        return facts

    mpc.set_execution_safety_factory(recording_factory)
    runner = assembly.runner
    # B1/S1 + B2/S7：真实异步回合显式声明执行环境步长（不再由 runner 反查）。
    metrics = runner.run(max_steps=30, simulation_dt=float(prep.dt))
    assert metrics["total_steps"] >= 1

    # worker 线程真实启动后由工厂创建 facts；stop() 会清理 worker 字段，
    # 因此用工厂记录实例而不是在回合结束后读取已清空的 worker 属性。
    replanner = getattr(mpc, "_replanner", None)
    assert replanner is not None
    assert created, "异步 worker 未通过执行安全工厂创建隔离事实"
    worker_facts = created[-1]

    safety_policy = getattr(assembly.safety, "_gravity_control", None)
    worker_policy = getattr(worker_facts, "_gravity_control", None)
    assert safety_policy is not None
    assert worker_policy is not None
    assert worker_policy is not safety_policy
    assert worker_policy._scratch is not safety_policy._scratch

    state = np.asarray(assembly.sim_component._env.get_arm_state(), dtype=np.float64)
    np.testing.assert_array_equal(
        safety_policy(assembly.sim_component._env, state),
        worker_policy(assembly.sim_component._env, state),
    )


def test_stop_braking_control_keeps_internal_default_gravity() -> None:
    """策略停止制动保持内部默认重力来源：不因注入合同改为外部传入。"""
    from src.ilqt.components.predictive_safety import braking_control
    from tests.test_execution_x_wall_stop import _production_prep

    prep = _production_prep()
    assembly = _production_assembly()
    env = assembly.sim_component._env
    state = np.asarray(env.get_arm_state(), dtype=np.float64)
    bounds = np.asarray(env.control_range, dtype=np.float64)
    expected = np.clip(
        braking_control(
            state,
            is_position_mode=bool(prep.is_position_mode),
            nq=int(env.NQ),
            env=env,
        ),
        bounds[:, 0],
        bounds[:, 1],
    )
    actual = np.asarray(
        assembly.sim_component.stop_braking_control(state), dtype=np.float64
    )
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
