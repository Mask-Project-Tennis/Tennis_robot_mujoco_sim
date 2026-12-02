"""规划动力学接触合同：规划模型不得与球发生显式/通用接触。

真实 RM-65 模型里 ``r_racket_face`` 与 ``ball`` 存在显式 ``<pair>``；
MuJoCo 的显式 pair 会绕过 ``contype/conaffinity`` 筛选，因此只调用
``set_arm_collision(False)`` 仍会让规划 rollout 与球发生碰并污染候选
成本。生产 V12 的规划环境必须使用规划专用模型：
- 删除所有含 ``ball`` 的显式 pair；
- 臂侧 geom 的通用碰撞掩码清零（球—world 接触保留，供球轨迹预测）；
- 执行环境模型保持原全局碰撞语义。
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mujoco
import numpy as np
import pytest

from src.ilqt.solver import _DEFAULT_SOLVER_CONFIG, ILQTSolver
from src.robot.constants import INIT_Q
from src.sim.v12_config import resolve_v12_config
from src.sim.v12_robot_adapter import build_v12_robot
from src.utils.mujoco_loader import load_mujoco_model


def _build_robot():
    """构建真实 V12 RM-65 机器人 bundle（执行 + 规划工厂）。"""
    config = resolve_v12_config(
        argparse.Namespace(serve_box=True, ball_speed=7.0, seed=42, no_plot=True),
        frozenset({"--serve-box", "--ball-speed", "--seed", "--no-plot"}),
    )
    return build_v12_robot(config)


@pytest.fixture(scope="module")
def robot():
    return _build_robot()


@pytest.fixture(scope="module")
def plan_env(robot):
    return robot.planning_env_factory()


def _x0(env) -> np.ndarray:
    x = np.zeros(env.NX)
    x[: env.NQ] = INIT_Q
    return x


def _ball_near_face(env) -> np.ndarray:
    """把球放到拍面法向 0.03 m 处（执行模型会接触，规划模型不得接触）。"""
    face_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "r_racket_face")
    ball_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    assert face_id >= 0 and ball_id >= 0
    env.set_arm_state(_x0(env))
    data = env.data
    mujoco.mj_forward(env.model, data)
    face_mat = np.asarray(data.geom_xmat[face_id]).reshape(3, 3)
    normal = face_mat[:, 2]
    pos = np.asarray(data.geom_xpos[face_id]) + 0.03 * normal
    env.set_ball_state(pos, np.zeros(3))
    return pos


def _contacts_between_ball_and_arm(env) -> list[tuple[str, str]]:
    """返回当前接触中球与臂 geom 的 (geom1名, geom2名)。"""
    names = []
    for i in range(env.data.ncon):
        c = env.data.contact[i]
        n1 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
        n2 = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
        if "ball" in (n1, n2) and (n1 != "ball" or n2 != "ball"):
            names.append((n1, n2))
    return names


def test_planning_model_has_no_ball_pairs_and_no_arm_contacts(robot, plan_env):
    """规划模型 npair=0；球贴近拍面时仍无球—臂接触。"""
    exec_env = robot.execution
    assert exec_env.model.npair >= 1
    assert plan_env.model.npair == 0
    assert plan_env.planning_contact_mode is True

    _ball_near_face(exec_env)
    mujoco.mj_forward(exec_env.model, exec_env.data)
    assert _contacts_between_ball_and_arm(exec_env), "执行模型应保留球—臂接触"

    _ball_near_face(plan_env)
    mujoco.mj_forward(plan_env.model, plan_env.data)
    assert _contacts_between_ball_and_arm(plan_env) == []


def test_planning_model_matches_execution_outside_contact_scope(robot, plan_env):
    """规划模型除 pair/臂遮罩外与执行模型逐位一致。"""
    ex = robot.execution.model
    pl = plan_env.model
    assert (ex.nq, ex.nv, ex.nu, ex.nbody, ex.ngeom, ex.nsite, ex.njnt) == (
        pl.nq, pl.nv, pl.nu, pl.nbody, pl.ngeom, pl.nsite, pl.njnt
    )
    for field in (
        "qpos0",
        "body_mass",
        "body_inertia",
        "body_pos",
        "body_quat",
        "geom_pos",
        "geom_quat",
        "geom_size",
        "geom_type",
        "jnt_type",
        "jnt_range",
        "dof_damping",
        "dof_armature",
        "actuator_ctrlrange",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_biastype",
        "actuator_forcerange",
        "actuator_trnid",
        "site_pos",
        "site_quat",
    ):
        a = np.asarray(getattr(ex, field))
        b = np.asarray(getattr(pl, field))
        assert a.shape == b.shape, field
        assert np.array_equal(a, b), f"规划模型 {field} 与执行模型不一致"
    # 执行模型的 pair 与臂 geom 掩码必须与 XML 原始加载模型逐位一致
    # （不能只与自身比较）；球 geom 掩码也保持原值。
    xml_path = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
    reference = load_mujoco_model(xml_path)
    assert ex.npair == reference.npair == 1
    assert np.array_equal(ex.geom_contype, reference.geom_contype)
    assert np.array_equal(ex.geom_conaffinity, reference.geom_conaffinity)
    ball_gid = mujoco.mj_name2id(ex, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    assert ball_gid >= 0
    assert np.array_equal(pl.geom_contype[ball_gid], ex.geom_contype[ball_gid])
    assert np.array_equal(pl.geom_conaffinity[ball_gid], ex.geom_conaffinity[ball_gid])
    assert np.array_equal(
        pl.geom_contype[pl.geom_bodyid == 0], ex.geom_contype[ex.geom_bodyid == 0]
    )
    for gid in range(pl.ngeom):
        if int(pl.geom_bodyid[gid]) in (0,):
            continue
        if mujoco.mj_id2name(pl, mujoco.mjtObj.mjOBJ_GEOM, gid) == "ball":
            continue
        assert pl.geom_contype[gid] == 0
        assert pl.geom_conaffinity[gid] == 0


def _rollout(env, solver, x0: np.ndarray) -> np.ndarray:
    u = np.zeros((8, env.NU))
    return np.asarray(solver._rollout(env, x0, u))


def test_planning_rollout_is_independent_of_ball_state_and_history(plan_env):
    """同一 U 在球近/远、重复调用、先后顺序下必须逐位相同。"""
    x0 = _x0(plan_env)
    solver = ILQTSolver(dict(_DEFAULT_SOLVER_CONFIG))

    plan_env.set_ball_state([5.0, 0.0, 2.0], np.zeros(3))
    far_first = _rollout(plan_env, solver, x0)

    _ball_near_face(plan_env)
    near = _rollout(plan_env, solver, x0)

    plan_env.set_ball_state([5.0, 0.0, 2.0], np.zeros(3))
    far_second = _rollout(plan_env, solver, x0)

    assert np.array_equal(near, far_first), "球位置改变了规划 rollout"
    assert np.array_equal(far_second, far_first), "重复 rollout 不可复现"


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_python_and_cpp_share_same_planning_dynamics(robot, plan_env, backend):
    """两后端在规划环境上对同一 U 使用同一无球—臂接触动力学。"""
    from src.ilqt.solver import build_solver

    solver = build_solver(
        env=plan_env,
        backend=backend,
        config={"max_iter": 1, "horizon": 8},
    )
    x0 = _x0(plan_env)

    plan_env.set_ball_state([5.0, 0.0, 2.0], np.zeros(3))
    far = _rollout(plan_env, solver, x0)
    _ball_near_face(plan_env)
    near = _rollout(plan_env, solver, x0)
    assert near.shape == far.shape == (9, plan_env.NX)
    assert np.allclose(near, far, rtol=0.0, atol=1e-12), backend

    # 两后端之间也应一致（同一 MuJoCo 模型/积分器）。
    py_solver = build_solver(env=plan_env, backend="python", config={"max_iter": 1, "horizon": 8})
    py_far = _rollout(plan_env, py_solver, x0)
    assert np.allclose(far, py_far, rtol=0.0, atol=1e-12)


_MINIMAL_PAIR_XML = """<mujoco model="planning_pair_contract">
  <compiler angle="radian"/>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1" pos="0 0 -1"/>
    <body name="arm" pos="0 0 0">
      <freejoint/>
      <geom name="arm_geom" type="sphere" size="0.1"/>
    </body>
    <body name="ball" pos="0 0 1">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.03"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="ball" geom2="floor"/>
    <pair geom1="ball" geom2="arm_geom"/>
  </contact>
</mujoco>"""


def test_planning_xml_text_keeps_explicit_ball_world_pair(tmp_path):
    """显式 pair 归属合同：删球—臂 pair，保留球—world pair。"""
    from src.sim.rm65_env import _load_planning_model

    template = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
    model = _load_planning_model(template, xml_text=_MINIMAL_PAIR_XML)
    assert model.npair == 1
    pair_geon_names = {
        frozenset(
            (
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(model.pair_geom1[i])),
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(model.pair_geom2[i])),
            )
        )
        for i in range(model.npair)
    }
    assert pair_geon_names == {frozenset(("ball", "floor"))}
    floor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ball")
    arm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "arm_geom")
    assert model.geom_contype[floor_id] != 0 or model.geom_conaffinity[floor_id] != 0
    assert model.geom_contype[ball_id] != 0 or model.geom_conaffinity[ball_id] != 0
    assert model.geom_contype[arm_id] == 0
    assert model.geom_conaffinity[arm_id] == 0


def test_planning_xml_text_rejects_unresolvable_pair_names(tmp_path):
    """无法证明 pair 归属时必须拒绝，不得静默保留显式 pair。"""
    from src.sim.rm65_env import _load_planning_model

    bad_xml = _MINIMAL_PAIR_XML.replace(
        '<pair geom1="ball" geom2="arm_geom"/>',
        '<pair geom1="ball" geom2="missing_geom"/>',
    )
    template = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
    with pytest.raises(ValueError, match="未知 geom"):
        _load_planning_model(template, xml_text=bad_xml)


def test_legacy_async_fallback_builds_planning_contact_mode(tmp_path):
    """legacy AsyncReplanner 延迟构造必须走规划模型，而非执行模型。"""
    from src.ilqt.async_replanner import AsyncReplanner
    from src.ilqt.mpc_controller import MPCConfig
    from src.sim.rm65_env import RM65Env

    template = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
    created: list[bool] = []

    class _RecordingRM65Env(RM65Env):
        def __init__(
            self,
            model_path: Path,
            dt: float | None = None,
            planning_contact_mode: bool = False,
            **kwargs: object,
        ) -> None:
            created.append(bool(planning_contact_mode))
            super().__init__(
                model_path, dt=dt, planning_contact_mode=planning_contact_mode, **kwargs
            )

        @classmethod
        def build_planning_env(cls, model_path: Path | str, *, dt: float) -> RM65Env:
            created.append(True)
            return RM65Env(Path(model_path), dt=dt, planning_contact_mode=True)

    exec_env = _RecordingRM65Env(template)
    replanner = AsyncReplanner(
        exec_env,
        lambda *args, **kwargs: None,  # 本测试只验证规划环境构造，不规划
        MPCConfig(),
        object(),  # type: ignore[arg-type]  # 只验证 env_plan 构造
        object(),  # type: ignore[arg-type]
        model_path=template,
    )
    env_plan = replanner._ensure_env_plan()
    assert created == [False, True]
    assert type(env_plan) is RM65Env
    assert env_plan.planning_contact_mode is True
    assert env_plan.model.npair == 0


def test_legacy_async_fallback_on_execution_subclass_returns_planning_env():
    """RM65SimulationEnv 等执行子类走继承能力时不得透传执行模型构造签名。"""
    from src.ilqt.async_replanner import AsyncReplanner
    from src.ilqt.mpc_controller import MPCConfig
    from src.sim.rm65_env import RM65Env
    from src.sim.robot_adapters.rm65 import RM65SimulationEnv

    template = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
    exec_env = RM65SimulationEnv(template, dt=0.005)
    replanner = AsyncReplanner(
        exec_env,
        lambda *args, **kwargs: None,
        MPCConfig(),
        object(),  # type: ignore[arg-type]  # 只验证 env_plan 构造
        object(),  # type: ignore[arg-type]
        model_path=template,
    )
    env_plan = replanner._ensure_env_plan()
    assert type(env_plan) is RM65Env
    assert env_plan.planning_contact_mode is True
    assert env_plan.model.npair == 0


def test_async_replanner_without_model_path_raises_clear_value_error():
    """既无 factory 又无法推导 model_path 时，延迟构造给出明确 ValueError。"""
    import types

    from src.ilqt.async_replanner import AsyncReplanner
    from src.ilqt.mpc_controller import MPCConfig

    fake_env = types.SimpleNamespace(
        dt=0.005,
        NU=6,
        model=types.SimpleNamespace(),  # 无 filedir，模拟 MuJoCo 3.9 MjModel
    )
    replanner = AsyncReplanner(
        fake_env,  # type: ignore[arg-type]
        lambda *args, **kwargs: None,
        MPCConfig(),
        object(),  # type: ignore[arg-type]
        object(),  # type: ignore[arg-type]
        model_path=None,
    )
    with pytest.raises(ValueError, match="model_path 不能为 None"):
        replanner._ensure_env_plan()


def test_legacy_async_fallback_real_rm65_env_builds_planning_model():
    """真实 RM65Env 无 factory fallback（视频/直接 MPC 入口）构造规划模型。"""
    from src.ilqt.async_replanner import AsyncReplanner
    from src.ilqt.mpc_controller import MPCConfig
    from src.sim.rm65_env import RM65Env

    template = Path(__file__).resolve().parents[1] / "src" / "robot" / "rm65_model.xml"
    exec_env = RM65Env(template, dt=0.005)
    assert exec_env.model.npair == 1
    replanner = AsyncReplanner(
        exec_env,
        lambda *args, **kwargs: None,
        MPCConfig(),
        object(),  # type: ignore[arg-type]  # 只验证 env_plan 构造
        object(),  # type: ignore[arg-type]
        model_path=template,
    )
    env_plan = replanner._ensure_env_plan()
    assert type(env_plan) is RM65Env
    assert env_plan.planning_contact_mode is True
    assert env_plan.model.npair == 0
