"""S13 A-002：R1D 有效物理身份（effective physics identity）测试。

覆盖契约（B5 design §3.2）：

- ``effective_physics_identity`` 返回 ``r1d_effective_physics_v1`` 版本的
  ``version`` / ``hash`` / ``available`` / ``scope`` / ``inputs`` / ``parity``；
- 以**构建后模型实际数组**为唯一输入：关节阻尼/armature、执行器数组、
  ``opt`` 时间步/积分器、球物理解析值、球拍体质量惯量、生效 override
  条件与 scale 任一变化 → hash 变化；同一输入重复计算 → hash 稳定；
- 规划/执行模型不同构时在计算 hash **之前**抛 ``ValueError``（拒绝静默
  接受）；同一 ``MjModel`` 实例直接拒绝；
- 旧构建（无模型）``available=False`` 且 ``hash=None``，不伪造身份；
- 序列化层：``physics_identity`` 进入 payload 顶层、``input_sha256``
  增 ``effective_physics`` 键；该键只取身份 hash，与 B2 存储代
  （``generation_id`` 等）无关。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

pytest.importorskip("mujoco")

from src.robot.constants import BALL_MASS, BALL_RADIUS
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.artifacts.serialization import (
    _effective_physics_hash,
    _physics_identity_section,
)
from src.sim.episode.physics import (
    EFFECTIVE_PHYSICS_IDENTITY_VERSION,
    PhysicsOverride,
    effective_physics_identity,
)
from src.sim.robot_adapters.r1d_envs import build_r1d_env_pair
from src.sim.sim_config import load_sim_task_config
from src.sim.tennis_scene import build_tennis_scene
from src.sim.v12_robot_adapter import build_v12_robot

_R1D_PROFILE_YAML = ROOT / "configs" / "robots" / "r1d_right.yaml"
_R1D_RUNTIME_YAML = ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
_R1D_TASK_YAML = ROOT / "configs" / "r1d_sim_right.yaml"


# ---------------------------------------------------------------- 夹具/辅助


def _profile():
    """加载 R1D 右侧机器人描述。"""
    return load_robot_profile(_R1D_PROFILE_YAML)


def _runtime():
    """加载 R1D V12 runtime 参数。"""
    return load_runtime_parameters(_R1D_RUNTIME_YAML, _profile())


def _task():
    """加载 R1D 固定球任务配置（无 physics 节 → constants 回退）。"""
    return load_sim_task_config(_R1D_TASK_YAML, _profile())


def _env_pair():
    """构建一组独立的 R1D 执行/规划环境对（短构造，不推进物理步）。"""
    scene = build_tennis_scene(_profile(), _runtime(), _task())
    return build_r1d_env_pair(
        scene, runtime_parameters=_runtime(), task_parameters=_task()
    )


def _identity(execution_model, planning_model, **kwargs) -> dict[str, Any]:
    """调用被测身份函数（显式传两模型）。"""
    return effective_physics_identity(
        execution_model=execution_model,
        planning_model=planning_model,
        **kwargs,
    )


def _active_dof_addresses(env) -> np.ndarray:
    """按绑定关节取 qvel 地址。"""
    joint_ids = [int(joint_id) for joint_id in env.binding.joint_ids]
    return np.asarray(
        [int(env.model.jnt_dofadr[joint_id]) for joint_id in joint_ids],
        dtype=np.int64,
    )


# ---------------------------------------------------------------- 身份结构


def test_identity_version_and_fields() -> None:
    """版本常量与返回结构符合契约（available/scope/inputs/parity）。"""
    assert EFFECTIVE_PHYSICS_IDENTITY_VERSION == "r1d_effective_physics_v1"
    execution, planning = _env_pair()
    identity = _identity(execution.model, planning.model)
    assert identity["version"] == EFFECTIVE_PHYSICS_IDENTITY_VERSION
    assert identity["available"] is True
    assert isinstance(identity["hash"], str)
    assert len(identity["hash"]) == 64
    assert all(char in "0123456789abcdef" for char in identity["hash"])
    assert identity["scope"] == {
        "execution": True,
        "planning": True,
        "ball": True,
        "racket": True,
    }
    assert identity["parity"] == {
        "joints": True,
        "actuators": True,
        "opt": True,
    }
    assert set(identity["inputs"]) == {
        "execution",
        "planning",
        "ball_physics",
        "override",
        "applied_restitution",
    }
    # 身份必须可 JSON 序列化（进产物 payload），且不含 numpy 对象。
    text = json.dumps(identity, allow_nan=False)
    assert "r1d_effective_physics_v1" in text


def test_identity_ball_and_racket_scope_on_execution_model() -> None:
    """身份覆盖执行侧的球 geom 与拍体质量/惯量（不含规划侧球）。"""
    execution, planning = _env_pair()
    identity = _identity(execution.model, planning.model)
    import mujoco

    ball_body_id = int(
        mujoco.mj_name2id(execution.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    )
    assert ball_body_id >= 0
    assert float(execution.model.body_mass[ball_body_id]) > 0.0
    assert identity["scope"]["ball"] is True
    assert identity["scope"]["racket"] is True
    # inputs.ball_physics 为 None 表示未显式传解析值（此时 hash 只含模型数组）
    assert identity["inputs"]["ball_physics"] is None


# ---------------------------------------------------------------- 稳定性/敏感性


def test_identity_hash_stable_for_same_models() -> None:
    """同一模型重复计算：hash 逐位稳定（确定性 canonical JSON）。"""
    execution, planning = _env_pair()
    first = _identity(execution.model, planning.model)
    second = _identity(execution.model, planning.model)
    assert first["hash"] == second["hash"]
    assert first["inputs"] == second["inputs"]


def test_identity_hash_changes_with_joint_damping() -> None:
    """两侧同步改关节阻尼 → 规划/执行仍同构，但 hash 变化。"""
    execution, planning = _env_pair()
    baseline = _identity(execution.model, planning.model)["hash"]
    exec_dof = _active_dof_addresses(execution)[2]
    plan_dof = _active_dof_addresses(planning)[2]
    execution.model.dof_damping[exec_dof] += 0.25
    planning.model.dof_damping[plan_dof] += 0.25
    changed = _identity(execution.model, planning.model)["hash"]
    assert changed != baseline


def test_identity_hash_changes_with_armature() -> None:
    """两侧同步改关节 armature → hash 变化。"""
    execution, planning = _env_pair()
    baseline = _identity(execution.model, planning.model)["hash"]
    execution.model.dof_armature[_active_dof_addresses(execution)[0]] += 0.1
    planning.model.dof_armature[_active_dof_addresses(planning)[0]] += 0.1
    changed = _identity(execution.model, planning.model)["hash"]
    assert changed != baseline


def test_identity_hash_changes_with_actuator_gain() -> None:
    """两侧同步改执行器增益 → hash 变化。"""
    execution, planning = _env_pair()
    baseline = _identity(execution.model, planning.model)["hash"]
    actuator_id = int(execution.binding.actuator_ids[0])
    execution.model.actuator_gainprm[actuator_id, 0] *= 1.5
    planning.model.actuator_gainprm[
        int(planning.binding.actuator_ids[0]), 0
    ] *= 1.5
    changed = _identity(execution.model, planning.model)["hash"]
    assert changed != baseline


def test_identity_hash_changes_with_timestep() -> None:
    """两侧同步改 opt.timestep → hash 变化。"""
    execution, planning = _env_pair()
    baseline = _identity(execution.model, planning.model)["hash"]
    original = float(execution.model.opt.timestep)
    execution.model.opt.timestep = original * 2.0
    planning.model.opt.timestep = original * 2.0
    try:
        changed = _identity(execution.model, planning.model)["hash"]
    finally:
        execution.model.opt.timestep = original
        planning.model.opt.timestep = original
    assert changed != baseline


def test_identity_hash_changes_with_ball_physics() -> None:
    """显式 ball_physics 解析值参与 hash：改半径/恢复系数即变化。"""
    execution, planning = _env_pair()
    ball_physics = _task_ball_physics()
    baseline = _identity(
        execution.model, planning.model, ball_physics=ball_physics
    )["hash"]
    changed_payload = {
        **ball_physics,
        "ball_radius": BALL_RADIUS + 1e-3,
    }
    changed = _identity(
        execution.model, planning.model, ball_physics=changed_payload
    )["hash"]
    assert changed != baseline


def test_identity_hash_changes_with_override_scale() -> None:
    """执行模型按 scale 放大后，override scale 参与 hash 且值不同即变化。"""
    execution, planning = _env_pair()
    execution_dofs = _active_dof_addresses(execution)
    planning_dofs = _active_dof_addresses(planning)
    # 构造“已按 1.2 放大执行侧阻尼”的一致状态，供 reverse-scale 校验通过。
    execution.model.dof_damping[execution_dofs] *= 1.2
    nominal = PhysicsOverride(condition_id="scaled", damping_scale=1.2)
    scaled = _identity(
        execution.model, planning.model, override=nominal
    )["hash"]
    other = PhysicsOverride(condition_id="scaled", damping_scale=1.0)
    # scale=1.0 时规划侧不匹配（执行已放大），必须抛错而不是静默算 hash。
    with pytest.raises(ValueError, match="有效物理身份前置校验失败"):
        _identity(execution.model, planning.model, override=other)
    assert isinstance(scaled, str) and len(scaled) == 64
    # 恢复后同名 scale 与标称 hash 不同（override 条件进入 hash）。
    execution.model.dof_damping[execution_dofs] /= 1.2
    baseline = _identity(execution.model, planning.model)["hash"]
    assert scaled != baseline
    assert planning_dofs.size == execution_dofs.size


# ---------------------------------------------------------------- 拒绝路径


def test_identity_rejects_planning_parity_mismatch() -> None:
    """仅改规划侧 armature → 同构校验失败，不返回 hash。"""
    execution, planning = _env_pair()
    planning.model.dof_armature[_active_dof_addresses(planning)[1]] += 0.5
    with pytest.raises(ValueError) as excinfo:
        _identity(execution.model, planning.model)
    message = str(excinfo.value)
    assert "有效物理身份前置校验失败" in message
    assert "armature" in message


def test_identity_rejects_actuator_parity_mismatch() -> None:
    """仅改规划侧执行器 ctrlrange → 同构校验失败。"""
    execution, planning = _env_pair()
    planning.model.actuator_ctrlrange[
        int(planning.binding.actuator_ids[0]), 0
    ] += 1.0
    with pytest.raises(ValueError) as excinfo:
        _identity(execution.model, planning.model)
    assert "actuator_ctrlrange" in str(excinfo.value)


def test_identity_rejects_shared_model() -> None:
    """执行/规划为同一 MjModel 实例 → 直接拒绝（无法校验同构性）。"""
    execution, _ = _env_pair()
    with pytest.raises(ValueError, match="独立 MjModel"):
        _identity(execution.model, execution.model)


def test_identity_unavailable_without_models() -> None:
    """模型缺失时 available=False、hash=None，不伪造哈希。"""
    for execution_model, planning_model in (
        (None, None),
        (object(), None),
        (None, object()),
    ):
        identity = _identity(execution_model, planning_model)
        assert identity["available"] is False
        assert identity["hash"] is None
        assert identity["version"] == EFFECTIVE_PHYSICS_IDENTITY_VERSION


# ---------------------------------------------------------------- bundle 接线


def test_r1d_bundle_carries_identity_and_ball_physics() -> None:
    """R1D 装配把 identity 写入 bundle，且与按模型重算结果一致。"""
    parser = _v12_parser()
    argv = [
        "--robot-config",
        "configs/robots/r1d_right.yaml",
        "--seed",
        "42",
        "--no-plot",
    ]
    args = parser.parse_args(argv)
    explicit = _v12_explicit(parser, argv)
    config = _v12_resolve(args, explicit)
    bundle = build_v12_robot(config)
    assert bundle.physics_identity is not None, "R1D bundle 必须携带有效物理身份"
    identity = bundle.physics_identity
    assert identity["version"] == EFFECTIVE_PHYSICS_IDENTITY_VERSION
    assert identity["available"] is True
    recomputed = _identity(
        bundle.execution.model,
        bundle.planning.model,
        ball_physics=bundle.ball_physics,
    )
    assert identity["hash"] == recomputed["hash"]
    # 球物理解析值来自 task → constants 回退（旧任务无 physics 节）。
    assert bundle.ball_physics is not None
    assert float(bundle.ball_physics.ball_radius) == pytest.approx(BALL_RADIUS)


def test_serialization_exposes_identity_and_effective_hash() -> None:
    """payload 序列化辅助：identity 进顶层，effective_physics 只取 hash。"""
    identity = {
        "version": EFFECTIVE_PHYSICS_IDENTITY_VERSION,
        "hash": "a" * 64,
        "available": True,
        "scope": {"execution": True},
        "inputs": {},
        "parity": {},
    }
    result = SimpleNamespace(physics_snapshot=None)
    metrics = {"physics_identity": identity}
    assert _physics_identity_section(result, metrics) == identity
    assert _effective_physics_hash(result, metrics) == "a" * 64
    # 不可用身份不产生 effective hash 键（不伪造）。
    unavailable = {**identity, "available": False, "hash": None}
    assert (
        _effective_physics_hash(result, {"physics_identity": unavailable})
        is None
    )
    # 快照回退：metrics 无 identity 时读 result.physics_snapshot。
    snapshot_result = SimpleNamespace(physics_snapshot={"physics_identity": identity})
    assert (
        _physics_identity_section(snapshot_result, {}) == identity
    )
    # B2 存储代字段不参与物理身份：额外 generation 字段不影响同一身份 hash。
    metrics_with_generation = {
        "physics_identity": identity,
        "generation_id": "gen-2026-11-23",
        "artifact_commit_version": 3,
    }
    assert (
        _effective_physics_hash(result, metrics_with_generation) == "a" * 64
    )


# ---------------------------------------------------------------- 辅助：V12 解析


def _v12_parser():
    """延迟导入脚本解析器（避免测试 import 期加载 MuJoCo 场景代码）。"""
    import rm65_mpc_v12

    return rm65_mpc_v12._build_parser()


def _v12_explicit(parser, argv):
    """复用脚本的显式 CLI 选项解析。"""
    import rm65_mpc_v12

    return rm65_mpc_v12._explicit_cli_actions(parser, argv)


def _v12_resolve(args, explicit):
    """复用脚本的配置解析入口。"""
    import rm65_mpc_v12

    return rm65_mpc_v12.resolve_v12_config(args, explicit)


def _task_ball_physics() -> dict[str, Any]:
    """返回旧任务（无 physics 节）回退后的球物理解析值（constants 单源）。"""
    from src.robot.constants import BOUNCE_RESTITUTION, BOUNCE_TANGENTIAL_FRICTION

    return {
        "ball_radius": BALL_RADIUS,
        "bounce_restitution": BOUNCE_RESTITUTION,
        "bounce_friction": BOUNCE_TANGENTIAL_FRICTION,
        "ball_mass": BALL_MASS,
        "source": "constants.py",
        "provisional": True,
    }
