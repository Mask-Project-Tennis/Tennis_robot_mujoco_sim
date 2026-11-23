"""E2c 切片 S3：P3 物理覆盖后 MuJoCo 派生常量一致性独立测试。

背景
----
MuJoCo 的 ``body_subtreemass`` / ``body_invweight0`` / ``dof_M0`` /
``dof_invweight0`` 等派生常量只在模型编译或显式 ``mj_setConst`` 时，按当时
的 ``body_mass`` / ``body_inertia`` / ``dof_armature`` 计算一次。P3 物理覆盖
（``apply_physics_override``）与 R1D 估计阻尼/armature 注入都是运行时直接改
参数数组；若之后不刷新派生常量，MuJoCo 实际动力学（接触求解/隐式积分）与
“声明参数”不一致，自洽性只有派生常量能审计。

本文件是独立测试：不 mock、不导入 ``src.utils.mujoco_model_state``，只用
MuJoCo 官方 API 构造 raw ``mj_setConst`` 参考。覆盖范围：

A. 单自由度接触模型（内联 XML）经真实 ``apply_physics_override`` 后，三种
   乘数（球拍质量 1.1 / armature 2.0 / 两者组合）的派生常量与“把缩放后
   参数直接写入 XML 再独立 ``from_xml_string`` 重编译”的参考模型一致；
   并用真实 ``mj_forward`` / ``mj_step`` 比较 ``qacc``、一步后的 qpos/qvel
   与接触约束力 ``efc_force``，同时用未刷新的陈旧模型证明这些比较对
   “未刷新”敏感；最后验证 apply 不改写 live ``MjData``、不推进物理步。
B. 拒绝路径：不同 env 对象共享同一 ``MjModel``、同一 env 对象、缺球拍
   body、错 joint 名，都在任何 mutation 之前抛 ``ValueError``，模型参数与
   派生常量零半写入。
C. planning 隔离与 restitution：覆盖后 planning 模型参数/派生常量完全不变，
   弹跳恢复系数只写 execution；nominal（全 1.0）乘数也会修复外部直接改写
   参数造成的陈旧派生常量。
D. 真实 R1D ``build_v12_robot``：execution / planning /
   planning_env_factory 三入口的派生常量与本模型 raw ``mj_setConst`` 参考
   逐位一致；随后 P3 非 1.0 覆盖后 execution 仍一致、planning 不变。

容差说明
--------
* A1 派生常量：两条路径（运行时 ``mj_setConst`` 刷新 vs XML 独立重编译）在
  本机 MuJoCo 3.9.0 + numpy 2.4.6 实测逐位一致；保留
  ``rtol=1e-12, atol=1e-12`` 仅抵御未来浮点/编译顺序实现差异。未刷新时
  差异为 1e-2 量级（本文件 stale 证据显式断言 > 1e-2），紧容差不会掩盖
  “忘了刷新”。
* A2 物理步：两模型参数完全相同时 MuJoCo 走同一确定性计算路径，实测
  qacc/efc_force/qpos/qvel 逐位一致；保留 ``rtol=1e-12, atol=1e-12`` 仅
  覆盖求解器迭代/浮点归约的潜在差异。陈旧模型的 qacc 差异实测约
  3e-3–1.1e-2（本文件断言 > 1e-3），远大于该容差，因此测试能捕获未刷新。
* B/D 刷新一致性：同一模型上先后两次 ``mj_setConst`` 是确定性计算，实测
  delta 逐位为 0，故用 ``array_equal`` 严格断言。

本文件只依赖 base 9df34a6 已存在的接口（``apply_physics_override`` /
``build_v12_robot`` 等），便于把同一文件复制到 base 归档复现红证据。
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

mujoco = pytest.importorskip("mujoco")

from src.sim.episode.physics import (
    PHYSICS_SCHEMA,
    PhysicsOverride,
    apply_physics_override,
)
from src.sim.v12_robot_adapter import build_v12_robot

if TYPE_CHECKING:
    # 仅类型标注使用：运行期不导入，避免测试 import 期承担额外依赖
    from src.sim.configuration.types import ResolvedV12Config
    from src.sim.v12_robot_adapter import V12RobotBundle

_R1D_RIGHT_PROFILE = ROOT / "configs" / "robots" / "r1d_right.yaml"

#: 单自由度接触模型的内联 XML 模板（无外部资产，禁止依赖 worktree 绝对路径）。
#:
#: 结构：world → plane floor；world → slide 关节 body ``r1d_racket``（box geom）。
#: box 半高 0.1、body 初始 z=0.101，探测状态 qpos=-0.005 时有 4 mm 穿透，
#: 接触约束（nefc=16）稳定激活，用于验证接触求解真的用到派生常量。
_XML_TEMPLATE = """<mujoco model="r1d_tuning_physics_probe">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" pos="0 0 0" friction="1 0.005 0.0001"/>
    <body name="{racket_body}" pos="0 0 0.101">
      <joint name="r1d_racket_slide" type="slide" axis="0 0 1" damping="{damping}" armature="{armature}"/>
      <inertial pos="0 0 0" mass="{mass}" diaginertia="{ix} {iy} {iz}"/>
      <geom name="r1d_racket_geom" type="box" size="0.1 0.1 0.1" pos="0 0 0" friction="1 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator><motor name="m_slide" joint="r1d_racket_slide" ctrlrange="-50 50"/></actuator>
</mujoco>
"""

_RACKET_BODY = "r1d_racket"
_JOINT_NAME = "r1d_racket_slide"
_BASE_MASS = 2.0
_BASE_INERTIA = (0.05, 0.05, 0.04)
_BASE_DAMPING = 0.3
_BASE_ARMATURE = 0.1

#: 接触探测的确定性初值：qpos 造成穿透（接触激活），qvel/ctrl 非零使 qacc
#: 对派生常量（dof_M0/dof_invweight0 等）敏感。
_PROBE_QPOS = -0.005
_PROBE_QVEL = 0.05
_PROBE_CTRL = 3.0

#: A 组参数化乘数：单参数与组合。
_SCALE_CASES = [
    pytest.param(1.1, 1.0, id="racket_mass_1.1"),
    pytest.param(1.0, 2.0, id="armature_2.0"),
    pytest.param(1.1, 2.0, id="mass_1.1+armature_2.0"),
]

#: 模型参数数组（apply 会改写）与 mj_setConst 派生常量（必须被刷新）。
_PARAM_FIELDS = ("dof_damping", "dof_armature", "body_mass", "body_inertia")
_DERIVED_FIELDS = (
    "body_subtreemass",
    "body_invweight0",
    "dof_M0",
    "dof_invweight0",
)
_LEGACY_SNAPSHOT_KEYS = (
    "dof_damping",
    "dof_armature",
    "racket_body_mass",
    "racket_body_inertia",
    "sha256",
)
_NEW_SNAPSHOT_KEYS = (
    "racket_body_subtreemass",
    "racket_body_invweight0",
    "dof_M0",
    "dof_invweight0",
)


# ---------------------------------------------------------------------------
# 单自由度模型与 env/bundle 桩（SimpleNamespace；调用真实 apply，不 mock）
# ---------------------------------------------------------------------------


def _model_xml(
    *,
    mass: float = _BASE_MASS,
    armature: float = _BASE_ARMATURE,
    inertia: tuple[float, float, float] = _BASE_INERTIA,
    damping: float = _BASE_DAMPING,
    racket_body: str = _RACKET_BODY,
) -> str:
    """按显式参数生成内联 XML 文本。"""
    return _XML_TEMPLATE.format(
        racket_body=racket_body,
        damping=repr(float(damping)),
        armature=repr(float(armature)),
        mass=repr(float(mass)),
        ix=repr(float(inertia[0])),
        iy=repr(float(inertia[1])),
        iz=repr(float(inertia[2])),
    )


def _scaled_xml(mass_scale: float, armature_scale: float) -> str:
    """把缩放后的质量/惯量/armature 直接写入 XML（独立重编译参考模型）。"""
    return _model_xml(
        mass=_BASE_MASS * mass_scale,
        armature=_BASE_ARMATURE * armature_scale,
        inertia=tuple(value * mass_scale for value in _BASE_INERTIA),
    )


def _compile(xml: str) -> mujoco.MjModel:
    """从内联 XML 独立编译一个 MjModel（每次调用都是全新模型实例）。"""
    return mujoco.MjModel.from_xml_string(xml)


def _racket_body_id(model: mujoco.MjModel) -> int:
    """按名返回球拍 body id（模型必须含该 body）。"""
    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, _RACKET_BODY))
    assert body_id >= 0, f"模型缺少 body {_RACKET_BODY!r}"
    return body_id


def _joint_dof(model: mujoco.MjModel) -> int:
    """按名返回滑杆关节的 dof 地址（1-DOF 模型恒为 0）。"""
    joint_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, _JOINT_NAME))
    assert joint_id >= 0, f"模型缺少关节 {_JOINT_NAME!r}"
    return int(model.jnt_dofadr[joint_id])


def _scale_model_in_place(
    model: mujoco.MjModel, mass_scale: float, armature_scale: float
) -> None:
    """在同一模型上手工施加缩放，但**不**调用 ``mj_setConst``（制造 stale）。"""
    body_id = _racket_body_id(model)
    model.body_mass[body_id] = float(_BASE_MASS * mass_scale)
    model.body_inertia[body_id] = (
        np.asarray(model.body_inertia[body_id], dtype=np.float64)
        * float(mass_scale)
    )
    model.dof_armature[_joint_dof(model)] = float(_BASE_ARMATURE * armature_scale)


def _execution_env(model: mujoco.MjModel) -> tuple[SimpleNamespace, list[float]]:
    """构造带 restitution 记录器的执行环境桩（SimpleNamespace）。"""
    restitution_calls: list[float] = []
    env = SimpleNamespace(
        model=model,
        data=mujoco.MjData(model),
        set_bounce_restitution=restitution_calls.append,
    )
    return env, restitution_calls


def _planning_env(model: mujoco.MjModel) -> SimpleNamespace:
    """构造规划环境桩：只有 model/data，没有任何弹跳恢复系数入口。"""
    return SimpleNamespace(model=model, data=mujoco.MjData(model))


def _bundle_for(
    execution: SimpleNamespace, planning: SimpleNamespace
) -> SimpleNamespace:
    """构造 apply_physics_override 所需的最小 bundle 事实。"""
    return SimpleNamespace(
        execution=execution,
        planning=planning,
        joint_names=(_JOINT_NAME,),
        _qvel_indices=(0,),
    )


def _contact_data(model: mujoco.MjModel) -> mujoco.MjData:
    """构造接触探测用 MjData：qpos 造成穿透、qvel/ctrl 非零。"""
    data = mujoco.MjData(model)
    data.qpos[0] = _PROBE_QPOS
    data.qvel[0] = _PROBE_QVEL
    data.ctrl[0] = _PROBE_CTRL
    return data


# ---------------------------------------------------------------------------
# 快照/数组断言辅助
# ---------------------------------------------------------------------------


def _model_snapshot(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """抓取模型全部参数数组与派生常量数组的深拷贝。"""
    return {
        field: np.array(getattr(model, field), dtype=np.float64, copy=True)
        for field in _PARAM_FIELDS + _DERIVED_FIELDS
    }


def _derived_snapshot(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """抓取模型全部派生常量数组的深拷贝。"""
    return {
        field: np.array(getattr(model, field), dtype=np.float64, copy=True)
        for field in _DERIVED_FIELDS
    }


def _raw_set_const(model: mujoco.MjModel) -> None:
    """用本地 scratch MjData 调官方 ``mj_setConst``（独立 raw 参考实现）。"""
    scratch = mujoco.MjData(model)
    mujoco.mj_setConst(model, scratch)


def _assert_snapshot_unchanged(
    model: mujoco.MjModel, before: dict[str, np.ndarray], *, label: str
) -> None:
    """断言模型参数与派生常量与 before 逐位一致（零半写入）。"""
    for field, expected in before.items():
        np.testing.assert_array_equal(
            np.asarray(getattr(model, field), dtype=np.float64),
            expected,
            err_msg=f"{label}: 字段 {field} 被改动（异常路径不应有半写入）",
        )


def _assert_derived_allclose(
    actual: mujoco.MjModel, reference: mujoco.MjModel, *, label: str
) -> None:
    """派生常量与独立重编译参考一致（紧容差，见模块 docstring）。"""
    for field in _DERIVED_FIELDS:
        np.testing.assert_allclose(
            np.asarray(getattr(actual, field), dtype=np.float64),
            np.asarray(getattr(reference, field), dtype=np.float64),
            rtol=1e-12,
            atol=1e-12,
            err_msg=(
                f"{label}: 派生常量 {field} 与独立重编译参考不一致；"
                "说明参数 mutation 后未刷新 mj_setConst 派生常量"
            ),
        )


def _assert_snapshot_section(
    section: dict[str, object],
    model: mujoco.MjModel,
    *,
    body_id: int,
    indices: tuple[int, ...],
    label: str,
) -> None:
    """断言快照某一侧（execution/planning）字段齐全且与模型现值一致。"""
    for key in _LEGACY_SNAPSHOT_KEYS + _NEW_SNAPSHOT_KEYS:
        assert key in section, f"{label}: 物理快照缺少字段 {key!r}"
    index_array = np.asarray(indices, dtype=np.int64)
    assert isinstance(section["racket_body_subtreemass"], float), label
    assert isinstance(section["racket_body_invweight0"], list), label
    assert len(section["racket_body_invweight0"]) == 2, label
    assert len(section["dof_M0"]) == len(indices), label
    assert len(section["dof_invweight0"]) == len(indices), label
    assert isinstance(section["sha256"], str), label
    assert len(section["sha256"]) == 64, label
    assert section["racket_body_mass"] == float(model.body_mass[body_id]), label
    assert section["racket_body_subtreemass"] == float(
        model.body_subtreemass[body_id]
    ), label
    np.testing.assert_array_equal(
        np.asarray(section["racket_body_inertia"], dtype=np.float64),
        np.asarray(model.body_inertia[body_id], dtype=np.float64),
        err_msg=f"{label}: 快照 racket_body_inertia 与模型不一致",
    )
    np.testing.assert_array_equal(
        np.asarray(section["racket_body_invweight0"], dtype=np.float64),
        np.asarray(model.body_invweight0[body_id], dtype=np.float64),
        err_msg=f"{label}: 快照 racket_body_invweight0 与模型不一致",
    )
    for field, key in (
        ("dof_damping", "dof_damping"),
        ("dof_armature", "dof_armature"),
        ("dof_M0", "dof_M0"),
        ("dof_invweight0", "dof_invweight0"),
    ):
        np.testing.assert_array_equal(
            np.asarray(section[key], dtype=np.float64),
            np.asarray(getattr(model, field), dtype=np.float64)[index_array],
            err_msg=f"{label}: 快照 {key} 与模型不一致",
        )


def _planning_dofs(bundle: SimpleNamespace) -> tuple[int, ...]:
    """按 bundle.joint_names 求规划模型的 qvel 地址（真实 bundle 用）。"""
    dofs: list[int] = []
    for name in bundle.joint_names:
        joint_id = int(
            mujoco.mj_name2id(
                bundle.planning.model, mujoco.mjtObj.mjOBJ_JOINT, str(name)
            )
        )
        assert joint_id >= 0, f"规划模型缺少关节 {name!r}"
        dofs.append(int(bundle.planning.model.jnt_dofadr[joint_id]))
    return tuple(dofs)


# ---------------------------------------------------------------------------
# A. 单自由度接触模型：派生常量 + 真实物理步 + live data 隔离
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mass_scale,armature_scale", _SCALE_CASES)
def test_derived_constants_match_recompiled_reference(
    mass_scale: float, armature_scale: float
) -> None:
    """apply 后派生常量与“参数直接写 XML 独立重编译”的参考模型一致。"""
    reference = _compile(_scaled_xml(mass_scale, armature_scale))
    body_reference = _racket_body_id(reference)
    indices = (0,)

    # 1) 陈旧状态证据：独立第三模型手工改参数但不 mj_setConst。它与参考模型
    #    的参数逐位相同，只是派生常量没刷新，因此差异完全来自“未刷新”。
    stale = _compile(_model_xml())
    _scale_model_in_place(stale, mass_scale, armature_scale)
    for field in _PARAM_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(stale, field), dtype=np.float64),
            np.asarray(getattr(reference, field), dtype=np.float64),
            err_msg=f"stale 证据前提失败：参数 {field} 与参考模型不同",
        )
    stale_delta = max(
        float(
            np.max(
                np.abs(
                    np.asarray(getattr(stale, field), dtype=np.float64)
                    - np.asarray(getattr(reference, field), dtype=np.float64)
                )
            )
        )
        for field in _DERIVED_FIELDS
    )
    assert stale_delta > 1e-2, (
        "陈旧模型与参考模型的派生常量差异过小"
        f"（{stale_delta:.3e}），A1 无法区分“未刷新”"
    )

    # 2) 真实覆盖路径：execution/planning 从同一基础 XML 各自独立编译。
    execution, _ = _execution_env(_compile(_model_xml()))
    planning = _planning_env(_compile(_model_xml()))
    planning_before = _model_snapshot(planning.model)
    bundle = _bundle_for(execution, planning)
    override = PhysicsOverride(
        condition_id=f"s3-mass{mass_scale}-armature{armature_scale}",
        armature_scale=armature_scale,
        racket_mass_scale=mass_scale,
    )
    snapshot = apply_physics_override(bundle, override)
    exec_model = execution.model

    # 3) 参数与参考逐位一致（乘数为精确浮点乘），派生常量紧容差一致。
    for field in _PARAM_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(exec_model, field), dtype=np.float64),
            np.asarray(getattr(reference, field), dtype=np.float64),
            err_msg=f"apply 后参数 {field} 与参考模型不一致",
        )
    _assert_derived_allclose(exec_model, reference, label="单自由度执行模型")

    # 4) 快照契约：schema 不变、旧字段保留、新增派生字段类型/长度正确。
    assert snapshot["schema"] == PHYSICS_SCHEMA == "r1d_tuning_physics_v1"
    assert snapshot["applied_restitution"] == pytest.approx(0.75)
    execution_section = snapshot["execution"]
    planning_section = snapshot["planning"]
    _assert_snapshot_section(
        execution_section,
        exec_model,
        body_id=body_reference,
        indices=indices,
        label="执行模型",
    )
    _assert_snapshot_section(
        planning_section,
        planning.model,
        body_id=_racket_body_id(planning.model),
        indices=indices,
        label="规划模型",
    )

    # 5) planning 参数/派生常量保持不变（本模型只做只读对照）。
    _assert_snapshot_unchanged(planning.model, planning_before, label="planning")


@pytest.mark.parametrize("mass_scale,armature_scale", _SCALE_CASES)
def test_contact_step_matches_reference_and_stale_is_detected(
    mass_scale: float, armature_scale: float
) -> None:
    """真实接触物理步：stale 模型差异显著；apply 后与参考模型一致。"""
    reference = _compile(_scaled_xml(mass_scale, armature_scale))

    # 1) 敏感性证据：陈旧模型参数与参考相同、派生常量未刷新，qacc 差异 >1e-3。
    stale = _compile(_model_xml())
    _scale_model_in_place(stale, mass_scale, armature_scale)
    for field in _PARAM_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(stale, field), dtype=np.float64),
            np.asarray(getattr(reference, field), dtype=np.float64),
            err_msg=f"stale 证据前提失败：参数 {field} 与参考模型不同",
        )
    stale_data = _contact_data(stale)
    reference_data = _contact_data(reference)
    mujoco.mj_forward(stale, stale_data)
    mujoco.mj_forward(reference, reference_data)
    assert stale_data.nefc > 0, "探测状态未激活接触约束"
    assert stale_data.nefc == reference_data.nefc
    stale_qacc_delta = abs(
        float(stale_data.qacc[0]) - float(reference_data.qacc[0])
    )
    assert stale_qacc_delta > 1e-3, (
        "陈旧模型与参考模型的 qacc 差异过小"
        f"（{stale_qacc_delta:.3e}），A2 无法区分“未刷新”"
    )

    # 2) 真实 apply 后再做同一物理步：qacc 与接触约束力应逐位一致。
    execution, _ = _execution_env(_compile(_model_xml()))
    planning = _planning_env(_compile(_model_xml()))
    bundle = _bundle_for(execution, planning)
    apply_physics_override(
        bundle,
        PhysicsOverride(
            condition_id=f"s3-step-{mass_scale}-{armature_scale}",
            armature_scale=armature_scale,
            racket_mass_scale=mass_scale,
        ),
    )
    exec_data = _contact_data(execution.model)
    reference_step_data = _contact_data(reference)
    mujoco.mj_forward(execution.model, exec_data)
    mujoco.mj_forward(reference, reference_step_data)
    assert exec_data.nefc > 0
    assert exec_data.nefc == reference_step_data.nefc
    np.testing.assert_allclose(
        np.asarray(exec_data.qacc, dtype=np.float64),
        np.asarray(reference_step_data.qacc, dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
        err_msg="apply 后 qacc 与独立重编译参考不一致（派生常量未刷新？）",
    )
    # 3) 再推进一个物理步：比较积分后的 qvel/qpos 与接触约束力 efc_force。
    mujoco.mj_step(execution.model, exec_data)
    mujoco.mj_step(reference, reference_step_data)
    np.testing.assert_allclose(
        np.asarray(exec_data.qvel, dtype=np.float64),
        np.asarray(reference_step_data.qvel, dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
        err_msg="一步后 qvel 与参考不一致",
    )
    np.testing.assert_allclose(
        np.asarray(exec_data.qpos, dtype=np.float64),
        np.asarray(reference_step_data.qpos, dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
        err_msg="一步后 qpos 与参考不一致",
    )
    assert exec_data.nefc == reference_step_data.nefc
    np.testing.assert_allclose(
        np.asarray(exec_data.efc_force, dtype=np.float64),
        np.asarray(reference_step_data.efc_force, dtype=np.float64),
        rtol=1e-12,
        atol=1e-12,
        err_msg="一步后接触约束力 efc_force 与参考不一致（未刷新会改变接触求解）",
    )


def test_apply_does_not_touch_live_mjdata() -> None:
    """apply 只改模型参数/常量，不写 live data、不推进物理步。"""
    execution, _ = _execution_env(_compile(_model_xml()))
    planning = _planning_env(_compile(_model_xml()))
    bundle = _bundle_for(execution, planning)

    rng = np.random.default_rng(20261122)
    for env in (execution, planning):
        env.data.qpos[:] = rng.uniform(-0.5, 0.5, size=env.data.qpos.shape)
        env.data.qvel[:] = rng.uniform(-0.5, 0.5, size=env.data.qvel.shape)
        env.data.ctrl[:] = rng.uniform(-5.0, 5.0, size=env.data.ctrl.shape)
        env.data.qfrc_applied[:] = rng.uniform(-1.0, 1.0, size=env.data.qfrc_applied.shape)
        env.data.qacc_warmstart[:] = rng.uniform(
            -1.0, 1.0, size=env.data.qacc_warmstart.shape
        )
        env.data.time = 0.123

    live_fields = (
        "qpos",
        "qvel",
        "ctrl",
        "qfrc_applied",
        "qacc_warmstart",
    )
    before = {
        name: {
            field: np.array(getattr(env.data, field), copy=True)
            for field in live_fields
        }
        | {"time": float(env.data.time)}
        for name, env in (("execution", execution), ("planning", planning))
    }

    apply_physics_override(
        bundle,
        PhysicsOverride(
            condition_id="s3-live-dat",
            racket_mass_scale=1.1,
            armature_scale=2.0,
            restitution=0.6,
        ),
    )

    for name, env in (("execution", execution), ("planning", planning)):
        expected = before[name]
        for field in live_fields:
            np.testing.assert_array_equal(
                np.asarray(getattr(env.data, field)),
                expected[field],
                err_msg=f"{name} live data.{field} 被 apply 改写",
            )
        assert float(env.data.time) == expected["time"], (
            f"{name} live data.time 被 apply 改写（推进了物理步？）"
        )


# ---------------------------------------------------------------------------
# B. 拒绝路径：共享模型 / 同一 env / 缺 body / 错 joint 名，均零半写入
# ---------------------------------------------------------------------------


def _assert_value_error_identity(excinfo: pytest.ExceptionInfo[BaseException]) -> None:
    """共享模型拒绝的消息须可辨识（不强依赖精确文本）。"""
    message = str(excinfo.value)
    assert ("独立" in message) or ("同一" in message), (
        "共享模型拒绝消息无法辨识，应包含“独立”或“同一”之一："
        f"{message!r}"
    )


def test_shared_mjmodel_across_distinct_envs_rejected_before_mutation() -> None:
    """两个不同 env 对象共享同一 MjModel 必须拒绝，且模型零改动。"""
    shared = _compile(_model_xml())
    execution = SimpleNamespace(model=shared, data=mujoco.MjData(shared))
    planning = SimpleNamespace(model=shared, data=mujoco.MjData(shared))
    bundle = _bundle_for(execution, planning)
    before = _model_snapshot(shared)

    with pytest.raises(ValueError) as excinfo:
        apply_physics_override(
            bundle,
            PhysicsOverride(condition_id="shared-model", racket_mass_scale=1.1),
        )
    _assert_value_error_identity(excinfo)
    _assert_snapshot_unchanged(shared, before, label="共享 MjModel")


def test_same_env_object_is_rejected_before_mutation() -> None:
    """execution is planning（同一 env 对象）必须拒绝，且模型零改动。"""
    model = _compile(_model_xml())
    env = SimpleNamespace(model=model, data=mujoco.MjData(model))
    bundle = SimpleNamespace(
        execution=env,
        planning=env,
        joint_names=(_JOINT_NAME,),
        _qvel_indices=(0,),
    )
    before = _model_snapshot(model)

    with pytest.raises(ValueError) as excinfo:
        apply_physics_override(
            bundle,
            PhysicsOverride(condition_id="same-env", armature_scale=2.0),
        )
    _assert_value_error_identity(excinfo)
    _assert_snapshot_unchanged(model, before, label="同一 env")


def test_missing_racket_body_fails_fast_without_mutation() -> None:
    """执行模型缺 r1d_racket body：读取阶段抛 ValueError，两模型零改动。"""
    exec_model = _compile(_model_xml(racket_body="not_r1d_racket"))
    plan_model = _compile(_model_xml())
    execution = SimpleNamespace(model=exec_model, data=mujoco.MjData(exec_model))
    planning = SimpleNamespace(model=plan_model, data=mujoco.MjData(plan_model))
    bundle = _bundle_for(execution, planning)
    exec_before = _model_snapshot(exec_model)
    plan_before = _model_snapshot(plan_model)

    with pytest.raises(ValueError):
        apply_physics_override(
            bundle,
            PhysicsOverride(condition_id="missing-body", armature_scale=2.0),
        )
    _assert_snapshot_unchanged(exec_model, exec_before, label="缺 body 的执行模型")
    _assert_snapshot_unchanged(plan_model, plan_before, label="缺 body 的规划模型")


def test_unknown_joint_name_fails_fast_without_mutation() -> None:
    """bundle.joint_names 含规划模型没有的关节：fail-fast 且零半写入。"""
    exec_model = _compile(_model_xml())
    plan_model = _compile(_model_xml())
    execution = SimpleNamespace(model=exec_model, data=mujoco.MjData(exec_model))
    planning = SimpleNamespace(model=plan_model, data=mujoco.MjData(plan_model))
    bundle = SimpleNamespace(
        execution=execution,
        planning=planning,
        joint_names=("definitely_missing_joint",),
        _qvel_indices=(0,),
    )
    exec_before = _model_snapshot(exec_model)
    plan_before = _model_snapshot(plan_model)

    with pytest.raises(ValueError):
        apply_physics_override(
            bundle,
            PhysicsOverride(condition_id="unknown-joint", armature_scale=2.0),
        )
    _assert_snapshot_unchanged(exec_model, exec_before, label="错 joint 的执行模型")
    _assert_snapshot_unchanged(plan_model, plan_before, label="错 joint 的规划模型")


# ---------------------------------------------------------------------------
# C. planning 隔离 + restitution + nominal 1.0 修复陈旧常量
# ---------------------------------------------------------------------------


def test_planning_isolated_and_restitution_execution_only() -> None:
    """覆盖后 planning 全数组/派生常量不变；restitution 只写执行侧。"""
    execution, restitution_calls = _execution_env(_compile(_model_xml()))
    planning = _planning_env(_compile(_model_xml()))
    bundle = _bundle_for(execution, planning)
    planning_before = _model_snapshot(planning.model)
    exec_model = execution.model

    override = PhysicsOverride(
        condition_id="s3-isolation",
        damping_scale=2.0,
        armature_scale=2.0,
        racket_mass_scale=1.1,
        restitution=0.6,
    )
    snapshot = apply_physics_override(bundle, override)

    # 1) planning 参数与派生常量逐位不变。
    _assert_snapshot_unchanged(planning.model, planning_before, label="planning")
    # 2) 弹跳恢复系数只写执行侧：planning 桩没有该入口/属性。
    assert restitution_calls == [pytest.approx(0.6)]
    assert snapshot["applied_restitution"] == pytest.approx(0.6)
    assert snapshot["nominal_restitution"] == pytest.approx(0.75)
    assert not hasattr(planning, "set_bounce_restitution")
    assert not hasattr(planning, "bounce_restitution")
    # 3) 执行侧参数确实被覆盖（隔离测试只验证方向，不重复 A1 紧容差）。
    exec_body = _racket_body_id(exec_model)
    assert exec_model.dof_damping[0] == pytest.approx(_BASE_DAMPING * 2.0)
    assert exec_model.dof_armature[0] == pytest.approx(_BASE_ARMATURE * 2.0)
    assert exec_model.body_mass[exec_body] == pytest.approx(_BASE_MASS * 1.1)
    # 4) 快照两套都含新增派生字段且与各自模型一致。
    _assert_snapshot_section(
        snapshot["execution"],
        exec_model,
        body_id=exec_body,
        indices=(0,),
        label="执行模型",
    )
    _assert_snapshot_section(
        snapshot["planning"],
        planning.model,
        body_id=_racket_body_id(planning.model),
        indices=(0,),
        label="规划模型",
    )


def test_nominal_multiplier_repairs_stale_constants() -> None:
    """nominal 全 1.0 覆盖也必须刷新外部直接改写参数造成的 stale 常量。"""
    # 参考模型：把 stale 的 armature 直接写进 XML 独立重编译。
    stale_armature = 0.37
    reference = _compile(_model_xml(armature=stale_armature))
    exec_model = _compile(_model_xml())
    exec_model.dof_armature[_joint_dof(exec_model)] = stale_armature
    # stale 证据：参数与参考相同，但派生常量未刷新。
    for field in _PARAM_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(exec_model, field), dtype=np.float64),
            np.asarray(getattr(reference, field), dtype=np.float64),
            err_msg=f"stale 证据前提失败：参数 {field} 与参考模型不同",
        )
    stale_delta = max(
        float(
            np.max(
                np.abs(
                    np.asarray(getattr(exec_model, field), dtype=np.float64)
                    - np.asarray(getattr(reference, field), dtype=np.float64)
                )
            )
        )
        for field in _DERIVED_FIELDS
    )
    assert stale_delta > 1e-2, "stale 证据不显著，无法验证 nominal 1.0 的刷新"

    execution, restitution_calls = _execution_env(exec_model)
    # A-102：有效物理身份要求规划/执行参数同构，因此 planning 也编译成
    # 与执行模型相同的 stale armature（两者只差派生常量刷新状态）。
    planning = _planning_env(_compile(_model_xml(armature=stale_armature)))
    planning_before = _model_snapshot(planning.model)
    bundle = _bundle_for(execution, planning)

    # 全 1.0 的 nominal 覆盖：乘数不变，但必须刷新派生常量。
    snapshot = apply_physics_override(
        bundle, PhysicsOverride(condition_id="nominal-1.0"), nominal_restitution=0.25
    )

    # 1) 参数不变，派生常量与独立重编译参考紧容差一致。
    for field in _PARAM_FIELDS:
        np.testing.assert_array_equal(
            np.asarray(getattr(exec_model, field), dtype=np.float64),
            np.asarray(getattr(reference, field), dtype=np.float64),
            err_msg=f"nominal 1.0 不应改变参数 {field}",
        )
    _assert_derived_allclose(exec_model, reference, label="nominal 1.0")
    # 2) 再对本模型做一次 raw mj_setConst 不应改变任何派生常量（已一致）。
    exec_derived_before = _derived_snapshot(exec_model)
    _raw_set_const(exec_model)
    for field, expected in _derived_snapshot(exec_model).items():
        np.testing.assert_array_equal(
            expected,
            exec_derived_before[field],
            err_msg=f"nominal 1.0 后 {field} 仍与 raw mj_setConst 不一致",
        )
    # 3) 快照体现修复后的派生常量；planning 不变、无 restitution 入口。
    _assert_snapshot_section(
        snapshot["execution"],
        exec_model,
        body_id=_racket_body_id(exec_model),
        indices=(0,),
        label="执行模型",
    )
    _assert_snapshot_unchanged(planning.model, planning_before, label="planning")
    assert restitution_calls == [pytest.approx(0.25)]
    assert not hasattr(planning, "set_bounce_restitution")
    assert not hasattr(planning, "bounce_restitution")


# ---------------------------------------------------------------------------
# D. 真实 R1D：三入口派生常量一致 + P3 后仍有执行侧一致/planning 不变
# ---------------------------------------------------------------------------


def _resolve(argv: list[str]) -> ResolvedV12Config:
    """用真实 CLI 解析器 + T3 解析层构造 ResolvedV12Config。"""
    import rm65_mpc_v12 as v12

    parser = v12._build_parser()
    args = parser.parse_args(argv)
    explicit = v12._explicit_cli_actions(parser, argv)
    return v12.resolve_v12_config(args, explicit)


@pytest.fixture(scope="module")
def r1d_bundle() -> object:
    """构造一次真实 R1D V12 bundle（供 D 组两个检查共用，控制构建成本）。"""
    config = _resolve(
        [
            "--robot-config",
            str(_R1D_RIGHT_PROFILE),
            "--seed",
            "42",
            "--no-plot",
        ]
    )
    return build_v12_robot(config)


def test_real_r1d_three_entrances_and_p3_refresh(r1d_bundle: V12RobotBundle) -> None:
    """真实 R1D 三入口派生常量一致；P3 后 execution 一致、planning 不变。"""
    bundle = r1d_bundle
    factory_env = bundle.planning_env_factory()
    entries = (
        ("execution", bundle.execution),
        ("planning", bundle.planning),
        ("planning_env_factory", factory_env),
    )

    # 1) 三个入口在 build 期注入估计阻尼/armature 后，派生常量必须已与
    #    本模型 raw mj_setConst 参考逐位一致（delta==0）。
    for label, env in entries:
        derived_before = _derived_snapshot(env.model)
        _raw_set_const(env.model)
        derived_after = _derived_snapshot(env.model)
        for field in _DERIVED_FIELDS:
            np.testing.assert_array_equal(
                derived_after[field],
                derived_before[field],
                err_msg=(
                    f"真实 R1D {label}: 派生常量 {field} 与 raw mj_setConst "
                    "不一致，说明注入阻尼/armature 后未刷新"
                ),
            )

    # 2) P3 非 1.0 覆盖：execution 参数按乘数生效，派生常量与本模型 raw
    #    mj_setConst 一致；planning 参数/派生常量完全不变。
    exec_model = bundle.execution.model
    exec_indices = np.asarray(bundle._qvel_indices, dtype=np.int64)
    exec_body_id = _racket_body_id(exec_model)
    execution_before = _model_snapshot(exec_model)
    planning_before = _model_snapshot(bundle.planning.model)
    snapshot = apply_physics_override(
        bundle,
        PhysicsOverride(
            condition_id="s3-real-r1d",
            damping_scale=1.0,
            armature_scale=2.0,
            racket_mass_scale=1.1,
            restitution=0.6,
        ),
    )
    _assert_snapshot_unchanged(
        bundle.planning.model, planning_before, label="真实 R1D planning"
    )
    np.testing.assert_array_equal(
        np.asarray(exec_model.dof_armature, dtype=np.float64)[exec_indices],
        np.asarray(execution_before["dof_armature"], dtype=np.float64)[exec_indices]
        * 2.0,
        err_msg="真实 R1D execution dof_armature 未按 armature_scale 生效",
    )
    np.testing.assert_array_equal(
        np.asarray(exec_model.dof_damping, dtype=np.float64)[exec_indices],
        np.asarray(execution_before["dof_damping"], dtype=np.float64)[exec_indices],
        err_msg="真实 R1D execution dof_damping 不应改变（damping_scale=1.0）",
    )
    np.testing.assert_array_equal(
        np.asarray(exec_model.body_mass, dtype=np.float64)[exec_body_id],
        np.asarray(execution_before["body_mass"], dtype=np.float64)[exec_body_id]
        * 1.1,
        err_msg="真实 R1D execution 球拍 mass 未按 racket_mass_scale 生效",
    )
    np.testing.assert_array_equal(
        np.asarray(exec_model.body_inertia, dtype=np.float64)[exec_body_id],
        np.asarray(execution_before["body_inertia"], dtype=np.float64)[exec_body_id]
        * 1.1,
        err_msg="真实 R1D execution 球拍 inertia 未按 racket_mass_scale 生效",
    )
    exec_derived_before = _derived_snapshot(exec_model)
    _raw_set_const(exec_model)
    for field, expected in _derived_snapshot(exec_model).items():
        np.testing.assert_array_equal(
            expected,
            exec_derived_before[field],
            err_msg=(
                f"真实 R1D P3 覆盖后 execution 派生常量 {field} 与 "
                "raw mj_setConst 不一致"
            ),
        )
    # 3) 快照派生字段反映覆盖后模型；restitution 只写执行侧。
    _assert_snapshot_section(
        snapshot["execution"],
        exec_model,
        body_id=exec_body_id,
        indices=tuple(int(i) for i in bundle._qvel_indices),
        label="真实 R1D 执行模型",
    )
    _assert_snapshot_section(
        snapshot["planning"],
        bundle.planning.model,
        body_id=_racket_body_id(bundle.planning.model),
        indices=_planning_dofs(bundle),
        label="真实 R1D 规划模型",
    )
    assert snapshot["applied_restitution"] == pytest.approx(0.6)
    assert bundle.execution.bounce_restitution == pytest.approx(0.6)
    assert not hasattr(bundle.planning, "bounce_restitution")
