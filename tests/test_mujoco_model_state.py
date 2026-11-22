"""``src.utils.mujoco_model_state`` 刷新工具的契约测试（E2c 切片 S1）。

背景：MuJoCo 的 ``MjModel`` 中 ``body_subtreemass``/``dof_M0``/
``body_invweight0``/``dof_invweight0`` 等派生常量只在模型编译（或显式
``mj_setConst``）时按当时的 ``body_mass``/``body_inertia``/``dof_armature``
等参数计算一次；运行时直接修改这些参数后派生常量不会自动更新（E0 review
F06：质量 ×1.1、armature ×2 后 ``body_mass=1.1`` 而 ``body_subtreemass``
仍为旧值）。本文件验证 ``refresh_model_constants`` 的契约：

1. 刷新只写 ``MjModel`` 的派生常量：调用方 live ``MjData`` 的
   qpos/qvel/time/ctrl/qfrc_applied/qacc_warmstart 逐元素不变，质量/armature
   等可调参数也不被改写（不推进物理步、不重置 live 状态）；
2. 修改参数后刷新得到的派生常量，与"用相同参数值独立重新编译"的参考
   模型逐字段一致（mass、armature、mass+armature 三个用例），且用例对
   "刷新前陈旧"敏感（先断言未刷新时确实与参考不一致）；
3. 刷新幂等：连续两次调用不漂移，第二次仍与参考一致；
4. 模块导入无副作用：导入后不存在模块级 ``MjModel``/``MjData`` 实例，
   模块源码顶层没有编译 XML / 构造 ``MjModel`` 的调用。

测试全部使用内联小型 XML（不依赖外部模型资产、不新增资产文件），
不 mock MuJoCo；派生常量直接从真实 ``MjModel`` 数组读取并与
``from_xml_string`` 独立重编译的参考模型比较。
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import pytest

import src.utils.mujoco_model_state as model_state
from src.utils.mujoco_model_state import refresh_model_constants

# 内联三刚体/三关节模型：root(slide, z) → mid(hinge, y) → tip(hinge, x)。
# 每个刚体用显式 <inertial>，使 XML 声明的质量/惯量精确等于
# MjModel.body_mass/body_inertia（不受几何体质量合成影响），
# 从而可以用"带相同参数值的 XML 重新编译"作为独立参考路径。
_XML_TEMPLATE = """<mujoco model="mujoco_model_state_probe">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <worldbody>
    <body name="root" pos="0 0 0.2">
      <joint name="j_root" type="slide" axis="0 0 1" armature="{armature_root}"/>
      <inertial pos="0 0 0" mass="{mass_root}" diaginertia="0.02 0.02 0.02"/>
      <body name="mid" pos="0 0 0.1">
        <joint name="j_mid" type="hinge" axis="0 1 0" armature="{armature_mid}"/>
        <inertial pos="0 0 0" mass="{mass_mid}" diaginertia="0.02 0.02 0.02"/>
        <body name="tip" pos="0 0 0.1">
          <joint name="j_tip" type="hinge" axis="1 0 0" armature="{armature_tip}"/>
          <inertial pos="0 0 0" mass="{mass_tip}" diaginertia="0.02 0.02 0.02"/>
          <site name="tip_site" pos="0 0 0.05" size="0.005"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m_root" joint="j_root"/>
    <motor name="m_mid" joint="j_mid"/>
    <motor name="m_tip" joint="j_tip"/>
  </actuator>
</mujoco>
"""

# 内联 XML 的基准参数（质量 kg、关节 armature kg·m² 量级）。
_BASE_PARAMS: dict[str, float] = {
    "mass_root": 1.0,
    "mass_mid": 0.8,
    "mass_tip": 0.6,
    "armature_root": 0.05,
    "armature_mid": 0.1,
    "armature_tip": 0.2,
}

# 本机固定 MuJoCo 3.9.0；这些派生常量字段均存在。若未来升级移除字段，
# 需要同步调整本列表（测试会显式失败而不是静默跳过）。
_DERIVED_FIELDS: tuple[str, ...] = (
    "body_subtreemass",
    "dof_M0",
    "body_invweight0",
    "dof_invweight0",
)

# 紧容差：本机实测同库两条编译路径（mj_setConst 刷新 vs from_xml_string
# 重编译）在四个字段上逐位一致（最大绝对差 0.0）。这里仍保留
# rtol=1e-12/atol=1e-14 以抵御未来 MuJoCo 浮点实现差异，但不得放宽到
# 掩盖"派生常量没有真正刷新"这类错误。
_RTOL = 1e-12
_ATOL = 1e-14

# 修改后的参数值：tip 质量 ×1.1（模拟物理失配的质量覆盖），
# mid 关节 armature 0.1 → 0.4（模拟 armature 估计注入）。
_SCALED_MASS_TIP = _BASE_PARAMS["mass_tip"] * 1.1
_SCALED_ARMATURE_MID = 0.4


@dataclass(frozen=True)
class _RefreshCase:
    """单个"直接改参数 → 刷新 → 对照独立重编译"的测试用例。

    Attributes:
        case_id: 用例标识（pytest id）。
        xml_overrides: 独立重编译参考模型时覆盖的 XML 模板参数。
        body_mass: 直接写入 ``model.body_mass`` 的 body 名 → 质量值。
        dof_armature: 直接写入 ``model.dof_armature`` 的关节名 → armature 值。
        stale_diff_fields: 未刷新时应与参考不一致的派生常量字段
            （证明用例对陈旧状态敏感）。
        stale_same_fields: 未刷新时就应等于参考的派生常量字段
            （证明参数影响的物理范围符合预期）。
    """

    case_id: str
    xml_overrides: Mapping[str, float]
    body_mass: Mapping[str, float]
    dof_armature: Mapping[str, float]
    stale_diff_fields: tuple[str, ...]
    stale_same_fields: tuple[str, ...] = ()


_CASES: tuple[_RefreshCase, ...] = (
    _RefreshCase(
        case_id="mass",
        xml_overrides={"mass_tip": _SCALED_MASS_TIP},
        body_mass={"tip": _SCALED_MASS_TIP},
        dof_armature={},
        stale_diff_fields=("body_subtreemass", "dof_M0"),
    ),
    _RefreshCase(
        case_id="armature",
        xml_overrides={"armature_mid": _SCALED_ARMATURE_MID},
        body_mass={},
        dof_armature={"j_mid": _SCALED_ARMATURE_MID},
        stale_diff_fields=("dof_M0",),
        stale_same_fields=("body_subtreemass",),
    ),
    _RefreshCase(
        case_id="mass+armature",
        xml_overrides={
            "mass_tip": _SCALED_MASS_TIP,
            "armature_mid": _SCALED_ARMATURE_MID,
        },
        body_mass={"tip": _SCALED_MASS_TIP},
        dof_armature={"j_mid": _SCALED_ARMATURE_MID},
        stale_diff_fields=("body_subtreemass", "dof_M0"),
    ),
)


def _render_xml(**overrides: float) -> str:
    """按参数值渲染内联 XML 文本。

    使用 ``repr(float(value))`` 输出浮点字面量，保证数值经过 XML 解析后
    与 Python 中被赋给 ``MjModel`` 参数数组的 double 精确相等，
    使"独立重编译参考"在数值上是同一组参数。

    Args:
        **overrides: 覆盖 ``_BASE_PARAMS`` 中同名字段的参数值。

    Returns:
        可直接传给 ``mujoco.MjModel.from_xml_string`` 的 XML 文本。
    """
    params = {**_BASE_PARAMS, **overrides}
    return _XML_TEMPLATE.format(
        **{key: repr(float(value)) for key, value in params.items()}
    )


def _build_model(**overrides: float) -> mujoco.MjModel:
    """用内联 XML 构造测试模型，并校验维度符合测试预期。

    Args:
        **overrides: 覆盖 ``_BASE_PARAMS`` 中同名字段的参数值。

    Returns:
        新编译的 ``mujoco.MjModel``（nq=nv=nu=3）。
    """
    model = mujoco.MjModel.from_xml_string(_render_xml(**overrides))
    assert (model.nq, model.nv, model.nu) == (3, 3, 3), (
        "内联 XML 的维度与测试预期不符："
        f"nq={model.nq} nv={model.nv} nu={model.nu}"
    )
    return model


def _body_id(model: mujoco.MjModel, name: str) -> int:
    """按名称返回 body id，找不到时让断言失败。"""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert body_id >= 0, f"模型中找不到 body {name!r}"
    return int(body_id)


def _dof_address(model: mujoco.MjModel, joint_name: str) -> int:
    """按关节名返回 qvel/dof 地址，找不到时让断言失败。"""
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    assert joint_id >= 0, f"模型中找不到关节 {joint_name!r}"
    return int(model.jnt_dofadr[joint_id])


def _apply_parameter_changes(model: mujoco.MjModel, case: _RefreshCase) -> None:
    """把用例声明的参数直接写入模型数组（模拟运行时物理参数覆盖）。"""
    for body_name, mass in case.body_mass.items():
        model.body_mass[_body_id(model, body_name)] = mass
    for joint_name, armature in case.dof_armature.items():
        model.dof_armature[_dof_address(model, joint_name)] = armature


def _derived_constants(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """抓取派生常量数组的独立副本（避免后续刷新改写已抓取的视图）。"""
    return {
        field: np.array(getattr(model, field), copy=True)
        for field in _DERIVED_FIELDS
    }


def _assert_constants_match_reference(
    actual: Mapping[str, np.ndarray],
    expected: Mapping[str, np.ndarray],
    *,
    context: str,
) -> None:
    """逐字段断言派生常量与独立重编译参考一致（紧容差）。"""
    for field in _DERIVED_FIELDS:
        np.testing.assert_allclose(
            actual[field],
            expected[field],
            rtol=_RTOL,
            atol=_ATOL,
            err_msg=f"{context}：派生常量 {field} 与独立重编译参考不一致",
        )


def _populate_live_data(data: mujoco.MjData) -> None:
    """向 live ``MjData`` 写入可识别的非零状态，供逐元素隔离断言使用。"""
    data.time = 0.375
    data.qpos[:] = [0.25, -0.5, 0.125]
    data.qvel[:] = [0.11, -0.22, 0.33]
    data.ctrl[:] = [0.4, -0.5, 0.6]
    data.qfrc_applied[:] = [0.7, -0.8, 0.9]
    data.qacc_warmstart[:] = [1.1, -1.2, 1.3]
    assert data.time != 0.0
    for name in ("qpos", "qvel", "ctrl", "qfrc_applied", "qacc_warmstart"):
        assert np.all(np.asarray(getattr(data, name)) != 0.0), (
            f"live data.{name} 应包含非零值，否则隔离断言不敏感"
        )


def test_refresh_keeps_live_data_and_parameters_untouched() -> None:
    """刷新只更新 MjModel 常量：live data 与可调参数逐元素不变。"""
    model = _build_model()
    data = mujoco.MjData(model)
    _populate_live_data(data)

    body_mass_before = model.body_mass.copy()
    dof_armature_before = model.dof_armature.copy()
    time_before = data.time
    live_before = {
        "qpos": np.array(data.qpos, copy=True),
        "qvel": np.array(data.qvel, copy=True),
        "ctrl": np.array(data.ctrl, copy=True),
        "qfrc_applied": np.array(data.qfrc_applied, copy=True),
        "qacc_warmstart": np.array(data.qacc_warmstart, copy=True),
    }

    refresh_model_constants(model)

    # 时间与 live 数组必须逐元素完全一致（atol=0），证明 scratch 未写入。
    assert data.time == time_before, "刷新不应改变 live data.time"
    for name, expected in live_before.items():
        np.testing.assert_array_equal(
            np.asarray(getattr(data, name)),
            expected,
            err_msg=f"刷新不应改写 live data 的 {name}",
        )

    # 刷新不是"恢复标称参数"：可调参数保持调用方设置的值。
    np.testing.assert_array_equal(
        model.body_mass,
        body_mass_before,
        err_msg="刷新不应改写 model.body_mass",
    )
    np.testing.assert_array_equal(
        model.dof_armature,
        dof_armature_before,
        err_msg="刷新不应改写 model.dof_armature",
    )


@pytest.mark.parametrize("case", _CASES, ids=[case.case_id for case in _CASES])
def test_refresh_matches_independently_recompiled_model(case: _RefreshCase) -> None:
    """改参数后刷新：派生常量与相同参数独立重编译的参考模型一致。"""
    model = _build_model()
    _apply_parameter_changes(model, case)

    # 独立参考路径：把相同参数值写进 XML 文本后重新编译（不走 mj_setConst）。
    reference = _build_model(**case.xml_overrides)
    expected = _derived_constants(reference)

    # 先证明未刷新时确实陈旧：否则本用例对"漏刷新"不敏感。
    stale = _derived_constants(model)
    for field in case.stale_diff_fields:
        assert not np.allclose(
            stale[field], expected[field], rtol=_RTOL, atol=_ATOL
        ), f"用例 {case.case_id}：刷新前 {field} 已与参考一致，用例不敏感"
    for field in case.stale_same_fields:
        np.testing.assert_allclose(
            stale[field],
            expected[field],
            rtol=_RTOL,
            atol=_ATOL,
            err_msg=f"用例 {case.case_id}：{field} 不应受该参数影响",
        )

    refresh_model_constants(model)

    _assert_constants_match_reference(
        _derived_constants(model), expected, context=f"用例 {case.case_id}"
    )

    # 刷新也不得把调用方设置的参数还原成编译时的旧值。
    for body_name, mass in case.body_mass.items():
        assert float(model.body_mass[_body_id(model, body_name)]) == pytest.approx(
            mass, rel=0.0, abs=0.0
        ), f"用例 {case.case_id}：刷新后 {body_name} 质量被改写"
    for joint_name, armature in case.dof_armature.items():
        assert float(
            model.dof_armature[_dof_address(model, joint_name)]
        ) == pytest.approx(
            armature, rel=0.0, abs=0.0
        ), f"用例 {case.case_id}：刷新后 {joint_name} armature 被改写"


def test_refreshed_constants_follow_physics_expectations() -> None:
    """刷新结果符合由模型结构与参数直接推导的物理预期（不依赖参考模型）。

    组合用例：tip 质量 ×1.1（0.6 → 0.66）、mid 关节 armature 0.1 → 0.4，
    各刚体 diaginertia 均为 0.02。预期：

    * 子树质量按 body 链累加：tip=0.66、mid=0.8+0.66=1.46、
      root/world=1.0+1.46=2.46；
    * root 为沿 z 的滑移关节，整条链一起平移：
      ``dof_M0 = 总质量 + root armature = 2.46 + 0.05 = 2.51``；
    * mid 为绕 y 的铰链：``dof_M0 = 自身与 tip 对 y 轴的惯量
      (0.02+0.02) + mid armature + tip 质量 × 0.1² 平行轴项
      = 0.02+0.02+0.4+0.0066 = 0.4466``；
    * tip 为绕 x 的铰链：``dof_M0 = 0.02 + armature_tip = 0.22``（不受改动）。
    """
    model = _build_model()
    _apply_parameter_changes(model, _CASES[2])  # mass+armature 组合用例
    refresh_model_constants(model)

    total_mass = (
        _BASE_PARAMS["mass_root"] + _BASE_PARAMS["mass_mid"] + _SCALED_MASS_TIP
    )
    np.testing.assert_allclose(
        np.asarray(model.body_subtreemass),
        np.array(
            [
                total_mass,
                total_mass,
                _BASE_PARAMS["mass_mid"] + _SCALED_MASS_TIP,
                _SCALED_MASS_TIP,
            ]
        ),
        rtol=_RTOL,
        atol=_ATOL,
        err_msg="刷新后子树质量不符合刚体链质量累加的物理预期",
    )
    np.testing.assert_allclose(
        np.asarray(model.dof_M0),
        np.array(
            [
                total_mass + _BASE_PARAMS["armature_root"],
                0.02 + 0.02 + _SCALED_ARMATURE_MID + _SCALED_MASS_TIP * 0.1**2,
                0.02 + _BASE_PARAMS["armature_tip"],
            ]
        ),
        rtol=_RTOL,
        atol=_ATOL,
        err_msg="刷新后 dof_M0 不符合质量/惯量/armature 的物理预期",
    )


def test_refresh_is_idempotent() -> None:
    """连续两次刷新不漂移，第二次结果仍与独立重编译参考一致。"""
    case = _CASES[2]  # mass+armature 组合用例
    model = _build_model()
    _apply_parameter_changes(model, case)
    reference = _build_model(**case.xml_overrides)

    refresh_model_constants(model)
    first = _derived_constants(model)
    refresh_model_constants(model)
    second = _derived_constants(model)

    for field in _DERIVED_FIELDS:
        np.testing.assert_allclose(
            second[field],
            first[field],
            rtol=_RTOL,
            atol=_ATOL,
            err_msg=f"连续第二次刷新使 {field} 发生漂移",
        )
    _assert_constants_match_reference(
        second, _derived_constants(reference), context="幂等第二次刷新"
    )


def test_import_creates_no_model_and_source_has_no_toplevel_xml_compile() -> None:
    """模块导入无副作用：无模块级模型实例，源码顶层不编译 XML。"""
    module_instances = [
        name
        for name, value in vars(model_state).items()
        if isinstance(value, (mujoco.MjModel, mujoco.MjData))
    ]
    assert module_instances == [], (
        f"模块级不应存在 MjModel/MjData 实例：{module_instances}"
    )
    assert model_state.__all__ == ["refresh_model_constants"], (
        "模块应只公开 refresh_model_constants 一个函数"
    )

    # 最小静态检查：读取模块源码，确认顶层（import 时执行的部分）没有
    # from_xml* 或 MjModel(...) 调用；函数体在 import 时不执行，跳过不误报。
    module_path = Path(model_state.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    forbidden_attrs = {"from_xml", "from_xml_path", "from_xml_string"}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub_node in ast.walk(node):
            if not isinstance(sub_node, ast.Call):
                continue
            func = sub_node.func
            if isinstance(func, ast.Attribute):
                assert func.attr not in forbidden_attrs, (
                    f"模块顶层出现编译 XML 的调用：{func.attr}"
                )
            elif isinstance(func, ast.Name):
                assert func.id != "MjModel", "模块顶层出现 MjModel(...) 构造调用"
