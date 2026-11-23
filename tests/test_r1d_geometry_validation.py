"""S13 A-104/A-105：R1D 球拍 TCP/拍面几何契约校验测试。

覆盖契约（B5 design §3.2 ``_resolve_geometry``）：

- ``require_tcp_in_racket=True``（默认）时校验：
  1. ``racket_center`` site 必须**直接**挂在拍体 body 上
     （``site_bodyid[site] == racket_body_id``）；
  2. 拍体名校验的每个 geom 的 body 必须位于拍体**子树**内；
  3. 拍面 geom 的 body 必须位于拍体**子树**内（允许挂在拍体子 body 上，
     不要求 body_id 严格等于拍体 id——lead 口径 A-105）；
  4. 初始位形下 site 到拍面 geom 中心距离 ≤ ``geom_rbound + 0.05 m``；
- 任一不自洽模型在**解析入口**抛 ``ValueError``（错误信息含实测与期望），
  不做静默校准；正确模型通过并返回 ``RobotGeometry``；
- ``require_tcp_in_racket=False`` 保留旧模型路径（仍解析 id、跳过契约校验）；
- ``face_tolerance_m`` 非法（负数/非有限）直接拒绝。

测试用小尺寸内联 MJCF（临时模型字符串，不写仓库 configs），无需仿真步。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

pytest.importorskip("mujoco")

from src.sim.robot_adapters.types import _resolve_geometry

#: 球拍中心 site 位于拍体本地坐标 (0.1, 0, 0)；拍面球 geom 半径 0.1 也居中
#: 于同一位置 → 距离 0，容差内。
_BASE_XML = """<mujoco model="r1d_geometry_probe">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 -9.81"/>
  <worldbody>
    <body name="r1d_racket" pos="0 0 1">
      <joint name="r1d_racket_slide" type="slide" axis="0 0 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.02 0.02 0.01"/>
      <site name="racket_center" pos="0.1 0 0" size="0.005"/>
      <geom name="racket_face" type="sphere" size="0.1" pos="0.1 0 0"
            mass="0.5" friction="1 0.005 0.0001" contype="8" conaffinity="16"/>
      <geom name="racket_handle" type="capsule" size="0.01 0.1" pos="0 0 0"
            mass="0.2" contype="0" conaffinity="0"/>
    </body>
    <body name="ball" pos="0.3 -0.6 2.2">
      <freejoint name="ball_freejoint"/>
      <inertial pos="0 0 0" mass="0.058" diaginertia="0.00011 0.00011 0.00011"/>
      <geom name="ball" type="sphere" size="0.033" mass="0.058"
            contype="16" conaffinity="10"/>
    </body>
  </worldbody>
</mujoco>
"""


def _compile(xml: str):
    """从内联 XML 编译一个全新 MjModel（临时模型，不落盘）。"""
    import mujoco

    return mujoco.MjModel.from_xml_string(xml)


def _resolve(model, *, require: bool = True, tolerance: float = 0.05):
    """按生产签名调用几何解析入口。"""
    return _resolve_geometry(
        model,
        racket_center_site="racket_center",
        racket_face_geom="racket_face",
        racket_body="r1d_racket",
        ball_geom="ball",
        ball_joint="ball_freejoint",
        require_tcp_in_racket=require,
        face_tolerance_m=tolerance,
    )


# ---------------------------------------------------------------- 正确模型


def test_correct_model_passes_and_returns_geometry() -> None:
    """正确模型通过契约并返回完整 RobotGeometry（含拍体 geom 名单）。"""
    geometry = _resolve(_compile(_BASE_XML))
    assert geometry.racket_body == "r1d_racket"
    assert geometry.racket_center_site == "racket_center"
    assert geometry.racket_face_geom == "racket_face"
    assert geometry.ball_geom == "ball"
    assert geometry.ball_joint == "ball_freejoint"
    assert geometry.racket_body_id >= 0
    assert set(geometry.racket_geom_names) == {"racket_face", "racket_handle"}
    # 法兰缺省取拍体父 body（world 下直接挂 → 父为 world body 0）
    assert geometry.flange_body_id == 0


def test_face_geom_on_racket_subtree_child_body_passes() -> None:
    """拍面 geom 允许挂在拍体子 body 上（子树口径，不要求 body_id 相等）。"""
    xml = _BASE_XML.replace(
        '<geom name="racket_face" type="sphere" size="0.1" pos="0.1 0 0"\n'
        '            mass="0.5" friction="1 0.005 0.0001" contype="8" conaffinity="16"/>',
        '<body name="racket_face_holder" pos="0 0 0">\n'
        '        <geom name="racket_face" type="sphere" size="0.1" pos="0.1 0 0"\n'
        '              mass="0.5" friction="1 0.005 0.0001" contype="8" conaffinity="16"/>\n'
        "      </body>",
    )
    assert "racket_face_holder" in xml
    model = _compile(xml)
    geometry = _resolve(model)
    # 拍面 geom 的 body 是拍体子 body（不等于拍体 id，但仍在子树内）。
    face_body_id = int(model.geom_bodyid[geometry.racket_face_geom_id])
    assert face_body_id != geometry.racket_body_id
    assert int(model.body_parentid[face_body_id]) == geometry.racket_body_id


# ---------------------------------------------------------------- 错误模型


def test_site_on_non_racket_body_rejected() -> None:
    """把 TCP site 挂到非拍体 body（拍体子 body）→ 拒绝（TCP 必须同刚体）。"""
    xml = _BASE_XML.replace(
        '<site name="racket_center" pos="0.1 0 0" size="0.005"/>',
        "",
    ).replace(
        '<body name="ball" pos="0.3 -0.6 2.2">',
        '<body name="racket_face_holder" pos="0 0 0">\n'
        '        <site name="racket_center" pos="0.1 0 0" size="0.005"/>\n'
        "      </body>\n"
        '    <body name="ball" pos="0.3 -0.6 2.2">',
    )
    with pytest.raises(ValueError, match="必须挂在拍体"):
        _resolve(_compile(xml))


def test_face_geom_outside_racket_subtree_rejected() -> None:
    """拍面 geom 放到拍体子树外（挂到球 body 上）→ 拒绝。"""
    xml = _BASE_XML.replace(
        '<geom name="racket_face" type="sphere" size="0.1" pos="0.1 0 0"\n'
        '            mass="0.5" friction="1 0.005 0.0001" contype="8" conaffinity="16"/>',
        "",
    ).replace(
        '<geom name="ball" type="sphere" size="0.033" mass="0.058"\n'
        '            contype="16" conaffinity="10"/>',
        '<geom name="racket_face" type="sphere" size="0.1" pos="0.1 0 0"\n'
        '            mass="0.5" contype="8" conaffinity="16"/>\n'
        '      <geom name="ball" type="sphere" size="0.033" mass="0.058"\n'
        '            contype="16" conaffinity="10"/>',
    )
    assert xml.count('name="racket_face"') == 1
    with pytest.raises(ValueError, match="不属于拍体"):
        _resolve(_compile(xml))


def test_site_outside_face_tolerance_rejected() -> None:
    """site 偏离拍面中心超过 ``rbound + 容差`` → 拒绝并报告实测距离。"""
    xml = _BASE_XML.replace(
        '<site name="racket_center" pos="0.1 0 0" size="0.005"/>',
        '<site name="racket_center" pos="0.5 0 0" size="0.005"/>',
    )
    with pytest.raises(ValueError) as excinfo:
        _resolve(_compile(xml))
    message = str(excinfo.value)
    assert "超过允许" in message
    assert "face_tolerance_m" in message
    # 实测距离 0.4 m > rbound 0.1 + 0.05，错误信息必须给出实测 site/拍面中心
    assert "实测 site=" in message


def test_site_offset_within_custom_tolerance_passes() -> None:
    """容差参数确实生效：距离处于 rbound 与 rbound+tol 之间时按容差判定。"""
    xml = _BASE_XML.replace(
        '<site name="racket_center" pos="0.1 0 0" size="0.005"/>',
        '<site name="racket_center" pos="0.22 0 0" size="0.005"/>',
    )
    model = _compile(xml)
    # 距离 0.12 m：rbound=0.1 + 容差 0.05 = 0.15 → 通过。
    geometry = _resolve(model, tolerance=0.05)
    assert geometry.racket_body == "r1d_racket"
    # 容差 0 时 0.12 > 0.1 被拒（证明容差不是被忽略的装饰参数）。
    with pytest.raises(ValueError, match="超过允许"):
        _resolve(model, tolerance=0.0)


def test_negative_face_tolerance_rejected() -> None:
    """face_tolerance_m 为负 → 直接拒绝（不进入距离计算）。"""
    with pytest.raises(ValueError, match="face_tolerance_m"):
        _resolve(_compile(_BASE_XML), tolerance=-0.01)


def test_require_tcp_disabled_skips_contract() -> None:
    """显式关闭契约校验时，坏模型仍可解析 id（legacy 兼容路径）。"""
    xml = _BASE_XML.replace(
        '<site name="racket_center" pos="0.1 0 0" size="0.005"/>',
        '<site name="racket_center" pos="0.5 0 0" size="0.005"/>',
    )
    model = _compile(xml)
    geometry = _resolve(model, require=False)
    assert geometry.racket_center_site_id >= 0
    assert geometry.racket_face_geom_id >= 0


def test_geometry_ids_match_compiled_model() -> None:
    """返回的 id 与编译后模型逐项一致（按名解析正确）。"""
    import mujoco

    model = _compile(_BASE_XML)
    geometry = _resolve(model)
    assert geometry.racket_body_id == mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, "r1d_racket"
    )
    assert geometry.racket_center_site_id == mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_SITE, "racket_center"
    )
    assert geometry.racket_face_geom_id == mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "racket_face"
    )
    assert np.isfinite(model.geom_rbound[geometry.racket_face_geom_id])


def test_missing_named_object_rejected() -> None:
    """名称缺失沿用既有 ``ValueError``（不静默返回 -1）。"""
    with pytest.raises(ValueError, match="拍面 geom"):
        _resolve_geometry(
            _compile(_BASE_XML),
            racket_center_site="racket_center",
            racket_face_geom="no_such_face",
            racket_body="r1d_racket",
            ball_geom="ball",
            ball_joint="ball_freejoint",
        )
