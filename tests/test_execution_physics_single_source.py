"""R2-S01：执行层接触判据与弹性反弹必须是单一实现。

覆盖：
1. ``src.sim.replay.compute_rebound_velocity`` 与
   ``src.ilqt.components.execution_physics.compute_rebound_velocity`` 是
   同一函数对象（旧入口同对象别名）；
2. R1D 命中判据要求 ``contact.dist <= 0``，正距离 margin 不得当物理命中；
3. 旧 RM65 geom 名判据不追加 dist 过滤，保持 V11 语义；
4. 拍面速度标量按 R1D/RM65 两条原语义分派。
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.ilqt.components.execution_physics import (
    compute_rebound_velocity,
    contact_face_speed,
    is_ball_racket_contact,
)
from src.sim.replay import compute_rebound_velocity as replay_rebound


class _Contact:
    def __init__(self, *, geom1: int, geom2: int, dist: float) -> None:
        self.geom1 = geom1
        self.geom2 = geom2
        self.dist = dist


class _SpeedEnv:
    def __init__(self, *, face_speed: float, ee_vel: np.ndarray) -> None:
        self._face_speed = face_speed
        self._ee_vel = ee_vel

    def get_racket_face_speed(self) -> float:
        return self._face_speed

    def get_ee_vel(self) -> np.ndarray:
        return self._ee_vel


def test_replay_rebound_is_same_function_object() -> None:
    """旧 replay 入口必须是 canonical 函数对象别名，不是复制公式。"""
    assert replay_rebound is compute_rebound_velocity
    v = compute_rebound_velocity(
        np.array([0.0, -5.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
    )
    expected = np.array([0.0, -5.0, 0.0]) - 1.8 * (-6.0) * np.array(
        [0.0, 1.0, 0.0]
    )
    np.testing.assert_allclose(v, expected)


def test_r1d_contact_requires_nonpositive_distance() -> None:
    """R1D 正距离 margin 不是物理命中；dist=0 与负距离才是。"""
    model = SimpleNamespace()
    positive = _Contact(geom1=3, geom2=7, dist=0.005)
    zero = _Contact(geom1=7, geom2=3, dist=0.0)
    negative = _Contact(geom1=3, geom2=7, dist=-0.002)
    assert (
        is_ball_racket_contact(
            positive,
            ball_geom_id=3,
            racket_geom_ids=(7, 8),
            model=model,
        )
        is False
    )
    for contact in (zero, negative):
        assert (
            is_ball_racket_contact(
                contact,
                ball_geom_id=3,
                racket_geom_ids=(7, 8),
                model=model,
            )
            is True
        )


def test_rm65_name_contact_keeps_legacy_semantics() -> None:
    """旧 RM65 名称判据不追加 dist 过滤（V11 逐字语义）。"""
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body name="ball">
              <geom name="ball" size="0.02"/>
            </body>
            <body name="racket">
              <geom name="racket_face" size="0.1"/>
            </body>
          </worldbody>
        </mujoco>
        """
    )
    ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    racket_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "racket")
    assert int(model.ngeom) == 2, "R4-05：接触名测试必须使用真实 geom，不得空转"
    g1 = int(model.body_geomadr[ball_id])
    g2 = int(model.body_geomadr[racket_id])
    contact = _Contact(geom1=g1, geom2=g2, dist=0.01)
    assert is_ball_racket_contact(
        contact, ball_geom_id=None, racket_geom_ids=None, model=model
    )


def test_rm65_name_contact_is_case_sensitive_and_rejects_expanded_tokens() -> None:
    """R3-S01：非法大小写/paddle/blade 不得被旧 RM65 名称判据误判。"""
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        """
        <mujoco>
          <worldbody>
            <body name="b1"><geom name="Ball_Object" size="0.02"/></body>
            <body name="b2"><geom name="PADDLE_BLADE" size="0.1"/></body>
          </worldbody>
        </mujoco>
        """
    )
    contact = _Contact(geom1=0, geom2=1, dist=0.0)
    assert not is_ball_racket_contact(
        contact, ball_geom_id=None, racket_geom_ids=None, model=model
    )


def test_contact_face_speed_paths_match_original_semantics() -> None:
    """R1D 用拍面中心线速度；RM65 用末端线速度模。"""
    env = _SpeedEnv(face_speed=1.25, ee_vel=np.array([3.0, 4.0, 0.0]))
    r1d = SimpleNamespace(ball_geom_id=1, racket_geom_ids=(2,))
    rm65 = SimpleNamespace(ball_geom_id=None, racket_geom_ids=None)
    assert contact_face_speed(env, r1d) == 1.25  # type: ignore[arg-type]
    assert contact_face_speed(env, rm65) == 5.0  # type: ignore[arg-type]


# ── S4：无计划相位（k_hit=None）的碰撞通道与终段豁免传递 ──────────────


def test_collision_gate_none_keeps_first_real_contact_channel() -> None:
    """k_hit=None 表示无已接受击球窗口：不得屏蔽首次真实球—拍接触。"""
    from src.ilqt.components.execution_physics import collision_gate_enabled

    # 未命中：无窗口时仍保留碰撞通道（第一次真实接触必须能被观察）。
    assert (
        collision_gate_enabled(
            ball_was_hit=False,
            always_collision=False,
            k_hit=None,
            distance=10.0,
        )
        is True
    )
    # 已命中后与旧语义一致：不再重复启用碰撞。
    assert (
        collision_gate_enabled(
            ball_was_hit=True,
            always_collision=False,
            k_hit=None,
            distance=0.0,
        )
        is False
    )
    # 旧整数语义逐位保留（不得因新增 None 分支改变既有门槛）。
    assert (
        collision_gate_enabled(
            ball_was_hit=False,
            always_collision=False,
            k_hit=99,
            distance=10.0,
        )
        is False
    )
    assert (
        collision_gate_enabled(
            ball_was_hit=False,
            always_collision=False,
            k_hit=0,
            distance=10.0,
        )
        is True
    )


def test_no_plan_never_uses_terminal_exemption() -> None:
    """k_hit=None 时不得触发终段速度豁免；整数旧结果保持不变。"""
    from src.ilqt.robot_limits import RobotLimits, strict_braking_check

    nq = 2
    limits = RobotLimits(
        q_lower=np.full(nq, -3.0),
        q_upper=np.full(nq, 3.0),
        qdot_max=np.full(nq, 1.0),
        qddot_max=np.full(nq, 100.0),
        u_min=np.full(nq, -50.0),
        u_max=np.full(nq, 50.0),
        terminal_exempt_steps=20,
    )
    x_prev = np.zeros(2 * nq)
    # 下一步新进入超速：严格检查应拒绝。
    x_next = np.concatenate([np.zeros(nq), np.full(nq, 2.0)])
    u_try = np.zeros(nq)
    ok, reason = strict_braking_check(
        x_prev, x_next, u_try, limits, 0.005, k_hit_remaining=None
    )
    assert ok is False and "qdot" in reason
    # 终段内的旧整数语义仍触发豁免（不改旧行为）。
    ok_exempt, _ = strict_braking_check(
        x_prev, x_next, u_try, limits, 0.005, k_hit_remaining=0
    )
    assert ok_exempt is True
    # 终段外的旧整数语义照旧拒绝。
    ok_normal, _ = strict_braking_check(
        x_prev, x_next, u_try, limits, 0.005, k_hit_remaining=99
    )
    assert ok_normal is False
