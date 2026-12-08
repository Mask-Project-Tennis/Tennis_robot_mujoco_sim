"""R2-07 / R2-09 / R2-03：SimComponent 组件侧 timed 证据回归测试。

覆盖 review.md 第 2 轮与 reports/R2-spec.md、reports/R2-standards.md 的
组件侧根因（不替代 runner/recovery/execution 侧修复）：

* R2-07 绝对物理步：timed 相位契约开启后，接触事件/命中步必须使用发球后
  绝对物理步；WAIT 的 unplanned 步只增物理计数、不增逻辑计数。真实
  SimComponent 连续 WAIT 3 步后执行 ACTIVE，接触事件步应为 ``[0, 1, 2, 3]``
  （旧缺陷为 ``[0, 1, 2, 0]``）。
* R2-07 半帧证据：``env.step_full`` 返回成功后物理推进事实立即固化，随后
  ``_record_step_histories``/诊断抛错不得丢失已推进物理步；不补成功 U、
  不保留半截伪造 history，并暴露稳定只读事实供 runner 记录。
* R2-09 完成计数边界：``execute``/``execute_unplanned`` 完整返回的计数在
  返回边界前固定；hooks 抛错不得丢失（runner/recovery 据此在 hook 前读取
  并写入 metrics）。
* R2-07 observer recovery：组件提供幂等、只向前推进
  ``first_plan_flight → execution → recovery`` 的入口，不回退。
* R2-03 组件侧：``prepare_execution_step`` 的 prepared 事实（k_hit/step）
  必须与滤波、执行同源；ACTIVE 保留真实窗口，其他相位为 None；无计划时
  诊断中性（不读旧 ``_initial_tube`` 方向）。
* 旧路径（未启用 timed 相位契约）行为保持：逻辑步/命中步/诊断来源不变。

测试使用不推进真实 MuJoCo 的最小 fake 执行环境（``step_full`` 真实推进
fake 状态并把控制写入臂状态），不 mock 物理步本身。
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.ilqt.components.sim_component import SimComponent
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.mpc_controller import MPCStepResult
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.tube_types import HittingTube, TubeConfig
from tests.helpers.ball_perception import FixedBallPerception
from tests.test_active_dof_addressing import (
    _ACTIVE_DOF_INDICES,
    _NQ,
    _NU,
    _FakeR1DExecutionEnv,
)

_BALL_GEOM_ID = 1
_RACKET_GEOM_IDS = (2,)


# ── fake 执行环境扩展（真实 step_full 推进 false 状态，不 mock 物理）────


class _ContactEnv(_FakeR1DExecutionEnv):
    """带球—拍接触缓存与 geom 名的 fake 执行环境。

    ``dist > 0`` 的 pair-margin 接触只产生 ``ContactEvent``（真实物理接触
    为 False），不会触发 legacy 命中，因此每步都能采集到事件，便于断言
    事件步号——与被测的“绝对物理步”缺陷正交。
    """

    def __init__(self, *, dist: float = 0.01) -> None:
        super().__init__()
        self.data.ncon = 1
        self.data.contact = [
            SimpleNamespace(
                geom1=_BALL_GEOM_ID, geom2=_RACKET_GEOM_IDS[0], dist=float(dist),
            )
        ]
        self.collision_calls: list[bool] = []
        self.model = SimpleNamespace(
            nv=13, geom=self._geom_name,
        )
        self._ball_vel = np.zeros(3, dtype=np.float64)

    @staticmethod
    def _geom_name(geom_id: int) -> SimpleNamespace:
        names = {0: "floor", _BALL_GEOM_ID: "ball", _RACKET_GEOM_IDS[0]: "racket_face"}
        return SimpleNamespace(name=names[int(geom_id)])

    def get_arm_state(self) -> np.ndarray:
        return self._state.copy()

    def get_ball_vel(self) -> np.ndarray:
        return self._ball_vel.copy()

    def set_ball_vel(self, ball_vel: np.ndarray) -> None:
        self._ball_vel = np.asarray(ball_vel, dtype=np.float64).copy()

    def set_arm_collision(self, enabled: bool) -> None:
        self.collision_calls.append(bool(enabled))
        self.collision = bool(enabled)


class _PhaseObserver:
    """最小相位观察器：只实现组件读取的 ``phase``/``begin_phase``。

    与真实 ``ContactObservation.begin_phase`` 语义一致：允许同相重复与
    向前推进，禁止回退；本替身额外记录调用序列供断言。
    """

    _ORDER = ("first_plan_flight", "execution", "post_hit", "recovery")

    def __init__(self, phase: str | None = None) -> None:
        self.phase = phase
        self.calls: list[str] = []

    @property
    def stop_reason(self) -> str | None:
        return None

    def begin_phase(self, phase: str) -> None:
        current = -1 if self.phase in (None, "initial") else self._ORDER.index(self.phase)
        target = self._ORDER.index(phase)
        if target < current:
            raise ValueError(f"观测相位不允许回退：{self.phase!r} → {phase!r}")
        self.phase = phase
        self.calls.append(phase)


def _default_target() -> ExecutionTarget:
    """构造本步 accepted plan 的执行目标（数值与旧假 MPC 事实逐字一致）。"""
    return ExecutionTarget(
        k_hit=50,
        p_hit=np.array([0.30, 0.0, 1.00], dtype=np.float64),
        n_des=np.array([0.0, -1.0, 0.0], dtype=np.float64),
    )


def _component(
    env: Any,
    *,
    always_collision: bool = False,
    initial_hitting_tube: HittingTube | None = None,
) -> SimComponent:
    """构造被测组件（R1D fake 布局，执行目标由 ``_default_target`` 提供）。"""
    return SimComponent(
        env=env,
        robot_limits=SimpleNamespace(
            qdot_max=np.full(_NU, 10.0, dtype=np.float64),
        ),
        init_q=np.zeros(_NQ, dtype=np.float64),
        is_position_mode=False,
        hard_x_body_ids=[],
        initial_hitting_tube=initial_hitting_tube,
        tube_cfg=TubeConfig(),
        dt=env.dt,
        always_collision=always_collision,
        ball_geom_id=_BALL_GEOM_ID,
        racket_geom_ids=_RACKET_GEOM_IDS,
        active_dof_indices=_ACTIVE_DOF_INDICES,
    )


def _u(value: float = 0.0) -> np.ndarray:
    return np.full(_NU, value, dtype=np.float64)


def _hitting_tube() -> HittingTube:
    """单候选击球窗口（法向 -Y，便于断言 normal_align 读到方向）。"""
    return HittingTube(
        k_candidates=np.array([0], dtype=np.int64),
        p_racket_des=np.array([[0.30, 0.0, 1.00]], dtype=np.float64),
        v_racket_des=np.zeros((1, 3), dtype=np.float64),
        n_racket_des=np.array([[0.0, -1.0, 0.0]], dtype=np.float64),
        p_ball=np.array([[0.30, 0.0, 1.00]], dtype=np.float64),
        v_ball=np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        weights=np.array([1.0], dtype=np.float64),
        best_k=0,
    )


# ── R2-07：WAIT 3 步后 ACTIVE 的接触事件使用绝对物理步 ────────────────


def test_contact_event_steps_use_absolute_physical_step_after_wait() -> None:
    """WAIT×3 后 ACTIVE：接触事件步必须是 [0, 1, 2, 3]（非 [0,1,2,0]）。"""
    env = _ContactEnv()
    sim = _component(env, always_collision=True)
    sim.enable_timed_phase_contract()

    for expected in range(3):
        sim.prepare_execution_step(None, phase="waiting", physical_step=expected)
        sim.execute_unplanned(
            _u(0.1), control_source="startup_hold", physical_step=expected,
        )
        assert sim.physical_step == expected + 1
        assert sim.logical_step == 0, "WAIT 的 unplanned 步不得增加逻辑计数"

    sim.prepare_execution_step(_default_target(), phase="active", physical_step=3)
    sim.execute(_u(0.2))

    assert sim.physical_step == 4
    assert sim.logical_step == 1
    assert [event.step for event in sim.contact_events] == [0, 1, 2, 3]
    assert sim.physical_hit_step == -1, "正距离 pair-margin 事件不得伪造物理命中"


def test_timed_planned_hit_step_uses_physical_index() -> None:
    """timed 契约下真实命中步记录物理步号（legacy/物理口径同源）。"""
    env = _ContactEnv(dist=0.01)
    sim = _component(env, always_collision=True)
    sim.enable_timed_phase_contract()

    for expected in range(2):
        sim.prepare_execution_step(None, phase="waiting", physical_step=expected)
        sim.execute_unplanned(
            _u(0.1), control_source="startup_hold", physical_step=expected,
        )
    assert sim.physical_hit is False, "正距离 pair-margin 事件不得判为物理命中"

    # 第 3 个物理步（index 2）才出现真实接触：命中步必须是物理步 2，
    # 而不是逻辑步 0（WAIT 步不增逻辑计数）。
    env.data.contact[0].dist = 0.0
    sim.prepare_execution_step(_default_target(), phase="active", physical_step=2)
    sim.execute(_u(0.2))
    assert sim.physical_hit is True
    assert sim.physical_hit_step == 2 == sim.hit_step
    assert sim.physical_step == 3
    assert sim.logical_step == 1


# ── R2-07：半帧证据（物理推进后记录抛错不得丢失已推进事实）────────────


def test_physical_advance_survives_post_step_record_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """step_full 成功、记录抛错：物理计数前进、控制可查、完成计数不虚增。"""
    env = _ContactEnv()
    sim = _component(env, always_collision=True)

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("history_after_physics")

    monkeypatch.setattr(sim, "_record_step_histories", _raise)
    sim.prepare_execution_step(_default_target())
    with pytest.raises(RuntimeError, match="history_after_physics"):
        sim.execute(_u(0.3))

    assert sim.physical_step == 1, "已推进物理步不得因记录故障回退为 0"
    assert sim.logical_step == 1
    assert sim.completed_execute_count == 0, "异常调用不是完整返回，不得虚增计数"
    assert sim.execute_attempts == 1, "尝试次数必须如实记录"
    error = sim.record_error
    assert error is not None
    assert error["error_type"] == "RuntimeError"
    assert error["error_message"] == "history_after_physics"
    assert error["physical_step_index"] == 0
    assert error["physical_step_count"] == 1
    # 不补成功 U、不伪造球 history（六类核心 history 全部回滚到本步之前）
    for name in (
        "X_history",
        "U_history",
        "ball_pos_history",
        "ball_vel_history",
        "tcp_speed_history",
        "tau_history",
    ):
        assert len(getattr(sim, name)) == 0, f"{name} 不得留下半帧记录"
    facts = sim.last_executed_facts
    assert facts is not None
    assert np.array_equal(facts["control"], _u(0.3))
    assert facts["physical_step_index"] == 0
    assert facts["history_committed"] is False
    # 旧 get_metrics 键集保持不变（新增能力走只读属性，不污染产物键集）
    metrics = sim.get_metrics()
    assert "X_history" in metrics and "contact_events" in metrics
    assert "record_error" not in metrics


def test_partial_history_rows_are_rolled_back_on_record_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """记录中途抛错：六类 history 保持同帧对齐（回滚半截行）。"""
    env = _ContactEnv()
    sim = _component(env, always_collision=True)

    def _partial_then_raise(self: SimComponent, *args: Any, **kwargs: Any) -> None:
        self.X_history.append(np.zeros(2 * _NQ, dtype=np.float64))
        self.U_history.append(np.zeros(_NU, dtype=np.float64))
        raise RuntimeError("record_partial_failure")

    monkeypatch.setattr(
        SimComponent, "_record_step_histories", _partial_then_raise,
    )
    sim.prepare_execution_step(_default_target())
    with pytest.raises(RuntimeError, match="record_partial_failure"):
        sim.execute(_u(0.1))

    assert sim.physical_step == 1
    lengths = {
        len(sim.X_history),
        len(sim.U_history),
        len(sim.ball_pos_history),
        len(sim.ball_vel_history),
        len(sim.tcp_speed_history),
        len(sim.tau_history),
    }
    assert lengths == {0}, "六类 history 必须同帧回滚，不得留下不可对齐的半帧"
    assert sim.record_error is not None
    assert sim.record_error["history_truncated"] is True


# ── R2-09：完整 execute 返回计数在返回边界固定 ─────────────────────────


def test_completed_execute_count_fixed_at_return_boundary() -> None:
    """每次 execute/execute_unplanned 完整返回即 +1，可先于 hooks 读取。"""
    env = _ContactEnv()
    sim = _component(env, always_collision=True)
    sim.enable_timed_phase_contract()

    assert sim.completed_execute_count == 0
    sim.prepare_execution_step(None, phase="waiting", physical_step=0)
    sim.execute_unplanned(_u(0.1), control_source="startup_hold", physical_step=0)
    assert sim.completed_execute_count == 1
    assert sim.execute_attempts == 1
    # 模拟 recovery/runner：execute 返回后、hooks 之前读同一事实并固化
    ccount = sim.completed_execute_count
    facts = sim.last_executed_facts
    assert ccount == 1 and facts is not None and facts["history_committed"] is True

    sim.prepare_execution_step(_default_target(), phase="active", physical_step=1)
    sim.execute(_u(0.2))
    assert sim.completed_execute_count == 2
    assert sim.execute_attempts == 2
    assert sim.completed_execute_calls == sim.completed_execute_count


def test_completed_execute_count_survives_unplanned_record_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """无计划步记录故障也保留物理推进事实，但不计入 execute 完成次数。

    B2/S6：首飞专属 ``advance_ball`` 已退休，半帧语义迁到唯一无计划入口
    ``execute_unplanned``：``step_full`` 成功后记录抛错不得丢失物理推进，
    也不得补成功 U/history 或虚增完成计数；``record_error["source"]`` 如实
    记为 ``"unplanned"``（旧 ``"advance_ball"`` 来源随退休删除）。
    """
    env = _ContactEnv()
    sim = _component(env, always_collision=True)

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("unplanned_history_failure")

    monkeypatch.setattr(sim, "_record_step_histories", _raise)
    q_hold = env.get_arm_state()[: _NQ].copy()
    hold_u = sim.wait_hold_control(env.get_arm_state(), q_hold=q_hold)
    with pytest.raises(RuntimeError, match="unplanned_history_failure"):
        sim.execute_unplanned(
            hold_u, control_source="startup_hold", physical_step=0,
        )
    assert sim.physical_step == 1, "已推进物理步不得因记录故障回退为 0"
    assert sim.logical_step == 0, "无计划步不推进主循环逻辑步"
    assert sim.completed_execute_count == 0, "异常调用不是完整返回，不得虚增计数"
    assert sim.execute_attempts == 1
    error = sim.record_error
    assert error is not None
    assert error["error_type"] == "RuntimeError"
    assert error["error_message"] == "unplanned_history_failure"
    assert error["source"] == "unplanned"
    assert error["physical_step_index"] == 0
    assert error["physical_step_count"] == 1
    # 不补成功 U、不伪造球 history（六类核心 history 全部回滚到本步之前）
    for name in (
        "X_history",
        "U_history",
        "ball_pos_history",
        "ball_vel_history",
        "tcp_speed_history",
        "tau_history",
    ):
        assert len(getattr(sim, name)) == 0, f"{name} 不得留下半帧记录"
    facts = sim.last_executed_facts
    assert facts is not None
    assert np.array_equal(facts["control"], hold_u)
    assert facts["physical_step_index"] == 0
    assert facts["physical_step_count"] == 1
    assert facts["control_source"] == "startup_hold"
    assert facts["execution_kind"] == "unplanned"
    assert facts["history_committed"] is False


# ── R2-07：observer 相位推进到 recovery（幂等、不回退）────────────────


def test_begin_recovery_phase_stages_through_execution_and_is_idempotent() -> None:
    """首飞行前进入恢复：先 execution 再 recovery；重复调用幂等。"""
    env = _ContactEnv()
    observer = _PhaseObserver()
    env.contact_observer = observer
    sim = _component(env)

    assert sim.begin_recovery_phase() is True
    assert observer.calls == ["execution", "recovery"]
    assert observer.phase == "recovery"
    assert sim.begin_recovery_phase() is False
    assert observer.calls == ["execution", "recovery"]


def test_begin_recovery_phase_from_first_plan_flight() -> None:
    """首次规划飞行中制动观察：必须经过 execution 再到 recovery。"""
    env = _ContactEnv()
    observer = _PhaseObserver("first_plan_flight")
    env.contact_observer = observer
    sim = _component(env)

    assert sim.begin_recovery_phase() is True
    assert observer.calls == ["execution", "recovery"]
    assert observer.phase == "recovery"


def test_begin_recovery_phase_from_post_hit_does_not_regress() -> None:
    """击打后保持相位进入恢复只允许向前推进，不得回到 execution。"""
    env = _ContactEnv()
    observer = _PhaseObserver("post_hit")
    env.contact_observer = observer
    sim = _component(env)

    assert sim.begin_recovery_phase() is True
    assert observer.calls == ["recovery"]
    # 已处于 recovery 后普通执行不得把相位回退到 execution
    sim.prepare_execution_step(_default_target(), phase="active", physical_step=0)
    sim.execute(_u(0.1))
    assert observer.phase == "recovery"


def test_begin_recovery_phase_without_observer_is_noop() -> None:
    """旧执行环境无 contact_observer 时安全 no-op（不新增必须接口）。"""
    env = _ContactEnv()
    sim = _component(env)
    assert sim.begin_recovery_phase() is False


# ── R2-03：prepared 相位事实与滤波/执行同源 ────────────────────────────


def test_prepared_active_phase_keeps_real_hitting_window() -> None:
    """ACTIVE prepared：预测事实与执行同源，使用真实 k_hit 窗口。"""
    env = _ContactEnv()
    sim = _component(env)
    sim.enable_timed_phase_contract()
    sim.prepare_execution_step(_default_target(), phase="active", physical_step=0)

    facts = sim.prediction_facts()  # 安全滤波在 prepare 之后、execute 之前读取
    assert facts.k_hit == 50
    assert facts.step == 0

    sim.execute(_u(0.1))
    # k_hit=50 > 近窗阈值：碰撞门控关闭后再统一恢复（执行事实同源）
    assert env.collision_calls == [False, True]


def test_prepared_non_active_phase_is_neutral_and_same_source() -> None:
    """非 ACTIVE prepared：窗口/目标诊断中性，执行与滤波看到同一 None。"""
    env = _ContactEnv()
    sim = _component(env)
    sim.enable_timed_phase_contract()
    sim.prepare_execution_step(None, phase="recovery", physical_step=0)

    facts = sim.prediction_facts()
    assert facts.k_hit is None
    assert facts.step == 0

    sim.execute(_u(0.1))
    # k_hit=None 时碰撞通道保持开启（真实首次接触可观测）
    assert env.collision_calls == [True, True]
    # 无当前计划：目标误差/法向对齐为中性 NaN，不借旧控制器事实伪造 0 误差
    assert np.isnan(sim.pos_error_history[-1])
    assert np.isnan(sim.normal_align_history[-1])


def test_execute_requires_prepared_phase_under_timed_contract() -> None:
    """timed 契约下未 prepare 直接 execute 必须显式拒绝（禁止隐式旧窗口）。"""
    env = _ContactEnv()
    sim = _component(env)
    sim.enable_timed_phase_contract()
    with pytest.raises(RuntimeError, match="prepare_execution_step"):
        sim.execute(_u(0.1))


def test_unplanned_step_does_not_read_stale_initial_tube_direction() -> None:
    """无计划步不读旧 ``_initial_tube`` 方向做诊断（中性 NaN）。"""
    env = _ContactEnv()
    sim = _component(env, initial_hitting_tube=_hitting_tube())
    sim.execute_unplanned(_u(0.1), control_source="startup_hold", physical_step=0)
    assert np.isnan(sim.normal_align_history[-1])
    assert np.isnan(sim.pos_error_history[-1])


def test_legacy_planned_step_still_reads_initial_tube_direction() -> None:
    """旧路径（未启用 timed 契约）已接受计划仍用初始窗口方向诊断。"""
    env = _ContactEnv()
    sim = _component(env, initial_hitting_tube=_hitting_tube())
    sim.prepare_execution_step(_default_target())
    sim.execute(_u(0.1))
    assert sim.normal_align_history[-1] == pytest.approx(1.0)
    assert sim.pos_error_history[-1] == pytest.approx(
        float(np.linalg.norm(np.zeros(3) - np.array([0.30, 0.0, 1.00])))
    )


# ── 旧路径逐位回归：接触步/步号仍来自逻辑执行路径 ─────────────────────


def test_legacy_contact_steps_remain_logical_and_unchanged() -> None:
    """未启用 timed 契约：两条 execute 的接触事件步为 [0, 1]（逻辑步）。"""
    env = _ContactEnv()
    sim = _component(env, always_collision=True)

    sim.prepare_execution_step(_default_target())
    sim.execute(_u(0.1))
    sim.prepare_execution_step(_default_target())
    sim.execute(_u(0.2))
    assert [event.step for event in sim.contact_events] == [0, 1]
    assert sim.physical_step == sim.logical_step == 2
    assert sim.completed_execute_count == 2
    assert sim.record_error is None


# ── S2：prepared 目标共享只读存储；旧准备不得授权下一次 execute ─────────


def test_prepared_target_is_shared_without_controller() -> None:
    """S2：执行端只保存 prepared 目标引用，不持有/反查任何控制器对象。

    断言链路：prepare 后同一对象引用（不复制 ndarray 数据）→ 预测事实与
    目标同源 → execute 前后目标数值不变；并验证构造签名/实例上不再有
    MPC 参数、旧 ``bind_controller`` / ``prepare_execution_phase`` 入口。
    """
    env = _ContactEnv()
    sim = _component(env)
    target = ExecutionTarget(
        k_hit=50,
        p_hit=np.array([0.30, 0.0, 1.00], dtype=np.float64),
        n_des=np.array([0.0, -1.0, 0.0], dtype=np.float64),
    )

    init_params = inspect.signature(SimComponent.__init__).parameters
    assert "mpc" not in init_params, "SimComponent 构造不得再接收 MPC 参数"
    assert not hasattr(sim, "_mpc"), "Sim 实例不得持有 MPC 对象"
    assert not hasattr(SimComponent, "bind_controller"), "旧 bind_controller 必须删除"
    assert not hasattr(
        SimComponent, "prepare_execution_phase"
    ), "旧 prepare_execution_phase 必须删除"

    sim.prepare_execution_step(target)
    facts = sim.prediction_facts()
    assert facts.k_hit == target.k_hit
    assert facts.step == sim.physical_step, "未显式给步号时沿用执行端权威物理步"
    # 只读引用而非数组复制：同一对象、同一底层存储。
    assert sim._prepared_target is target
    assert np.shares_memory(sim._prepared_target.p_hit, target.p_hit)
    assert np.shares_memory(sim._prepared_target.n_des, target.n_des)

    sim.execute(_u(0.1))
    # execute 只读消费：目标对象仍是同一个引用，数值逐位不变。
    assert sim._prepared_target is target
    assert sim.prediction_facts().k_hit == target.k_hit
    np.testing.assert_array_equal(target.p_hit, [0.30, 0.0, 1.00])
    np.testing.assert_array_equal(target.n_des, [0.0, -1.0, 0.0])
    assert sim.completed_execute_count == 1


def test_stale_preparation_cannot_authorize_next_execute() -> None:
    """S2：一份准备只能消费一次；旧准备不得静默授权下一步 execute。"""
    env = _ContactEnv()
    sim = _component(env)

    sim.prepare_execution_step(_default_target())
    sim.execute(_u(0.1))
    assert sim.completed_execute_count == 1

    with pytest.raises(RuntimeError, match="prepare_execution_step"):
        sim.execute(_u(0.2))
    assert sim.completed_execute_count == 1, "被拒绝的 execute 不得虚增完成计数"
    assert sim.logical_step == 1, "被拒绝的 execute 不得推进逻辑步"

    # 重新 prepare 后可执行下一步，目标语义不变。
    sim.prepare_execution_step(_default_target())
    sim.execute(_u(0.2))
    assert sim.completed_execute_count == 2
    assert sim.logical_step == 2
    assert sim.record_error is None


# ── R1-01：权威物理步必须与 prepared 步相等（旧准备不得授权执行）────────


def test_authoritative_physical_step_advance_rejects_stale_preparation() -> None:
    """R1-01：prepare 后无计划步推进权威物理步，execute 必须拒绝过期准备。

    B2/S6：首飞专属 ``advance_ball`` 已退休；同样的“物理步前进使准备过期”
    语义由唯一无计划入口 ``wait_hold_control`` + ``execute_unplanned`` 承担
    （Runner WAIT/启动保持路径使用同一调用面）。
    """
    env = _ContactEnv()
    sim = _component(env)
    sim.enable_timed_phase_contract()

    sim.prepare_execution_step(_default_target(), phase="active", physical_step=0)
    facts_before = sim.prediction_facts()
    assert facts_before.k_hit == 50
    assert facts_before.step == 0

    # 无计划启动保持步（与 Runner 等待首计划同源）：权威物理步 0 → 1。
    q_hold = env.get_arm_state()[: _NQ].copy()
    hold_u = sim.wait_hold_control(env.get_arm_state(), q_hold=q_hold)
    sim.execute_unplanned(
        hold_u, control_source="startup_hold", physical_step=0,
    )
    assert sim.physical_step == 1, "无计划步必须真实推进一个物理步"

    before = (
        sim.physical_step,
        sim.logical_step,
        sim.completed_execute_count,
        len(sim.X_history),
        len(sim.U_history),
    )
    with pytest.raises(RuntimeError, match="prepare_execution_step") as excinfo:
        sim.execute(_u(0.1))
    message = str(excinfo.value)
    assert "过期" in message or "不一致" in message, (
        f"拒绝消息必须说明准备步已过期/与权威物理步不一致: {message}"
    )
    assert (
        sim.physical_step,
        sim.logical_step,
        sim.completed_execute_count,
        len(sim.X_history),
        len(sim.U_history),
    ) == before, "被拒绝的过期 execute 不得推进物理/逻辑/完成计数或写 history"
    assert sim.record_error is None
    # 被拒绝的 execute 不得改写已交付的预测事实：仍报告 prepared 的旧步号。
    # 无计划步按 R2-07 语义把 k_hit 视为 None（不把旧窗口伪装成本步目标），
    # 因此这里核对“旧步号仍保留、窗口不冒充”；重新 prepare 后窗口恢复。
    facts_after = sim.prediction_facts()
    assert facts_after.step == facts_before.step == 0
    assert facts_after.k_hit is None

    # 按当前权威物理步重新 prepare 后，execute 成功且计数/逻辑步正确。
    sim.prepare_execution_step(_default_target(), phase="active", physical_step=1)
    sim.execute(_u(0.1))
    assert sim.physical_step == 2
    assert sim.logical_step == 1
    # R2-09：完整返回的无计划步也计 1 次；planned execute 再 +1。
    assert sim.completed_execute_count == 2
    assert sim.record_error is None


def test_old_step_prepare_cannot_authorize_next_execute() -> None:
    """R1-01：成功后旧步号 prepare 仍被拒绝，按当前步准备才可执行。"""
    env = _ContactEnv()
    sim = _component(env)
    sim.enable_timed_phase_contract()

    sim.prepare_execution_step(_default_target(), phase="active", physical_step=0)
    sim.execute(_u(0.1))
    assert sim.physical_step == 1
    assert sim.logical_step == 1
    assert sim.completed_execute_count == 1
    assert sim.record_error is None

    # 显式旧步号仍允许 prepare（滤波可能需要旧窗口事实），但不得授权 execute。
    sim.prepare_execution_step(_default_target(), phase="active", physical_step=0)
    assert sim.prediction_facts().step == 0
    with pytest.raises(RuntimeError, match="prepare_execution_step"):
        sim.execute(_u(0.2))
    assert sim.physical_step == 1, "被拒绝的 execute 不得推进物理步"
    assert sim.logical_step == 1, "被拒绝的 execute 不得推进逻辑步"
    assert sim.completed_execute_count == 1, "被拒绝的 execute 不得虚增完成计数"
    assert sim.record_error is None

    # 按当前权威物理步 1 重新 prepare → execute 成功。
    sim.prepare_execution_step(_default_target(), phase="active", physical_step=1)
    sim.execute(_u(0.2))
    assert sim.physical_step == 2
    assert sim.logical_step == 2
    assert sim.completed_execute_count == 2
    assert sim.record_error is None


def test_successful_execute_keeps_last_prepared_target_for_post_hit() -> None:
    """R1-01：成功后保留末次目标/步供 post_hit 查询，但旧步不授权下次执行。"""
    env = _ContactEnv()
    sim = _component(env)
    sim.enable_timed_phase_contract()
    target = _default_target()

    sim.prepare_execution_step(target, phase="active", physical_step=0)
    sim.execute(_u(0.1))
    # 执行后不清空末次 prepared 目标与步号（post_hit 的 prediction_facts 依据）。
    assert sim._prepared_target is target
    assert sim._prepared_physical_step == 0
    facts = sim.prediction_facts()
    assert facts.k_hit == target.k_hit
    assert facts.step == 0
    # 但权威物理步已前进，旧准备不得授权下一次 execute。
    with pytest.raises(RuntimeError, match="prepare_execution_step"):
        sim.execute(_u(0.2))
    assert sim.completed_execute_count == 1
    assert sim._prepared_target is target


# ── B2/S6：普通 Runner 执行路径的六类 history/相位证据 ───────────────────
# 原 tests/test_first_plan_flight_history.py 的 runner 集成用例依赖已退休的
# first_plan_flight 模式；其中与模式无关的有效断言（六类 history 与 metrics
# 同框、execute 首次推进观测相位且不重复声明）迁到普通 run 调用面。


class _ConstantMPC:
    """普通 run 的固定 MPC 替身：返回固定执行目标、永不 done。"""

    _done = False

    def __init__(self) -> None:
        self.step_calls = 0
        self._target = _default_target()

    def start(
        self, ball_pos: Any, ball_vel: Any, arm_state: Any, *,
        ball_estimate: object | None = None,
    ) -> None:
        """记录启动（首计划成功，无需改状态）。"""
        del ball_pos, ball_vel, arm_state, ball_estimate

    def step(
        self, ball_pos: Any, ball_vel: Any, arm_state: Any, *,
        physical_step: int | None = None,
        ball_estimate: object | None = None,
    ) -> MPCStepResult:
        """返回固定无计划推进控制与已接纳执行目标。"""
        self.step_calls += 1
        return MPCStepResult(
            u_cmd=_u(0.0), phase="far", k_hit=50,
            execution_target=self._target,
        )

    def execution_target_snapshot(self) -> ExecutionTarget:
        """返回首计划成功后已接纳的只读执行目标快照。"""
        return self._target

    def stop(self) -> None:
        """普通 run 收尾无额外清理。"""

    @property
    def done(self) -> bool:
        return self._done


class _AllowAllSafety:
    """总是放行的安全滤波替身（本用例只验证执行事实与相位推进）。"""

    def filter(
        self, u_cmd: np.ndarray, arm_state: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        return u_cmd, True


def test_runner_execution_merges_six_histories_and_advances_phase_once() -> None:
    """普通 run 执行 2 步：六类 history 同长并入 metrics，相位只推进一次。"""
    env = _ContactEnv()
    observer = _PhaseObserver()
    env.contact_observer = observer
    sim = _component(env)
    runner = EpisodeRunner(
        mpc=_ConstantMPC(),
        perception=FixedBallPerception(),
        safety=_AllowAllSafety(),
        executor=sim,
    )

    metrics = runner.run(max_steps=2, simulation_dt=env.dt)

    assert metrics["total_steps"] == 2
    assert metrics["stop_reason"] == "max_steps"
    assert sim.physical_step == 2
    # 六类 history 在组件侧完整同长；runner 指标沿用既有键集（ball_vel 不在
    # get_metrics 的旧键集内，不新增产物键），逐步 history 键长度与步数一致。
    for name in (
        "X_history",
        "U_history",
        "ball_pos_history",
        "ball_vel_history",
        "tcp_speed_history",
        "tau_history",
    ):
        assert len(getattr(sim, name)) == 2, name
    for name in (
        "X_history",
        "U_history",
        "ball_pos_history",
        "tcp_speed_history",
        "tau_history",
    ):
        assert len(metrics[name]) == 2, name
    # 首次 execute 把观测相位从 initial 推进到 execution；第二次不重复声明。
    assert observer.phase == "execution"
    assert observer.calls == ["execution"]


# ── S1：执行组件承接观察相位入口与只读事实 ─────────────────────────────
# 原 Runner/recovery/post_hit 各自寻找 ``contact_observer`` 的私有知识收拢到
# 执行组件；本节先钉住新窄入口的行为矩阵（相位顺序、回退错误传播、事实字典
# 的新鲜度/隔离性与只读无副作用）。


class _FactsObserver(_PhaseObserver):
    """带采样事实的观察器替身：属性读取计数，finalize 一律视为违约。

    ``sampling_complete`` / ``initial_forbidden_contact`` 用 property 实现，
    以便断言事实查询只读当下标量、不调用 ``finalize``/不缓存结果。
    """

    def __init__(
        self,
        *,
        sampling_complete: bool | None = True,
        initial_forbidden_contact: bool | None = None,
        phase: str | None = None,
    ) -> None:
        super().__init__(phase)
        self._sampling_complete = sampling_complete
        self._initial_forbidden_contact = initial_forbidden_contact
        self.reads: dict[str, int] = {
            "sampling_complete": 0,
            "initial_forbidden_contact": 0,
        }

    @property
    def sampling_complete(self) -> bool | None:
        """返回采样完整性事实读取计数后的当前值。"""
        self.reads["sampling_complete"] += 1
        return self._sampling_complete

    @property
    def initial_forbidden_contact(self) -> bool | None:
        """返回初始禁止接触事实读取计数后的当前值。"""
        self.reads["initial_forbidden_contact"] += 1
        return self._initial_forbidden_contact

    def finalize(self, *args: object, **kwargs: object) -> dict[str, object]:
        """拒绝被调用：事实查询不得触发 finalize。"""
        raise AssertionError("get_observation_facts 不得调用 finalize")


def test_execution_observation_entry_modes_keep_phase_order() -> None:
    """普通/timed 执行入口保持原相位推进顺序，且不吞真实回退错误。"""
    # 普通入口：仅从 None/initial/first_plan_flight 前进到 execution。
    for start in (None, "initial", "first_plan_flight"):
        env = _ContactEnv()
        observer = _PhaseObserver(start)
        env.contact_observer = observer
        sim = _component(env)

        sim.begin_execution_phase()

        assert observer.phase == "execution", start
        assert observer.calls == ["execution"], start

    # 普通入口：已处 execution/post_hit/recovery 时跳过，不声明也不回退。
    for start in ("execution", "post_hit", "recovery"):
        env = _ContactEnv()
        observer = _PhaseObserver(start)
        env.contact_observer = observer
        sim = _component(env)

        sim.begin_execution_phase()

        assert observer.phase == start, start
        assert observer.calls == [], start

    # timed 入口：保留原 first_plan_flight→execution 尝试顺序（同相也可再声明）。
    for start in (None, "first_plan_flight"):
        env = _ContactEnv()
        observer = _PhaseObserver(start)
        env.contact_observer = observer
        sim = _component(env)

        sim.begin_execution_phase(timed_serving=True)

        assert observer.phase == "execution", start
        assert observer.calls == ["first_plan_flight", "execution"], start

    # timed 入口：已处于 execution 之后时由 ValueError 跳过（不报错、不回退）。
    for start in ("execution", "post_hit", "recovery"):
        env = _ContactEnv()
        observer = _PhaseObserver(start)
        env.contact_observer = observer
        sim = _component(env)

        sim.begin_execution_phase(timed_serving=True)

        assert observer.phase == start, start
        assert observer.calls == [], start

    # 无观察器执行环境：两种入口都安全 no-op（不新增环境必需接口）。
    env = _ContactEnv()
    sim = _component(env)
    sim.begin_execution_phase()
    sim.begin_execution_phase(timed_serving=True)
    assert getattr(env, "contact_observer", None) is None


def test_post_hit_phase_rejects_backward_transition() -> None:
    """post_hit 入口同相重复合法，回退 ValueError 原样传播；无观察器 no-op。"""
    env = _ContactEnv()
    observer = _PhaseObserver("execution")
    env.contact_observer = observer
    sim = _component(env)

    sim.begin_post_hit_phase()
    assert observer.phase == "post_hit"
    assert observer.calls == ["post_hit"]
    # 同相重复声明合法（与 ContactObservation.begin_phase 语义一致）。
    sim.begin_post_hit_phase()
    assert observer.calls == ["post_hit", "post_hit"]

    # 已进入 recovery 后再声明 post_hit 是真实回退：错误必须原样传播。
    env_back = _ContactEnv()
    observer_back = _PhaseObserver("recovery")
    env_back.contact_observer = observer_back
    sim_back = _component(env_back)
    with pytest.raises(ValueError, match="不允许回退"):
        sim_back.begin_post_hit_phase()
    assert observer_back.phase == "recovery"
    assert observer_back.calls == []

    # 无观察器：安全 no-op。
    _component(_ContactEnv()).begin_post_hit_phase()


def test_observation_facts_are_fresh_and_detached() -> None:
    """事实查询只读当下标量：新字典、不缓存、未知省略、已知 False 保留。"""
    env = _ContactEnv()
    observer = _FactsObserver(
        sampling_complete=False,
        initial_forbidden_contact=False,
    )
    env.contact_observer = observer
    sim = _component(env)
    physical_before = sim.physical_step
    attempts_before = sim.execute_attempts

    first = sim.get_observation_facts()
    assert first == {
        "sampling_complete": False,
        "initial_forbidden_contact": False,
    }
    # 已知 False 必须保留（不能按布尔假值省略）。
    assert first["sampling_complete"] is False
    assert first["initial_forbidden_contact"] is False

    # 调用方可自由修改自己的副本，不得影响观察器或下一次查询。
    first["sampling_complete"] = True
    first["injected"] = True
    second = sim.get_observation_facts()
    assert first is not second
    assert second == {
        "sampling_complete": False,
        "initial_forbidden_contact": False,
    }
    assert observer._sampling_complete is False
    assert observer._initial_forbidden_contact is False

    # 后续查询读当下值：第一次结果不随内部变化（旧结果保持旧值）。
    observer._sampling_complete = True
    third = sim.get_observation_facts()
    assert third == {
        "sampling_complete": True,
        "initial_forbidden_contact": False,
    }
    assert first["sampling_complete"] is True  # 仅因调用方自己改过，仍与 second 隔离
    assert second["sampling_complete"] is False

    # 只读：不推进物理步、不进入 execute、不调用 finalize（finalize 会抛）。
    assert sim.physical_step == physical_before
    assert sim.execute_attempts == attempts_before
    assert observer.reads["sampling_complete"] == 3
    assert observer.reads["initial_forbidden_contact"] == 3

    # 未知单字段省略；无观察器返回空字典（不复用旧键集合）。
    env_unknown = _ContactEnv()
    observer_unknown = _FactsObserver(
        sampling_complete=None, initial_forbidden_contact=None,
    )
    env_unknown.contact_observer = observer_unknown
    assert _component(env_unknown).get_observation_facts() == {}

    env_absent = _ContactEnv()
    assert _component(env_absent).get_observation_facts() == {}
