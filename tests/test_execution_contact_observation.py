"""执行期禁止接触观测器单元/集成测试（B3/S6、contracts S2–S4、design §1/§5）。

本模块锁定 ``src/sim/contact_observation.py`` 与 ``ProfileSimEnv`` 接线后的
可观测契约，不涉及评分层：

1. 两阶段采样：``integrator_contacts``（复制本物理步积分器接触，时间
   ``t_before``）与 ``post_state_query``（复制步后 qpos 到私有 ``MjData`` +
   ``mj_forward``，时间 ``t_after``）各自产出事件，互不冒充；
2. 去重：同一物理步 × 同一保护对 × 同一阶段至多一条事件（多条接触取最小
   距离）；同一物理步无论多少对/阶段违例，``observed_forbidden_contact_steps``
   最多 +1；
3. 违例判定：``distance <= 0`` 计实际观测违例；``margin > 0`` 的正距离只作
   诊断事件，不计违例、不锁存停止原因；
4. 生命周期：``check_initial`` 只可一次、initial 违例记录 ``physical_step=None``
   事件；``begin_phase`` 只前进不回退；各相位事件携带对应 ``phase`` 字段；
   未设相位/未做 initial 检查时 ``sampling_complete=False`` 且原因明确；
5. 故障语义：采样异常（含 ``mj_forward`` 抛错、live data 未绑定）被锁存为
   ``observation_error``/``stop_reason="observation_error"``，绝不外抛；
6. 快照：``finalize`` 12 字段与 ``not_applicable`` 未知值一律 ``None``；
7. 无副作用：真实 R1D 执行环境开关观测器各跑 N 步，X/U/ball_pos/ball_vel/time
   逐位一致；且 ``on_step`` 采样发生在解析地面弹跳改写状态之前。

所有物理步均为极短序列（≤12 步），不跑长回合、不接硬件。
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import mujoco
import numpy as np
import pytest

from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.contact_observation import (
    APPLICABLE,
    NOT_APPLICABLE,
    OBSERVATION_VERSION,
    PHASES,
    STOP_OBSERVATION_ERROR,
    STOP_OBSERVED_FORBIDDEN_CONTACT,
    ContactObservation,
    ObservedContactEvent,
    build_contact_observer,
)
from src.sim.profile_sim_env import ProfileSimEnv
from src.sim.sim_config import load_sim_task_config
from src.sim.tennis_scene import TennisSceneBundle, build_tennis_scene
from src.utils.mujoco_loader import load_mujoco_model

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parent.parent

# 观察器快照的精确键集合（contracts S3）。
_SNAPSHOT_KEYS = {
    "version",
    "applicability",
    "sampling_complete",
    "executed_physical_steps",
    "observed_forbidden_contact_steps",
    "initial_forbidden_contact",
    "first_observed_forbidden_contact",
    "events",
    "safety_stop_count",
    "emergency_stop_count",
    "incomplete_reasons",
    "observation_error",
}

# 事件 dict 的精确键集合（contracts S3 event）。
_EVENT_KEYS = {
    "physical_step",
    "phase",
    "sampling_stage",
    "time_s",
    "geom_names",
    "min_distance_m",
}

# 最小碰撞探针模型：三个带 free joint 的球体，margin=0.1 让正距离接触也会
# 出现在 data.contact 中（用于区分“诊断”与“违例”）。球半径 0.05，因此
# 中心距 0.11 时 dist=0.01（正距离、在 margin 内）；“分离”位置取中心距
# ≥0.5（实测 margin=0.1 时不会生成接触），避免依赖 margin 边界语义。
_PROBE_XML = """<mujoco model="contact_probe">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast"/>
  <worldbody>
    <body name="probe_a" pos="0 0 0.5">
      <freejoint name="probe_a_joint"/>
      <geom name="probe_a" type="sphere" size="0.05"
            contype="1" conaffinity="1" margin="0.1"/>
    </body>
    <body name="probe_b" pos="0 0 0.5">
      <freejoint name="probe_b_joint"/>
      <geom name="probe_b" type="sphere" size="0.05"
            contype="1" conaffinity="1" margin="0.1"/>
    </body>
    <body name="probe_c" pos="0 0 0.5">
      <freejoint name="probe_c_joint"/>
      <geom name="probe_c" type="sphere" size="0.05"
            contype="1" conaffinity="1" margin="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

_PROBE_BODIES = ("probe_a", "probe_b", "probe_c")


# ---------------------------------------------------------------------------
# 最小碰撞探针模型夹具与位置/接触构造工具
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def probe_model(tmp_path_factory: pytest.TempPathFactory) -> mujoco.MjModel:
    """编译最小三球碰撞探针模型（module 级共享，只读）。"""
    path = tmp_path_factory.mktemp("contact_probe") / "probe.xml"
    path.write_text(_PROBE_XML, encoding="utf-8")
    model = load_mujoco_model(path)
    assert model.nq == len(_PROBE_BODIES) * 7
    return model


def _geom_ids(model: mujoco.MjModel) -> tuple[int, int, int]:
    """返回探针三球 (a, b, c) 的 geom id。"""
    return (
        int(model.geom("probe_a").id),
        int(model.geom("probe_b").id),
        int(model.geom("probe_c").id),
    )


def _probe_pairs(model: mujoco.MjModel) -> tuple[tuple[int, int], ...]:
    """保护对：a–b 与 a–c（用于同物理步多对去重）。"""
    ga, gb, gc = _geom_ids(model)
    return ((ga, gb), (ga, gc))


def _body_qpos_addr(model: mujoco.MjModel, body_name: str) -> int:
    """返回 body 的 free joint qpos 起始地址（7 项：xyz + wxyz）。"""
    body_id = int(model.body(body_name).id)
    joint_id = int(model.body_jntadr[body_id])
    return int(model.jnt_qposadr[joint_id])


def _qpos_with(
    model: mujoco.MjModel, positions: dict[str, tuple[float, float, float]]
) -> np.ndarray:
    """按 body 名给出的位置构造完整 qpos（四元数取单位 wxyz）。"""
    qpos = np.array(model.qpos0, dtype=np.float64, copy=True)
    for body_name, xyz in positions.items():
        addr = _body_qpos_addr(model, body_name)
        qpos[addr : addr + 3] = xyz
        qpos[addr + 3 : addr + 7] = (1.0, 0.0, 0.0, 0.0)
    return qpos


def _separated_qpos(model: mujoco.MjModel) -> np.ndarray:
    """三球彼此远离（无接触）的 qpos：a 在原点，b/c 相距 0.3。"""
    return _qpos_with(
        model,
        {
            "probe_a": (0.0, 0.0, 0.5),
            "probe_b": (0.5, 0.0, 0.5),
            "probe_c": (-0.5, 0.0, 0.5),
        },
    )


def _overlap_ab_qpos(model: mujoco.MjModel) -> np.ndarray:
    """仅 a–b 重叠（dist<=0）、c 远离的 qpos。"""
    return _qpos_with(
        model,
        {
            "probe_a": (0.0, 0.0, 0.5),
            "probe_b": (0.0, 0.0, 0.5),
            "probe_c": (0.6, 0.0, 0.5),
        },
    )


def _overlap_all_qpos(model: mujoco.MjModel) -> np.ndarray:
    """三球全部重叠（a–b、a–c 两对都违例）的 qpos。"""
    return _qpos_with(
        model,
        {
            "probe_a": (0.0, 0.0, 0.5),
            "probe_b": (0.0, 0.0, 0.5),
            "probe_c": (0.0, 0.0, 0.5),
        },
    )


def _within_margin_ab_qpos(model: mujoco.MjModel) -> np.ndarray:
    """a–b 间距 0.11（dist≈0.01>0，在 margin 内仅诊断）、c 远离的 qpos。"""
    return _qpos_with(
        model,
        {
            "probe_a": (0.0, 0.0, 0.5),
            "probe_b": (0.11, 0.0, 0.5),
            "probe_c": (-0.6, 0.0, 0.5),
        },
    )


def _make_live(model: mujoco.MjModel, forward_qpos: np.ndarray) -> mujoco.MjData:
    """构造 live MjData 并以给定 qpos 做一次 ``mj_forward``（冻结接触）。"""
    live = mujoco.MjData(model)
    live.qpos[:] = forward_qpos
    mujoco.mj_forward(model, live)
    return live


def _new_observer(
    model: mujoco.MjModel,
    *,
    bind_live: bool = True,
    live: mujoco.MjData | None = None,
    initial_qpos: np.ndarray | None = None,
) -> tuple[ContactObservation, mujoco.MjData]:
    """构造观测器（可选绑定 live data、可选做初始检查），返回 (obs, live)。"""
    obs = ContactObservation(model, _probe_pairs(model))
    live_data = live if live is not None else _make_live(model, _separated_qpos(model))
    if bind_live:
        obs.bind_live_data(live_data)
    if initial_qpos is not None:
        assert obs.check_initial(initial_qpos) is False
    return obs, live_data


def _events_dict(obs: ContactObservation) -> list[dict[str, object]]:
    """返回观测器全部事件 dict（contracts S3 同源快照形态）。"""
    return [event.to_dict() for event in obs.events]


# ---------------------------------------------------------------------------
# 1. 两阶段采样：integrator_contacts 与 post_state_query 各自事件
# ---------------------------------------------------------------------------


def test_two_stage_sampling_separates_integrator_and_post_state(
    probe_model: mujoco.MjModel,
) -> None:
    """积分器接触与本步结束位形接触分别记录，阶段/时间字段互不冒充。"""
    # live 位形：a–b 重叠并 forward 冻结 → 积分器接触含 dist<=0 的 a–b。
    live = _make_live(probe_model, _overlap_ab_qpos(probe_model))
    # 随后只写 qpos、不 forward：post_state_query 会看到三球分离位形。
    live.qpos[:] = _separated_qpos(probe_model)

    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_separated_qpos(probe_model)
    )
    obs.begin_phase("execution")
    obs.on_step(t_before=0.0, t_after=0.005)

    events = _events_dict(obs)
    assert len(events) == 1, events
    event = events[0]
    assert event["sampling_stage"] == "integrator_contacts"
    assert event["time_s"] == pytest.approx(0.0)
    assert event["phase"] == "execution"
    assert event["physical_step"] == 0
    assert tuple(event["geom_names"]) == ("probe_a", "probe_b")
    assert float(event["min_distance_m"]) <= 0.0
    # 两阶段并未被当成两个物理步：只有 1 个执行物理步。
    assert obs.executed_physical_steps == 1
    assert obs.observed_forbidden_contact_steps == 1
    assert obs.stop_reason == STOP_OBSERVED_FORBIDDEN_CONTACT
    assert obs.observation_error is None
    final = obs.finalize(safety_stop_count=1, emergency_stop_count=0)
    assert final["first_observed_forbidden_contact"] is not None
    assert final["first_observed_forbidden_contact"]["sampling_stage"] == (
        "integrator_contacts"
    )


def test_post_state_query_catches_contact_missed_by_integrator(
    probe_model: mujoco.MjModel,
) -> None:
    """步后位形新增接触（积分器阶段仅有正距离诊断）必须由第二阶段记录。"""
    # live forward 位形：a–b 间距 0.11 → 只有 dist>0 的 margin 接触。
    live = _make_live(probe_model, _within_margin_ab_qpos(probe_model))
    # 随后写重叠 qpos 不 forward：post_state_query 才看到真实违例。
    live.qpos[:] = _overlap_ab_qpos(probe_model)
    # R1-05：严格时间合同把本步时间映射到 live 时钟，故绑定初始时间=0.25、
    # 采样后 live 时间推进到 0.255，物理步编号仍为 0。
    live.time = 0.25

    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_within_margin_ab_qpos(probe_model)
    )
    obs.begin_phase("execution")
    live.time = 0.255
    obs.on_step(t_before=0.25, t_after=0.255)

    events = _events_dict(obs)
    # 两阶段各一条 a–b 事件：integrator 正距离诊断 + post 实际违例。
    assert len(events) == 2, events
    integrator_event, post_event = events
    assert integrator_event["sampling_stage"] == "integrator_contacts"
    assert integrator_event["time_s"] == pytest.approx(0.25)
    assert float(integrator_event["min_distance_m"]) > 0.0
    assert post_event["sampling_stage"] == "post_state_query"
    assert post_event["time_s"] == pytest.approx(0.255)
    assert float(post_event["min_distance_m"]) <= 0.0
    assert post_event["physical_step"] == 0
    # 正距离只诊断：违例来自 post 阶段。
    assert obs.observed_forbidden_contact_steps == 1
    assert obs.stop_reason == STOP_OBSERVED_FORBIDDEN_CONTACT
    final = obs.finalize(safety_stop_count=1, emergency_stop_count=0)
    assert final["first_observed_forbidden_contact"]["sampling_stage"] == (
        "post_state_query"
    )


# ---------------------------------------------------------------------------
# 2. 去重：同物理步同对同阶段至多一条、每步违例计数至多 +1
# ---------------------------------------------------------------------------


def test_same_step_same_pair_keeps_min_distance_and_counts_once(
    probe_model: mujoco.MjModel,
) -> None:
    """同阶段同一对的多条接触合并为一条事件并取最小距离。"""
    ga, gb, _gc = _geom_ids(probe_model)
    # 伪造 live data：积分器阶段同一对 a–b 出现两条穿透接触（-0.05/-0.09），
    # 步后 qpos 取分离位形（post 阶段无接触）。bind_live_data 只要求
    # qpos/contact/ncon 成员，故用最小替身即可精确构造该边界。
    class _Contact:
        def __init__(self, geom1: int, geom2: int, dist: float) -> None:
            self.geom1 = geom1
            self.geom2 = geom2
            self.dist = dist

    class _Live:
        def __init__(self) -> None:
            self.qpos = _separated_qpos(probe_model)
            self.contact = [_Contact(ga, gb, -0.05), _Contact(ga, gb, -0.09)]
            self.ncon = len(self.contact)

    obs = ContactObservation(probe_model, _probe_pairs(probe_model))
    obs.bind_live_data(_Live())
    obs.check_initial(_separated_qpos(probe_model))
    obs.begin_phase("execution")
    obs.on_step(t_before=0.0, t_after=0.005)

    events = _events_dict(obs)
    # 只有 a–b 一对（post 阶段分离无接触），同阶段两条接触合并 → 1 条事件。
    assert len(events) == 1, events
    integrator_event = events[0]
    assert integrator_event["sampling_stage"] == "integrator_contacts"
    assert tuple(integrator_event["geom_names"]) == ("probe_a", "probe_b")
    assert float(integrator_event["min_distance_m"]) == pytest.approx(-0.09)
    # 事件数量不是违例步数：该物理步只记 1 步。
    assert obs.observed_forbidden_contact_steps == 1
    assert obs.executed_physical_steps == 1


def test_multi_pair_same_step_counts_one_violating_step(
    probe_model: mujoco.MjModel,
) -> None:
    """同物理步多对违例仍只计 1 个违例步；第二步再 +1。"""
    live = _make_live(probe_model, _overlap_all_qpos(probe_model))
    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_separated_qpos(probe_model)
    )
    obs.begin_phase("execution")
    obs.on_step(t_before=0.0, t_after=0.005)

    # 两阶段 × 两对 = 4 条事件；违例步只 +1。
    events = _events_dict(obs)
    assert len(events) == 4, events
    stages = [event["sampling_stage"] for event in events]
    assert stages[:2] == ["integrator_contacts"] * 2
    assert stages[2:] == ["post_state_query"] * 2
    assert obs.observed_forbidden_contact_steps == 1
    assert {(event["physical_step"]) for event in events} == {0}
    # 去重键唯一：(physical_step, sampling_stage, pair)
    keys = {
        (
            event["physical_step"],
            event["sampling_stage"],
            tuple(event["geom_names"]),
        )
        for event in events
    }
    assert len(keys) == 4

    obs.on_step(t_before=0.005, t_after=0.01)
    assert obs.executed_physical_steps == 2
    assert obs.observed_forbidden_contact_steps == 2
    assert len(obs.events) == 8


def test_positive_margin_distance_is_diagnostic_only(
    probe_model: mujoco.MjModel,
) -> None:
    """distance>0（margin 内）只记诊断事件：不计违例、不锁存停止原因。"""
    live = _make_live(probe_model, _within_margin_ab_qpos(probe_model))
    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_within_margin_ab_qpos(probe_model)
    )
    obs.begin_phase("execution")
    # R1-05：严格时间合同要求 t_after 与 live data.time 一致；
    # 手工 on_step 时把 live 时钟推进到本步结束时间。
    live.time = 0.005
    obs.on_step(t_before=0.0, t_after=0.005)

    events = _events_dict(obs)
    assert len(events) == 2, events
    assert all(float(event["min_distance_m"]) > 0.0 for event in events)
    assert obs.observed_forbidden_contact_steps == 0
    assert obs.stop_reason is None
    assert obs.observation_error is None

    final = obs.finalize(safety_stop_count=0, emergency_stop_count=0)
    assert final["observed_forbidden_contact_steps"] == 0
    assert final["first_observed_forbidden_contact"] is None
    assert final["sampling_complete"] is True
    assert final["incomplete_reasons"] == []


# ---------------------------------------------------------------------------
# 3. 初始位形检查
# ---------------------------------------------------------------------------


def test_initial_violation_records_event_without_physical_step(
    probe_model: mujoco.MjModel,
) -> None:
    """initial 违例：事件 physical_step=None、phase=initial、不计执行步。"""
    live = _make_live(probe_model, _separated_qpos(probe_model))
    obs = ContactObservation(probe_model, _probe_pairs(probe_model))
    obs.bind_live_data(live)

    assert obs.check_initial(_overlap_ab_qpos(probe_model), time_s=0.0) is True
    assert obs.initial_forbidden_contact is True
    assert obs.phase == "initial"
    assert obs.stop_reason == STOP_OBSERVED_FORBIDDEN_CONTACT
    assert obs.executed_physical_steps == 0
    assert obs.observed_forbidden_contact_steps == 0

    events = _events_dict(obs)
    assert len(events) == 1
    event = events[0]
    assert event["physical_step"] is None
    assert event["phase"] == "initial"
    assert event["sampling_stage"] == "post_state_query"
    assert event["time_s"] == pytest.approx(0.0)
    assert tuple(event["geom_names"]) == ("probe_a", "probe_b")
    assert float(event["min_distance_m"]) <= 0.0

    final = obs.finalize(safety_stop_count=1, emergency_stop_count=3)
    assert final["initial_forbidden_contact"] is True
    # initial 事件不计入 first_observed_forbidden_contact（那是执行步概念）。
    assert final["first_observed_forbidden_contact"] is None
    assert final["observed_forbidden_contact_steps"] == 0
    assert final["executed_physical_steps"] == 0
    assert final["safety_stop_count"] == 1
    assert final["emergency_stop_count"] == 3

    # initial 违例后仍可推进相位进入 first_plan_flight、但执行前停止语义由
    # 执行层负责（本模块只锁存 stop_reason）。
    obs.begin_phase("first_plan_flight")
    assert obs.phase == "first_plan_flight"


def test_initial_check_clean_returns_false(probe_model: mujoco.MjModel) -> None:
    """初始位形无违例：返回 False、不锁存停止原因。"""
    obs = ContactObservation(probe_model, _probe_pairs(probe_model))
    obs.bind_live_data(_make_live(probe_model, _separated_qpos(probe_model)))
    assert obs.check_initial(_separated_qpos(probe_model)) is False
    assert obs.initial_forbidden_contact is False
    assert obs.stop_reason is None
    assert obs.events == ()


def test_check_initial_single_use_and_phase_ordering(probe_model: mujoco.MjModel) -> None:
    """check_initial 只可一次；begin_phase 只前进不放回。"""
    obs = ContactObservation(probe_model, _probe_pairs(probe_model))
    obs.check_initial(_separated_qpos(probe_model))
    with pytest.raises(RuntimeError):
        obs.check_initial(_separated_qpos(probe_model))

    # 已 begin_phase 后不得再做 initial 检查。
    obs2 = ContactObservation(probe_model, _probe_pairs(probe_model))
    obs2.begin_phase("execution")
    with pytest.raises(ValueError):
        obs2.check_initial(_separated_qpos(probe_model))

    # initial 只能由 check_initial 隐含 + 前进合法、回退非法、同相重复合法。
    obs3 = ContactObservation(probe_model, _probe_pairs(probe_model))
    with pytest.raises(ValueError):
        obs3.begin_phase("initial")
    with pytest.raises(ValueError):
        obs3.begin_phase("not_a_phase")
    obs3.begin_phase("post_hit")
    with pytest.raises(ValueError):
        obs3.begin_phase("execution")
    obs3.begin_phase("post_hit")  # 同相重复合法
    assert obs3.phase == "post_hit"
    obs3.begin_phase("recovery")
    with pytest.raises(ValueError):
        obs3.begin_phase("post_hit")


# ---------------------------------------------------------------------------
# 4. 相位标注与生命周期完整性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phase", ("first_plan_flight", "execution", "post_hit", "recovery"))
def test_each_phase_is_recorded_on_events(
    probe_model: mujoco.MjModel, phase: str
) -> None:
    """各执行相位事件携带对应 phase 字段（initial 见上）。"""
    assert phase in PHASES[1:]
    live = _make_live(probe_model, _overlap_ab_qpos(probe_model))
    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_separated_qpos(probe_model)
    )
    obs.begin_phase(phase)
    obs.on_step(t_before=0.0, t_after=0.005)
    events = _events_dict(obs)
    assert len(events) == 2, events
    assert {str(event["phase"]) for event in events} == {phase}


def test_step_without_phase_marks_sampling_incomplete(
    probe_model: mujoco.MjModel,
) -> None:
    """未 begin_phase 直接采样：事件 phase=unknown，快照标记不完整。"""
    live = _make_live(probe_model, _overlap_ab_qpos(probe_model))
    obs = ContactObservation(probe_model, _probe_pairs(probe_model))
    obs.bind_live_data(live)
    obs.on_step(t_before=0.0, t_after=0.005)

    events = _events_dict(obs)
    assert events, "采样仍应记录事件（只标不完整，不丢证据）"
    assert {str(event["phase"]) for event in events} == {"unknown"}
    final = obs.finalize(safety_stop_count=None, emergency_stop_count=None)
    assert final["sampling_complete"] is False
    reasons = final["incomplete_reasons"]
    assert "phase_not_set" in reasons
    assert "initial_check_missing" in reasons
    # 真实违例证据仍保留（已知计数 + 不完整可并存）。
    assert final["observed_forbidden_contact_steps"] == 1
    assert final["initial_forbidden_contact"] is None


def test_step_with_initial_phase_only_marks_transition_missing(
    probe_model: mujoco.MjModel,
) -> None:
    """做过 initial 检查但未 begin_phase 就采样：phase=initial 且标不完整。"""
    live = _make_live(probe_model, _overlap_ab_qpos(probe_model))
    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_separated_qpos(probe_model)
    )
    obs.on_step(t_before=0.0, t_after=0.005)
    events = _events_dict(obs)
    assert {str(event["phase"]) for event in events} == {"initial"}
    final = obs.finalize(safety_stop_count=None, emergency_stop_count=None)
    assert final["sampling_complete"] is False
    assert "phase_transition_missing" in final["incomplete_reasons"]
    assert final["initial_forbidden_contact"] is False


# ---------------------------------------------------------------------------
# 5. 故障语义：锁存 observation_error，绝不外抛
# ---------------------------------------------------------------------------


def test_sampling_error_is_latched_and_never_raised(
    probe_model: mujoco.MjModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    """post_state_query 的 mj_forward 异常：锁存、保留积分器证据、不抛。"""
    live = _make_live(probe_model, _overlap_ab_qpos(probe_model))
    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_separated_qpos(probe_model)
    )
    obs.begin_phase("execution")

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "src.sim.contact_observation.mujoco.mj_forward", _boom
    )
    # 绝不外抛（执行层据 stop_reason 结构化停止，而不是异常中断回合）。
    obs.on_step(t_before=0.0, t_after=0.005)

    assert obs.observation_error is not None
    assert obs.observation_error.startswith("RuntimeError: boom")
    assert obs.stop_reason == STOP_OBSERVATION_ERROR
    assert obs.executed_physical_steps == 1
    # 积分器阶段事件先落地、保留为真实证据。
    events = _events_dict(obs)
    assert len(events) == 1
    assert events[0]["sampling_stage"] == "integrator_contacts"
    final = obs.finalize(safety_stop_count=1, emergency_stop_count=0)
    assert final["sampling_complete"] is False
    assert final["observation_error"].startswith("RuntimeError: boom")
    assert any(
        reason.startswith("sampling_error:") for reason in final["incomplete_reasons"]
    )
    assert final["observed_forbidden_contact_steps"] == 1

    # 故障已锁存：后续物理步仍真实计数，但不重复采样/重复报错、不抛。
    obs.on_step(t_before=0.005, t_after=0.01)
    assert obs.executed_physical_steps == 2
    assert obs.observation_error.startswith("RuntimeError: boom")


def test_missing_live_data_is_latched_not_raised(probe_model: mujoco.MjModel) -> None:
    """live data 未绑定：采样故障锁存，执行步仍计数。"""
    obs = ContactObservation(probe_model, _probe_pairs(probe_model))
    obs.begin_phase("execution")
    obs.on_step(t_before=0.0, t_after=0.005)
    assert obs.observation_error is not None
    assert "live data" in obs.observation_error
    assert obs.stop_reason == STOP_OBSERVATION_ERROR
    assert obs.executed_physical_steps == 1
    final = obs.finalize(safety_stop_count=None, emergency_stop_count=None)
    assert final["sampling_complete"] is False
    assert "live_data_not_bound" in final["incomplete_reasons"]
    assert "sampling_error:integrator_contacts" in final["incomplete_reasons"]


# ---------------------------------------------------------------------------
# 6. finalize / not_applicable 快照字段
# ---------------------------------------------------------------------------


def test_finalize_snapshot_exact_fields(probe_model: mujoco.MjModel) -> None:
    """无违例执行后的快照：12 键精确、未知/计数按事实输出。"""
    live = _make_live(probe_model, _separated_qpos(probe_model))
    obs, _ = _new_observer(
        probe_model, live=live, initial_qpos=_separated_qpos(probe_model)
    )
    obs.begin_phase("execution")
    # R1-05：严格时间合同要求 t_after 与 live data.time 一致。
    live.time = 0.005
    obs.on_step(t_before=0.0, t_after=0.005)

    final = obs.finalize(safety_stop_count=0, emergency_stop_count=0)
    assert set(final) == _SNAPSHOT_KEYS
    assert final["version"] == OBSERVATION_VERSION
    assert final["version"] == 1
    assert final["applicability"] == APPLICABLE
    assert final["sampling_complete"] is True
    assert final["executed_physical_steps"] == 1
    assert final["observed_forbidden_contact_steps"] == 0
    assert final["initial_forbidden_contact"] is False
    assert final["first_observed_forbidden_contact"] is None
    assert final["events"] == []
    assert final["incomplete_reasons"] == []
    assert final["observation_error"] is None
    assert final["safety_stop_count"] == 0
    assert final["emergency_stop_count"] == 0
    # 快照必须 JSON 原生（numpy 标量/数组混入会破坏产物序列化）。
    import json

    json.dumps(final, allow_nan=False)

    # 事件 dict 键集合精确。
    obs2, live2 = _new_observer(
        probe_model,
        live=_make_live(probe_model, _overlap_ab_qpos(probe_model)),
        initial_qpos=_separated_qpos(probe_model),
    )
    obs2.begin_phase("execution")
    live2.time = 0.005
    obs2.on_step(t_before=0.0, t_after=0.005)
    event = _events_dict(obs2)[0]
    assert set(event) == _EVENT_KEYS
    assert isinstance(event["geom_names"], list)
    assert isinstance(event["time_s"], float)
    assert isinstance(event["min_distance_m"], float)
    json.dumps(event, allow_nan=False)


def test_not_applicable_snapshot_has_unknown_counts() -> None:
    """not_applicable（RM65/旧 fake）：观测计数一律 None、不伪造 0 或 True。"""
    snapshot = ContactObservation.not_applicable(
        safety_stop_count=1, emergency_stop_count=2
    )
    assert set(snapshot) == _SNAPSHOT_KEYS
    assert snapshot["version"] == OBSERVATION_VERSION
    assert snapshot["applicability"] == NOT_APPLICABLE
    assert snapshot["sampling_complete"] is False
    assert snapshot["executed_physical_steps"] is None
    assert snapshot["observed_forbidden_contact_steps"] is None
    assert snapshot["initial_forbidden_contact"] is None
    assert snapshot["first_observed_forbidden_contact"] is None
    assert snapshot["events"] == []
    assert snapshot["incomplete_reasons"] == []
    assert snapshot["observation_error"] is None
    assert snapshot["safety_stop_count"] == 1
    assert snapshot["emergency_stop_count"] == 2

    default = ContactObservation.not_applicable()
    assert default["safety_stop_count"] is None
    assert default["emergency_stop_count"] is None


def test_event_dataclass_is_frozen_to_dict_json_safe() -> None:
    """ObservedContactEvent 冻结且 ``to_dict`` 输出 JSON 原生。"""
    event = ObservedContactEvent(
        physical_step=None,
        phase="initial",
        sampling_stage="post_state_query",
        time_s=0.0,
        geom_names=("a", "b"),
        min_distance_m=-0.01,
    )
    with pytest.raises(FrozenInstanceError):
        event.phase = "execution"  # type: ignore[misc]
    payload = event.to_dict()
    assert set(payload) == _EVENT_KEYS
    assert payload["geom_names"] == ["a", "b"]


# ---------------------------------------------------------------------------
# 7. 工厂与构造校验
# ---------------------------------------------------------------------------


def test_build_contact_observer_requires_non_empty_valid_pairs(
    probe_model: mujoco.MjModel,
) -> None:
    """空 pairs / 非法结构 / 越界 ID 一律拒绝（禁止用空集证明安全）。"""
    with pytest.raises(ValueError):
        build_contact_observer(probe_model, [])
    with pytest.raises(ValueError):
        build_contact_observer(probe_model, None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ContactObservation(probe_model, [])
    with pytest.raises(ValueError):
        ContactObservation(probe_model, [(0, 1, 2)])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        ContactObservation(probe_model, [(0, int(probe_model.ngeom))])
    with pytest.raises(ValueError):
        ContactObservation(probe_model, [(-1, 0)])

    pairs = _probe_pairs(probe_model)
    observer = build_contact_observer(probe_model, pairs)
    assert isinstance(observer, ContactObservation)
    assert observer.pairs == pairs
    assert observer.model is probe_model


# ---------------------------------------------------------------------------
# 8. 真实 R1D 执行环境：接线顺序与无副作用（极短序列）
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def r1d_environ() -> tuple[ProfileSimEnv, TennisSceneBundle]:
    """真实 R1D 右臂执行环境（module 级共享；只做 ≤12 步短序列）。"""
    profile = load_robot_profile(REPO_ROOT / "configs" / "robots" / "r1d_right.yaml")
    parameters = load_runtime_parameters(
        REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_right.yaml", profile
    )
    task = load_sim_task_config(REPO_ROOT / "configs" / "r1d_sim_right.yaml", profile)
    scene = build_tennis_scene(profile, parameters, task)
    return ProfileSimEnv(scene), scene


def _run_steps(env: ProfileSimEnv, steps: int) -> list[tuple[np.ndarray, ...]]:
    """按固定控制序列推进短序列，记录 X/U/ball_pos/ball_vel/time/qpos。"""
    records: list[tuple[np.ndarray, ...]] = []
    for index in range(steps):
        u = 0.2 * np.sin(0.3 * np.arange(env.NU) + 0.1 * index)
        arm_state, ball_pos, ball_vel = env.step_full(u)
        records.append(
            (
                np.array(u, dtype=np.float64, copy=True),
                np.array(arm_state, dtype=np.float64, copy=True),
                np.array(ball_pos, dtype=np.float64, copy=True),
                np.array(ball_vel, dtype=np.float64, copy=True),
                np.array([float(env.data.time)]),
                np.array(env.data.qpos, dtype=np.float64, copy=True),
            )
        )
    return records


def _assert_records_bitwise_equal(
    without: list[tuple[np.ndarray, ...]], with_obs: list[tuple[np.ndarray, ...]]
) -> None:
    """逐位比较两次运行的 X/U/ball_pos/ball_vel/time/qpos。"""
    assert len(without) == len(with_obs)
    names = ("U", "X", "ball_pos", "ball_vel", "time", "qpos")
    for step_index, (off, on) in enumerate(zip(without, with_obs, strict=True)):
        for name, value_off, value_on in zip(names, off, on, strict=True):
            assert np.array_equal(value_off, value_on), (
                f"step={step_index} 字段 {name} 观测器开关改变了轨迹："
                f"off={value_off!r} on={value_on!r}"
            )


def test_observer_toggle_does_not_change_physics(
    r1d_environ: tuple[ProfileSimEnv, TennisSceneBundle],
) -> None:
    """同一 R1D env 关/开观测器各跑 12 步：X/U/ball_pos/ball_vel/time 逐位一致。"""
    env, scene = r1d_environ
    steps = 12
    assert env.contact_observer is None

    # 关闭观测器跑一次。
    env.reset()
    env.set_contact_observer(None)
    without = _run_steps(env, steps)

    # 开启观测器（真实 protected pairs）跑同一序列。
    env.reset()
    observer = build_contact_observer(env.model, scene.protected_geom_pairs)
    observer.check_initial(np.array(env.data.qpos, dtype=np.float64, copy=True))
    observer.begin_phase("execution")
    env.set_contact_observer(observer)
    with_obs = _run_steps(env, steps)

    _assert_records_bitwise_equal(without, with_obs)
    # 观测器确实完成了整段采样（不是挂名不工作）。
    assert observer.executed_physical_steps == steps
    assert observer.observation_error is None
    assert env.contact_observer is observer
    # R1-05：真实 ProfileSimEnv 路径启用严格时间合同，finalize 的权威物理
    # 步数由 live data.time 独立计算，连续对齐的 12 步覆盖完整。
    final = observer.finalize(safety_stop_count=0, emergency_stop_count=0)
    assert final["sampling_complete"] is True, final["incomplete_reasons"]
    assert final["incomplete_reasons"] == []
    assert final["executed_physical_steps"] == steps


def test_observer_sampling_happens_before_analytic_bounce(
    r1d_environ: tuple[ProfileSimEnv, TennisSceneBundle],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ProfileSimEnv.step：父 step → observer.on_step → 解析弹跳（顺序不可换）。"""
    env, scene = r1d_environ
    env.reset()
    calls: list[str] = []

    observer = build_contact_observer(env.model, scene.protected_geom_pairs)
    observer.check_initial(np.array(env.data.qpos, dtype=np.float64, copy=True))
    observer.begin_phase("execution")
    original_on_step = observer.on_step
    observed_times: list[tuple[float, float]] = []

    def _recording_on_step(*, t_before: float, t_after: float) -> None:
        calls.append("on_step")
        observed_times.append((float(t_before), float(t_after)))
        original_on_step(t_before=t_before, t_after=t_after)

    monkeypatch.setattr(observer, "on_step", _recording_on_step)

    original_bounce = env._handle_ball_bounce

    def _recording_bounce() -> None:
        calls.append("bounce")
        original_bounce()

    monkeypatch.setattr(env, "_handle_ball_bounce", _recording_bounce)
    env.set_contact_observer(observer)

    t0 = float(env.data.time)
    env.step_full(0.1 * np.arange(env.NU))
    assert calls == ["on_step", "bounce"], calls

    t_before, t_after = observed_times[0]
    assert t_before == pytest.approx(t0)
    assert t_after == pytest.approx(float(env.data.time))
    assert t_after - t_before == pytest.approx(
        float(env.model.opt.timestep), abs=1e-12
    )
    assert observer.executed_physical_steps == 1


def test_observer_toggle_no_side_effect_on_live_contact_state(
    r1d_environ: tuple[ProfileSimEnv, TennisSceneBundle],
) -> None:
    """观测采样不写回 live data（contact/qpos/qvel/time 在 step 内不被改写）。"""
    env, scene = r1d_environ
    env.reset()
    observer = build_contact_observer(env.model, scene.protected_geom_pairs)
    observer.check_initial(np.array(env.data.qpos, dtype=np.float64, copy=True))
    observer.begin_phase("execution")
    env.set_contact_observer(observer)

    # 用独立快照对照：采样前后 live 的 qpos/qvel 只由物理步决定。
    env.step_full(np.zeros(env.NU))
    after_first = (
        np.array(env.data.qpos, copy=True),
        np.array(env.data.qvel, copy=True),
        float(env.data.time),
        int(env.data.ncon),
    )
    # 同一 live 数据不再推进物理，仅观察器采样（私有数据）不得改变它。
    observer.on_step(t_before=float(env.data.time), t_after=float(env.data.time))
    assert np.array_equal(np.array(env.data.qpos), after_first[0])
    assert np.array_equal(np.array(env.data.qvel), after_first[1])
    assert float(env.data.time) == after_first[2]
    assert int(env.data.ncon) == after_first[3]
