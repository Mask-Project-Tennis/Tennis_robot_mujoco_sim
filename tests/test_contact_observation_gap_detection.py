"""R1-05：接触观测物理步/时间边界独立校验与漏采检测测试。

背景（审查 spec R3）：观测器旧实现把 ``on_step`` 调用次数直接当作已执行
物理步数，因此“每步都调用 ``on_step``”只是自证；真实环境里若首段、中间或
尾部漏采（直接 ``mj_step`` 而未经 ``ProfileSimEnv.step``），快照仍会给出
``sampling_complete=True``，安全证据被误判为通过。

本文件用真实 MuJoCo 合成模型（两个球体 freejoint，``timestep=0.005``）绑定
live ``MjData``，通过真实 ``mj_step`` 推进物理时间，锁定以下合同：

1. 正常按步采样：``sampling_complete=True``，快照
   ``executed_physical_steps`` 由 live ``data.time`` 与初始时间独立计算，
   ``_evaluate_safety_evidence`` 判通过；
2. 首段/中间/尾部漏采、重复采样、单步跨度或时间参数与 live 时钟不符：
   ``sampling_complete=False`` 且 ``incomplete_reasons`` 给出明确原因；
3. 不完整时保留已观测事件/初始检查/首次违例事实，不补造事件、不伪造 0；
4. 采样异常仍锁存并保留此前证据；
5. 未绑定 live data 时钟的手工替身保持按调用次数回退（兼容旧测试替身）。
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np
import pytest

from src.sim.contact_observation import ContactObservation
from src.sim.episode.assessment.scoring import _evaluate_safety_evidence

# 两个球体自由刚体：无重力（避免自由球漂移干扰时间合同），margin=0.1
# 使球心距小于 0.2 m 时产生正距离诊断接触，穿透（球心距 < 0.1 m）时为负距离。
_GAP_PROBE_XML = """
<mujoco model="contact_gap_probe">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 0"/>
  <worldbody>
    <body name="probe_a" pos="0 0 1">
      <freejoint name="probe_a_joint"/>
      <geom name="probe_a" type="sphere" size="0.05"
            contype="1" conaffinity="1" margin="0.1"/>
    </body>
    <body name="probe_b" pos="0.5 0 1">
      <freejoint name="probe_b_joint"/>
      <geom name="probe_b" type="sphere" size="0.05"
            contype="1" conaffinity="1" margin="0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


@pytest.fixture(scope="module")
def probe_model() -> mujoco.MjModel:
    """合成探针模型（模块级只读复用）。"""
    return mujoco.MjModel.from_xml_string(_GAP_PROBE_XML)


def _probe_pair(model: mujoco.MjModel) -> tuple[int, int]:
    """返回 (probe_a, probe_b) 的 geom id。"""
    geom_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "probe_a")
    geom_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "probe_b")
    assert geom_a >= 0 and geom_b >= 0
    return geom_a, geom_b


def _make_observer(
    model: mujoco.MjModel,
) -> tuple[ContactObservation, mujoco.MjData]:
    """构造已绑定 live data、已完成 initial 检查并进入 execution 的观测器。"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    observer = ContactObservation(model, (_probe_pair(model),))
    observer.bind_live_data(data)
    assert observer.check_initial(np.array(model.qpos0, copy=True)) is False
    observer.begin_phase("execution")
    return observer, data


def _step(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[float, float]:
    """执行一个真实物理步并返回 ``(t_before, t_after)``。"""
    t_before = float(data.time)
    mujoco.mj_step(model, data)
    return t_before, float(data.time)


def _overlap_b_with_a(data: mujoco.MjData) -> None:
    """把球 B 平移到与球 A 球心距 0.02 m（半径和 0.1 m）制造穿透。"""
    data.qpos[7] = float(data.qpos[0]) + 0.02


def _finalize(observer: ContactObservation) -> dict[str, Any]:
    """生成安全证据快照（无外部停止计数）。"""
    return observer.finalize(safety_stop_count=0, emergency_stop_count=0)


# ---------------------------------------------------------------------------
# 1. 正常对齐：live 时钟是权威步数
# ---------------------------------------------------------------------------


def test_aligned_sampling_is_complete_and_live_time_is_authoritative(
    probe_model: mujoco.MjModel,
) -> None:
    """每物理步都采样：complete=True，权威步数由 live time 独立计算。"""
    observer, data = _make_observer(probe_model)
    dt = float(probe_model.opt.timestep)

    for _ in range(3):
        t_before, t_after = _step(probe_model, data)
        observer.on_step(t_before=t_before, t_after=t_after)

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is True
    assert evidence["incomplete_reasons"] == []
    assert evidence["executed_physical_steps"] == 3
    assert evidence["executed_physical_steps"] == round(
        (float(data.time) - 0.0) / dt
    )
    # 只读属性仍是“观察调用次数”（与快照权威值在正常对齐时一致）。
    assert observer.executed_physical_steps == 3
    _, safety_pass, _, _ = _evaluate_safety_evidence(evidence)
    assert safety_pass is True


# ---------------------------------------------------------------------------
# 2. 漏采：首段 / 中间 / 尾部
# ---------------------------------------------------------------------------


def test_first_step_missed_sampling_is_incomplete_without_fabrication(
    probe_model: mujoco.MjModel,
) -> None:
    """首段漏采（先真实 mj_step 再对第 2 步采样）：不可判完整且不补造。"""
    observer, data = _make_observer(probe_model)
    # 第 0 个物理步真实执行，但观察器完全不知道（未经 on_step）。
    mujoco.mj_step(probe_model, data)
    t_before, t_after = _step(probe_model, data)
    observer.on_step(t_before=t_before, t_after=t_after)

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is False
    assert "first_sample_time_mismatch" in evidence["incomplete_reasons"]
    assert "sample_count_mismatch" in evidence["incomplete_reasons"]
    # 权威步数来自 live data.time（2 步），观察次数只有 1。
    assert evidence["executed_physical_steps"] == 2
    assert observer.executed_physical_steps == 1
    # 不补造未知步事件、不伪造 0：未观测到违例即 0，initial 事实保留。
    assert evidence["events"] == []
    assert evidence["observed_forbidden_contact_steps"] == 0
    assert evidence["initial_forbidden_contact"] is False
    assert evidence["first_observed_forbidden_contact"] is None
    _, safety_pass, _, _ = _evaluate_safety_evidence(evidence)
    assert safety_pass is False


def test_middle_step_missed_sampling_is_incomplete(
    probe_model: mujoco.MjModel,
) -> None:
    """中间漏采（采样第 0、2 步）：on_step 时间跳跃必须被识别。"""
    observer, data = _make_observer(probe_model)

    t0, t1 = _step(probe_model, data)
    observer.on_step(t_before=t0, t_after=t1)
    # 第 1 个物理步真实执行但漏采。
    mujoco.mj_step(probe_model, data)
    t2, t3 = _step(probe_model, data)
    observer.on_step(t_before=t2, t_after=t3)

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is False
    assert "sample_time_gap" in evidence["incomplete_reasons"]
    assert "sample_count_mismatch" in evidence["incomplete_reasons"]
    assert evidence["executed_physical_steps"] == 3
    assert observer.executed_physical_steps == 2


def test_tail_not_sampled_is_incomplete(probe_model: mujoco.MjModel) -> None:
    """尾部漏采（采样后又有真实物理步）：live time 超出最近采样终点。"""
    observer, data = _make_observer(probe_model)

    t0, t1 = _step(probe_model, data)
    observer.on_step(t_before=t0, t_after=t1)
    # 之后 2 个物理步真实执行但未采样。
    for _ in range(2):
        mujoco.mj_step(probe_model, data)

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is False
    assert "tail_not_sampled" in evidence["incomplete_reasons"]
    assert "sample_count_mismatch" in evidence["incomplete_reasons"]
    assert evidence["executed_physical_steps"] == 3
    assert observer.executed_physical_steps == 1


# ---------------------------------------------------------------------------
# 3. 重复采样 / 跨度与参数不一致
# ---------------------------------------------------------------------------


def test_duplicate_sampling_is_incomplete_and_preserves_observed_events(
    probe_model: mujoco.MjModel,
) -> None:
    """同一时间区间重复采样：complete=False，但已观测事件与违例步保留。"""
    observer, data = _make_observer(probe_model)
    _overlap_b_with_a(data)
    t_before, t_after = _step(probe_model, data)

    observer.on_step(t_before=t_before, t_after=t_after)
    first_events = [event.to_dict() for event in observer.events]
    assert first_events  # 该步 integrator 阶段确实观测到穿透
    assert observer.observed_forbidden_contact_steps == 1

    # 同一物理步区间被第二次采样：事件是真实观测的，允许保留；违例步不重复计。
    observer.on_step(t_before=t_before, t_after=t_after)
    second_events = [event.to_dict() for event in observer.events]
    assert second_events[: len(first_events)] == first_events
    assert observer.observed_forbidden_contact_steps == 1

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is False
    assert "sample_time_duplicate" in evidence["incomplete_reasons"]
    assert "sample_count_mismatch" in evidence["incomplete_reasons"]
    # live 时钟只推进了 1 个物理步。
    assert evidence["executed_physical_steps"] == 1
    assert evidence["observed_forbidden_contact_steps"] == 1
    assert evidence["first_observed_forbidden_contact"] is not None


def test_span_and_argument_mismatch_are_incomplete(
    probe_model: mujoco.MjModel,
) -> None:
    """单步跨度与 live 时钟参数同时不符：两条原因都要记录。"""
    observer, data = _make_observer(probe_model)
    dt = float(probe_model.opt.timestep)

    t_before, _t_after = _step(probe_model, data)
    # 真实只走了 1 个 dt，却声称跨度 2*dt。
    observer.on_step(t_before=t_before, t_after=2.0 * dt)

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is False
    assert "sample_step_span_mismatch" in evidence["incomplete_reasons"]
    assert "sample_time_argument_mismatch" in evidence["incomplete_reasons"]
    assert evidence["executed_physical_steps"] == 1


# ---------------------------------------------------------------------------
# 4. 步内采样异常：锁存但不丢已获得证据
# ---------------------------------------------------------------------------


def test_in_step_sampling_error_marks_incomplete_and_preserves_prior_evidence(
    probe_model: mujoco.MjModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """post_state_query 抛错：锁存 observation_error，前面事件与违例步保留。"""
    observer, data = _make_observer(probe_model)

    t0, t1 = _step(probe_model, data)
    observer.on_step(t_before=t0, t_after=t1)

    # 第 1 个物理步制造穿透，使 integrator 阶段先记录事件，随后 post 阶段抛错。
    _overlap_b_with_a(data)
    t_before, _t_after = _step(probe_model, data)

    def _boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected post-state query failure")

    monkeypatch.setattr(mujoco, "mj_forward", _boom)
    observer.on_step(t_before=t_before, t_after=float(data.time))

    assert observer.observation_error is not None
    assert observer.observation_error.startswith(
        "RuntimeError: injected post-state query failure"
    )
    # 当步 integrator 事件在异常前已记录，必须保留。
    assert any(
        event.sampling_stage == "integrator_contacts" and event.physical_step == 1
        for event in observer.events
    )

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is False
    assert "sampling_error:post_state_query" in evidence["incomplete_reasons"]
    assert evidence["observation_error"] is not None
    assert evidence["observed_forbidden_contact_steps"] == 1
    assert evidence["executed_physical_steps"] == 2
    assert evidence["events"]


# ---------------------------------------------------------------------------
# 5. 兼容回退：没有 live 时钟的旧式替身仍按调用次数
# ---------------------------------------------------------------------------


class _NoClockLive:
    """旧式 live 替身：只有 qpos/contact/ncon，不暴露 ``time``。"""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.qpos = np.array(model.qpos0, dtype=np.float64, copy=True)
        self.contact: list[Any] = []
        self.ncon = 0


def test_legacy_live_data_without_clock_falls_back_to_call_count(
    probe_model: mujoco.MjModel,
) -> None:
    """无时钟替身：保持 legacy 回退（按 on_step 调用次数），引入时间合同后不回归。"""
    observer = ContactObservation(probe_model, (_probe_pair(probe_model),))
    observer.bind_live_data(_NoClockLive(probe_model))
    assert observer.check_initial(np.array(probe_model.qpos0, copy=True)) is False
    observer.begin_phase("execution")

    observer.on_step(t_before=0.0, t_after=0.005)
    observer.on_step(t_before=0.005, t_after=0.010)

    evidence = _finalize(observer)

    assert evidence["sampling_complete"] is True
    assert evidence["incomplete_reasons"] == []
    assert evidence["executed_physical_steps"] == 2
    assert observer.executed_physical_steps == 2
