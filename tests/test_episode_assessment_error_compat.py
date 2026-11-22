"""E5/PT-R2-03：接触事件字段的异常分类必须与父 7426776 公开语义一致。

修复前 ``assessment.evidence`` 在采集期对全部接触事件的
``time_s/distance_m/face_speed_m_s`` 提前 ``float()``，把父实现只在评分期
（且只在物理 face 事件 payload / 有限性扫描）才触发的转换错误提前到采集层，
改变了父的异常分类与顺序语义：父 ``_contact_events_have_nonfinite`` 按事件
顺序扫描，命中首个非有限值即返回 True，后续事件不再转换。

本测试只走公共入口 ``evaluate_episode``，期望值来自父实现
``74267764e92ac6a8c5b0407507c7b9576e94ad71:src/sim/episode/evaluation.py``
的运行结果（逐用例注明父行号语义）；不依赖父 checkout，也不会因缺基点 skip。
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.sim.episode.assessment.evidence import evaluate_episode
from src.sim.episode.assessment.records import RecoveryOutcome
from src.sim.episode.evaluation_protocol import EvaluationProtocol

_NQ = 2
_NU = 1


class _FakeExecution:
    """execution 替身：仅暴露 NQ/NU，采集不读取其它属性。"""

    NQ = _NQ
    NU = _NU


def _event(**overrides: Any) -> dict[str, Any]:
    """构造父语义下的物理 face 默认事件，可按需覆盖/删除字段。"""
    event: dict[str, Any] = {
        "step": 0,
        "time_s": 0.01,
        "ball_geom_name": "ball",
        "other_geom_name": "racket_face",
        "surface_kind": "face",
        "distance_m": 0.0,
        "face_speed_m_s": 1.0,
        "physical_contact": True,
        "hit_type": "active",
    }
    event.update(overrides)
    return event


def _sim(events: list[Any]) -> SimpleNamespace:
    """零执行步生产形态：x/ball_pos 保留初始帧，U/tau 等为空列表（不 reshape）。"""
    return SimpleNamespace(
        X_history=np.zeros((1, 2 * _NQ)),
        U_history=[],
        ball_pos_history=np.zeros((1, 3)),
        ball_vel_history=[],
        tcp_speed_history=[],
        tau_history=[],
        contact_events=list(events),
        history_includes_initial_state=True,
    )


def _evaluate(
    events: list[Any],
    *,
    object_events: bool = False,
    run_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """用父同款合法输入执行公共评价入口（``run_metrics`` 可覆盖）。"""
    if object_events:
        events = [SimpleNamespace(**dict(event)) for event in events]
    prep = SimpleNamespace(
        execution=_FakeExecution(),
        limits=SimpleNamespace(
            q_lower=np.full(_NQ, -1.0),
            q_upper=np.full(_NQ, 1.0),
            qdot_max=np.full(_NQ, 2.0),
        ),
        dt=0.01,
    )
    assembly = SimpleNamespace(
        sim_component=_sim(events),
        safety=SimpleNamespace(last_stop_reason=None),
    )
    if run_metrics is None:
        run_metrics = {
            "total_steps": 0,
            "safe_steps": 0,
            "mpc_done": False,
            "stop_reason": "deadline",
            "unsafe": False,
        }
    return evaluate_episode(
        prep=prep,
        assembly=assembly,
        run_metrics=run_metrics,
        protocol=EvaluationProtocol(),
        recovery=RecoveryOutcome(0, 0, 0),
    )


@pytest.mark.parametrize("object_events", [False, True], ids=["mapping", "object"])
def test_nonfinite_before_malformed_event_keeps_parent_numeric_failure(
    object_events: bool,
) -> None:
    """NaN 在前：父 ``_contact_events_have_nonfinite`` 首个非有限即返回 True，
    其后的坏字符串 ``"not-a-number"`` 不再被转换。修复前采集期提前 ``float()``
    会在进入评分前抛 ValueError，把父的数值失败分类改掉。"""
    events = [
        _event(physical_contact=False, surface_kind="box", time_s=math.nan),
        _event(
            physical_contact=False,
            surface_kind="box",
            time_s="not-a-number",
        ),
    ]
    result = _evaluate(events, object_events=object_events)
    assert result["status"] == "failed"
    assert "contact_events" in result["safety"]["numerical_failure_sources"]
    assert result["contact_success"] is False


@pytest.mark.parametrize("object_events", [False, True], ids=["mapping", "object"])
def test_malformed_event_before_nonfinite_preserves_parent_value_error(
    object_events: bool,
) -> None:
    """坏字符串在前：父在有限性扫描中先 ``float()`` 失败 → 原样 ValueError
    （消息来自内建 ``float()``），修复后不得变成采集期其它异常或数值失败。"""
    events = [
        _event(
            physical_contact=False,
            surface_kind="box",
            time_s="not-a-number",
        ),
        _event(physical_contact=False, surface_kind="box", time_s=math.nan),
    ]
    with pytest.raises(
        ValueError, match="could not convert string to float: 'not-a-number'"
    ):
        _evaluate(events, object_events=object_events)


def test_non_physical_explicit_none_stays_nonconsuming() -> None:
    """非物理事件的显式 None 不参与任何 ``float()``：父正常返回、无数值失败。"""
    result = _evaluate([_event(physical_contact=False, surface_kind="box", time_s=None)])
    assert result["status"] == "failed"
    assert result["safety"]["numerical_failure_sources"] == []
    assert result["contact_success"] is False


def test_physical_face_explicit_none_raises_parent_type_error() -> None:
    """物理 face 事件的显式 None 在评分期 ``float(None)``：父抛 TypeError。"""
    with pytest.raises(TypeError, match="NoneType"):
        _evaluate([_event(time_s=None)])


def test_physical_face_nan_then_later_malformed_keeps_numeric_failure() -> None:
    """物理 face 的 NaN 先被 payload 消费为 None；后续坏字符串被非有限扫描的
    早退跳过：父/新都返回数值失败，而不是 ValueError。"""
    result = _evaluate(
        [
            _event(time_s=math.nan, hit_type="bad"),
            _event(physical_contact=False, surface_kind="box", time_s="not-a-number"),
        ]
    )
    assert result["status"] == "failed"
    assert "contact_events" in result["safety"]["numerical_failure_sources"]


def test_missing_event_fields_use_parent_defaults() -> None:
    """缺键事件：父用默认值补齐（step=-1、time_s=0.0 等），不得因缺键报错。"""
    result = _evaluate([{"physical_contact": False, "step": 0}])
    assert result["status"] == "failed"
    assert result["safety"]["numerical_failure_sources"] == []


# ---------------------------------------------------------------------------
# RV1-SP03：step 不得在采集期对全部事件提前 int()，必须与父一样留在消费点
#
# 父 74267764 ``evaluate_episode`` 的顺序是：contact_success 先按事件顺序短路
# 消费物理 face 字段（step→other_geom→face_speed→hit_type→payload 内
# time_s/distance_m），全部事件处理完后才在 evidence_issues 循环 int(step)，
# 最后才是有限性扫描。因此“靠前事件在 contact_success 抛别的异常”时，靠后
# 事件的坏 step 根本不会被父转换。以下期望值均由固定父公开入口实跑得到
# （父行号：contact_success 270-360、evidence_issues 719-725、
# _contact_events_have_nonfinite 603-620）。
# ---------------------------------------------------------------------------

_PARENT_BAD_STEP_MESSAGE = "invalid literal for int() with base 10: 'bad'"
_PARENT_INT_NONE_MESSAGE = (
    "int() argument must be a string, a bytes-like object or a real number, "
    "not 'NoneType'"
)
_PARENT_FLOAT_NONE_MESSAGE = (
    "float() argument must be a string or a real number, not 'NoneType'"
)
_PARENT_FLOAT_BAD_MESSAGE = "could not convert string to float: 'bad'"


@pytest.mark.parametrize("object_events", [False, True], ids=["mapping", "object"])
def test_earlier_face_none_precedes_later_bad_step_type_error(
    object_events: bool,
) -> None:
    """父反例：首事件物理 face/time_s=None 先抛 TypeError；其后非物理事件
    step='bad' 不得被采集期提前 int() 抢成 ValueError（RV1-SP03 核心反例）。"""
    events = [_event(time_s=None), _event(physical_contact=False, step="bad")]
    with pytest.raises(TypeError, match="NoneType") as excinfo:
        _evaluate(events, object_events=object_events)
    assert str(excinfo.value) == _PARENT_FLOAT_NONE_MESSAGE


@pytest.mark.parametrize(
    ("first_event", "expected_type", "expected_message"),
    [
        (_event(face_speed_m_s=None), TypeError, _PARENT_FLOAT_NONE_MESSAGE),
        (_event(time_s="bad"), ValueError, _PARENT_FLOAT_BAD_MESSAGE),
        (_event(distance_m="bad"), ValueError, _PARENT_FLOAT_BAD_MESSAGE),
    ],
    ids=["face_speed_none", "time_bad", "distance_bad"],
)
def test_earlier_face_payload_error_precedes_later_bad_step(
    first_event: dict[str, Any],
    expected_type: type[BaseException],
    expected_message: str,
) -> None:
    """物理 face 事件在 payload 内转换 time/distance/face_speed 时先失败，
    靠后事件的坏 step 在父里不会被消费；新实现必须同类型同消息。"""
    events = [first_event, _event(physical_contact=False, step="bad")]
    with pytest.raises(expected_type) as excinfo:
        _evaluate(events)
    assert str(excinfo.value) == expected_message


@pytest.mark.parametrize("object_events", [False, True], ids=["mapping", "object"])
def test_earlier_event_error_precedes_bad_step_after_valid_event(
    object_events: bool,
) -> None:
    """顺序差分：非物理合法事件 → 物理 face/time_s=None → 非物理坏 step；
    父在第二个事件抛 TypeError，第三个事件的坏 step 不参与。"""
    events = [
        _event(physical_contact=False, surface_kind="box", step=4),
        _event(time_s=None),
        _event(physical_contact=False, step="bad"),
    ]
    with pytest.raises(TypeError, match="NoneType"):
        _evaluate(events, object_events=object_events)


def test_single_non_physical_bad_step_keeps_parent_value_error() -> None:
    """单个非物理事件坏 step：父在 evidence_issues 循环里也 int(step) 报错，
    不是可评事件、也不是“被跳过字段”，不得吞错或改判数值失败。"""
    with pytest.raises(ValueError) as excinfo:
        _evaluate([_event(physical_contact=False, step="bad")])
    assert str(excinfo.value) == _PARENT_BAD_STEP_MESSAGE


def test_single_non_physical_none_step_keeps_parent_type_error() -> None:
    """step 显式 None 与坏字符串同样在父消费点抛错（int(None) TypeError）。"""
    with pytest.raises(TypeError) as excinfo:
        _evaluate([_event(physical_contact=False, step=None)])
    assert str(excinfo.value) == _PARENT_INT_NONE_MESSAGE


@pytest.mark.parametrize("object_events", [False, True], ids=["mapping", "object"])
def test_single_physical_face_bad_step_keeps_parent_value_error(
    object_events: bool,
) -> None:
    """物理 face 事件的 step 在 contact_success 起始处先 int()：父先报
    ValueError（早于同事件的 time_s/face_speed 转换）。"""
    with pytest.raises(ValueError) as excinfo:
        _evaluate([_event(step="bad")], object_events=object_events)
    assert str(excinfo.value) == _PARENT_BAD_STEP_MESSAGE


def test_face_none_and_bad_step_in_same_event_keeps_step_order() -> None:
    """同一物理 face 事件内：父先 int(step) 再 float(time_s)；坏 step 必须先报
    ValueError，而不是采集期或 time 转换的 TypeError。"""
    with pytest.raises(ValueError) as excinfo:
        _evaluate([_event(step="bad", time_s=None)])
    assert str(excinfo.value) == _PARENT_BAD_STEP_MESSAGE


@pytest.mark.parametrize("object_events", [False, True], ids=["mapping", "object"])
def test_qualified_face_then_non_physical_bad_step_still_raises(
    object_events: bool,
) -> None:
    """首个物理 face 事件已合格：父仍会在 evidence_issues 循环里 int() 后续
    非物理事件的坏 step 并报 ValueError（单坏 step 不许因为接触已成功而漏掉）。"""
    events = [_event(), _event(physical_contact=False, step="bad")]
    with pytest.raises(ValueError) as excinfo:
        _evaluate(events, object_events=object_events)
    assert str(excinfo.value) == _PARENT_BAD_STEP_MESSAGE


def test_run_metric_validation_precedes_event_step_conversion() -> None:
    """父入口先校验 run_metrics 再碰接触事件：total_steps='bad' + 事件坏 step
    时父报 run_metrics TypeError；采集期提前 int(step) 会把顺序反过来。"""
    run_metrics = {
        "total_steps": "bad",
        "safe_steps": 0,
        "mpc_done": False,
        "stop_reason": "deadline",
        "unsafe": False,
    }
    with pytest.raises(TypeError, match="run_metrics.total_steps") as excinfo:
        _evaluate(
            [_event(physical_contact=False, step="bad")], run_metrics=run_metrics
        )
    assert "必须是原生整数或 NumPy 整数" in str(excinfo.value)
