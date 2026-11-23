"""E1/S1 冻结契约测试：``episode.assessment.records`` 与轻量 ``__init__``。

本测试不加载 MuJoCo 模型、不跑完整回合；覆盖：

* ``RecoveryOutcome`` 原样迁移，旧/新导入路径返回同一类对象（``is``）；
* ``EvaluationEvidence`` 只含可复评数据、字段顺序冻结、无 env/prep 等上下文；
* ``ContactEvidence`` 缺省值、NaN/Inf 原样保留、frozen 与 tuple 顺序；
* 证据对 ndarray/list 的借用语义（同一对象，不复制、不改 flags）；
* 干净子进程只导入 records 时无 MuJoCo、无后续切片子模块、无文件写入；
* ``__init__`` 的轻量导出、``__all__`` 与公开类型别名。
"""

from __future__ import annotations

import dataclasses
import math
import os
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from src.sim.episode import assessment, evaluation
from src.sim.episode.assessment import records
from src.sim.episode.assessment.records import (
    ContactEvidence,
    EvaluationEvidence,
    RecoveryOutcome,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

# 契约冻结的字段顺序（不可随意调整）。
_RECOVERY_FIELDS = (
    "start_step",
    "end_step",
    "steps",
    "failed",
    "failure_reason",
    "safety_stop_reason",
    "numerical_failure",
)

_CONTACT_FIELDS = (
    "step",
    "time_s",
    "ball_geom_name",
    "other_geom_name",
    "surface_kind",
    "distance_m",
    "face_speed_m_s",
    "physical_contact",
    "hit_type",
)

_EVIDENCE_FIELDS = (
    "nq",
    "nu",
    "dt",
    "history_includes_initial_state",
    "x_history",
    "u_history",
    "ball_pos_history",
    "ball_vel_history",
    "tcp_speed_history",
    "tau_history",
    "contact_events",
    "q_lower",
    "q_upper",
    "qdot_max",
    "run_metrics",
    "last_stop_reason",
    "recovery",
    "wall_time_s",
    "safety_evidence",
    "face_geom_name",
)

# 证据中禁止出现的编排上下文来源（plan：无 prep/assembly/env/model/runner/mpc）。
# B3/S8 合同更新：contracts S3/S8 允许且要求 ``safety_evidence`` 作为唯一新增的
# 执行安全证据快照字段（见 ``src/sim/episode/assessment/records.py:187`` 附近，
# 采集层从执行观察器取得、评分层据此推断评分版本）；该字段只携带 S3 的规范化
# 安全证据，不是 prep/assembly/runner 等编排对象引用，因此不列入禁止来源。
_FORBIDDEN_FIELD_PARTS = ("env", "prep", "assembly", "runner", "mpc")

_NQ = 2
_NU = 2


def _recovery() -> RecoveryOutcome:
    """构造最小恢复结果。"""
    return RecoveryOutcome(start_step=3, end_step=5, steps=2)


def _evidence(**overrides: Any) -> EvaluationEvidence:
    """构造与 prep/assembly 完全无关的最小证据实例（offline 可复评）。"""
    values: dict[str, Any] = {
        "nq": _NQ,
        "nu": _NU,
        "dt": 0.005,
        "history_includes_initial_state": True,
        "x_history": np.zeros((3, 2 * _NQ), dtype=np.float64),
        "u_history": np.zeros((2, _NU), dtype=np.float64),
        "ball_pos_history": np.zeros((3, 3), dtype=np.float64),
        "ball_vel_history": np.zeros((3, 3), dtype=np.float64),
        "tcp_speed_history": np.zeros(2, dtype=np.float64),
        "tau_history": np.zeros((2, _NU), dtype=np.float64),
        "contact_events": (),
        "q_lower": np.full(_NQ, -2.0, dtype=np.float64),
        "q_upper": np.full(_NQ, 2.0, dtype=np.float64),
        "qdot_max": np.full(_NQ, 10.0, dtype=np.float64),
        "run_metrics": {
            "total_steps": 2,
            "safe_steps": 2,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
            "error": None,
        },
        "last_stop_reason": None,
        "recovery": _recovery(),
    }
    values.update(overrides)
    return EvaluationEvidence(**values)


def test_recovery_outcome_same_object() -> None:
    """旧评价模块与新包/records 的 RecoveryOutcome 必须是同一类对象。"""
    assert evaluation.RecoveryOutcome is records.RecoveryOutcome
    assert assessment.RecoveryOutcome is records.RecoveryOutcome
    # 类唯一实现位于新 records 模块，旧模块不得保留第二份定义。
    assert records.RecoveryOutcome.__module__ == "src.sim.episode.assessment.records"
    assert "class RecoveryOutcome:" not in Path(
        evaluation.__file__ or ""
    ).read_text(encoding="utf-8")


def test_recovery_outcome_moved_verbatim() -> None:
    """RecoveryOutcome 的字段顺序、默认值、frozen 与 to_dict 保持原样。"""
    fields = dataclasses.fields(RecoveryOutcome)
    assert tuple(field.name for field in fields) == _RECOVERY_FIELDS
    assert all(
        field.default is dataclasses.MISSING for field in fields[:3]
    )
    assert [field.default for field in fields[3:]] == [False, None, None, False]
    assert RecoveryOutcome.__dataclass_params__.frozen is True

    outcome = RecoveryOutcome(start_step=0, end_step=4, steps=4, failed=True)
    assert outcome.to_dict() == {
        "start_step": 0,
        "end_step": 4,
        "steps": 4,
        "failed": True,
        "failure_reason": None,
        "safety_stop_reason": None,
        "numerical_failure": False,
    }
    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome.steps = 0  # type: ignore[misc]


def test_evidence_has_only_scoring_data() -> None:
    """EvaluationEvidence 字段精确冻结，且不存在任何编排上下文引用。"""
    fields = dataclasses.fields(EvaluationEvidence)
    assert tuple(field.name for field in fields) == _EVIDENCE_FIELDS
    for field in fields:
        lowered = field.name.lower()
        for part in _FORBIDDEN_FIELD_PARTS:
            assert part not in lowered, field.name
    # 只有末尾的 wall_time_s/safety_evidence/face_geom_name 可缺省；其余必须
    # 显式给出（离线构造也不依赖回合对象）。B3/S8 追加 safety_evidence、
    # B5/S12 追加 face_geom_name，均默认 None，旧调用方按既有关键字构造不变。
    assert all(
        field.default is dataclasses.MISSING for field in fields[:-3]
    )
    assert [field.name for field in fields[-3:]] == [
        "wall_time_s",
        "safety_evidence",
        "face_geom_name",
    ]
    assert all(field.default is None for field in fields[-3:])
    assert EvaluationEvidence.__dataclass_params__.frozen is True

    # 缺少必填字段时明确报错，不静默伪造默认证据。
    base = _evidence()
    values = {field.name: getattr(base, field.name) for field in fields}
    values.pop("recovery")
    with pytest.raises(TypeError):
        EvaluationEvidence(**values)

    evidence = base  # 无 prep/assembly，直接构造后可读。
    assert evidence.nq == _NQ
    assert evidence.nu == _NU
    assert evidence.recovery == _recovery()
    assert evidence.wall_time_s is None
    # B3/S8：旧调用方构造的证据默认不带安全快照（评分层回退 legacy_v1）。
    assert evidence.safety_evidence is None
    # B5/S12：权威拍面 geom 名默认缺失（v3 评分据 face_geometry_unresolved
    # fail-closed，不得用几何名字子串猜测）。
    assert evidence.face_geom_name is None


def test_evidence_carries_authoritative_face_geom_name() -> None:
    """EvaluationEvidence 末尾的 ``face_geom_name`` 透传权威拍面 geom 名。"""
    evidence = _evidence(face_geom_name="r_racket_face")
    assert evidence.face_geom_name == "r_racket_face"
    # 空字符串也是显式值（评分层按“未解析”处理，但记录层不改写）。
    empty = _evidence(face_geom_name="")
    assert empty.face_geom_name == ""


def test_evidence_borrows_histories_and_limits() -> None:
    """证据直接借用传入的数组/列表对象，不 copy、不改 flags。"""
    x_history = np.zeros((3, 2 * _NQ), dtype=np.float64)
    u_history = np.zeros((2, _NU), dtype=np.float64)
    ball_pos_history = np.zeros((3, 3), dtype=np.float64)
    ball_vel_history = np.zeros((3, 3), dtype=np.float64)
    tcp_speed_history = np.zeros(2, dtype=np.float64)
    tau_history = np.zeros((2, _NU), dtype=np.float64)
    q_lower = np.full(_NQ, -2.0, dtype=np.float64)
    q_upper = np.full(_NQ, 2.0, dtype=np.float64)
    qdot_max = np.full(_NQ, 10.0, dtype=np.float64)

    evidence = _evidence(
        x_history=x_history,
        u_history=u_history,
        ball_pos_history=ball_pos_history,
        ball_vel_history=ball_vel_history,
        tcp_speed_history=tcp_speed_history,
        tau_history=tau_history,
        q_lower=q_lower,
        q_upper=q_upper,
        qdot_max=qdot_max,
    )
    for actual, expected in (
        (evidence.x_history, x_history),
        (evidence.u_history, u_history),
        (evidence.ball_pos_history, ball_pos_history),
        (evidence.ball_vel_history, ball_vel_history),
        (evidence.tcp_speed_history, tcp_speed_history),
        (evidence.tau_history, tau_history),
        (evidence.q_lower, q_lower),
        (evidence.q_upper, q_upper),
        (evidence.qdot_max, qdot_max),
    ):
        assert actual is expected
    # 索引约定：N 只统计已执行物理步，初始帧不算。
    assert (
        len(evidence.x_history) - int(evidence.history_includes_initial_state) == 2
    )
    assert x_history.flags.writeable is True


def test_contact_evidence_contract() -> None:
    """ContactEvidence 缺省值、非有限保留、frozen、tuple 顺序均按契约。"""
    fields = dataclasses.fields(ContactEvidence)
    assert tuple(field.name for field in fields) == _CONTACT_FIELDS
    assert all(field.default is not dataclasses.MISSING for field in fields)
    assert ContactEvidence.__dataclass_params__.frozen is True

    default = ContactEvidence()
    assert default.step == -1
    assert default.time_s == 0.0
    assert default.ball_geom_name == ""
    assert default.other_geom_name == ""
    assert default.surface_kind == ""
    assert default.distance_m is None
    assert default.face_speed_m_s == 0.0
    assert default.physical_contact is False
    assert default.hit_type == "miss"

    # NaN/Inf 原样保留，不得在证据层提前有限化或抹零。
    contact = ContactEvidence(
        step=7,
        time_s=float("-inf"),
        distance_m=float("nan"),
        face_speed_m_s=float("inf"),
        physical_contact=True,
        surface_kind="face",
    )
    assert math.isnan(contact.distance_m)  # type: ignore[arg-type]
    assert math.isinf(contact.face_speed_m_s)
    assert math.isinf(contact.time_s)
    assert contact.time_s < 0.0

    with pytest.raises(dataclasses.FrozenInstanceError):
        default.step = 0  # type: ignore[misc]

    first = ContactEvidence(step=1, hit_type="active")
    second = ContactEvidence(step=2, physical_contact=True)
    events = (first, second)
    evidence = _evidence(contact_events=events)
    assert evidence.contact_events is events
    assert evidence.contact_events == (first, second)
    assert evidence.contact_events[0] is first
    assert evidence.contact_events[1] is second


def test_records_do_not_load_models(tmp_path: Path) -> None:
    """干净子进程在临时 cwd 导入 assessment：无模型、无子模块、无文件写入。"""
    code = textwrap.dedent(
        """
        import sys

        import src.sim.episode.assessment

        forbidden = {
            "mujoco",
            "src.sim.episode.assessment.evidence",
            "src.sim.episode.assessment.scoring",
            "src.sim.episode.assessment.recovery",
            "src.sim.episode.evaluation",
        }
        loaded = sorted(name for name in sys.modules if name in forbidden)
        assert not loaded, loaded
        assert "src.sim.episode.assessment.records" in sys.modules
        print("ok")
        """
    )
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        env=env,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
    # 导入期不得在 cwd 写文件（fixture 目录保持为空）。
    assert list(tmp_path.iterdir()) == []


def test_lightweight_exports_and_types() -> None:
    """__init__ 只导出 records 名字与类型别名，且与 records 同一对象。"""
    assert assessment.__all__ == [
        "ContactEvidence",
        "EvaluationEvidence",
        "FloatArray",
        "RecoveryOutcome",
        "ScalarHistory",
        "VectorHistory",
    ]
    for name in assessment.__all__:
        assert getattr(assessment, name) is getattr(records, name)

    assert records.FloatArray == NDArray[np.float64]
    assert records.VectorHistory == (
        Sequence[records.FloatArray] | records.FloatArray
    )
    assert records.ScalarHistory == (Sequence[float] | records.FloatArray)


def test_evaluation_module_recovery_outcome_same_object() -> None:
    """旧 import 路径仍可用，构造与 to_dict 行为不变。"""
    from src.sim.episode.evaluation import RecoveryOutcome as legacy_recovery

    assert legacy_recovery is RecoveryOutcome
    outcome = legacy_recovery(start_step=500, end_step=500, steps=0)
    assert outcome.to_dict() == {
        "start_step": 500,
        "end_step": 500,
        "steps": 0,
        "failed": False,
        "failure_reason": None,
        "safety_stop_reason": None,
        "numerical_failure": False,
    }
