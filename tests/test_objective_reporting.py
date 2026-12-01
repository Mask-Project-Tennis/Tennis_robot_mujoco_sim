"""T8 目标报告（reporting）与单回合证据记录器的单元测试。

覆盖六项报告合同：递归 JSON 冻结/canonical 哈希、参数/实例身份哈希、
:class:`ObjectiveReport` 数据合同、:func:`build_objective_report` 诊断映射、
:class:`ObjectiveEvidenceRecorder` 生命周期，以及产物层导出入口。

测试全部自包含：用二次型 :class:`_QuadraticLocalCost` 与真实
:class:`PlanningObjective`/``ControlDifferencePenalty`` 组合，不依赖环境、
不推进仿真、不写文件。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.ilqt.objectives.core import PlanningObjective
from src.ilqt.objectives.factory import (
    DefaultObjectiveFactory,
)
from src.ilqt.objectives.factory import (
    build_objective as build_factory_objective,
)
from src.ilqt.objectives.penalties import ControlDifferencePenalty
from src.ilqt.objectives.reporting import (
    OPTIMIZATION_STATE_VALUES,
    ObjectiveEvidenceRecorder,
    ObjectiveReport,
    build_objective_report,
    canonical_json_bytes,
    freeze_report_value,
    instance_identity_hash,
    objective_report_to_mapping,
    parameter_identity_hash,
    sha256_hex,
)
from src.ilqt.objectives.types import (
    FrozenDict,
    ObjectiveBuildContext,
    ObjectiveInputs,
    ObjectiveInputSnapshot,
    ObjectiveSpec,
    TermDescriptor,
)
from src.ilqt.tube_types import HittingTube

_TERMINATION_OK = "stationarity"
_SHA256_LENGTH = 64
# 真实工厂装配夹具：与 tests/test_objective_factory.py 的基准设置保持一致。
_FACTORY_DT = 0.005
_FACTORY_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")


# ── 测试夹具 ──────────────────────────────────────────────────────────


class _QuadraticLocalCost:
    """二次型 LocalCost 假实现：权重由 ``params.c`` 语义化（用于参数漂移测试）。"""

    curvature_contract: str = "psd_local_model"

    def __init__(self, weight: float = 1.0, term_id: str = "joint_reference") -> None:
        self.weight = float(weight)
        self.term_id = term_id

    def running_cost(self, x: object, u: object, k: int) -> float:
        """局部运行代价 0.5*w*(x·x + u·u)。"""
        xa = np.asarray(x, dtype=np.float64)
        ua = np.asarray(u, dtype=np.float64)
        return 0.5 * self.weight * float(xa @ xa + ua @ ua)

    def running_derivatives(self, x: object, u: object, k: int) -> tuple[object, ...]:
        """局部运行代价的一/二阶导数。"""
        xa = np.asarray(x, dtype=np.float64)
        ua = np.asarray(u, dtype=np.float64)
        nx = int(xa.size)
        nu = int(ua.size)
        return (
            self.weight * xa,
            self.weight * ua,
            self.weight * np.eye(nx),
            np.zeros((nu, nx)),
            self.weight * np.eye(nu),
        )

    def terminal_cost(self, x: object) -> float:
        """终端代价 0.5*w*x·x。"""
        xa = np.asarray(x, dtype=np.float64)
        return 0.5 * self.weight * float(xa @ xa)

    def terminal_derivatives(self, x: object) -> tuple[object, ...]:
        """终端代价的一/二阶导数。"""
        xa = np.asarray(x, dtype=np.float64)
        return self.weight * xa, self.weight * np.eye(int(xa.size))

    def breakdown(self, X: object, U: object) -> dict[str, float]:
        """按项 ID 分解整条轨迹目标值。"""
        Xa = np.asarray(X, dtype=np.float64)
        Ua = np.asarray(U, dtype=np.float64)
        running = sum(
            self.running_cost(Xa[k], Ua[k], k) for k in range(int(Ua.shape[0]))
        )
        return {self.term_id: running + self.terminal_cost(Xa[-1])}

    def describe(self) -> tuple[TermDescriptor, ...]:
        """返回运行项与终端项两条描述。"""
        return (
            TermDescriptor(
                id=self.term_id,
                role="running",
                enabled=True,
                weight_values=(self.weight,),
                weight_shape=(1,),
                units="weighted_squared",
                gradient_method="analytical",
                hessian_method="analytical",
            ),
            TermDescriptor(
                id=f"{self.term_id}_terminal",
                role="terminal",
                enabled=True,
                weight_values=(self.weight,),
                weight_shape=(1,),
                units="weighted_squared",
                gradient_method="analytical",
                hessian_method="analytical",
            ),
        )


def _make_snapshot(
    *,
    role: str = "joint_reference",
    path: str = "/tmp/reference.json",
    raw: bytes = b'{"q": [0.0, 0.1]}',
) -> ObjectiveInputSnapshot:
    """构造合法输入快照（sha256 与 raw_bytes 一致）。"""
    return ObjectiveInputSnapshot(
        role=role,
        source_path=Path(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        raw_bytes=raw,
        data={},
    )


def _make_inputs(
    *,
    params: dict[str, object] | None = None,
    formula_version: str = "1.0",
    settings: dict[str, object] | None = None,
    sources: tuple[ObjectiveInputSnapshot, ...] = (),
    spec_id: str = "joint_reference",
    spec_version: int = 1,
) -> ObjectiveInputs:
    """构造合法 ObjectiveInputs（params 默认空映射）。"""
    spec = ObjectiveSpec(
        id=spec_id,
        params={} if params is None else params,
        spec_version=spec_version,
    )
    return ObjectiveInputs(
        spec=spec,
        formula_version=formula_version,
        settings={} if settings is None else settings,
        sources=sources,
    )


def _make_context(**overrides: object) -> ObjectiveBuildContext:
    """构造合法构建上下文（nx=2、nu=2、horizon=3 的最小轨迹窗口）。"""
    values: dict[str, object] = {
        "request_step": 4,
        "dt": 0.02,
        "horizon": 3,
        "horizon_full": 6,
        "nq": 2,
        "nx": 2,
        "nu": 2,
        "joint_names": ("j1", "j2"),
        "actuator_mode": "torque",
        "k_hit": 10,
        "x_current": np.array([0.1, -0.2]),
        "p_hit": np.array([0.3, 0.2, 0.1]),
        "v_hit": np.array([1.0, 0.0, 0.0]),
        "n_des": np.array([0.0, 0.0, 1.0]),
        "tube": None,
        "ablation_mode": "none",
        "limits": {"qdot_max": np.array([5.0, 5.0])},
    }
    # p_schedule 是 objectives-core 新增的必填 keyword-only 字段：终端权重
    # 调度使用未偏移击球目标（生产 p_hit_new），这里取与 p_hit 不同的可辨识值，
    # 保证测试覆盖"调度目标不是偏移后终端目标"的语义。
    if "p_schedule" in {field.name for field in dataclasses.fields(ObjectiveBuildContext)}:
        values.setdefault("p_schedule", np.array([0.35, -0.15, 0.25]))
    values.update(overrides)
    return ObjectiveBuildContext(**values)  # type: ignore[arg-type]


class _FactoryEnvStub:
    """真实工厂装配用的最小环境桩（维度/dt/臂状态/FK 读取合同）。

    A-P3 起工厂构建期会临时把环境摆到 ``context.x_current`` 再读取末端位置，
    因此本桩按 ``ee_pos + arm_state[:3]`` 计算 FK，并支持构建后恢复臂状态。
    """

    NQ = 6
    NX = 12
    NU = 6

    def __init__(self, *, ee_pos: tuple[float, float, float] = (3.0, 0.0, 0.0)) -> None:
        self._ee_pos = np.asarray(ee_pos, dtype=np.float64)
        self._arm_state = np.zeros(12, dtype=np.float64)

    @property
    def dt(self) -> float:
        return _FACTORY_DT

    def get_arm_state(self) -> np.ndarray:
        return self._arm_state.copy()

    def set_arm_state(self, x: np.ndarray) -> None:
        self._arm_state = np.array(x, dtype=np.float64, copy=True)

    def update_kinematics(self) -> None:
        """桩无需真实运动学缓存。"""

    def get_ee_pos(self) -> np.ndarray:
        return self._ee_pos + self._arm_state[:3].copy()

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64)

    def get_ee_jacp(self) -> np.ndarray:
        return np.zeros((3, 6), dtype=np.float64)

    def get_ee_jacr(self) -> np.ndarray:
        return np.zeros((3, 6), dtype=np.float64)

    def get_ee_normal(self) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _factory_settings() -> dict[str, object]:
    """构造真实工厂最小有效 settings（含 R 退火，供 E1 哈希回放）。"""
    return {
        "R": 1e-4,
        "normal_weight": 5e5,
        "Q_p_base": np.array([1e5, 1e5, 1e5], dtype=np.float64),
        "Q_v_base": np.array([4e2, 4e2, 4e2], dtype=np.float64),
        "terminal_schedule": {
            "Q_p_scale_far": 5.0,
            "Q_v_scale_far": 3.0,
            "Q_p_scale_near": 8.0,
            "Q_v_scale_near": 120.0,
            "sigmoid_center": 0.10,
            "sigmoid_width": 0.03,
        },
        "phases": {
            "far": {"Q_velocity": 20.001, "Q_control_difference": 0.1, "Q_acceleration": 0.0},
            "mid": {"Q_velocity": 40.002, "Q_control_difference": 0.2, "Q_acceleration": 0.0},
            "near": {"Q_velocity": 80.004, "Q_control_difference": 0.4, "Q_acceleration": 0.0},
        },
        "r_decay": {"use_r_decay": True, "ratio": 0.9},
    }


def _factory_inputs(settings: dict[str, object]) -> ObjectiveInputs:
    """经真实 DefaultObjectiveFactory.prepare 生成冻结输入事实。"""
    return DefaultObjectiveFactory().prepare(
        ObjectiveSpec(id="tennis_hit", params={}),
        dt=_FACTORY_DT,
        joint_names=_FACTORY_JOINT_NAMES,
        actuator_mode="torque",
        settings=settings,
        base_dir=Path("."),
    )


def _factory_context(
    horizon_full: int,
    *,
    horizon: int = 6,
    k_hit: int = 5,
    tube: object | None = None,
    ablation_mode: str = "none",
    p_schedule: np.ndarray | None = None,
    x_current: np.ndarray | None = None,
    limits: Mapping[str, object] | None = None,
) -> ObjectiveBuildContext:
    """构造与真实工厂 6 关节/12 维一致的构建上下文。

    ``x_current``/``limits`` 允许覆盖默认零状态与空限位，供 R2-E1 的
    “仅动态限位不同”身份反例复用同一套工厂夹具。
    """
    values: dict[str, object] = {
        "request_step": 4,
        "dt": _FACTORY_DT,
        "horizon": horizon,
        "horizon_full": horizon_full,
        "nq": 6,
        "nx": 12,
        "nu": 6,
        "joint_names": _FACTORY_JOINT_NAMES,
        "actuator_mode": "torque",
        "k_hit": k_hit,
        "x_current": (
            np.zeros(12, dtype=np.float64)
            if x_current is None
            else np.asarray(x_current, dtype=np.float64)
        ),
        "p_hit": np.array([1.0, 2.0, 3.0], dtype=np.float64),
        "v_hit": np.array([-1.8, 0.0, 0.0], dtype=np.float64),
        "n_des": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        "tube": tube,
        "ablation_mode": ablation_mode,
        "limits": {} if limits is None else limits,
    }
    # p_schedule（未偏移 p_hit_new）取与 p_hit 不同的可辨识值，验证调度语义。
    values["p_schedule"] = (
        np.array([1.5, 2.5, 3.5], dtype=np.float64)
        if p_schedule is None
        else np.asarray(p_schedule, dtype=np.float64)
    )
    return ObjectiveBuildContext(**values)  # type: ignore[arg-type]



def _make_tube(best_k: int = 0) -> HittingTube:
    """构造 2 候选的最小 HittingTube。"""
    candidates = np.array([1, 2])
    return HittingTube(
        k_candidates=candidates,
        p_racket_des=np.zeros((2, 3)),
        v_racket_des=np.zeros((2, 3)),
        n_racket_des=np.tile(np.array([0.0, 0.0, 1.0]), (2, 1)),
        p_ball=np.zeros((2, 3)),
        v_ball=np.zeros((2, 3)),
        weights=np.array([0.75, 0.25]),
        best_k=best_k,
    )


def _trajectory(n_steps: int = 3, nx: int = 2, nu: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """固定种子的状态/控制轨迹（测试稳定可复现）。"""
    rng = np.random.default_rng(7)
    return rng.normal(size=(n_steps + 1, nx)), rng.normal(size=(n_steps, nu))


def _term_rows(report: ObjectiveReport, role: str) -> list[dict[str, object]]:
    """按 role 过滤报告里的目标项行。"""
    return [dict(row) for row in report.terms if row["role"] == role]


def _assert_json_safe(value: object) -> None:
    """递归断言值是 JSON-safe 的纯 Python 树（无 ndarray/FrozenDict 之外的对象）。"""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        assert math.isfinite(value), f"非有限数值：{value!r}"
        return
    if isinstance(value, dict):
        for key, child in value.items():
            assert isinstance(key, str), f"非字符串键：{key!r}"
            _assert_json_safe(child)
        return
    if isinstance(value, list):
        for child in value:
            _assert_json_safe(child)
        return
    raise AssertionError(f"非 JSON-safe 类型：{type(value).__name__}")


# ── 1. 递归 JSON 冻结 / canonical 哈希 ────────────────────────────────


def test_freeze_report_value_accepts_json_tree_and_arrays() -> None:
    """允许 JSON 标量/容器与数值数组；数组转 shape/dtype/values 描述块。"""
    array = np.array([[1.0, 2.0], [3.0, 4.0]])
    frozen = freeze_report_value(
        {
            "array": array,
            "values": (1, 2.5),
            "flag": np.bool_(True),
            "count": np.int64(3),
            "none": None,
        },
        "payload",
    )
    assert isinstance(frozen, FrozenDict)
    assert frozen["array"] == {
        "shape": (2, 2),
        "dtype": "float64",
        "values": ((1.0, 2.0), (3.0, 4.0)),
    }
    assert frozen["values"] == (1, 2.5)
    assert frozen["flag"] is True
    assert frozen["count"] == 3
    assert frozen["none"] is None


def test_freeze_report_value_returns_detached_copies() -> None:
    """冻结结果是独立快照：修改原数组/原列表不影响冻结值。"""
    array = np.array([1.0, 2.0, 3.0])
    source = {"array": array, "nested": {"items": [1, 2]}}
    frozen = freeze_report_value(source, "payload")
    array[0] = 99.0
    source["nested"]["items"].append(3)
    assert frozen["array"]["values"] == (1.0, 2.0, 3.0)
    assert frozen["nested"] == {"items": (1, 2)}


def test_freeze_report_value_rejects_unsupported_objects() -> None:
    """拒绝 env/任意对象/callable/Path/bytes/set/object dtype。"""
    unsupported: list[object] = [
        SimpleNamespace(),
        lambda sample: sample,
        Path("/tmp/ref.json"),
        b"raw-bytes",
        {1, 2, 3},
        np.array(["a", "b"], dtype=object),
        {1: "non-string-key"},
        {"": "empty-key"},
    ]
    for value in unsupported:
        with pytest.raises((TypeError, ValueError)):
            freeze_report_value({"payload": value}, "payload")


def test_freeze_report_value_rejects_non_finite_numbers() -> None:
    """拒绝 NaN/Inf（报告只允许有限数值）。"""
    for value in (float("nan"), float("inf"), np.float64("nan"), np.float32("-inf")):
        with pytest.raises(ValueError, match="有限"):
            freeze_report_value({"payload": value}, "payload")


def test_canonical_json_bytes_is_sorted_compact_and_stable() -> None:
    """canonical 字节固定键排序、紧凑分隔，且与插入顺序无关。"""
    left = {"b": 2, "a": [1, {"y": True, "x": 1.5}]}
    right = {"a": [1, {"x": 1.5, "y": True}], "b": 2}
    assert canonical_json_bytes(left) == canonical_json_bytes(right)
    assert canonical_json_bytes(left) == b'{"a":[1,{"x":1.5,"y":true}],"b":2}'
    assert b" " not in canonical_json_bytes(left)
    assert json.loads(canonical_json_bytes(left)) == {
        "a": [1, {"x": 1.5, "y": True}],
        "b": 2,
    }


def test_sha256_hex_matches_canonical_bytes() -> None:
    """sha256_hex 等于 canonical JSON 字节的 SHA256 小写十六进制。"""
    value = {"a": [1, 2.5], "b": {"c": None}}
    digest = sha256_hex(value)
    assert len(digest) == _SHA256_LENGTH
    assert digest == hashlib.sha256(canonical_json_bytes(value)).hexdigest()
    assert int(digest, 16) >= 0


def test_canonical_json_bytes_rejects_nan() -> None:
    """canonical 编码拒绝 NaN（allow_nan=False）。"""
    with pytest.raises(ValueError):
        canonical_json_bytes({"x": [1.0, float("nan")]})


# ── 2. 身份哈希 ──────────────────────────────────────────────────────


def test_parameter_identity_hash_is_dict_order_independent() -> None:
    """params 字典插入顺序不同、内容相同 → 参数身份哈希相同。"""
    first = _make_inputs(params={"a": 1.0, "b": [1, 2]})
    second = _make_inputs(params={"b": [1, 2], "a": 1.0})
    assert parameter_identity_hash(first) == parameter_identity_hash(second)
    assert len(parameter_identity_hash(first) or "") == _SHA256_LENGTH


def test_parameter_identity_hash_changes_with_values() -> None:
    """params 值变化 → 参数身份哈希变化。"""
    base = _make_inputs(params={"c": 1.0})
    changed = _make_inputs(params={"c": 2.0})
    assert parameter_identity_hash(base) != parameter_identity_hash(changed)


def test_parameter_identity_hash_returns_none_without_inputs() -> None:
    """输入缺失时不伪造参数身份哈希。"""
    assert parameter_identity_hash(None) is None


def test_instance_identity_hash_changes_with_context_target_tube_policy_window() -> None:
    """实例哈希覆盖上下文/目标/Tube/策略/窗口，任一项变化都会改变哈希。"""
    inputs = _make_inputs()
    baseline = instance_identity_hash(inputs, _make_context())
    assert baseline is not None
    policy = {"far_plan_policy": "full", "solver_step_policy": "unified"}
    variants = [
        _make_context(request_step=5),
        _make_context(dt=0.01),
        _make_context(horizon=2),
        _make_context(actuator_mode="position"),
        _make_context(k_hit=11),
        _make_context(ablation_mode="tube_only"),
        _make_context(joint_names=("j2", "j1")),
        _make_context(p_hit=np.array([0.0, 0.0, 0.0])),
        _make_context(tube=_make_tube()),
        _make_context(tube=_make_tube(best_k=1)),
    ]
    for variant in variants:
        assert instance_identity_hash(inputs, variant) != baseline
    assert instance_identity_hash(inputs, _make_context(), policy=policy) != baseline
    windowed = instance_identity_hash(inputs, _make_context(), policy=policy, reference_window=1)
    assert windowed != instance_identity_hash(
        inputs, _make_context(), policy=policy, reference_window=2
    )


def test_instance_identity_hash_returns_none_when_context_or_inputs_missing() -> None:
    """inputs 或 context 缺失时不伪造实例身份哈希。"""
    assert instance_identity_hash(None, _make_context()) is None
    assert instance_identity_hash(_make_inputs(), None) is None


def test_instance_identity_hash_ignores_source_path() -> None:
    """同一内容换参考文件路径 → 实例/参数身份哈希不变。"""
    raw = b'{"reference": [0.0, 0.1]}'
    first = _make_inputs(sources=(_make_snapshot(path="/tmp/first/ref.json", raw=raw),))
    second = _make_inputs(sources=(_make_snapshot(path="/data/other/ref.json", raw=raw),))
    assert parameter_identity_hash(first) == parameter_identity_hash(second)
    assert instance_identity_hash(first, _make_context()) == instance_identity_hash(
        second, _make_context()
    )


def test_reference_summary_omits_paths_and_records_role_and_sha() -> None:
    """reference 摘要只含 role+sha256+window_start，不出现来源路径。"""
    raw = b'{"reference": [0.0, 0.1]}'
    inputs = _make_inputs(sources=(_make_snapshot(path="/secret/dir/ref.json", raw=raw),))
    context = _make_context()
    report = build_objective_report(inputs.spec, inputs, context, None, None, "not_run", None)
    expected = {"role": "joint_reference", "sha256": hashlib.sha256(raw).hexdigest()}
    assert [dict(source) for source in report.reference["sources"]] == [expected]
    assert report.reference["window_start"] == context.request_step
    assert report.reference["has_source"] is True
    serialized = json.dumps(report.to_mapping(), ensure_ascii=False)
    assert "/secret/dir/ref.json" not in serialized
    assert expected["sha256"] in serialized
    no_source = build_objective_report(None, _make_inputs(), context, None, None, "not_run", None)
    assert dict(no_source.reference) == {
        "sources": (),
        "window_start": None,
        "has_source": False,
    }


def test_parameter_change_updates_describe_terms_weights_and_identity() -> None:
    """仅 params.c 变化时 describe/身份哈希/报告 terms 权重都随之变化。"""
    low = _make_inputs(params={"c": 1.0})
    high = _make_inputs(params={"c": 4.0})
    assert json.dumps(low.describe(), sort_keys=True) != json.dumps(high.describe(), sort_keys=True)
    assert parameter_identity_hash(low) != parameter_identity_hash(high)
    context = _make_context()
    assert instance_identity_hash(low, context) != instance_identity_hash(high, context)
    diagnostics = {"usable": True, "converged": True, "termination": _TERMINATION_OK}
    low_report = build_objective_report(
        low.spec,
        low,
        context,
        PlanningObjective(_QuadraticLocalCost(weight=1.0)),
        diagnostics,
        "ok",
        None,
    )
    high_report = build_objective_report(
        high.spec,
        high,
        context,
        PlanningObjective(_QuadraticLocalCost(weight=4.0)),
        diagnostics,
        "ok",
        None,
    )
    low_running = _term_rows(low_report, "running")[0]
    high_running = _term_rows(high_report, "running")[0]
    assert low_running["weight_values"] == (1.0,)
    assert high_running["weight_values"] == (4.0,)
    assert low_report.parameter_identity_hash != high_report.parameter_identity_hash
    assert low_report.instance_identity_hash != high_report.instance_identity_hash


# ── 3. 报告构建与数值一致性 ──────────────────────────────────────────


def test_report_matches_objective_evaluate_and_breakdown() -> None:
    """报告 final_cost/分项与 objective.evaluate/breakdown 一致，且来自诊断。"""
    objective = PlanningObjective(_QuadraticLocalCost(weight=1.5))
    X, U = _trajectory()
    expected_cost = objective.evaluate(X, U)
    expected_breakdown = objective.breakdown(X, U)
    inputs = _make_inputs(params={"c": 1.5})
    context = _make_context()
    diagnostics = {
        "usable": True,
        "converged": True,
        "termination": _TERMINATION_OK,
        "stationarity_kind": "projected_gradient",
        "projected_gradient_norm": 1.0e-9,
        "backend": "python",
        "linearization": "analytical",
        "candidate_cost": expected_cost,
        "initial_cost": 3.0 * expected_cost,
        "final_cost": expected_cost,
        "cost_breakdown": expected_breakdown,
        "final_cost_breakdown": expected_breakdown,
        "descent_check": "backtracking",
    }
    report = build_objective_report(
        inputs.spec, inputs, context, objective, diagnostics, "ok", "收敛"
    )
    assert report.final_cost == pytest.approx(expected_cost)
    assert report.initial_cost == pytest.approx(3.0 * expected_cost)
    assert report.candidate_cost == pytest.approx(expected_cost)
    assert dict(report.cost_breakdown) == pytest.approx(expected_breakdown)
    assert dict(report.final_cost_breakdown) == pytest.approx(expected_breakdown)
    assert report.usable is True
    assert report.converged is True
    assert report.termination == _TERMINATION_OK
    assert report.stationarity_kind == "projected_gradient"
    assert report.projected_gradient_norm == pytest.approx(1.0e-9)
    assert report.descent_check == "backtracking"
    assert report.cost_scope == "solver_rollout"
    assert report.actual_backend == "python"
    assert report.optimization_state == "optimized"
    assert report.status == "ok"
    assert report.reason == "收敛"
    assert report.unknown_fields == ()


def test_report_accepts_solve_diagnostics_dataclass() -> None:
    """诊断既接受 Mapping 也接受真实 SolveDiagnostics 实例。"""
    from src.ilqt.solver import SolveDiagnostics

    diagnostics = SolveDiagnostics(
        usable=True,
        converged=True,
        termination=_TERMINATION_OK,
        stationarity_kind="projected_gradient",
        projected_gradient_norm=1.0e-10,
        backend="python",
        linearization="analytical",
        candidate_cost=0.5,
        candidate_accepted=True,
        descent_check="backtracking",
    )
    inputs = _make_inputs()
    report = build_objective_report(
        inputs.spec, inputs, _make_context(), None, diagnostics, "ok", None
    )
    assert report.usable is True
    assert report.converged is True
    assert report.termination == _TERMINATION_OK
    assert report.stationarity_kind == "projected_gradient"
    assert report.candidate_cost == pytest.approx(0.5)
    assert report.candidate_accepted is True
    assert report.actual_backend == "python"
    assert report.final_cost is None


def test_report_terms_and_effective_weights_match_local_cost_describe() -> None:
    """terms/effective_weights 由 local_cost.describe() 逐项生成并汇总。"""
    objective = PlanningObjective(_QuadraticLocalCost(weight=1.5))
    inputs = _make_inputs()
    report = build_objective_report(
        inputs.spec, inputs, _make_context(), objective, None, "not_run", None
    )
    assert [str(row["id"]) for row in report.terms] == [
        "joint_reference",
        "joint_reference_terminal",
    ]
    assert [str(row["role"]) for row in report.terms] == ["running", "terminal"]
    assert [bool(row["enabled"]) for row in report.terms] == [True, True]
    assert _term_rows(report, "running")[0]["weight_values"] == (1.5,)
    assert _term_rows(report, "terminal")[0]["weight_shape"] == (1,)
    assert dict(report.effective_weights["joint_reference"]) == {
        "enabled": True,
        "weight_values": (1.5,),
        "weight_shape": (1,),
    }
    assert report.gradient_methods == ("analytical",)
    assert report.hessian_methods == ("analytical",)
    assert report.curvature_contract == "psd_local_model"


def test_report_includes_control_difference_term_and_isotropic_weights() -> None:
    """控制差分项：各步各维一致标量权重可汇总为 weight_values=[scalar]。"""
    weights = np.stack([2.0 * np.eye(2) for _ in range(3)])
    objective = PlanningObjective(_QuadraticLocalCost(weight=1.0), ControlDifferencePenalty(weights))
    report = build_objective_report(
        None, _make_inputs(), _make_context(), objective, None, "not_run", None
    )
    rows = _term_rows(report, "control_difference")
    assert len(rows) == 1
    assert rows[0]["id"] == "control_difference"
    assert rows[0]["enabled"] is True
    assert rows[0]["weight_values"] == (2.0,)
    assert rows[0]["weight_shape"] == (3, 2, 2)
    assert report.effective_weights["control_difference"]["weight_values"] == (2.0,)
    # R2-E1 B：内置控制差分项必须声明真实精确导数方法（非 unknown）。
    assert report.gradient_methods == ("analytical", "analytic")
    definition = rows[0]["effective_definition"]
    assert isinstance(definition, Mapping)
    assert definition["weights_definition"] == "scalar_times_identity"
    assert float(definition["scalar_weight"]) == pytest.approx(2.0)
    assert definition["gradient_method"] == "analytic"
    assert definition["hessian_method"] == "analytic"


def test_report_control_difference_non_isotropic_weights_queryable_and_identity() -> None:
    """R2-E1 B 反例：非各向同性 W_du 成本变化必须改变实例身份且矩阵可查。

    同一局部二次目标/输入/上下文，仅把 ``ControlDifferencePenalty`` 的逐步
    权重从 ``diag(1,2)`` 改成 ``diag(2,3)``：真实总代价 8.0 → 10.0，
    实例身份哈希必须不同；报告中必须能读到完整矩阵与精确导数方法。
    """
    X = np.zeros((4, 2), dtype=np.float64)
    U = np.array(
        [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]], dtype=np.float64
    )
    weights_low = np.stack([np.diag([1.0, 2.0]) for _ in range(3)])
    weights_high = np.stack([np.diag([2.0, 3.0]) for _ in range(3)])
    objective_low = PlanningObjective(
        _QuadraticLocalCost(weight=1.0), ControlDifferencePenalty(weights_low)
    )
    objective_high = PlanningObjective(
        _QuadraticLocalCost(weight=1.0), ControlDifferencePenalty(weights_high)
    )
    assert objective_low.evaluate(X, U) == pytest.approx(8.0)
    assert objective_high.evaluate(X, U) == pytest.approx(10.0)

    hash_low = instance_identity_hash(
        _make_inputs(), _make_context(), objective=objective_low
    )
    hash_high = instance_identity_hash(
        _make_inputs(), _make_context(), objective=objective_high
    )
    # 修复前两者的真实成本不同但实例身份相同（R2-E1 缺陷）。
    assert hash_low != hash_high

    report_low = build_objective_report(
        None, _make_inputs(), _make_context(), objective_low, None, "not_run", None
    )
    report_high = build_objective_report(
        None, _make_inputs(), _make_context(), objective_high, None, "not_run", None
    )
    row_low = _term_rows(report_low, "control_difference")[0]
    row_high = _term_rows(report_high, "control_difference")[0]
    definition_low = row_low["effective_definition"]
    definition_high = row_high["effective_definition"]
    assert isinstance(definition_low, Mapping)
    assert isinstance(definition_high, Mapping)

    # 完整逐步矩阵内容可查（形状 + 展平值 + 嵌套矩阵 + 内容摘要）。
    expected_low = tuple(float(value) for value in weights_low.ravel())
    expected_high = tuple(float(value) for value in weights_high.ravel())
    assert tuple(float(value) for value in row_low["weight_values"]) == expected_low
    assert tuple(float(value) for value in row_high["weight_values"]) == expected_high
    assert row_low["weight_values"] != row_high["weight_values"]
    assert row_low["weight_shape"] == (3, 2, 2)
    assert definition_low["weights_definition"] == "per_step_matrix"
    # 完整逐步矩阵内容可查：嵌套 weights 逐步等于该步 diag 矩阵。
    nested_low = definition_low["weights"]
    assert len(nested_low) == 3
    for block_low in nested_low:
        rows_low = tuple(tuple(float(value) for value in row) for row in block_low)
        assert rows_low == ((1.0, 0.0), (0.0, 2.0))
    nested_high = definition_high["weights"]
    assert len(nested_high) == 3
    for block_high in nested_high:
        rows_high = tuple(tuple(float(value) for value in row) for row in block_high)
        assert rows_high == ((2.0, 0.0), (0.0, 3.0))
    flat_low = np.asarray(definition_low["weights"], dtype=np.float64).reshape(-1)
    flat_high = np.asarray(definition_high["weights"], dtype=np.float64).reshape(-1)
    assert tuple(float(value) for value in flat_low) == expected_low
    assert tuple(float(value) for value in flat_high) == expected_high
    assert definition_low["weights_shape"] == (3, 2, 2)
    assert len(str(definition_low["weights_sha256"])) == _SHA256_LENGTH
    assert definition_low["weights_sha256"] != definition_high["weights_sha256"]
    assert row_low["gradient_method"] == "analytic"
    assert row_low["hessian_method"] == "analytic"
    assert row_low["units"] == "quadratic_weight"
    _assert_json_safe(report_low.to_mapping())
    _assert_json_safe(report_high.to_mapping())

    zero_objective = PlanningObjective(
        _QuadraticLocalCost(weight=1.0),
        ControlDifferencePenalty(np.zeros((3, 2, 2))),
    )
    zero_report = build_objective_report(
        None, _make_inputs(), _make_context(), zero_objective, None, "not_run", None
    )
    assert _term_rows(zero_report, "control_difference")[0]["enabled"] is False


def test_build_without_inputs_or_context_marks_unknown_fields() -> None:
    """准备前失败（inputs/context/objective 全 None）不报错、不伪造事实。"""
    report = build_objective_report(None, None, None, None, None, "failed", "规划前失败")
    assert report.spec_id == ""
    assert report.spec_version is None
    assert report.formula_version is None
    assert report.parameter_identity_hash is None
    assert report.instance_identity_hash is None
    assert report.terms == ()
    assert report.curvature_contract == "unknown"
    assert {"spec_id", "spec_version", "formula_version", "terms", "diagnostics"} <= set(
        report.unknown_fields
    )
    assert len(set(report.unknown_fields)) == len(report.unknown_fields)
    assert report.optimization_state == "failed"
    assert report.status == "failed"
    assert report.reason == "规划前失败"
    _assert_json_safe(report.to_mapping())


def test_build_with_spec_only_does_not_fabricate_versions() -> None:
    """仅给 spec 时只填 spec 事实；formula/hash/context 保持 unknown。"""
    spec = ObjectiveSpec(id="joint_reference", params={"c": 1.0})
    report = build_objective_report(spec, None, None, None, None, "not_run", None)
    assert report.spec_id == "joint_reference"
    assert report.spec_version == 1
    assert report.formula_version is None
    assert report.parameter_identity_hash is None
    assert "formula_version" in report.unknown_fields
    assert "instance_identity_hash" in report.unknown_fields
    assert report.optimization_state == "not_run"


def test_build_missing_diagnostics_keeps_solver_facts_unknown() -> None:
    """诊断缺失时求解事实保持 None/0/unknown，并记入 unknown_fields。"""
    inputs = _make_inputs()
    report = build_objective_report(
        inputs.spec, inputs, _make_context(), PlanningObjective(_QuadraticLocalCost()), None, "failed", "error"
    )
    assert report.usable is None
    assert report.converged is None
    assert report.termination is None
    assert report.final_cost is None
    assert report.actual_backend == "unknown"
    assert report.requested_backend == "unknown"
    assert {"usable", "converged", "termination", "final_cost"} <= set(report.unknown_fields)
    assert report.optimization_state == "failed"


def test_optimization_state_derivation_table() -> None:
    """optimization_state 由 status/实际求解推导，不因 usable=False 改词。"""
    cases: tuple[tuple[str, dict[str, object] | None, str], ...] = (
        ("ok", {"usable": True}, "optimized"),
        ("degraded", {"usable": False}, "optimized"),
        ("optimized", {"usable": False, "converged": False}, "optimized"),
        ("not_run", None, "not_run"),
        ("failed", None, "failed"),
        ("unreachable", None, "not_run"),
        ("unreachable", {"usable": False}, "failed"),
        ("unreachable", {"usable": True, "termination": "iteration_budget"}, "failed"),
        ("weird", None, "unknown"),
    )
    for status, diagnostics, expected in cases:
        report = build_objective_report(None, None, None, None, diagnostics, status, None)
        assert report.optimization_state == expected, (status, report.optimization_state)
        assert report.optimization_state in OPTIMIZATION_STATE_VALUES
        assert report.status == status


def test_optimization_state_explicit_diagnostics_override() -> None:
    """诊断显式给 optimization_state 时以其为准（并做词表校验）。"""
    report = build_objective_report(
        None, None, None, None, {"optimization_state": "not_run"}, "ok", None
    )
    assert report.optimization_state == "not_run"
    with pytest.raises(ValueError, match="optimization_state"):
        build_objective_report(
            None, None, None, None, {"optimization_state": "bogus"}, "ok", None
        )


def test_optimization_state_rejects_invalid_vocabulary() -> None:
    """ObjectiveReport 构造期校验 optimization_state 词表。"""
    with pytest.raises(ValueError, match="optimization_state"):
        ObjectiveReport(optimization_state="bogus")
    report = ObjectiveReport(spec_id="joint_reference", status="ok", optimization_state="optimized")
    assert report.optimization_state == "optimized"


def test_report_defaults_keep_legacy_calls_working() -> None:
    """字段默认值保证旧调用（只传 spec_id）仍可用且 JSON-safe。"""
    report = ObjectiveReport(spec_id="joint_reference")
    mapping = report.to_mapping()
    assert mapping["schema_version"] == 1
    assert mapping["cost_scope"] == "solver_rollout"
    assert mapping["curvature_correction_norm_max"] == 0.0
    assert mapping["optimization_state"] == "unknown"
    assert mapping["terms"] == []
    assert mapping["cost_breakdown"] == {}
    assert len(mapping) >= 40
    _assert_json_safe(mapping)


def test_report_to_mapping_is_json_safe_deep_copy() -> None:
    """to_mapping 返回深拷贝：外部修改不影响报告，且不含 ndarray。"""
    terms = {"id": "joint_reference", "weight_values": np.array([1.0, 2.0])}
    report = ObjectiveReport(spec_id="joint_reference", terms=(terms,))
    first = report.to_mapping()
    assert first["terms"][0]["weight_values"] == {"shape": [2], "dtype": "float64", "values": [1.0, 2.0]}
    terms["id"] = "mutated"
    assert report.terms[0]["id"] == "joint_reference"
    first["terms"][0]["id"] = "changed"
    second = report.to_mapping()
    assert second["terms"][0]["id"] == "joint_reference"
    _assert_json_safe(first)
    _assert_json_safe(second)
    json.dumps(report.to_mapping(), allow_nan=False)


def test_objective_report_to_mapping_accepts_report_and_mapping() -> None:
    """产物层入口同时接受 ObjectiveReport 与已序列化 mapping。"""
    report = ObjectiveReport(spec_id="joint_reference", context={"dt": 0.02})
    first = objective_report_to_mapping(report)
    assert first == report.to_mapping()
    second = objective_report_to_mapping(first)
    second["spec_id"] = "changed"
    assert first["spec_id"] == "joint_reference"
    with pytest.raises(TypeError):
        objective_report_to_mapping(object())  # type: ignore[arg-type]


def test_report_extra_diagnostics_fields_are_passed_through() -> None:
    """mapping 诊断的额外键（backend/策略/初末值/后处理）按 contract 透传。"""
    diagnostics = {
        "usable": True,
        "converged": True,
        "termination": _TERMINATION_OK,
        "backend": "python",
        "requested_backend": "cpp",
        "actual_backend": "python",
        "backend_reason": "curvature_contract=general_symmetric",
        "far_plan_policy": "full",
        "solver_step_policy": "unified",
        "iterations_requested": 30,
        "initial_cost": 12.5,
        "final_cost": 4.0,
        "initial_cost_breakdown": {"joint_reference": 12.5},
        "final_cost_breakdown": {"joint_reference": 4.0},
        "control_origin": "planned",
        "solver_control_hash": "solver-hash",
        "installed_source_hash": "source-hash",
        "postprocess": {"kind": "clip"},
        "postprocess_cost": 0.25,
        "source_offset": 7,
        "cost_scope": "solver_rollout",
        "nominal_feasible": True,
        "feasibility_scope": "nominal",
        "clipped_steps": 1,
        "regularization_retries": 2,
        "candidate_cost": 4.0,
        "candidate_accepted": True,
        "linearization": "analytical",
        "descent_check": "backtracking",
        "acceptance_reason": "cost_decreased",
    }
    report = build_objective_report(
        None, _make_inputs(), _make_context(), None, diagnostics, "ok", None
    )
    assert report.requested_backend == "cpp"
    assert report.actual_backend == "python"
    assert report.backend_reason == "curvature_contract=general_symmetric"
    assert dict(report.policy) == {
        "far_plan_policy": "full",
        "solver_step_policy": "unified",
    }
    assert report.iterations_requested == 30
    assert report.initial_cost == pytest.approx(12.5)
    assert report.final_cost == pytest.approx(4.0)
    assert dict(report.initial_cost_breakdown) == pytest.approx({"joint_reference": 12.5})
    assert dict(report.final_cost_breakdown) == pytest.approx({"joint_reference": 4.0})
    assert report.control_origin == "planned"
    assert report.solver_control_hash == "solver-hash"
    assert report.installed_source_hash == "source-hash"
    assert dict(report.postprocess or {}) == {"kind": "clip"}
    assert report.postprocess_cost == pytest.approx(0.25)
    assert report.source_offset == 7
    assert report.cost_scope == "solver_rollout"
    assert report.nominal_feasible is True
    assert report.feasibility_scope == "nominal"
    assert report.clipped_steps == 1
    assert report.regularization_retries == 2
    assert report.candidate_accepted is True
    assert report.linearization == "analytical"
    assert report.acceptance_reason == "cost_decreased"
    assert dict(report.context)["dt"] == pytest.approx(0.02)
    json.dumps(report.to_mapping(), allow_nan=False)


def test_build_rejects_termination_outside_solver_vocabulary() -> None:
    """非空 termination 必须属于 solver.TERMINATION_VALUES。"""
    report = build_objective_report(
        None, None, None, None, {"termination": "iteration_budget"}, "ok", None
    )
    assert report.termination == "iteration_budget"
    with pytest.raises(ValueError, match="termination"):
        build_objective_report(None, None, None, None, {"termination": "bogus"}, "ok", None)


def test_build_rejects_invalid_diagnostics_type() -> None:
    """诊断既非 SolveDiagnostics 也非 Mapping → TypeError。"""
    with pytest.raises(TypeError, match="diagnostics"):
        build_objective_report(None, None, None, None, object(), "failed", None)  # type: ignore[arg-type]


# ── 4. 单回合证据记录器 ──────────────────────────────────────────────


def test_recorder_plan_attempt_and_accept_are_deep_copied() -> None:
    """record_plan_attempt/accept_plan 入口深拷贝：外部改 dict 不影响内部。"""
    recorder = ObjectiveEvidenceRecorder()
    attempt: dict[str, object] = {
        "plan_id": "p0",
        "request_step": 1,
        "outcome": "accepted",
        "objective_report": {"final_cost": 1.0},
    }
    recorder.record_plan_attempt(attempt)
    attempt["outcome"] = "rejected"
    attempt["objective_report"]["final_cost"] = 99.0  # type: ignore[index]
    accepted: dict[str, object] = {"plan_id": "p0", "accepted_prefix_len": 2}
    recorder.accept_plan(accepted)
    accepted["plan_id"] = "mutated"
    snapshot = recorder.snapshot()
    assert snapshot["schema_version"] == 1
    attempts = snapshot["plan_attempts"]
    assert isinstance(attempts, list)
    assert attempts[0]["outcome"] == "accepted"
    assert attempts[0]["objective_report"]["final_cost"] == 1.0
    accepted_plans = snapshot["accepted_plans"]
    assert isinstance(accepted_plans, list)
    assert accepted_plans[0]["plan_id"] == "p0"


def test_recorder_snapshot_is_independent_deep_copy() -> None:
    """snapshot 每次独立深拷贝：改返回值不影响内部与下一次快照。"""
    recorder = ObjectiveEvidenceRecorder()
    recorder.record_consumed({"k": 2, "u": [0.1, 0.2]})
    first = recorder.snapshot()
    second = recorder.snapshot()
    assert first == second
    consumed = first["consumed"]
    assert isinstance(consumed, list)
    consumed[0]["u"][0] = 9.0
    consumed.append({"injected": True})
    first["schema_version"] = 99
    fresh = recorder.snapshot()
    assert fresh["consumed"] == [{"k": 2, "u": [0.1, 0.2]}]
    assert fresh["schema_version"] == 1


def test_recorder_execution_lifecycle_ids_and_errors() -> None:
    """执行调用：call_id 从 0 自增，complete/fail 只允许一次且 id 必须存在。"""
    recorder = ObjectiveEvidenceRecorder()
    first_id = recorder.begin_execute({"u": [0.0, 0.0]})
    second_id = recorder.begin_execute({"u": [0.1, -0.1]})
    assert (first_id, second_id) == (0, 1)
    recorder.complete_execute(first_id)
    recorder.fail_execute(second_id, "RuntimeError", "执行失败")
    calls = recorder.snapshot()["execution_calls"]
    assert isinstance(calls, list)
    assert calls[0]["call_id"] == 0
    assert calls[0]["status"] == "completed"
    assert calls[0]["error_type"] is None
    assert calls[1]["call_id"] == 1
    assert calls[1]["status"] == "failed"
    assert calls[1]["error_type"] == "RuntimeError"
    assert calls[1]["error_message"] == "执行失败"
    with pytest.raises(ValueError):
        recorder.complete_execute(first_id)
    with pytest.raises(ValueError):
        recorder.fail_execute(second_id, "RuntimeError", "重复失败")
    with pytest.raises(KeyError):
        recorder.complete_execute(99)
    with pytest.raises(KeyError):
        recorder.fail_execute(99, "RuntimeError", "不存在")


def test_recorder_serializes_objective_report_values() -> None:
    """记录中的 ObjectiveReport 值序列化为 JSON-safe mapping。"""
    recorder = ObjectiveEvidenceRecorder()
    report = ObjectiveReport(spec_id="joint_reference", status="ok", usable=True)
    recorder.accept_plan({"plan_id": "p0", "objective_report": report})
    stored = recorder.snapshot()["accepted_plans"][0]["objective_report"]
    assert stored["spec_id"] == "joint_reference"
    assert stored["status"] == "ok"
    assert stored["usable"] is True
    _assert_json_safe(recorder.snapshot())


def test_recorder_rejects_non_mapping_records() -> None:
    """记录入口必须是 Mapping（拒绝 list/字符串等）。"""
    recorder = ObjectiveEvidenceRecorder()
    for bad in ([1, 2, 3], "not-a-mapping", 42, None):
        with pytest.raises(TypeError):
            recorder.record_plan_attempt(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            recorder.accept_plan(bad)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            recorder.begin_execute(bad)  # type: ignore[arg-type]


def test_recorder_snapshot_is_json_safe() -> None:
    """完整证据快照可 json.dumps(allow_nan=False)，无 ndarray。"""
    recorder = ObjectiveEvidenceRecorder()
    recorder.record_plan_attempt({"plan_id": "p0", "weights": np.array([0.5, 1.0])})
    recorder.begin_execute({"u": np.array([0.1, 0.2])})
    snapshot = recorder.snapshot()
    _assert_json_safe(snapshot)
    json.dumps(snapshot, allow_nan=False)


def test_dataclasses_asdict_works_for_downstream_consumers() -> None:
    """下游可直接 dataclasses.asdict(report)（FrozenDict 构造契约保持可用）。"""
    report = ObjectiveReport(
        spec_id="joint_reference",
        context={"dt": 0.02},
        terms=({"id": "joint_reference", "weight_values": (1.0,)},),
    )
    mapping = dataclasses.asdict(report)
    assert mapping["spec_id"] == "joint_reference"
    assert mapping["context"] == {"dt": 0.02}
    assert mapping["terms"][0]["weight_values"] == (1.0,)


# ── 5. R1 修复回归：E1 实例哈希 / E2 报告完整性 / E3 深冻结 / E8 诊断记录 ──


def test_instance_identity_hash_consumes_effective_schedule_and_horizon_full() -> None:
    """E1：仅 horizon_full 10→20 改变真实 R 调度时，实例哈希必须不同。"""
    settings = _factory_settings()
    inputs = _factory_inputs(settings)
    context_short = _factory_context(horizon_full=10)
    context_long = _factory_context(horizon_full=20)
    objective_short = build_factory_objective(inputs, context_short, _FactoryEnvStub())
    objective_long = build_factory_objective(inputs, context_long, _FactoryEnvStub())

    x = np.zeros(12, dtype=np.float64)
    u = np.ones(6, dtype=np.float64)
    k = 5
    cost_short = float(objective_short.local_cost.running_cost(x, u, k))
    cost_long = float(objective_long.local_cost.running_cost(x, u, k))
    # 审查反例的精确数值：同一组 Inputs/context（除 horizon_full）真实控制代价不同。
    assert cost_short == pytest.approx(0.0001111261475441022, rel=1e-12, abs=0.0)
    assert cost_long == pytest.approx(0.00019849509995556507, rel=1e-12, abs=0.0)

    hash_short = instance_identity_hash(
        inputs, context_short, policy=None, reference_window=4, objective=objective_short
    )
    hash_long = instance_identity_hash(
        inputs, context_long, policy=None, reference_window=4, objective=objective_long
    )
    assert hash_short is not None
    assert hash_long is not None
    assert hash_short != hash_long


def test_instance_identity_hash_consumes_declared_term_weights() -> None:
    """E1：context 完全相同时，目标声明权重不同也必须得到不同实例哈希。"""
    inputs = _make_inputs()
    context = _make_context()
    hash_one = instance_identity_hash(
        inputs, context, objective=PlanningObjective(_QuadraticLocalCost(weight=1.0))
    )
    hash_two = instance_identity_hash(
        inputs, context, objective=PlanningObjective(_QuadraticLocalCost(weight=2.0))
    )
    assert hash_one is not None
    assert hash_two is not None
    assert hash_one != hash_two


def test_report_lists_transition_terms_and_declared_production_weights() -> None:
    """E2：Q_acceleration>0 时报告含 transition 项；生产项权重/方法不得为空。"""
    settings = _factory_settings()
    phases = settings["phases"]
    assert isinstance(phases, dict)
    for phase in phases.values():
        assert isinstance(phase, dict)
        phase["Q_acceleration"] = 2.0
    inputs = _factory_inputs(settings)
    context = _factory_context(horizon_full=10)
    objective = build_factory_objective(inputs, context, _FactoryEnvStub())
    assert len(objective.transitions) == 1

    report = build_objective_report(
        inputs.spec, inputs, context, objective, None, "not_run", None
    )
    transition_rows = _term_rows(report, "transition")
    assert len(transition_rows) == 1
    transition_row = transition_rows[0]
    assert str(transition_row["id"]).startswith("transition:0:DiscreteAccelerationPenalty")
    # objcore 已按 T5 合同声明 describe(horizon)：报告必须采用声明值（严格）。
    describe = getattr(objective.transitions[0], "describe", None)
    assert callable(describe)
    declared = describe(6)
    assert tuple(float(v) for v in transition_row["weight_values"]) == tuple(
        float(v) for v in declared.weight_values
    )
    assert len(transition_row["weight_values"]) == 6 * 6 * 6
    assert transition_row["weight_shape"] == (6, 6, 6)
    assert transition_row["units"] == "acceleration^2"
    assert transition_row["gradient_method"] == "analytic"
    assert transition_row["hessian_method"] == "gauss_newton"
    assert transition_row["enabled"] is True
    assert (
        report.effective_weights["transition:0:DiscreteAccelerationPenalty"]["enabled"]
        is True
    )
    assert (
        len(
            report.effective_weights["transition:0:DiscreteAccelerationPenalty"][
                "weight_values"
            ]
        )
        == 6 * 6 * 6
    )

    control_rows = [row for row in report.terms if "ControlEffortTerm" in str(row["id"])]
    assert len(control_rows) == 1
    control_row = control_rows[0]
    assert len(control_row["weight_values"]) == 6 * 6
    assert control_row["weight_shape"] == (6, 6)
    assert control_row["units"] not in {"", "unknown", "未声明"}
    assert control_row["hessian_method"] == "analytic"

    velocity_rows = [row for row in report.terms if "JointVelocityTerm" in str(row["id"])]
    assert len(velocity_rows) == 1
    assert len(velocity_rows[0]["weight_values"]) == 1
    assert velocity_rows[0]["units"] not in {"", "unknown", "未声明"}

    terminal_rows = _term_rows(report, "terminal")
    assert len(terminal_rows) == 1
    assert len(terminal_rows[0]["weight_values"]) == 9 + 9 + 1
    assert terminal_rows[0]["hessian_method"] == "gauss_newton"

    # E2：每一项都必须声明完整描述字段（id/role/enabled/权重/单位/方法）。
    for row in report.terms:
        assert set(row) >= {
            "id",
            "role",
            "enabled",
            "weight_values",
            "weight_shape",
            "units",
            "gradient_method",
            "hessian_method",
        }
        assert str(row["id"])
        assert isinstance(row["enabled"], bool)
        assert str(row["units"])


def test_instance_identity_hash_consumes_schedule_target_via_effective_identity() -> None:
    """E1：仅 p_schedule 不同（终端调度有效权重不同）时实例哈希必须不同。"""
    settings = _factory_settings()
    inputs = _factory_inputs(settings)
    context_a = _factory_context(
        horizon_full=10, p_schedule=np.array([1.5, 2.5, 3.5])
    )
    context_b = _factory_context(
        horizon_full=10, p_schedule=np.array([2.5, 3.5, 4.5])
    )
    objective_a = build_factory_objective(inputs, context_a, _FactoryEnvStub())
    objective_b = build_factory_objective(inputs, context_b, _FactoryEnvStub())

    declared_a = objective_a.describe_effective()
    declared_b = objective_b.describe_effective()
    assert declared_a is not None and declared_b is not None
    assert declared_a["terminal_schedule"] != declared_b["terminal_schedule"]

    hash_a = instance_identity_hash(
        inputs, context_a, policy=None, reference_window=4, objective=objective_a
    )
    hash_b = instance_identity_hash(
        inputs, context_b, policy=None, reference_window=4, objective=objective_b
    )
    assert hash_a is not None and hash_b is not None
    assert hash_a != hash_b


def test_qdot_limit_effective_thresholds_enter_report_and_instance_identity() -> None:
    """R2-E1 A 反例：默认工厂的 QdotLimitTerm 有效阈值（ratio*limits.qdot_max）。

    同一输入/参数/目标/时间/维数/状态/策略，仅 ``context.limits.qdot_max``
    在 1.0 与 2.0 之间变化：六关节速度均为 3.0 时真实二次限位代价应为
    120.0 与 30.0。修复前代价变化但实例身份相同（阈值未声明）；
    修复后报告必须可查生效阈值，且实例身份哈希必须随之不同。
    """
    settings = _factory_settings()
    settings["Q_qdot_limit"] = 10.0
    settings["qdot_limit_ratio"] = 1.0
    inputs = _factory_inputs(settings)
    x_current = np.array([0.0] * 6 + [3.0] * 6, dtype=np.float64)
    costs: list[float] = []
    hashes: list[str] = []
    reported_thresholds: list[tuple[float, ...]] = []
    for qdot_max in (1.0, 2.0):
        context = _factory_context(
            horizon_full=10,
            x_current=x_current,
            limits={"qdot_max": np.full(6, qdot_max, dtype=np.float64)},
        )
        objective = build_factory_objective(inputs, context, _FactoryEnvStub())
        qdot_term = next(
            term
            for term in objective.local_cost.running_terms
            if type(term).__name__ == "QdotLimitTerm"
        )
        cost = float(qdot_term.running_cost(x_current, np.zeros(6), 0, None))
        costs.append(cost)
        hashes.append(
            str(instance_identity_hash(inputs, context, objective=objective))
        )

        report = build_objective_report(
            inputs.spec, inputs, context, objective, None, "not_run", None
        )
        row = next(
            dict(row)
            for row in report.terms
            if str(row["id"]).endswith(":QdotLimitTerm")
        )
        assert row["enabled"] is True
        assert tuple(float(v) for v in row["weight_values"]) == (10.0,)
        assert row["weight_shape"] == (1,)
        assert row["gradient_method"] == "analytic"
        assert row["hessian_method"] == "analytic"
        definition = row["effective_definition"]
        assert isinstance(definition, Mapping)
        assert definition["threshold_definition"] == "ratio_times_limit"
        assert float(definition["threshold_scale"]) == pytest.approx(1.0)
        assert float(definition["weight"]) == pytest.approx(10.0)
        thresholds = tuple(float(v) for v in definition["thresholds"])
        assert thresholds == (qdot_max,) * 6
        reported_thresholds.append(thresholds)

        facts = objective.describe_effective()["effective_weights"]["qdot_limit"]
        assert facts["enabled"] is True
        assert float(facts["weight"]) == pytest.approx(10.0)
        assert float(facts["ratio"]) == pytest.approx(1.0)
        assert tuple(float(v) for v in facts["raw_thresholds"]) == (qdot_max,) * 6
        assert tuple(float(v) for v in facts["thresholds"]) == (qdot_max,) * 6
        _assert_json_safe(report.to_mapping())

    assert costs == pytest.approx([120.0, 30.0])
    # 修复前两组真实代价不同但实例身份相同（阈值未进入身份）。
    assert hashes[0] != hashes[1]
    assert reported_thresholds == [(1.0,) * 6, (2.0,) * 6]


def test_report_reads_declared_tube_corridor_and_softmin_weights() -> None:
    """E2/M6：Tube corridor 与 softmin 终端项必须读声明权重，普通 hit 行不重复计入。"""
    settings = _factory_settings()
    settings["tube"] = {"softmin_beta": 7.0, "corridor_radius": 0.1}
    inputs = _factory_inputs(settings)
    tube = _make_tube(best_k=0)
    context = _factory_context(
        horizon_full=10,
        horizon=2,
        k_hit=0,
        tube=tube,
        ablation_mode="full",
    )
    objective = build_factory_objective(inputs, context, _FactoryEnvStub())
    assert type(objective.local_cost).__name__ == "TubeHittingCostWrapper"

    report = build_objective_report(
        inputs.spec, inputs, context, objective, None, "not_run", None
    )
    rows = {str(row["id"]): row for row in report.terms}

    corridor = rows["running:tube_corridor"]
    assert corridor["enabled"] is True
    assert len(corridor["weight_values"]) > 0
    assert corridor["weight_shape"] == (len(corridor["weight_values"]),)
    assert corridor["units"] == "m^-2"
    assert corridor["gradient_method"] == "analytic"
    assert corridor["hessian_method"] == "gauss_newton"

    softmin = rows["terminal:tube_softmin"]
    assert softmin["enabled"] is True
    assert len(softmin["weight_values"]) == 19
    assert softmin["weight_shape"] == (19,)
    assert softmin["gradient_method"] == "analytic"
    assert softmin["hessian_method"] == "gauss_newton"

    # M6：softmin 生效时普通击球终端行被剔除，避免与 softmin 重复计权。
    assert not any(
        str(row["id"]).endswith(":TerminalHitTerm") for row in report.terms
    )
    # 四种 Tube 消融都保留额外终端项与原始运行项：报告不得只剩 tube 两项。
    assert len(report.terms) > 2
    assert report.effective_weights["running:tube_corridor"]["enabled"] is True
    assert len(report.effective_weights["terminal:tube_softmin"]["weight_values"]) == 19


def test_report_maps_legacy_cost_breakdown_from_final_breakdown() -> None:
    """E2：旧 cost_breakdown 缺失时映射最终分项，不用空值掩盖已有分解。"""
    diagnostics: dict[str, object] = {
        "usable": True,
        "converged": True,
        "termination": _TERMINATION_OK,
        "initial_cost": 1.0,
        "final_cost": 2.5,
        "initial_cost_breakdown": {"joint_reference": 0.5},
        "final_cost_breakdown": {"joint_reference": 2.5},
    }
    inputs = _make_inputs()
    report = build_objective_report(
        inputs.spec, inputs, _make_context(), None, diagnostics, "ok", None
    )
    assert dict(report.cost_breakdown) == {"joint_reference": 2.5}
    assert dict(report.final_cost_breakdown) == {"joint_reference": 2.5}
    assert dict(report.initial_cost_breakdown) == {"joint_reference": 0.5}

    diagnostics["cost_breakdown"] = {"joint_reference": 9.0}
    explicit = build_objective_report(
        inputs.spec, inputs, _make_context(), None, diagnostics, "ok", None
    )
    assert dict(explicit.cost_breakdown) == {"joint_reference": 9.0}


def test_frozen_report_rejects_nested_mutations() -> None:
    """E3：内部冻结容器必须递归不可变（数组 values/嵌套序列不可原地修改）。"""
    frozen = freeze_report_value(
        {
            "array": np.array([[1.0, 2.0], [3.0, 4.0]]),
            "items": [1, {"x": [2, 3]}],
        },
        "payload",
    )
    assert frozen["array"]["shape"] == (2, 2)
    assert isinstance(frozen["array"]["values"], tuple)
    assert isinstance(frozen["array"]["values"][0], tuple)
    with pytest.raises(TypeError):
        frozen["array"]["values"][0][0] = 9.0  # type: ignore[index]
    with pytest.raises(TypeError):
        frozen["array"]["shape"][0] = 9  # type: ignore[index]
    with pytest.raises(TypeError):
        frozen["items"][0] = 9  # type: ignore[index]
    with pytest.raises(TypeError):
        frozen["items"][1]["x"][0] = 9  # type: ignore[index]

    objective = PlanningObjective(_QuadraticLocalCost(weight=0.4))
    report = build_objective_report(
        None, _make_inputs(), _make_context(), objective, None, "not_run", None
    )
    before_hash = report.instance_identity_hash
    assert isinstance(report.terms[0]["weight_values"], tuple)
    with pytest.raises(TypeError):
        report.terms[0]["weight_values"][0] = 999.0  # type: ignore[index]
    assert report.terms[0]["weight_values"] == (0.4,)
    assert report.instance_identity_hash == before_hash


def test_report_to_mapping_mutation_does_not_change_internal_state() -> None:
    """E3：to_mapping 返回深拷贝可变副本，改副本不影响报告内部与哈希。"""
    objective = PlanningObjective(_QuadraticLocalCost(weight=0.4))
    report = build_objective_report(
        None, _make_inputs(), _make_context(), objective, None, "not_run", None
    )
    before_hash = report.instance_identity_hash
    mapping = objective_report_to_mapping(report)
    mapping["terms"][0]["weight_values"][0] = 999.0
    mapping["terms"][0]["weight_shape"][0] = 99
    mapping["spec_id"] = "mutated"
    assert report.terms[0]["weight_values"] == (0.4,)
    assert report.terms[0]["weight_shape"] == (1,)
    assert report.spec_id == "joint_reference"
    assert report.instance_identity_hash == before_hash

    # 数组描述块来自可变副本，改它同样不影响内部冻结值。
    array_report = ObjectiveReport(
        spec_id="joint_reference",
        context={"values": np.array([1.0, 2.0])},
    )
    array_mapping = objective_report_to_mapping(array_report)
    array_mapping["context"]["values"]["values"][0] = 9.0
    assert array_report.context["values"]["values"] == (1.0, 2.0)


def test_recorder_records_diagnostics_entries_deep_copied() -> None:
    """E8：record_diagnostic 入口深拷贝；snapshot 的 diagnostics 段独立可改。"""
    recorder = ObjectiveEvidenceRecorder()
    empty = recorder.snapshot()
    assert set(empty) >= {
        "schema_version",
        "plan_attempts",
        "accepted_plans",
        "consumed",
        "execution_calls",
        "diagnostics",
    }
    assert empty["diagnostics"] == {"schema_version": 1, "entries": []}

    first: dict[str, object] = {
        "episode_step": 3,
        "call_status": "completed",
        "controller_u": [0.1, 0.2],
    }
    second = {"episode_step": 4, "call_status": "raised", "error_type": "RuntimeError"}
    recorder.record_diagnostic(first)
    recorder.record_diagnostic(second)
    first["call_status"] = "mutated"
    first["controller_u"].append(9.0)  # type: ignore[union-attr]

    snapshot = recorder.snapshot()
    diagnostics = snapshot["diagnostics"]
    assert isinstance(diagnostics, dict)
    assert diagnostics["schema_version"] == 1
    entries = diagnostics["entries"]
    assert isinstance(entries, list)
    assert [entry["episode_step"] for entry in entries] == [3, 4]
    assert entries[0]["call_status"] == "completed"
    assert entries[0]["controller_u"] == [0.1, 0.2]
    _assert_json_safe(snapshot)
    json.dumps(snapshot, allow_nan=False)

    entries[0]["controller_u"][0] = 99.0
    fresh = recorder.snapshot()["diagnostics"]["entries"]
    assert fresh[0]["controller_u"] == [0.1, 0.2]

    with pytest.raises(TypeError):
        recorder.record_diagnostic("not-a-mapping")  # type: ignore[arg-type]
