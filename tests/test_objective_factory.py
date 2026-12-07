"""目标工厂核心合同测试（T6-core，RED→GREEN）。

合同来源:
    .workflow/objective-refactor-v1/objective-refactor-plan.md Task6；
    .workflow/objective-refactor-v1/objective-refactor-design.md 第二阶段。

本文件只验证目标工厂的静态/动态契约，不接线 mpc_controller/replan_core：
    * ObjectiveSpec 规范化与早期错误（未知 ID/未知参数/缺失 reference_path/
      NaN/错误类型/不受支持的组合）；
    * ObjectiveInputs 是唯一事实来源：prepare 每回合恰一次、递归冻结、写保护、
      外部嵌套修改不影响、拒绝任意对象与 object 数组；
    * describe 幂等、字典顺序无关、路径变化不变量、内容 sha 变化即变；
    * 默认工厂与测试内自定义二次工厂互不影响，每次 __call__ 返回独占实例，
      不同 horizon 的 ControlDifferencePenalty 不共享缓冲；
    * 两个并发构建实例之间不存在共享可变缓冲。

测试内自定义二次目标只用于验证工厂可插拔性，不新增生产目标 ID。
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import types
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.ilqt.objectives import ControlDifferencePenalty, PlanningObjective
from src.ilqt.objectives.factory import (
    BUILTIN_OBJECTIVE_IDS,
    FORMULA_VERSION,
    DefaultObjectiveFactory,
    build_objective,
    normalize_objective_settings,
    normalize_objective_spec,
)
from src.ilqt.objectives.types import (
    F64,
    ObjectiveBuildContext,
    ObjectiveFactory,
    ObjectiveInputs,
    ObjectiveInputSnapshot,
    ObjectiveSpec,
    TermDescriptor,
    freeze_data_mapping,
    freeze_json_mapping,
)

_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)
_DT = 0.005
_NQ = 6
_NX = 12
_NU = 6


# ---------------------------------------------------------------------------
# 测试夹具：有效 settings（与生产 MPCConfig/TubeConfig 的已声明键一致）
# ---------------------------------------------------------------------------
def _base_settings() -> dict[str, Any]:
    """构造默认工厂允许的最小有效 settings（每次返回新字典/新数组）。"""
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
            "far": {
                "Q_velocity": 20.001,
                "Q_control_difference": 0.1,
                "Q_acceleration": 0.0,
            },
            "mid": {
                "Q_velocity": 40.002,
                "Q_control_difference": 0.2,
                "Q_acceleration": 0.0,
            },
            "near": {
                "Q_velocity": 80.004,
                "Q_control_difference": 0.4,
                "Q_acceleration": 0.0,
            },
        },
    }


def _scalar_settings() -> dict[str, Any]:
    """标量基底的 settings（无数组，便于直接比较冻结映射相等性）。"""
    settings = _base_settings()
    settings["Q_p_base"] = 1.0
    settings["Q_v_base"] = 1.0
    return settings


def _make_spec(*, objective_id: str = "tennis_hit", params: Mapping[str, Any] | None = None) -> ObjectiveSpec:
    """构造未规范化的 ObjectiveSpec（规范化由工厂负责）。"""
    return ObjectiveSpec(id=objective_id, params=dict(params or {}))


class _EnvStub:
    """最小规划环境桩：维度/dt/臂状态/FK 读取合同。

    说明：A-P3 起工厂构建期会临时把环境摆到 ``context.x_current`` 再读取
    末端位置，因此本桩按 ``ee_pos + arm_state[:3]`` 计算 FK，并在构建后
    恢复调用前臂状态（真实 RobotEnv 的 get_arm_state/set_arm_state 语义）。
    """

    NQ = _NQ
    NX = _NX
    NU = _NU

    def __init__(
        self,
        *,
        ee_pos: tuple[float, float, float] = (3.0, 0.0, 0.0),
        dt: float = _DT,
        arm_state: np.ndarray | None = None,
    ) -> None:
        self._ee_pos = np.asarray(ee_pos, dtype=np.float64)
        self._dt = float(dt)
        self._arm_state = (
            np.zeros(_NX, dtype=np.float64)
            if arm_state is None
            else np.array(arm_state, dtype=np.float64, copy=True)
        )

    @property
    def dt(self) -> float:
        return self._dt

    def get_arm_state(self) -> F64:
        """返回当前臂状态只读快照（构建期保存/恢复用）。"""
        return self._arm_state.copy()

    def set_arm_state(self, x: np.ndarray) -> None:
        """设置臂状态（工厂构建期临时摆位）。"""
        self._arm_state = np.array(x, dtype=np.float64, copy=True)

    def update_kinematics(self) -> None:
        """刷新运动学缓存（桩无需真实计算）。"""

    def get_ee_pos(self) -> F64:
        """末端位置 = 基准位置 + 臂状态前三维（供调度/终端项 FK 读取）。"""
        return self._ee_pos + self._arm_state[:3].copy()

    def get_ee_vel(self) -> F64:
        return np.zeros(3, dtype=np.float64)

    def get_ee_jacp(self) -> F64:
        return np.zeros((3, _NQ), dtype=np.float64)

    def get_ee_jacr(self) -> F64:
        return np.zeros((3, _NQ), dtype=np.float64)

    def get_ee_normal(self) -> F64:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)


class _BadDimEnv(_EnvStub):
    """维度与 context 不一致的环境桩（用于验证构建期丢字段防护）。"""

    NQ = _NQ + 1
    NX = _NX + 2
    NU = _NU + 1


def _make_context(
    *,
    request_step: int = 4,
    dt: float = _DT,
    horizon: int = 6,
    horizon_full: int = 10,
    nq: int = _NQ,
    nx: int = _NX,
    nu: int = _NU,
    joint_names: tuple[str, ...] = _JOINT_NAMES,
    actuator_mode: str = "torque",
    k_hit: int = 5,
    x_current: np.ndarray | None = None,
    p_hit: tuple[float, float, float] = (1.0, 2.0, 3.0),
    p_schedule: tuple[float, float, float] = (1.0, 2.0, 3.0),
    tube: object | None = None,
    ablation_mode: str = "none",
    limits: Mapping[str, Any] | None = None,
) -> ObjectiveBuildContext:
    """构造只读动态快照（字段值取自生产 do_replan 的语义）。

    ``p_schedule`` 是生产 replan 的 ``p_hit_new``（未加随挥偏移），与
    随挥偏移后的 ``p_hit`` 分开；终端权重调度使用 ``p_schedule``。
    """
    state = (
        np.zeros(nx, dtype=np.float64)
        if x_current is None
        else np.asarray(x_current, dtype=np.float64)
    )
    return ObjectiveBuildContext(
        request_step=request_step,
        dt=dt,
        horizon=horizon,
        horizon_full=horizon_full,
        nq=nq,
        nx=nx,
        nu=nu,
        joint_names=joint_names,
        actuator_mode=actuator_mode,
        k_hit=k_hit,
        x_current=state,
        p_hit=np.array(p_hit, dtype=np.float64),
        v_hit=np.array([-1.8, 0.0, 0.0], dtype=np.float64),
        n_des=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        p_schedule=np.array(p_schedule, dtype=np.float64),
        tube=tube,
        ablation_mode=ablation_mode,
        limits=dict(limits) if limits is not None else {},
    )


class _CountingFactory(DefaultObjectiveFactory):
    """统计 prepare 次数的默认工厂（验证每回合只 prepare 一次）。"""

    def __init__(self) -> None:
        self.prepare_calls = 0

    def prepare(self, spec: ObjectiveSpec, **kwargs: Any) -> ObjectiveInputs:  # type: ignore[override]
        self.prepare_calls += 1
        return super().prepare(spec, **kwargs)


def _prepare(
    factory: DefaultObjectiveFactory,
    spec: ObjectiveSpec,
    *,
    settings: Mapping[str, Any] | None = None,
    base_dir: Path | None = None,
    dt: float = _DT,
    joint_names: tuple[str, ...] = _JOINT_NAMES,
    actuator_mode: str = "torque",
) -> ObjectiveInputs:
    """便于测试的 prepare 包装（显式列出所有声明输入）。"""
    return factory.prepare(
        spec,
        dt=dt,
        joint_names=joint_names,
        actuator_mode=actuator_mode,
        settings=_base_settings() if settings is None else settings,
        base_dir=Path(".") if base_dir is None else base_dir,
    )


# ---------------------------------------------------------------------------
# ObjectiveSpec 规范化：早期错误与显式缺省值
# ---------------------------------------------------------------------------
def test_normalize_tennis_hit_defaults_and_idempotent() -> None:
    """tennis_hit 的 params 必须为空，规范化结果幂等且仍是冻结外壳。"""
    spec = _make_spec()
    normalized = normalize_objective_spec(spec)

    assert isinstance(normalized, ObjectiveSpec)
    assert normalized.id == "tennis_hit"
    assert dict(normalized.params) == {}
    assert normalized.spec_version == 1
    # 幂等：再次规范化不改变内容。
    assert normalize_objective_spec(normalized) == normalized
    # 返回的是新的冻结外壳，而不是同一个可变字典。
    with pytest.raises(TypeError):
        normalized.params["x"] = 1  # type: ignore[index]


def test_normalize_rejects_unknown_objective_id() -> None:
    """未知目标 ID 必须早期失败，并提示内置白名单与显式注入工厂。"""
    with pytest.raises(ValueError) as excinfo:
        normalize_objective_spec(_make_spec(objective_id="tennis_spin"))

    message = str(excinfo.value)
    assert "tennis_spin" in message
    for builtin_id in BUILTIN_OBJECTIVE_IDS:
        assert builtin_id in message
    # 研究入口只能通过显式注入自定义工厂扩展，不存在动态注册平台。
    assert "工厂" in message


def test_normalize_rejects_unknown_or_missing_parameters() -> None:
    """内置目标只接受自身声明参数，未知键与缺失必填键都应报错。"""
    with pytest.raises(ValueError) as excinfo:
        normalize_objective_spec(_make_spec(params={"unknown_key": 1.0}))
    assert "unknown_key" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        normalize_objective_spec(_make_spec(objective_id="tennis_joint_reference", params={}))
    assert "reference_path" in str(excinfo.value)

    with pytest.raises(ValueError) as excinfo:
        normalize_objective_spec(
            _make_spec(
                objective_id="tennis_joint_reference",
                params={"reference_path": "r.yaml", "unknown_weight": 2.0},
            )
        )
    assert "unknown_weight" in str(excinfo.value)


def test_objective_spec_rejects_nonfinite_and_bad_types() -> None:
    """ObjectiveSpec 构造即拒绝非有限值与错误类型（NaN/Inf 不允许进入目标）。"""
    with pytest.raises(ValueError):
        ObjectiveSpec(id="tennis_hit", params={"bad": float("nan")})
    with pytest.raises(ValueError):
        ObjectiveSpec(id="tennis_hit", params={"bad": float("inf")})
    with pytest.raises(TypeError):
        ObjectiveSpec(id=123, params={})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ObjectiveSpec(id="tennis_hit", params={}, spec_version=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ObjectiveSpec(id="tennis_hit", params=[("x", 1)])  # type: ignore[arg-type]


def test_normalize_rejects_bad_spec_version() -> None:
    """spec_version 当前只支持 1，其它版本必须明确报错而不是静默降级。"""
    spec = ObjectiveSpec(id="tennis_hit", params={}, spec_version=2)
    with pytest.raises(ValueError) as excinfo:
        normalize_objective_spec(spec)
    assert "spec_version" in str(excinfo.value)


def test_normalize_joint_reference_fills_explicit_defaults() -> None:
    """参考目标显式填充 reference_weight/terminal_reference_weight 缺省值。"""
    spec = _make_spec(
        objective_id="tennis_joint_reference",
        params={"reference_path": "refs/reference.yaml"},
    )
    normalized = normalize_objective_spec(spec)

    assert normalized.id == "tennis_joint_reference"
    assert dict(normalized.params) == {
        "reference_path": "refs/reference.yaml",
        "reference_weight": 1.0,
        "terminal_reference_weight": 0.0,
    }
    assert normalize_objective_spec(normalized) == normalized


@pytest.mark.parametrize(
    "params",
    [
        {"reference_path": "", "reference_weight": 1.0},
        {"reference_path": 3, "reference_weight": 1.0},
        {"reference_path": "r.yaml", "reference_weight": 0.0},
        {"reference_path": "r.yaml", "reference_weight": -1.0},
        {"reference_path": "r.yaml", "reference_weight": "1.0"},
        {"reference_path": "r.yaml", "reference_weight": True},
        {"reference_path": "r.yaml", "reference_weight": 1.0, "terminal_reference_weight": -0.5},
        {"reference_path": "r.yaml", "reference_weight": 1.0, "terminal_reference_weight": "0"},
    ],
)
def test_normalize_joint_reference_rejects_bad_parameters(params: Mapping[str, Any]) -> None:
    """参考目标参数类型/取值范围错误必须早失败（reference_weight>0、终端>=0）。"""
    with pytest.raises((TypeError, ValueError)):
        normalize_objective_spec(_make_spec(objective_id="tennis_joint_reference", params=params))


def test_normalize_rejects_non_objective_spec() -> None:
    """规范化入口只接受 ObjectiveSpec，防止配置层误传原始字典。"""
    with pytest.raises(TypeError):
        normalize_objective_spec({"id": "tennis_hit", "params": {}})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# settings 规范化：只允许已声明键，且冻结成只读映射
# ---------------------------------------------------------------------------
def test_normalize_settings_accepts_declared_keys_and_freezes() -> None:
    """声明的 settings 子集应被接受并冻结（数组只读、嵌套映射不可写）。"""
    settings = _base_settings()
    settings["Q_tcp_soft"] = 12.0
    settings["tcp_soft_ratio"] = 0.8
    settings["Q_qdot_limit"] = 3.0
    settings["qdot_limit_ratio"] = 0.7
    settings["tube"] = {"softmin_beta": 7.0, "corridor_radius": 0.1}

    normalized = normalize_objective_settings(settings)

    assert float(normalized["R"]) == pytest.approx(1e-4)
    assert normalized["phases"]["near"]["Q_velocity"] == pytest.approx(80.004)  # type: ignore[index]
    assert normalized["Q_p_base"].flags.writeable is False  # type: ignore[union-attr]
    assert normalized["Q_p_base"].shape == (3,)  # type: ignore[union-attr]
    with pytest.raises(TypeError):
        normalized["R"] = 2.0  # type: ignore[index]
    with pytest.raises(TypeError):
        normalized["phases"]["far"]["Q_velocity"] = 1.0  # type: ignore[index]


def test_normalize_settings_idempotent_with_scalar_bases() -> None:
    """标量 settings 规范化幂等，且结果可 JSON 序列化（不含数组）。"""
    normalized = normalize_objective_settings(_scalar_settings())
    again = normalize_objective_settings(normalized)

    assert again == normalized
    assert json.loads(json.dumps(normalized))["terminal_schedule"]["sigmoid_width"] == pytest.approx(0.03)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.__setitem__("unknown_key", 1.0),
        lambda s: s.__setitem__("robot", {}),
        lambda s: s.__setitem__("input_bindings", {}),
        lambda s: s.pop("R"),
        lambda s: s.pop("Q_p_base"),
        lambda s: s.pop("Q_v_base"),
        lambda s: s["terminal_schedule"].pop("sigmoid_width"),
        lambda s: s["phases"].pop("mid"),
        lambda s: s["phases"]["far"].__setitem__("Q_velocity", -1.0),
        lambda s: s["phases"]["far"].__setitem__("Q_velocity", float("nan")),
        lambda s: s["terminal_schedule"].__setitem__("sigmoid_width", 0.0),
        lambda s: s.__setitem__("Q_p_base", np.array([1.0, 2.0])),
        lambda s: s.__setitem__("Q_p_base", np.array([1, 2, 3], dtype=np.int32)),
        lambda s: s.__setitem__("Q_p_base", np.array([object(), object(), object()], dtype=object)),
        lambda s: s["phases"]["near"].__setitem__("Q_acceleration", "0"),
    ],
)
def test_normalize_settings_rejects_unknown_missing_or_invalid(mutate: Any) -> None:
    """未知键/保留键/缺失键/非有限值/负权重/错误形状或 dtype 必须报错。"""
    settings = _base_settings()
    mutate(settings)
    with pytest.raises((TypeError, ValueError)):
        normalize_objective_settings(settings)


# 旧 cost_config 入口的 Q_p_base 禁令随旧签名退休（Q_p_base 在现行 settings
# 中是合法必填键）；杜撰键与 Tube 拼写错仍由现行白名单拒绝，并保留原字段定位断言。
def test_normalize_settings_rejects_terminal_position_weight_alias() -> None:
    """旧 cost_config 杜撰键 terminal_position_weight 必须报错并定位字段名。"""
    settings = _base_settings()
    settings["terminal_position_weight"] = 100.0
    with pytest.raises(ValueError, match="terminal_position_weight"):
        normalize_objective_settings(settings)


def test_normalize_settings_rejects_tube_q_p_tub_typo() -> None:
    """TubeConfig 拼写错 tube.Q_p_tub 必须报错并定位字段路径。"""
    settings = _base_settings()
    settings["tube"] = {"Q_p_tub": 1.0}
    with pytest.raises(ValueError, match=r"tube.*Q_p_tub"):
        normalize_objective_settings(settings)


@pytest.mark.parametrize("key", ["Q_p_base", "Q_v_base"])
def test_normalize_settings_requires_explicit_terminal_bases(key: str) -> None:
    """缺失 Q_p_base/Q_v_base 必须报错并定位字段名（不静默零权重）。"""
    settings = _base_settings()
    settings.pop(key)
    with pytest.raises(ValueError, match=key):
        normalize_objective_settings(settings)


# ---------------------------------------------------------------------------
# prepare / Inputs：每回合一次、冻结、来源快照
# ---------------------------------------------------------------------------
def test_prepare_injects_robot_identity_and_declared_facts() -> None:
    """prepare 把规划配置身份注入 settings，并显式写 formula_version='2'。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec(), settings=_scalar_settings())

    assert isinstance(inputs, ObjectiveInputs)
    assert inputs.formula_version == FORMULA_VERSION == "2"
    assert inputs.spec.params == {}
    robot = inputs.settings["robot"]
    assert robot["dt"] == pytest.approx(_DT)  # type: ignore[index]
    assert tuple(robot["joint_names"]) == _JOINT_NAMES  # type: ignore[index]
    assert robot["actuator_mode"] == "torque"  # type: ignore[index]
    assert "reference_path" not in inputs.settings.get("input_bindings", {})  # type: ignore[union-attr]

    described = inputs.describe()
    assert described["id"] == "tennis_hit"
    assert described["formula_version"] == "2"
    assert json.dumps(described, sort_keys=True)


def test_prepare_freezes_nested_and_is_immune_to_external_mutation() -> None:
    """prepare 之后修改调用方字典/数组，不得影响本轮 Inputs 事实。"""
    settings = _base_settings()
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec(), settings=settings)

    # 外部嵌套修改。
    settings["phases"]["far"]["Q_velocity"] = 999.0
    settings["Q_p_base"][0] = 999.0
    settings["terminal_schedule"]["sigmoid_width"] = 1.0

    assert inputs.settings["phases"]["far"]["Q_velocity"] == pytest.approx(20.001)  # type: ignore[index]
    assert float(inputs.settings["Q_p_base"][0]) == pytest.approx(1e5)  # type: ignore[index]
    assert inputs.settings["Q_p_base"].flags.writeable is False  # type: ignore[union-attr]
    assert inputs.settings["phases"]["far"]["Q_velocity"] != 999.0  # type: ignore[index]


@pytest.mark.parametrize(
    "payload",
    [
        {"R": object()},
        {"R": lambda: 0.0},
        {"Q_p_base": np.array([object(), 1.0, 2.0], dtype=object)},
        {"Q_p_base": np.array([1.0, 2.0, 3.0], dtype=np.float32)},
    ],
)
def test_prepare_rejects_unsupported_settings_payloads(payload: Mapping[str, Any]) -> None:
    """settings 拒绝任意对象/callable/object 数组/非 float64 数组。"""
    settings = _base_settings()
    settings.update(payload)
    with pytest.raises((TypeError, ValueError)):
        _prepare(DefaultObjectiveFactory(), _make_spec(), settings=settings)


def test_freeze_data_mapping_rejects_object_array_directly() -> None:
    """冻结工具本身必须拒绝 object 数组（不依赖工厂路径）。"""
    with pytest.raises(TypeError):
        freeze_data_mapping({"x": np.array([object()], dtype=object)}, name="settings")
    with pytest.raises(TypeError):
        freeze_data_mapping({"x": np.array([1.0], dtype=np.float64), "y": {"fn": lambda: 1}}, name="settings")
    frozen = freeze_data_mapping({"x": np.array([1.0, 2.0], dtype=np.float64)}, name="settings")
    assert frozen["x"].flags.writeable is False  # type: ignore[union-attr]
    # numpy 只读数组赋值抛 ValueError（不是自定义 TypeError），同样达到写保护目的。
    with pytest.raises((TypeError, ValueError)):
        frozen["x"][0] = 3.0  # type: ignore[index]


def test_describe_idempotent_order_insensitive_and_path_free() -> None:
    """describe 是唯一事实来源：幂等、键顺序无关、路径不进数学身份。"""
    raw = b"schema_version: 1\ndt: 0.005\n"
    sha = hashlib.sha256(raw).hexdigest()

    def build(params: Mapping[str, Any], settings: Mapping[str, Any], path: Path) -> ObjectiveInputs:
        spec = ObjectiveSpec(id="custom_probe", params=params)
        snapshot = ObjectiveInputSnapshot(
            role="probe",
            source_path=path,
            sha256=sha,
            raw_bytes=raw,
            data={"dt": _DT},
        )
        frozen_settings = freeze_json_mapping(settings, name="settings")
        return ObjectiveInputs(
            spec=spec,
            formula_version="test-1",
            settings=frozen_settings,
            sources=(snapshot,),
        )

    first = build({"alpha": 1.0, "beta": 2.0}, {"R": 1.0, "phases": {"far": 1}}, Path("/tmp/a/ref.yaml"))
    second = build(
        {"beta": 2.0, "alpha": 1.0},
        {"phases": {"far": 1}, "R": 1.0},
        Path("/tmp/other/place/ref.yaml"),
    )

    assert first.describe() == first.describe()
    assert first.describe() == second.describe()
    assert json.dumps(first.describe(), sort_keys=True) == json.dumps(second.describe(), sort_keys=True)
    assert "ref.yaml" not in json.dumps(first.describe())
    assert first.describe()["sources"] == ({"role": "probe", "sha256": sha},)


def test_describe_changes_when_source_content_changes() -> None:
    """声明输入内容 sha 变化时，describe 的语义身份必须变化。"""
    spec = ObjectiveSpec(id="tennis_joint_reference", params={"reference_path": "ref.yaml"})
    settings = freeze_json_mapping(
        {"input_bindings": {"reference_path": "joint_reference"}},
        name="settings",
    )

    def snapshot(raw: bytes) -> ObjectiveInputSnapshot:
        return ObjectiveInputSnapshot(
            role="joint_reference",
            source_path=Path("/tmp/ref.yaml"),
            sha256=hashlib.sha256(raw).hexdigest(),
            raw_bytes=raw,
            data={"dt": _DT},
        )

    first = ObjectiveInputs(
        spec=spec,
        formula_version="2",
        settings=settings,
        sources=(snapshot(b"v1"),),
    )
    second = ObjectiveInputs(
        spec=spec,
        formula_version="2",
        settings=settings,
        sources=(snapshot(b"v2"),),
    )

    assert first.describe() != second.describe()
    described_params = first.describe()["params"]
    assert described_params["reference_path"]["role"] == "joint_reference"  # type: ignore[index]
    assert described_params["reference_path"]["sha256"] == hashlib.sha256(b"v1").hexdigest()  # type: ignore[index]


def _install_fake_reference_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    raw_bytes: bytes,
    data: Mapping[str, Any],
    captured_paths: list[Path] | None = None,
) -> None:
    """注入假 reference 模块，验证工厂的惰性导入契约（不复制 T7 实现）。"""
    module = types.ModuleType("src.ilqt.objectives.reference")

    def load_joint_reference(path: Path) -> ObjectiveInputSnapshot:
        resolved = Path(path)
        if captured_paths is not None:
            captured_paths.append(resolved)
        return ObjectiveInputSnapshot(
            role="joint_reference",
            source_path=resolved,
            sha256=hashlib.sha256(raw_bytes).hexdigest(),
            raw_bytes=raw_bytes,
            data=dict(data),
        )

    module.load_joint_reference = load_joint_reference  # type: ignore[attr-defined]
    module.JOINT_REFERENCE_ROLE = "joint_reference"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "src.ilqt.objectives.reference", module)


def test_prepare_joint_reference_uses_lazy_loader_and_resolves_path(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """参考目标 prepare 只读一次声明文件：路径按 base_dir 解析，仅来源保留路径。"""
    raw = b"schema_version: 1\ndt: 0.005\njoint_names: [joint1]\n"
    captured: list[Path] = []
    _install_fake_reference_module(
        monkeypatch,
        raw_bytes=raw,
        data={"schema_version": 1, "dt": _DT, "joint_names": list(_JOINT_NAMES)},
        captured_paths=captured,
    )
    spec = _make_spec(
        objective_id="tennis_joint_reference",
        params={"reference_path": "refs/reference.yaml", "reference_weight": 2.0},
    )
    inputs = _prepare(DefaultObjectiveFactory(), spec, base_dir=tmp_path)

    expected = (tmp_path / "refs" / "reference.yaml").resolve()
    assert captured == [expected]
    assert len(inputs.sources) == 1
    source = inputs.sources[0]
    assert source.role == "joint_reference"
    assert source.sha256 == hashlib.sha256(raw).hexdigest()
    assert source.source_path == expected
    assert inputs.settings["input_bindings"]["reference_path"] == "joint_reference"  # type: ignore[index]

    described = inputs.describe()
    assert "refs/reference.yaml" not in json.dumps(described)
    assert described["params"]["reference_path"] == {
        "role": "joint_reference",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }  # type: ignore[index]


def test_prepare_joint_reference_missing_module_gives_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T7 的 reference.py 尚未落地时，prepare 必须给出明确错误而非静默降级。"""
    monkeypatch.setitem(sys.modules, "src.ilqt.objectives.reference", None)
    spec = _make_spec(
        objective_id="tennis_joint_reference",
        params={"reference_path": "r.yaml", "reference_weight": 1.0},
    )
    with pytest.raises(RuntimeError) as excinfo:
        _prepare(DefaultObjectiveFactory(), spec)
    message = str(excinfo.value)
    assert "reference" in message
    assert "T7" in message or "reference.py" in message


def test_prepare_once_then_build_twice_does_not_reprepare() -> None:
    """工厂不缓存回合，但同一回合的 Inputs 只 prepare 一次。"""
    factory = _CountingFactory()
    inputs = _prepare(factory, _make_spec())
    assert factory.prepare_calls == 1

    ctx_a = _make_context(horizon=5)
    ctx_b = _make_context(horizon=7)
    obj_a = factory(inputs, ctx_a, _EnvStub())
    obj_b = factory(inputs, ctx_b, _EnvStub())

    assert factory.prepare_calls == 1
    assert obj_a is not obj_b
    # __call__ 不重新准备输入事实。
    assert inputs.describe() == inputs.describe()


def test_same_factory_prepares_independent_episodes() -> None:
    """同一无状态工厂实例可服务多个回合：每次 prepare 产出独立 Inputs。"""
    factory = _CountingFactory()
    first = _prepare(factory, _make_spec(), settings=_scalar_settings())
    second_settings = _scalar_settings()
    second_settings["R"] = 2e-4
    second = _prepare(factory, _make_spec(), settings=second_settings)

    assert factory.prepare_calls == 2
    assert first is not second
    assert float(first.settings["R"]) == pytest.approx(1e-4)
    assert float(second.settings["R"]) == pytest.approx(2e-4)
    assert first.describe() != second.describe()


# ---------------------------------------------------------------------------
# 默认构建函数：PlanningObjective 装配与动态一致性校验
# ---------------------------------------------------------------------------
def test_build_returns_fresh_objective_per_call_with_requested_horizon() -> None:
    """每次 __call__ 返回独占目标，ControlDifferencePenalty 的 horizon 跟随请求。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())

    ctx_a = _make_context(horizon=5)
    ctx_b = _make_context(horizon=7)
    obj_a = build_objective(inputs, ctx_a, _EnvStub())
    obj_b = build_objective(inputs, ctx_b, _EnvStub())

    assert isinstance(obj_a, PlanningObjective)
    assert obj_a is not obj_b
    assert isinstance(obj_a.control_difference, ControlDifferencePenalty)
    assert obj_a.control_difference.horizon == 5
    assert obj_b.control_difference.horizon == 7
    assert obj_a.local_cost is not obj_b.local_cost
    assert type(obj_a.local_cost).__name__ == "CompositeCost"

    requirements = obj_a.requirements(ctx_a.horizon)
    assert requirements.needs_control_augmentation is True
    assert requirements.supports_cpp is False
    assert requirements.curvature_contract == "psd_local_model"


def test_build_selects_phase_weights_from_k_hit() -> None:
    """阶段权重按 k_hit 从 settings.phases 选择（far>50、mid>20、否则 near）。

    同时锁定 JointVelocityTerm 接线：far/mid 速度权重 20.001/40.002，far 的
    控制差分项 active 且无 transition、击球终端显式；near 零速度权重不装配
    该项（零项不要求占列表槽位）。
    """
    from src.ilqt.cost_terms import JointVelocityTerm

    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())

    def phase_weight(k_hit: int) -> float:
        objective = build_objective(inputs, _make_context(k_hit=k_hit), _EnvStub())
        assert isinstance(objective.control_difference, ControlDifferencePenalty)
        return float(objective.control_difference.weights[1, 0, 0])

    assert phase_weight(60) == pytest.approx(0.1)
    assert phase_weight(30) == pytest.approx(0.2)
    assert phase_weight(5) == pytest.approx(0.4)

    def velocity_weight(k_hit: int) -> float:
        objective = build_objective(inputs, _make_context(k_hit=k_hit), _EnvStub())
        terms = [
            t
            for t in objective.local_cost.running_terms
            if isinstance(t, JointVelocityTerm)
        ]
        assert len(terms) == 1
        return float(terms[0].Q_velocity)

    assert velocity_weight(60) == pytest.approx(20.001)
    assert velocity_weight(30) == pytest.approx(40.002)

    far_ctx = _make_context(k_hit=60)
    far_objective = build_objective(inputs, far_ctx, _EnvStub())
    assert far_objective.control_difference is not None
    assert far_objective.control_difference.is_active(far_ctx.horizon) is True
    assert far_objective.transitions == ()
    assert far_objective.local_cost.hit_term is not None

    near_zero_settings = _base_settings()
    near_zero_settings["phases"]["near"]["Q_velocity"] = 0.0
    inputs_near_zero = _prepare(factory, _make_spec(), settings=near_zero_settings)
    near_zero = build_objective(
        inputs_near_zero, _make_context(k_hit=20), _EnvStub()
    )
    assert not any(
        isinstance(t, JointVelocityTerm) for t in near_zero.local_cost.running_terms
    )


def test_build_phase_selection_keeps_legacy_smoothness_fixture_values() -> None:
    """旧 T4 夹具的 far/mid/near 阶段语义在目标工厂路径下等价保留。

    承接旧 ``test_build_terms_selects_phase_velocity_weight`` 的夹具数值：
    far/mid/near 的 Q_du 分别为 0.001/0.002/0，Q_velocity 分别为
    20.001/40.002/0；零权重阶段不装配对应项（不占列表槽位），far 控制差分
    激活且无 transition，击球终端显式。这里只锁定原值与装配语义，不复制旧
    工厂实现，也不通过调参求绿。
    """
    from src.ilqt.cost_terms import JointVelocityTerm

    settings = _base_settings()
    settings["phases"] = {
        "far": {
            "Q_velocity": 20.001,
            "Q_control_difference": 0.001,
            "Q_acceleration": 0.0,
        },
        "mid": {
            "Q_velocity": 40.002,
            "Q_control_difference": 0.002,
            "Q_acceleration": 0.0,
        },
        "near": {
            "Q_velocity": 0.0,
            "Q_control_difference": 0.0,
            "Q_acceleration": 0.0,
        },
    }
    inputs = _prepare(DefaultObjectiveFactory(), _make_spec(), settings=settings)

    cases: tuple[tuple[int, float | None, float | None], ...] = (
        (60, 20.001, 0.001),
        (30, 40.002, 0.002),
        (20, None, None),
    )
    for k_hit, velocity, control_difference in cases:
        objective = build_objective(inputs, _make_context(k_hit=k_hit), _EnvStub())
        velocity_terms = [
            term
            for term in objective.local_cost.running_terms
            if isinstance(term, JointVelocityTerm)
        ]
        if velocity is None:
            assert velocity_terms == []
            assert objective.control_difference is None
        else:
            assert len(velocity_terms) == 1
            assert float(velocity_terms[0].Q_velocity) == pytest.approx(velocity)
            assert isinstance(objective.control_difference, ControlDifferencePenalty)
            assert float(
                objective.control_difference.weights[1, 0, 0]
            ) == pytest.approx(control_difference)
            assert objective.control_difference.is_active(3) is True
        assert objective.transitions == ()
        assert objective.local_cost.hit_term is not None


def _arm_state(*first: float) -> np.ndarray:
    """构造臂状态向量：前 ``len(first)`` 维为给定值，其余为 0。"""
    state = np.zeros(_NX, dtype=np.float64)
    state[: len(first)] = np.asarray(first, dtype=np.float64)
    return state


def _schedule_scales(pos_err: float) -> tuple[float, float]:
    """按冻结的 sigmoid 调度公式手算 Q_p/Q_v 缩放（与旧 replan_core 同式）。"""
    sigmoid = 1.0 / (1.0 + math.exp(-((pos_err - 0.10) / 0.03)))
    q_p_scale = 8.0 + (5.0 - 8.0) * sigmoid
    q_v_scale = 120.0 + (3.0 - 120.0) * sigmoid
    return q_p_scale, q_v_scale


def test_build_terminal_schedule_uses_fk_of_x_current_and_p_schedule() -> None:
    """A-P3：终端调度距离为 ||FK(x_current) - context.p_schedule||。

    旧断言锁定的是 A-P3 审查指出的错误行为：直接读取调用前 env 残留的
    ``get_ee_pos()``，并以随挥偏移后的 ``context.p_hit`` 为目标。按批准语义，
    工厂必须先按 ``context.x_current`` 临时摆位环境，取 FK 末端位置，再对
    生产 replan 的 ``p_schedule``（未偏移的 ``p_hit_new``）计算距离。本测试
    保留 near/far 两段 sigmoid 的精确数值断言。
    """
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())

    # 远段：x_current 使 FK 末端位于 (20,0,0)，与 p_schedule=(1,2,3) 距离远。
    far_ctx = _make_context(x_current=_arm_state(17.0, 0.0, 0.0))
    far_pos_err = float(np.linalg.norm(np.array([20.0, 0.0, 0.0]) - far_ctx.p_schedule))
    far_q_p_scale, far_q_v_scale = _schedule_scales(far_pos_err)
    far_objective = build_objective(inputs, far_ctx, _EnvStub())
    far_q_p = np.asarray(far_objective.local_cost.Q_p)  # type: ignore[attr-defined]
    far_q_v = np.asarray(far_objective.local_cost.Q_v)  # type: ignore[attr-defined]
    assert np.allclose(far_q_p, far_q_p_scale * np.eye(3) * 1e5, rtol=1e-9, atol=0.0)
    assert np.allclose(far_q_v, far_q_v_scale * np.eye(3) * 4e2, rtol=1e-9, atol=0.0)

    # 近段：FK 末端与 p_schedule 重合 → 距离 0，s=1/(1+exp(center/width))。
    near_ctx = _make_context(x_current=_arm_state(-2.0, 2.0, 3.0))
    near_q_p_scale, near_q_v_scale = _schedule_scales(0.0)
    near_objective = build_objective(inputs, near_ctx, _EnvStub())
    near_q_p = np.asarray(near_objective.local_cost.Q_p)  # type: ignore[attr-defined]
    near_q_v = np.asarray(near_objective.local_cost.Q_v)  # type: ignore[attr-defined]
    assert np.allclose(near_q_p, near_q_p_scale * np.eye(3) * 1e5, rtol=1e-9, atol=0.0)
    assert np.allclose(near_q_v, near_q_v_scale * np.eye(3) * 4e2, rtol=1e-9, atol=0.0)

    # 终端击打目标/法向来自 context，而不是 controller 私有状态。
    assert np.allclose(np.asarray(near_objective.local_cost.p_hit), near_ctx.p_hit)  # type: ignore[attr-defined]
    assert np.allclose(np.asarray(near_objective.local_cost.v_hit), near_ctx.v_hit)  # type: ignore[attr-defined]
    assert np.allclose(np.asarray(near_objective.local_cost.n_des), near_ctx.n_des)  # type: ignore[attr-defined]


def test_build_schedule_ignores_stale_env_state_and_restores_it() -> None:
    """A-P3：阶段权重只看 context，不看调用前 env 残留状态；构建后恢复 env。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    ctx = _make_context(x_current=_arm_state(-2.0, 2.0, 3.0))

    baseline = build_objective(inputs, ctx, _EnvStub())
    baseline_q_p = np.asarray(baseline.local_cost.Q_p)  # type: ignore[attr-defined]

    stale_state = np.full(_NX, 7.5, dtype=np.float64)
    stale_env = _EnvStub(arm_state=stale_state)
    stale = build_objective(inputs, ctx, stale_env)
    assert np.allclose(np.asarray(stale.local_cost.Q_p), baseline_q_p)  # type: ignore[attr-defined]
    # 构建完成后必须恢复调用前的臂状态。
    assert np.allclose(stale_env.get_arm_state(), stale_state)

    other = build_objective(
        inputs, ctx, _EnvStub(arm_state=np.arange(_NX, dtype=np.float64))
    )
    assert np.allclose(np.asarray(other.local_cost.Q_p), baseline_q_p)  # type: ignore[attr-defined]


def test_build_schedule_changes_with_x_current() -> None:
    """A-P3：p_schedule 相同时，x_current 改变会改变阶段权重调度。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())

    far_ctx = _make_context(x_current=_arm_state(17.0, 0.0, 0.0))
    near_ctx = _make_context(x_current=_arm_state(-2.0, 2.0, 3.0))
    far_objective = build_objective(inputs, far_ctx, _EnvStub())
    near_objective = build_objective(inputs, near_ctx, _EnvStub())
    far_q_p = np.asarray(far_objective.local_cost.Q_p)  # type: ignore[attr-defined]
    near_q_p = np.asarray(near_objective.local_cost.Q_p)  # type: ignore[attr-defined]
    assert not np.allclose(far_q_p, near_q_p, rtol=1e-6, atol=0.0)


def test_build_schedule_uses_p_schedule_not_offset_p_hit() -> None:
    """A-P3：调度目标取未偏移的 p_schedule，而不是随挥偏移后的 context.p_hit。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    # FK 末端 (0,0,0) 与 p_schedule 重合；若错误使用 p_hit=(50,60,70) 则为远段。
    ctx = _make_context(
        x_current=_arm_state(-3.0, 0.0, 0.0),
        p_hit=(50.0, 60.0, 70.0),
        p_schedule=(0.0, 0.0, 0.0),
    )
    objective = build_objective(inputs, ctx, _EnvStub())
    near_q_p_scale, _ = _schedule_scales(0.0)
    q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
    assert np.allclose(q_p, near_q_p_scale * np.eye(3) * 1e5, rtol=1e-9, atol=0.0)


def test_context_rejects_invalid_p_schedule_shape() -> None:
    """p_schedule 必须是有限三维向量（A-P3 新增动态字段合同）。"""
    with pytest.raises(ValueError):
        _make_context(p_schedule=(0.0, 1.0))
    with pytest.raises(ValueError):
        _make_context(p_schedule=(0.0, 1.0, float("nan")))


@pytest.mark.parametrize(
    "context_kwargs, env_factory",
    [
        ({"dt": _DT * 2.0}, _EnvStub),
        ({"joint_names": ("a", "b", "c", "d", "e", "f")}, _EnvStub),
        ({"actuator_mode": "position"}, _EnvStub),
    ],
)
def test_build_rejects_prepare_context_consistency_violations(
    context_kwargs: Mapping[str, Any],
    env_factory: Any,
) -> None:
    """动态快照与 Inputs 冻结的回合事实不一致时，构建必须早失败。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    with pytest.raises(ValueError):
        build_objective(inputs, _make_context(**context_kwargs), env_factory())


def test_build_rejects_environment_dimension_and_dt_mismatch() -> None:
    """环境维度和 dt 必须与 context 一致（防止丢字段/跨环境复用目标）。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    ctx = _make_context()
    with pytest.raises(ValueError):
        build_objective(inputs, ctx, _BadDimEnv())
    with pytest.raises(ValueError):
        build_objective(inputs, ctx, _EnvStub(dt=_DT * 3.0))
    with pytest.raises(TypeError):
        build_objective(inputs, ctx, object())  # type: ignore[arg-type]


def test_build_with_tube_ablation_wraps_composite_cost() -> None:
    """tube 消融模式必须拿到候选窗口，并装配为 TubeHittingCostWrapper。"""
    from src.ilqt.tube_types import HittingTube

    settings = _base_settings()
    settings["tube"] = {"softmin_beta": 7.0, "corridor_radius": 0.1}
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec(), settings=settings)

    candidates = 6
    tube = HittingTube(
        k_candidates=np.arange(candidates, dtype=np.int64),
        p_racket_des=np.zeros((candidates, 3), dtype=np.float64),
        v_racket_des=np.full((candidates, 3), 1.8, dtype=np.float64),
        n_racket_des=np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (candidates, 1)),
        p_ball=np.zeros((candidates, 3), dtype=np.float64),
        v_ball=np.zeros((candidates, 3), dtype=np.float64),
        weights=np.full(candidates, 1.0 / candidates, dtype=np.float64),
        best_k=2,
    )
    ctx = _make_context(horizon=candidates, k_hit=2, tube=tube, ablation_mode="full")
    objective = build_objective(inputs, ctx, _EnvStub())

    assert type(objective.local_cost).__name__ == "TubeHittingCostWrapper"
    assert objective.local_cost.horizon == candidates  # type: ignore[attr-defined]

    # 声明了 tube 消融却缺少候选窗口时必须失败。
    with pytest.raises(ValueError):
        build_objective(inputs, _make_context(horizon=5, ablation_mode="full"), _EnvStub())
    # 非法消融模式也由装配层拒绝。
    with pytest.raises(ValueError):
        build_objective(inputs, _make_context(horizon=5, ablation_mode="bad_mode"), _EnvStub())


def test_build_rejects_joint_reference_without_sources_and_unknown_ids() -> None:
    """参考目标必须携带冻结输入快照；未知目标 ID 仍由构建/规范化拒绝。"""
    factory = DefaultObjectiveFactory()

    joint_inputs = ObjectiveInputs(
        spec=ObjectiveSpec(id="tennis_joint_reference", params={"reference_path": "r.yaml"}),
        formula_version="2",
        settings=freeze_json_mapping(
            {
                "robot": {"dt": _DT, "joint_names": _JOINT_NAMES, "actuator_mode": "torque"},
                "input_bindings": {"reference_path": "joint_reference"},
            },
            name="settings",
        ),
        sources=(),
    )
    with pytest.raises(ValueError) as excinfo:
        build_objective(joint_inputs, _make_context(), _EnvStub())
    assert "joint_reference" in str(excinfo.value)
    with pytest.raises(ValueError):
        factory(joint_inputs, _make_context(), _EnvStub())

    unknown_inputs = ObjectiveInputs(
        spec=ObjectiveSpec(id="custom_unknown", params={}),
        formula_version="2",
        settings=freeze_json_mapping(
            {"robot": {"dt": _DT, "joint_names": _JOINT_NAMES, "actuator_mode": "torque"}},
            name="settings",
        ),
        sources=(),
    )
    with pytest.raises(ValueError):
        build_objective(unknown_inputs, _make_context(), _EnvStub())
    # 现有正常路径不受影响。
    tennis_inputs = _prepare(factory, _make_spec())
    assert isinstance(build_objective(tennis_inputs, _make_context(), _EnvStub()), PlanningObjective)


# ---------------------------------------------------------------------------
# 自定义（测试内）二次工厂：可插拔性、独立性、参数完整性
# ---------------------------------------------------------------------------
class _QuadraticLocalCost:
    """测试内最小局部项：l(x,u)=0.5*W*||x[:nq]-c||²，终端为 0。

    明确不读取任何击球字段（p_hit/v_hit/n_des/tube），用于验证工厂可插拔。
    """

    curvature_contract = "general_symmetric"
    needs_full_fd = False
    needs_fk = False

    def __init__(self, weight: float, center: F64, nq: int, nx: int, nu: int) -> None:
        self._weight = float(weight)
        self._center = np.asarray(center, dtype=np.float64).copy()
        self._nq = int(nq)
        self._nx = int(nx)
        self._nu = int(nu)
        self._center.setflags(write=False)
        self._lx = np.zeros(self._nx, dtype=np.float64)
        self._lxx = np.zeros((self._nx, self._nx), dtype=np.float64)
        self._lu = np.zeros(self._nu, dtype=np.float64)
        self._luu = np.zeros((self._nu, self._nu), dtype=np.float64)
        self._lux = np.zeros((self._nu, self._nx), dtype=np.float64)

    @property
    def weight(self) -> float:
        return self._weight

    @property
    def center(self) -> F64:
        return self._center

    def running_cost(self, x: F64, u: F64, k: int) -> float:
        delta = np.asarray(x, dtype=np.float64)[: self._nq] - self._center
        return 0.5 * self._weight * float(delta @ delta)

    def running_derivatives(self, x: F64, u: F64, k: int) -> tuple[F64, F64, F64, F64, F64]:
        delta = np.asarray(x, dtype=np.float64)[: self._nq] - self._center
        self._lx[:] = 0.0
        self._lx[: self._nq] = self._weight * delta
        self._lxx[:] = 0.0
        self._lxx[: self._nq, : self._nq] = self._weight * np.eye(self._nq)
        return (
            self._lx.copy(),
            self._lu.copy(),
            self._lxx.copy(),
            self._lux.copy(),
            self._luu.copy(),
        )

    def terminal_cost(self, x: F64) -> float:
        return 0.0

    def terminal_derivatives(self, x: F64) -> tuple[F64, F64]:
        return (
            np.zeros(self._nx, dtype=np.float64),
            np.zeros((self._nx, self._nx), dtype=np.float64),
        )

    def breakdown(self, X: F64, U: F64) -> dict[str, float]:
        total = 0.0
        for k in range(int(np.shape(U)[0])):
            total += self.running_cost(X[k], U[k], k)
        return {"quadratic": total}

    def describe(self) -> tuple[TermDescriptor, ...]:
        return (
            TermDescriptor(
                id="quadratic",
                role="running",
                enabled=True,
                weight_values=(self._weight,),
                weight_shape=(self._nq, self._nq),
                units="one",
                gradient_method="analytic",
                hessian_method="analytic",
            ),
        )


class _QuadraticFactory:
    """测试内自定义工厂（不新增生产目标 ID，不依赖默认工厂内部实现）。"""

    _OBJECTIVE_ID = "test_quadratic"

    def __init__(self) -> None:
        self.prepare_calls = 0

    def prepare(
        self,
        spec: ObjectiveSpec,
        *,
        dt: float,
        joint_names: tuple[str, ...],
        actuator_mode: str,
        settings: Mapping[str, object],
        base_dir: Path,
    ) -> ObjectiveInputs:
        self.prepare_calls += 1
        spec = normalize_objective_spec(spec) if spec.id in BUILTIN_OBJECTIVE_IDS else spec
        if spec.id != self._OBJECTIVE_ID:
            raise ValueError(f"自定义工厂只服务 {self._OBJECTIVE_ID}，收到 {spec.id}")
        weight = float(spec.params["W"])
        center = np.asarray(spec.params["c"], dtype=np.float64)
        frozen_settings = freeze_json_mapping(
            {
                "dt": float(dt),
                "joint_names": tuple(joint_names),
                "actuator_mode": actuator_mode,
                "nq": len(joint_names),
            },
            name="settings",
        )
        return ObjectiveInputs(
            spec=ObjectiveSpec(id=self._OBJECTIVE_ID, params={"W": weight, "c": tuple(center.tolist())}),
            formula_version="test-quadratic-1",
            settings=frozen_settings,
            sources=(),
        )

    def __call__(self, inputs: ObjectiveInputs, context: ObjectiveBuildContext, env: object) -> PlanningObjective:
        if inputs.spec.id != self._OBJECTIVE_ID:
            raise ValueError(f"自定义工厂只服务 {self._OBJECTIVE_ID}，收到 {inputs.spec.id}")
        weight = float(inputs.spec.params["W"])
        center = np.asarray(inputs.spec.params["c"], dtype=np.float64)
        local_cost = _QuadraticLocalCost(weight, center, context.nq, context.nx, context.nu)
        return PlanningObjective(local_cost=local_cost)


def _quadratic_spec(weight: float = 2.0, center: tuple[float, ...] | None = None) -> ObjectiveSpec:
    center = center if center is not None else (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    return ObjectiveSpec(id="test_quadratic", params={"W": weight, "c": center})


def test_factories_satisfy_protocol_and_are_independent() -> None:
    """默认工厂与自定义工厂都满足 ObjectiveFactory 协议且互不影响。"""
    default_factory = DefaultObjectiveFactory()
    custom_factory = _QuadraticFactory()
    assert isinstance(default_factory, ObjectiveFactory)
    assert isinstance(custom_factory, ObjectiveFactory)

    inputs = custom_factory.prepare(
        _quadratic_spec(),
        dt=_DT,
        joint_names=_JOINT_NAMES,
        actuator_mode="torque",
        settings={},
        base_dir=Path("."),
    )
    objective = custom_factory(inputs, _make_context(), _EnvStub())
    assert isinstance(objective, PlanningObjective)
    assert custom_factory.prepare_calls == 1
    # 默认工厂的 prepare 计数独立，不受自定义工厂影响。
    default_inputs = _prepare(default_factory, _make_spec())
    assert isinstance(default_inputs, ObjectiveInputs)


def test_custom_quadratic_objective_value_gradient_and_describe() -> None:
    """自定义目标计值/梯度/描述完整（仅改 params.c，语义身份即变化）。"""
    custom_factory = _QuadraticFactory()
    spec = _quadratic_spec()
    inputs = custom_factory.prepare(
        spec,
        dt=_DT,
        joint_names=_JOINT_NAMES,
        actuator_mode="torque",
        settings={},
        base_dir=Path("."),
    )
    objective = custom_factory(inputs, _make_context(), _EnvStub())
    assert isinstance(objective.local_cost, _QuadraticLocalCost)

    steps = 3
    X = np.zeros((steps + 1, _NX), dtype=np.float64)
    X[:, : _NQ] = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) * np.arange(1, steps + 2)[:, None]
    U = np.zeros((steps, _NU), dtype=np.float64)

    center = np.asarray(spec.params["c"], dtype=np.float64)
    expected = sum(
        0.5 * 2.0 * float(np.sum((X[k, : _NQ] - center) ** 2)) for k in range(steps)
    )
    assert objective.evaluate(X, U) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert objective.breakdown(X, U)["quadratic"] == pytest.approx(expected, rel=1e-12, abs=1e-12)

    # 局部项梯度与解析导数一致（中心差分）。
    x = X[1]
    derivatives = objective.local_cost.running_derivatives(x, U[0], 1)
    gradient = np.asarray(derivatives[0])
    eps = 1e-6
    finite_diff = np.zeros(_NX, dtype=np.float64)
    for i in range(_NX):
        x_plus = x.copy()
        x_minus = x.copy()
        x_plus[i] += eps
        x_minus[i] -= eps
        finite_diff[i] = (
            objective.local_cost.running_cost(x_plus, U[0], 1)
            - objective.local_cost.running_cost(x_minus, U[0], 1)
        ) / (2.0 * eps)
    assert np.allclose(gradient, finite_diff, rtol=1e-6, atol=1e-8)

    # 参数化：只改 c 时，值/梯度/describe 都变化。
    other_inputs = custom_factory.prepare(
        _quadratic_spec(center=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
        dt=_DT,
        joint_names=_JOINT_NAMES,
        actuator_mode="torque",
        settings={},
        base_dir=Path("."),
    )
    other_objective = custom_factory(other_inputs, _make_context(), _EnvStub())
    assert inputs.describe() != other_inputs.describe()
    assert other_objective.evaluate(X, U) != pytest.approx(expected, rel=1e-12, abs=1e-12)
    # W 不变、ID 不变时，只有 c 引起差异。
    assert other_inputs.spec.id == inputs.spec.id
    assert other_inputs.spec.params["W"] == inputs.spec.params["W"]


def test_custom_quadratic_two_calls_return_distinct_instances() -> None:
    """自定义工厂两次 __call__ 返回不同实例，不把上一次的缓冲带入下一次。"""
    custom_factory = _QuadraticFactory()
    inputs = custom_factory.prepare(
        _quadratic_spec(),
        dt=_DT,
        joint_names=_JOINT_NAMES,
        actuator_mode="torque",
        settings={},
        base_dir=Path("."),
    )
    first = custom_factory(inputs, _make_context(), _EnvStub())
    second = custom_factory(inputs, _make_context(), _EnvStub())

    assert first is not second
    assert first.local_cost is not second.local_cost
    assert isinstance(first.local_cost, _QuadraticLocalCost)
    assert isinstance(second.local_cost, _QuadraticLocalCost)
    assert np.shares_memory(first.local_cost.center, second.local_cost.center) is False


# ---------------------------------------------------------------------------
# 并发：两个构建实例之间不存在共享可变缓冲
# ---------------------------------------------------------------------------
def test_concurrent_builds_share_no_mutable_buffers() -> None:
    """两个线程用同一 inputs 构建不同 horizon 的目标，不得共享可写缓冲。"""
    factory = _CountingFactory()
    inputs = _prepare(factory, _make_spec())
    assert factory.prepare_calls == 1

    def build(horizon: int) -> PlanningObjective:
        return factory(inputs, _make_context(horizon=horizon), _EnvStub())

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_a = executor.submit(build, 5)
        future_b = executor.submit(build, 7)
        obj_a = future_a.result()
        obj_b = future_b.result()

    assert factory.prepare_calls == 1
    assert obj_a is not obj_b
    assert obj_a.local_cost is not obj_b.local_cost
    assert isinstance(obj_a.control_difference, ControlDifferencePenalty)
    assert isinstance(obj_b.control_difference, ControlDifferencePenalty)
    weights_a = obj_a.control_difference.weights
    weights_b = obj_b.control_difference.weights
    assert weights_a is not weights_b
    assert np.shares_memory(weights_a, weights_b) is False
    with pytest.raises(ValueError):
        weights_a[0, 0, 0] = 123.0
    with pytest.raises(ValueError):
        weights_b[0, 0, 0] = 456.0


def test_joint_reference_prepare_loads_snapshot_and_builds_terms(tmp_path: Path) -> None:
    """参考目标：prepare 一次读取并冻结快照，build 装配真实运行/终端项。"""
    reference_path = tmp_path / "joint_reference.yaml"
    reference_path.write_text(
        "schema_version: 1\n"
        f"dt: {_DT}\n"
        "joint_names: [" + ", ".join(_JOINT_NAMES) + "]\n"
        "q_ref:\n"
        "  - [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]\n"
        "  - [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]\n"
        "  - [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]\n"
        "  - [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]\n",
        encoding="utf-8",
    )
    factory = DefaultObjectiveFactory()
    spec = normalize_objective_spec(
        ObjectiveSpec(
            id="tennis_joint_reference",
            params={
                "reference_path": str(reference_path),
                "reference_weight": 2.0,
                "terminal_reference_weight": 0.5,
            },
        )
    )
    inputs = _prepare(factory, spec, base_dir=tmp_path)
    assert len(inputs.sources) == 1
    snapshot = inputs.sources[0]
    assert snapshot.role == "joint_reference"
    assert snapshot.sha256 == hashlib.sha256(snapshot.raw_bytes).hexdigest()
    assert snapshot.raw_bytes == reference_path.read_bytes()

    context = _make_context(request_step=1, horizon=2, horizon_full=4)
    objective = factory(inputs, context, _EnvStub())
    assert isinstance(objective, PlanningObjective)
    local = objective.local_cost
    assert type(local).__name__ == "CompositeCost"
    running_names = {type(term).__name__ for term in local.running_terms}
    terminal_names = {type(term).__name__ for term in local.terminal_terms}
    assert "JointReferenceRunningTerm" in running_names
    assert "JointReferenceTerminalTerm" in terminal_names
    # 击球终端仍保留（参考终端是额外终端，不替换 hit_term）
    assert local.hit_term is not None
    assert local.hit_term is not next(
        term for term in local.terminal_terms
        if type(term).__name__ == "JointReferenceTerminalTerm"
    )

    # 同一 Inputs 重复 build 得到新实例，不共享可变缓冲／不重读文件。
    objective_again = factory(inputs, context, _EnvStub())
    assert objective_again is not objective
    assert objective_again.local_cost is not objective.local_cost


# ---------------------------------------------------------------------------
# R1-fix A-P2：静态工厂必须继承 cost_config 的 Q_p/Q_v 终端基底
# ---------------------------------------------------------------------------
def _build_far_objective(settings: Mapping[str, Any]) -> PlanningObjective:
    """用给定 settings 构建远段实例（FK 末端 (20,0,0)，调度缩放=far）。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec(), settings=settings)
    return build_objective(inputs, _make_context(), _EnvStub(ee_pos=(20.0, 0.0, 0.0)))


def test_objective_settings_honor_cost_config_qp_qv_over_mpc_defaults() -> None:
    """A-P2：cost_config 的 Q_p/Q_v 优先于 MPCConfig 默认基底（旧语义）。"""
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.objectives.factory import objective_settings_from_config

    cases: tuple[tuple[Any, np.ndarray], ...] = (
        (2.0, np.diag([2.0, 2.0, 2.0])),
        ([2.0, 3.0, 4.0], np.diag([2.0, 3.0, 4.0])),
        (
            [[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 4.0]],
            np.diag([2.0, 3.0, 4.0]),
        ),
    )
    for q_p_value, expected in cases:
        config = MPCConfig(
            cost_config={"Q_p": q_p_value, "Q_v": q_p_value}
        )
        settings = objective_settings_from_config(config)
        objective = _build_far_objective(settings)
        q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
        q_v = np.asarray(objective.local_cost.Q_v)  # type: ignore[attr-defined]
        assert np.allclose(q_p, 5.0 * expected, rtol=1e-9, atol=0.0)
        assert np.allclose(q_v, 3.0 * expected, rtol=1e-9, atol=0.0)
        # 不得回落到 MPCConfig 缺省 1e5/4e2。
        assert not np.allclose(q_p, 5.0 * np.eye(3) * 1e5, rtol=1e-12, atol=0.0)


def test_objective_settings_cost_config_qp_precedes_qp_base() -> None:
    """A-P2：同时存在 cost_config.Q_p 与 MPCConfig.Q_p_base 时取 Q_p。"""
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.objectives.factory import objective_settings_from_config

    config = MPCConfig(
        Q_p_base=np.array([10.0, 20.0, 30.0]),
        cost_config={"Q_p": [2.0, 3.0, 4.0], "Q_v": [5.0, 6.0, 7.0]},
    )
    objective = _build_far_objective(objective_settings_from_config(config))
    q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
    assert np.allclose(q_p, 5.0 * np.diag([2.0, 3.0, 4.0]), rtol=1e-9, atol=0.0)

    config_base_only = MPCConfig(
        Q_p_base=np.array([10.0, 20.0, 30.0]),
        cost_config={"Q_v": [5.0, 6.0, 7.0]},
    )
    objective_base = _build_far_objective(
        objective_settings_from_config(config_base_only)
    )
    q_p_base = np.asarray(objective_base.local_cost.Q_p)  # type: ignore[attr-defined]
    assert np.allclose(q_p_base, 5.0 * np.diag([10.0, 20.0, 30.0]), rtol=1e-9, atol=0.0)


def test_objective_settings_v12_mapping_does_not_double_terminal_base() -> None:
    """A-P2：V12 映射已按 2× Q_p 写入 Q_p_base，工厂不得再次倍乘。"""
    from src.ilqt.objectives.factory import objective_settings_from_config

    settings = objective_settings_from_config(
        {
            "R": 1e-4,
            "normal_weight": 5e5,
            "Q_p_base": np.array([2000.0, 4000.0, 6000.0]),
            "Q_v_base": np.array([800.0, 1000.0, 1200.0]),
        },
        motion_weights=_base_settings()["phases"],
    )
    objective = _build_far_objective(settings)
    q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
    q_v = np.asarray(objective.local_cost.Q_v)  # type: ignore[attr-defined]
    assert np.allclose(q_p, 5.0 * np.diag([2000.0, 4000.0, 6000.0]), rtol=1e-9, atol=0.0)
    assert np.allclose(q_v, 3.0 * np.diag([800.0, 1000.0, 1200.0]), rtol=1e-9, atol=0.0)


def test_objective_settings_r1d_task_cost_config_keeps_qp_qv() -> None:
    """A-P2：R1D 实跑 task.cost_config 的 Q_p=50000/Q_v=200 必须保留。"""
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.objectives.factory import objective_settings_from_config

    config = MPCConfig(cost_config={"Q_p": 50000.0, "Q_v": 200.0})
    objective = _build_far_objective(objective_settings_from_config(config))
    q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
    q_v = np.asarray(objective.local_cost.Q_v)  # type: ignore[attr-defined]
    assert np.allclose(q_p, 5.0 * 50000.0 * np.eye(3), rtol=1e-9, atol=0.0)
    assert np.allclose(q_v, 3.0 * 200.0 * np.eye(3), rtol=1e-9, atol=0.0)


def test_objective_settings_cost_config_r_normal_and_terminal_effective_values() -> None:
    """旧 cost_config 有效值（Qp=2000、Qv=diag(9,8,7)、Qn=2e5、R=.5）仍被消费。

    目标工厂保留 far Q_p/Q_v 缩放 5/3，因此显式手算相应倍数（不回到旧工厂的
    未缩放矩阵），并用 R·u / R·I 手算控制努力项。
    """
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.objectives.factory import objective_settings_from_config

    config = MPCConfig(
        cost_config={
            "Q_p": 2000.0,  # 3.1 YAML cost_config 终端位置基准（标量）
            "Q_v": np.array([9.0, 8.0, 7.0]),  # (3,) 对角
            "normal_weight": 2.0e5,
            "R": 0.5,
        }
    )
    settings = objective_settings_from_config(config)
    assert float(settings["R"]) == pytest.approx(0.5)
    # 法向权重是标量直接透传（无乘加误差），沿用旧用例的精确相等断言，不放宽为 approx。
    assert float(settings["normal_weight"]) == 2.0e5
    objective = _build_far_objective(settings)  # EE 末端远 → far 调度 5/3
    q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
    q_v = np.asarray(objective.local_cost.Q_v)  # type: ignore[attr-defined]
    assert np.allclose(q_p, 5.0 * 2000.0 * np.eye(3), rtol=1e-9, atol=0.0)
    assert np.allclose(q_v, 3.0 * np.diag([9.0, 8.0, 7.0]), rtol=1e-9, atol=0.0)
    assert float(objective.local_cost.Q_n) == 2.0e5  # type: ignore[attr-defined]
    effort = objective.local_cost.running_terms[0]
    u = np.full(_NU, 0.5)
    d = effort.running_derivatives(np.zeros(_NX), u, 0, None)
    np.testing.assert_allclose(d.l_u, 0.5 * u, rtol=1e-9, atol=0.0)
    np.testing.assert_allclose(d.l_uu, 0.5 * np.eye(_NU), rtol=1e-9, atol=0.0)


def test_objective_settings_adapter_terminal_bases_fall_back_to_eye() -> None:
    """adapter 合同保留：MPCConfig 的 Q_p_base/Q_v_base=None 回退 eye(3)。

    现行 settings 规范化要求显式 Q_p_base/Q_v_base（缺失报错），但 adapter
    负责把 None 回退为单位基底；不得改成缺失报错（否则缺省配置无法构建）。
    """
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.objectives.factory import objective_settings_from_config

    settings = objective_settings_from_config(MPCConfig(Q_p_base=None, Q_v_base=None))
    assert np.allclose(np.asarray(settings["Q_p_base"]), np.eye(3), rtol=0.0, atol=0.0)
    assert np.allclose(np.asarray(settings["Q_v_base"]), np.eye(3), rtol=0.0, atol=0.0)
    objective = _build_far_objective(settings)
    q_p = np.asarray(objective.local_cost.Q_p)  # type: ignore[attr-defined]
    q_v = np.asarray(objective.local_cost.Q_v)  # type: ignore[attr-defined]
    assert np.allclose(q_p, 5.0 * np.eye(3), rtol=1e-9, atol=0.0)
    assert np.allclose(q_v, 3.0 * np.eye(3), rtol=1e-9, atol=0.0)


# ---------------------------------------------------------------------------
# T6 运动权重：显式权重短路、映射拒绝、legacy fallback 来源与 dt 缺失拒绝
# ---------------------------------------------------------------------------
_MOTION_WEIGHTS_FIXTURE: dict[str, dict[str, float]] = {
    "far": {"Q_velocity": 20.001, "Q_control_difference": 0.001, "Q_acceleration": 0.0},
    "mid": {"Q_velocity": 40.002, "Q_control_difference": 0.002, "Q_acceleration": 0.0},
    "near": {"Q_velocity": 0.0, "Q_control_difference": 0.0, "Q_acceleration": 0.0},
}


@pytest.mark.parametrize("source", ["explicit", "config"])
def test_objective_settings_motion_weights_short_circuit_without_dt(
    source: str,
) -> None:
    """已提供运动权重时不得读取 config.dt（显式实参与 config.motion_weights 均短路）。

    旧 ``build_terms`` 只在缺阶段权重时才要求 dt；工厂适配层必须保持同一短路
    语义，否则显式权重调用者会被无关的 dt 校验挡住。夹具用无 dt 的最小配置
    对象，确保断言失败时原因唯一。
    """
    from src.ilqt.objectives.factory import objective_settings_from_config

    contradictory = {
        phase: {"Q_velocity": 99.0, "Q_control_difference": 9.0, "Q_acceleration": 0.0}
        for phase in ("far", "mid", "near")
    }
    if source == "explicit":
        # 对象上放矛盾的 motion_weights：显式实参必须优先（dispatch S3-1）。
        config = types.SimpleNamespace(
            R=1e-4, normal_weight=5e5, motion_weights=contradictory
        )
        settings = objective_settings_from_config(
            config, motion_weights=_MOTION_WEIGHTS_FIXTURE
        )
    else:
        config = types.SimpleNamespace(
            R=1e-4,
            normal_weight=5e5,
            motion_weights=_MOTION_WEIGHTS_FIXTURE,
        )
        settings = objective_settings_from_config(config)

    assert settings["phases"] == _MOTION_WEIGHTS_FIXTURE


def test_objective_settings_mapping_requires_motion_weights() -> None:
    """映射形式的配置没有 motion_weights 时必须显式报错（不静默回退旧字段）。"""
    from src.ilqt.objectives.factory import objective_settings_from_config

    with pytest.raises(
        ValueError, match="映射形式的配置未携带 motion_weights"
    ):
        objective_settings_from_config({"R": 1e-4, "normal_weight": 5e5})


def test_objective_settings_motion_fallback_keeps_config_cost_source() -> None:
    """缺省运动权重时：``_pick`` 仍优先显式 ``cost_config=``，legacy 换算用 config.cost_config。

    两者刻意不同：显式覆盖给 R，对象自身的 ``config.cost_config`` 给基底权重。
    若 fallback 误用显式覆盖，far ``Q_velocity`` 会变成 0.20001（MPCConfig 默认
    基底 20 × 默认阶段倍率 0.01 + 默认 Q_qddot 贡献），而不是 10.0。
    """
    from src.ilqt.mpc_controller import MPCConfig
    from src.ilqt.objectives.factory import objective_settings_from_config

    config = MPCConfig(
        cost_config={
            "Q_qdot_base": 10.0,
            "Q_qddot_base": 0.0,
            "Q_du_base": 0.0,
            "smooth_far": {"Q_qdot_mult": 1.0, "Q_qddot_mult": 0.0, "Q_du_mult": 0.0},
            "smooth_mid": {"Q_qdot_mult": 1.0, "Q_qddot_mult": 0.0, "Q_du_mult": 0.0},
            "smooth_near": {"Q_qdot_mult": 1.0, "Q_qddot_mult": 0.0, "Q_du_mult": 0.0},
        }
    )
    settings = objective_settings_from_config(config, cost_config={"R": 0.25})
    assert float(settings["R"]) == pytest.approx(0.25)
    phases = settings["phases"]
    assert float(phases["far"]["Q_velocity"]) == pytest.approx(10.0)  # type: ignore[index]
    assert float(phases["far"]["Q_control_difference"]) == pytest.approx(0.0)  # type: ignore[index]


def test_objective_settings_motion_fallback_missing_dt_rejected() -> None:
    """无运动权重且无 dt 时保留原 ValueError 文案（不猜默认 dt）。"""
    from src.ilqt.objectives.factory import objective_settings_from_config

    config = types.SimpleNamespace(R=1e-4, normal_weight=5e5)
    with pytest.raises(ValueError) as excinfo:
        objective_settings_from_config(config)
    assert str(excinfo.value) == "config 缺少 dt，无法解析运动权重"


# ---------------------------------------------------------------------------
# R1-fix A-P7：限位语义允许“无上限”的正 Inf，仍拒绝 NaN/负 Inf
# ---------------------------------------------------------------------------
def test_freeze_data_mapping_allows_positive_inf_only_when_declared() -> None:
    """A-P7：allow_nonfinite=True 只放行正 Inf；NaN/负 Inf 仍拒绝。"""
    frozen = freeze_data_mapping(
        {"qddot_max": np.full(_NQ, np.inf), "max_tcp_speed": np.inf},
        allow_nonfinite=True,
    )
    assert not frozen["qddot_max"].flags.writeable
    assert np.all(np.isposinf(np.asarray(frozen["qddot_max"])))
    assert float(frozen["max_tcp_speed"]) == np.inf

    with pytest.raises(ValueError):
        freeze_data_mapping({"qddot_max": np.full(_NQ, np.inf)})
    with pytest.raises(ValueError):
        freeze_data_mapping(
            {"qddot_max": np.array([np.nan] + [1.0] * (_NQ - 1))},
            allow_nonfinite=True,
        )
    with pytest.raises(ValueError):
        freeze_data_mapping(
            {"qddot_max": np.array([-np.inf] + [1.0] * (_NQ - 1))},
            allow_nonfinite=True,
        )
    with pytest.raises(ValueError):
        freeze_data_mapping({"max_tcp_speed": float("nan")}, allow_nonfinite=True)
    with pytest.raises(ValueError):
        freeze_data_mapping({"max_tcp_speed": -np.inf}, allow_nonfinite=True)


def test_context_accepts_documented_infinite_limits() -> None:
    """A-P7：qddot_scale=0/无 TCP 限速的下限位快照可进入构建 context。"""
    from src.ilqt.robot_limits import RobotLimits

    ctx = _make_context(
        limits={
            "qddot_max": np.full(_NQ, np.inf),
            "max_tcp_speed": np.inf,
            "qdot_max": np.full(_NQ, 5.0),
        }
    )
    assert np.all(np.isposinf(np.asarray(ctx.limits["qddot_max"])))
    assert float(ctx.limits["max_tcp_speed"]) == np.inf

    robot_limits = RobotLimits.from_config(
        {"qddot_scale": 0.0},
        dt=_DT,
        ctrlrange=np.array([[-1.0, 1.0]] * _NQ),
    )
    assert np.all(np.isposinf(robot_limits.qddot_max))
    real_ctx = _make_context(
        limits={
            "qddot_max": robot_limits.qddot_max,
            "max_tcp_speed": robot_limits.max_tcp_speed,
            "qdot_max": robot_limits.qdot_max,
        }
    )
    assert real_ctx.limits["qddot_max"].shape == (_NQ,)

    with pytest.raises(ValueError):
        _make_context(limits={"max_tcp_speed": float("nan")})
    with pytest.raises(ValueError):
        _make_context(limits={"qddot_max": np.full(_NQ, -np.inf)})


def test_build_accepts_infinite_tcp_threshold() -> None:
    """A-P7：max_tcp_speed 正 Inf 表示关闭 TCP 限速，构建不得伪造阈值。"""
    settings = _base_settings()
    settings["Q_tcp_soft"] = 1.0
    settings["tcp_soft_ratio"] = 0.8
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec(), settings=settings)
    ctx = _make_context(
        x_current=_arm_state(-2.0, 2.0, 3.0),
        limits={"max_tcp_speed": np.inf, "qdot_max": np.full(_NQ, 5.0)},
    )
    objective = build_objective(inputs, ctx, _EnvStub())
    assert isinstance(objective, PlanningObjective)
    tcp_terms = [
        term
        for term in objective.local_cost.running_terms  # type: ignore[attr-defined]
        if type(term).__name__ == "TcpSoftTerm"
    ]
    assert len(tcp_terms) == 1
    # 真实阈值 = ratio * max_tcp_speed = 0.8 * inf = inf（不伪造有限上限）。
    assert float(tcp_terms[0]._threshold) == np.inf
    tcp_facts = objective.describe_effective()["effective_weights"]["tcp_soft"]
    assert tcp_facts == {"enabled": True, "weight": 1.0, "threshold": None}


# ---------------------------------------------------------------------------
# R1-fix A-S1/E1 上游：目标声明唯一有效配置（reporting 实例 hash 来源）
# ---------------------------------------------------------------------------
def test_describe_effective_declares_schedule_and_numeric_facts() -> None:
    """A-S1：describe_effective 暴露 horizon_full/有效 R 调度/阶段权重/项权重。"""
    settings = _base_settings()
    settings["r_decay"] = {"use_r_decay": True, "ratio": 0.9}
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec(), settings=settings)
    ctx = _make_context(x_current=_arm_state(-2.0, 2.0, 3.0), horizon_full=10)
    objective = build_objective(inputs, ctx, _EnvStub())

    effective = objective.describe_effective()
    assert effective is not None
    json.dumps(dict(effective))  # 全部必须是有限 JSON 数值
    assert effective["horizon"] == 6
    assert effective["horizon_full"] == 10
    assert effective["motion_phase"] == "near"

    near_scale, near_v_scale = _schedule_scales(0.0)
    schedule_facts = effective["terminal_schedule"]
    assert schedule_facts["pos_err"] == pytest.approx(0.0, abs=1e-12)
    assert schedule_facts["sigmoid_weight"] == pytest.approx(
        1.0 / (1.0 + math.exp(0.10 / 0.03)), rel=1e-12
    )
    assert schedule_facts["q_p_scale"] == pytest.approx(near_scale, rel=1e-12)
    assert schedule_facts["q_v_scale"] == pytest.approx(near_v_scale, rel=1e-12)

    r_schedule = effective["r_schedule"]
    assert r_schedule["active"] is True
    assert tuple(r_schedule["shape"]) == (6, _NU)
    assert len(r_schedule["sha256"]) == 64
    # horizon_full=10、ratio=0.9：decay_start=int(10*(1-0.9))=0，ramp 从
    # 第 0 行起 10 步线性衰减到 0；目标窗口只截前 6 行，第 5 行 ramp=1-5/9。
    # 关节 1 额外 10 次幂衰减（_EnvStub 无 binding，走 RM65 旧口径）。
    ramp_last = 1.0 - 5.0 / 9.0
    assert r_schedule["first"] == (1e-4,) * _NU
    assert r_schedule["last"][0] == pytest.approx(1e-4 * ramp_last**10, rel=1e-12)
    assert r_schedule["last"][1] == pytest.approx(1e-4 * ramp_last, rel=1e-12)

    weights = effective["effective_weights"]
    assert weights["R"] == pytest.approx(1e-4, rel=1e-12)
    assert weights["Q_velocity"] == pytest.approx(80.004, rel=1e-12)
    assert weights["normal_weight"] == pytest.approx(5e5, rel=1e-12)
    assert weights["W_du"] == pytest.approx(0.4, rel=1e-12)
    assert weights["W_acc"] == pytest.approx(0.0, abs=0.0)
    assert len(weights["terminal_Q_p"]) == 9
    assert weights["terminal_Q_v"][0] == pytest.approx(
        near_v_scale * 4e2, rel=1e-12
    )
    assert weights["tcp_soft"]["enabled"] is False
    assert weights["qdot_limit"]["enabled"] is False

    terms = effective["terms"]
    assert isinstance(terms, (list, tuple)) and terms
    term_ids = [row["id"] for row in terms]
    assert "running:0:ControlEffortTerm" in term_ids
    assert "terminal:0:TerminalHitTerm" in term_ids
    assert all(isinstance(row["weight_values"], (list, tuple)) for row in terms)


def test_describe_effective_horizon_full_changes_schedule_hash() -> None:
    """E1 上游：horizon_full 参与有效 R 调度身份（实例 hash 可区分）。"""
    settings = _base_settings()
    settings["r_decay"] = {"use_r_decay": True, "ratio": 0.9}
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec(), settings=settings)
    base_kwargs = {
        "request_step": 4,
        "horizon": 6,
        "x_current": _arm_state(-2.0, 2.0, 3.0),
    }
    eff_10 = build_objective(
        inputs, _make_context(horizon_full=10, **base_kwargs), _EnvStub()
    ).describe_effective()
    eff_20 = build_objective(
        inputs, _make_context(horizon_full=20, **base_kwargs), _EnvStub()
    ).describe_effective()
    assert eff_10 is not None and eff_20 is not None
    assert eff_10["horizon_full"] == 10
    assert eff_20["horizon_full"] == 20
    assert (
        eff_10["r_schedule"]["sha256"] != eff_20["r_schedule"]["sha256"]
    )


def test_describe_effective_defaults_to_none_and_freezes_payload() -> None:
    """A-S1 窄接口：keyword-only 默认 None；冻结且拒绝非有限数值。"""
    local_cost = _QuadraticLocalCost(2.0, np.zeros(_NQ), _NQ, _NX, _NU)
    assert PlanningObjective(local_cost=local_cost).describe_effective() is None

    frozen = freeze_json_mapping({"a": 1.0}, name="effective")
    objective = PlanningObjective(local_cost=local_cost, effective_identity=frozen)
    described = objective.describe_effective()
    assert described is not None
    assert described["a"] == 1.0
    with pytest.raises(ValueError):
        PlanningObjective(
            local_cost=local_cost, effective_identity={"bad": float("inf")}
        )
    with pytest.raises(TypeError):
        PlanningObjective(  # type: ignore[call-arg]
            local_cost, None, (), {"a": 1.0}
        )


# ---------------------------------------------------------------------------
# R1-fix M6 + E2：tube 的 breakdown/describe 必须与 evaluate 同口径
# ---------------------------------------------------------------------------
def _make_factory_tube(candidates: int):
    """构造用于工厂构建的 HittingTube（候选数 0/1/3）。"""
    from src.ilqt.tube_types import HittingTube

    count = int(candidates)
    k_candidates = np.arange(count, dtype=np.int64)
    weights = (
        np.full(count, 1.0 / count, dtype=np.float64)
        if count > 0
        else np.zeros(0, dtype=np.float64)
    )
    return HittingTube(
        k_candidates=k_candidates,
        p_racket_des=np.zeros((count, 3), dtype=np.float64),
        v_racket_des=np.full((count, 3), 1.8, dtype=np.float64),
        n_racket_des=np.tile(
            np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (count, 1)
        ),
        p_ball=np.zeros((count, 3), dtype=np.float64),
        v_ball=np.zeros((count, 3), dtype=np.float64),
        weights=weights,
        best_k=min(2, count - 1) if count > 0 else 0,
    )


def _evaluate_sum_breakdown(objective: PlanningObjective, horizon: int) -> tuple[float, dict[str, float]]:
    """在固定轨迹上求值并返回 (evaluate, breakdown)。"""
    X = np.linspace(-0.3, 0.5, num=(horizon + 1) * _NX).reshape(horizon + 1, _NX)
    U = np.linspace(0.2, -0.2, num=horizon * _NU).reshape(horizon, _NU)
    return float(objective.evaluate(X, U)), dict(objective.breakdown(X, U))


@pytest.mark.parametrize("candidates", [0, 1, 3])
@pytest.mark.parametrize("ablation", ["none", "tube_only", "softmin_only", "full"])
def test_tube_ablation_breakdown_sums_to_evaluate(
    candidates: int, ablation: str
) -> None:
    """M6：0/1/多候选 × 四种消融下 sum(breakdown)==evaluate。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    horizon = max(1, candidates)
    ctx = _make_context(
        horizon=horizon,
        k_hit=min(2, max(candidates - 1, 0)),
        tube=_make_factory_tube(candidates),
        ablation_mode=ablation,
    )
    objective = build_objective(inputs, ctx, _EnvStub())
    total, breakdown = _evaluate_sum_breakdown(objective, horizon)
    assert math.isclose(sum(breakdown.values()), total, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.parametrize("candidates", [0, 1, 3])
@pytest.mark.parametrize("ablation", ["softmin_only", "full"])
def test_tube_softmin_breakdown_and_describe_match_evaluate(
    candidates: int, ablation: str
) -> None:
    """M6/E2：softmin 消融下 breakdown 用 softmin 终端替换普通击球分项。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    horizon = max(1, candidates)
    ctx = _make_context(
        horizon=horizon,
        k_hit=min(2, max(candidates - 1, 0)),
        tube=_make_factory_tube(candidates),
        ablation_mode=ablation,
    )
    objective = build_objective(inputs, ctx, _EnvStub())
    local_cost = objective.local_cost
    descriptors = list(local_cost.describe())
    descriptor_ids = [descriptor.id for descriptor in descriptors]

    _, breakdown = _evaluate_sum_breakdown(objective, horizon)
    if candidates > 1:
        assert "terminal:tube_softmin" in breakdown
        assert "terminal:tube_softmin" in descriptor_ids
        softmin_row = descriptors[descriptor_ids.index("terminal:tube_softmin")]
        assert softmin_row.enabled is True
        assert softmin_row.role == "terminal"
        assert softmin_row.weight_values
        assert softmin_row.hessian_method == "gauss_newton"
        assert not any(
            descriptor_id.startswith("terminal:")
            and descriptor_id.endswith("TerminalHitTerm")
            for descriptor_id in descriptor_ids
        )
    else:
        # 候选数 <=1 时 softmin 未生效：终端仍是普通击球项，softmin 行显式 disabled。
        assert "terminal:tube_softmin" not in breakdown
        assert "terminal:tube_softmin" in descriptor_ids
        softmin_row = descriptors[descriptor_ids.index("terminal:tube_softmin")]
        assert softmin_row.enabled is False
        assert any(
            descriptor_id.startswith("terminal:")
            and descriptor_id.endswith("TerminalHitTerm")
            for descriptor_id in descriptor_ids
        )


@pytest.mark.parametrize("candidates", [1, 3])
@pytest.mark.parametrize("ablation", ["tube_only", "full"])
def test_tube_corridor_breakdown_and_describe_declare_weights(
    candidates: int, ablation: str
) -> None:
    """E2：走廊启用时 breakdown 分步与 describe 权重声明与 evaluate 同口径。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    ctx = _make_context(
        horizon=candidates,
        k_hit=min(2, candidates - 1),
        tube=_make_factory_tube(candidates),
        ablation_mode=ablation,
    )
    objective = build_objective(inputs, ctx, _EnvStub())
    descriptors = list(objective.local_cost.describe())  # type: ignore[attr-defined]
    corridor_rows = [
        descriptor for descriptor in descriptors
        if descriptor.id == "running:tube_corridor"
    ]
    assert len(corridor_rows) == 1
    corridor = corridor_rows[0]
    assert corridor.enabled is True
    assert len(corridor.weight_values) == candidates
    assert all(np.isfinite(corridor.weight_values))
    assert corridor.units == "m^-2"

    _, breakdown = _evaluate_sum_breakdown(objective, candidates)
    corridor_keys = [
        key for key in breakdown if key.startswith("running:tube_corridor:")
    ]
    assert len(corridor_keys) == candidates


def test_tube_ablation_none_keeps_plain_composite_cost() -> None:
    """M6 对照：ablation=none 不引入 tube 描述，普通击球分项保留。"""
    factory = DefaultObjectiveFactory()
    inputs = _prepare(factory, _make_spec())
    ctx = _make_context(horizon=3, k_hit=2, tube=_make_factory_tube(3), ablation_mode="none")
    objective = build_objective(inputs, ctx, _EnvStub())
    descriptor_ids = [descriptor.id for descriptor in objective.local_cost.describe()]  # type: ignore[attr-defined]
    assert not any("tube" in descriptor_id for descriptor_id in descriptor_ids)
    assert any(
        descriptor_id.startswith("terminal:")
        and descriptor_id.endswith("TerminalHitTerm")
        for descriptor_id in descriptor_ids
    )
