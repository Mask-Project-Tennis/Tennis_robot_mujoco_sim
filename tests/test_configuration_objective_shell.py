"""T6 目标配置壳（``cost.objective``）解析测试。

覆盖四类行为：

1. 默认配置（RM65 / R1D 两模式）不提供目标壳时 ``objective_spec`` 为 None，
   且不写 ``cost.objective`` 来源；
2. 合法壳（``tennis_hit`` / ``tennis_joint_reference``）在 resolve 期被严格
   解析为 ``ObjectiveSpec``，并在 ``sources`` 记录来源；
3. 壳结构 / ID / 参数 / 权重非法时 ``resolve_v12_config`` 直接抛 ValueError
   （不延后到回合编排），未知 cost 覆盖键仍拒绝；
4. ``Q_acceleration`` 允许显式非零有限值（生产默认仍为 0），dt<=0 仍拒绝。

测试全部纯 Python（不加载 MuJoCo），使用 ``argparse.Namespace`` 局部字段 +
resolver 内建缺省，与 ``tests/test_v12_config.py`` 的夹具保持一致。
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import pytest

from src.ilqt.objectives.types import ObjectiveSpec
from src.sim.configuration import ResolvedV12Config, resolve_v12_config
from src.sim.configuration.objectives import (
    MotionWeights,
    PhaseMotionWeights,
    resolve_motion_weights,
    resolve_objective_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ROBOTS_DIR = REPO_ROOT / "configs" / "robots"

#: 注入 task_overrides 时使用的显式选项集合（与既有 V12 测试一致）。
_TASK_OVERRIDE_EXPLICIT = frozenset({"--serve-box", "--task-overrides"})
_PHASES = ("far", "mid", "near")


def _args(**overrides: object) -> argparse.Namespace:
    """构造只含所需字段的局部 argparse.Namespace（其余走 resolver 缺省）。"""
    return argparse.Namespace(**overrides)


def _resolve_with_objective(shell: object) -> ResolvedV12Config:
    """以 task_overrides 注入 ``cost.objective`` 并解析 RM65 配置。"""
    return resolve_v12_config(
        _args(serve_box=True, task_overrides={"cost.objective": shell}),
        _TASK_OVERRIDE_EXPLICIT,
    )


# ---------------------------------------------------------------------------
# 默认：无目标壳
# ---------------------------------------------------------------------------


def test_rm65_default_has_no_objective_spec() -> None:
    """RM65 默认配置不提供目标壳：objective_spec 为 None，不写来源。"""
    resolved = resolve_v12_config(_args(serve_box=True), frozenset({"--serve-box"}))

    assert resolved.objective_spec is None
    assert resolved.cost_config["objective"] is None
    assert "cost.objective" not in resolved.sources


def test_r1d_default_has_no_objective_spec() -> None:
    """R1D 注册表默认配置同样不提供目标壳。"""
    resolved = resolve_v12_config(
        _args(robot_config=ROBOTS_DIR / "r1d_right.yaml"),
        frozenset({"--robot-config"}),
    )

    assert resolved.robot_id == "unitree_r1d"
    assert resolved.objective_spec is None
    assert "cost.objective" not in resolved.sources


# ---------------------------------------------------------------------------
# 合法壳：tennis_hit / tennis_joint_reference
# ---------------------------------------------------------------------------


def test_tennis_hit_shell_resolves() -> None:
    """tennis_hit 空参数壳解析成功，并在 sources 记录来源。"""
    resolved = _resolve_with_objective({"id": "tennis_hit", "params": {}})

    spec = resolved.objective_spec
    assert isinstance(spec, ObjectiveSpec)
    assert spec.id == "tennis_hit"
    assert spec.spec_version == 1
    assert spec.params == {}
    assert resolved.sources["cost.objective"] == "V12 配置"


def test_tennis_joint_reference_shell_resolves_with_defaults() -> None:
    """joint_reference 相对路径壳解析成功，权重缺省值被显式填充。"""
    relative_path = "experiments/reference/joint_reference.npz"
    resolved = _resolve_with_objective(
        {
            "spec_version": 1,
            "id": "tennis_joint_reference",
            "params": {"reference_path": relative_path},
        }
    )

    spec = resolved.objective_spec
    assert isinstance(spec, ObjectiveSpec)
    assert spec.id == "tennis_joint_reference"
    assert spec.spec_version == 1
    assert spec.params["reference_path"] == relative_path
    assert float(spec.params["reference_weight"]) == pytest.approx(1.0)
    assert float(spec.params["terminal_reference_weight"]) == pytest.approx(0.0)
    assert resolved.sources["cost.objective"] == "V12 配置"


# ---------------------------------------------------------------------------
# 非法壳：resolve 期严格失败
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shell", "match"),
    [
        ({"params": {}}, "缺少必填键 id"),
        ({"id": "custom_objective"}, "未知目标 id"),
        ({"id": "tennis_hit", "spec_version": 2}, "spec_version"),
        ({"id": "tennis_hit", "spec_version": 0}, "spec_version"),
        ({"id": "tennis_hit", "unexpected": 1}, "只允许键"),
        (
            {"id": "tennis_hit", "params": {"reference_path": "a"}},
            "不接受目标参数",
        ),
        ({"id": "tennis_joint_reference", "params": {}}, "reference_path"),
        (
            {
                "id": "tennis_joint_reference",
                "params": {"reference_path": "a", "reference_weight": 0.0},
            },
            "reference_weight",
        ),
        (
            {
                "id": "tennis_joint_reference",
                "params": {"reference_path": "a", "reference_weight": -1.0},
            },
            "reference_weight",
        ),
        (
            {
                "id": "tennis_joint_reference",
                "params": {
                    "reference_path": "a",
                    "terminal_reference_weight": -0.1,
                },
            },
            "terminal_reference_weight",
        ),
    ],
)
def test_invalid_objective_shell_fails_at_resolve(
    shell: dict[str, object], match: str
) -> None:
    """非法目标壳在 resolve_v12_config 期抛 ValueError（不静默降级）。"""
    with pytest.raises(ValueError, match=match):
        _resolve_with_objective(shell)


def test_non_mapping_objective_shell_fails() -> None:
    """target 壳不是映射时 resolve 期 ValueError。"""
    with pytest.raises(ValueError, match="映射"):
        _resolve_with_objective("tennis_hit")


def test_unknown_cost_override_key_still_rejected() -> None:
    """新增目标壳不放宽其他 cost 覆盖键白名单。"""
    with pytest.raises(ValueError, match="非法任务覆盖键"):
        resolve_v12_config(
            _args(
                serve_box=True,
                task_overrides={"cost.objective_extra": {"id": "tennis_hit"}},
            ),
            _TASK_OVERRIDE_EXPLICIT,
        )


# ---------------------------------------------------------------------------
# 纯函数 resolve_objective_spec
# ---------------------------------------------------------------------------


def test_resolve_objective_spec_without_shell_returns_none() -> None:
    """None、缺 objective、objective 为 None 均返回 None。"""
    assert resolve_objective_spec(None) is None
    assert resolve_objective_spec({}) is None
    assert resolve_objective_spec({"objective": None}) is None


def test_resolve_objective_spec_rejects_non_mapping() -> None:
    """cost_config / objective 非映射时抛 ValueError。"""
    with pytest.raises(ValueError, match="cost_config"):
        resolve_objective_spec("bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cost.objective"):
        resolve_objective_spec({"objective": "tennis_hit"})


def test_resolve_objective_spec_parses_shell() -> None:
    """纯函数入口与 resolve_v12_config 使用同一严格 schema。"""
    spec = resolve_objective_spec(
        {
            "objective": {
                "id": "tennis_joint_reference",
                "params": {"reference_path": "a.npz"},
            }
        }
    )
    assert spec is not None
    assert spec.id == "tennis_joint_reference"
    assert spec.params["reference_path"] == "a.npz"


# ---------------------------------------------------------------------------
# objective_spec 字段：类型校验与相等性
# ---------------------------------------------------------------------------


def test_objective_spec_field_rejects_invalid_type() -> None:
    """ResolvedV12Config 构造期校验 objective_spec 只接受 None/ObjectiveSpec。"""
    resolved = resolve_v12_config(_args(serve_box=True), frozenset({"--serve-box"}))
    with pytest.raises(TypeError, match="ObjectiveSpec"):
        dataclasses.replace(resolved, objective_spec=object())


def test_objective_spec_participates_in_equality() -> None:
    """objective_spec 参与 ResolvedV12Config.__eq__ 比较。"""
    resolved = resolve_v12_config(_args(serve_box=True), frozenset({"--serve-box"}))
    spec = ObjectiveSpec(id="tennis_hit", params={})
    with_spec = dataclasses.replace(resolved, objective_spec=spec)

    assert with_spec != resolved
    assert with_spec == dataclasses.replace(resolved, objective_spec=spec)


# ---------------------------------------------------------------------------
# Q_acceleration 允许显式非零；dt<=0 仍拒绝
# ---------------------------------------------------------------------------


def test_nonzero_acceleration_weight_resolves() -> None:
    """通过 cost.motion_weights 新定义显式给非零 Q_acceleration 可解析。"""
    new_weights = {
        phase: {
            "Q_velocity": 1.0,
            "Q_control_difference": 0.0,
            "Q_acceleration": 0.5,
        }
        for phase in _PHASES
    }
    resolved = resolve_v12_config(
        _args(
            serve_box=True,
            task_overrides={"cost.motion_weights": new_weights},
        ),
        _TASK_OVERRIDE_EXPLICIT,
    )

    weights = MotionWeights(
        **{
            phase: PhaseMotionWeights(
                **resolved.cost_config["motion_weights"][phase]
            )
            for phase in _PHASES
        }
    )
    assert weights.far.Q_acceleration == pytest.approx(0.5)
    assert weights.mid.Q_acceleration == pytest.approx(0.5)
    assert weights.near.Q_acceleration == pytest.approx(0.5)


@pytest.mark.parametrize("dt", [0.0, -0.005])
def test_nonpositive_dt_still_rejected(dt: float) -> None:
    """Q_acceleration 放行不改变 dt 必须为有限正数的约束。"""
    with pytest.raises(ValueError, match="dt"):
        resolve_motion_weights({}, {}, dt)


# ---------------------------------------------------------------------------
# 产物侧：resolved 配置 JSON 往返（T6 目标壳）
# ---------------------------------------------------------------------------


def test_objective_spec_config_codec_roundtrip() -> None:
    """目标壳经 artifacts config codec 往返后保持 JSON 原生与语义一致。"""
    import json

    from src.sim.artifacts.config_codec import config_from_dict, config_to_dict

    config = _resolve_with_objective(
        {
            "spec_version": 1,
            "id": "tennis_joint_reference",
            "params": {
                "reference_path": "refs/example_reference.yaml",
                "reference_weight": 2.0,
                "terminal_reference_weight": 0.5,
            },
        }
    )
    assert isinstance(config.objective_spec, ObjectiveSpec)
    payload = config_to_dict(config)
    # 必须可被标准 JSON 编码（不能把实现 dataclass 泄漏进产物）。
    json.dumps(payload)
    assert payload["objective_spec"] == {
        "spec_version": 1,
        "id": "tennis_joint_reference",
        "params": {
            "reference_path": "refs/example_reference.yaml",
            "reference_weight": 2.0,
            "terminal_reference_weight": 0.5,
        },
    }
    restored = config_from_dict(payload)
    assert restored.objective_spec == config.objective_spec
    assert config_to_dict(restored) == payload
