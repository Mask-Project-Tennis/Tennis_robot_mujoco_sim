"""B1 配置解析迁移回归测试。

锁定 ``src/sim/v12_config.py`` → ``src/sim/configuration/`` 迁移的对外契约：

- 旧 facade 与新模块导出同一对象（``is`` 相同），``__all__`` 保持不变；
- 仓库根常量指向工作树根（``parents[3]``），从任意 cwd 解析仍读仓库 ``configs/``；
- ``False`` / ``0`` / ``None`` 等显式值不被 truthiness 吞掉；
- R1D 注册表路径始终为仓库 ``configs/`` 下的绝对路径；
- 旧模块的属性 patch 仍可拦截 ``v12_config.resolve_v12_config`` 调用；
- 旧文件不再包含第二份解析实现，内部模块保持单向依赖。
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import src.sim.configuration.types as configuration_types
import src.sim.v12_config as legacy
from src.ilqt.cost_terms import SmoothnessTerm
from src.sim import configuration
from src.sim.configuration import resolution, validation
from src.sim.configuration.objectives import (
    MOTION_WEIGHTS_VERSION,
    MotionWeights,
    PhaseMotionWeights,
    WeightMigrationReport,
    is_normalized_motion_weights_snapshot,
    normalized_motion_weights_snapshot,
    resolve_motion_weights,
    resolve_mpc_config_motion_weights,
    select_motion_phase,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "configs"
ROBOTS_DIR = CONFIGS_DIR / "robots"

# 迁移前后必须逐字保持的旧 facade 导出清单。
_LEGACY_EXPORTS = [
    "R1D_V12_REGISTRY",
    "R1DConfigRegistry",
    "ResolvedV12Config",
    "normalize_explicit_options",
    "resolve_v12_config",
]

# 每个公有名迁移后的真实定义模块。
_EXPECTED_MODULE = {
    "ResolvedV12Config": "src.sim.configuration.types",
    "R1DConfigRegistry": "src.sim.configuration.selection",
    "R1D_V12_REGISTRY": "src.sim.configuration.selection",
    "normalize_explicit_options": "src.sim.configuration.overrides",
    "resolve_v12_config": "src.sim.configuration.resolution",
}


def _args(**overrides: Any) -> argparse.Namespace:
    """构造与 V12 argparse 命名空间等价的最小对象。"""
    return argparse.Namespace(**overrides)


def _resolve_rm65(
    explicit: frozenset[str] | None = None,
    **overrides: Any,
) -> configuration.ResolvedV12Config:
    """用 RM65 旧路径解析一份配置快照。"""
    return configuration.resolve_v12_config(_args(**overrides), explicit)


def revision_paths() -> tuple[Path, Path]:
    """返回 registry 专用任务的右臂 profile 与 task 配置文件路径。"""
    from src.sim.configuration.selection import (
        _R1D_RIGHT_PROFILE_PATH,
        _R1D_TASK_CONFIG_PATH,
    )

    return _R1D_RIGHT_PROFILE_PATH.resolve(), _R1D_TASK_CONFIG_PATH.resolve()


@pytest.mark.parametrize("name", _LEGACY_EXPORTS)
def test_legacy_facade_reexports_identical_objects(name: str) -> None:
    """旧 facade 与新模块必须导出同一对象，且定义位置指向新模块。"""
    old = getattr(legacy, name)
    new = getattr(configuration, name)
    assert old is new
    if name == "R1D_V12_REGISTRY":
        # 注册表是 MappingProxyType 实例，没有 __module__；改为锁定元素类型。
        assert type(old).__name__ == "mappingproxy"
        assert all(
            isinstance(entry, configuration.R1DConfigRegistry)
            for entry in old.values()
        )
        return
    assert old.__module__ == _EXPECTED_MODULE[name]


def test_legacy_all_and_private_override_table_unchanged() -> None:
    """旧 ``__all__`` 顺序不变，私有 ``_OVERRIDE_VALIDATORS`` 仍可导入。"""
    assert legacy.__all__ == _LEGACY_EXPORTS
    assert legacy._OVERRIDE_VALIDATORS is validation._OVERRIDE_VALIDATORS
    # 旧调用点（scripts/exp/run_r1d_paper_smoke.py）依赖该私有名可导入。
    assert "mpc.total_horizon" in legacy._OVERRIDE_VALIDATORS
    assert legacy._ConfigDict is configuration_types._ConfigDict


def test_repo_root_constant_points_to_worktree_root() -> None:
    """仓库根常量来自 ``configuration/resolution.py`` 的 ``parents[3]``。"""
    resolution_file = Path(inspect.getsourcefile(resolution.resolve_v12_config)).resolve()
    assert resolution_file == (REPO_ROOT / "src" / "sim" / "configuration" / "resolution.py")
    assert resolution._REPO_ROOT == REPO_ROOT
    assert resolution._CONFIGS_DIR == CONFIGS_DIR
    assert resolution._CONFIGS_DIR.is_dir()


def test_exported_entry_defined_in_resolution_module() -> None:
    """导出入口必须唯一，旧文件不得保留第二份解析实现。"""
    assert configuration.resolve_v12_config is legacy.resolve_v12_config
    assert inspect.getsourcefile(legacy.resolve_v12_config) == str(
        REPO_ROOT / "src" / "sim" / "configuration" / "resolution.py"
    )
    facade_source = Path(legacy.__file__).read_text(encoding="utf-8")
    assert "def resolve_v12_config" not in facade_source
    assert "def _finalize" not in facade_source
    assert "def normalize_explicit_options" not in facade_source


def test_resolve_from_foreign_cwd_keeps_repo_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """离开仓库 cwd 后仍从仓库 ``configs/`` 读取，并输出到仓库 ``results/``。"""
    monkeypatch.chdir(tmp_path)
    assert Path.cwd() == tmp_path

    resolved = _resolve_rm65()

    assert resolved.sources["dt"] == "default.yaml"
    assert resolved.sources["cost.Q_p"] == "v5_active_hit.yaml"
    assert resolved.sources["hitting.racket_speed"] == "v5_active_hit.yaml"
    assert (CONFIGS_DIR / "default.yaml").is_file()
    assert resolved.output_dir == (REPO_ROOT / "results").resolve()
    assert resolved.output_dir != (tmp_path / "results").resolve()


def test_r1d_registry_paths_are_absolute_under_repo_configs() -> None:
    """注册表键与三个路径必须是仓库 ``configs/`` 下的绝对路径。"""
    right_profile = (ROBOTS_DIR / "r1d_right.yaml").resolve()
    assert right_profile in configuration.R1D_V12_REGISTRY
    # 注册表专用路径常量也必须落在仓库 configs/ 下。
    assert revision_paths() == (right_profile, CONFIGS_DIR / "r1d_v12.yaml")
    entry = configuration.R1D_V12_REGISTRY[right_profile]
    assert entry.side == "right"
    for path in (right_profile, entry.runtime_path, entry.task_path, entry.racket_path):
        assert path.is_absolute()
        assert path.is_file()
        assert path.is_relative_to(CONFIGS_DIR)


def test_r1d_selection_from_foreign_cwd_uses_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """离开仓库 cwd 后 R1D 仍按注册表的绝对路径完成选择。"""
    monkeypatch.chdir(tmp_path)
    resolved = configuration.resolve_v12_config(
        _args(robot_config=ROBOTS_DIR / "r1d_right.yaml"),
        frozenset({"--robot-config"}),
    )
    assert resolved.robot_id == "unitree_r1d"
    assert resolved.task_mode == "r1d_overlay"
    assert resolved.task_path == (CONFIGS_DIR / "r1d_v12.yaml").resolve()
    assert resolved.runtime_path == (
        CONFIGS_DIR / "robots" / "r1d_v12_runtime_right.yaml"
    ).resolve()
    assert resolved.sources["robot_profile_path"] == "cli:--robot-config"
    assert resolved.sources["target.center"] == "r1d_v12.yaml"


def test_explicit_false_flag_is_not_swallowed() -> None:
    """显式 ``--position-mode=False`` 不应被 truthiness 误判为启用。"""
    resolved = _resolve_rm65(
        frozenset({"--position-mode"}),
        position_mode=False,
    )
    assert resolved.actuator_mode == "torque"
    assert resolved.feedforward is None
    assert resolved.kp is None
    assert resolved.kd is None
    assert resolved.explicit_options == frozenset({"position_mode"})


def test_seed_zero_and_zero_weight_are_preserved() -> None:
    """显式 ``--seed 0`` 与 ``--Q-tcp-soft 0`` 必须保留为 0，而非 None。"""
    resolved = _resolve_rm65(
        frozenset({"--seed", "--Q-tcp-soft"}),
        seed=0,
        Q_tcp_soft=0.0,
    )
    assert resolved.seed == 0
    assert resolved.mpc_config["Q_tcp_soft"] == 0.0
    assert resolved.sources["seed"] == "cli:--seed"
    assert resolved.sources["mpc.Q_tcp_soft"] == "cli:--Q-tcp-soft"
    assert resolved.explicit_options == frozenset({"seed", "q_tcp_soft"})


def test_none_seed_is_preserved_but_tracked_as_explicit() -> None:
    """``None`` 与“未提供”在 explicit_options 中仍可区分。"""
    resolved = _resolve_rm65(frozenset({"--seed"}), seed=None)
    assert resolved.seed is None
    assert "--seed" in {f"--{name.replace('_', '-')}" for name in resolved.explicit_options}


def test_false_boolean_task_override_is_not_swallowed() -> None:
    """位置模式下任务覆盖 ``feedforward=False`` 必须写入并保留来源。"""
    resolved = _resolve_rm65(
        frozenset({"task_overrides", "--position-mode"}),
        position_mode=True,
        task_overrides={"actuator": {"feedforward": False}},
    )
    assert resolved.feedforward is False
    assert resolved.sources["actuator.feedforward"] == "task_overrides"


def test_false_use_r_decay_override_is_not_swallowed() -> None:
    """力矩模式下 ``mpc.use_r_decay=False`` 覆盖必须保留。"""
    resolved = _resolve_rm65(
        frozenset({"task_overrides"}),
        task_overrides={"mpc": {"use_r_decay": False}},
    )
    assert resolved.mpc_config["use_r_decay"] is False
    assert resolved.sources["mpc.use_r_decay"] == "task_overrides"


def test_normalize_explicit_options_handles_flags_and_actions() -> None:
    """字符串旗标与 argparse Action 都归一化为小写 dest。"""
    action = argparse.Action(option_strings=["--ball-speed"], dest="ball_speed")
    normalized = configuration.normalize_explicit_options(
        ["--serve-box", "Q_tcp_soft", action]
    )
    assert normalized == frozenset({"serve_box", "q_tcp_soft", "ball_speed"})


def test_legacy_module_patch_intercepts_attribute_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """旧模块属性 patch 仍可拦截 ``v12_config.resolve_v12_config`` 调用。

    注意：这只覆盖“通过模块属性调用”的消费点；迁移前就
    ``from src.sim.v12_config import resolve_v12_config`` 的调用方在 import
    时已绑定原函数，需在主代理的 patch 点清单里单独处理。
    """
    sentinel = object()

    def fake_resolve(
        args: argparse.Namespace | None = None,
        explicit_options: Any = None,
    ) -> object:
        return sentinel

    monkeypatch.setattr(legacy, "resolve_v12_config", fake_resolve)
    assert legacy.resolve_v12_config() is sentinel
    # 新入口不受旧 facade 属性 patch 影响。
    assert configuration.resolve_v12_config is not fake_resolve


def test_legacy_module_unittest_patch_intercepts_attribute_calls() -> None:
    """``unittest.mock.patch`` 仍能拦截旧模块属性入口。"""
    from unittest import mock

    sentinel = object()
    with mock.patch(
        "src.sim.v12_config.resolve_v12_config", return_value=sentinel
    ) as patched:
        assert legacy.resolve_v12_config() is sentinel
        patched.assert_called_once()
    # patch 退出后恢复原对象（仍是新模块入口）。
    assert legacy.resolve_v12_config is configuration.resolve_v12_config


# 每个模块允许依赖的同包模块之外的上层模块（其余同包 import 视为违规）。
_FORBIDDEN_DEPENDENCIES: dict[str, set[str]] = {
    "types": {"validation", "defaults", "selection", "overrides", "resolution"},
    "validation": {"defaults", "selection", "overrides", "resolution"},
    "defaults": {"overrides", "resolution"},
    "selection": {"overrides", "resolution"},
    "overrides": {"resolution"},
    "resolution": set(),
}


def _runtime_imports(source: str) -> set[str]:
    """收集模块运行期（排除 ``TYPE_CHECKING`` 分支）的同包依赖名。"""
    import ast

    tree = ast.parse(source)
    imported: set[str] = set()

    def visit(node: object) -> None:
        if isinstance(node, ast.ImportFrom) and node.module:
            prefix = "src.sim.configuration."
            if node.module.startswith(prefix):
                imported.add(node.module[len(prefix) :])
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
        ):
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return imported


@pytest.mark.parametrize("module_name", sorted(_FORBIDDEN_DEPENDENCIES))
def test_internal_modules_have_single_direction_dependencies(module_name: str) -> None:
    """同包模块不得反向 import 上层模块（``TYPE_CHECKING`` 不算运行期依赖）。"""
    module = __import__(
        f"src.sim.configuration.{module_name}", fromlist=[module_name]
    )
    source = Path(module.__file__).read_text(encoding="utf-8")
    forbidden = _runtime_imports(source) & _FORBIDDEN_DEPENDENCIES[module_name]
    assert not forbidden, f"{module_name}.py 反向依赖: {sorted(forbidden)}"


def test_types_module_has_no_upward_dependency() -> None:
    """``types.py`` 不得 import resolution / defaults 等上层模块。"""
    source = Path(configuration_types.__file__).read_text(encoding="utf-8")
    assert "configuration.resolution" not in source
    assert "configuration.defaults" not in source
    assert "from src.sim.v12_config" not in source
    assert "import src.sim.v12_config" not in source
    assert not hasattr(configuration_types, "resolve_v12_config")


# ---------------------------------------------------------------------------
# B2/T4：旧平滑权重 → 阶段运动权重（motion weights）单次迁移
# ---------------------------------------------------------------------------
#
# 手算夹具是**测试输入，不是生产默认**（生产默认见 configs/default.yaml）：
#   dt = 0.005
#   Q_qdot = 0.001, Q_qddot = 0.0005, Q_du = 0.001
#   far/mid/near 倍率 = 1/2/0（Q_qdot_mult / Q_qddot_mult / Q_du_mult 同阶段一致）
#
# 逐阶段公式（旧口径 Q_qddot 实际贡献 qdot/dt，故按 dt² 折算为速度权重）：
#   W_velocity = Q_qdot*m_dot + Q_qddot*m_ddot/dt²
#   far  = 0.001*1 + 0.0005*1/0.005² = 0.001 + 20.0 = 20.001
#   mid  = 0.001*2 + 0.0005*2/0.005² = 0.002 + 40.0 = 40.002
#   near = 0.001*0 + 0.0005*0/0.005² = 0.0
#   W_control_difference = Q_du*m_du = 0.001 / 0.002 / 0.0
#   W_acceleration = 0（本批次不启用离散加速度项）
_DT_FIXTURE = 0.005
_Q_QDOT_FIXTURE = 0.001
_Q_QDDOT_FIXTURE = 0.0005
_Q_DU_FIXTURE = 0.001
_STAGE_MULTS_FIXTURE: dict[str, tuple[float, float, float]] = {
    "far": (1.0, 1.0, 1.0),
    "mid": (2.0, 2.0, 2.0),
    "near": (0.0, 0.0, 0.0),
}
_EXPECTED_Q_VELOCITY = {"far": 20.001, "mid": 40.002, "near": 0.0}
_EXPECTED_Q_CONTROL_DIFFERENCE = {"far": 0.001, "mid": 0.002, "near": 0.0}


def _legacy_cost_fixture() -> dict[str, object]:
    """构造旧平滑键的最小 cost 映射（测试输入，非生产默认）。"""
    return {
        "Q_qdot": _Q_QDOT_FIXTURE,
        "Q_qddot": _Q_QDDOT_FIXTURE,
        "Q_du": _Q_DU_FIXTURE,
        "stage_weights": {
            stage: {
                "Q_qdot_mult": mults[0],
                "Q_qddot_mult": mults[1],
                "Q_du_mult": mults[2],
            }
            for stage, mults in _STAGE_MULTS_FIXTURE.items()
        },
    }


def _baseline_sources_fixture() -> dict[str, str]:
    """构造 V12 基线来源：旧默认来自 YAML，不是用户显式覆盖。"""
    sources = {
        "dt": "default.yaml",
        "cost.Q_qdot": "v5_active_hit.yaml",
        "cost.Q_qddot": "v5_active_hit.yaml",
        "cost.Q_du": "v5_active_hit.yaml",
    }
    for stage in _STAGE_MULTS_FIXTURE:
        for key in ("Q_qdot_mult", "Q_qddot_mult", "Q_du_mult"):
            sources[f"cost.stage_weights.{stage}.{key}"] = "default.yaml"
    return sources


def _new_weights_fixture() -> dict[str, dict[str, float]]:
    """构造完整新定义三阶段权重（测试输入，非生产默认）。"""
    return {
        stage: {
            "Q_velocity": _EXPECTED_Q_VELOCITY[stage],
            "Q_control_difference": _EXPECTED_Q_CONTROL_DIFFERENCE[stage],
            "Q_acceleration": 0.0,
        }
        for stage in _STAGE_MULTS_FIXTURE
    }


def test_motion_weights_fixture_matches_hand_computation() -> None:
    """手算夹具：旧键单次迁移得到冻结三阶段权重与可审计报告。"""
    weights, report = resolve_motion_weights(
        _legacy_cost_fixture(), _baseline_sources_fixture(), _DT_FIXTURE
    )

    assert isinstance(weights, MotionWeights)
    for stage in _STAGE_MULTS_FIXTURE:
        phase = getattr(weights, stage)
        assert isinstance(phase, PhaseMotionWeights)
        assert phase.Q_velocity == pytest.approx(_EXPECTED_Q_VELOCITY[stage])
        assert phase.Q_control_difference == pytest.approx(
            _EXPECTED_Q_CONTROL_DIFFERENCE[stage]
        )
        assert phase.Q_acceleration == 0.0

    assert isinstance(report, WeightMigrationReport)
    assert report.migration_version == MOTION_WEIGHTS_VERSION
    assert report.dt == pytest.approx(_DT_FIXTURE)
    assert report.already_normalized is False
    assert len(report.phases) == 3
    assert [phase.phase for phase in report.phases] == ["far", "mid", "near"]
    # 报告记录逐阶段公式/输入/结果，且来源可追溯
    for phase_report in report.phases:
        assert "Q_qddot" in phase_report.velocity_formula
        assert "dt" in phase_report.velocity_formula
        assert phase_report.Q_velocity == pytest.approx(
            _EXPECTED_Q_VELOCITY[phase_report.phase]
        )
        assert phase_report.qdot_multiplier == pytest.approx(
            _STAGE_MULTS_FIXTURE[phase_report.phase][0]
        )
    assert report.sources["cost.Q_qdot"] == "v5_active_hit.yaml"
    assert report.sources["cost.Q_qddot"] == "v5_active_hit.yaml"
    assert report.sources["cost.Q_du"] == "v5_active_hit.yaml"
    assert set(report.legacy_keys) >= {"cost.Q_qdot", "cost.Q_qddot", "cost.Q_du"}
    # 报告必须可 JSON 序列化（供产物审计）
    json.dumps(report.to_dict(), ensure_ascii=False)
    assert report.to_dict()["migration_version"] == MOTION_WEIGHTS_VERSION


def test_legacy_local_terms_equal_converted_single_velocity_weight() -> None:
    """旧两个局部速度项（值/导数）与迁移后的单速度权重逐阶段等价。"""
    rng = np.random.default_rng(20261130)
    qdot = rng.normal(scale=0.5, size=3)
    state = np.concatenate([np.zeros(3), qdot])
    u = rng.normal(scale=0.1, size=3)
    u_prev = rng.normal(scale=0.1, size=3)

    for stage, mults in _STAGE_MULTS_FIXTURE.items():
        m_dot, m_ddot, m_du = mults
        legacy_term = SmoothnessTerm(
            Q_qdot=_Q_QDOT_FIXTURE,
            Q_qddot=_Q_QDDOT_FIXTURE,
            Q_du=_Q_DU_FIXTURE,
            NQ=3,
            NX=6,
            NU=3,
            dt=_DT_FIXTURE,
        )
        legacy_term.set_smoothness_scale(m_dot, m_ddot, m_du)
        legacy_term.set_u_prev(u_prev)
        converted = SmoothnessTerm(
            Q_qdot=_EXPECTED_Q_VELOCITY[stage],
            Q_qddot=0.0,
            Q_du=_EXPECTED_Q_CONTROL_DIFFERENCE[stage],
            NQ=3,
            NX=6,
            NU=3,
            dt=_DT_FIXTURE,
        )
        converted.set_u_prev(u_prev)

        # 值等价：手工算出迁移后单速度权重 + 控制变化项
        du = u - u_prev
        manual = 0.5 * _EXPECTED_Q_VELOCITY[stage] * float(qdot @ qdot)
        manual += 0.5 * _EXPECTED_Q_CONTROL_DIFFERENCE[stage] * float(du @ du)
        assert converted.running_cost(state, u, 1, None) == pytest.approx(
            manual, rel=1e-12, abs=0.0
        )
        assert legacy_term.running_cost(state, u, 1, None) == pytest.approx(
            converted.running_cost(state, u, 1, None), rel=1e-12, abs=0.0
        )

        # 导数等价：旧 Q_qdot 项 + Q_qddot/dt² 项 = 新单 Q_velocity 项
        legacy_derivs = legacy_term.running_derivatives(state, u, 1, None)
        converted_derivs = converted.running_derivatives(state, u, 1, None)
        legacy_l_x = np.zeros(6) if legacy_derivs.l_x is None else legacy_derivs.l_x
        converted_l_x = (
            np.zeros(6) if converted_derivs.l_x is None else converted_derivs.l_x
        )
        np.testing.assert_allclose(legacy_l_x, converted_l_x, rtol=1e-12, atol=1e-15)
        legacy_l_xx = (
            np.zeros((6, 6)) if legacy_derivs.l_xx is None else legacy_derivs.l_xx
        )
        converted_l_xx = (
            np.zeros((6, 6)) if converted_derivs.l_xx is None else converted_derivs.l_xx
        )
        np.testing.assert_allclose(legacy_l_xx, converted_l_xx, rtol=1e-12, atol=1e-15)
        legacy_l_u = np.zeros(3) if legacy_derivs.l_u is None else legacy_derivs.l_u
        converted_l_u = (
            np.zeros(3) if converted_derivs.l_u is None else converted_derivs.l_u
        )
        np.testing.assert_allclose(legacy_l_u, converted_l_u, rtol=1e-12, atol=1e-15)


def test_motion_weights_are_frozen_and_validated() -> None:
    """权重构建后不可变；负权重早失败，Q_acceleration 允许显式非负有限值。"""
    phase = PhaseMotionWeights(
        Q_velocity=1.0, Q_control_difference=0.5, Q_acceleration=0.0
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        phase.Q_velocity = 2.0  # type: ignore[misc]

    weights = MotionWeights(far=phase, mid=phase, near=phase)
    with pytest.raises(dataclasses.FrozenInstanceError):
        weights.far = phase  # type: ignore[misc]

    with pytest.raises(ValueError, match="大于等于 0"):
        PhaseMotionWeights(
            Q_velocity=-1.0, Q_control_difference=0.0, Q_acceleration=0.0
        )
    # T6：离散加速度权重允许显式非负有限值（生产默认仍为 0，
    # 后端可用性由 objectives 工厂在 prepare 期声明）。
    accelerated = PhaseMotionWeights(
        Q_velocity=1.0, Q_control_difference=0.0, Q_acceleration=0.25
    )
    assert accelerated.Q_acceleration == pytest.approx(0.25)
    with pytest.raises(ValueError, match="Q_acceleration"):
        PhaseMotionWeights(
            Q_velocity=1.0, Q_control_difference=0.0, Q_acceleration=-0.25
        )
    with pytest.raises(ValueError, match="有限"):
        PhaseMotionWeights(
            Q_velocity=1.0, Q_control_difference=0.0, Q_acceleration=float("nan")
        )


@pytest.mark.parametrize("dt", [0.0, -0.005, float("nan"), float("inf"), True])
def test_motion_weights_reject_invalid_dt(dt: object) -> None:
    """dt 必须为有限正数（bool 不是合法 dt）。"""
    with pytest.raises(ValueError, match="dt"):
        resolve_motion_weights(_legacy_cost_fixture(), {}, dt)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("Q_qdot", -0.001, "大于等于 0"),
        ("Q_qddot", float("nan"), "有限"),
        ("Q_du", float("inf"), "有限"),
    ],
)
def test_motion_weights_reject_invalid_legacy_weights(
    key: str, value: float, match: str
) -> None:
    """旧权重为负/非有限时拒绝迁移。"""
    cost = _legacy_cost_fixture()
    cost[key] = value
    with pytest.raises(ValueError, match=match):
        resolve_motion_weights(cost, {}, _DT_FIXTURE)


def test_motion_weights_new_definition_requires_complete_phases() -> None:
    """新定义必须三阶段三键完整；未知阶段/键拒绝，非零加速度接受。"""
    complete = _new_weights_fixture()

    missing_phase = {k: dict(v) for k, v in complete.items() if k != "near"}
    with pytest.raises(ValueError, match="near"):
        resolve_motion_weights(
            {"motion_weights": missing_phase}, {}, _DT_FIXTURE
        )

    missing_field = {k: dict(v) for k, v in complete.items()}
    del missing_field["far"]["Q_acceleration"]
    with pytest.raises(ValueError, match="Q_acceleration"):
        resolve_motion_weights(
            {"motion_weights": missing_field}, {}, _DT_FIXTURE
        )

    unknown_phase = {k: dict(v) for k, v in complete.items()}
    unknown_phase["sideways"] = dict(complete["far"])
    with pytest.raises(ValueError, match="未知"):
        resolve_motion_weights(
            {"motion_weights": unknown_phase}, {}, _DT_FIXTURE
        )

    unknown_field = {k: dict(v) for k, v in complete.items()}
    unknown_field["far"]["Q_jerk"] = 1.0
    with pytest.raises(ValueError, match="未知"):
        resolve_motion_weights(
            {"motion_weights": unknown_field}, {}, _DT_FIXTURE
        )

    nonzero_acceleration = {k: dict(v) for k, v in complete.items()}
    nonzero_acceleration["mid"]["Q_acceleration"] = 0.5
    accelerated_weights, _ = resolve_motion_weights(
        {"motion_weights": nonzero_acceleration}, {}, _DT_FIXTURE
    )
    assert accelerated_weights.mid.Q_acceleration == pytest.approx(0.5)


def test_motion_weights_reject_mixed_new_and_explicit_legacy() -> None:
    """新定义与显式旧键同时提供时拒绝；旧 YAML 默认不算显式冲突。"""
    cost = _legacy_cost_fixture()
    cost["motion_weights"] = _new_weights_fixture()

    explicit_sources = _baseline_sources_fixture()
    explicit_sources["cost.Q_du"] = "task_overrides"
    with pytest.raises(ValueError, match="同时"):
        resolve_motion_weights(cost, explicit_sources, _DT_FIXTURE)

    # 旧默认来源（default/v5_active_hit/mpc/V12 字面量）不是用户显式覆盖
    weights, report = resolve_motion_weights(
        cost, _baseline_sources_fixture(), _DT_FIXTURE
    )
    assert weights.far.Q_velocity == pytest.approx(
        _new_weights_fixture()["far"]["Q_velocity"]
    )
    assert report.already_normalized is False

    # 显式旧键但未同时给新定义：正常迁移
    legacy_only = _legacy_cost_fixture()
    explicit_legacy_sources = _baseline_sources_fixture()
    explicit_legacy_sources["cost.Q_du"] = "task_overrides"
    migrated, _ = resolve_motion_weights(
        legacy_only, explicit_legacy_sources, _DT_FIXTURE
    )
    assert migrated.mid.Q_velocity == pytest.approx(40.002)


def test_normalized_snapshot_is_idempotent_and_never_remigrates() -> None:
    """规范化快照带版本标记；二次解析读取快照、不再迁移。"""
    weights, _ = resolve_motion_weights(
        _legacy_cost_fixture(), _baseline_sources_fixture(), _DT_FIXTURE
    )
    snapshot = normalized_motion_weights_snapshot(weights)
    assert is_normalized_motion_weights_snapshot(snapshot)
    assert snapshot["motion_weights_version"] == MOTION_WEIGHTS_VERSION
    json.dumps(snapshot, ensure_ascii=False)

    replayed, replay_report = resolve_motion_weights(snapshot, {}, _DT_FIXTURE)
    assert replayed == weights
    assert replay_report.already_normalized is True
    assert replay_report.legacy_keys == ()
    assert replay_report.to_dict()["already_normalized"] is True

    # 版本标记错误必须早失败，不能把未知格式当旧键迁移
    bad_version = dict(snapshot)
    bad_version["motion_weights_version"] = "motion-weights-v0"
    with pytest.raises(ValueError, match="版本"):
        resolve_motion_weights(bad_version, {}, _DT_FIXTURE)


@pytest.mark.parametrize(
    ("k_hit", "expected"),
    [(51, "far"), (50, "mid"), (21, "mid"), (20, "near"), (0, "near")],
)
def test_select_motion_phase_matches_replan_thresholds(
    k_hit: int, expected: str
) -> None:
    """阶段选择沿用源码事实 k_hit>50 far / >20 mid / 其余 near。"""
    assert select_motion_phase(k_hit) == expected


def test_select_motion_phase_rejects_negative_hit_step() -> None:
    """k_hit 必须为非负整数：-1 与 None 均拒绝（不静默映射到 near）。"""
    with pytest.raises(ValueError, match="k_hit"):
        select_motion_phase(-1)
    with pytest.raises(ValueError, match="k_hit"):
        select_motion_phase(None)  # type: ignore[arg-type]


def test_motion_weights_for_hit_step_selects_phase() -> None:
    """MotionWeights.for_hit_step 与 select_motion_phase 同规则。"""
    weights, _ = resolve_motion_weights(
        _legacy_cost_fixture(), _baseline_sources_fixture(), _DT_FIXTURE
    )
    assert weights.for_hit_step(51) == weights.far
    assert weights.for_hit_step(30) == weights.mid
    assert weights.for_hit_step(3) == weights.near


def _mpc_config_fixture() -> SimpleNamespace:
    """构造直接 MPCConfig 等价字段（只取适配器需要的键）。"""
    return SimpleNamespace(
        Q_qdot_base=_Q_QDOT_FIXTURE,
        Q_qddot_base=_Q_QDDOT_FIXTURE,
        Q_du_base=_Q_DU_FIXTURE,
        smooth_far={
            "Q_qdot_mult": 1.0,
            "Q_qddot_mult": 1.0,
            "Q_du_mult": 1.0,
        },
        smooth_mid={
            "Q_qdot_mult": 2.0,
            "Q_qddot_mult": 2.0,
            "Q_du_mult": 2.0,
        },
        smooth_near={
            "Q_qdot_mult": 0.0,
            "Q_qddot_mult": 0.0,
            "Q_du_mult": 0.0,
        },
    )


def test_mpc_config_adapter_uses_config_fields_and_cost_overrides() -> None:
    """MPCConfig/旧工厂调用者的适配入口复用同一份公式与报告。"""
    config = _mpc_config_fixture()

    weights, report = resolve_mpc_config_motion_weights(
        config, {"R": 0.0001, "tube": {"window_half_ms": 50.0}}, dt=_DT_FIXTURE
    )
    for stage in _STAGE_MULTS_FIXTURE:
        phase = getattr(weights, stage)
        assert phase.Q_velocity == pytest.approx(_EXPECTED_Q_VELOCITY[stage])
        assert phase.Q_control_difference == pytest.approx(
            _EXPECTED_Q_CONTROL_DIFFERENCE[stage]
        )
        assert phase.Q_acceleration == 0.0
    assert report.migration_version == MOTION_WEIGHTS_VERSION
    assert "cost.Q_qdot" in report.sources

    # cost_config 覆盖（MPCConfig 字段名）优先于 config.Q_*_base
    overridden, _ = resolve_mpc_config_motion_weights(
        config, {"Q_du_base": 0.002}, dt=_DT_FIXTURE
    )
    assert overridden.far.Q_control_difference == pytest.approx(0.002)
    assert overridden.mid.Q_control_difference == pytest.approx(0.004)

    # 已规范化快照直接读取，不再迁移
    snapshot = normalized_motion_weights_snapshot(weights)
    replayed, replay_report = resolve_mpc_config_motion_weights(
        config, snapshot, dt=_DT_FIXTURE
    )
    assert replayed == weights
    assert replay_report.already_normalized is True

    # 适配器与主入口必须给出同一结果（公式只有一份）
    direct, _ = resolve_motion_weights(
        {
            "Q_qdot": _Q_QDOT_FIXTURE,
            "Q_qddot": _Q_QDDOT_FIXTURE,
            "Q_du": _Q_DU_FIXTURE,
            "stage_weights": {
                stage: {
                    "Q_qdot_mult": 1.0,
                    "Q_qddot_mult": 1.0,
                    "Q_du_mult": 1.0,
                }
                for stage in _STAGE_MULTS_FIXTURE
            },
        },
        {},
        _DT_FIXTURE,
    )
    assert weights.far == direct.far
