"""S13 B-005：R1D 肩点与工作空间中心分离、MPC 回退语义测试。

覆盖契约（B5 design §3.2 / analysis-s13 §5.2）：

- ``EpisodePreparation`` 新增 ``workspace_center`` / ``target_metadata``
  字段（默认 None，旧构造签名兼容）；
- ``_mpc_explicit_workspace_center``：R1D 返回 ``config.target_center``，
  RM65 返回 None（MPC 层回退旧 ``shoulder_pos`` 语义，逐位不变）；
- 旧槽位函数 ``_mpc_workspace_center_pos`` 行为不变（R1D 仍是
  target_center；RM65 仍是显式 shoulder_pos）；
- ``MPCConfig.workspace_center`` 显式值优先，None 回退 ``shoulder_pos``；
  assembly 构建 MPC 配置时肩点与工作空间中心分别注入、不互相污染；
- 控制器构造时**工作空间校验使用 effective_workspace_center**：R1D 模型
  真实肩点不可达，显式中心可通过；不给显式中心（回退肩点）必须报错
  （证明校验中心不是肩点、行为未退化为静默通过）。

控制器构造只做静态校验与 solver 装配，不推进物理步、不跑长回合。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for _path in (ROOT, SCRIPTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

pytest.importorskip("mujoco")

from src.ilqt.mpc_controller import MPCConfig, MPCController
from src.ilqt.robot_limits import RobotLimits
from src.robot.model_factory import load_robot_model
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.episode.assembly import _build_mpc_config
from src.sim.episode.preparation import (
    EpisodePreparation,
    _mpc_explicit_workspace_center,
    _mpc_workspace_center_pos,
)
from src.sim.robot_adapters.r1d_envs import build_r1d_planning_env
from src.sim.sim_config import load_sim_task_config
from src.sim.v12_config import resolve_v12_config

_R1D_PROFILE_YAML = ROOT / "configs" / "robots" / "r1d_right.yaml"
_R1D_RUNTIME_YAML = ROOT / "configs" / "robots" / "r1d_v12_runtime_right.yaml"
_R1D_TASK_YAML = ROOT / "configs" / "r1d_sim_right.yaml"

#: R1D 模型真实肩点（侧别 body ``right_shoulder_pitch_Link`` 的世界坐标），
#: 对 TCP 不可达 → 只能作 shoulder_pos，不能当工作空间校验中心。
_R1D_MODEL_SHOULDER = np.array([-0.1, -0.22693, 1.302645], dtype=np.float64)


# ---------------------------------------------------------------- 配置夹具


def _resolve(args: argparse.Namespace, explicit: frozenset[str]):
    """解析 V12 配置（不加载模型）。"""
    return resolve_v12_config(args, explicit)


def _r1d_config():
    """解析注册表 R1D overlay 配置。"""
    return _resolve(
        argparse.Namespace(
            robot_config="configs/robots/r1d_right.yaml",
            seed=42,
            no_plot=True,
        ),
        frozenset({"--robot-config", "--seed", "--no-plot"}),
    )


def _rm65_config():
    """解析 RM65 基线配置（scene.shoulder_pos 显式给出）。"""
    return _resolve(
        argparse.Namespace(
            serve_box=True,
            ball_speed=7.0,
            seed=42,
            no_plot=True,
        ),
        frozenset({"--serve-box", "--ball-speed", "--seed", "--no-plot"}),
    )


# ---------------------------------------------------------------- 轻量辅助


def test_r1d_explicit_workspace_center_is_target_center() -> None:
    """R1D：显式工作空间中心 = target_center，且为独立副本。"""
    config = _r1d_config()
    assert config.scene_config.get("shoulder_pos") is None
    center = _mpc_explicit_workspace_center(config)
    assert center is not None
    assert np.array_equal(center, np.asarray(config.target_center))
    # 修改返回值不得污染配置（copy 语义）。
    center[0] = 0.0
    assert float(config.target_center[0]) == pytest.approx(-11.75)


def test_rm65_explicit_workspace_center_is_none() -> None:
    """RM65：显式工作空间中心为 None（MPC 回退 shoulder_pos，旧行为）。"""
    config = _rm65_config()
    assert config.scene_config.get("shoulder_pos") is not None
    assert _mpc_explicit_workspace_center(config) is None


def test_legacy_slot_semantics_unchanged() -> None:
    """旧槽位函数行为不变：R1D→target_center，RM65→显式 shoulder_pos。"""
    r1d = _r1d_config()
    rm65 = _rm65_config()
    r1d_legacy = _mpc_workspace_center_pos(r1d, _R1D_MODEL_SHOULDER)
    assert np.array_equal(r1d_legacy, np.asarray(r1d.target_center))
    shoulder = np.asarray(rm65.scene_config["shoulder_pos"], dtype=np.float64)
    rm65_legacy = _mpc_workspace_center_pos(rm65, shoulder)
    assert np.array_equal(rm65_legacy, shoulder)
    # 返回值都是副本：改旧槽位结果不影响输入。
    rm65_legacy[1] = 99.0
    assert float(shoulder[1]) != pytest.approx(99.0)


def test_episode_preparation_fields_default_none() -> None:
    """EpisodePreparation 新增字段存在且默认 None（旧构造体兼容）。"""
    fields = EpisodePreparation.__dataclass_fields__
    assert "workspace_center" in fields
    assert "target_metadata" in fields
    assert fields["workspace_center"].default is None
    assert fields["target_metadata"].default is None


# ---------------------------------------------------------------- MPC 配置


def test_mpc_config_effective_workspace_center_fallback() -> None:
    """MPCConfig：None 回退 shoulder_pos；显式值优先且转 float64。"""
    shoulder = np.array([1.0, 2.0, 3.0])
    fallback = MPCConfig(shoulder_pos=shoulder)
    assert np.array_equal(
        fallback.effective_workspace_center, shoulder.astype(np.float64)
    )
    explicit = MPCConfig(
        shoulder_pos=shoulder,
        workspace_center=np.array([4.0, 5.0, 6.0]),
    )
    assert np.array_equal(
        explicit.effective_workspace_center, np.array([4.0, 5.0, 6.0])
    )
    assert explicit.effective_workspace_center.dtype == np.float64


def test_assembly_build_mpc_config_separates_fields() -> None:
    """assembly 构建 R1D MPC 配置：肩点与工作空间中心分别注入。"""
    config = _r1d_config()
    center = _mpc_explicit_workspace_center(config)
    assert center is not None
    mpc_config = _build_mpc_config(
        config,
        near_threshold=50,
        shoulder_pos=_R1D_MODEL_SHOULDER,
        workspace_center=center,
        workspace_radius=float(config.workspace_radius),
        tube_cfg=_tube_cfg(config),
        async_mode=False,
    )
    # 肩点保持真实模型值（不再被中心占用）。
    assert np.array_equal(mpc_config.shoulder_pos, _R1D_MODEL_SHOULDER)
    assert mpc_config.workspace_center is not None
    assert np.array_equal(mpc_config.workspace_center, center)
    # 校验/规划使用的工作空间中心 = target_center。
    assert np.array_equal(mpc_config.effective_workspace_center, center)
    assert mpc_config.workspace_radius == pytest.approx(0.80)


def test_assembly_build_mpc_config_rm65_falls_back() -> None:
    """assembly 构建 RM65 MPC 配置：workspace_center=None，回退 shoulder_pos。"""
    config = _rm65_config()
    shoulder = np.asarray(config.scene_config["shoulder_pos"], dtype=np.float64)
    mpc_config = _build_mpc_config(
        config,
        near_threshold=50,
        shoulder_pos=shoulder,
        workspace_center=_mpc_explicit_workspace_center(config),
        workspace_radius=float(config.workspace_radius),
        tube_cfg=_tube_cfg(config),
        async_mode=False,
    )
    assert mpc_config.workspace_center is None
    # 旧行为逐位等价：effective center 就是显式 shoulder_pos。
    assert np.array_equal(mpc_config.effective_workspace_center, shoulder)


# ---------------------------------------------------------------- 控制器校验


@pytest.fixture(scope="module")
def r1d_planning_env():
    """R1D 规划环境（编译模型 + 注入关节动力学，不推进物理步）。"""
    profile = load_robot_profile(_R1D_PROFILE_YAML)
    runtime = load_runtime_parameters(_R1D_RUNTIME_YAML, profile)
    task = load_sim_task_config(_R1D_TASK_YAML, profile)
    return build_r1d_planning_env(profile, runtime, task)


@pytest.fixture(scope="module")
def r1d_limits():
    """R1D 关节限位（q 限位由模型回填，与生产装配同口径）。"""
    profile = load_robot_profile(_R1D_PROFILE_YAML)
    runtime = load_runtime_parameters(_R1D_RUNTIME_YAML, profile)
    filled = load_robot_model(profile, runtime).parameters
    control_range = np.tile(np.array([-60.0, 60.0]), (7, 1))
    return RobotLimits.from_runtime_parameters(filled, control_range)


def test_controller_validation_uses_effective_workspace_center(
    r1d_planning_env, r1d_limits
) -> None:
    """显式中心（target_center）可达 → 控制器构造通过，肩点可不可达无关。"""
    config = _r1d_config()
    mpc_config = MPCConfig(
        shoulder_pos=_R1D_MODEL_SHOULDER.copy(),
        workspace_center=np.asarray(config.target_center, dtype=np.float64),
        workspace_radius=float(config.workspace_radius),
        solver_backend="python",
        async_mode=False,
    )
    controller = MPCController(r1d_planning_env, mpc_config, r1d_limits)
    assert controller.effective_backend  # 构造成功且后端可用
    assert np.array_equal(
        mpc_config.effective_workspace_center, config.target_center
    )


def test_controller_validation_rejects_unreachable_shoulder_fallback(
    r1d_planning_env, r1d_limits
) -> None:
    """不给显式中心 → 回退不可达肩点 → 必须报错（不得静默通过）。"""
    mpc_config = MPCConfig(
        shoulder_pos=_R1D_MODEL_SHOULDER.copy(),
        workspace_radius=0.80,
        solver_backend="python",
        async_mode=False,
    )
    assert mpc_config.workspace_center is None
    with pytest.raises(ValueError, match="工作空间中心/半径对模型校验失败") as exc:
        MPCController(r1d_planning_env, mpc_config, r1d_limits)
    # 错误信息必须给出所用的中心点（= shoulder_pos，而非 target_center）。
    assert "-0.1" in str(exc.value)


# ---------------------------------------------------------------- 辅助


def _tube_cfg(config):
    """按配置构造 TubeConfig（assembly 的依赖注入参数）。"""
    from src.sim.episode.preparation import _build_tube_config

    return _build_tube_config(dict(config.cost_config))
