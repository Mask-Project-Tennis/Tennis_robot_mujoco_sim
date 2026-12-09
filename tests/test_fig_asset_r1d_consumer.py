"""R1D 图资产收集的下游消费者真实路径测试（B7/T8）。

覆盖 ``scripts.exp.collect_fig_assets`` 的 R1D episode NPZ 选择与
``scripts.tools.render_swing_hero.load_episode`` 的 R1D 回放消费者：

* 真实 writer（``write_v12_r1d_artifacts``）发布的目录，图资产读取必须返回
  规范主产物 ``v12_episode.npz``（含 ``X/U/ball_pos/ball_vel/time/racket_pos``），
  而不是缺少 ``racket_pos`` 的兼容投影 ``r1d_episode.npz``；
* 兼容投影本身与原 v1 字段/``t`` 语义保持只读不变（不回写、不重定义）；
* 收集到的 NPZ 拷贝到图资产目录后可被真实 hero 渲染消费者加载为 R1D 回合。

全部用例只使用 ``tmp_path`` 与真实 writer 产物，不运行仿真、不 mock 被测
消费者逻辑。
"""

from __future__ import annotations

import dataclasses
import io
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from test_episode_artifact_transaction import _fabricated_result  # 复用既有夹具

from scripts.exp import collect_fig_assets
from scripts.tools.render_swing_hero import load_episode
from src.sim.artifacts.snapshot import write_v12_r1d_artifacts
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.types import V12EpisodeResult

#: R1D 右臂 7 个主动关节名（与 ``configs/robots/r1d_right.yaml`` 顺序一致）。
_R1D_JOINTS = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

#: 兼容投影（旧 v1）的数组键集合：与基点 writer 完全一致。
_COMPAT_KEYS = frozenset(
    {"schema", "simulation_only", "X", "U", "ball_pos", "ball_vel", "t"}
)

#: 规范主产物（v12）至少应包含的数组键。
_CANONICAL_KEYS = frozenset(
    {"X", "U", "ball_pos", "ball_vel", "time", "racket_pos"}
)


def _fabricated_r1d_result(
    resolved_config: Any,
    *,
    frames: int = 6,
) -> V12EpisodeResult:
    """构造不依赖仿真的 R1D ``V12EpisodeResult``（只用于产物写入测试）。"""
    base = _fabricated_result(resolved_config, frames=frames)
    n = len(_R1D_JOINTS)
    rng = np.random.default_rng(20261123)
    X = rng.normal(size=(frames + 1, 2 * n)) * 0.1
    U = rng.normal(size=(frames, n)) * 0.01
    racket_pos = np.tile(np.array([0.30, -0.05, 1.10]), (frames + 1, 1))
    metrics = dict(base.metrics)
    # 产物 JSON 的 ``hit`` 段由 run metrics 派生（serialization），这里显式给出
    # 真实命中口径，避免用测试规则替代生产判定。
    metrics.update(
        {
            "physical_hit": True,
            "physical_hit_type": "active",
            "physical_hit_step": 2,
            "physical_hit_rule": "first_physical_face_contact_face_speed_0p3",
        }
    )
    metrics["r1d_artifact"] = {
        "schema": "r1d_sim_episode_v1",
        "simulation_only": True,
        "hit": {"hit_type": "active", "step": 2, "face_speed": 1.2},
    }
    return dataclasses.replace(
        base,
        robot_id="unitree_r1d",
        joint_names=_R1D_JOINTS,
        X=X,
        U=U,
        racket_pos=racket_pos,
        metrics=metrics,
        model_dependency_manifest=[
            {
                "role": "model",
                "source": str(ROOT / "src" / "robot" / "r1d_model_right.xml"),
                "relative_path": "model/r1d_model_right.xml",
            }
        ],
    )


def _write_real_r1d_artifacts(tmp_path: Path) -> tuple[Path, V12EpisodeResult]:
    """用真实 writer 发布一份 R1D 回合产物目录。"""
    out = tmp_path / "episode"
    result = _fabricated_r1d_result(resolve_v12_config())
    write_v12_r1d_artifacts(result, out)
    return out, result


def test_r1d_fig_asset_prefers_canonical_v12_npz(tmp_path: Path) -> None:
    """图资产读取返回规范主产物（含 racket_pos），兼容投影只读保留。"""
    out, result = _write_real_r1d_artifacts(tmp_path)

    outcome, hit, npz_bytes, note = collect_fig_assets._read_r1d_artifact(out)
    assert note == ""
    assert outcome == "hit"
    assert hit.get("physical_hit") is True
    assert npz_bytes is not None

    with np.load(io.BytesIO(npz_bytes)) as canonical:
        assert _CANONICAL_KEYS <= set(canonical.files)
        np.testing.assert_array_equal(canonical["X"], result.X)
        np.testing.assert_array_equal(canonical["racket_pos"], result.racket_pos)
        assert canonical["X"].shape[1] == 2 * len(_R1D_JOINTS)

    # 兼容投影仍完整保留在目录内，键集与 t 语义不变（T5 只读语义）。
    with np.load(out / "r1d_episode.npz") as compat:
        assert set(compat.files) == _COMPAT_KEYS
        np.testing.assert_array_equal(compat["X"], result.X)
        np.testing.assert_allclose(compat["t"], result.time)
        assert compat["t"][0] == 0.0
        assert compat["schema"].item() == "r1d_sim_episode_v1"


def test_collected_r1d_asset_loads_in_hero_renderer(tmp_path: Path) -> None:
    """收集到的 R1D NPZ 可被真实 hero 渲染消费者加载（需要 racket_pos/X）。"""
    out, _result = _write_real_r1d_artifacts(tmp_path)
    _outcome, _hit, npz_bytes, note = collect_fig_assets._read_r1d_artifact(out)
    assert note == ""
    assert npz_bytes is not None

    raw_dir = tmp_path / "exp18_fig_assets" / "raw"
    raw_dir.mkdir(parents=True)
    collected = raw_dir / "a_hit_clean.npz"
    collected.write_bytes(npz_bytes)

    episode = load_episode(
        collected, robot_config=ROOT / "configs" / "robots" / "r1d_right.yaml"
    )
    assert episode.robot_id == "unitree_r1d"
    assert episode.n_joints == len(_R1D_JOINTS)
    assert episode.q_actual.shape[1] == len(_R1D_JOINTS)
    assert episode.tcp_pos.shape[1] == 3
    assert episode.model_selection.is_r1d is True
