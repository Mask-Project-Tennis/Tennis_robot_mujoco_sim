"""R2-01：hero 渲染从协议产物目录读取权威主 payload（真实 writer 产物）。

覆盖 ``scripts.tools.render_swing_hero.load_episode`` 对 canonical
``v12_episode.npz`` 的读取：必须在**同一个** ``open_consumer_artifacts``
持锁视图内取 ``v12_episode.json`` 权威 payload，机器人身份 / 关节名 /
dt / seed / mode / 真实 ``hit.physical_hit_step`` 不得丢失，也不得回退到
``argmin|tcp-ball|`` 推算；无命中（miss）产物继续明确拒绝。

全部用例使用真实 writer（``write_v12_r1d_artifacts``）发布的产物与真实
``load_episode``，不 mock 被测私有 helper，也不运行仿真。
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# 复用既有测试夹具：真实 R1D 结果构造 + 真实 writer（不 mock 生产逻辑）。
from test_fig_asset_r1d_consumer import _fabricated_r1d_result

from scripts.tools.render_swing_hero import load_episode
from src.sim.artifacts.snapshot import write_v12_r1d_artifacts
from src.sim.configuration.resolution import resolve_v12_config

#: 测试固定 seed：产物 payload 写入该 seed，覆盖 metadata 读取口径。
_SEED = 7
#: 夹具写入的真实命中步（``metrics.physical_hit_step``）。
_HIT_STEP = 2


def _write_hit_artifact(tmp_path: Path) -> tuple[Path, str]:
    """用真实 writer 发布一份带命中记录的 R1D 协议产物目录。

    Args:
        tmp_path: pytest 临时目录。

    Returns:
        ``(产物目录, v12_episode.json 原始文本)``。
    """
    config = dataclasses.replace(resolve_v12_config(), seed=_SEED)
    result = _fabricated_r1d_result(config)
    out = tmp_path / "episode"
    write_v12_r1d_artifacts(result, out)
    payload_text = (out / "v12_episode.json").read_text(encoding="utf-8")
    return out, payload_text


def _write_miss_artifact(tmp_path: Path) -> Path:
    """用真实 writer 发布一份无命中（physical/legacy 均为 miss）的产物目录。"""
    config = dataclasses.replace(resolve_v12_config(), seed=_SEED)
    base = _fabricated_r1d_result(config)
    metrics = dict(base.metrics)
    r1d_artifact = dict(metrics["r1d_artifact"])
    r1d_artifact["hit"] = {"hit_type": "miss", "step": -1, "face_speed": None}
    metrics.update(
        {
            "physical_hit": False,
            "physical_hit_step": -1,
            "legacy_hit": False,
            "legacy_hit_step": -1,
            "r1d_artifact": r1d_artifact,
        }
    )
    miss = dataclasses.replace(
        base,
        hit_type="miss",
        hit_step=-1,
        active_contact=False,
        passive_contact=False,
        v_ee_at_hit=0.0,
        ball_out_speed=0.0,
        metrics=metrics,
    )
    out = tmp_path / "episode_no_hit"
    write_v12_r1d_artifacts(miss, out)
    return out


def test_protocol_npz_reads_authoritative_payload(tmp_path: Path) -> None:
    """不传 robot-config：canonical NPZ 读取权威主 JSON，元数据与命中步不丢失。"""
    out, payload_text = _write_hit_artifact(tmp_path)
    payload = json.loads(payload_text)
    assert payload["robot_id"] == "unitree_r1d"
    assert payload["hit"]["physical_hit_step"] == _HIT_STEP

    episode = load_episode(out / "v12_episode.npz")

    # 机器人/关节不得回退默认 RM65（否则 R1D 7 关节轨迹无法渲染）。
    assert episode.robot_id == payload["robot_id"] == "unitree_r1d"
    assert episode.n_joints == 7
    assert episode.q_actual.shape[1] == 7
    assert tuple(episode.model_selection.joint_names) == tuple(
        payload["joint_names"])
    # dt/seed/mode 与写入 payload 完全一致。
    assert episode.dt == pytest.approx(payload["dt"])
    assert episode.metadata["seed"] == payload["seed"] == _SEED
    assert episode.metadata["mode"] == payload["mode"]
    # 命中步必须取主 payload 的真实记录，而不是最近距离推算。
    assert episode.hit_step == _HIT_STEP
    assert "argmin" not in episode.hit_step_source


def test_protocol_npz_with_explicit_robot_config_keeps_hit_step(
    tmp_path: Path,
) -> None:
    """显式传 R1D 机器人配置时，真实 hit_step 仍来自主 payload（非 argmin）。"""
    out, _payload_text = _write_hit_artifact(tmp_path)
    episode = load_episode(
        out / "v12_episode.npz",
        robot_config=ROOT / "configs" / "robots" / "r1d_right.yaml",
    )
    assert episode.robot_id == "unitree_r1d"
    assert episode.n_joints == 7
    assert episode.q_actual.shape[1] == 7
    assert episode.hit_step == _HIT_STEP
    assert "argmin" not in episode.hit_step_source


def test_protocol_no_hit_artifact_rejected(tmp_path: Path) -> None:
    """无命中产物继续明确拒绝（不得把 miss 推算成可渲染接触帧）。"""
    out = _write_miss_artifact(tmp_path)
    payload = json.loads(
        (out / "v12_episode.json").read_text(encoding="utf-8"))
    assert payload["hit"]["physical_hit"] is False
    assert payload["hit"]["legacy_hit"] is False

    with pytest.raises(ValueError, match="无命中|miss"):
        load_episode(out / "v12_episode.npz")
