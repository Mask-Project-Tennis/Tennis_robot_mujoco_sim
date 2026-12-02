"""R6-C：短真实 RM65 回合 → 结果 → 产物写盘 → JSON/NPZ 读回。

本文件只注入受控故障（观测异常、物理 X 墙扰动、取消令牌），其余链路
（真实 ``run_v12_episode``、真实安全滤波、``build_result``、
``write_episode_artifacts``、JSON/NPZ 落盘与读回）全部走生产实现，不用
payload-only 替身冒称写盘。主段/尾段预算与冻结场景不变。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import pytest

from src.ilqt.components.predictive_safety import X_WALL_BODY_NAMES
from src.ilqt.run_control import CancelToken
from src.sim.artifacts.snapshot import write_episode_artifacts
from src.sim.configuration import resolve_v12_config
from src.sim.episode import execution as execution_mod
from src.sim.rm65_env import RM65Env
from src.sim.v12_episode import run_v12_episode

_OBS_ERROR = "观测链路注入故障：ball_vel unavailable (boost::bad_any_cast)"
_ACTIVE = {"on": False}
_COUNT = {"step": 0, "fired": False}


def _config() -> Any:
    """与 R6-A/oracle 相同的真实短回合入口（serve-box、seed 42）。"""
    return resolve_v12_config(
        argparse.Namespace(
            seed=42,
            serve_box=True,
            ball_speed=7.0,
            no_plot=True,
        )
    )


def _push_past_wall(env: RM65Env) -> None:
    """把真实执行状态推到 X 墙外（受控物理扰动，非伪造墙判定）。"""
    body_ids = [
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in X_WALL_BODY_NAMES
    ]
    base = env.data.qpos[: env.NQ].copy()
    for scale in (0.5, 1.0, 1.5, 2.0):
        for sign in (1.0, -1.0):
            env.data.qpos[: env.NQ] = base + sign * scale
            mujoco.mj_forward(env.model, env.data)
            max_x = max(float(env.data.xpos[body_id, 0]) for body_id in body_ids)
            if max_x > -0.05:
                return
    raise AssertionError("受控墙扰动未找到越界位形")


def _install_faults(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fail_after_post_steps: int | None,
    wall_at_post_step: int | None,
    cancel: bool,
    token: CancelToken | None,
) -> None:
    """仅注入故障：观测异常、尾段墙扰动、取消；不替换执行/聚合/写盘。"""
    _ACTIVE["on"] = False
    _COUNT.update({"step": 0, "fired": False})
    original_hold = execution_mod.run_post_hit
    original_step_full = RM65Env.step_full
    original_get_ball_vel = RM65Env.get_ball_vel

    def hold(**kwargs: Any) -> Any:
        _ACTIVE["on"] = True
        try:
            return original_hold(**kwargs)
        finally:
            _ACTIVE["on"] = False

    def step_full(env: RM65Env, u: np.ndarray) -> Any:
        out = original_step_full(env, u)
        if _ACTIVE["on"]:
            _COUNT["step"] += 1
            if wall_at_post_step == _COUNT["step"]:
                _push_past_wall(env)
        return out

    def get_ball_vel(env: RM65Env) -> np.ndarray:
        if (
            _ACTIVE["on"]
            and fail_after_post_steps is not None
            and _COUNT["step"] >= fail_after_post_steps
            and not _COUNT["fired"]
        ):
            _COUNT["fired"] = True
            if cancel and token is not None:
                token.cancel()
            raise RuntimeError(_OBS_ERROR)
        return original_get_ball_vel(env)

    monkeypatch.setattr(execution_mod, "run_post_hit", hold)
    monkeypatch.setattr(RM65Env, "step_full", step_full)
    monkeypatch.setattr(RM65Env, "get_ball_vel", get_ball_vel)


def _run_and_write(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    fail_after_post_steps: int | None = None,
    wall_at_post_step: int | None = None,
    cancel: bool = False,
) -> tuple[Any, Path, dict[str, Any], Any]:
    """真实短回合 + 真实产物写盘，返回结果、目录、JSON 与 NPZ。"""
    token = CancelToken() if cancel else None
    _install_faults(
        monkeypatch,
        fail_after_post_steps=fail_after_post_steps,
        wall_at_post_step=wall_at_post_step,
        cancel=cancel,
        token=token,
    )
    result = run_v12_episode(_config(), cancellation=token)
    out_dir = tmp_path / "artifacts"
    write_episode_artifacts(result, out_dir)
    payload = json.loads((out_dir / "v12_episode.json").read_text(encoding="utf-8"))
    arrays = np.load(out_dir / "v12_episode.npz")
    return result, out_dir, payload, arrays


def test_real_short_episode_artifacts_normal(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """普通真实回合：实际执行帧/控制与 JSON/NPZ 读回一致。"""
    result, out_dir, payload, arrays = _run_and_write(monkeypatch, tmp_path)

    assert result.hit_step > 0
    assert payload["observation_error"] is None
    assert payload.get("incomplete_reasons", []) == []
    assert payload.get("incomplete_frames", []) == []
    assert payload["execution_outcome"] == "completed"
    assert payload["status"] == "ok"
    assert result.metrics["post_hit_steps"] == 20

    np.testing.assert_array_equal(arrays["X"], np.asarray(result.X))
    np.testing.assert_array_equal(arrays["U"], np.asarray(result.U))
    assert arrays["X"].shape[0] == arrays["U"].shape[0] + 1
    assert arrays["X"].shape[0] == len(result.X) > int(result.metrics["total_steps"])
    assert np.isfinite(arrays["ball_vel"]).all()
    assert (out_dir / "artifact_commit.json").is_file()


def test_real_short_episode_observation_error_artifact(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """观测异常：原始异常字符串、缺失帧标记、已执行帧全部进入产物。"""
    result, _out_dir, payload, arrays = _run_and_write(
        monkeypatch, tmp_path, fail_after_post_steps=3
    )

    assert _OBS_ERROR in payload["observation_error"]
    assert payload["execution_stop_reason"] == "observation_error"
    assert payload["status"] == "error"
    assert payload["execution_outcome"] == "failed"
    assert payload["incomplete_reasons"] == ["observation_error"]
    assert payload["incomplete_frames"] == [arrays["X"].shape[0] - 1]
    assert result.metrics["post_hit_steps"] == 3
    # 已执行帧保留：主段全部帧 + 3 个尾段执行帧，控制序列少一帧。
    np.testing.assert_array_equal(arrays["X"], np.asarray(result.X))
    np.testing.assert_array_equal(arrays["U"], np.asarray(result.U))
    assert arrays["X"].shape[0] == len(result.X) > int(result.metrics["total_steps"])
    assert np.isfinite(arrays["X"]).all()


def test_real_short_episode_observation_and_wall(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """观测异常与真实 X 墙同日发生：硬安全原因是主因，观察信息独立保留。"""
    result, _out_dir, payload, arrays = _run_and_write(
        monkeypatch, tmp_path, fail_after_post_steps=3, wall_at_post_step=3
    )

    assert payload["execution_stop_reason"] == "x_wall_violation"
    assert payload["failure_reason"] == "x_wall_violation"
    assert _OBS_ERROR in payload["observation_error"]
    assert payload["incomplete_reasons"] == ["observation_error"]
    assert payload["incomplete_frames"] == [arrays["X"].shape[0] - 1]
    assert result.metrics["execution_stop_reason"] == "x_wall_violation"
    assert result.metrics["post_hit_steps"] == 3
    assert payload.get("cancelled") is None


def test_real_short_episode_observation_and_cancel(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """观测异常与真实取消并存：取消事实独立落盘，观察异常字符串保留。"""
    result, _out_dir, payload, arrays = _run_and_write(
        monkeypatch, tmp_path, fail_after_post_steps=3, cancel=True
    )

    assert result.metrics["cancelled"] is True
    assert payload["cancelled"] is True
    assert payload.get("timed_out") is None
    assert _OBS_ERROR in payload["observation_error"]
    assert payload["incomplete_reasons"] == ["observation_error"]
    assert payload["incomplete_frames"] == [arrays["X"].shape[0] - 1]
    assert result.metrics["post_hit_steps"] == 3
    # 取消不补帧、不重排：已执行帧仍逐位落盘。
    np.testing.assert_array_equal(arrays["X"], np.asarray(result.X))
