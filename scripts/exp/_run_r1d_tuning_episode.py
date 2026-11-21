"""执行单个 R1D 调参回合并写 attempt 产物。

由 T2 调度器以子进程方式调用::

    python scripts/exp/_run_r1d_tuning_episode.py \
        --tasks <phase>.jsonl --task-id <task_id> --attempt-dir <attempt_dir>

脚本只读 TaskSpec，不重新推导候选或来球；回合结束后原子写
``completion.json``，并把评价、物理快照和轨迹分别落盘。
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    AttemptResult,
    EvaluationProtocol,
    TaskSpec,
    atomic_write_json,
    load_task,
    sha256_file,
)
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.physics import PhysicsOverride
from src.sim.v12_episode import run_v12_episode

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COMPLETION_NAME = "completion.json"
_TRAJECTORY_NAME = "trajectory.npz"
_EVALUATION_NAME = "evaluation.json"
_PHYSICS_NAME = "physics_snapshot.json"


def _utc_now() -> str:
    """返回 ISO-8601 UTC 时间。"""
    return datetime.now(timezone.utc).isoformat()


def _artifact_entry(path: Path, relative: str) -> dict[str, Any]:
    """构造 completion 中的 artifact 条目（相对路径 + 摘要）。"""
    return {
        "path": relative,
        "sha256": sha256_file(path),
        "size": int(path.stat().st_size),
    }


def _parse_argv(argv: tuple[str, ...]) -> argparse.Namespace:
    """解析 TaskSpec 的 V12 argv；task_overrides 以 TaskSpec 为准。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--robot-config", required=True)
    parser.add_argument("--runtime-config", required=True)
    parser.add_argument("--racket-config", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--serve-box", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--position-mode", action="store_true")
    parser.add_argument("--task-overrides", action="append", default=[])
    parsed, unknown = parser.parse_known_args(list(argv))
    if unknown:
        raise ValueError(f"TaskSpec argv 含未知参数：{unknown}")
    return parsed


def _build_namespace(task: TaskSpec, attempt_dir: Path) -> argparse.Namespace:
    """从 TaskSpec 构造 resolve_v12_config 所需的 Namespace。"""
    parsed = _parse_argv(task.argv)
    return argparse.Namespace(
        robot_config=parsed.robot_config,
        runtime_config=parsed.runtime_config,
        racket_config=parsed.racket_config,
        task_overrides=dict(task.task_overrides),
        position_mode=bool(parsed.position_mode),
        seed=int(parsed.seed),
        output=str(attempt_dir),
        serve_box=bool(parsed.serve_box),
        no_plot=True,
        ball_speed=7.0,
    )


def _write_trajectory(result: Any, path: Path) -> None:
    """把回合数组写成压缩 npz。"""
    np.savez_compressed(
        path,
        X=np.asarray(result.X, dtype=np.float64),
        U=np.asarray(result.U, dtype=np.float64),
        ball_pos=np.asarray(result.ball_pos, dtype=np.float64),
        ball_vel=np.asarray(result.ball_vel, dtype=np.float64),
        time=np.asarray(result.time, dtype=np.float64),
        racket_pos=np.asarray(result.racket_pos, dtype=np.float64),
    )


def _completion_payload(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    status: str,
    failure_reason: str | None,
    metrics: dict[str, Any],
    artifacts: dict[str, Any],
    wall_time_s: float,
    started_utc: str,
    finished_utc: str,
) -> AttemptResult:
    """构造并校验 AttemptResult。"""
    return AttemptResult(
        schema_version=ATTEMPT_SCHEMA_VERSION,
        task_id=task.task_id,
        attempt_id=attempt_dir.name,
        status=status,
        failure_reason=failure_reason,
        metrics=dict(metrics),
        artifacts=dict(artifacts),
        wall_time_s=float(wall_time_s),
        started_utc=started_utc,
        finished_utc=finished_utc,
        execution_metadata={
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "pid": int(os.getpid()),
            "mode": task.mode,
            "candidate_id": task.candidate_id,
            "case_id": task.case_id,
            "physics_condition_id": task.physics_condition_id,
        },
    )


def _evaluation_metrics(evaluation: dict[str, Any] | None) -> dict[str, Any]:
    """把评价结果压缩成 completion 顶层指标。"""
    payload = dict(evaluation or {})
    metrics: dict[str, Any] = {
        "safe_complete_success": bool(payload.get("safe_complete_success", False)),
        "status": payload.get("status", "failed"),
        "failure_reason": payload.get("failure_reason"),
        "contact_success": bool(payload.get("contact_success", False)),
        "post_contact_steps": int(payload.get("post_contact_steps", 0)),
        "evaluated_steps": int(payload.get("evaluated_steps", 0)),
        "total_steps": int(payload.get("total_steps", 0)),
    }
    contact = payload.get("contact")
    if isinstance(contact, dict):
        metrics["contact"] = contact
    safety = payload.get("safety")
    if isinstance(safety, dict):
        metrics["safety"] = safety
    settle = payload.get("settle")
    if isinstance(settle, dict):
        metrics["settle"] = settle
    if isinstance(payload.get("metrics"), dict):
        metrics["run_metrics"] = payload["metrics"]
    return metrics


def _write_error_completion(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    started_utc: str,
    started_perf: float,
    exc: BaseException,
) -> None:
    """在异常时写一个可审计的 error completion。"""
    failure = f"{type(exc).__name__}: {exc}"
    completion = _completion_payload(
        task=task,
        attempt_dir=attempt_dir,
        status="error",
        failure_reason=failure,
        metrics={"safe_complete_success": False, "status": "error"},
        artifacts={},
        wall_time_s=time.perf_counter() - started_perf,
        started_utc=started_utc,
        finished_utc=_utc_now(),
    )
    completion.save(attempt_dir / _COMPLETION_NAME)


def main(argv: list[str] | None = None) -> int:
    """执行一个 TaskSpec。"""
    parser = argparse.ArgumentParser(description="执行单个 R1D 调参回合")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--attempt-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    attempt_dir: Path = args.attempt_dir
    attempt_dir.mkdir(parents=True, exist_ok=True)
    if (attempt_dir / _COMPLETION_NAME).exists():
        raise SystemExit(f"attempt 目录已有 completion.json，拒绝覆盖：{attempt_dir}")

    started_utc = _utc_now()
    started_perf = time.perf_counter()
    task = load_task(args.tasks, args.task_id)

    try:
        namespace = _build_namespace(task, attempt_dir)
        config = resolve_v12_config(
            namespace,
            [
                "robot_config",
                "runtime_config",
                "racket_config",
                "task_overrides",
                "position_mode",
                "seed",
                "output",
                "serve_box",
                "ball_speed",
            ],
        )

        ball = task.ball_initial_state
        p0 = np.asarray(ball["p0"], dtype=np.float64)
        v0 = np.asarray(ball["v0"], dtype=np.float64)
        protocol = EvaluationProtocol.from_dict(task.evaluation_protocol)
        physics_override = PhysicsOverride.from_dict(task.physics_condition)

        logger.info(
            "执行 task=%s mode=%s case=%s physics=%s",
            task.task_id,
            task.mode,
            task.case_id,
            task.physics_condition_id,
        )
        result = run_v12_episode(
            config,
            ball_initial_state=(p0, v0),
            evaluation_protocol=protocol,
            physics_override=physics_override,
        )

        if result.evaluation is None:
            raise RuntimeError("评价模式未返回 evaluation")
        evaluation = dict(result.evaluation)
        physics_snapshot = result.physics_snapshot
        if physics_snapshot is None:
            raise RuntimeError("物理覆盖模式未返回 physics_snapshot")

        atomic_write_json(attempt_dir / _EVALUATION_NAME, evaluation)
        atomic_write_json(attempt_dir / _PHYSICS_NAME, physics_snapshot)
        _write_trajectory(result, attempt_dir / _TRAJECTORY_NAME)

        artifacts = {
            "trajectory": _artifact_entry(attempt_dir / _TRAJECTORY_NAME, _TRAJECTORY_NAME),
            "evaluation": _artifact_entry(attempt_dir / _EVALUATION_NAME, _EVALUATION_NAME),
            "physics_snapshot": _artifact_entry(attempt_dir / _PHYSICS_NAME, _PHYSICS_NAME),
        }
        status = str(evaluation.get("status", "failed"))
        completion = _completion_payload(
            task=task,
            attempt_dir=attempt_dir,
            status=status,
            failure_reason=evaluation.get("failure_reason"),
            metrics=_evaluation_metrics(evaluation),
            artifacts=artifacts,
            wall_time_s=time.perf_counter() - started_perf,
            started_utc=started_utc,
            finished_utc=_utc_now(),
        )
        completion.save(attempt_dir / _COMPLETION_NAME)
        logger.info(
            "完成 task=%s status=%s safe=%s wall=%.1fs",
            task.task_id,
            status,
            bool(evaluation.get("safe_complete_success")),
            time.perf_counter() - started_perf,
        )
        return 0
    except Exception as exc:
        logger.exception("回合执行失败")
        try:
            _write_error_completion(
                task=task,
                attempt_dir=attempt_dir,
                started_utc=started_utc,
                started_perf=started_perf,
                exc=exc,
            )
        except Exception:
            logger.exception("写 error completion 失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
