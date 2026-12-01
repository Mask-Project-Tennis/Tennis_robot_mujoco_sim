"""执行单个 R1D 调参回合并写 attempt 产物（E2d S4：执行前校验 + 证据同步落盘）。

由 T2 调度器以子进程方式调用::

    python scripts/exp/_run_r1d_tuning_episode.py \
        --tasks <phase>.jsonl --task-id <task_id> --attempt-dir <attempt_dir>

脚本只读 TaskSpec，不重新推导候选或来球。执行顺序被冻结为：

1. ``assert_task_executable``：旧 v1 任务只读，拒绝执行；
2. argv 与任务载荷对照（模式/seed/覆盖/输出目录）；
3. 真实解析配置并校验有效配置、球初态、协议、物理模型、代码身份与输入文件；
4. 全部通过后**原子写** ``input_validation.json``（``validated=true``）；任一步失败则
   不写 completion（见下“执行前校验失败”）；
5. 执行回合；``V12EpisodeResult.evaluation_evidence`` 返回后**立即同步**写
   ``evidence.json`` / ``evidence.npz``（禁止后台 writer、禁止延迟到引用释放后）；
6. 写 ``evaluation.json`` / ``physics_snapshot.json`` / ``trajectory.npz``，并用
   ``write_episode_artifacts_with_projection`` 把同一回合结果（含目标输入快照）
  写成 attempt 内 ``v12_episode/`` 的
   v2 产物（JSON + NPZ + 快照，保存解析后配置、输入闭包与模型依赖闭包）；
7. 原子写 ``completion.json``（artifacts 显式携带证据条目，含 v2 产物条目）。

执行前校验失败：旧 v1 任务由 ``assert_task_executable`` 直接拒绝（不写任何验证/证据
记录，返回码 2）；可执行任务由 ``main`` **尝试**原子写 ``validated=false`` 的
``input_validation.json`` 隔离记录（写盘失败则可能没有该记录），不写 completion，
返回码 2；resolver 对 ``validated=false`` 记录判定 ``invalid`` /
``input_integrity_error``（禁止重试），只有记录缺失且非零退出时才退化为
``unknown``（无输入验证记录一律不得成功）。已写输入验证后的
执行异常：写 ``status=error`` completion，由调度器判定为 validated
``execution_error``，不得补写证据或输入验证。
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import platform
import socket
import sys
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from scripts.exp import r1d_tuning_cases as cases_module
from scripts.exp.r1d_tuning_evidence import (
    write_evaluation_evidence,
    write_input_validation,
    write_unreachable_evidence,
)
from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSIONS,
    SCORING_CONTRACT_VERSION,
    TASK_SCHEMA_VERSION_V3,
    AttemptResult,
    CampaignConfig,
    EvaluationProtocol,
    TaskSpec,
    assert_task_executable,
    atomic_write_json,
    code_identity_digest,
    compute_physics_model_hash,
    load_campaign,
    load_task,
    parse_protocol_strict,
    sha256_file,
    sha256_payload,
)
from src.sim.artifacts.snapshot import write_episode_artifacts_with_projection
from src.sim.artifacts.types import NonFiniteArtifactContentError
from src.sim.configuration.resolution import resolve_v12_config
from src.sim.episode.objective_wiring import input_snapshots_by_role
from src.sim.episode.physics import PhysicsOverride
from src.sim.v12_episode import run_v12_episode

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_COMPLETION_NAME = "completion.json"
_TRAJECTORY_NAME = "trajectory.npz"
_EVALUATION_NAME = "evaluation.json"
_PHYSICS_NAME = "physics_snapshot.json"
#: v2 回合产物子目录（与旧 attempt 的边界：目录存在=v2 产物，缺失=旧 attempt）。
_V12_EPISODE_DIR_NAME = "v12_episode"

#: 输入清单 schema；与 ``r1d_tuning_input_validation_v1`` 的 input_manifest_hash 配套。
_INPUT_MANIFEST_SCHEMA = "r1d_tuning_input_manifest_v1"

#: 需要严格 JSON 解析的输入文件角色（config.yaml 只做摘要）。
_JSON_INPUT_ROLES = ("candidate", "case", "physics", "evaluation")

#: 本轮评分合同版本环境变量：worker 按任务 schema 显式注入，execution 层读取
#: 后选择评分/不可达评价语义（不得依赖进程级默认推断）。
_EVALUATION_CONTRACT_VERSION_ENV = "R1D_EVALUATION_CONTRACT_VERSION"

#: ``resolve_v12_config`` 的显式键集合（与 cases.resolve_mode_config 保持一致）。
_RESOLVE_EXPLICIT_KEYS = [
    "robot_config",
    "runtime_config",
    "racket_config",
    "task_overrides",
    "position_mode",
    "seed",
    "output",
    "serve_box",
    "ball_speed",
]


class InputValidationError(RuntimeError):
    """执行前输入校验失败（``main`` 尝试写 ``validated=false`` 隔离记录，不写 completion）。"""


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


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


def _parse_override_args(values: list[str]) -> dict[str, str]:
    """把 argv 的 ``--task-overrides k=v`` 解析成字符串字典。"""
    parsed: dict[str, str] = {}
    for item in values:
        if "=" not in item:
            raise ValueError(f"--task-overrides 需要 key=value：{item!r}")
        key, value = item.split("=", 1)
        if not key:
            raise ValueError(f"--task-overrides 的 key 为空：{item!r}")
        parsed[key] = value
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


def _write_v12_episode_artifacts(result: Any, attempt_dir: Path) -> dict[str, Any]:
    """把真实回合结果写成既有 v12 v2 产物，并返回 completion artifact 条目。

    产物固定落在 ``attempt_dir/v12_episode/``：该目录是回放侧判定“此 attempt
    是否保存了可重建输入闭包”的唯一边界——目录存在即消费 v2 产物；旧 attempt
    没有该目录时由 ``tuning_replay`` 显式拒绝，绝不回退读取原输入伪装成功。

    Raises:
        NonFiniteArtifactContentError: 科学内容含非有限数组，无法物化。该情况
            由调用方显式跳过 v2 写入并保留原回合状态；不得清洗数据或伪造闭包。
        ValueError: 产物完整性错误（缺/为空装配依赖清单、数组/关节形状不一致、
            依赖复制后摘要漂移、坏配置等）。必须向上传播给外层
            ``artifact_integrity_error``，不得降级为科学失败。
        OSError: 真实写盘失败，按 ``artifact_integrity_error`` 处理。
    """
    output_dir = attempt_dir / _V12_EPISODE_DIR_NAME
    output_dir.mkdir(parents=True, exist_ok=True)
    # 目标输入快照必须随结果一起落盘（joint_reference 等）；空则传 None，
    # 产物字节与旧 2 参入口逐字一致。
    input_snapshots = input_snapshots_by_role(
        getattr(result, "input_snapshots", ())
    ) or None
    write_episode_artifacts_with_projection(
        result,
        output_dir,
        input_snapshots=input_snapshots,
    )
    return {
        "v12_episode": _artifact_entry(
            output_dir / "v12_episode.json",
            f"{_V12_EPISODE_DIR_NAME}/v12_episode.json",
        ),
        "v12_episode_npz": _artifact_entry(
            output_dir / "v12_episode.npz",
            f"{_V12_EPISODE_DIR_NAME}/v12_episode.npz",
        ),
        "v12_episode_snapshot": _artifact_entry(
            output_dir / "snapshot" / "manifest.json",
            f"{_V12_EPISODE_DIR_NAME}/snapshot/manifest.json",
        ),
    }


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
    extra_metadata: dict[str, Any] | None = None,
) -> AttemptResult:
    """构造并校验 AttemptResult；``extra_metadata`` 只追加审计字段。"""
    metadata: dict[str, Any] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "pid": int(os.getpid()),
        "mode": task.mode,
        "candidate_id": task.candidate_id,
        "case_id": task.case_id,
        "physics_condition_id": task.physics_condition_id,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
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
        execution_metadata=metadata,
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
    # v3 评分结果自带生效合同版本：复制到 completion 顶层指标，供 verify
    # 在“重评分版本解析”时从已完成记录读回（旧 v2/legacy 结果没有该键）。
    if isinstance(payload.get("evaluation_contract_version"), str):
        metrics["evaluation_contract_version"] = payload[
            "evaluation_contract_version"
        ]
    return metrics


def _task_contract_version(task: TaskSpec) -> str:
    """返回任务应使用的评分合同版本。

    v3 任务的科学载荷绑定 ``r1d_protocol_scoring_v3``；v2 历史任务按旧
    ``legacy_v1`` 语义执行（与 design 一致，v2 任务只读且不改变历史结果）。
    """
    if task.schema_version == TASK_SCHEMA_VERSION_V3:
        return SCORING_CONTRACT_VERSION
    return EVALUATION_CONTRACT_VERSION_LEGACY


@contextlib.contextmanager
def _evaluation_contract_version_env(version: str) -> Iterator[None]:
    """临时设置 ``R1D_EVALUATION_CONTRACT_VERSION``，退出时恢复原值。

    execution 层只在 ``run_v12_episode`` 内读取该环境变量；try/finally 保证
    worker 进程后续逻辑（产物写入/completion）不受该临时状态影响。
    """
    if version not in EVALUATION_CONTRACT_VERSIONS:
        raise ValueError(
            f"不支持的评分合同版本：{version!r}；"
            f"可用版本：{list(EVALUATION_CONTRACT_VERSIONS)}"
        )
    previous = os.environ.get(_EVALUATION_CONTRACT_VERSION_ENV)
    os.environ[_EVALUATION_CONTRACT_VERSION_ENV] = version
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(_EVALUATION_CONTRACT_VERSION_ENV, None)
        else:
            os.environ[_EVALUATION_CONTRACT_VERSION_ENV] = previous


def _result_physics_identity(result: Any) -> dict[str, Any] | None:
    """从回合结果的 ``metrics["physics_identity"]`` 取出执行侧物理身份。

    结构（与 D 约定）：``{"hash": <64 位小写十六进制>, "version": ...}``；
    缺失或不是映射时返回 None。
    """
    metrics = getattr(result, "metrics", None)
    if not isinstance(metrics, dict):
        return None
    identity = metrics.get("physics_identity")
    if not isinstance(identity, dict):
        return None
    return identity


def _check_effective_physics_identity(
    task: TaskSpec, result: Any
) -> tuple[str | None, dict[str, Any] | None]:
    """核对 v3 任务声明的 effective_physics_hash 与执行侧物理身份。

    只有 v3 且任务声明了 ``effective_physics_hash`` 时才校验；执行结果缺少
    ``metrics["physics_identity"]["hash"]`` 记 ``effective_physics_missing``，
    与声明不一致记 ``effective_physics_mismatch``。

    Returns:
        ``(failure_reason, identity)``：通过或不适用时 failure_reason 为 None。
    """
    if task.schema_version != TASK_SCHEMA_VERSION_V3:
        return None, None
    expected = task.effective_physics_hash
    if expected is None:
        return None, None
    identity = _result_physics_identity(result)
    if identity is None or not isinstance(identity.get("hash"), str):
        return "effective_physics_missing", identity
    if identity["hash"].lower() != expected.lower():
        return "effective_physics_mismatch", identity
    return None, identity


def _write_effective_physics_failure(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    failure_reason: str,
    contract_version: str,
    expected_hash: str | None,
    identity: dict[str, Any] | None,
    started_utc: str,
    started_perf: float,
    extra_metadata: dict[str, Any] | None,
) -> None:
    """写 ``effective_physics_*`` 科学失败 completion（不写任何科学产物）。"""
    metadata = dict(extra_metadata or {})
    metadata["effective_physics_identity"] = (
        dict(identity) if identity is not None else None
    )
    metadata["v2_artifacts"] = {
        "written": False,
        "reason": failure_reason,
    }
    _write_stopped_completion(
        task=task,
        attempt_dir=attempt_dir,
        status="failed",
        failure_reason=failure_reason,
        metrics={
            "safe_complete_success": False,
            "status": "failed",
            "failure_reason": failure_reason,
            "evaluation_contract_version": contract_version,
            "expected_effective_physics_hash": expected_hash,
            "actual_physics_identity": (
                dict(identity) if identity is not None else None
            ),
        },
        started_utc=started_utc,
        started_perf=started_perf,
        extra_metadata=metadata,
        log_message="v3 生效物理身份校验失败，写 failed completion",
    )


def _write_error_completion(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    started_utc: str,
    started_perf: float,
    exc: BaseException,
    extra_metadata: dict[str, Any] | None = None,
    error_kind: str = "execution_error",
    stage: str | None = None,
) -> None:
    """在异常时写一个可审计的 error completion（不补写证据）。

    ``error_kind`` 必须是合同枚举：真正 ``run_v12_episode`` 抛异常记
    ``execution_error``（合法执行失败）；回合已跑完后证据序列化/落盘/身份
    校验失败记 ``artifact_integrity_error``（resolver 会升级为 invalid）。
    既有 completion.json 一律不覆盖，保留已声明证据与半成品。
    """
    completion_path = attempt_dir / _COMPLETION_NAME
    if completion_path.exists():
        logger.error(
            "attempt 已有 completion.json，拒绝用 error completion 覆盖：%s",
            completion_path,
        )
        return
    failure = f"{type(exc).__name__}: {exc}"
    metadata = dict(extra_metadata or {})
    metadata["error_kind"] = error_kind
    if stage is not None:
        metadata["error_stage"] = stage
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
        extra_metadata=metadata,
    )
    completion.save(completion_path)
    logger.info(
        "写 error completion task=%s attempt=%s kind=%s stage=%s reason=%s",
        task.task_id,
        attempt_dir.name,
        error_kind,
        stage,
        failure,
    )


def _write_stopped_completion(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    status: str,
    failure_reason: str,
    metrics: dict[str, Any],
    started_utc: str,
    started_perf: float,
    extra_metadata: dict[str, Any] | None = None,
    log_message: str,
) -> None:
    """写"未完整跑完"的终态/半终态 completion（timeout / interrupted 共用）。

    与 ``_write_error_completion`` 的区别：``status`` 由调用方指定，用于表达
    软预算到期（timeout，合法终态）或收到中断（interrupted，非终态）；
    两种情况都不得声明任何 v2/trajectory/evaluation/physics 产物。
    既有 completion.json 一律不覆盖。
    """
    completion_path = attempt_dir / _COMPLETION_NAME
    if completion_path.exists():
        logger.error(
            "attempt 已有 completion.json，拒绝用 %s completion 覆盖：%s",
            status,
            completion_path,
        )
        return
    metadata = dict(extra_metadata or {})
    completion = _completion_payload(
        task=task,
        attempt_dir=attempt_dir,
        status=status,
        failure_reason=failure_reason,
        metrics=dict(metrics),
        artifacts={},
        wall_time_s=time.perf_counter() - started_perf,
        started_utc=started_utc,
        finished_utc=_utc_now(),
        extra_metadata=metadata,
    )
    completion.save(completion_path)
    logger.warning(
        "%s task=%s attempt=%s status=%s reason=%s",
        log_message,
        task.task_id,
        attempt_dir.name,
        status,
        failure_reason,
    )


# 未完整回合 completion 需要保留的运行状态事实键（S3 切片 MC-16/17）。
# 这些键来自 V12EpisodeResult.metrics 投影（execution.py/results.py 产生），
# 只透传确实存在且非 None 的值，不伪造 0/False。
_RUN_STATE_METRIC_KEYS = (
    "execution_outcome",
    "execution_stop_reason",
    "safety_evidence",
    "evaluation_skipped_reason",
    "safety_stop_count",
    "emergency_stop_count",
    "timed_out",
    "cancelled",
)

# 「执行侧安全原因」集合：与这些原因同现的软超时/取消必须保留安全诊断，
# 不能只剩 timeout/cancelled。
_SAFETY_FAILURE_REASONS = frozenset({
    "observed_forbidden_contact",
    "safety_evidence_incomplete",
})


def _copy_run_state_metrics(run_metrics: dict[str, Any]) -> dict[str, Any]:
    """把未完整回合的运行状态事实抄进 completion metrics（不伪造缺失值）。"""
    state: dict[str, Any] = {}
    for key in _RUN_STATE_METRIC_KEYS:
        if key in run_metrics and run_metrics[key] is not None:
            state[key] = run_metrics[key]
    return state


def _timeout_completion_failure_reason(run_metrics: dict[str, Any]) -> str:
    """软超时 completion 的诊断原因：安全/执行原因优先，否则保留 wall_timeout。

    「禁止接触 + 超时同现」时不能只剩 timeout 诊断，但 completion.status 必须
    仍为 "timeout"（调度层 timeout 分类兼容），超时事实 timed_out=True 保留。
    """
    reason = run_metrics.get("failure_reason")
    if isinstance(reason, str) and reason in _SAFETY_FAILURE_REASONS:
        return reason
    outcome = run_metrics.get("execution_outcome")
    if outcome == "failed" and isinstance(reason, str) and reason:
        return reason
    return "wall_timeout"


def _write_timeout_completion(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    result: Any,
    started_utc: str,
    started_perf: float,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """软预算（R1D_SOFT_DEADLINE_S）到期时写 status="timeout" completion。

    软超时回合只有部分运行指标，没有评价/物理快照，因此不写任何
    trajectory/v12_episode/evaluation/physics_snapshot 产物；resolution
    侧把 completion.status="timeout" 直通映射为 timeout 状态。

    MC-16/17：保留执行状态事实（execution_outcome/execution_stop_reason/
    safety_evidence/evaluation_skipped_reason/safety_stop_count 等）。若同回合
    已发生禁止接触等安全失败，failure_reason 记安全原因而不是只剩
    wall_timeout；status 仍是 timeout，timed_out 事实不删，产物仍不提交。
    """
    run_metrics = dict(getattr(result, "metrics", None) or {})
    timeout_metadata = dict(extra_metadata or {})
    timeout_metadata["v2_artifacts"] = {
        "written": False,
        "reason": "run_incomplete_soft_deadline",
    }
    metrics: dict[str, Any] = {
        "safe_complete_success": False,
        "status": "timeout",
        "timed_out": True,
        "total_steps": int(run_metrics.get("total_steps", 0) or 0),
        "safe_steps": int(run_metrics.get("safe_steps", 0) or 0),
    }
    metrics.update(_copy_run_state_metrics(run_metrics))
    _write_stopped_completion(
        task=task,
        attempt_dir=attempt_dir,
        status="timeout",
        failure_reason=_timeout_completion_failure_reason(run_metrics),
        metrics=metrics,
        started_utc=started_utc,
        started_perf=started_perf,
        extra_metadata=timeout_metadata,
        log_message="软预算到期，写 timeout completion",
    )


def _write_prepare_early_stop_completion(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    result: Any,
    started_utc: str,
    started_perf: float,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """prepare 取消/超时/失败且未形成合法轨迹时写结构化 attempt 失败。

    MC-19：这类回合没有可核验轨迹，不得进入证据/轨迹/v2 产物写入路径；
    只写结构化 attempt 失败记录并保留执行状态事实，调用方返回非零退出码。
    软超时（timed_out）仍以 status="timeout" 落盘，保留超时事实（timed_out
    标志、execution_outcome/execution_stop_reason），不把安全原因稀释成
    单纯 timeout；但该 attempt 未形成合法轨迹，故进程退出码非零。
    C1-02：status 必须按**独立超时事实**判定，不能只看 execution_outcome。
    结果层 ``finalize_execution_status`` 按“安全优先”把「禁止接触 × 超时」
    归一为 ``execution_outcome="failed"``，但 ``timed_out=True`` 同时成立；
    若只按 outcome 选 status 会写成 "failed"，非零退出后调度层
    ``resolve_attempt_outcome`` 会把该 attempt 误判成 error/execution_error，
    破坏“调度层 timeout 分类兼容”。安全原因（如 observed_forbidden_contact）
    仍原样保留在 failure_reason/metrics 中，不被 timeout 覆盖。
    合法不可达回合（有评价/物理快照）不走本分支。
    """
    run_metrics = dict(getattr(result, "metrics", None) or {})
    outcome = str(run_metrics.get("execution_outcome") or "")
    # C1-02：独立超时事实优先于 execution_outcome（安全失败会在结果层胜出）。
    timed_out_fact = run_metrics.get("timed_out") is True or outcome == "timed_out"
    status = "timeout" if timed_out_fact else "failed"
    failure_reason = run_metrics.get("failure_reason")
    if not isinstance(failure_reason, str) or not failure_reason:
        failure_reason = {
            "cancelled": "cancelled",
            "timed_out": "wall_timeout",
        }.get(outcome, "episode_error")
    metadata = dict(extra_metadata or {})
    metadata["v2_artifacts"] = {
        "written": False,
        "reason": "prepare_early_stop",
    }
    metadata["error_kind"] = "execution_error"
    metadata["error_stage"] = "prepare_early_stop"
    metrics: dict[str, Any] = {
        "safe_complete_success": False,
        "status": status,
        "total_steps": int(run_metrics.get("total_steps", 0) or 0),
        "safe_steps": int(run_metrics.get("safe_steps", 0) or 0),
    }
    if timed_out_fact:
        metrics["timed_out"] = True
    elif outcome == "cancelled":
        metrics["cancelled"] = True
    metrics.update(_copy_run_state_metrics(run_metrics))
    _write_stopped_completion(
        task=task,
        attempt_dir=attempt_dir,
        status=status,
        failure_reason=failure_reason,
        metrics=metrics,
        started_utc=started_utc,
        started_perf=started_perf,
        extra_metadata=metadata,
        log_message="prepare 早退未形成合法轨迹，写结构化 attempt 失败记录",
    )


def _write_interrupted_completion(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    started_utc: str,
    started_perf: float,
    extra_metadata: dict[str, Any] | None = None,
) -> None:
    """收到 KeyboardInterrupt 时写 status="interrupted" 半终态 completion。

    interrupted 不是合法终态，resume 时允许补跑；该 completion 不声明任何
    科学或 v2 产物，仅记录中断事实与已有校验元数据。
    """
    interrupted_metadata = dict(extra_metadata or {})
    interrupted_metadata["v2_artifacts"] = {
        "written": False,
        "reason": "cancelled",
    }
    _write_stopped_completion(
        task=task,
        attempt_dir=attempt_dir,
        status="interrupted",
        failure_reason="interrupted",
        metrics={
            "safe_complete_success": False,
            "status": "interrupted",
            "interrupted": True,
        },
        started_utc=started_utc,
        started_perf=started_perf,
        extra_metadata=interrupted_metadata,
        log_message="收到中断，写 interrupted completion",
    )


# ---------------------------------------------------------------------------
# 执行前校验
# ---------------------------------------------------------------------------


def _attempt_number(attempt_dir: Path) -> int:
    """从 ``attempt-XXXX`` 目录名解析序号。"""
    name = attempt_dir.name
    prefix = "attempt-"
    if not name.startswith(prefix) or not name[len(prefix):].isdigit():
        raise InputValidationError(f"attempt 目录名必须形如 attempt-0001：{attempt_dir}")
    return int(name[len(prefix):])


def _campaign_root(task: TaskSpec, attempt_dir: Path) -> Path:
    """由 attempt 目录反推 campaign root（root/raw/<task_id>/attempt-XXXX）。"""
    attempt_dir = Path(attempt_dir)
    if attempt_dir.parents[1].name != "raw":
        raise InputValidationError(
            f"attempt 目录必须位于 <root>/raw/<task_id>/attempt-XXXX：{attempt_dir}"
        )
    if attempt_dir.parent.name != task.task_id:
        raise InputValidationError(
            f"attempt 目录的 task_id 段与任务不一致："
            f"{attempt_dir.parent.name!r} != {task.task_id!r}"
        )
    root = attempt_dir.parents[2]
    expected = task.attempt_dir(root, _attempt_number(attempt_dir))
    if expected.resolve() != attempt_dir.resolve():
        raise InputValidationError(
            f"attempt 目录与任务输出模板不一致：{attempt_dir} != {expected}"
        )
    return root


def _load_campaign_config(root: Path) -> CampaignConfig:
    """从 campaign root 读取 ``config.yaml``（物化时写入的 campaign 快照）。"""
    path = Path(root) / "config.yaml"
    if not path.is_file():
        raise InputValidationError(f"campaign 配置不存在：{path}")
    return load_campaign(path)


def _json_value(value: Any) -> Any:
    """把 numpy/标量覆盖值转成 JSON 原生值（与生成器一致）。"""
    return cases_module._json_value(value)


def _first_diff(expected: Any, actual: Any, *, prefix: str = "") -> str | None:
    """递归比较两个 JSON 原生结构，返回第一处差异描述（相同返回 None）。"""
    if isinstance(expected, dict) and isinstance(actual, dict):
        expected_keys = set(expected)
        actual_keys = set(actual)
        if expected_keys != actual_keys:
            return (
                f"{prefix or '<root>'} 键集合不一致："
                f"缺少 {sorted(expected_keys - actual_keys)}，"
                f"多出 {sorted(actual_keys - expected_keys)}"
            )
        for key in sorted(expected, key=str):
            diff = _first_diff(
                expected[key], actual[key], prefix=f"{prefix}.{key}" if prefix else str(key)
            )
            if diff is not None:
                return diff
        return None
    if isinstance(expected, list) and isinstance(actual, list):
        if len(expected) != len(actual):
            return f"{prefix} 长度不一致：{len(expected)} != {len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual, strict=True)):
            diff = _first_diff(left, right, prefix=f"{prefix}[{index}]")
            if diff is not None:
                return diff
        return None
    if isinstance(expected, bool) != isinstance(actual, bool):
        return f"{prefix} 类型不一致：{expected!r} vs {actual!r}"
    if expected != actual:
        return f"{prefix} 值不一致：{expected!r} != {actual!r}"
    return None


def _check_argv_against_task(
    task: TaskSpec,
    parsed: argparse.Namespace,
    attempt_dir: Path,
    campaign: CampaignConfig,
) -> None:
    """argv 解析结果必须与任务载荷一致（输出路径只允许指向本 attempt）。"""
    expected_position = task.mode == "position"
    if bool(parsed.position_mode) != expected_position:
        raise InputValidationError(
            f"--position-mode 与 task.mode 不一致：{parsed.position_mode} vs {task.mode}"
        )
    if not parsed.serve_box:
        raise InputValidationError("argv 缺少 --serve-box，与生成器约定不一致")
    if not parsed.no_plot:
        raise InputValidationError("argv 缺少 --no-plot，与生成器约定不一致")
    output = parsed.output
    if not output:
        raise InputValidationError("argv 缺少 --output")
    output_path = Path(output)
    expected_rel = f"raw/{task.task_id}/{attempt_dir.name}"
    output_posix = output_path.as_posix()
    # 物化任务保留 ``{attempt:04d}`` 占位符；scheduler 传递实际 attempt 目录。
    template_posix = Path(
        task.output_template.format(task_id=task.task_id, attempt=0).replace(
            "attempt-0000", "attempt-{attempt:04d}"
        )
    ).as_posix()
    allowed_posix = {
        expected_rel,
        Path(expected_rel).as_posix(),
        template_posix,
        attempt_dir.as_posix(),
        attempt_dir.resolve().as_posix(),
    }
    if output_posix not in allowed_posix and output_path.resolve() != attempt_dir.resolve():
        raise InputValidationError(
            f"--output 与任务 attempt 目录不一致：{output!r} != {expected_rel!r}"
        )
    overrides = _parse_override_args(list(parsed.task_overrides))
    expected_overrides = {
        str(key): str(_format_override(value))
        for key, value in sorted(task.task_overrides.items())
    }
    if overrides != expected_overrides:
        raise InputValidationError(
            "argv --task-overrides 与任务载荷不一致："
            f"argv={overrides!r} task={expected_overrides!r}"
        )
    for name, actual, expected in (
        ("--robot-config", parsed.robot_config, campaign.robot_profile_path),
        ("--runtime-config", parsed.runtime_config, campaign.runtime_path),
        ("--racket-config", parsed.racket_config, campaign.racket_path),
    ):
        if str(actual) != str(expected):
            raise InputValidationError(
                f"{name} 与 campaign 固定路径不一致：{actual!r} != {expected!r}"
            )


def _format_override(value: Any) -> str:
    """复刻生成器的覆盖值字符串格式（与 ``_build_v12_argv`` 一致）。"""
    return cases_module._format_override_value(value)


def _serve_geometry_from_resolved(
    resolved: Any, *, max_retries: int
) -> dict[str, Any]:
    """由已解析配置重算 R1D 实际发球几何（与生成器 ``_serve_geometry`` 同口径）。"""
    serve = dict(resolved.serve_config)
    scene = dict(resolved.scene_config)
    target = np.asarray(resolved.target_center, dtype=np.float64)
    distance = float(serve.get("serve_distance", 8.0))
    height = float(serve.get("serve_height", 1.2))
    rm65_half = np.asarray(
        serve.get("serve_box_halfsize", (4.0, 0.1, 0.15)), dtype=np.float64
    )
    center = (float(target[0] + distance), float(target[1]), height)
    halfsize = (
        float(rm65_half[1]),
        float(rm65_half[0]),
        float(rm65_half[2]),
    )
    shoulder = np.asarray(resolved.target_center, dtype=np.float64)
    return {
        "center": center,
        "halfsize": halfsize,
        "target_center": tuple(float(item) for item in target),
        "target_offset": float(resolved.target_offset),
        "shoulder_pos": tuple(float(item) for item in shoulder),
        "workspace_radius": float(resolved.workspace_radius),
        "ball_speed": float(serve.get("ball_speed", 7.0)),
        "use_bounce": bool(scene.get("use_bounce", True)),
        "bounce_restitution": float(scene.get("bounce_restitution", 0.75)),
        "bounce_friction": 0.95,
        "max_retries": int(max_retries),
        "rm65_halfsize": tuple(float(item) for item in rm65_half),
    }


def _resolved_json_file(root: Path, relative: str) -> dict[str, Any]:
    """在 campaign root 下严格解析一个 JSON 输入文件。"""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise InputValidationError(f"输入文件路径逃逸 campaign root：{relative!r}")
    if not path.is_file():
        raise InputValidationError(f"输入文件不存在：{relative!r} -> {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"输入文件不是合法 JSON：{relative!r}：{exc}") from exc
    if not isinstance(payload, dict):
        raise InputValidationError(f"输入文件顶层必须是对象：{relative!r}")
    return payload


def _repo_file(relative: str) -> Path:
    """把仓库相对路径解析成绝对路径；必须存在。"""
    path = Path(relative)
    resolved = path if path.is_absolute() else (_REPO_ROOT / path)
    if not resolved.is_file():
        raise InputValidationError(f"配置源文件不存在：{relative!r} -> {resolved}")
    return resolved


def _validate_ball_case(
    task: TaskSpec,
    *,
    resolved: Any,
    campaign: CampaignConfig,
    case_payload: dict[str, Any],
) -> None:
    """校验 case 文件与由已解析配置重算的球初态逐位一致。"""
    if case_payload.get("case_id") != task.case_id:
        raise InputValidationError(
            f"case 文件 case_id 与任务不一致：{case_payload.get('case_id')!r}"
        )
    if case_payload.get("phase") != task.phase:
        raise InputValidationError(
            f"case 文件 phase 与任务不一致：{case_payload.get('phase')!r}"
        )
    seed = int(case_payload.get("seed", -1))
    parsed = _parse_argv(task.argv)
    if int(parsed.seed) != seed:
        raise InputValidationError(
            f"argv --seed 与 case seed 不一致：{parsed.seed} != {seed}"
        )
    geometry = _serve_geometry_from_resolved(
        resolved, max_retries=int(campaign.case_generator.get("max_retries", 500))
    )
    generator = case_payload.get("generator")
    if not isinstance(generator, dict):
        raise InputValidationError("case 文件缺少 generator 字典")
    for key, value in (
        ("serve_box_center", geometry["center"]),
        ("serve_box_halfsize", geometry["halfsize"]),
        ("target_center", geometry["target_center"]),
        ("target_offset", geometry["target_offset"]),
        ("shoulder_pos", geometry["shoulder_pos"]),
        ("workspace_radius", geometry["workspace_radius"]),
        ("ball_speed", geometry["ball_speed"]),
        ("use_bounce", geometry["use_bounce"]),
        ("bounce_restitution", geometry["bounce_restitution"]),
        ("bounce_friction", geometry["bounce_friction"]),
        ("max_retries", geometry["max_retries"]),
        ("rm65_semantic_halfsize", geometry["rm65_halfsize"]),
    ):
        actual = generator.get(key)
        if isinstance(value, tuple) and isinstance(actual, list):
            actual = tuple(actual)
        if isinstance(value, bool):
            if bool(actual) is not value:
                raise InputValidationError(
                    f"case.generator.{key} 与解析配置不一致：{actual!r} != {value!r}"
                )
            continue
        if actual != value:
            raise InputValidationError(
                f"case.generator.{key} 与解析配置不一致：{actual!r} != {value!r}"
            )
    # 用已解析配置的几何 + case seed 重新采样来球，必须与冻结初态逐位一致。
    rng = np.random.default_rng(seed)
    p0, v0, p_hit = cases_module.sample_case_ball(
        serve_box_center=geometry["center"],
        serve_box_halfsize=geometry["halfsize"],
        target_center=geometry["target_center"],
        target_offset=geometry["target_offset"],
        shoulder_pos=geometry["shoulder_pos"],
        workspace_radius=geometry["workspace_radius"],
        ball_speed=geometry["ball_speed"],
        use_bounce=geometry["use_bounce"],
        bounce_restitution=geometry["bounce_restitution"],
        bounce_friction=geometry["bounce_friction"],
        rng=rng,
        max_retries=geometry["max_retries"],
    )
    recomputed = {
        "p0": [float(item) for item in p0],
        "v0": [float(item) for item in v0],
        "p_hit": [float(item) for item in p_hit],
    }
    expected = {
        "p0": [float(item) for item in task.ball_initial_state["p0"]],
        "v0": [float(item) for item in task.ball_initial_state["v0"]],
        "p_hit": [float(item) for item in task.ball_initial_state["p_hit"]],
    }
    if recomputed != expected:
        diff = _first_diff(expected, recomputed, prefix="ball_initial_state")
        raise InputValidationError(
            f"解析配置重算的球初态与任务载荷不一致：{diff}"
        )


def _validate_physics_identity(
    task: TaskSpec, campaign: CampaignConfig
) -> PhysicsOverride:
    """校验物理模型摘要/条件与 campaign 固定输入一致。"""
    physics_hash = compute_physics_model_hash(
        file_paths=cases_module._physics_files(campaign),
        estimates=campaign.physics_estimates,
    )
    if physics_hash != task.physics_model_hash:
        raise InputValidationError(
            f"physics_model_hash 与当前 campaign 文件不一致："
            f"{task.physics_model_hash!r} != {physics_hash!r}"
        )
    match = None
    for condition in campaign.physical_conditions:
        if condition.condition_id == task.physics_condition_id:
            match = condition
            break
    if match is None:
        raise InputValidationError(
            f"campaign 缺少物理条件：{task.physics_condition_id!r}"
        )
    for field in (
        "condition_id",
        "damping_scale",
        "armature_scale",
        "racket_mass_scale",
        "restitution",
    ):
        if getattr(match, field) != task.physics_condition.get(field):
            raise InputValidationError(
                f"physics_condition.{field} 与 campaign 条件不一致："
                f"{task.physics_condition.get(field)!r} != {getattr(match, field)!r}"
            )
    return PhysicsOverride.from_dict(task.physics_condition)


def _validate_candidate_payload(
    task: TaskSpec, campaign: CampaignConfig, payload: dict[str, Any]
) -> None:
    """校验候选文件与任务载荷（候选 ID/mode/展开后覆盖）一致。"""
    if payload.get("candidate_id") != task.candidate_id:
        raise InputValidationError(
            f"candidate 文件 candidate_id 与任务不一致：{payload.get('candidate_id')!r}"
        )
    if payload.get("mode") != task.mode:
        raise InputValidationError(
            f"candidate 文件 mode 与任务不一致：{payload.get('mode')!r}"
        )
    merged = dict(campaign.baseline_overrides(task.mode))
    overrides = payload.get("overrides")
    if not isinstance(overrides, dict):
        raise InputValidationError("candidate 文件缺少 overrides 字典")
    merged.update(overrides)
    expected = {
        str(key): _json_value(value) for key, value in sorted(merged.items())
    }
    diff = _first_diff(expected, task.task_overrides, prefix="task_overrides")
    if diff is not None:
        raise InputValidationError(f"候选文件展开覆盖与任务载荷不一致：{diff}")


def _build_input_manifest(
    task: TaskSpec,
    *,
    root: Path,
    campaign: CampaignConfig,
    parsed: argparse.Namespace,
) -> dict[str, Any]:
    """校验全部输入文件存在/可解析并返回带摘要的清单载荷。"""
    files: dict[str, dict[str, Any]] = {}
    for role, relative in sorted(task.inputs.items()):
        relative_path = Path(relative)
        if relative_path.is_absolute():
            raise InputValidationError(f"task.inputs 必须是相对路径：{role}={relative!r}")
        resolved_root = Path(root).resolve()
        path = (resolved_root / relative_path).resolve()
        if not path.is_relative_to(resolved_root):
            raise InputValidationError(f"task.inputs 路径逃逸 campaign root：{relative!r}")
        if not path.is_file():
            raise InputValidationError(f"任务输入文件不存在：{role}={relative!r} -> {path}")
        if role in _JSON_INPUT_ROLES:
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise InputValidationError(
                    f"任务输入文件不是合法 JSON：{role}={relative!r}：{exc}"
                ) from exc
        files[role] = {
            "path": relative_path.as_posix(),
            "sha256": sha256_file(path),
            "size": int(path.stat().st_size),
        }
    # argv 中的配置源路径（仓库相对）也必须真实存在。
    argv_files: dict[str, str] = {}
    for role, relative in (
        ("robot_config", parsed.robot_config),
        ("runtime_config", parsed.runtime_config),
        ("racket_config", parsed.racket_config),
    ):
        path = _repo_file(str(relative))
        argv_files[role] = sha256_file(path)
    for role, relative in (
        ("scenario", campaign.scenario_path),
        ("robot_model", campaign.robot_model_path),
        ("task_config", campaign.task_config_path),
    ):
        _repo_file(str(relative))
    return {
        "schema": _INPUT_MANIFEST_SCHEMA,
        "campaign_id": task.campaign_id,
        "task_id": task.task_id,
        "files": files,
        "argv_files": argv_files,
    }


def _freeze_gates_module() -> Any:
    """延迟导入 A 侧 gates freeze API；未落盘时给出明确输入校验失败。"""
    from scripts.exp import r1d_tuning_gates as gates_module

    for name in ("load_freeze_manifests", "verify_task_inputs_against_freeze"):
        if not hasattr(gates_module, name):
            raise InputValidationError(
                f"gates freeze API 缺失 {name}，P1+ worker 无法证明输入已被冻结"
            )
    return gates_module


def _freeze_path_for_campaign(root: Path, campaign: CampaignConfig) -> Path:
    """按 campaign 配置的 ``paths["reports"]`` 定位冻结记录。

    P1+ 物化（``cases._validate_p0_freeze``）与回放校验（``tuning_replay``）
    都使用 ``campaign.paths["reports"]``；worker 必须与二者一致，否则自定义
    reports 目录下的合法 P1 冻结会在输入校验阶段被误判为缺失。
    """
    reports = str(campaign.paths.get("reports") or "reports")
    return Path(root) / reports / "freeze.json"


def _validate_against_freeze(
    task: TaskSpec,
    *,
    root: Path,
    campaign: CampaignConfig,
    manifest_payload: dict[str, Any],
    candidate_payload: dict[str, Any],
) -> str:
    """校验本 task 的实际输入清单与冻结清单一致（R1-01 worker 部分）。

    P0 允许没有 ``reports/freeze.json``（记 ``source="task_identity"``，因为
    P0 本身就是冻结清单来源阶段）；P1+ 必须有 freeze，并调用 A 侧
    ``load_freeze_manifests`` + ``verify_task_inputs_against_freeze`` 用
    ``repo_root`` 重新核对仓库文件与模型闭包。任何缺失/漂移都转成
    ``InputValidationError``，由 main 写 ``validated=False`` 隔离记录。

    Returns:
        str: 输入验证来源标记（``task_identity`` 或 ``freeze_manifest``）。
    """
    freeze_path = _freeze_path_for_campaign(root, campaign)
    if not freeze_path.is_file():
        if task.phase == "P0":
            return "task_identity"
        raise InputValidationError(
            f"phase {task.phase} 缺少冻结清单 {freeze_path}，拒绝执行"
        )
    gates_module = _freeze_gates_module()
    try:
        frozen = gates_module.load_freeze_manifests(
            freeze_path, campaign_root=Path(root)
        )
        gates_module.verify_task_inputs_against_freeze(
            frozen,
            task=task,
            input_manifest=manifest_payload,
            candidate_payload=candidate_payload,
            protocol_hash=task.evaluation_protocol_hash,
            code_identity_hash=task.code_identity_hash,
            physics_model_hash=task.physics_model_hash,
            repo_root=_REPO_ROOT,
        )
    except InputValidationError:
        raise
    except Exception as exc:  # FreezeError/OSError/JSON 损坏都按输入无效隔离
        raise InputValidationError(
            f"freeze 清单校验失败：{type(exc).__name__}: {exc}"
        ) from exc
    return "freeze_manifest"


def _write_invalid_input_validation(
    task: TaskSpec, attempt_dir: Path, exc: BaseException
) -> None:
    """验证阶段失败时原子写 ``validated=False`` 隔离记录（不写 completion）。"""
    try:
        write_input_validation(
            task,
            attempt_dir,
            validated=False,
            failure_reason=f"{type(exc).__name__}: {exc}",
            source="validation_failed",
        )
    except Exception:
        logger.exception(
            "写 validated=False input_validation 失败 task=%s attempt=%s",
            task.task_id,
            attempt_dir.name,
        )


def _validate_and_prepare(task: TaskSpec, attempt_dir: Path) -> dict[str, Any]:
    """执行前全部真实校验；全部通过才写 ``input_validation.json``。

    Returns:
        dict: ``config`` / ``protocol`` / ``physics_override`` /
        ``campaign`` / ``input_validation_sha256``。

    Raises:
        InputValidationError: 任一身份/配置/球初态/输入文件校验失败。
    """
    attempt_dir = Path(attempt_dir)
    parsed = _parse_argv(task.argv)
    root = _campaign_root(task, attempt_dir)
    campaign = _load_campaign_config(root)
    _check_argv_against_task(task, parsed, attempt_dir, campaign)

    namespace = _build_namespace(task, attempt_dir)
    config = resolve_v12_config(namespace, list(_RESOLVE_EXPLICIT_KEYS))
    effective = cases_module.export_effective_config(config)
    diff = _first_diff(task.effective_config, effective, prefix="effective_config")
    if diff is not None:
        raise InputValidationError(
            "解析后的有效配置与任务载荷不一致（export_effective_config 只覆盖精选字段，"
            f"模型依赖另有物理摘要校验）：{diff}"
        )
    if str(getattr(config, "actuator_mode", "")) != task.mode:
        raise InputValidationError(
            f"解析配置 actuator_mode 与任务模式不一致："
            f"{getattr(config, 'actuator_mode', None)!r} != {task.mode!r}"
        )

    # 任务载荷是“新物化配置”：协议必须走严格解析（未知键即拒绝），不得
    # 用历史宽松 from_dict 掩盖载荷污染。任务读取/执行前校验同口径。
    protocol = parse_protocol_strict(task.evaluation_protocol)
    if protocol.hash != task.evaluation_protocol_hash:
        raise InputValidationError(
            f"evaluation_protocol_hash 与协议内容不一致："
            f"{task.evaluation_protocol_hash!r} != {protocol.hash!r}"
        )

    physics_override = _validate_physics_identity(task, campaign)

    code_hash = code_identity_digest(campaign.code_identity)
    if code_hash != task.code_identity_hash:
        raise InputValidationError(
            f"code_identity_hash 与 campaign 代码身份不一致："
            f"{task.code_identity_hash!r} != {code_hash!r}"
        )

    case_payload = _resolved_json_file(root, task.inputs["case"])
    _validate_ball_case(
        task,
        resolved=config,
        campaign=campaign,
        case_payload=case_payload,
    )
    candidate_payload = _resolved_json_file(root, task.inputs["candidate"])
    _validate_candidate_payload(task, campaign, candidate_payload)
    physics_payload = _resolved_json_file(root, task.inputs["physics"])
    physics_diff = _first_diff(
        task.physics_condition, physics_payload, prefix="physics_condition"
    )
    if physics_diff is not None:
        raise InputValidationError(f"physics 条件文件与任务载荷不一致：{physics_diff}")
    protocol_payload = _resolved_json_file(root, task.inputs["evaluation"])
    protocol_diff = _first_diff(
        task.evaluation_protocol, protocol_payload, prefix="evaluation_protocol"
    )
    if protocol_diff is not None:
        raise InputValidationError(f"protocol.json 与任务载荷不一致：{protocol_diff}")

    manifest = _build_input_manifest(
        task, root=root, campaign=campaign, parsed=parsed
    )
    manifest_payload = {
        "schema": _INPUT_MANIFEST_SCHEMA,
        "campaign_id": task.campaign_id,
        "task_id": task.task_id,
        "attempt_id": attempt_dir.name,
        "files": manifest["files"],
        "argv_files": manifest["argv_files"],
    }
    input_manifest_hash = sha256_payload(manifest_payload)
    # 合同 §4.3 / R1-01：P1+ 必须用当前文件实际清单与冻结清单逐项比对；
    # P0 允许无 freeze 并记录来源。校验失败时这里抛 InputValidationError，
    # main 会写 validated=False 记录（本函数尚未写 input_validation）。
    validation_source = _validate_against_freeze(
        task,
        root=root,
        campaign=campaign,
        manifest_payload=manifest_payload,
        candidate_payload=candidate_payload,
    )
    validation_path = write_input_validation(
        task,
        attempt_dir,
        input_manifest_hash=input_manifest_hash,
        source=validation_source,
    )
    input_validation_sha256 = sha256_file(validation_path)
    logger.info(
        "输入校验通过 task=%s attempt=%s manifest=%s",
        task.task_id,
        attempt_dir.name,
        input_manifest_hash,
    )
    return {
        "config": config,
        "protocol": protocol,
        "physics_override": physics_override,
        "campaign": campaign,
        "input_validation_sha256": input_validation_sha256,
        "validation_source": validation_source,
    }


# ---------------------------------------------------------------------------
# 证据序列化（同步、内存借用窗口内完成）
# ---------------------------------------------------------------------------


def _evidence_identity(task: TaskSpec, attempt_dir: Path) -> dict[str, str]:
    """构造 S2 证据写入所需的六键身份。"""
    if task.task_payload_sha256 is None:
        raise ValueError("v2 任务缺少 task_payload_sha256，拒绝写证据")
    return {
        "campaign": task.campaign_id,
        "task": task.task_id,
        "attempt": attempt_dir.name,
        "code_identity_hash": task.code_identity_hash,
        "protocol_hash": task.evaluation_protocol_hash,
        "task_payload_hash": task.task_payload_sha256,
    }


def _serialize_evidence(
    *,
    task: TaskSpec,
    attempt_dir: Path,
    protocol: EvaluationProtocol,
    evaluation: dict[str, Any],
    evidence: Any,
    evaluation_contract_version: str,
) -> tuple[dict[str, dict[str, Any]], str]:
    """同步写证据文件，返回 (artifacts 条目, evidence_kind)。

    必须在 worker 仍持有 evidence 引用的同步窗口内调用；禁止后台 writer。

    不可达回合（``hit_info is None``）没有可信轨迹：评价模式返回
    ``evaluate_unreachable`` 的固定失败字典（``status="failed"``、
    ``failure_reason="ball_unreachable"``）且 ``evaluation_evidence is None``。
    这类结果必须写 ``kind="unreachable"`` 的专门记录（只有 ``evidence.json``，
    不伪造任何数组证据）；只有“既没有证据、也不是合法不可达结果”才抛错。

    ``evaluation_contract_version``：写入不可达证据时必须用与本次执行一致的
    评分合同版本重算固定失败字典（legacy 19 键 / v2、v3 23 键），否则写入端
    会因版本字段不一致拒绝。
    """
    identity = _evidence_identity(task, attempt_dir)
    if evidence is not None:
        artifacts = write_evaluation_evidence(
            evidence, protocol, attempt_dir, identity=identity
        )
        return artifacts, "evaluation"
    # 不可达判定：以评价结果本身的失败原因/状态为准，而不是 evaluation["kind"]
    # （evaluate_unreachable 的字典没有 kind 键；kind 属于证据文档而非评价字典）。
    if (
        evaluation.get("status") == "failed"
        and evaluation.get("failure_reason") == "ball_unreachable"
    ):
        artifacts = write_unreachable_evidence(
            evaluation,
            protocol,
            attempt_dir,
            identity=identity,
            evaluation_contract_version=evaluation_contract_version,
        )
        return artifacts, "unreachable"
    raise RuntimeError("评价模式未返回 evaluation_evidence，拒绝伪造证据")


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------


def _prepare_early_stop_outcome(result: Any) -> str | None:
    """判定「prepare 早退且未形成合法轨迹」的执行结果终态。

    MC-19：满足以下四条才算早退——执行终态为 cancelled/timed_out/failed、
    零物理步、未产生评价、且主阶段被取消/超时跳过（post_hit_skipped_reason
    为 cancelled/timeout）；此时不存在可核验轨迹，worker 不得进入 v2 产物
    写入路径。合法不可达回合会带评价/物理快照与证据，不走本分支；已有合法
    部分轨迹的软超时（total_steps>0）仍由既有 timeout completion 分支处理，
    保持调度层 timeout 分类兼容。
    """
    run_metrics = dict(getattr(result, "metrics", None) or {})
    outcome = str(run_metrics.get("execution_outcome") or "")
    if outcome not in {"cancelled", "timed_out", "failed"}:
        return None
    if int(run_metrics.get("total_steps", 0) or 0) != 0:
        return None
    if getattr(result, "evaluation", None) is not None:
        return None
    if str(run_metrics.get("post_hit_skipped_reason") or "") not in {
        "cancelled",
        "timeout",
    }:
        return None
    return outcome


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

    task = load_task(args.tasks, args.task_id)
    # 旧 v1 任务只读：执行前必须拒绝，且不写任何验证/证据记录。
    try:
        assert_task_executable(task)
    except ValueError as exc:
        logger.error("任务不可执行（旧版 schema）：%s", exc)
        return 2

    started_utc = _utc_now()
    started_perf = time.perf_counter()

    # 阶段一：执行前校验。失败时写 validated=False 隔离记录，绝不写 completion。
    try:
        prepared = _validate_and_prepare(task, attempt_dir)
    except Exception as exc:
        logger.exception("执行前输入校验失败，写 validated=False 隔离记录")
        _write_invalid_input_validation(task, attempt_dir, exc)
        return 2

    protocol: EvaluationProtocol = prepared["protocol"]
    # 任务绑定的评分合同版本（v3→r1d_protocol_scoring_v3；v2→legacy_v1），
    # 通过环境变量在 run_v12_episode 调用期间显式注入，且记录进 completion
    # metadata 供 verify 复核版本一致性。
    contract_version = _task_contract_version(task)
    extra_metadata: dict[str, Any] = {
        "validation_source": prepared["validation_source"],
        "input_validation_sha256": prepared["input_validation_sha256"],
        "evaluation_contract_version": contract_version,
    }

    # 阶段二之一：真实回合执行。只有这里的异常才是合法 execution_error。
    config = prepared["config"]
    ball = task.ball_initial_state
    p0 = np.asarray(ball["p0"], dtype=np.float64)
    v0 = np.asarray(ball["v0"], dtype=np.float64)
    logger.info(
        "执行 task=%s mode=%s case=%s physics=%s",
        task.task_id,
        task.mode,
        task.case_id,
        task.physics_condition_id,
    )
    try:
        with _evaluation_contract_version_env(contract_version):
            result = run_v12_episode(
                config,
                ball_initial_state=(p0, v0),
                evaluation_protocol=protocol,
                physics_override=prepared["physics_override"],
            )
    except KeyboardInterrupt:
        # 调度器取消/操作员 Ctrl-C：写 interrupted 半终态（可 resume 补跑），
        # 不写任何 v2/轨迹/评价产物，随后原样重抛保持中断语义。
        logger.warning("回合执行收到 KeyboardInterrupt（interrupted）")
        try:
            _write_interrupted_completion(
                task=task,
                attempt_dir=attempt_dir,
                started_utc=started_utc,
                started_perf=started_perf,
                extra_metadata=extra_metadata,
            )
        except Exception:
            logger.exception("写 interrupted completion 失败，继续重抛中断")
        raise
    except Exception as exc:
        logger.exception("回合执行失败（execution_error）")
        try:
            _write_error_completion(
                task=task,
                attempt_dir=attempt_dir,
                started_utc=started_utc,
                started_perf=started_perf,
                exc=exc,
                extra_metadata=extra_metadata,
                error_kind="execution_error",
                stage="run_v12_episode",
            )
        except Exception:
            logger.exception("写 error completion 失败")
        return 1

    # MC-19：prepare 取消/安全失败且未形成合法轨迹（零步、无评价）时，
    # 只写结构化 attempt 失败记录并非零退出；不进入证据/轨迹/v2 产物写入，
    # 避免把不完整回合伪装成可回放产物或 artifact_integrity_error。
    early_stop_outcome = _prepare_early_stop_outcome(result)
    if early_stop_outcome is not None:
        logger.error(
            "prepare 早退未形成合法轨迹 task=%s outcome=%s，写结构化失败记录",
            task.task_id,
            early_stop_outcome,
        )
        try:
            _write_prepare_early_stop_completion(
                task=task,
                attempt_dir=attempt_dir,
                result=result,
                started_utc=started_utc,
                started_perf=started_perf,
                extra_metadata=extra_metadata,
            )
        except Exception:
            logger.exception("写结构化 prepare 早退 completion 失败")
            return 1
        return 1

    # 阶段二之一半：v3 任务核对“执行侧生效物理身份”。
    # 执行层必须在 result.metrics["physics_identity"] 回报本次真正注入的
    # 物理身份；它与任务物化时冻结的 effective_physics_hash 必须一致。缺失或
    # 不一致都属于科学失败：只写 failed completion，不写任何 v2/证据/评价
    # 产物（避免把错误物理下的回合伪装成可核验结果），并返回 1。
    physics_failure_reason, effective_physics_identity = (
        _check_effective_physics_identity(task, result)
    )
    if effective_physics_identity is not None:
        extra_metadata["effective_physics_identity"] = dict(
            effective_physics_identity
        )
    if physics_failure_reason is not None:
        logger.error(
            "v3 生效物理身份校验失败 task=%s reason=%s expected=%s actual=%s",
            task.task_id,
            physics_failure_reason,
            task.effective_physics_hash,
            effective_physics_identity,
        )
        try:
            _write_effective_physics_failure(
                task=task,
                attempt_dir=attempt_dir,
                failure_reason=physics_failure_reason,
                contract_version=contract_version,
                expected_hash=task.effective_physics_hash,
                identity=effective_physics_identity,
                started_utc=started_utc,
                started_perf=started_perf,
                extra_metadata=extra_metadata,
            )
        except Exception:
            logger.exception("写 effective_physics 失败 completion 失败")
            return 1
        return 1

    # 软预算到期（R1D_SOFT_DEADLINE_S 由调度器注入、execution 层读取）时，
    # 回合只完成了部分运行段：仅写 timeout completion，不写 v2/轨迹/评价/
    # 物理快照，避免把不完整回合伪装成成功或可回放产物。
    if bool(getattr(result, "metrics", {}).get("timed_out", False)):
        try:
            _write_timeout_completion(
                task=task,
                attempt_dir=attempt_dir,
                result=result,
                started_utc=started_utc,
                started_perf=started_perf,
                extra_metadata=extra_metadata,
            )
        except Exception:
            logger.exception("写 timeout completion 失败")
            return 1
        return 0

    # 阶段二之二：证据序列化 + evaluation/physics/trajectory/completion 落盘。
    # 这里的任何失败都是“回合已运行但产物不可核验”→ artifact_integrity_error，
    # 必须保留已写半成品，且不得覆盖/删除已成功 completion。
    stage = "episode_result"
    try:
        if result.evaluation is None:
            raise RuntimeError("评价模式未返回 evaluation")
        evaluation = dict(result.evaluation)
        evidence = getattr(result, "evaluation_evidence", None)
        # 证据必须在 worker 释放/复用数组引用前同步写盘（禁止后台 writer）。
        stage = "serialize_evidence"
        evidence_artifacts, evidence_kind = _serialize_evidence(
            task=task,
            attempt_dir=attempt_dir,
            protocol=protocol,
            evaluation=evaluation,
            evidence=evidence,
            evaluation_contract_version=contract_version,
        )
        evidence = None  # 写完立即释放借用引用

        physics_snapshot = result.physics_snapshot
        unreachable = evidence_kind == "unreachable"
        if physics_snapshot is None and not unreachable:
            raise RuntimeError("物理覆盖模式未返回 physics_snapshot")

        stage = "evaluation"
        atomic_write_json(attempt_dir / _EVALUATION_NAME, evaluation)

        # 不可达回合没有可信轨迹：不写 trajectory.npz / evidence.npz，
        # completion artifacts 只保留专门证据 + evaluation + 真实物理快照。
        artifacts: dict[str, Any] = {}
        if not unreachable:
            stage = "trajectory"
            _write_trajectory(result, attempt_dir / _TRAJECTORY_NAME)
            artifacts["trajectory"] = _artifact_entry(
                attempt_dir / _TRAJECTORY_NAME, _TRAJECTORY_NAME
            )
            # v2 产物必须与真实回合同源：交给既有 writer 从 result 写
            # config/模型闭包/标准数组/快照，回放侧据此重建，不再读原输入。
            # 仅“科学内容本身无法物化”（非有限数组，专用异常）属于科学失败
            # 优先：显式跳过并记录原因，保持原 completion status/failure_reason，
            # 绝不升级为 artifact_integrity_error，也不清洗/补造数组或依赖清单。
            # 其余 writer 异常（缺/为空依赖清单、形状不一致、复制后摘要漂移、
            # 坏配置等 ValueError，以及 OSError）都是产物完整性错误，必须向
            # 外层传播为 artifact_integrity_error，禁止静默降级。
            stage = "v12_episode"
            try:
                artifacts.update(_write_v12_episode_artifacts(result, attempt_dir))
            except NonFiniteArtifactContentError as exc:
                logger.warning(
                    "v2 产物科学内容不可物化（非有限数组），显式跳过 v2 写入"
                    "（保持原回合状态）：%s",
                    exc,
                )
                extra_metadata["v2_artifacts"] = {
                    "written": False,
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            else:
                extra_metadata["v2_artifacts"] = {"written": True}
        stage = "evaluation_artifact"
        artifacts["evaluation"] = _artifact_entry(
            attempt_dir / _EVALUATION_NAME, _EVALUATION_NAME
        )
        if physics_snapshot is not None:
            stage = "physics_snapshot"
            atomic_write_json(attempt_dir / _PHYSICS_NAME, physics_snapshot)
            artifacts["physics_snapshot"] = _artifact_entry(
                attempt_dir / _PHYSICS_NAME, _PHYSICS_NAME
            )
        artifacts.update(evidence_artifacts)
        extra_metadata["evidence_kind"] = evidence_kind
        status = str(evaluation.get("status", "failed"))
        stage = "completion"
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
            extra_metadata=extra_metadata,
        )
        completion.save(attempt_dir / _COMPLETION_NAME)
        logger.info(
            "完成 task=%s status=%s evidence=%s safe=%s wall=%.1fs",
            task.task_id,
            status,
            evidence_kind,
            bool(evaluation.get("safe_complete_success")),
            time.perf_counter() - started_perf,
        )
        return 0
    except KeyboardInterrupt:
        # 产物写盘阶段被中断：保留已写半成品，补写 interrupted 半终态后重抛。
        logger.warning("回合产物写盘收到 KeyboardInterrupt（interrupted, stage=%s）", stage)
        try:
            _write_interrupted_completion(
                task=task,
                attempt_dir=attempt_dir,
                started_utc=started_utc,
                started_perf=started_perf,
                extra_metadata=extra_metadata,
            )
        except Exception:
            logger.exception("写 interrupted completion 失败，继续重抛中断")
        raise
    except Exception as exc:
        logger.exception(
            "回合产物序列化/落盘/校验失败（artifact_integrity_error, stage=%s）",
            stage,
        )
        try:
            _write_error_completion(
                task=task,
                attempt_dir=attempt_dir,
                started_utc=started_utc,
                started_perf=started_perf,
                exc=exc,
                extra_metadata=extra_metadata,
                error_kind="artifact_integrity_error",
                stage=stage,
            )
        except Exception:
            logger.exception("写 error completion 失败")
        return 1


if __name__ == "__main__":
    sys.exit(main())
