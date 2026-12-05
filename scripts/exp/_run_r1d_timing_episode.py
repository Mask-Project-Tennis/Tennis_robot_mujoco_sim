"""R1D timing 对照实验的单回合 worker（R1-fix v2：身份绑定 + 资源时钟）。

本模块是 ``scripts.exp.run_r1d_timing_comparison`` 协调器派生的子进程入口，
负责在一个独立进程内执行**单个** pilot 回合，并写出 ``completion.json``。
第 1 轮审查的阻塞项（R1-01/R1-06/R1-07）在本版中修复：

* R1-01 身份绑定：case 文档只经 ``r1d_timing_contract.validate_case_document``
  校验；执行参数只取自 ``scientific_condition``（``execution_config_inputs``）；
  回合前依次执行工具闭包/科学闭包/场景与四输入字节核对、完整 resolved 配置
  核对、协议文件 sha256 核对；任一失败映射为输入不匹配事实（exit 2），且
  不会创建 ``v12_episode`` 产物。本模块不再重复实现 schema/字段一致性校验。
* R1-06 线程环境：不再调用 ``scripts.exp.episode_process.episode_environment``，
  worker 进程按父环境原样运行；只在 completion.metadata.thread_env 记录继承值。
* R1-07 资源时钟：记录 case 加载/准备完成/回合入口/回合出口/产物落盘/完成记录
  六个单调时钟边界；软截止预算在“进程启动”“import runner 之后”“调用 runner
  之前”三次折算（导入耗时不再被重新赠送）；软超时或迟到结果仍尝试写产物并保留
  evaluation/served/backend/input_sha256 等全部既有事实，不再静默丢弃。

运行方式（由协调器以子进程启动，cwd=仓库根、PYTHONPATH=仓库根）::

    python scripts/exp/_run_r1d_timing_episode.py \\
        --case <case.json> --output-dir <attempt dir> --deadline-monotonic <t>

退出码：completion 已写（completed/timeout）=0；输入/身份/协议不匹配=2；
其余工程错误=1；已有 completion 时拒绝覆盖（``SystemExit``）。
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import platform
import re
import socket
import time
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from scripts.exp import r1d_timing_contract as contract

if TYPE_CHECKING:
    from src.ilqt.plan_timing import TimingExperimentSpec
    from src.sim.configuration.types import ResolvedV12Config
    from src.sim.episode.evaluation_protocol import EvaluationProtocol

_LOGGER = logging.getLogger(__name__)

# 仓库根：本文件位于 <repo>/scripts/exp/_run_r1d_timing_episode.py。
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# completion 协议标签统一由 contract 单一提供。
COMPLETION_SCHEMA = contract.COMPLETION_SCHEMA
CASE_SCHEMA = contract.CASE_SCHEMA
COMPLETION_NAME = "completion.json"
V12_EPISODE_DIR_NAME = "v12_episode"

# 软截止预算通过该环境变量传给执行层（src/sim/episode/execution.py）。
_SOFT_DEADLINE_ENV = "R1D_SOFT_DEADLINE_S"

# 终态集合与“输入类失败”集合（后者对应退出码 2）。
_TERMINAL_STATUSES = frozenset({"completed", "timeout", "error", "interrupted"})
_INPUT_FAILURE_REASONS = frozenset({"input_mismatch", "protocol_mismatch"})

# 通过的产物三元组（role, output_dir 内的相对路径）。
_ARTIFACT_SPECS: tuple[tuple[str, str], ...] = (
    ("payload", "v12_episode/v12_episode.json"),
    ("trajectory", "v12_episode/v12_episode.npz"),
    ("snapshot", "v12_episode/snapshot/manifest.json"),
)

# resolve_v12_config 的显式选项白名单：只让科学条件携带的输入生效。
_RESOLVE_EXPLICIT_OPTIONS: tuple[str, ...] = (
    "robot_config",
    "runtime_config",
    "racket_config",
    "task_overrides",
    "position_mode",
    "seed",
    "output",
    "serve_box",
    "ball_speed",
)

# attempt 目录命名约定：<run>/attempt-<n>/。
_ATTEMPT_PATTERN = re.compile(r"attempt-(\d+)")

# completion.clocks 的单调时钟边界名（均带 _monotonic 后缀）。
_CLOCK_BOUNDARIES: tuple[str, ...] = (
    "case_loaded_monotonic",
    "prepare_done_monotonic",
    "episode_entry_monotonic",
    "episode_exit_monotonic",
    "payload_written_monotonic",
    "finished_monotonic",
)

# v12_episode payload 中允许出现的 timing_report 键（用于取失败事实，不强制）。
_ALLOWED_CONTACT_OUTCOMES = frozenset({"qualified", "not_qualified", "unknown"})


class CaseValidationError(ValueError):
    """worker CLI 输入或 case 文档不合法（对应退出码 2）。"""


class InputMismatchError(ValueError):
    """科学条件与现场环境/解析配置不一致（对应退出码 2）。"""


class ProtocolValidationError(RuntimeError):
    """评价协议缺失、解析失败或 sha256 不匹配（对应退出码 2）。"""


class MissingTimingReportError(RuntimeError):
    """正常完成的 payload 缺少 timing_report（工程错误，对应退出码 1）。"""


# ---------------------------------------------------------------------------
# 软截止工具（公开 API，测试直接调用）
# ---------------------------------------------------------------------------


def remaining_seconds(deadline_monotonic: float, *, now: float | None = None) -> float:
    """返回距软截止的剩余秒数。

    Args:
        deadline_monotonic: 截止时刻（``time.monotonic()`` 口径的绝对秒数）。
        now: 采样时刻；``None`` 表示当前 ``time.monotonic()``。

    Returns:
        剩余秒数（可为负，表示已过期）。
    """

    current = time.monotonic() if now is None else float(now)
    return float(deadline_monotonic) - current


def apply_soft_deadline(
    deadline_monotonic: float,
    environ: MutableMapping[str, str] | None = None,
    *,
    now: float | None = None,
) -> float:
    """把“剩余秒数”写入执行层环境变量，返回本次折算的剩余值。

    执行层读取 ``R1D_SOFT_DEADLINE_S`` 后按 ``time.monotonic() + 剩余值``
    计算软截止；因此每次调用都必须用传入的固定绝对截止重新折算，不能把
    上一次写入值当作新预算。

    Args:
        deadline_monotonic: 截止时刻（单调时钟绝对值）。
        environ: 目标环境映射；``None`` 表示 ``os.environ``。
        now: 采样时刻；``None`` 表示当前 ``time.monotonic()``。

    Returns:
        本次折算的剩余秒数；``<= 0`` 时不写环境变量。
    """

    remaining = remaining_seconds(deadline_monotonic, now=now)
    target = os.environ if environ is None else environ
    if remaining > 0.0:
        target[_SOFT_DEADLINE_ENV] = f"{remaining:.6f}"
    return remaining


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    """返回当前 UTC 时间的 ISO8601 字符串。"""

    return datetime.now(timezone.utc).isoformat()


def _is_finite_number(value: Any) -> bool:
    """判断值是否为有限数值（排除 bool）。"""

    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _coerce_deadline(deadline_monotonic: float | None) -> float | None:
    """校验并规范化截止时刻；``None`` 表示调用方未提供截止。"""

    if deadline_monotonic is None:
        return None
    if not _is_finite_number(deadline_monotonic):
        raise CaseValidationError(
            f"--deadline-monotonic 必须是有限数值，实际为 {deadline_monotonic!r}"
        )
    return float(deadline_monotonic)


def _mapping_or_none(value: Any) -> dict[str, Any] | None:
    """把 Mapping 复制成普通 dict；其他输入返回 ``None``。"""

    if isinstance(value, Mapping):
        return dict(value)
    return None


def _error_payload(exc: BaseException, *, stage: str) -> dict[str, Any]:
    """把异常转成 completion.error 的可序列化记录。"""

    return {"type": type(exc).__name__, "message": str(exc), "stage": stage}


def _parse_attempt_id(output_dir: Path) -> int:
    """从输出目录（或父目录）名解析 ``attempt-<n>`` 编号；缺失记 0。"""

    resolved = Path(output_dir).resolve()
    for candidate in (resolved, resolved.parent):
        match = _ATTEMPT_PATTERN.fullmatch(candidate.name)
        if match is not None:
            return int(match.group(1))
    return 0


def _hostname() -> str:
    """返回主机名；取值失败时退回 ``unknown``。"""

    try:
        return socket.gethostname()
    except OSError:
        return "unknown"


def _numpy_version() -> str | None:
    """返回 numpy 版本；未安装或读取失败时返回 ``None``。"""

    try:
        import numpy
    except Exception:  # noqa: BLE001 - 记录用途，不允许影响主流程
        return None
    return str(numpy.__version__)


def _runtime_metadata() -> dict[str, Any]:
    """采集现场运行时元数据（只用于 completion 记录）。"""

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": _hostname(),
        "pid": os.getpid(),
        "numpy": _numpy_version(),
    }


# ---------------------------------------------------------------------------
# 时钟边界记录
# ---------------------------------------------------------------------------


def _new_clocks(*, started_monotonic: float, deadline: float | None) -> dict[str, Any]:
    """构造 completion.clocks 骨架（边界绝对值和相对耗时均先置 None）。"""

    clocks: dict[str, Any] = {name: None for name in _CLOCK_BOUNDARIES}
    for name in _CLOCK_BOUNDARIES:
        clocks[name.removesuffix("_monotonic") + "_s"] = None
    clocks["started_monotonic"] = float(started_monotonic)
    clocks["deadline_absolute_monotonic"] = deadline
    clocks["soft_budget_s"] = None
    clocks["remaining_initial_s"] = None
    clocks["remaining_after_prepare_s"] = None
    clocks["remaining_before_episode_s"] = None
    clocks["episode_wall_s"] = None
    return clocks


def _stamp_clock(
    completion: dict[str, Any], field: str, *, now: float | None = None
) -> float:
    """记录一个单调时钟边界，并写入相对 started 的耗时。

    Args:
        completion: 正在构造的 completion 记录。
        field: ``_CLOCK_BOUNDARIES`` 中的字段名。
        now: 采样值；``None`` 表示 ``time.monotonic()``。

    Returns:
        本次写入的绝对采样值。
    """

    clocks = completion["clocks"]
    observed = time.monotonic() if now is None else float(now)
    started = float(clocks["started_monotonic"])
    clocks[field] = observed
    clocks[field.removesuffix("_monotonic") + "_s"] = max(0.0, observed - started)
    if field == "episode_exit_monotonic":
        entry = clocks.get("episode_entry_monotonic")
        if entry is not None:
            clocks["episode_wall_s"] = max(0.0, observed - float(entry))
    return observed


def _refresh_resource(completion: dict[str, Any]) -> None:
    """根据当前 deadline/clocks 刷新 completion.resource 事实。"""

    clocks = completion.get("clocks") or {}
    deadline = completion.get("deadline") or {}
    written = clocks.get("payload_written_monotonic")
    absolute = deadline.get("absolute_monotonic")
    payload_after = False
    if absolute is not None and written is not None:
        payload_after = float(written) > float(absolute)
    completion["resource"] = {
        "deadline_exceeded": bool(deadline.get("deadline_exceeded", False)),
        "payload_after_deadline": bool(payload_after),
        "payload_written": written is not None,
    }


def _stamp_finished(
    completion: dict[str, Any], *, exceeded: bool | None = None
) -> None:
    """在完成记录写入前最后一次采样 finished 边界并刷新资源事实。

    Args:
        completion: 正在构造的 completion 记录。
        exceeded: 强制覆盖 ``deadline.deadline_exceeded``；``None`` 表示按
            ``finished_monotonic > deadline_absolute_monotonic`` 计算。
    """

    clocks = completion["clocks"]
    started = float(clocks["started_monotonic"])
    closed = _stamp_clock(completion, "finished_monotonic")
    completion["finished_utc"] = _utc_now()
    completion["wall_time_s"] = max(0.0, closed - started)
    deadline = completion["deadline"]
    deadline["finished_monotonic"] = closed
    if exceeded is None:
        absolute = deadline.get("absolute_monotonic")
        exceeded = absolute is not None and closed > float(absolute)
    deadline["deadline_exceeded"] = bool(exceeded)
    _refresh_resource(completion)


# ---------------------------------------------------------------------------
# completion 构造与最终化
# ---------------------------------------------------------------------------


def _new_completion(
    case: Mapping[str, Any],
    condition: Mapping[str, Any],
    *,
    attempt_id: int,
    started_utc: str,
    started_monotonic: float,
    deadline: float | None,
) -> dict[str, Any]:
    """构造 completion 骨架（所有事实字段先置空，后续逐步填充）。"""

    case_id = f"{condition['mode']}-{condition['delay_profile']}-{condition['policy']}"
    metadata: dict[str, Any] = _runtime_metadata()
    metadata["thread_env"] = {
        "source": "inherited_process_environment",
        "inherited": contract.collect_thread_env(),
    }
    metadata["identity_evidence"] = None
    metadata["contract_version"] = contract.TOOL_VERSION
    return {
        "schema": COMPLETION_SCHEMA,
        "case_id": case_id,
        "case_key": contract.case_key(condition),
        "identity_sha256": contract.condition_identity(condition),
        "attempt_id": int(attempt_id),
        "status": "error",
        "failure_reason": None,
        "run_attempted": False,
        "started_utc": started_utc,
        "finished_utc": started_utc,
        "wall_time_s": 0.0,
        "deadline": {
            "absolute_monotonic": deadline,
            "soft_budget_s": None,
            "finished_monotonic": None,
            "deadline_exceeded": False,
        },
        "clocks": _new_clocks(started_monotonic=started_monotonic, deadline=deadline),
        "resource": {
            "deadline_exceeded": False,
            "payload_after_deadline": False,
            "payload_written": False,
        },
        "evaluation": None,
        "contact_outcome": None,
        "timing_report_present": False,
        "served": None,
        "backend": None,
        "input_sha256": None,
        "artifacts": [],
        "missing_fields": [],
        "error": None,
        "metadata": metadata,
    }


def _finalize_timeout_before_run(completion: dict[str, Any]) -> dict[str, Any]:
    """记录“回合开始前预算耗尽”的 timeout 事实（不创建 v12_episode）。"""

    completion["status"] = "timeout"
    completion["failure_reason"] = "deadline_expired_before_run"
    completion["run_attempted"] = False
    completion["error"] = None
    completion["artifacts"] = []
    _stamp_finished(completion, exceeded=True)
    return completion


def _finalize_interrupted(completion: dict[str, Any]) -> dict[str, Any]:
    """记录 ``KeyboardInterrupt`` 中断事实。"""

    completion["status"] = "interrupted"
    completion["failure_reason"] = "keyboard_interrupt"
    completion["run_attempted"] = False
    completion["error"] = None
    _stamp_finished(completion)
    return completion


def _finalize_error(
    completion: dict[str, Any],
    exc: BaseException,
    *,
    failure_reason: str,
    run_attempted: bool,
    stage: str,
) -> dict[str, Any]:
    """记录工程/输入错误事实并收尾。"""

    completion["status"] = "error"
    completion["failure_reason"] = failure_reason
    completion["run_attempted"] = bool(run_attempted)
    completion["error"] = _error_payload(exc, stage=stage)
    _stamp_finished(completion)
    return completion


# ---------------------------------------------------------------------------
# 科学条件驱动的准备（输入、配置、协议、timing）
# ---------------------------------------------------------------------------


def load_case(path: Path) -> dict[str, Any]:
    """读取 case JSON 文档。

    Args:
        path: case 文件路径。

    Returns:
        解析后的 JSON 映射。

    Raises:
        CaseValidationError: 文件缺失、不可读或不是 JSON 对象。
    """

    case_path = Path(path)
    try:
        payload = contract.read_json(case_path, label="case")
    except contract.ContractError as exc:
        raise CaseValidationError(f"读取 case 失败：{exc}") from exc
    except OSError as exc:
        raise CaseValidationError(f"读取 case 失败：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise CaseValidationError("case 文档顶层必须是 JSON 对象")
    return dict(payload)


def validate_case(case: Mapping[str, Any]) -> Mapping[str, Any]:
    """按 v2 合同校验 case 文档并返回 ``scientific_condition``。

    Args:
        case: ``load_case`` 读出的 case 文档。

    Returns:
        通过严格校验的科学条件映射。

    Raises:
        CaseValidationError: case v2 文档不合法。
    """

    try:
        return contract.validate_case_document(case)
    except contract.ContractError as exc:
        raise CaseValidationError(f"case 文档校验失败：{exc}") from exc


def _timing_from_condition(condition: Mapping[str, Any]) -> TimingExperimentSpec:
    """从科学条件构造 ``TimingExperimentSpec`` 并校验策略一致。

    Raises:
        InputMismatchError: timing 字段无法构造/校验 spec，或 policy 不一致。
    """

    from src.ilqt.plan_timing import TimingExperimentSpec

    timing = condition["timing"]
    try:
        cycle = tuple(float(value) for value in timing["replan_delay_cycle_s"])
        spec = TimingExperimentSpec(
            prepare_wait_s=timing["prepare_wait_s"],
            first_response_delay_s=timing["first_response_delay_s"],
            replan_delay_cycle_s=cycle,
            exhaustion_policy=timing["exhaustion_policy"],
        )
    except (TypeError, ValueError) as exc:
        raise InputMismatchError(f"科学条件 timing 无法构造 TimingExperimentSpec：{exc}") from exc
    if spec.exhaustion_policy != condition["policy"]:
        raise InputMismatchError(
            "科学条件 timing 的 exhaustion_policy 与 case policy 不一致"
        )
    return spec


def build_timing(case: Mapping[str, Any]) -> TimingExperimentSpec:
    """公开入口：校验 case 并返回 timing spec。"""

    condition = validate_case(case)
    return _timing_from_condition(condition)


def _resolve_config(
    condition: Mapping[str, Any],
    *,
    project_root: Path,
    output_dir: Path,
) -> ResolvedV12Config:
    """仅用科学条件构造解析参数并调用 ``resolve_v12_config``。

    Raises:
        InputMismatchError: 解析参数与条件不一致或解析返回非法配置。
    """

    from src.sim.configuration import resolve_v12_config

    try:
        inputs = contract.execution_config_inputs(condition, project_root=project_root)
    except contract.ContractError as exc:
        raise InputMismatchError(f"无法从科学条件派生执行输入：{exc}") from exc
    expected_keys = {
        "robot_config",
        "runtime_config",
        "racket_config",
        "mode_overrides",
        "position_mode",
        "serve_box",
        "ball_speed",
        "seed",
    }
    missing = sorted(expected_keys - set(inputs))
    if missing:
        raise InputMismatchError(f"execution_config_inputs 缺少键：{missing}")
    if bool(inputs["position_mode"]) != (condition["mode"] == "position"):
        raise InputMismatchError(
            "科学条件的 config_inputs.position_mode 与 mode 不一致："
            f"position_mode={inputs['position_mode']!r} mode={condition['mode']!r}"
        )
    namespace = argparse.Namespace(
        robot_config=inputs["robot_config"],
        runtime_config=inputs["runtime_config"],
        racket_config=inputs["racket_config"],
        task_overrides=dict(inputs["mode_overrides"]),
        position_mode=bool(inputs["position_mode"]),
        seed=int(inputs["seed"]),
        output=str(output_dir),
        serve_box=bool(inputs["serve_box"]),
        ball_speed=float(inputs["ball_speed"]),
    )
    config = resolve_v12_config(namespace, list(_RESOLVE_EXPLICIT_OPTIONS))
    if config is None:
        raise InputMismatchError("resolve_v12_config 返回空配置")
    return config


def resolve_config(
    case: Mapping[str, Any],
    *,
    project_root: Path | None = None,
    output_dir: Path | None = None,
) -> ResolvedV12Config:
    """公开入口：校验 case 后解析完整 V12 配置。"""

    condition = validate_case(case)
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    output = Path(output_dir) if output_dir is not None else root / "results" / "_r1d_timing_worker"
    return _resolve_config(condition, project_root=root, output_dir=output)


def _protocol_from_condition(
    condition: Mapping[str, Any], *, project_root: Path
) -> EvaluationProtocol:
    """从科学条件记录的位置加载评价协议并核对 sha256。

    Raises:
        ProtocolValidationError: 协议文件缺失/解析失败/哈希不匹配。
    """

    from src.sim.episode.evaluation_protocol import parse_protocol_strict

    protocol_meta = condition["protocol"]
    try:
        path = contract.repo_path(protocol_meta["source_path"], project_root)
    except contract.ContractError as exc:
        raise ProtocolValidationError(f"评价协议路径不合法：{exc}") from exc
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ProtocolValidationError(f"读取评价协议失败：{exc}") from exc
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ProtocolValidationError(f"评价协议 YAML 解析失败：{exc}") from exc
    if not isinstance(raw, Mapping):
        raise ProtocolValidationError("评价协议文件顶层必须是映射")
    section = raw.get(protocol_meta["key"])
    if section is None:
        raise ProtocolValidationError(
            f"评价协议文件缺少键 {protocol_meta['key']!r}"
        )
    try:
        protocol = parse_protocol_strict(section)
    except (TypeError, ValueError) as exc:
        raise ProtocolValidationError(f"评价协议校验失败：{exc}") from exc
    expected = protocol_meta["sha256"]
    if protocol.hash != expected:
        raise ProtocolValidationError(
            f"评价协议 sha256 不匹配：期望 {expected}，实际 {protocol.hash}"
        )
    return protocol


def load_protocol(
    case: Mapping[str, Any], *, project_root: Path | None = None
) -> EvaluationProtocol:
    """公开入口：校验 case 后加载评价协议。"""

    condition = validate_case(case)
    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    return _protocol_from_condition(condition, project_root=root)


# ---------------------------------------------------------------------------
# 产物登记与默认 runner/writer
# ---------------------------------------------------------------------------


def _artifact_entry(
    path: Path,
    *,
    output_dir: Path,
    project_root: Path,
    role: str,
) -> dict[str, Any]:
    """登记单个产物；产物不在 project_root 内时降级到 output_dir 维度。"""

    entry_path = Path(path)
    root = Path(project_root).resolve()
    try:
        return contract.artifact_entry(entry_path, project_root=root, role=role)
    except ValueError:
        fallback = _artifact_root(entry_path, output_dir=output_dir, project_root=root)
        return contract.artifact_entry(entry_path, project_root=fallback, role=role)


def _artifact_root(path: Path, *, output_dir: Path, project_root: Path) -> Path:
    """为仓库外产物选择一个可计算相对路径的根目录。"""

    resolved_path = Path(path).resolve()
    for candidate in (Path(output_dir).resolve(), project_root):
        try:
            resolved_path.relative_to(candidate)
        except ValueError:
            continue
        return candidate
    parent = resolved_path.parent
    _LOGGER.warning("产物 %s 不在仓库根或输出目录内，使用父目录作为登记根", resolved_path)
    return parent


def _collect_artifacts(
    output_dir: Path, *, project_root: Path
) -> list[dict[str, Any]]:
    """按三元组登记产物；任一缺失抛 ``ContractError``。"""

    entries: list[dict[str, Any]] = []
    for role, relative in _ARTIFACT_SPECS:
        path = Path(output_dir) / relative
        if not path.is_file():
            raise contract.ContractError(f"缺少产物文件：{path}")
        entries.append(
            _artifact_entry(
                path, output_dir=Path(output_dir), project_root=project_root, role=role
            )
        )
    return entries


def _best_effort_artifacts(
    output_dir: Path, *, project_root: Path
) -> list[dict[str, Any]]:
    """尽力登记已存在的产物（用于产物缺失的错误路径）。"""

    entries: list[dict[str, Any]] = []
    for role, relative in _ARTIFACT_SPECS:
        path = Path(output_dir) / relative
        if not path.is_file():
            continue
        try:
            entries.append(
                _artifact_entry(
                    path,
                    output_dir=Path(output_dir),
                    project_root=project_root,
                    role=role,
                )
            )
        except (ValueError, contract.ContractError) as exc:
            _LOGGER.warning("产物 %s 无法登记：%s", path, exc)
    return entries


def _default_episode_runner() -> Callable[..., Any]:
    """惰性导入真实回合 runner（会加载 MuJoCo，必须在时钟折算后导入）。"""

    from src.sim.v12_episode import run_v12_episode

    return run_v12_episode


def _default_artifact_writer() -> Callable[..., Mapping[str, Any]]:
    """惰性导入真实产物 writer。"""

    from src.sim.artifacts.snapshot import write_episode_artifacts_with_projection

    return write_episode_artifacts_with_projection


# ---------------------------------------------------------------------------
# 回合结果事实提取
# ---------------------------------------------------------------------------


def _result_metrics(result: Any) -> dict[str, Any]:
    """读取 runner 结果的 metrics 映射（缺失时返回空字典）。"""

    metrics = getattr(result, "metrics", None)
    return dict(metrics) if isinstance(metrics, Mapping) else {}


def _result_timing_report(result: Any) -> dict[str, Any] | None:
    """读取 result.timing_report（缺失/非映射时返回 None）。"""

    return _mapping_or_none(getattr(result, "timing_report", None))


def _first_bool(*values: Any) -> bool | None:
    """返回第一个 bool 值。"""

    for value in values:
        if isinstance(value, bool):
            return value
    return None


def _first_str(*values: Any) -> str | None:
    """返回第一个 str 值。"""

    for value in values:
        if isinstance(value, str):
            return value
    return None


def _extract_facts(
    result: Any, payload: Mapping[str, Any] | None
) -> dict[str, Any]:
    """从 payload/result 聚合 evaluation、served、backend 等既有事实。"""

    payload_report = None
    if payload is not None:
        payload_report = _mapping_or_none(payload.get("timing_report"))
    result_report = _result_timing_report(result)
    if payload is not None:
        report = payload_report
    else:
        report = result_report
    fallback_report = result_report if payload is not None else None

    report_evaluation = None
    report_contact = None
    report_served = None
    for candidate in (report, fallback_report):
        if candidate is None:
            continue
        if report_evaluation is None:
            report_evaluation = _mapping_or_none(candidate.get("evaluation"))
        if report_contact is None:
            report_contact = _first_str(candidate.get("contact_outcome"))
        if report_served is None:
            report_served = _first_bool(candidate.get("served"))

    evaluation = report_evaluation
    if evaluation is None:
        evaluation = _mapping_or_none(getattr(result, "evaluation", None))

    payload_contact = None
    payload_served = None
    payload_backend = None
    payload_input_sha256 = None
    if payload is not None:
        payload_contact = _first_str(payload.get("contact_outcome"))
        payload_served = _first_bool(payload.get("served"))
        payload_backend = _mapping_or_none(payload.get("backend"))
        payload_input_sha256 = _mapping_or_none(payload.get("input_sha256"))

    contact_outcome = _first_str(report_contact, payload_contact)
    served = _first_bool(report_served, payload_served)
    if contact_outcome is not None and contact_outcome not in _ALLOWED_CONTACT_OUTCOMES:
        _LOGGER.warning("contact_outcome 取值异常：%r", contact_outcome)

    return {
        "timing_report_present": report is not None,
        "evaluation": evaluation,
        "contact_outcome": contact_outcome,
        "served": served,
        "backend": payload_backend,
        "input_sha256": payload_input_sha256,
    }


# ---------------------------------------------------------------------------
# 单回合执行
# ---------------------------------------------------------------------------


def run_case(
    case: Mapping[str, Any],
    *,
    output_dir: Path,
    deadline_monotonic: float | None = None,
    episode_runner: Callable[..., Any] | None = None,
    artifact_writer: Callable[..., Mapping[str, Any]] | None = None,
    project_root: Path | None = None,
    started_utc: str | None = None,
    started_monotonic: float | None = None,
    case_loaded_monotonic: float | None = None,
) -> dict[str, Any]:
    """执行单个 pilot 回合并返回 completion 记录（不写 completion 文件）。

    流程：校验 case → 折算软截止（①）→ 工具/科学闭包与输入字节核对 →
    解析配置并核对完整 resolved 配置 → 加载并核对评价协议 → 构造 timing →
    导入 runner/writer → 折算软截止（②）→ 记录回合入口 → 折算软截止（③）→
    调用 runner → 尝试写产物 → 聚合事实 → 收尾（completed/timeout/error）。

    Args:
        case: case v2 文档映射。
        output_dir: attempt 输出目录；``v12_episode/`` 与之同级。
        deadline_monotonic: 软截止绝对时刻；``None`` 表示不注入软预算
            （测试注入 fake runner 时使用）。
        episode_runner: 注入的 runner；``None`` 时惰性导入真实实现。
        artifact_writer: 注入的 writer；``None`` 时惰性导入真实实现。
        project_root: 仓库根；``None`` 时使用模块常量。
        started_utc: 调用方已采样的开始时间（ISO8601）。
        started_monotonic: 调用方已采样的开始单调时钟。
        case_loaded_monotonic: 调用方已采样的 case 加载完成单调时钟。

    Returns:
        completion 记录（status 为 completed/timeout/error）。
    """

    root = Path(project_root).resolve() if project_root is not None else PROJECT_ROOT
    output = Path(output_dir)
    condition = validate_case(case)
    started = time.monotonic() if started_monotonic is None else float(started_monotonic)
    started_value = started_utc if started_utc is not None else _utc_now()
    deadline = _coerce_deadline(deadline_monotonic)
    completion = _new_completion(
        case,
        condition,
        attempt_id=_parse_attempt_id(output),
        started_utc=started_value,
        started_monotonic=started,
        deadline=deadline,
    )
    _stamp_clock(completion, "case_loaded_monotonic", now=case_loaded_monotonic)

    # ① 进程启动后的第一次折算：过期则直接记录 timeout（不创建 v12_episode）。
    if deadline is not None:
        remaining = apply_soft_deadline(deadline)
        clocks = completion["clocks"]
        clocks["remaining_initial_s"] = remaining
        clocks["soft_budget_s"] = remaining
        completion["deadline"]["soft_budget_s"] = remaining
        _LOGGER.info("软截止剩余 %.3f s（启动折算）", remaining)
        if remaining <= 0.0:
            return _finalize_timeout_before_run(completion)

    # 回合前门禁 1：工具/科学闭包 + 场景/四输入字节。
    try:
        identity_evidence = contract.verify_execution_identity(
            condition, project_root=root
        )
    except contract.ContractError as exc:
        return _finalize_error(
            completion,
            exc,
            failure_reason="input_mismatch",
            run_attempted=False,
            stage="identity",
        )
    except (OSError, ValueError) as exc:
        return _finalize_error(
            completion,
            exc,
            failure_reason="input_mismatch",
            run_attempted=False,
            stage="identity",
        )
    completion["metadata"]["identity_evidence"] = identity_evidence

    # 回合前门禁 2：解析完整配置并逐字节核对 resolved 配置。
    try:
        config = _resolve_config(condition, project_root=root, output_dir=output)
        from src.sim.artifacts.config_codec import config_to_dict

        resolved_mapping = config_to_dict(config)
        contract.verify_resolved_config(condition, resolved_mapping, project_root=root)
    except (contract.ContractError, InputMismatchError, yaml.YAMLError) as exc:
        return _finalize_error(
            completion,
            exc,
            failure_reason="input_mismatch",
            run_attempted=False,
            stage="resolved_config",
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return _finalize_error(
            completion,
            exc,
            failure_reason="input_mismatch",
            run_attempted=False,
            stage="resolved_config",
        )

    # 回合前门禁 3：评价协议只按科学条件记录的位置加载并核对哈希。
    try:
        protocol = _protocol_from_condition(condition, project_root=root)
    except ProtocolValidationError as exc:
        return _finalize_error(
            completion,
            exc,
            failure_reason="protocol_mismatch",
            run_attempted=False,
            stage="protocol",
        )
    except (OSError, ValueError) as exc:
        return _finalize_error(
            completion,
            exc,
            failure_reason="protocol_mismatch",
            run_attempted=False,
            stage="protocol",
        )

    # 回合前门禁 4：timing spec 构造与策略一致性。
    try:
        timing = _timing_from_condition(condition)
    except InputMismatchError as exc:
        return _finalize_error(
            completion,
            exc,
            failure_reason="input_mismatch",
            run_attempted=False,
            stage="timing",
        )

    _stamp_clock(completion, "prepare_done_monotonic")

    # 惰性导入 runner/writer（会加载 MuJoCo）；导入耗时不归还预算。
    try:
        runner = episode_runner if episode_runner is not None else _default_episode_runner()
        writer = artifact_writer if artifact_writer is not None else _default_artifact_writer()
    except Exception as exc:  # noqa: BLE001 - 导入失败属工程错误，记录后返回
        return _finalize_error(
            completion,
            exc,
            failure_reason="worker_exception",
            run_attempted=False,
            stage="import_runner",
        )

    # ② 导入 runner 之后的折算：导入耗时不能重新赠送。
    if deadline is not None:
        remaining = apply_soft_deadline(deadline)
        clocks = completion["clocks"]
        clocks["remaining_after_prepare_s"] = remaining
        _LOGGER.info("软截止剩余 %.3f s（导入后折算）", remaining)
        if remaining <= 0.0:
            return _finalize_timeout_before_run(completion)

    _stamp_clock(completion, "episode_entry_monotonic")

    # ③ 调用 runner 前的最后折算（便宜，允许）。
    if deadline is not None:
        remaining = apply_soft_deadline(deadline)
        completion["clocks"]["remaining_before_episode_s"] = remaining

    try:
        result = runner(config, evaluation_protocol=protocol, timing=timing)
    except Exception as exc:  # noqa: BLE001 - runner 异常属工程错误（exit 1）
        _stamp_clock(completion, "episode_exit_monotonic")
        return _finalize_error(
            completion,
            exc,
            failure_reason="worker_exception",
            run_attempted=True,
            stage="runner",
        )
    _stamp_clock(completion, "episode_exit_monotonic")
    if result is None:
        return _finalize_error(
            completion,
            TypeError("runner 返回 None"),
            failure_reason="worker_exception",
            run_attempted=True,
            stage="runner",
        )

    metrics = _result_metrics(result)
    timeout_fact = bool(metrics.get("timed_out", False))
    exit_clock = completion["clocks"].get("episode_exit_monotonic")
    after_deadline = (
        deadline is not None
        and exit_clock is not None
        and float(exit_clock) > deadline
    )
    is_timeout = timeout_fact or after_deadline
    completion["run_attempted"] = True

    # 软超时/迟到结果同样尝试写产物，尽量保留完整事实。
    payload: dict[str, Any] | None = None
    writer_error: BaseException | None = None
    artifact_error: BaseException | None = None
    episode_dir = output / V12_EPISODE_DIR_NAME
    try:
        written = writer(result, episode_dir)
        if not isinstance(written, Mapping):
            raise TypeError(
                "artifact_writer 必须返回 payload 映射，实际为 "
                f"{type(written).__name__}"
            )
        payload = dict(written)
        _stamp_clock(completion, "payload_written_monotonic")
    except Exception as exc:  # noqa: BLE001 - 写盘失败要记录事实而不是丢弃
        writer_error = exc
        _LOGGER.error("写 v12_episode 产物失败：%s", exc)

    if payload is not None:
        # 产物路径登记语义：始终相对 attempt 输出目录（与既有 pilot 数据一致），
        # 协调器/提取器按 attempt 目录 + 规范相对路径绑定角色，避免仓库绝对前缀漂移。
        artifact_root = output.resolve()
        try:
            completion["artifacts"] = _collect_artifacts(
                output, project_root=artifact_root
            )
        except (contract.ContractError, ValueError) as exc:
            artifact_error = exc
            completion["artifacts"] = _best_effort_artifacts(
                output, project_root=artifact_root
            )
            completion["missing_fields"] = [
                f"artifact.{role}" for role, _ in _ARTIFACT_SPECS
            ]
            _LOGGER.error("产物登记失败：%s", exc)

    facts = _extract_facts(result, payload)
    completion.update(facts)

    if is_timeout:
        completion["status"] = "timeout"
        completion["failure_reason"] = "soft_deadline_exceeded"
        if writer_error is not None:
            completion["error"] = _error_payload(writer_error, stage="artifact_write")
        elif artifact_error is not None:
            completion["error"] = _error_payload(artifact_error, stage="artifact_write")
        else:
            completion["error"] = None
        _stamp_finished(completion, exceeded=True)
        return completion

    # 非软超时的正常完成路径：事实不完整则记为工程错误（exit 1）。
    if payload is None:
        completion["status"] = "error"
        completion["failure_reason"] = "payload_write_failed"
        completion["error"] = _error_payload(
            writer_error if writer_error is not None else RuntimeError("未写出 payload"),
            stage="artifact_write",
        )
        _stamp_finished(completion)
        return completion
    if artifact_error is not None:
        completion["status"] = "error"
        completion["failure_reason"] = "missing_artifact"
        completion["error"] = _error_payload(artifact_error, stage="artifact_write")
        _stamp_finished(completion)
        return completion
    if not facts["timing_report_present"]:
        completion["status"] = "error"
        completion["failure_reason"] = "missing_timing_report"
        completion["error"] = _error_payload(
            MissingTimingReportError("payload 缺少 timing_report"),
            stage="payload",
        )
        _stamp_finished(completion)
        return completion

    completion["status"] = "completed"
    completion["failure_reason"] = None
    completion["error"] = None
    _stamp_finished(completion)
    return completion


# ---------------------------------------------------------------------------
# completion 写入与进程入口
# ---------------------------------------------------------------------------


def write_completion(output_dir: Path, completion: Mapping[str, Any]) -> Path:
    """把 completion 原子写入 ``<output_dir>/completion.json``。"""

    target = Path(output_dir) / COMPLETION_NAME
    contract.write_json(target, completion)
    return target


def _restamp_before_write(completion: dict[str, Any]) -> None:
    """写盘前最后采样 finished 时钟；timeout 事实强制 deadline_exceeded。"""

    forced = True if completion.get("status") == "timeout" else None
    _stamp_finished(completion, exceeded=forced)


def _completion_exit_code(completion: Mapping[str, Any]) -> int:
    """把 completion 终态映射为进程退出码。"""

    status = completion.get("status")
    if status in ("completed", "timeout"):
        return 0
    if status == "error" and completion.get("failure_reason") in _INPUT_FAILURE_REASONS:
        return 2
    return 1


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """解析 worker 命令行参数（仅三个必需项）。"""

    parser = argparse.ArgumentParser(
        prog="python -m scripts.exp._run_r1d_timing_episode",
        description="执行单个 R1D timing 对照 pilot 回合并写出 completion.json",
    )
    parser.add_argument("--case", type=Path, required=True, help="case JSON 路径")
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="attempt 输出目录"
    )
    parser.add_argument(
        "--deadline-monotonic",
        type=float,
        required=True,
        help="软截止绝对时刻（time.monotonic() 口径）",
    )
    return parser.parse_args(argv)


def _configure_logging() -> None:
    """配置 worker 日志（stderr）。"""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def _fallback_completion(
    case: Mapping[str, Any],
    condition: Mapping[str, Any],
    *,
    output_dir: Path,
    started_utc: str,
    started_monotonic: float,
    deadline: float | None,
) -> dict[str, Any]:
    """为进程级异常兜底构造 completion 骨架。"""

    return _new_completion(
        case,
        condition,
        attempt_id=_parse_attempt_id(output_dir),
        started_utc=started_utc,
        started_monotonic=started_monotonic,
        deadline=deadline,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """worker 进程入口：校验 CLI/case → 执行单回合 → 写 completion → 退出码。"""

    args = _parse_args(argv)
    _configure_logging()
    output_dir = Path(args.output_dir)
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _LOGGER.error("创建输出目录失败：%s", exc)
        return 1

    try:
        deadline = _coerce_deadline(float(args.deadline_monotonic))
        case = load_case(Path(args.case))
        condition = validate_case(case)
    except CaseValidationError as exc:
        _LOGGER.error("case/CLI 输入校验失败：%s", exc)
        return 2

    case_loaded_monotonic = time.monotonic()
    completion_path = output_dir / COMPLETION_NAME
    if completion_path.exists():
        raise SystemExit(f"completion 已存在，拒绝覆盖：{completion_path}")

    started_utc = _utc_now()
    started_monotonic = time.monotonic()
    try:
        completion = run_case(
            case,
            output_dir=output_dir,
            deadline_monotonic=deadline,
            started_utc=started_utc,
            started_monotonic=started_monotonic,
            case_loaded_monotonic=case_loaded_monotonic,
        )
    except KeyboardInterrupt:
        _LOGGER.error("worker 被中断（KeyboardInterrupt）")
        completion = _fallback_completion(
            case,
            condition,
            output_dir=output_dir,
            started_utc=started_utc,
            started_monotonic=started_monotonic,
            deadline=deadline,
        )
        _finalize_interrupted(completion)
        try:
            write_completion(output_dir, completion)
        except (OSError, ValueError) as exc:
            _LOGGER.error("写中断 completion 失败：%s", exc)
        raise
    except BaseException as exc:
        _LOGGER.exception("worker 未处理异常")
        completion = _fallback_completion(
            case,
            condition,
            output_dir=output_dir,
            started_utc=started_utc,
            started_monotonic=started_monotonic,
            deadline=deadline,
        )
        _finalize_error(
            completion,
            exc,
            failure_reason="worker_exception",
            run_attempted=False,
            stage="worker",
        )
        try:
            write_completion(output_dir, completion)
        except (OSError, ValueError) as write_exc:
            _LOGGER.error("写异常 completion 失败：%s", write_exc)
        return 1

    _restamp_before_write(completion)
    try:
        write_completion(output_dir, completion)
    except (OSError, ValueError) as exc:
        _LOGGER.error("写 completion 失败：%s", exc)
        return 1
    _LOGGER.info(
        "完成：status=%s failure_reason=%s wall_time_s=%.3f",
        completion.get("status"),
        completion.get("failure_reason"),
        completion.get("wall_time_s"),
    )
    return _completion_exit_code(completion)


if __name__ == "__main__":
    raise SystemExit(main())
