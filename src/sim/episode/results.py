"""V12 回合的结果构造阶段（指标汇总 → R1D artifact → 轨迹落盘 → 结果）。

本模块承担原 ``run_v12_episode`` 后半段（约 11–15 步）以及全部「纯函数」
形态的配置/产物辅助：

* ``_unreachable_result``：球不可达早退结果（与正常路径字段口径一致）；
* ``build_result``：把 ``SimComponent`` 的 history/接触事实、MPC 运行指标
  汇总成 :class:`V12EpisodeResult`，并按需写 ``dump_trajectory``；
* ``build_unreachable_result``：早退编排入口（显式接收准备阶段快照）；
* ``build_early_stop_result``：prepare 返回边界已到期/取消的共享早退入口
  （R3-05，写入终态事实但不伪造轨迹/计数）；
* ``_explicit_runtime_options`` / ``_runtime_option_overrides`` /
  ``_apply_limits_overrides`` / ``_real_config_snapshot``：旧调用形态兼容
  适配器（被测直接调用，必须保持签名与语义）；
* ``_resolve_failure_reason`` / ``_serialize_hit_window`` /
  ``_r1d_artifact_metadata`` / ``_model_dependency_manifest``：结果字段
  的纯函数派生。

约定：本模块不推进仿真、不修改 ``SimComponent`` 的 history；唯一副作用是
``build_result`` 在 ``dump_trajectory`` 非空时调用 recorder.save（与原实现
一致）。所有返回数组均为副本。
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Mapping
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from src.ilqt.components.sim_component import DEFAULT_PROXIMITY_MARGIN
from src.ilqt.tube_types import HitWindow
from src.robot.constants import INIT_Q_LEFT
from src.robot.court_geometry import court_profile_metadata
from src.sim.configuration.types import ResolvedV12Config
from src.sim.episode.objective_wiring import (
    objective_inputs_to_artifact_snapshots,
)
from src.sim.episode.post_hit import _POST_HIT_ALLOWED_STOP_REASONS
from src.sim.episode.preparation import (
    EpisodePreparation,
    _set_rm65_left_arm,
)
from src.sim.episode.types import V12EpisodeResult
from src.sim.episode_runtime import (
    UnsetType,
    apply_runtime_overrides,
    real_config_snapshot,
    resolve_runtime_overrides,
)
from src.sim.hit_detection import classify_hit_result
from src.sim.v12_robot_adapter import V12RobotBundle

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查使用，避免运行期循环导入
    from src.sim.episode.assembly import EpisodeAssembly
    from src.sim.episode.assessment.records import EvaluationEvidence


# ---------------------------------------------------------------------------
# 执行状态常量（S11/C-002：规范化停止原因单源，产物与状态字典共用）
# ---------------------------------------------------------------------------

TIMED_OUT_STOP_REASON = "wall_timeout"
CANCELLED_STOP_REASON = "cancelled"
PLANNER_ERROR_STOP_REASON = "planner_error"
EPISODE_ERROR_STOP_REASON = "episode_error"

# 这些 failure_reason 只是“未达成目标/未进入执行”的解释，不构成执行失败：
# ball_unreachable=规划判定不可达（未进入主段），ball_state_unavailable=球状态
# 在安全步内不可获得。其余非空 failure_reason（x_wall_violation、safety_filter_stop、
# planner_error 等）都是终止事实，归一 status 时必须保留为失败（R1-04）。
_NONFAILURE_REASON_VALUES = frozenset({"ball_unreachable", "ball_state_unavailable"})

# 超时/取消/运行期异常有独立语义，不能落入 legacy 的 ball_state_unavailable 误判。
_NON_BALL_STATE_STOP_REASONS = frozenset(
    {
        "timeout",
        TIMED_OUT_STOP_REASON,
        "cancelled",
        CANCELLED_STOP_REASON,
        "planner_error",
        PLANNER_ERROR_STOP_REASON,
        "episode_error",
        EPISODE_ERROR_STOP_REASON,
    }
)

# R3-05：prepare 返回边界已到期/取消时的终态事实映射。键是内部终态原因
# （"timed_out"/"cancelled"），failure_reason 沿用结果层既有口径
# （wall_timeout/cancelled，与 runner 超时/取消同源）；legacy stop_reason 与
# post_hit_skipped_reason 沿用 timeout/cancelled（与正常超时/取消路径一致）。
_EARLY_STOP_CAUSES = frozenset({"timed_out", "cancelled"})
_EARLY_STOP_FAILURE_REASONS = {
    "timed_out": TIMED_OUT_STOP_REASON,
    "cancelled": CANCELLED_STOP_REASON,
}
_EARLY_STOP_LEGACY_STOP_REASONS = {
    "timed_out": "timeout",
    "cancelled": "cancelled",
}


# ---------------------------------------------------------------------------
# 内部工具
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    """返回文件 SHA256 十六进制摘要。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scene_to_jsonable(scene: object) -> dict[str, Any]:
    """把 ``SceneParameters`` 逐字段转成普通 JSON 可序列化容器。

    不能直接用 ``dataclasses.asdict``：``fixed_joint_poses`` 是
    ``MappingProxyType``（只读视图），asdict 深拷贝时会抛
    ``TypeError: cannot pickle 'mappingproxy' object``（T4 报告 R1）。
    本函数在 asdict 之前先把映射转普通 dict（其余字段数值/元组/列表）。
    """
    result: dict[str, Any] = {}
    for item in fields(scene):  # type: ignore[arg-type]
        value = getattr(scene, item.name)
        if isinstance(value, dict) or hasattr(value, "items"):
            result[item.name] = {str(k): float(v) for k, v in dict(value).items()}
        elif isinstance(value, np.ndarray):
            result[item.name] = [float(x) for x in value.reshape(-1)]
        elif isinstance(value, (list, tuple)):
            result[item.name] = [
                float(x) if isinstance(x, (int, float, np.floating)) else x
                for x in value
            ]
        elif isinstance(value, (int, float, np.floating)):
            result[item.name] = float(value)
        else:
            result[item.name] = value
    return result


def _serialize_hit_window(window: HitWindow | None) -> dict[str, Any] | None:
    """把 ``HitWindow`` 序列化为普通容器（绘图/产物用）。"""
    if window is None:
        return None
    return {
        "best_k": int(window.best_k),
        "k_candidates": [int(k) for k in window.k_candidates],
        "p_ball_candidates": np.asarray(window.p_ball_candidates).tolist(),
        "v_ball_candidates": np.asarray(window.v_ball_candidates).tolist(),
        "weights": np.asarray(window.weights).tolist(),
    }


def _target_metadata_section(
    config: ResolvedV12Config,
) -> dict[str, Any] | None:
    """构造产物 ``target_metadata`` 节（A-004/F-007）。

    值取最终解析结果；``source/kind/provisional/note`` 取自覆盖层声明，
    未声明路径记为 ``unknown``（不回填、不猜测权威值）。旧构建（任务
    配置无 ``metadata`` 节）返回 None，产物侧保持旧字段集、不写该键。
    """
    metadata = getattr(config, "target_metadata", None)
    if not metadata:
        return None
    values: dict[str, Any] = {
        "target.center": np.asarray(config.target_center).tolist(),
        "target.offset": float(config.target_offset),
        "target.workspace_radius": float(config.workspace_radius),
    }
    result: dict[str, Any] = {}
    for path in sorted(metadata):
        entry = dict(metadata[path])
        key = path.split(".", 1)[1] if "." in path else path
        kind = str(entry.get("kind", "unknown"))
        payload: dict[str, Any] = {
            "value": values.get(path),
            "source": str(entry.get("source", "unknown")),
            "kind": kind,
            "provisional": bool(
                entry.get("provisional", kind != "authoritative")
            ),
        }
        if "note" in entry:
            payload["note"] = str(entry["note"])
        result[key] = payload
    return result


def _physics_identity_from_snapshot(
    snapshot: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """取 P3 物理覆盖生效后的有效物理身份（快照优先于 bundle）。"""
    if not snapshot:
        return None
    identity = snapshot.get("physics_identity")
    return dict(identity) if isinstance(identity, Mapping) else None


def _evaluation_contract_version(
    evaluation: Mapping[str, Any] | None,
    run_metrics: Mapping[str, Any] | None = None,
) -> str | None:
    """取评价协议契约版本（A-105）。

    优先 ``evaluation`` 字典内的 ``evaluation_contract_version`` /
    ``contract_version``；缺失时回退 ``run_metrics`` 同名键。两者都缺失
    返回 None（调用方不写键，不伪造版本）。
    """
    if isinstance(evaluation, Mapping):
        for key in ("evaluation_contract_version", "contract_version"):
            value = evaluation.get(key)
            if value is not None:
                return str(value)
    if isinstance(run_metrics, Mapping):
        value = run_metrics.get("evaluation_contract_version")
        if value is not None:
            return str(value)
    return None


def _r1d_artifact_metadata(
    config: ResolvedV12Config,
    bundle: V12RobotBundle,
    *,
    side: str,
    joint_names: tuple[str, ...],
    ball_initial: tuple[np.ndarray, np.ndarray],
    backend: dict[str, str],
    workspace_center: np.ndarray | None = None,
) -> dict[str, Any]:
    """生成 R1D 旧 ``r1d_sim_episode_v1`` schema 所需静态元数据。

    只依赖 bundle 事实与配置路径（不引用 env/mpc），供
    ``src/sim/artifacts/snapshot.py::write_v12_r1d_artifacts`` 复用。
    """
    model_bundle = bundle.robot_model_bundle
    scene_snapshot: dict[str, Any] = {}
    provisional_fields: list[str] = []
    if model_bundle is not None:
        scene_snapshot = _scene_to_jsonable(model_bundle.parameters.scene)
        provisional_fields = list(model_bundle.parameters.provisional_fields or [])
        template_path = Path(model_bundle.profile.model_path)
        # 快照记录白线布局口径与几何版本，便于回放判断 V01/I2 的视觉来源。
        # legacy_v1 是既有默认：为保持 T7 冻结场景的 scene_snapshot 哈希不变，
        # 默认口径不写入 profile 键；只有显式 ITF 才记录额外视觉元数据。
        court_profile = str(scene_snapshot.get("court_profile", "legacy_v1"))
        if court_profile == "legacy_v1":
            scene_snapshot.pop("court_profile", None)
        else:
            court_meta = court_profile_metadata(court_profile)
            scene_snapshot = {
                **scene_snapshot,
                "court_geometry_version": court_meta["geometry_version"],
                "court_line_count": court_meta["line_count"],
            }
    else:  # pragma: no cover - R1D 必有模型 bundle
        template_path = Path("")

    hashes = {
        "profile_yaml": _sha256_file(Path(config.robot_profile_path)),
        "runtime_yaml": _sha256_file(Path(config.runtime_path)),
        "task_yaml": _sha256_file(Path(config.task_path))
        if config.task_path is not None
        else "",
        "model_template": _sha256_file(template_path) if template_path else "",
    }
    metadata: dict[str, Any] = {
        "schema": "r1d_sim_episode_v1",
        "simulation_only": True,
        "robot_id": config.robot_id,
        "side": side,
        "joint_names": [str(name) for name in joint_names],
        "dt": float(config.dt),
        "mode": str(config.actuator_mode),
        "backend": dict(backend),
        "input_sha256": hashes,
        "provisional_fields": provisional_fields,
        "fixed_scene_params": scene_snapshot,
        "workspace": {
            # B-005：工作空间中心优先取准备阶段的显式值（R1D=target_center），
            # 旧构建/None 回退 config.target_center（逐位等价）。
            "center": np.asarray(
                config.target_center
                if workspace_center is None
                else workspace_center
            ).tolist(),
            "radius": float(config.workspace_radius),
        },
        "ball_initial": {
            "position": np.asarray(ball_initial[0]).tolist(),
            "velocity": np.asarray(ball_initial[1]).tolist(),
        },
        "seed": None if config.seed is None else int(config.seed),
        "environment": classify_hit_result(False, False, 0.0, robot_name="R1-A7-D"),
    }
    # A-004/F-007：目标区域来源元数据（旧 target 数组/键保持不动）
    target_metadata = _target_metadata_section(config)
    if target_metadata is not None:
        metadata["target_metadata"] = target_metadata
    return metadata


def _model_dependency_manifest(bundle: V12RobotBundle) -> list[dict[str, Any]]:
    """返回模型/资产依赖清单的独立副本（F08/I1 接线）。

    清单由 ``model_factory.collect_model_dependencies`` 在装配时生成，
    记录模板、include、兄弟片段与网格 SHA256；这里只做深拷贝，避免
    结果对象与 bundle 共享可变容器。
    """
    model_bundle = getattr(bundle, "robot_model_bundle", None)
    entries = getattr(model_bundle, "dependency_manifest", ()) or ()
    return copy.deepcopy([dict(item) for item in entries])


# ---------------------------------------------------------------------------
# 运行时覆盖适配器（旧调用形态，测试直接导入）
# ---------------------------------------------------------------------------


def _explicit_runtime_options(
    *,
    always_collision: bool | UnsetType,
    ball_speed_perturb_pct: float | UnsetType,
    fixed_direction: bool | UnsetType,
    hit_direction: tuple[float, float, float] | None | UnsetType,
    limits_config: Path | None | UnsetType,
    max_tcp: float | None | UnsetType,
    terminal_exempt_steps: int | None | UnsetType,
    dq_max_fraction: float | None | UnsetType,
) -> dict[str, Any]:
    """收集调用方「真正传入」的运行时覆盖键（F01）。

    Args:
        always_collision: 球-拍碰撞常开开关；``UNSET`` 表示未传。
        ball_speed_perturb_pct: 球速耦合扰动百分比；``UNSET`` 表示未传。
        fixed_direction: 固定随挥方向开关；``UNSET`` 表示未传。
        hit_direction: 固定随挥方向；``None`` 表示清除已保存覆盖。
        limits_config: 显式限位文件；``None`` 表示清除已保存文件层。
        max_tcp: TCP 上限覆盖；``None`` 表示清除已保存覆盖。
        terminal_exempt_steps: 终段豁免步数覆盖；``None`` 表示清除。
        dq_max_fraction: 关节增量分数覆盖；``None`` 表示清除。

    Returns:
        仅含显式键的字典（可空字段保留显式 ``None``）。
    """
    candidates: dict[str, Any] = {
        "always_collision": always_collision,
        "ball_speed_perturb_pct": ball_speed_perturb_pct,
        "fixed_direction": fixed_direction,
        "hit_direction": hit_direction,
        "limits_config": limits_config,
        "max_tcp": max_tcp,
        "terminal_exempt_steps": terminal_exempt_steps,
        "dq_max_fraction": dq_max_fraction,
    }
    explicit = {
        key: value
        for key, value in candidates.items()
        if not isinstance(value, UnsetType)
    }
    # 非可空字段的显式 None 等价于「未提供」：继续继承已保存值/默认
    for key in (
        "always_collision",
        "ball_speed_perturb_pct",
        "fixed_direction",
    ):
        if key in explicit and explicit[key] is None:
            del explicit[key]
    return explicit


def _real_config_snapshot(config: object) -> dict[str, Any]:
    """把 ``RealRobotConfig`` 拍平成 JSON 原生类型快照（R16）。

    委托 :func:`src.sim.episode_runtime.real_config_snapshot`，保证恢复侧与
    记录侧同一口径（数组/列表→float 列表，标量原样）。
    """
    return real_config_snapshot(config)


def _runtime_option_overrides(
    *,
    ball_speed_perturb_pct: float,
    always_collision: bool,
    fixed_direction: bool,
    hit_direction: tuple[float, float, float] | None,
) -> dict[str, Any]:
    """把运行选项规范化为 JSON 原生覆盖项（R16）。

    键名与 ``run_v12_episode`` 参数同名；``hit_direction=None`` 保留 null，
    非空时转 ``list[float]``（配置字段本身是 tuple，JSON 需要 list）。

    Args:
        ball_speed_perturb_pct: 球速耦合扰动百分比。
        always_collision: 击球前球-拍碰撞是否常开。
        fixed_direction: 随挥方向是否用配置固定方向。
        hit_direction: 固定随挥方向覆盖（None 表示用配置值）。

    Returns:
        仅含 JSON 原生类型的覆盖 dict。
    """
    hit_direction_value: list[float] | None = None
    if hit_direction is not None:
        hit_direction_value = [
            float(x)
            for x in np.asarray(hit_direction, dtype=np.float64).ravel()
        ]
    return {
        "ball_speed_perturb_pct": float(ball_speed_perturb_pct),
        "always_collision": bool(always_collision),
        "fixed_direction": bool(fixed_direction),
        "hit_direction": hit_direction_value,
    }


def _apply_limits_overrides(
    bundle: V12RobotBundle,
    *,
    limits_config: Path | None = None,
    max_tcp: float | None = None,
    terminal_exempt_steps: int | None = None,
    dq_max_fraction: float | None = None,
    dt: float,
    saved: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """应用限位 CLI 覆盖并返回实际生效值（旧 kwargs 兼容适配器）。

    该函数保留旧调用形态（位置参数 ``bundle`` + 关键字覆盖），内部委托
    :func:`src.sim.episode_runtime.resolve_runtime_overrides` 与
    :func:`~src.sim.episode_runtime.apply_runtime_overrides`，因此也能消费
    ``saved``（artifact 里已保存的 runtime_overrides）。

    与 ``run_v12_episode`` 的 UNSET 语义不同：这里的 ``None`` 表示「未提供」
    （保持旧适配器行为），清除覆盖请直接使用 episode_runtime 的公开接口。

    Returns:
        本次实际生效的运行时覆盖（JSON 原生类型，可直接写入产物）。
        字段含 ``limits_config``（绝对路径+sha256+解析内容）、``max_tcp``、
        ``terminal_exempt_steps``、``dq_max_fraction``、``qdot_max``、
        ``dq_max``、``init_q``；每项都同时给出 requested 与实际生效值（R16）。
    """
    explicit: dict[str, Any] = {}
    if limits_config is not None:
        explicit["limits_config"] = Path(limits_config)
    if max_tcp is not None:
        explicit["max_tcp"] = float(max_tcp)
    if terminal_exempt_steps is not None:
        explicit["terminal_exempt_steps"] = int(terminal_exempt_steps)
    if dq_max_fraction is not None:
        explicit["dq_max_fraction"] = float(dq_max_fraction)
    resolved = resolve_runtime_overrides(explicit, saved)
    return apply_runtime_overrides(bundle, resolved, dt=float(dt))


def _recovery_safety_stop_reason(run_metrics: Mapping[str, Any]) -> str | None:
    """从 run_metrics 的可选 recovery 事实提取安全类停止原因。

    ``EpisodeRunner`` 本身不返回 recovery 段（recovery 在评价分支单独执行），
    这里只是调用方主动注入 ``run_metrics["recovery"]`` 时的宽容通道；缺失或
    非安全类失败一律返回 ``None``，不改变 legacy 失败判定。
    """
    recovery = run_metrics.get("recovery")
    if recovery is None:
        return None
    if isinstance(recovery, Mapping):
        failed = bool(recovery.get("failed"))
        reason = recovery.get("safety_stop_reason") or recovery.get(
            "failure_reason"
        )
    else:
        failed = bool(getattr(recovery, "failed", False))
        reason = getattr(recovery, "safety_stop_reason", None) or getattr(
            recovery, "failure_reason", None
        )
    if not failed or reason is None:
        return None
    reason = str(reason)
    # 只承认安全类原因；数值/控制类失败保持 legacy 判定口径。
    if reason in {
        "observed_forbidden_contact",
        "observation_error",
        "observation_error_reason",
        "safety_filter_stop",
    }:
        return reason
    return None


def finalize_execution_status(
    run_metrics: Mapping[str, Any],
    *,
    safety_evidence: Mapping[str, Any] | None = None,
    timed_out: bool = False,
    cancelled: bool = False,
    execution_error: str | None = None,
) -> dict[str, Any]:
    """把运行指标与安全证据归一为运行状态（三键 + 可选 ``execution_error``）。

    失败优先级（S11/C-002）：hard safety（安全滤波拒绝/禁止接触/采样不完整/
    观察器故障/显式观测停止/recovery 安全停止）→ ``failed``；其次 ``cancelled``
    → ``cancelled``；其次软 deadline 超时（``timed_out`` 参数或
    ``run_metrics["timed_out"]``）→ ``timed_out``；其次 ``execution_error`` 或
    ``run_metrics["planner_error"]`` → ``failed``；其余 ``completed``。未命中、
    球不可达、``max_steps`` 等仍为 ``completed``——是否科学命中/安全成功由
    评分层回答，这里不混用。``safety_evidence`` 缺失（``None``）或
    ``not_applicable``/``unknown`` 不构成失败，也**不能**据此宣称安全通过。

    Args:
        run_metrics: ``EpisodeRunner.run`` 返回的指标（可为测试替身 Mapping）。
        safety_evidence: 单源安全证据快照（S3 字段）或 ``None``。
        timed_out: 软 deadline 超时事实（协作式中止，非安全事件）。
        cancelled: 外部取消事实（进程监督/用户取消的协作退出）。
        execution_error: 运行期异常字符串（如 ``repr(exc)``）；``None`` 表示
            无运行期异常，此时返回字典不追加该键（保持普通产物逐字不变）。

    Returns:
        含 ``execution_outcome``/``status``/``execution_stop_reason`` 的字典；
        ``execution_error`` 非 ``None`` 时额外含同名键。
    """
    unsafe = bool(run_metrics.get("unsafe", False))
    raw_reason = run_metrics.get("execution_stop_reason")
    raw_reason = None if raw_reason is None else str(raw_reason)

    safety_failed = False
    evidence_reason: str | None = None
    if isinstance(safety_evidence, Mapping):
        applicability = safety_evidence.get("applicability")
        observed_steps = safety_evidence.get(
            "observed_forbidden_contact_steps"
        )
        sampling_complete = safety_evidence.get("sampling_complete")
        observation_error = bool(safety_evidence.get("observation_error"))
        initial_forbidden = bool(
            safety_evidence.get("initial_forbidden_contact")
        )
        try:
            observed_positive = int(observed_steps) > 0  # type: ignore[arg-type]
        except (TypeError, ValueError):
            observed_positive = False
        if applicability == "applicable":
            safety_failed = bool(
                initial_forbidden
                or observed_positive
                or sampling_complete is False
                or observation_error
            )
            # 证据自身能给出停止原因时（例如观察器故障/初始违例没有经过
            # runner 的 execution_stop_reason 通道），也要规范化出来。
            if initial_forbidden or observed_positive:
                evidence_reason = "observed_forbidden_contact"
            elif observation_error or sampling_complete is False:
                evidence_reason = "observation_error"

    recovery_reason = _recovery_safety_stop_reason(run_metrics)
    hard_safety_failed = bool(
        unsafe or safety_failed or raw_reason is not None or recovery_reason
    )
    # 解析超时/取消/运行期异常事实（显式参数优先，兼容 run_metrics 键直传）。
    timed_out_fact = bool(
        timed_out or bool(run_metrics.get("timed_out", False))
    )
    cancelled_fact = bool(
        cancelled or bool(run_metrics.get("cancelled", False))
    )
    planner_error = run_metrics.get("planner_error")
    if execution_error is None and planner_error is not None:
        execution_error = str(planner_error)

    # R1-04：failure_reason 也是终止事实。旧 metrics 投影可能保留 failure_reason
    # 却丢掉 execution_stop_reason（例如 RM65 x_wall_violation），此时必须仍归
    # failed 并保留原因，不能因“原始原因键缺失”而二次归一成 completed。
    # 仅排除 ball_unreachable/ball_state_unavailable 这两类“未达成目标”的解释。
    failure_reason_fact: str | None = None
    raw_failure_reason = run_metrics.get("failure_reason")
    if raw_reason is None and raw_failure_reason is not None:
        failure_text = str(raw_failure_reason).strip()
        if failure_text and failure_text not in _NONFAILURE_REASON_VALUES:
            failure_reason_fact = failure_text
            if failure_text in {"timeout", TIMED_OUT_STOP_REASON}:
                timed_out_fact = True
            elif failure_text == CANCELLED_STOP_REASON:
                cancelled_fact = True
            elif failure_text in {
                PLANNER_ERROR_STOP_REASON,
                EPISODE_ERROR_STOP_REASON,
            }:
                execution_error = execution_error or failure_text
            else:
                # 安全执行停止或其它显式执行终止（如 x_wall_violation）均属失败。
                hard_safety_failed = True

    # 规范化停止原因：hard safety 保持原有优先级（观测类最高，其次滤波拒绝，
    # 再次证据/恢复事实，最后透传原值）；非安全失败按取消→超时→运行期异常
    # 归一为规范常量。无法归类的证据不完整只影响 failed，不伪造停止原因。
    stop_reason: str | None = None
    if raw_reason == "observed_forbidden_contact":
        stop_reason = "observed_forbidden_contact"
    elif raw_reason == "observation_error":
        stop_reason = "observation_error"
    elif unsafe:
        stop_reason = "safety_filter_stop"
    elif evidence_reason is not None:
        stop_reason = evidence_reason
    elif raw_reason is not None:
        stop_reason = raw_reason
    elif failure_reason_fact is not None:
        stop_reason = failure_reason_fact
    elif recovery_reason is not None:
        stop_reason = recovery_reason

    if hard_safety_failed:
        outcome = "failed"
    elif cancelled_fact:
        outcome = "cancelled"
        stop_reason = CANCELLED_STOP_REASON
    elif timed_out_fact:
        outcome = "timed_out"
        stop_reason = TIMED_OUT_STOP_REASON
    elif execution_error is not None:
        outcome = "failed"
        if stop_reason is None:
            stop_reason = PLANNER_ERROR_STOP_REASON
    else:
        outcome = "completed"

    status: dict[str, Any] = {
        "execution_outcome": outcome,
        "status": "ok" if outcome == "completed" else "error",
        "execution_stop_reason": stop_reason,
    }
    if execution_error is not None:
        status["execution_error"] = execution_error
    return status


def _resolve_emergency_stop_count(
    run_metrics: Mapping[str, Any],
    safety_evidence: Mapping[str, Any] | None,
) -> Any:
    """解析本回合预测器紧急制动计数（单源：优先安全证据，其次 run_metrics）。"""
    value: Any = None
    if isinstance(safety_evidence, Mapping):
        value = safety_evidence.get("emergency_stop_count")
    if value is None:
        value = run_metrics.get("emergency_stop_count")
    return value


def _aggregate_safety_stop_count(
    *sources: Mapping[str, Any] | None,
) -> int | None:
    """聚合本回合安全停止次数（存在即 1 / 取最大，不累加，未知返回 None）。

    ``safety_stop_count`` 在产生侧同一回合至多锁存 1 次（``EpisodeRunner.run``
    执行停止分支与 ``post_hit._latch_execution_stop_fact`` 互斥），但运行指标
    （runner/post_hit 写入）与安全证据（``observer.finalize`` 写入）是两个来源
    别名；按 S2 交接合同取 ``max``，不做 ``+=`` 或主段+打后段叠加。

    Args:
        *sources: 运行指标 / 安全证据等映射（``None`` 表示未知，跳过）。

    Returns:
        聚合后的整数值；所有来源均缺失时返回 ``None``（不伪造 0）。
    """
    values: list[int] = []
    for source in sources:
        if not isinstance(source, Mapping):
            continue
        raw = source.get("safety_stop_count")
        if raw is None:
            continue
        values.append(int(raw))
    return max(values) if values else None


#: 产物可选 ``objective`` 段的外层 schema 版本（T8）。
_OBJECTIVE_SECTION_SCHEMA_VERSION = 1


def _freeze_json_value(value: Any, path: str) -> Any:
    """递归复制为 JSON 原生值，并拒绝非 JSON-safe 输入（T8 目标证据冻结）。

    允许类型：``None``/``bool``/``str``/``int``/有限 ``float``/字符串键
    ``Mapping``/``list``/``tuple``。拒绝 numpy 标量/数组、非有限浮点数、
    非字符串键以及其它自定义对象；这样写盘前的 ``json.dumps(...,
    allow_nan=False)`` 不会在更晚的位置才失败。全程新建容器（深拷贝语义），
    调用方构造后修改输入 mapping 不会影响返回值。

    Args:
        value: 待冻结的值（证据映射的任意一层）。
        path: 当前值的逻辑路径（用于错误信息定位，如
            ``objective.evidence.inputs.joint_reference.sha256``）。

    Returns:
        JSON 原生的深拷贝（``Mapping`` 转 ``dict``、``tuple`` 转 ``list``）。

    Raises:
        ValueError: 值类型不是 JSON 原生类型、含非有限浮点数或非字符串键。
    """
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, np.ndarray):
        raise ValueError(  # noqa: TRY004 - T8 合同：非 JSON-safe 输入统一 ValueError
            f"objective 证据 {path} 是 numpy 数组（shape={value.shape}），"
            "请先编码为 JSON 原生列表"
        )
    if isinstance(value, np.generic):
        raise ValueError(  # noqa: TRY004 - T8 合同：非 JSON-safe 输入统一 ValueError
            f"objective 证据 {path} 是 numpy 标量（dtype={value.dtype}），"
            "请先转成 Python 原生类型"
        )
    if isinstance(value, float):
        if not np.isfinite(value):
            raise ValueError(
                f"objective 证据 {path} 是非有限浮点数（NaN/Infinity），"
                "无法写入 JSON 产物"
            )
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(  # noqa: TRY004 - T8 合同：键类型错误统一 ValueError
                    f"objective 证据 {path} 的键 {key!r} 不是字符串，"
                    "JSON 对象只允许字符串键"
                )
            frozen[key] = _freeze_json_value(item, f"{path}.{key}")
        return frozen
    if isinstance(value, (list, tuple)):
        return [
            _freeze_json_value(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ValueError(
        f"objective 证据 {path} 的类型 {type(value).__name__} "
        "不是 JSON 原生类型，无法写入产物"
    )


def _objective_section(
    objective_evidence: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """把 recorder 快照冻结为产物可选 ``objective`` 段（``None`` 表示不写）。

    外层结构固定为 ``{"schema_version": 1, "evidence": <冻结快照>}``；若输入
    mapping 自带 ``schema_version``，则要求同为 1（以包外层为准），避免同一段
    出现两套版本语义。``None`` 时返回 ``None``，调用方不写键以保持旧产物
    字节不变。

    Args:
        objective_evidence: 中性 mapping 形态的 recorder 快照；``None`` 表示
            本次结果不携带目标证据（旧调用形态）。

    Returns:
        冻结后的 ``objective`` 段，或 ``None``（不写键）。

    Raises:
        ValueError: 输入不是 Mapping、含非 JSON-safe 值或内层
            ``schema_version`` 与外层 1 不一致。
    """
    if objective_evidence is None:
        return None
    if not isinstance(objective_evidence, Mapping):
        raise ValueError(  # noqa: TRY004 - T8 合同：入口类型错误统一 ValueError
            "objective_evidence 必须是 Mapping（JSON-safe 的只读快照），"
            f"收到 {type(objective_evidence).__name__}"
        )
    declared = objective_evidence.get("schema_version")
    if declared is not None and (
        isinstance(declared, bool)
        or not isinstance(declared, int)
        or declared != _OBJECTIVE_SECTION_SCHEMA_VERSION
    ):
        raise ValueError(
            "objective_evidence 自带的 schema_version="
            f"{declared!r} 与产物 objective.schema_version="
            f"{_OBJECTIVE_SECTION_SCHEMA_VERSION} 不一致"
        )
    evidence = _freeze_json_value(objective_evidence, "objective.evidence")
    return {
        "schema_version": _OBJECTIVE_SECTION_SCHEMA_VERSION,
        "evidence": evidence,
    }


def _inject_execution_status(
    metrics: dict[str, Any],
    *,
    safety_evidence: Mapping[str, Any] | None,
    objective_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """把安全证据与运行状态写入 metrics 顶层（原地修改并返回状态字典）。

    ``safety_evidence`` 保留原始引用（不复制、不改写），未知字段写 ``None``，
    不伪造 0/false。返回的状态字典供 failure_reason 判定复用。

    ``objective_evidence`` 非 ``None`` 时，经 :func:`_objective_section` 递归
    冻结（拒绝 numpy/非有限浮点等非 JSON-safe 值）后写入
    ``metrics["objective"]``；``None`` 时不写键，旧产物字节保持不变。
    """
    execution_status = finalize_execution_status(
        metrics, safety_evidence=safety_evidence,
    )
    metrics["safety_evidence"] = safety_evidence
    metrics["execution_outcome"] = execution_status["execution_outcome"]
    metrics["status"] = execution_status["status"]
    metrics["execution_stop_reason"] = execution_status[
        "execution_stop_reason"
    ]
    metrics["emergency_stop_count"] = _resolve_emergency_stop_count(
        metrics, safety_evidence,
    )
    objective_section = _objective_section(objective_evidence)
    if objective_section is not None:
        metrics["objective"] = objective_section
    return execution_status


def _resolve_failure_reason(
    *,
    run_metrics: Mapping[str, Any],
    ball_unreachable: bool,
    stop_reason: str | None,
    execution_stop_reason: str | None = None,
    active_contact: bool = False,
) -> str | None:
    """按旧 ``r1d_runner`` 顺序判定失败原因（R08 纯函数）。

    顺序固定为：观测类安全失败/超时/取消/规划异常/运行期异常/其它规范化
    安全停止 → ``active_contact and mpc_done``（``None``，命中后正常收尾）→
    ``ball_unreachable`` → ``stop_reason == "unsafe"``
    （``safety_filter_stop``）→ ``no_ball`` 或提前退出且
    ``safe_steps < total_steps``（``ball_state_unavailable``）→ 正常完成
    （``mpc_done``/``max_steps``）返回 ``None``。

    旧 ``r1d_runner._summarize`` 的“曾真实 active 命中且控制器正常结束
    → 正常收尾”语义在此对齐：命中后球飞离工作区会让异步重规划 latch
    ``ball_unreachable``，这不能改写为任务失败；但真实执行安全停止、超时、
    取消、规划异常、运行期异常仍先于该分支返回，不会被“曾命中”覆盖。

    与旧实现的差别：不再以 ``not mpc_done`` 作为前置条件，因此
    ``mpc_done=True`` 但最后一步被安全滤波拒绝时仍会报
    ``safety_filter_stop``，不可达回合即使 done 也报 ``ball_unreachable``。

    Args:
        run_metrics: ``EpisodeRunner.run`` 返回的指标。
        ball_unreachable: MPC 层是否标记来球不可达。
        stop_reason: 终止原因（``"mpc_done"``/``"max_steps"``/``"no_ball"``/
            ``"unsafe"``/``None``）。
        execution_stop_reason: 规范化安全停止原因（``finalize_execution_status``
            的结果）；``observed_forbidden_contact``/``observation_error`` 优先
            映射为同名/``safety_evidence_incomplete`` 失败原因。
        active_contact: 本回合是否发生真实 active 触球（首个球拍接触事件的
            事实）；与 ``mpc_done`` 同时成立时按旧 runner 语义视为正常收尾。

    Returns:
        失败原因字符串；正常完成返回 ``None``。
    """
    # S3/S5：观测到的真实禁止接触与证据不完整优先级最高（安全事实优先于
    # legacy 的 ball_state_unavailable 等口径），其余沿用旧顺序。
    if execution_stop_reason == "observed_forbidden_contact":
        return "observed_forbidden_contact"
    if execution_stop_reason == "observation_error":
        return "safety_evidence_incomplete"
    # S11/C-002：超时/取消/运行期异常有独立语义，不得被 legacy
    # ``ball_state_unavailable``（提前退出且 safe_steps<total_steps）误判。
    if execution_stop_reason in {
        TIMED_OUT_STOP_REASON,
        CANCELLED_STOP_REASON,
        PLANNER_ERROR_STOP_REASON,
        EPISODE_ERROR_STOP_REASON,
    }:
        return str(execution_stop_reason)
    error = run_metrics.get("error")
    if error:
        return str(error)
    planner_error = run_metrics.get("planner_error")
    if planner_error is not None:
        return PLANNER_ERROR_STOP_REASON
    # R1-04：其它规范化安全停止事实（如 RM65 执行层锁存的
    # ``x_wall_violation``、恢复保持的 ``safety_filter_stop``）必须原样保留为
    # failure_reason，不能被 legacy 的 ``ball_state_unavailable`` 启发式覆盖，
    # 否则同一失败在 execution_stop_reason 与 failure_reason 两个字段上不一致。
    if execution_stop_reason is not None:
        return str(execution_stop_reason)
    # 未经 finalize 的调用方仍可能直接传 runner 原始停止原因：这里同样归一，
    # 且禁止落入 ball_state_unavailable。安全/超时/取消/规划异常必须先于
    # “命中后正常收尾”与不可达判定（旧 r1d_runner 的优先级）。
    if stop_reason == "unsafe":
        return "safety_filter_stop"
    if stop_reason in {"timeout", TIMED_OUT_STOP_REASON}:
        return TIMED_OUT_STOP_REASON
    if stop_reason in {"cancelled", CANCELLED_STOP_REASON}:
        return CANCELLED_STOP_REASON
    if stop_reason in {"planner_error", PLANNER_ERROR_STOP_REASON}:
        return PLANNER_ERROR_STOP_REASON
    if stop_reason in {"episode_error", EPISODE_ERROR_STOP_REASON}:
        return EPISODE_ERROR_STOP_REASON
    # S5/旧 runner 对齐：真实 active 命中且控制器正常结束 → 正常收尾。
    # 该分支放在所有真实失败（异常/安全停止/超时/取消/规划异常/规范化
    # execution_stop_reason）之后、ball_unreachable 之前；不可达早退
    # （未命中，active_contact=False）仍如实报 ball_unreachable。
    if active_contact and bool(run_metrics.get("mpc_done", False)):
        return None
    if ball_unreachable:
        return "ball_unreachable"
    safe_steps = int(run_metrics.get("safe_steps", 0))
    total_steps = int(run_metrics.get("total_steps", 0))
    if stop_reason == "no_ball" or (
        stop_reason not in _POST_HIT_ALLOWED_STOP_REASONS
        and stop_reason not in _NON_BALL_STATE_STOP_REASONS
        and safe_steps < total_steps
    ):
        return "ball_state_unavailable"
    return None


# ---------------------------------------------------------------------------
# Episode attempt 记录（S11/C-002：结构化失败元数据，JSON 原生）
# ---------------------------------------------------------------------------


def build_attempt_record(
    *,
    outcome: str,
    failure_reason: str | None,
    error: str | None,
    traceback: str | None,
    artifacts_available: bool,
    artifact_committed: bool,
    generation_id: int | str | None = None,
    extra: Mapping[str, Any] | None = None,
    objective_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造一次回合尝试（attempt）的结构化记录（schema r1d_episode_attempt_v1）。

    记录只包含 JSON 原生字段：运行期异常统一转成字符串（``error`` 用
    ``repr``/``str`` 的调用方值，``traceback`` 为格式化文本），不携带异常
    对象本身，避免序列化与跨进程传输失败。``extra`` 中的扩展字段并入顶层，
    但不得覆盖本 schema 的既有字段（既有字段优先，保持单源事实）。

    Args:
        outcome: 尝试结论（如 ``"ok"``/``"failed"``/``"timed_out"``）。
        failure_reason: 失败原因（正常为 ``None``）。
        error: 运行期异常字符串（无异常为 ``None``）。
        traceback: 格式化 traceback 文本（无异常为 ``None``）。
        artifacts_available: 产物是否可用（attempt 目录里是否有可读产物）。
        artifact_committed: 产物是否已原子提交（未提交时上层可安全重试/清理）。
        generation_id: 生成代号（worker 重试/覆盖时用于区分尝试；可为 ``None``）。
        extra: 附加 JSON 原生字段（只并入顶层，不覆盖既有 schema 字段）。
        objective_evidence: 可选的目标/recorder 证据快照（中性 mapping）；非
            ``None`` 时经 :func:`_objective_section` 冻结后写入
            ``record["objective"]``，不影响既有字段与 schema 版本。

    Returns:
        可直接 ``json.dumps`` 的字典。
    """
    record: dict[str, Any] = {
        "schema": "r1d_episode_attempt_v1",
        "written_utc": datetime.now(timezone.utc).isoformat(),
        "outcome": str(outcome),
        "failure_reason": None if failure_reason is None else str(failure_reason),
        "error": None if error is None else str(error),
        "traceback": None if traceback is None else str(traceback),
        "artifacts_available": bool(artifacts_available),
        "artifact_committed": bool(artifact_committed),
        "generation_id": generation_id,
    }
    if extra:
        for key, value in dict(extra).items():
            record.setdefault(str(key), value)
    objective_section = _objective_section(objective_evidence)
    if objective_section is not None:
        record["objective"] = objective_section
    return record


def write_attempt_record(path: Path, record: Mapping[str, Any]) -> None:
    """把 attempt 记录原子写入 ``path``（best-effort，磁盘异常交由调用者）。

    实现为同目录临时文件 + ``os.replace``：写入/fsync 成功后才替换目标文件，
    任意一步失败都会清理临时文件并重抛。本函数**不吞**磁盘异常：调用方若
    已在处理原始运行期异常，应在 ``except OSError`` 中记录写盘失败并继续
    传播原始异常（不得用写盘失败覆盖原始异常）。

    Args:
        path: 目标文件路径（父目录不存在时自动创建）。
        record: :func:`build_attempt_record` 产出的 JSON 原生字典。

    Raises:
        OSError: 创建目录、写临时文件、fsync 或 ``os.replace`` 失败。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            dict(record),
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


# ---------------------------------------------------------------------------
# 不可达早退
# ---------------------------------------------------------------------------


def _unreachable_result(
    *,
    config: ResolvedV12Config,
    bundle: V12RobotBundle,
    execution: object,
    backend: dict[str, str],
    p0: np.ndarray,
    v0: np.ndarray,
    rng: np.random.Generator,
    target_center: np.ndarray,
    workspace_radius: float,
    workspace_center: np.ndarray | None = None,
    evaluation: dict[str, Any] | None = None,
    physics_snapshot: dict[str, Any] | None = None,
    evaluation_evidence: EvaluationEvidence | None = None,
    safety_evidence: Mapping[str, Any] | None = None,
    early_stop_cause: str | None = None,
    ball_unreachable: bool = True,
    unavailable_failure_reason: str | None = None,
    evaluation_skipped_reason: str | None = None,
    objective_inputs: Any = None,
    objective_evidence: Mapping[str, Any] | None = None,
    run_metrics: Mapping[str, Any] | None = None,
    main_budget: int,
) -> V12EpisodeResult:
    """构造早退结果（不可达 / prepare 边界到期或取消共用同一 metrics 字面量）。

    行数说明（contracts §1.7）：约 170 行，主体是与 :func:`build_result`
    对照的 metrics 字面量镜像。两份字面量放在同一文件相邻位置，便于 schema
    漂移审查；抽成共享构造函数会掩盖“早退口径与正常路径独立”的事实，故不抽。

    Args:
        early_stop_cause: R3-05 终态原因。``None``（默认）表示既有
            ``ball_unreachable`` 口径；``"timed_out"``/``"cancelled"`` 时把
            failure_reason/stop_reason/post_hit_skipped_reason 改成超时/取消
            事实，并写入 ``timed_out``/``cancelled`` 顶层标志。
        ball_unreachable: 是否保留 ``unreachable=True`` 事实；正常不可达为
            ``True``，prepare 已找到击球点但随后到期/取消（未进入执行）为
            ``False``。
        unavailable_failure_reason: 球状态未就绪时的显式失败原因
            （R1-02，如 ``ball_state_unavailable``）；``None`` 时沿用旧
            ``ball_unreachable`` 文案。
        evaluation_skipped_reason: 评价协议存在但因早退跳过时写入 metrics
            顶层的原因（``wall_timeout``/``cancelled``）；``None`` 不写键。
        objective_inputs: 准备阶段冻结的目标输入（B2/T6/T7）；非 None 时
            投影为 ``input_snapshots`` 随结果携带，供产物写盘冻结加载时
            字节。假 prep 缺该属性时由调用方传 ``None``。
        objective_evidence: 可选的目标/recorder 证据快照（中性 mapping，T8）；
            非 ``None`` 时冻结为 ``metrics["objective"]`` 随结果携带，缺省
            ``None`` 不写键以保持旧产物字节不变。
        main_budget: 本回合实际主段执行预算（评价回合为 min(B,T)），由调用方
            显式投影后传入（S3 起为必填，结果层不再从配置推算）。
    """
    nq = int(execution.NQ)  # type: ignore[attr-defined]
    nx = int(execution.NX)  # type: ignore[attr-defined]
    nu = int(execution.NU)  # type: ignore[attr-defined]
    x0 = np.zeros(nx)
    x0[:nq] = np.asarray(bundle.init_q, dtype=np.float64)
    dt = float(config.dt)
    runtime = dict(config.runtime_overrides)
    if early_stop_cause is None:
        # MC-13：本函数后续会用 ``_resolve_failure_reason``（返回 str | None）
        # 按统一规则重算，故这里显式标注可空类型，避免 mypy 把变量收窄成 str。
        # R1-02：球状态未就绪用独立可归类原因，不冒充“球不可达”。
        unavailable_reason = (
            str(unavailable_failure_reason)
            if unavailable_failure_reason is not None
            else "ball_unreachable"
        )
        failure_reason: str | None = unavailable_reason
        post_hit_skipped_reason = unavailable_reason
    else:
        failure_reason = _EARLY_STOP_FAILURE_REASONS[early_stop_cause]
        post_hit_skipped_reason = _EARLY_STOP_LEGACY_STOP_REASONS[early_stop_cause]
    metrics: dict[str, Any] = {
        "total_steps": 0,
        "safe_steps": 0,
        "mpc_done": False,
        "stop_reason": None,
        "unsafe": False,
        "first_plan_ms": 0.0,
        "wall_time_s": 0.0,
        "mpc_time_s": 0.0,
        "phase_timings": {"total_s": 0.0, "mpc_s": 0.0},
        "backend": dict(backend),
        "failure_reason": failure_reason,
        "runtime_overrides": dict(config.runtime_overrides),
        "ablation_mode": str(config.mpc_config.get("ablation_mode", "full")),
        "is_position_mode": str(config.actuator_mode) == "position",
        "n_mpc_steps": 0,
        "min_dist": float("inf"),
        "max_qdot_ratio": 0.0,
        "max_tcp_speed": 0.0,
        "max_racket_face_speed": 0.0,
        "ball_near_ms": 0.0,
        "tube_ready_ms": 0.0,
        "hit_time_error_ms": 0.0,
        "hit_position_error": 0.0,
        "pos_error": 0.0,
        "pos_error_plan": 0.0,
        "vel_error": 0.0,
        "v_racket_at_hit": 0.0,
        "k_hit": None,
        "p_hit": None,
        "v_hit_at_contact": None,
        "v_ball_hit": None,
        "n_des": None,
        "p_ee_final": None,
        "p_racket_init": None,
        "post_hit_steps": 0,
        "post_hit_skipped_reason": post_hit_skipped_reason,
        "ball_speed_perturb_pct": float(
            runtime.get("ball_speed_perturb_pct", 0.0)
        ),
        "always_collision": bool(runtime.get("always_collision", False)),
        "unreachable": ball_unreachable,
        "proximity": {
            "ball_radius": float(config.scene_config.get("ball_radius", 0.033)),
            "racket_radius": (
                float(bundle.racket.face_semi_axes[1])
                if bundle.racket is not None else 0.12
            ),
            "proximity_margin": float(DEFAULT_PROXIMITY_MARGIN),
            "ball_near_threshold": float(
                float(config.scene_config.get("ball_radius", 0.033))
                + (float(bundle.racket.face_semi_axes[1])
                   if bundle.racket is not None else 0.12)
                + float(DEFAULT_PROXIMITY_MARGIN)
            ),
        },
        "histories": {
            "distances": [], "normal_align": [], "ball_near": [],
            "tube_ready": [], "pos_error": [],
        },
        "hit_window": None,
        "solver_config": dict(config.solver_config),
        "serve": {
            "mode": str(config.serve_config.get("mode")),
            "ball_speed": config.serve_config.get("ball_speed"),
            "p0": np.asarray(p0).tolist(),
            "v0": np.asarray(v0).tolist(),
        },
        "convergence": {},
        "workspace": {
            # B-005：显式 workspace_center 优先；None 回退 target_center（旧值）
            "center": np.asarray(
                target_center if workspace_center is None else workspace_center
            ).tolist(),
            "radius": float(workspace_radius),
        },
    }

    # A-002/A-004/A-105：有效物理身份、目标元数据与评价契约版本。
    # 旧构建（RM65/无 metadata/physics 节）缺失这些事实时不写键，不伪造。
    physics_identity = _physics_identity_from_snapshot(physics_snapshot)
    if physics_identity is None:
        bundle_identity = getattr(bundle, "physics_identity", None)
        if isinstance(bundle_identity, Mapping):
            physics_identity = dict(bundle_identity)
    if physics_identity is not None:
        metrics["physics_identity"] = physics_identity
    target_metadata = _target_metadata_section(config)
    if target_metadata is not None:
        metrics["target_metadata"] = target_metadata
    contract_version = _evaluation_contract_version(evaluation)
    if contract_version is not None:
        metrics["evaluation_contract_version"] = contract_version

    # R3-05：prepare 返回边界已到期/取消时锁存终态事实：结果层按既有优先级
    # 归一为 timed_out/cancelled + status=error；本路径没有执行步，不写轨迹。
    if early_stop_cause is not None:
        if early_stop_cause == "timed_out":
            metrics["timed_out"] = True
        else:
            metrics["cancelled"] = True
        metrics["stop_reason"] = _EARLY_STOP_LEGACY_STOP_REASONS[early_stop_cause]
    if evaluation_skipped_reason is not None:
        metrics["evaluation_skipped_reason"] = evaluation_skipped_reason

    # S3/S5：早退路径没有执行步，但仍把 R1D 初始位形检查证据与规范化运行
    # R3-02：已进入执行但最终不可达/错误的回合必须携带真实运行终态事实
    # （总步数/安全步/停止原因/规划错误/取消超时），不得由早退构造器一律
    # 写 total=0、ok/completed、ball_unreachable。只合并白名单字段，避免
    # 覆盖本构造器冻结的初始位姿/轨迹事实。
    if run_metrics is not None:
        for key in (
            "total_steps",
            "safe_steps",
            "mpc_done",
            "stop_reason",
            "unsafe",
            "first_plan_ms",
            "wall_time_s",
            "mpc_time_s",
            "phase_timings",
            "backend",
            "planning_failed",
            "planner_error",
            "timed_out",
            "cancelled",
            "execution_stop_reason",
            "sampling_complete",
            "observation_complete",
            "controller_terminal",
            "completed_execute_calls",
            "safety_stop_count",
            "initial_forbidden_contact",
            "serve_runtime_s",
            "release_runtime_s",
            "release_outcome",
            "release_physical_step",
            "recovery_failed",
            "recovery_safe_steps",
            "recovery_executed_physical_steps",
            "recovery_steps",
            "timed_stop",
            "timed_control_trace",
            "timed_record_errors",
            "timed_hook_errors",
            "timed_final_state",
            "timed_final_ball",
            "timed_evidence_source",
            "timed_evaluation_skipped_reason",
        ):
            if key in run_metrics:
                metrics[key] = run_metrics[key]
        if "ball_unreachable" in run_metrics:
            ball_unreachable = bool(run_metrics["ball_unreachable"])
        # R3-02：顶层 ``unreachable`` 事实必须与真实终态归一一致——规划错误/
        # 后续求解失败进入执行后不再是“球不可达”，不能沿用早退构造器的默认 True。
        metrics["unreachable"] = bool(ball_unreachable)
    # 状态写入 metrics 顶层；RM65/测试替身传 None，只写 None 不伪造 0。
    execution_status = _inject_execution_status(
        metrics,
        safety_evidence=safety_evidence,
        objective_evidence=objective_evidence,
    )
    # MC-13：注入终态事实后必须按统一规则重算 failure_reason。注入前只按
    # 「早退原因」预写的 ball_unreachable/timeout/cancelled 会被初始位形即
    # 禁止接触、证据不可观测等真实安全失败覆盖安全原因（安全事实优先）。
    failure_reason = _resolve_failure_reason(
        run_metrics=metrics,
        ball_unreachable=ball_unreachable,
        stop_reason=str(metrics.get("stop_reason") or "") or None,
        execution_stop_reason=execution_status["execution_stop_reason"],
    )
    metrics["failure_reason"] = failure_reason
    # MC-11：安全停止次数按「存在即 1 / max」聚合到结果 metrics 顶层；
    # 早退路径没有执行步，只有安全证据侧可能锁存 1 次（初始位形违例）。
    safety_stop_count = _aggregate_safety_stop_count(
        metrics, metrics.get("safety_evidence")
    )
    if safety_stop_count is not None:
        metrics["safety_stop_count"] = safety_stop_count

    if str(bundle.robot_id) != "rm65":
        side = str(bundle.joint_names[0]).split("_", 1)[0]
        # S3：早退/零执行结果只记录调用方投影的实际主段预算，不再读配置推算。
        actual_max_steps = int(main_budget)
        artifact = _r1d_artifact_metadata(
            config,
            bundle,
            side=side,
            joint_names=tuple(str(name) for name in bundle.joint_names),
            ball_initial=(
                np.asarray(p0, dtype=np.float64),
                np.asarray(v0, dtype=np.float64),
            ),
            backend=backend,
            workspace_center=workspace_center,
        )
        artifact.update(
            episode={
                "max_steps": int(actual_max_steps),
                "total_steps": int(metrics.get("total_steps", 0) or 0),
                "safe_steps": int(metrics.get("safe_steps", 0) or 0),
                "mpc_done": bool(metrics.get("mpc_done", False)),
                "first_plan_ms": float(metrics.get("first_plan_ms", 0.0)),
                "wall_time_s": float(metrics.get("wall_time_s", 0.0)),
                "failure_reason": failure_reason,
            },
            hit={
                "type": "miss",
                "step": -1,
                "time_s": None,
                "racket_face_speed": None,
                "p_ee_at_hit": None,
                "ball_pos_at_hit": None,
                "ball_out_speed": None,
                "ball_out_vy": None,
                "message": classify_hit_result(
                    False, False, 0.0, robot_name="R1-A7-D",
                ),
            },
            metrics={
                "n_mpc_steps": 0,
                "min_dist": None,
                "max_qdot_ratio": 0.0,
                "max_tcp_speed": 0.0,
                "max_racket_face_speed": 0.0,
                "active_contact": False,
                "passive_contact": False,
            },
        )
        metrics["r1d_artifact"] = artifact

    return V12EpisodeResult(
        config=config,
        robot_id=str(bundle.robot_id),
        mode=str(config.actuator_mode),
        joint_names=tuple(str(name) for name in bundle.joint_names),
        dt=dt,
        racket_id=(None if bundle.racket is None else str(bundle.racket.racket_id)),
        X=np.asarray([x0], dtype=np.float64),
        U=np.zeros((0, nu), dtype=np.float64),
        ball_pos=np.asarray([p0], dtype=np.float64),
        ball_vel=np.asarray([v0], dtype=np.float64),
        time=np.asarray([0.0], dtype=np.float64),
        racket_pos=np.zeros((1, 3), dtype=np.float64),
        hit_type="miss",
        hit_step=-1,
        active_contact=False,
        passive_contact=False,
        v_ee_at_hit=None,
        p_ee_at_hit=None,
        ball_pos_at_hit=None,
        ball_out_speed=None,
        ball_out_vy=None,
        metrics=metrics,
        model_dependency_manifest=_model_dependency_manifest(bundle),
        evaluation=evaluation,
        physics_snapshot=physics_snapshot,
        evaluation_evidence=evaluation_evidence,
        # B2/T7：早退结果同样携带目标输入快照（写盘层据此冻结字节）。
        input_snapshots=objective_inputs_to_artifact_snapshots(objective_inputs),
    )


def build_unreachable_result(
    prep: EpisodePreparation,
    *,
    evaluation: dict[str, Any] | None = None,
    physics_snapshot: dict[str, Any] | None = None,
    evaluation_evidence: EvaluationEvidence | None = None,
    safety_evidence: Mapping[str, Any] | None = None,
    objective_evidence: Mapping[str, Any] | None = None,
    run_metrics: Mapping[str, Any] | None = None,
    main_budget: int | None = None,
) -> V12EpisodeResult:
    """早退编排入口：由准备阶段快照构造 ``ball_unreachable`` 结果。

    Args:
        prep: ``hit_info is None`` 的准备阶段结果。
        evaluation: 不可达协议的固定失败评分或 ``None``。
        physics_snapshot: 物理参数快照或 ``None``。
        evaluation_evidence: 评价证据（旧参数，当前早退路径不采集）。
        safety_evidence: R1D 初始位形安全证据快照或 ``None``（RM65）。
        objective_evidence: 可选的目标/recorder 证据快照（JSON-safe 中性
            mapping）；``None``（默认）不写 ``objective`` 段，保持旧产物兼容。
        run_metrics: 已进入执行的真实运行指标（R3-02）；非 None 时按白名单
            合并真实总步数/停止原因/规划错误/取消超时等终态事实，并按真实
            终态归一 ``status``/``failure_reason``，不伪造 ``ball_unreachable``。
        main_budget: 本回合实际主段执行预算；缺省（``None``）时只投影
            ``prep.budget.legacy_early_max_steps``（历史早退报告值），不读
            配置/协议、不解释 cap。

    Returns:
        :class:`V12EpisodeResult`。
    """
    actual_main_budget = (
        main_budget
        if main_budget is not None
        else prep.budget.legacy_early_max_steps
    )
    return _unreachable_result(
        config=prep.config,
        bundle=prep.bundle,
        execution=prep.execution,
        backend=prep.backend,
        p0=prep.p0,
        v0=prep.v0,
        rng=prep.rng,
        target_center=prep.target_center,
        workspace_radius=prep.workspace_radius,
        # A-104/B-005：兼容旧测试的 SimpleNamespace 假 prep（无该字段→None）
        workspace_center=getattr(prep, "workspace_center", None),
        evaluation=evaluation,
        physics_snapshot=physics_snapshot,
        safety_evidence=safety_evidence,
        # B2/T7：早退路径同样把准备阶段冻结的目标输入投影进结果。
        objective_inputs=getattr(prep, "objective_inputs", None),
        objective_evidence=objective_evidence,
        run_metrics=run_metrics,
        main_budget=actual_main_budget,
    )


def build_ball_state_unavailable_result(
    prep: EpisodePreparation,
    *,
    safety_evidence: Mapping[str, Any] | None = None,
    run_metrics: Mapping[str, Any] | None = None,
    main_budget: int | None = None,
) -> V12EpisodeResult:
    """球状态未就绪（位置-only/首帧不可用）时的零执行结果（R1-02）。

    与 :func:`build_unreachable_result` 共用同一 metrics 字面量，但保留真实
    World 初态（``p0_real``/``v0_real``/``x0``）与已知安全事实，把
    ``unreachable`` 置 ``False``、``failure_reason`` 置
    ``ball_state_unavailable``：球状态还没就绪不等于规划判定球不可达。

    R3-04：安全证据由编排（execution）在调用本打包函数前显式产生并传入，
    本函数只消费快照、不触发观察器挂接/live 数据绑定/初态检查，也不反向
    import execution——结果打包保持无环境副作用。

    Args:
        prep: :func:`prepare_ball_state_unavailable` 产出的半可用准备。
        safety_evidence: 编排显式产生的零执行安全证据快照；``None`` 表示
            没有真实安全事实来源（如 RM65 或测试替身），按缺省如实保留，
            不伪造安全通过。
        run_metrics: 真实零执行事实（``stop_reason="no_ball"`` 等）；按
            白名单合并，不伪造轨迹/规划事实。
        main_budget: 本回合实际主段执行预算；缺省（``None``）时只投影
            ``prep.budget.legacy_early_max_steps``（历史早退报告值）。

    Returns:
        :class:`V12EpisodeResult`（零步、无轨迹、保留真实初始球/臂状态）。
    """
    actual_main_budget = (
        main_budget
        if main_budget is not None
        else prep.budget.legacy_early_max_steps
    )
    return _unreachable_result(
        config=prep.config,
        bundle=prep.bundle,
        execution=prep.execution,
        backend=prep.backend,
        p0=prep.p0_real,
        v0=prep.v0_real,
        rng=prep.rng,
        target_center=prep.target_center,
        workspace_radius=prep.workspace_radius,
        workspace_center=getattr(prep, "workspace_center", None),
        physics_snapshot=prep.physics_snapshot,
        safety_evidence=safety_evidence,
        ball_unreachable=False,
        unavailable_failure_reason="ball_state_unavailable",
        objective_inputs=getattr(prep, "objective_inputs", None),
        run_metrics=run_metrics,
        main_budget=actual_main_budget,
    )


def build_early_stop_result(
    prep: EpisodePreparation,
    *,
    cause: str,
    evaluation: dict[str, Any] | None = None,
    physics_snapshot: dict[str, Any] | None = None,
    evaluation_evidence: EvaluationEvidence | None = None,
    safety_evidence: Mapping[str, Any] | None = None,
    evaluation_skipped_reason: str | None = None,
    objective_evidence: Mapping[str, Any] | None = None,
    main_budget: int | None = None,
) -> V12EpisodeResult:
    """prepare 返回边界已到期/取消时构造共享早退结果（R3-05）。

    与 :func:`build_unreachable_result` 共用同一 metrics 字面量（零步数、
    空 history、prepare 已形成的初始位姿/来球快照），但把「未进入执行」的
    原因锁存为 ``timed_out``/``cancelled`` 终态事实而不是 ``ball_unreachable``，
    结果层因此归一为 ``status="error"`` 且带准确的 ``execution_outcome``。
    本路径不推进仿真、不启动求解器/保持，也不伪造轨迹与停止次数。

    Args:
        prep: 准备阶段结果；``hit_info`` 为 None 时保留 ``unreachable=True``
            事实，非 None 时写 ``unreachable=False``（已找到击球点但未执行）。
        cause: 终态原因，只接受 ``"timed_out"`` 或 ``"cancelled"``。
        evaluation: 评价结果；prepare 边界早退未执行协议，通常为 ``None``。
        physics_snapshot: 物理参数快照或 ``None``。
        evaluation_evidence: 评价证据（早退路径不采集）。
        safety_evidence: R1D 初始位形安全证据快照或 ``None``（RM65）。
        evaluation_skipped_reason: 评价协议存在但因早退跳过时写入 metrics
            顶层的原因（``wall_timeout``/``cancelled``）；``None`` 不写键。
        objective_evidence: 可选的目标/recorder 证据快照（JSON-safe 中性
            mapping）；``None``（默认）不写 ``objective`` 段，保持旧产物兼容。
        main_budget: 本回合实际主段执行预算；缺省（``None``）时只投影
            ``prep.budget.legacy_early_max_steps``（历史早退报告值）。

    Returns:
        :class:`V12EpisodeResult`。

    Raises:
        ValueError: ``cause`` 不在 ``{"timed_out", "cancelled"}`` 内。
    """
    if cause not in _EARLY_STOP_CAUSES:
        raise ValueError(
            "build_early_stop_result 只接受 timed_out/cancelled，"
            f"收到 {cause!r}"
        )
    actual_main_budget = (
        main_budget
        if main_budget is not None
        else prep.budget.legacy_early_max_steps
    )
    return _unreachable_result(
        config=prep.config,
        bundle=prep.bundle,
        execution=prep.execution,
        backend=prep.backend,
        p0=prep.p0,
        v0=prep.v0,
        rng=prep.rng,
        target_center=prep.target_center,
        workspace_radius=prep.workspace_radius,
        # A-104/B-005：兼容旧测试的 SimpleNamespace 假 prep（无该字段→None）
        workspace_center=getattr(prep, "workspace_center", None),
        evaluation=evaluation,
        physics_snapshot=physics_snapshot,
        evaluation_evidence=evaluation_evidence,
        safety_evidence=safety_evidence,
        early_stop_cause=cause,
        ball_unreachable=getattr(prep, "hit_info", None) is None,
        evaluation_skipped_reason=evaluation_skipped_reason,
        # B2/T7：提前返回（timed_out/cancelled）同样携带目标输入快照。
        objective_inputs=getattr(prep, "objective_inputs", None),
        objective_evidence=objective_evidence,
        main_budget=actual_main_budget,
    )


# ---------------------------------------------------------------------------
# 正常结果构造
# ---------------------------------------------------------------------------


def build_result(
    *,
    prep: EpisodePreparation,
    assembly: EpisodeAssembly,
    run_metrics: Mapping[str, Any],
    x_current: np.ndarray,
    t_total_start: float,
    t_mpc_end: float,
    post_hit_steps: int,
    post_hit_skipped_reason: str | None,
    dump_trajectory: Path | None,
    evaluation: dict[str, Any] | None = None,
    physics_snapshot: dict[str, Any] | None = None,
    evaluation_evidence: EvaluationEvidence | None = None,
    safety_evidence: Mapping[str, Any] | None = None,
    objective_evidence: Mapping[str, Any] | None = None,
    main_budget: int | None = None,
) -> V12EpisodeResult:
    """把运行期事实汇总为 ``V12EpisodeResult``（旧 L1033-1150 语义）。

    指标键集合、数值口径、R1D artifact 子结构与轨迹落盘条件全部逐字保持；
    本函数不推进仿真，只读 ``SimComponent`` 的 history 与接触事实。

    行数说明（contracts §1.7）：约 370 行，主体是一段必须逐字保持的 metrics
    字面量（40+ 键）与拍心轨迹重建。把键集合抽成 helper 会退化为 40 参数的
    转发层且更容易与旧 schema 漂移；可独立判定的纯函数已抽到模块级
    （``_resolve_failure_reason``、``_serialize_hit_window``、
    ``_r1d_artifact_metadata``、``_unreachable_result`` 等）。

    Args:
        prep: 准备阶段结果（配置/初态/击打事实）。
        assembly: 组装阶段结果（MPC/执行组件/recorder/后端）。
        run_metrics: ``EpisodeRunner.run`` 的返回指标。
        x_current: 击打后阶段结束时的臂状态副本。
        t_total_start: 主运行段起点 ``perf_counter``。
        t_mpc_end: 主运行段终点 ``perf_counter``。
        post_hit_steps: 击打后实际执行步数。
        post_hit_skipped_reason: 跳过原因或 ``None``。
        dump_trajectory: 轨迹落盘路径或 ``None``。
        evaluation: 评价协议评分或 ``None``。
        physics_snapshot: 物理参数快照或 ``None``。
        evaluation_evidence: 评价证据或 ``None``。
        safety_evidence: 单源安全证据快照（S3 字段）或 ``None``（RM65/旧调用）；
            仅写入 metrics 顶层，不改变既有数值/数组字段。
        objective_evidence: 可选的目标/recorder 证据快照（JSON-safe 中性
            mapping，T8）；非 ``None`` 时冻结为 ``metrics["objective"]``，
            由产物 writer 透传为可选顶层字段；``None``（默认）不写键，保持
            旧产物字节不变。
        main_budget: 本回合实际主段执行预算（评价回合为 min(B,T)）；缺省
            （``None``）时仍投影 ``prep.total_steps``（旧直接调用合同），
            不改读预算记录的主段字段。

    Returns:
        :class:`V12EpisodeResult`。
    """
    config = prep.config
    bundle = prep.bundle
    execution = prep.execution
    sim_component = assembly.sim_component
    recorder = assembly.recorder
    robot_id = prep.robot_id
    dt = prep.dt
    total_steps = prep.total_steps
    k_hit_total = int(prep.k_hit_total)
    p_hit = prep.p_hit
    v_ball_hit = prep.v_ball_hit
    n_des_single = prep.n_des_single
    d_follow = prep.d_follow
    hit_direction_source = prep.hit_direction_source
    v_hit_at_contact = prep.v_hit_at_contact
    ablation_mode = prep.ablation_mode
    shoulder_pos = prep.shoulder_pos
    shoulder_pos_source = prep.shoulder_pos_source
    workspace_center = getattr(prep, "workspace_center", None)
    p_racket_init = prep.p_racket_init
    p0 = prep.p0
    v0 = prep.v0
    p0_real = prep.p0_real
    v0_real = prep.v0_real
    ball_speed_perturb_value = prep.ball_speed_perturb_value
    always_collision_value = prep.always_collision_value
    hit_window = prep.hit_window
    backend = assembly.backend
    ball_radius = assembly.ball_radius
    racket_radius = assembly.racket_radius
    proximity_margin = assembly.proximity_margin
    ball_unreachable = bool(assembly.mpc.ball_unreachable)

    t_total = time.perf_counter() - t_total_start
    t_mpc = t_mpc_end - t_total_start

    X_history = [np.asarray(x, dtype=np.float64) for x in sim_component.X_history]
    U_history = [np.asarray(u, dtype=np.float64) for u in sim_component.U_history]
    ball_pos_history = [
        np.asarray(x, dtype=np.float64) for x in sim_component.ball_pos_history
    ]

    p_ee_at_hit = sim_component.p_ee_at_hit
    ball_pos_at_hit = sim_component.ball_pos_at_hit
    if p_ee_at_hit is not None:
        p_ee_final = np.asarray(p_ee_at_hit, dtype=np.float64).copy()
    else:
        execution.set_arm_state(x_current)
        execution.update_kinematics()
        p_ee_final = np.asarray(execution.get_ee_pos(), dtype=np.float64).copy()
    v_ee_final = np.asarray(execution.get_ee_vel(), dtype=np.float64).copy()

    pos_error_plan = float(np.linalg.norm(p_ee_final - p_hit))
    if ball_pos_at_hit is not None:
        pos_error = float(np.linalg.norm(p_ee_final - ball_pos_at_hit))
    else:
        pos_error = pos_error_plan
    vel_error = float(np.linalg.norm(v_ee_final - v_hit_at_contact))

    d_arr = np.asarray(sim_component.distances_history, dtype=np.float64)
    min_dist = float(np.min(d_arr)) if d_arr.size else float("inf")
    ball_near_duration = int(np.sum(np.asarray(
        sim_component.ball_near_history, dtype=bool,
    )))
    ball_near_ms = ball_near_duration * dt * 1000
    tube_ready_duration = int(np.sum(np.asarray(
        sim_component.tube_ready_history, dtype=bool,
    )))
    tube_ready_ms = tube_ready_duration * dt * 1000

    hit_step = int(sim_component.hit_step)
    if p_ee_at_hit is not None and hit_step >= 0:
        hit_time_error = abs(hit_step * dt - k_hit_total * dt) * 1000
        hit_position_error = (
            float(np.linalg.norm(
                np.asarray(p_ee_at_hit, dtype=np.float64)
                - np.asarray(ball_pos_at_hit, dtype=np.float64)
            ))
            if ball_pos_at_hit is not None
            else float(np.linalg.norm(
                np.asarray(p_ee_at_hit, dtype=np.float64) - p_hit
            ))
        )
    else:
        hit_time_error = 0.0
        hit_position_error = pos_error

    active_contact = bool(sim_component.active_contact)
    passive_contact = bool(sim_component.passive_contact)
    hit_type_en = "active" if active_contact else (
        "passive" if passive_contact else "miss"
    )
    v_racket_at_hit_val = (
        float(sim_component.v_ee_at_hit)
        if sim_component.v_ee_at_hit is not None else 0.0
    )

    # 拍心位置轨迹（旧 L1160-1169：reset 后逐帧 set_arm_state 取 FK）
    bundle.reset()
    if robot_id == "rm65":
        _set_rm65_left_arm(execution, np.asarray(INIT_Q_LEFT, dtype=np.float64))
    execution.update_kinematics()
    racket_pos_list: list[np.ndarray] = []
    for state in X_history:
        execution.set_arm_state(state)
        racket_pos_list.append(
            np.asarray(execution.get_ee_pos(), dtype=np.float64).copy()
        )
    racket_pos_arr = (
        np.asarray(racket_pos_list, dtype=np.float64)
        if racket_pos_list else np.zeros((0, 3))
    )

    X_arr = np.asarray(X_history, dtype=np.float64)
    U_arr = (
        np.asarray(U_history, dtype=np.float64)
        if U_history else np.zeros((0, int(execution.NU)))
    )
    ball_pos_arr = np.asarray(ball_pos_history, dtype=np.float64)
    # R07：球速度与位置必须逐帧对齐（同一长度），不静默补齐。
    ball_vel_list = [
        np.asarray(v, dtype=np.float64) for v in sim_component.ball_vel_history
    ]
    if len(ball_vel_list) != len(ball_pos_history):
        raise ValueError(
            "ball_vel_history 与 ball_pos_history 长度不一致："
            f"{len(ball_vel_list)} != {len(ball_pos_history)}"
        )
    ball_vel_arr = np.asarray(ball_vel_list, dtype=np.float64)
    time_arr = np.arange(X_arr.shape[0], dtype=np.float64) * dt

    # R08：终止原因优先于 mpc_done —— 安全拒绝/不可达不能被 done 掩盖。
    # S3/S5：先把安全证据 + run_metrics 归一为运行状态，再以其规范化后的
    # 停止原因参与 failure_reason 判定（观测类安全失败优先于 legacy 口径）。
    execution_status = finalize_execution_status(
        run_metrics, safety_evidence=safety_evidence,
    )
    failure_reason = _resolve_failure_reason(
        run_metrics=run_metrics,
        ball_unreachable=ball_unreachable,
        stop_reason=str(run_metrics.get("stop_reason") or "") or None,
        execution_stop_reason=execution_status["execution_stop_reason"],
        active_contact=bool(sim_component.active_contact),
    )

    # R4-01：观测异常回合保留已执行帧，但缺失的球速不能伪装成真实采样。
    # 在结果构造阶段把 NaN 替换为显式零占位，并记录 incomplete_reasons /
    # incomplete_frames 供 JSON 产物核验；未观测值不得被读取方当作实测值。
    incomplete_reasons: list[str] = []
    incomplete_frames: list[int] = []
    observation_error_fact = str(run_metrics.get("observation_error") or "") or (
        "observation_error"
        if str(execution_status.get("execution_stop_reason") or "") == "observation_error"
        else ""
    )
    if observation_error_fact:
        finite_mask = np.asarray(np.isfinite(ball_vel_arr).all(axis=1), dtype=bool)
        bad_frames = np.flatnonzero(~finite_mask)
        if bad_frames.size:
            incomplete_reasons = ["observation_error"]
            incomplete_frames = [int(i) for i in bad_frames]
            ball_vel_arr = np.where(finite_mask[:, None], ball_vel_arr, 0.0)

    metrics: dict[str, Any] = {
        "total_steps": int(run_metrics.get("total_steps", 0)),
        "safe_steps": int(run_metrics.get("safe_steps", 0)),
        "mpc_done": bool(run_metrics.get("mpc_done", False)),
        "stop_reason": str(run_metrics.get("stop_reason") or "") or None,
        "unsafe": bool(run_metrics.get("unsafe", False)),
        "first_plan_ms": float(run_metrics.get("first_plan_ms", 0.0)),
        "wall_time_s": float(t_total),
        "observation_error": (
            str(run_metrics.get("observation_error"))
            if run_metrics.get("observation_error") is not None
            else None
        ),
        "mpc_time_s": float(t_mpc),
        "phase_timings": {
            "total_s": float(t_total),
            "mpc_s": float(t_mpc),
        },
        "backend": dict(backend),
        "failure_reason": failure_reason,
        "ablation_mode": ablation_mode,
        "is_position_mode": prep.is_position_mode,
        "n_mpc_steps": len(U_arr),
        "min_dist": min_dist,
        "max_qdot_ratio": float(sim_component.max_qdot_ratio),
        "max_tcp_speed": float(sim_component.max_tcp_speed),
        "max_racket_face_speed": float(sim_component.max_racket_face_speed),
        "ball_near_ms": float(ball_near_ms),
        "tube_ready_ms": float(tube_ready_ms),
        "hit_time_error_ms": float(hit_time_error),
        "hit_position_error": float(hit_position_error),
        "pos_error": float(pos_error),
        "pos_error_plan": float(pos_error_plan),
        "vel_error": float(vel_error),
        "v_racket_at_hit": float(v_racket_at_hit_val),
        "k_hit": int(k_hit_total),
        "p_hit": p_hit.tolist(),
        "v_hit_at_contact": v_hit_at_contact.tolist(),
        # 固定击打方向的实际生效值（单位向量）与来源；非 fixed 时 direction
        # 为来球反方向、来源为 "reflect"。只新增键，不改必需字段。
        "hit_direction": np.asarray(d_follow, dtype=np.float64).tolist(),
        "hit_direction_source": hit_direction_source,
        "v_ball_hit": v_ball_hit.tolist(),
        "n_des": n_des_single.tolist(),
        "p_ee_final": p_ee_final.tolist(),
        "p_racket_init": p_racket_init.tolist(),
        "post_hit_steps": int(post_hit_steps),
        "post_hit_skipped_reason": post_hit_skipped_reason,
        "runtime_overrides": dict(config.runtime_overrides),
        "ball_speed_perturb_pct": ball_speed_perturb_value,
        "always_collision": always_collision_value,
        "unreachable": False,
        # 球自由关节地址来自 bundle（R1D：qpos0-6/qvel0-5；RM65：12），
        # 供产物/报告校验收录是否按名映射而非截断为 RM65 布局。
        "ball_qpos_start": int(bundle._ball_qpos_start),
        "ball_qvel_start": int(bundle._ball_qvel_start),
        "shoulder_pos": np.asarray(shoulder_pos, dtype=np.float64).tolist(),
        "shoulder_pos_source": shoulder_pos_source,
        "proximity": {
            "ball_radius": float(ball_radius),
            "racket_radius": float(racket_radius),
            "proximity_margin": float(proximity_margin),
            "ball_near_threshold": float(
                ball_radius + racket_radius + proximity_margin
            ),
        },
        "histories": {
            "distances": [float(x) for x in sim_component.distances_history],
            "normal_align": [float(x) for x in sim_component.normal_align_history],
            "ball_near": [bool(x) for x in sim_component.ball_near_history],
            "tube_ready": [bool(x) for x in sim_component.tube_ready_history],
            "pos_error": [float(x) for x in sim_component.pos_error_history],
        },
        "hit_window": _serialize_hit_window(hit_window),
        "solver_config": dict(config.solver_config),
        "serve": {
            "mode": str(prep.serve_cfg.get("mode")),
            "ball_speed": prep.serve_cfg.get("ball_speed"),
            "p0": p0.tolist(),
            "v0": v0.tolist(),
        },
        "convergence": dict(run_metrics.get("convergence", {}) or {}),
    }

    # A-002/A-105：有效物理身份（P3 覆盖后以快照为准；缺失不写键）与
    # 评价协议契约版本（从 evaluation/run_metrics 取，缺失不写）。
    physics_identity = _physics_identity_from_snapshot(physics_snapshot)
    if physics_identity is None:
        bundle_identity = getattr(bundle, "physics_identity", None)
        if isinstance(bundle_identity, Mapping):
            physics_identity = dict(bundle_identity)
    if physics_identity is not None:
        metrics["physics_identity"] = physics_identity
    contract_version = _evaluation_contract_version(evaluation, run_metrics)
    if contract_version is not None:
        metrics["evaluation_contract_version"] = contract_version

    # T6（R8 批准的最小集成）：把 SimComponent 在真实物理步采集的球—拍
    # 接触事件与新旧命中口径放入 result.metrics，供产物 writer 使用。
    # 只新增键，不改管线顺序/数值/筛选；旧 metric 键逐字不变。
    metrics.update(sim_component.contact_summary())
    if incomplete_reasons:
        # 显式不完整标记：写入者据此落盘失败/不完整回合，而不是伪装完成采样。
        metrics["incomplete_reasons"] = incomplete_reasons
        metrics["incomplete_frames"] = incomplete_frames

    # S11/C-002：超时/取消/规划失败只在事实存在时提升到顶层 metrics，让
    # _inject_execution_status 与最终产物看到同一份输入；正常路径键集不变。
    # R1-04：运行终态事实必须**完整**保留（execution_stop_reason / error 等）。
    # 否则 ``_inject_execution_status`` 只能从投影后的 metrics 再次归一化，
    # 真实停止原因（如 RM65 ``x_wall_violation``、planning/planner 错误）会在
    # 投影中丢失，被二次归一成 completed/ok，而 failure_reason 却仍是失败值。
    if run_metrics.get("execution_stop_reason") is not None:
        metrics["execution_stop_reason"] = run_metrics["execution_stop_reason"]
    if bool(run_metrics.get("timed_out", False)):
        metrics["timed_out"] = True
    if bool(run_metrics.get("cancelled", False)):
        metrics["cancelled"] = True
    if bool(run_metrics.get("planning_failed", False)):
        metrics["planning_failed"] = True
    if run_metrics.get("planner_error") is not None:
        metrics["planner_error"] = run_metrics["planner_error"]
    if run_metrics.get("error") is not None:
        metrics["error"] = run_metrics["error"]

    # R2-06：已知的紧急制动计数必须在注入执行状态前提升到投影 metrics 顶层。
    # ``_inject_execution_status`` 以投影后的 metrics 作为回退来源：若此处不
    # 提升，RM65（无观察器 → safety_evidence=None）会把 run_metrics 里真实
    # 存在的 0/正值重新解析成 None。单源语义：安全证据优先、其次 run_metrics
    # （两者是同一 safety 对象计数的别名，不相加）；未知保持 None，不补 0。
    emergency_stop_count = _resolve_emergency_stop_count(
        run_metrics, safety_evidence,
    )
    if emergency_stop_count is not None:
        metrics["emergency_stop_count"] = emergency_stop_count

    # S3/S5（B3）：安全证据与运行状态写入 metrics 顶层；safety_evidence 保留
    # 原始引用，未知值写 None 不伪造 0/false，旧键/数组不受影响。T8 目标证据
    # 非 None 时冻结为 metrics["objective"]（缺省不写键，旧产物字节不变）。
    _inject_execution_status(
        metrics,
        safety_evidence=safety_evidence,
        objective_evidence=objective_evidence,
    )

    # MC-11：把本回合安全停止次数与「评价被跳过」事实从运行指标投影到结果
    # metrics 顶层，供产物/worker completion 消费。缺失键不写、不伪造 0；
    # safety_stop_count 按「存在即 1 / max」聚合（证据与运行指标是同一事实
    # 的两个来源别名，绝不累加）。
    safety_stop_count = _aggregate_safety_stop_count(
        run_metrics, metrics.get("safety_evidence"),
    )
    if safety_stop_count is not None:
        metrics["safety_stop_count"] = safety_stop_count
    evaluation_skipped_reason = run_metrics.get("evaluation_skipped_reason")
    if evaluation_skipped_reason is not None:
        metrics["evaluation_skipped_reason"] = str(evaluation_skipped_reason)

    if robot_id != "rm65":
        side = str(bundle.joint_names[0]).split("_", 1)[0]
        artifact = _r1d_artifact_metadata(
            config,
            bundle,
            side=side,
            joint_names=tuple(bundle.joint_names),
            ball_initial=(p0_real, v0_real),
            backend=backend,
            workspace_center=workspace_center,
        )
        artifact.update(
            episode={
                "max_steps": (
                    int(main_budget)
                    if main_budget is not None
                    else int(total_steps)
                ),
                "total_steps": int(run_metrics.get("total_steps", 0)),
                "safe_steps": int(run_metrics.get("safe_steps", 0)),
                "mpc_done": bool(run_metrics.get("mpc_done", False)),
                "first_plan_ms": float(run_metrics.get("first_plan_ms", 0.0)),
                "wall_time_s": float(t_total),
                "failure_reason": failure_reason,
                "stop_reason": str(run_metrics.get("stop_reason") or "") or None,
                "unsafe": bool(run_metrics.get("unsafe", False)),
            },
            hit={
                "type": hit_type_en,
                "step": int(hit_step),
                "time_s": float(hit_step * dt) if hit_step >= 0 else None,
                # 旧 ``r1d_runner`` 兼容投影：at-hit 拍面速度取首个球拍
                # 接触事件的真实速度事实（``SimComponent.v_ee_at_hit``），
                # 不得用全回合最大值（max 保留在 metrics.max_racket_face_speed）。
                "racket_face_speed": (
                    float(sim_component.v_ee_at_hit)
                    if hit_step >= 0
                    and sim_component.v_ee_at_hit is not None
                    else None
                ),
                "p_ee_at_hit": (
                    None if p_ee_at_hit is None
                    else np.asarray(p_ee_at_hit, dtype=np.float64).tolist()
                ),
                "ball_pos_at_hit": (
                    None if ball_pos_at_hit is None
                    else np.asarray(ball_pos_at_hit, dtype=np.float64).tolist()
                ),
                "ball_out_speed": (
                    None if sim_component.ball_out_speed is None
                    else float(sim_component.ball_out_speed)
                ),
                "ball_out_vy": (
                    None if sim_component.ball_out_vy is None
                    else float(sim_component.ball_out_vy)
                ),
                "message": classify_hit_result(
                    active_contact,
                    passive_contact,
                    pos_error,
                    robot_name="R1-A7-D",
                ),
            },
            metrics={
                "n_mpc_steps": len(U_arr),
                "min_dist": None if not np.isfinite(min_dist) else float(min_dist),
                "max_qdot_ratio": float(sim_component.max_qdot_ratio),
                "max_tcp_speed": float(sim_component.max_tcp_speed),
                "max_racket_face_speed": float(
                    sim_component.max_racket_face_speed
                ),
                "active_contact": active_contact,
                "passive_contact": passive_contact,
            },
        )
        metrics["r1d_artifact"] = artifact

    # ── 12. 轨迹落盘（旧 L1137-1150；仅 dump 路径，eph 产物仍由脚本/T6 写）
    if recorder is not None and dump_trajectory is not None:
        # 注意：这里只追加 ``post_hit_steps`` 的实际值，不追加
        # ``post_hit_skipped_reason`` —— 后者已进 result.metrics，而
        # recorder 的 metadata 是 T0 逐位基线的组成部分，正常路径必须
        # 与其逐字节一致（R01 只截断异常路径，正常路径行为不变）。
        recorder._metadata.update({
            "hit_type": hit_type_en,
            "pos_error": float(pos_error),
            "hit_step": int(hit_step),
            "post_hit_steps": int(post_hit_steps),
        })
        # MC-10：落盘前按「实际被记录的物理步集合」fail-closed 校验帧数。
        # 记录器只记录主循环完整返回的 execute 步（E == total_steps，含执行
        # 侧停止步）与打后段 post-hit 步（P == post_hit_steps）；
        # 评价 recovery 保持步按设计不进记录器。基准以
        # S2 交接合同的计数关系为准：observed = E + P，expected 直接由
        # run_metrics["total_steps"] + post_hit_steps 计算，不用含初始帧的
        # X/U 历史长度推算。少帧/多帧在 save 之前抛错，天然不留半份 NPZ；
        # 正常路径的数值、metadata 键序与 save 参数保持不变。
        observed_frames = len(recorder.to_trajectory().q_actual)
        expected_frames = int(run_metrics.get("total_steps", 0)) + int(
            post_hit_steps
        )
        if observed_frames != expected_frames:
            raise ValueError(
                "recorder 帧数与实际被记录的物理步数不一致："
                f"observed={observed_frames} expected={expected_frames}"
            )
        recorder.save(Path(dump_trajectory), hit_step=int(hit_step))

    # S4/S5：感知模式首输入溯源沿既有 metrics 输出（sample_id/observed_at/
    # state_at/source 与就绪时刻）。真值路径不写这两个键，返回键集合与旧
    # 产物保持逐字兼容；旧产物读取方不需要猜测来源。
    if "initial_ball_estimate" in run_metrics:
        metrics["initial_ball_estimate"] = dict(
            run_metrics["initial_ball_estimate"]
        )
    if "timing_initial_estimate" in run_metrics:
        metrics["timing_initial_estimate"] = dict(
            run_metrics["timing_initial_estimate"]
        )

    return V12EpisodeResult(
        config=config,
        robot_id=robot_id,
        mode=str(config.actuator_mode),
        joint_names=tuple(str(name) for name in bundle.joint_names),
        dt=dt,
        racket_id=(None if bundle.racket is None else str(bundle.racket.racket_id)),
        X=X_arr,
        U=U_arr,
        ball_pos=ball_pos_arr,
        ball_vel=ball_vel_arr,
        time=time_arr,
        racket_pos=racket_pos_arr,
        hit_type=hit_type_en,
        hit_step=hit_step,
        active_contact=active_contact,
        passive_contact=passive_contact,
        v_ee_at_hit=(
            None if sim_component.v_ee_at_hit is None
            else float(sim_component.v_ee_at_hit)
        ),
        p_ee_at_hit=(
            None if p_ee_at_hit is None
            else np.asarray(p_ee_at_hit, dtype=np.float64).copy()
        ),
        ball_pos_at_hit=(
            None if ball_pos_at_hit is None
            else np.asarray(ball_pos_at_hit, dtype=np.float64).copy()
        ),
        ball_out_speed=(
            None if sim_component.ball_out_speed is None
            else float(sim_component.ball_out_speed)
        ),
        ball_out_vy=(
            None if sim_component.ball_out_vy is None
            else float(sim_component.ball_out_vy)
        ),
        metrics=metrics,
        model_dependency_manifest=_model_dependency_manifest(bundle),
        evaluation=evaluation,
        physics_snapshot=physics_snapshot,
        evaluation_evidence=evaluation_evidence,
        # B2/T7：正常结果把准备阶段冻结的目标输入投影为产物中性快照。
        input_snapshots=objective_inputs_to_artifact_snapshots(
            getattr(prep, "objective_inputs", None)
        ),
    )
