"""R1D 调参 attempt 证据的只读回放重建（PT-R5-01）。

本模块消费 T2 worker 落盘的 ``completion.json`` / ``physics_snapshot.json`` /
``trajectory.npz`` 与 attempt 内 ``v12_episode/`` 的 v2 产物，基于既有
``load_episode_artifacts`` / ``build_replay_bundle`` 从**保存的**解析配置、输入
快照与模型依赖闭包重建 ``ResolvedV12Config`` / ``V12RobotBundle``，再按
``physics_snapshot.json`` 恢复执行侧物理参数。

**不读原输入**：不按 ``task.argv`` 重读原 robot/runtime/racket YAML，也不从
``REPO_ROOT`` 重读原模型；v2 快照（模型 XML 与外部资产闭包）是唯一重建来源。

职责边界（硬约束）：

- **只重建与校验，不重新积分**：不执行回合、不 ``mj_step``、不宣称逐位复现；
  科学终态比较留在脚本/上层边界。
- **执行侧按保存的绝对物理值恢复**：从 ``physics_snapshot.json`` 的 ``execution``
  段直接写回 ``dof_damping`` / ``dof_armature`` / ``racket_body_mass`` /
  ``racket_body_inertia``，随后通过唯一入口 ``refresh_model_constants`` 刷新一次派生量；
  **不再次乘 scale**，**不读取漂移后的运行期默认值**。
- **规划侧保持标称模型**：不写任何恢复系数；只校验保存快照的 ``planning`` 段与重建结果一致。
- **import 期无副作用**：模块顶层不加载模型、不启动仿真、不写文件；重型依赖在函数内延迟导入。
- **依赖方向**：``src`` 不得 import ``scripts``；本模块位于 ``scripts`` 层，可 import ``src``。
- **旧 attempt 显式拒绝**：``<attempt>/v12_episode/`` 是 v2 产物边界；没有该目录的
  旧 attempt 直接报错，绝不回退读取原输入伪装成功（legacy 边界见错误信息）。
- **校验路径即消费路径**：completion 中 v2 JSON/NPZ/snapshot 的已校验路径必须与
  固定布局 ``<attempt>/v12_episode/`` 的真实消费路径一致，否则在模型构建前拒绝；
  不允许“校验一份副本、消费另一份被替换文件”。

命令行入口（只读，不写 attempt 目录）::

    python scripts/exp/tuning_replay.py --attempt-dir <root>/raw/<task_id>/attempt-0001
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from src.sim.artifacts.consumer_io import open_consumer_artifacts

if TYPE_CHECKING:
    from scripts.exp.r1d_tuning_schema import AttemptResult, CampaignConfig, TaskSpec
    from src.sim.configuration.types import ResolvedV12Config
    from src.sim.episode.physics import PhysicsOverride
    from src.sim.v12_robot_adapter import V12RobotBundle

LOGGER = logging.getLogger(__name__)

#: worktree 仓库根（``scripts/exp/tuning_replay.py`` 上溯三级）。
REPO_ROOT = Path(__file__).resolve().parents[2]

_ATTEMPT_DIR_PATTERN = re.compile(r"^attempt-(\d+)$")
_COMPLETION_NAME = "completion.json"
_PHYSICS_NAME = "physics_snapshot.json"
_TRAJECTORY_NAME = "trajectory.npz"
_RAW_DIR_NAME = "raw"

#: v2 产物边界：attempt 内子目录 + 固定文件名（既有 v12 artifacts 约定）。
_V12_EPISODE_DIR_NAME = "v12_episode"
_V12_JSON_NAME = "v12_episode.json"
_V12_NPZ_NAME = "v12_episode.npz"
_V12_SNAPSHOT_MANIFEST = Path("snapshot") / "manifest.json"

#: completion 中 v2 三件产物的 artifact 名 → 固定布局（attempt 内）消费路径。
#: 回放真实消费入口固定读取 ``attempt/v12_episode/``，completion 记录的已校验
#: 路径必须与这里一致，否则会“校验一份副本、消费另一份文件”（见 F-SP01）。
_V2_CONSUMED_ARTIFACTS: dict[str, Path] = {
    "v12_episode": Path(_V12_JSON_NAME),
    "v12_episode_npz": Path(_V12_NPZ_NAME),
    "v12_episode_snapshot": _V12_SNAPSHOT_MANIFEST,
}

#: 物理快照每个模型段的旧版必填键（T7 起即存在）。
LEGACY_SECTION_KEYS = (
    "dof_damping",
    "dof_armature",
    "racket_body_mass",
    "racket_body_inertia",
)

#: 物理快照派生量键（落盘后校验刷新结果；旧快照可能缺失）。
DERIVED_SECTION_KEYS = (
    "racket_body_subtreemass",
    "racket_body_invweight0",
    "dof_M0",
    "dof_invweight0",
)

_REQUIRED_SNAPSHOT_KEYS = ("execution", "planning")
_METADATA_IDENTITY_FIELDS = ("mode", "candidate_id", "case_id", "physics_condition_id")


class TuningReplayError(RuntimeError):
    """attempt 证据回放重建/校验失败（输入不完整、摘要漂移或身份不符）。"""


class TuningReplayGenerationError(TuningReplayError, ValueError):
    """分次读取 v2 产物时发现代际（generation）变化：拒绝旧数组配新模型。"""


@dataclasses.dataclass(frozen=True)
class TuningReplay:
    """一次 attempt 的回放重建结果。

    回放不写 attempt/campaign 目录、不修改既有产物；但重建模型时可能把 v2
    快照中的模型依赖文件物化到进程临时目录（随重建 ``bundle`` 生命周期清理）。

    Attributes:
        attempt_dir: 已解析的 attempt 绝对目录。
        campaign_root: 由 attempt 路径反推的 campaign 根目录。
        campaign: 从 ``campaign_root/config.yaml`` 恢复的冻结配置。
        task: 在 campaign 任务清单中唯一定位的冻结任务。
        physics_override: 由任务身份恢复的 P3 物理覆盖条件。
        config: 由保存的 v2 payload ``config`` 段经 ``config_from_dict`` 恢复的解析后配置；
            ``task.argv`` 只用于身份/证据核对，不用于重读原 YAML。
        bundle: 重建并恢复保存物理参数后的 V12 机器人。
        completion: attempt 的 ``AttemptResult``（已校验 schema/身份/artifacts 摘要）。
        physics_snapshot: 已校验自摘要的物理快照字典。
        trajectory: 若存在 ``trajectory.npz`` 则为其数组字典，否则 ``None``。
        model_dependency_source: 模型依赖闭包校验来源：存在冻结记录时为 ``freeze``；
            无冻结记录时仅 P0 任务可用 ``v2_manifest``（其他阶段直接报错）。
        summary: 供 CLI/报告使用的重建摘要。
    """

    attempt_dir: Path
    campaign_root: Path
    campaign: CampaignConfig
    task: TaskSpec
    physics_override: PhysicsOverride
    config: ResolvedV12Config
    bundle: V12RobotBundle
    completion: AttemptResult
    physics_snapshot: dict[str, Any]
    trajectory: dict[str, np.ndarray] | None
    model_dependency_source: str
    summary: dict[str, Any]

    @property
    def frame_count(self) -> int | None:
        """返回 trajectory 帧数（无 trajectory 时为 ``None``）。"""
        if self.trajectory is None:
            return None
        return int(self.trajectory["time"].shape[0])

    @property
    def dt(self) -> float:
        """返回重建配置的仿真步长。"""
        return float(self.config.dt)


# ---------------------------------------------------------------------------
# 模块装载与基础工具
# ---------------------------------------------------------------------------


def _ensure_repo_root_on_path() -> None:
    """确保 worktree 根在 ``sys.path`` 中（支持直接脚本方式运行）。"""
    root = str(REPO_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _load_scripts_modules() -> SimpleNamespace:
    """延迟导入 scripts/schema/gates/worker，避免 import 期加载 MuJoCo。"""
    _ensure_repo_root_on_path()
    from scripts.exp import _run_r1d_tuning_episode as worker
    from scripts.exp import r1d_tuning_cases as cases
    from scripts.exp import r1d_tuning_gates as gates
    from scripts.exp import r1d_tuning_schema as schema

    return SimpleNamespace(
        worker=worker,
        cases=cases,
        gates=gates,
        schema=schema,
    )


def _read_json_file(path: Path, *, label: str) -> Any:
    """读取并解析 JSON 文件（解析失败转为回放错误）。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TuningReplayError(f"{label} 无法解析：{path}：{exc}") from exc


def _resolve_attempt_dir(attempt_dir: Path | str) -> tuple[Path, str, Path]:
    """校验 ``<root>/raw/<task_id>/attempt-XXXX`` 结构并返回绝对路径。

    Returns:
        ``(attempt_dir, task_id, campaign_root)`` 三元组，均为绝对路径。
    """
    path = Path(attempt_dir)
    if not path.is_dir():
        raise TuningReplayError(f"attempt 目录不存在或不是目录：{path}")
    match = _ATTEMPT_DIR_PATTERN.fullmatch(path.name)
    if match is None or int(match.group(1)) <= 0:
        raise TuningReplayError(
            f"attempt 目录名必须为 attempt-<正整数>：{path.name!r}"
        )
    task_dir = path.parent
    raw_dir = task_dir.parent
    if raw_dir.name != _RAW_DIR_NAME:
        raise TuningReplayError(
            f"attempt 目录必须位于 <campaign_root>/raw/<task_id>/：{path}"
        )
    root = raw_dir.parent
    if not root.is_dir():
        raise TuningReplayError(f"campaign 根目录不存在：{root}")
    return path.resolve(), task_dir.name, root.resolve()


def _load_completion(schema: Any, attempt_dir: Path) -> AttemptResult:
    """读取并校验 ``completion.json``（schema/状态/attempt 命名）。"""
    path = attempt_dir / _COMPLETION_NAME
    if not path.is_file():
        raise TuningReplayError(f"attempt 缺少 {_COMPLETION_NAME}：{path}")
    try:
        completion = schema.AttemptResult.load(path)
    except (OSError, ValueError, TypeError) as exc:
        raise TuningReplayError(
            f"{_COMPLETION_NAME} 无法按 AttemptResult 校验：{path}：{exc}"
        ) from exc
    if completion.attempt_id != attempt_dir.name:
        raise TuningReplayError(
            "completion.attempt_id 与目录名不一致："
            f"{completion.attempt_id!r} != {attempt_dir.name!r}"
        )
    return completion


def _verify_completion_metadata(
    completion: AttemptResult, task: TaskSpec
) -> None:
    """复核 completion.execution_metadata 中与任务身份相关的字段。"""
    metadata = completion.execution_metadata
    if not isinstance(metadata, Mapping):
        return
    for field in _METADATA_IDENTITY_FIELDS:
        if field not in metadata:
            continue
        actual = metadata[field]
        expected = getattr(task, field)
        if str(actual) != str(expected):
            raise TuningReplayError(
                f"completion.execution_metadata.{field} 与任务不一致："
                f"{actual!r} != {expected!r}"
            )


def _resolve_artifact_path(attempt_dir: Path, relative: str) -> Path:
    """把 completion 中的相对 artifact 路径安全解析到 attempt 目录内。"""
    if not str(relative).strip():
        raise TuningReplayError("completion artifact 的 path 不能为空")
    rel_path = Path(str(relative))
    if rel_path.is_absolute():
        raise TuningReplayError(
            f"completion artifact 必须使用 attempt 相对路径：{relative!r}"
        )
    resolved = (attempt_dir / rel_path).resolve()
    attempt_root = attempt_dir.resolve()
    if resolved != attempt_root and attempt_root not in resolved.parents:
        raise TuningReplayError(
            f"completion artifact 路径越出 attempt 目录：{relative!r}"
        )
    return resolved


def _verify_artifacts(
    attempt_dir: Path, completion: AttemptResult, schema: Any
) -> dict[str, dict[str, Any]]:
    """逐项复核 completion.artifacts 的文件存在性、sha256 与大小。"""
    if not completion.artifacts:
        raise TuningReplayError(
            "completion.json 未记录任何 artifacts，无法离线重建回放"
        )
    verified: dict[str, dict[str, Any]] = {}
    for name, entry in completion.artifacts.items():
        if not isinstance(name, str) or not name:
            raise TuningReplayError(f"completion artifact 名称非法：{name!r}")
        if not isinstance(entry, Mapping):
            raise TuningReplayError(
                f"completion artifact {name!r} 条目必须是 JSON 对象：{entry!r}"
            )
        relative = entry.get("path")
        expected_sha = entry.get("sha256")
        expected_size = entry.get("size")
        for field, value in (
            ("path", relative),
            ("sha256", expected_sha),
            ("size", expected_size),
        ):
            if value is None or (isinstance(value, str) and not value.strip()):
                raise TuningReplayError(
                    f"completion artifact {name!r} 缺少 {field}"
                )
        resolved = _resolve_artifact_path(attempt_dir, str(relative))
        if not resolved.is_file():
            raise TuningReplayError(
                f"completion artifact {name!r} 文件缺失：{resolved}"
            )
        try:
            actual_sha = str(schema.sha256_file(resolved))
            actual_size = int(resolved.stat().st_size)
        except OSError as exc:
            raise TuningReplayError(
                f"completion artifact {name!r} 无法读取：{resolved}：{exc}"
            ) from exc
        if actual_sha.lower() != str(expected_sha).lower():
            raise TuningReplayError(
                f"completion artifact {name!r} 摘要不一致："
                f"{actual_sha} != {expected_sha}"
            )
        try:
            expected_size_int = int(expected_size)
        except (TypeError, ValueError) as exc:
            raise TuningReplayError(
                f"completion artifact {name!r} 的 size 不是整数：{expected_size!r}"
            ) from exc
        if actual_size != expected_size_int:
            raise TuningReplayError(
                f"completion artifact {name!r} 大小不一致："
                f"{actual_size} != {expected_size_int}"
            )
        verified[name] = {
            "path": resolved,
            "relative_path": Path(str(relative)).as_posix(),
            "sha256": actual_sha,
            "size": actual_size,
        }
    return verified


def _load_physics_snapshot(path: Path, schema: Any) -> dict[str, Any]:
    """读取物理快照并复核结构、schema 与每段自摘要。"""
    snapshot = _read_json_file(path, label="physics_snapshot.json")
    if not isinstance(snapshot, Mapping):
        raise TuningReplayError(
            "physics_snapshot.json 顶层必须是 JSON 对象："
            f"{type(snapshot).__name__}"
        )
    payload: dict[str, Any] = dict(snapshot)
    for key in _REQUIRED_SNAPSHOT_KEYS:
        section = payload.get(key)
        if not isinstance(section, Mapping):
            raise TuningReplayError(
                f"physics_snapshot.json 缺少 {key!r} 段或其不是 JSON 对象"
            )
        stored_sha = section.get("sha256")
        if stored_sha is None:
            continue
        body = {name: value for name, value in section.items() if name != "sha256"}
        try:
            actual_sha = str(schema.sha256_payload(body))
        except (TypeError, ValueError) as exc:
            raise TuningReplayError(
                f"physics_snapshot.{key} 段无法计算规范 JSON 摘要：{exc}"
            ) from exc
        if actual_sha != str(stored_sha):
            raise TuningReplayError(
                f"physics_snapshot.{key} 段摘要自校验失败："
                f"{actual_sha} != {stored_sha}"
            )
    return payload


# ---------------------------------------------------------------------------
# 任务定位与配置恢复
# ---------------------------------------------------------------------------


def _locate_task(
    root: Path, campaign: CampaignConfig, task_id: str, schema: Any
) -> TaskSpec:
    """在 campaign 的 P0–P4 任务清单中唯一定位 ``task_id``。"""
    tasks_root = root / campaign.paths["tasks"]
    matches: list[TaskSpec] = []
    for phase in schema.PHASES:
        path = tasks_root / f"{phase}.jsonl"
        if not path.is_file():
            continue
        try:
            tasks = schema.read_tasks(path)
        except (OSError, ValueError, TypeError) as exc:
            raise TuningReplayError(f"任务清单解析失败：{path}：{exc}") from exc
        matches.extend(task for task in tasks if task.task_id == task_id)
    if not matches:
        raise TuningReplayError(
            f"campaign 任务清单中找不到 task_id={task_id!r}（已扫描 {tasks_root}）"
        )
    if len(matches) > 1:
        raise TuningReplayError(
            f"task_id={task_id!r} 在任务清单中出现 {len(matches)} 次，拒绝回放"
        )
    return matches[0]


def _verify_task_identity(
    task: TaskSpec, campaign: CampaignConfig, schema: Any
) -> None:
    """复核任务与 campaign 之间的身份绑定（代码/协议/物理条件）。"""
    try:
        schema.assert_task_executable(task)
    except (ValueError, TypeError) as exc:
        raise TuningReplayError(
            f"任务不可执行或身份不完整：{task.task_id!r}：{exc}"
        ) from exc
    if str(task.campaign_id) != str(campaign.campaign_id):
        raise TuningReplayError(
            "任务 campaign_id 与 config.yaml 不一致："
            f"{task.campaign_id!r} != {campaign.campaign_id!r}"
        )
    code_hash = str(schema.code_identity_digest(campaign.code_identity))
    if code_hash != str(task.code_identity_hash):
        raise TuningReplayError(
            "campaign 代码身份与任务记录不一致（源码/配置已漂移）："
            f"{code_hash!r} != {task.code_identity_hash!r}"
        )
    protocol_hash = str(campaign.evaluation_protocol.hash)
    if protocol_hash != str(task.evaluation_protocol_hash):
        raise TuningReplayError(
            "campaign 评价协议与任务记录不一致："
            f"{protocol_hash!r} != {task.evaluation_protocol_hash!r}"
        )


def _verify_attempt_binding(task: TaskSpec, attempt_dir: Path, root: Path) -> None:
    """复核 attempt 目录与任务输出模板/编号一致。"""
    match = _ATTEMPT_DIR_PATTERN.fullmatch(attempt_dir.name)
    if match is None:  # _resolve_attempt_dir 已校验，此处仅类型收窄
        raise TuningReplayError(f"attempt 目录名非法：{attempt_dir.name!r}")
    number = int(match.group(1))
    try:
        expected = Path(task.attempt_dir(root, number))
    except (ValueError, KeyError, IndexError) as exc:
        raise TuningReplayError(
            f"任务输出模板不可用：{task.task_id!r}：{exc}"
        ) from exc
    if expected.resolve() != attempt_dir.resolve():
        raise TuningReplayError(
            f"attempt 目录与任务输出模板不一致：{attempt_dir} != {expected}"
        )


def _load_saved_config(payload: Mapping[str, Any]) -> ResolvedV12Config:
    """从 v2 产物保存的 ``config`` 字典重建 ``ResolvedV12Config``。

    这是 SP02 的核心接线：解析后配置以 v2 payload 为唯一来源，不再按
    ``task.argv`` 重读原 robot/runtime/racket YAML。
    """
    from src.sim.artifacts.config_codec import config_from_dict

    raw_config = payload.get("config")
    if not isinstance(raw_config, Mapping):
        raise TuningReplayError("v2 产物缺少 config 字典，无法重建解析后配置")
    try:
        config = config_from_dict(raw_config)
    except (TypeError, ValueError, KeyError) as exc:
        raise TuningReplayError(
            f"v2 保存的 config 无法重建 ResolvedV12Config：{exc}"
        ) from exc
    return config


def _verify_saved_config(
    config: ResolvedV12Config,
    task: TaskSpec,
    cases: Any,
    worker: Any,
) -> None:
    """核对 v2 保存配置与任务记录的有效配置快照一致。"""
    if str(config.actuator_mode) != str(task.mode):
        raise TuningReplayError(
            "v2 保存配置的 actuator_mode 与任务 mode 不一致："
            f"{config.actuator_mode!r} != {task.mode!r}"
        )
    if not str(config.robot_id).strip():
        raise TuningReplayError("v2 保存配置的 robot_id 为空")
    try:
        effective = cases.export_effective_config(config)
    except (ValueError, TypeError, KeyError) as exc:
        raise TuningReplayError(
            f"从 v2 保存配置导出有效配置失败：{exc}"
        ) from exc
    diff = worker._first_diff(
        task.effective_config, effective, prefix="effective_config"
    )
    if diff is not None:
        raise TuningReplayError(
            "v2 保存的解析后配置与 task.effective_config 不一致（输入/默认值可能变化）："
            f"{diff}"
        )


def _resolve_physics_override(
    task: TaskSpec, campaign: CampaignConfig
) -> PhysicsOverride:
    """仅凭任务身份与 campaign 记录恢复物理覆盖条件。

    与 producer 的差异：**不再**用 ``REPO_ROOT`` 原 robot/runtime/racket/model
    文件重算 ``physics_model_hash``（那会重新依赖原输入）；此处按任务载荷与
    campaign 物化的物理条件逐字段核对，模型参数以 physics_snapshot 的绝对值为准。
    """
    from src.sim.episode.physics import PhysicsOverride

    try:
        condition = dict(task.physics_condition)
    except (TypeError, ValueError) as exc:
        raise TuningReplayError(f"任务 physics_condition 非法：{exc}") from exc
    match = None
    for candidate in campaign.physical_conditions:
        if candidate.condition_id == task.physics_condition_id:
            match = candidate
            break
    if match is None:
        raise TuningReplayError(
            f"campaign 缺少物理条件：{task.physics_condition_id!r}"
        )
    for field in (
        "condition_id",
        "damping_scale",
        "armature_scale",
        "racket_mass_scale",
        "restitution",
    ):
        if getattr(match, field) != condition.get(field):
            raise TuningReplayError(
                f"任务 physics_condition.{field} 与 campaign 条件不一致："
                f"{condition.get(field)!r} != {getattr(match, field)!r}"
            )
    try:
        return PhysicsOverride.from_dict(condition)
    except (TypeError, ValueError, KeyError) as exc:
        raise TuningReplayError(
            f"任务物理条件无法构造 PhysicsOverride：{exc}"
        ) from exc


# ---------------------------------------------------------------------------
# 模型依赖闭包
# ---------------------------------------------------------------------------


def _closure_index(
    entries: Sequence[Mapping[str, Any]]
) -> dict[str, tuple[str, int]]:
    """把依赖闭包条目转换为 ``relative_path -> (sha256, size)`` 索引。"""
    index: dict[str, tuple[str, int]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TuningReplayError(f"模型依赖条目必须是 JSON 对象：{entry!r}")
        relative = entry.get("relative_path")
        sha = entry.get("sha256")
        size = entry.get("size")
        if not relative or not sha or size is None:
            raise TuningReplayError(
                f"模型依赖条目缺少 relative_path/sha256/size：{entry!r}"
            )
        index[str(relative)] = (str(sha).lower(), int(size))
    return index


def _freeze_path(campaign_root: Path, campaign: CampaignConfig) -> Path:
    """按 campaign 配置的 ``paths["reports"]`` 定位冻结记录。

    与 ``r1d_tuning_cases`` 物化/门禁使用同一约定，不写死 ``reports`` 目录名；
    官方默认路径仍是 ``<campaign_root>/reports/freeze.json``。
    """
    relative = campaign.paths.get("reports")
    if not relative:
        raise TuningReplayError(
            "campaign.paths 缺少 reports 目录配置，无法定位冻结记录"
        )
    return Path(campaign_root) / str(relative) / "freeze.json"


def _verify_model_dependencies(
    task: TaskSpec,
    campaign: CampaignConfig,
    root: Path,
    gates: Any,
    saved_entries: Sequence[Mapping[str, Any]],
) -> tuple[str, int]:
    """用 v2 产物保存的模型依赖闭包校验冻结记录，不重读原模型。

    Args:
        task: 冻结任务（用于阶段判断）。
        campaign: campaign 配置（提供 ``paths["reports"]``）。
        root: campaign 根目录。
        gates: 延迟导入的 ``r1d_tuning_gates`` 模块。
        saved_entries: v2 payload ``dependencies.files`` 保存的闭包条目。

    Returns:
        ``(校验来源, 依赖条目数)``；来源为 ``freeze`` 或 ``v2_manifest``。
    """
    saved = _closure_index(saved_entries)
    if not saved:
        raise TuningReplayError(
            "v2 产物未记录模型依赖闭包，无法证明重建模型来源"
        )
    freeze_path = _freeze_path(root, campaign)
    if freeze_path.is_file():
        try:
            loaded = gates.load_freeze_manifests(freeze_path, campaign_root=root)
            frozen_manifest = loaded["fixed_input_manifest"]
            frozen = _closure_index(frozen_manifest.get("model_dependency", ()))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise TuningReplayError(
                f"冻结记录无法加载，不能校验模型依赖保存版本：{freeze_path}：{exc}"
            ) from exc
        if not frozen:
            raise TuningReplayError(
                f"冻结记录缺少 model_dependency 条目，无法校验模型依赖保存版本：{freeze_path}"
            )
        missing = sorted(set(frozen) - set(saved))
        if missing:
            raise TuningReplayError(
                "v2 保存的模型依赖闭包缺少冻结记录中的文件，无法重建保存版本："
                f"{missing}"
            )
        for relative in sorted(frozen):
            if frozen[relative] != saved[relative]:
                raise TuningReplayError(
                    "模型依赖文件摘要漂移（与冻结记录不一致）："
                    f"{relative}：v2={saved[relative]} 冻结={frozen[relative]}"
                )
        LOGGER.info(
            "模型依赖闭包与冻结记录一致：%s 条（v2 闭包共 %s 条）",
            len(frozen),
            len(saved),
        )
        return "freeze", len(frozen)
    if str(task.phase) != "P0":
        raise TuningReplayError(
            "阶段 "
            f"{task.phase} 缺少冻结记录 {freeze_path}，无法校验模型依赖保存版本"
        )
    # P0 没有冻结记录：v2 产物自身（payload 摘要、快照副本、输入 sha）即保存版本，
    # 这里只要求闭包非空；不读取 REPO_ROOT 原模型。
    return "v2_manifest", len(saved)


# ---------------------------------------------------------------------------
# 物理快照恢复
# ---------------------------------------------------------------------------


def _numeric_vector(
    section: Mapping[str, Any], key: str, *, label: str, length: int
) -> np.ndarray:
    """把快照字段规范成有限 float64 向量并校验长度。"""
    if key not in section:
        raise TuningReplayError(f"{label} 缺少字段 {key!r}")
    try:
        values = np.asarray(section[key], dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TuningReplayError(f"{label}.{key} 不是数值数组：{exc}") from exc
    if values.shape != (length,):
        raise TuningReplayError(
            f"{label}.{key} 长度应为 {length}，实际 shape={values.shape}"
        )
    if not bool(np.all(np.isfinite(values))):
        raise TuningReplayError(f"{label}.{key} 含非有限值")
    return values


def _numeric_scalar(section: Mapping[str, Any], key: str, *, label: str) -> float:
    """把快照字段规范成有限正标量。"""
    if key not in section:
        raise TuningReplayError(f"{label} 缺少字段 {key!r}")
    try:
        value = float(section[key])
    except (TypeError, ValueError) as exc:
        raise TuningReplayError(f"{label}.{key} 不是数值：{exc}") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise TuningReplayError(f"{label}.{key} 必须为正有限值：{value!r}")
    return value


def _normalize_snapshot_section(
    section: Mapping[str, Any],
    *,
    label: str,
    index_count: int,
    require_derived: bool,
) -> dict[str, np.ndarray | float]:
    """把物理快照某一段规范成可比较/可写回的数值字典。"""
    normalized: dict[str, np.ndarray | float] = {
        "dof_damping": _numeric_vector(
            section, "dof_damping", label=label, length=index_count
        ),
        "dof_armature": _numeric_vector(
            section, "dof_armature", label=label, length=index_count
        ),
        "racket_body_mass": _numeric_scalar(
            section, "racket_body_mass", label=label
        ),
        "racket_body_inertia": _numeric_vector(
            section, "racket_body_inertia", label=label, length=3
        ),
    }
    for key in DERIVED_SECTION_KEYS:
        if key not in section:
            if require_derived:
                raise TuningReplayError(f"{label} 缺少派生量字段 {key!r}")
            continue
        if key == "racket_body_subtreemass":
            normalized[key] = _numeric_scalar(section, key, label=label)
        else:
            # MuJoCo 的 body_invweight0 每体 2 个分量；其余派生量按 qvel 维数。
            length = (
                2 if key == "racket_body_invweight0" else index_count
            )
            normalized[key] = _numeric_vector(
                section, key, label=label, length=length
            )
    return normalized


def _arrays_equal(left: Any, right: Any) -> bool:
    """比较快照字段（标量或数组）是否逐位相等。"""
    try:
        left_value = np.asarray(left, dtype=np.float64)
        right_value = np.asarray(right, dtype=np.float64)
    except (TypeError, ValueError):
        return False
    return bool(
        left_value.shape == right_value.shape
        and np.array_equal(left_value, right_value, equal_nan=False)
    )


def _compare_snapshot_section(
    expected: Mapping[str, Any], actual: Mapping[str, Any], *, label: str
) -> str | None:
    """比较快照段，返回第一处差异描述；一致返回 ``None``。

    旧版快照缺少派生量键时不强制要求重建结果提供同名字段；
    若旧快照保存了派生量，则重建结果必须一致。
    """
    for key in LEGACY_SECTION_KEYS:
        if key not in expected or key not in actual:
            return (
                f"{label}.{key} 缺失：expected={key in expected} "
                f"actual={key in actual}"
            )
        if not _arrays_equal(expected[key], actual[key]):
            return f"{label}.{key} 数值不一致"
    for key in DERIVED_SECTION_KEYS:
        if key not in expected:
            continue
        if key not in actual:
            return f"{label}.{key} 缺失（保存快照含派生量）"
        if not _arrays_equal(expected[key], actual[key]):
            return f"{label}.{key} 派生量不一致"
    return None


def _joint_dof_addresses(
    model: Any, joint_names: Sequence[str], *, label: str
) -> tuple[int, ...]:
    """按 joint_names 在给定模型中解析 qvel 地址。"""
    import mujoco

    addresses: list[int] = []
    for name in joint_names:
        joint_id = int(
            mujoco.mj_name2id(model, int(mujoco.mjtObj.mjOBJ_JOINT), str(name))
        )
        if joint_id < 0:
            raise TuningReplayError(
                f"{label} 模型缺少关节 {name!r}，无法按 joint_names 恢复"
            )
        addresses.append(int(model.jnt_dofadr[joint_id]))
    if len(set(addresses)) != len(addresses):
        raise TuningReplayError(f"{label} 关节 qvel 地址重复：{addresses}")
    return tuple(addresses)


def _verify_bundle_joint_binding(bundle: V12RobotBundle) -> tuple[int, ...]:
    """校验 bundle 关节名与执行/规划模型 qvel 地址一致，返回执行侧地址。"""
    joint_names = tuple(str(name) for name in bundle.joint_names)
    if not joint_names:
        raise TuningReplayError("重建 bundle 的 joint_names 为空")
    try:
        active = tuple(int(index) for index in bundle.active_dof_indices)
    except (ValueError, TypeError) as exc:
        raise TuningReplayError(
            f"重建 bundle 的 active_dof_indices 非法：{exc}"
        ) from exc
    exec_addresses = _joint_dof_addresses(
        bundle.execution.model, joint_names, label="execution"
    )
    if exec_addresses != active:
        raise TuningReplayError(
            "bundle.active_dof_indices 与 execution 模型关节地址不一致："
            f"{active} != {exec_addresses}"
        )
    _joint_dof_addresses(bundle.planning.model, joint_names, label="planning")
    return active


def _restore_execution_physics(
    bundle: V12RobotBundle,
    saved_execution: Mapping[str, Any],
    *,
    indices: Sequence[int],
) -> None:
    """按保存的绝对物理值写回执行模型，并恰好刷新一次派生量。"""
    from src.utils.mujoco_model_state import refresh_model_constants

    model = bundle.execution.model
    index_list = [int(index) for index in indices]
    body_id = int(bundle.geometry.racket_body_id)
    model.dof_damping[index_list] = np.asarray(
        saved_execution["dof_damping"], dtype=np.float64
    )
    model.dof_armature[index_list] = np.asarray(
        saved_execution["dof_armature"], dtype=np.float64
    )
    model.body_mass[body_id] = float(saved_execution["racket_body_mass"])
    model.body_inertia[body_id] = np.asarray(
        saved_execution["racket_body_inertia"], dtype=np.float64
    )
    # 唯一派生量刷新入口：整个恢复流程只调用一次，不重复乘 scale。
    refresh_model_constants(model)


def _apply_saved_restitution(
    bundle: V12RobotBundle, snapshot: Mapping[str, Any]
) -> float | None:
    """按快照保存值设置执行侧弹跳恢复系数（若快照声明）。"""
    applied = snapshot.get("applied_restitution")
    if applied is None:
        return None
    try:
        value = float(applied)
    except (TypeError, ValueError) as exc:
        raise TuningReplayError(
            f"physics_snapshot.applied_restitution 不是数值：{applied!r}"
        ) from exc
    if not np.isfinite(value) or value < 0.0 or value > 1.0:
        raise TuningReplayError(
            "physics_snapshot.applied_restitution 必须在 [0,1] 内："
            f"{value!r}"
        )
    execution = bundle.execution
    setter = getattr(execution, "set_bounce_restitution", None)
    if callable(setter):
        setter(value)
    else:
        execution.bounce_restitution = value
    return value


def _verify_snapshot_condition(
    task: TaskSpec, snapshot: Mapping[str, Any]
) -> None:
    """校验快照 condition 段与任务身份记录的物理条件一致。"""
    condition = snapshot.get("condition")
    if condition is None:
        return
    if not isinstance(condition, Mapping):
        raise TuningReplayError("physics_snapshot.condition 必须是 JSON 对象")
    try:
        expected = dict(task.physics_condition)
    except (TypeError, ValueError) as exc:
        raise TuningReplayError(f"任务 physics_condition 非法：{exc}") from exc
    if dict(condition) != expected:
        raise TuningReplayError(
            "物理快照 condition 与任务身份 physics_condition 不一致："
            f"snapshot={dict(condition)!r} task={expected!r}"
        )


def _verify_physics_snapshot_schema(snapshot: Mapping[str, Any]) -> None:
    """校验快照 schema 字段（旧快照缺字段时跳过）。"""
    schema_name = snapshot.get("schema")
    if schema_name is None:
        return
    from src.sim.episode.physics import PHYSICS_SCHEMA

    if str(schema_name) != PHYSICS_SCHEMA:
        raise TuningReplayError(
            f"physics_snapshot schema 不支持：{schema_name!r} != {PHYSICS_SCHEMA!r}"
        )


# ---------------------------------------------------------------------------
# trajectory 证据
# ---------------------------------------------------------------------------


def _load_trajectory_evidence(
    path: Path,
    *,
    dt: float,
    joint_count: int,
    frame_count: int,
    arrays: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """读取轨迹证据并与 v2 保存数组逐项核对。

    校验 X/U 关节宽度、帧数、时间轴与 ``config.dt``；trajectory 与 v2 产物来自
    同一回合结果，因此存在时必须逐位一致（防止两套记录互相漂移）。
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            evidence = {str(key): np.asarray(data[key]) for key in data.files}
    except (OSError, ValueError) as exc:
        raise TuningReplayError(
            f"trajectory.npz 无法读取：{path}：{exc}"
        ) from exc
    if "X" not in evidence or "time" not in evidence:
        raise TuningReplayError(f"trajectory.npz 缺少 X/time 数组：{path}")
    states = evidence["X"]
    times = evidence["time"]
    if states.ndim != 2 or states.shape[0] < 1:
        raise TuningReplayError(
            f"trajectory.X 必须是二维非空数组，实际 shape={states.shape}"
        )
    if states.shape[1] != 2 * int(joint_count):
        raise TuningReplayError(
            "trajectory.X 关节宽度与 v2 保存的 joint_names 不一致："
            f"X.shape={states.shape} joint_count={joint_count}"
        )
    if times.ndim != 1 or times.shape[0] != states.shape[0]:
        raise TuningReplayError(
            "trajectory.time 必须是一维且帧数与 X 一致："
            f"time.shape={times.shape} X.shape={states.shape}"
        )
    if int(times.shape[0]) != int(frame_count):
        raise TuningReplayError(
            "trajectory 帧数与 v2 产物记录不一致："
            f"trajectory={times.shape[0]} v2={frame_count}"
        )
    times_f64 = times.astype(np.float64)
    expected = np.arange(times_f64.shape[0], dtype=np.float64) * float(dt)
    if not np.array_equal(times_f64, expected):
        raise TuningReplayError(
            "trajectory.time 时间轴与重建 config.dt 不一致："
            f"dt={dt!r} frames={times_f64.shape[0]}"
        )
    if "U" in evidence:
        controls = evidence["U"]
        if controls.ndim != 2 or controls.shape[1] != int(joint_count):
            raise TuningReplayError(
                "trajectory.U 关节宽度与 v2 保存的 joint_names 不一致："
                f"U.shape={controls.shape} joint_count={joint_count}"
            )
    for key in ("ball_pos", "ball_vel", "racket_pos"):
        if key in evidence and (
            evidence[key].ndim != 2 or evidence[key].shape != (states.shape[0], 3)
        ):
            raise TuningReplayError(
                f"trajectory.{key} 形状应为 ({states.shape[0]}, 3)，"
                f"实际 {evidence[key].shape}"
            )
    for key in ("X", "U", "ball_pos", "ball_vel", "time", "racket_pos"):
        if key not in evidence or key not in arrays:
            continue
        if not np.array_equal(
            np.asarray(evidence[key], dtype=np.float64),
            np.asarray(arrays[key], dtype=np.float64),
        ):
            raise TuningReplayError(
                "trajectory 数组与 v2 产物保存数组不一致（两套记录已漂移）："
                f"{key}"
            )
    return evidence


def _v2_skip_hint(completion: AttemptResult) -> str:
    """返回 producer 显式跳过 v2 写入的原因（无跳过信息时返回空串）。

    worker 只对 ``NonFiniteArtifactContentError``（科学结果含 NaN/Inf、无法物化
    v2 数组）显式跳过写入：保留原回合 status 与 ``failure_reason``，并在
    ``execution_metadata.v2_artifacts`` 记录 ``written=false`` 与原因。其余 v2
    写入异常（缺失/为空依赖清单、形状不一致、复制后摘要漂移、坏配置
    ``ValueError``、``OSError``）属产物完整性错误，worker 标记
    ``artifact_integrity_error``，不得降级为科学失败。回放侧据此给出可诊断错误，
    而不是把它误报成摘要/结构损坏。
    """
    metadata = getattr(completion, "execution_metadata", None) or {}
    if not isinstance(metadata, Mapping):
        return ""
    info = metadata.get("v2_artifacts")
    if not isinstance(info, Mapping) or info.get("written") is not False:
        return ""
    reason = str(info.get("reason") or "").strip()
    return f"；worker 已显式跳过 v2 写入：{reason or '未记录原因'}"


def _resolve_v2_dir(attempt_dir: Path) -> Path:
    """返回 v2 产物目录；旧 attempt 无 v2 产物时给显式 legacy 边界错误。"""
    v2_dir = attempt_dir / _V12_EPISODE_DIR_NAME
    if not (v2_dir / _V12_JSON_NAME).is_file():
        raise TuningReplayError(
            "attempt 缺少 v2 产物（"
            f"{v2_dir / _V12_JSON_NAME}）：该 attempt 为旧格式，未保存解析配置/"
            "输入快照/模型依赖闭包，无法从保存数据重建；拒绝回退读取原输入"
            "伪装成功。请消费接入 v2 writer 的新 attempt。"
        )
    return v2_dir


def _verify_v2_consumption_binding(
    v2_dir: Path,
    verified_artifacts: Mapping[str, Mapping[str, Any]],
) -> None:
    """把 completion 已校验的 v2 产物路径绑定到回放真实消费的固定布局路径。

    ``_verify_artifacts`` 只保证“completion 记录的 path→sha256/size 自洽”；
    ``_load_v2_artifacts``（经 ``load_episode_artifacts`` / ``build_replay_bundle``）
    却固定消费 ``<attempt>/v12_episode/`` 下的 JSON/NPZ/snapshot manifest。两者
    不绑定时，可以让 completion 指向一份哈希正确的副本、同时替换固定目录里的
    真实消费文件，回放仍会接受未经摘要校验的内容（F-SP01）。

    校验方式：三件产物的已校验解析路径必须与 ``v2_dir`` 下规范路径解析后相等；
    任一缺失、无法解析或不一致即拒绝，且必须发生在模型构建之前。

    Args:
        v2_dir: 真实消费的 v2 产物目录（``<attempt>/v12_episode``）。
        verified_artifacts: ``_verify_artifacts`` 返回的已校验条目表。

    Raises:
        TuningReplayError: 条目缺失、路径无法解析或与固定消费路径不一致。
    """
    for name, relative in _V2_CONSUMED_ARTIFACTS.items():
        entry = verified_artifacts.get(name)
        if entry is None:
            raise TuningReplayError(
                f"completion.artifacts 缺少 {name} 条目，无法绑定 v2 产物消费路径"
            )
        raw_path = entry.get("path")
        if raw_path is None:
            raise TuningReplayError(
                f"completion artifact {name!r} 未记录已校验路径，无法绑定消费路径"
            )
        try:
            actual = Path(raw_path).resolve()
            expected = (v2_dir / relative).resolve()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise TuningReplayError(
                f"v2 产物消费路径绑定失败：{name!r} 路径无法解析：{exc}"
            ) from exc
        if actual != expected:
            raise TuningReplayError(
                "v2 产物消费路径绑定失败：completion artifact "
                f"{name!r} 的已校验路径不是回放真实消费路径：{actual} != "
                f"{expected}（固定布局为 {_V12_EPISODE_DIR_NAME}/"
                f"{relative.as_posix()}；拒绝“校验副本、消费被替换文件”）"
            )


def _v2_payload_and_config(
    payload: Any,
) -> tuple[Any, Any]:
    """校验 payload 类型并恢复保存的 v12 配置（读取口径不变）。"""
    if not isinstance(payload, Mapping):
        raise TuningReplayError("v2 payload 必须是 JSON 对象")
    return payload, _load_saved_config(payload)


def _load_v2_artifacts_controlled(v2_dir: Path) -> SimpleNamespace:
    """新协议目录：同一受控会话内分次读取并核对 generation（T3）。

    ``load_episode_artifacts`` 与 ``build_replay_bundle`` 是两次独立读取；本函数
    在**同一把产物锁**（同线程重入）内先物化 payload，再两次调用既有入口，
    最后再次 ``load_view`` 核对 generation 未变。generation 变化即抛
    :class:`TuningReplayGenerationError`，禁止旧数组配新模型。
    """
    from src.sim.artifacts import (
        ArtifactBusyError,
        artifact_read_session,
        build_replay_bundle,
        load_episode_artifacts,
    )

    try:
        with artifact_read_session(v2_dir) as session:
            first = session.load_view()
            artifacts = load_episode_artifacts(v2_dir)
            bundle = build_replay_bundle(v2_dir)
            second = session.load_view()
    except TuningReplayGenerationError:
        raise
    except ArtifactBusyError as exc:
        raise TuningReplayError(
            f"v2 产物正被并发写入，拒绝回放：{v2_dir}：{exc}"
        ) from exc
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise TuningReplayError(
            f"v2 产物无法读取/重建 V12RobotBundle：{v2_dir}：{exc}"
        ) from exc
    first_generation = first.generation_id
    if second.generation_id != first_generation:
        raise TuningReplayGenerationError(
            "v2 产物在读取期间被替换："
            f"generation {first_generation} -> {second.generation_id}"
            f"（{v2_dir}）；拒绝旧数组配新模型，请重试回放"
        )
    artifacts_generation = getattr(artifacts, "generation_id", None)
    if (artifacts_generation is not None
            and str(artifacts_generation) != str(first_generation)):
        raise TuningReplayGenerationError(
            "v2 产物读取结果的 generation 与受控清单不一致："
            f"artifacts={artifacts_generation}，清单={first_generation}"
            f"（{v2_dir}）；拒绝旧数组配新模型"
        )
    payload, config = _v2_payload_and_config(first.payload)
    return SimpleNamespace(
        artifacts=artifacts, payload=payload, config=config, bundle=bundle
    )


def _load_v2_artifacts(v2_dir: Path) -> SimpleNamespace:
    """用既有 reader/bundle 构建器读取 v2 产物（不复制第二套加载器）。

    R1-ART-01：格式判定与读取在同一个 artifact 读锁内完成。新协议目录在锁内
    走 :func:`_load_v2_artifacts_controlled`（同线程只读重入，受控会话内读取并
    核对 generation）；legacy 目录同样在锁内保持原有裸读调用与错误文案。
    """
    from src.sim.artifacts import (
        ArtifactBusyError,
        build_replay_bundle,
        load_episode_artifacts,
    )

    try:
        with open_consumer_artifacts(
                v2_dir, load_arrays=False, load_payload=False) as access:
            if not access.legacy:
                return _load_v2_artifacts_controlled(v2_dir)
            try:
                artifacts = load_episode_artifacts(v2_dir)
                bundle = build_replay_bundle(v2_dir)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                raise TuningReplayError(
                    f"v2 产物无法读取/重建 V12RobotBundle：{v2_dir}：{exc}"
                ) from exc
            payload, config = _v2_payload_and_config(artifacts.payload)
            return SimpleNamespace(
                artifacts=artifacts, payload=payload, config=config,
                bundle=bundle,
            )
    except TuningReplayError:
        raise
    except ArtifactBusyError as exc:
        raise TuningReplayError(
            f"v2 产物正被并发写入，拒绝回放：{v2_dir}：{exc}"
        ) from exc
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise TuningReplayError(
            f"v2 产物无法读取/重建 V12RobotBundle：{v2_dir}：{exc}"
        ) from exc


def _verify_v2_identity(
    payload: Mapping[str, Any],
    config: ResolvedV12Config,
    bundle: V12RobotBundle,
    task: TaskSpec,
    cases: Any,
    worker: Any,
) -> None:
    """核对 v2 payload 身份：schema/robot/mode/joint_names/dt/输入摘要/配置。"""
    from src.sim.artifacts.types import EPISODE_SCHEMA

    schema_name = str(payload.get("schema") or "")
    if schema_name != EPISODE_SCHEMA:
        raise TuningReplayError(
            f"v2 payload schema 不支持：{schema_name!r} != {EPISODE_SCHEMA!r}"
        )
    if payload.get("simulation_only") is not True:
        raise TuningReplayError(
            "v2 payload.simulation_only 必须为 true（只接受仿真回合记录）"
        )
    if str(payload.get("robot_id") or "") != str(config.robot_id):
        raise TuningReplayError(
            "v2 payload.robot_id 与保存配置不一致："
            f"{payload.get('robot_id')!r} != {config.robot_id!r}"
        )
    if str(payload.get("mode") or "") != str(task.mode):
        raise TuningReplayError(
            "v2 payload.mode 与任务 mode 不一致："
            f"{payload.get('mode')!r} != {task.mode!r}"
        )
    raw_joint_names = payload.get("joint_names")
    if not isinstance(raw_joint_names, Sequence) or isinstance(
        raw_joint_names, (str, bytes)
    ):
        raise TuningReplayError("v2 payload.joint_names 必须是字符串列表")
    saved_names = tuple(str(name) for name in raw_joint_names)
    bundle_names = tuple(str(name) for name in bundle.joint_names)
    if saved_names != bundle_names:
        raise TuningReplayError(
            "v2 产物 joint_names 与重建 bundle 关节顺序不一致："
            f"{saved_names!r} != {bundle_names!r}"
        )
    try:
        saved_dt = float(payload["dt"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TuningReplayError(f"v2 payload.dt 非法：{exc}") from exc
    if not np.isfinite(saved_dt) or saved_dt <= 0.0:
        raise TuningReplayError(f"v2 payload.dt 必须为正有限值：{saved_dt!r}")
    if abs(saved_dt - float(config.dt)) > 1e-12:
        raise TuningReplayError(
            "v2 payload.dt 与保存 config.dt 不一致："
            f"{saved_dt!r} != {config.dt!r}"
        )
    input_sha256 = payload.get("input_sha256")
    if not isinstance(input_sha256, Mapping):
        raise TuningReplayError("v2 payload.input_sha256 必须是 JSON 对象")
    for role in ("robot_profile", "runtime", "task", "racket", "model"):
        digest = input_sha256.get(role)
        if not isinstance(digest, str) or not digest:
            raise TuningReplayError(
                f"v2 产物未保存 {role} 输入文件摘要，无法证明重建输入闭包"
            )
    _verify_saved_config(config, task, cases, worker)


def _verify_v2_arrays(
    artifacts: Any,
    payload: Mapping[str, Any],
    config: ResolvedV12Config,
) -> dict[str, np.ndarray]:
    """校验 v2 标准数组的关节宽度/帧数/有限性与时间轴。

    7 关节 bundle 必须拒绝 ``X=(N, 8)`` 等错误宽度；非有限值、帧数错位、
    时间轴与保存 ``config.dt`` 不一致均拒绝。
    """
    arrays = {
        "X": np.asarray(artifacts.X),
        "U": np.asarray(artifacts.U),
        "ball_pos": np.asarray(artifacts.ball_pos),
        "ball_vel": np.asarray(artifacts.ball_vel),
        "time": np.asarray(artifacts.time),
        "racket_pos": np.asarray(artifacts.racket_pos),
    }
    raw_joint_names = payload.get("joint_names")
    joint_count = len(tuple(raw_joint_names or ()))
    if joint_count <= 0:
        raise TuningReplayError("v2 payload.joint_names 为空，无法校验数组宽度")
    states = arrays["X"]
    controls = arrays["U"]
    if states.ndim != 2 or states.shape[0] < 1:
        raise TuningReplayError(
            f"v2 轨迹 X 必须是二维非空数组，实际 shape={states.shape}"
        )
    if states.shape[1] != 2 * joint_count:
        raise TuningReplayError(
            f"v2 轨迹 X 宽度 {states.shape[1]} 与 joint_names({joint_count}) 不一致，"
            f"期望 {2 * joint_count} 列；7 关节 bundle 拒绝错误宽度"
            "（如 X=(N, 8)）"
        )
    frames = int(states.shape[0])
    if controls.ndim != 2 or controls.shape[1] != joint_count:
        raise TuningReplayError(
            "v2 控制 U 宽度与 joint_names 不一致："
            f"U.shape={controls.shape} joint_count={joint_count}"
        )
    if controls.shape[0] != frames - 1:
        raise TuningReplayError(
            "v2 产物 X/U 帧数不匹配："
            f"X.shape={states.shape} U.shape={controls.shape}"
        )
    for name in ("ball_pos", "ball_vel", "racket_pos"):
        array = arrays[name]
        if array.ndim != 2 or array.shape != (frames, 3):
            raise TuningReplayError(
                f"v2 {name} 形状应为 ({frames}, 3)，实际 {array.shape}"
            )
    times = arrays["time"]
    if times.ndim != 1 or times.shape[0] != frames:
        raise TuningReplayError(
            "v2 time 必须是一维且帧数与 X 一致："
            f"time.shape={times.shape} X.shape={states.shape}"
        )
    for name, array in arrays.items():
        if array.dtype.kind not in ("f", "i", "u"):
            raise TuningReplayError(f"v2 {name} dtype 非数值：{array.dtype}")
        values = np.asarray(array, dtype=np.float64)
        if not bool(np.all(np.isfinite(values))):
            raise TuningReplayError(
                f"v2 {name} 含非有限值（NaN/Inf），拒绝从坏证据重建"
            )
    expected = np.arange(frames, dtype=np.float64) * float(config.dt)
    if not np.array_equal(times.astype(np.float64), expected):
        raise TuningReplayError(
            "v2 time 时间轴与保存 config.dt 不一致："
            f"dt={config.dt!r} frames={frames}"
        )
    ball_initial = payload.get("ball_initial")
    if isinstance(ball_initial, Mapping):
        for key, name in (("position", "ball_pos"), ("velocity", "ball_vel")):
            value = ball_initial.get(key)
            if value is None:
                raise TuningReplayError(
                    f"v2 payload.ball_initial 缺少 {key}，无法核对保存球初态"
                )
            try:
                first = np.asarray(value, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise TuningReplayError(
                    f"v2 payload.ball_initial.{key} 不是数值数组：{exc}"
                ) from exc
            if first.shape != (3,) or not np.array_equal(first, arrays[name][0]):
                raise TuningReplayError(
                    f"v2 payload.ball_initial.{key} 与保存数组首帧不一致"
                )
    return arrays


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------


def load_tuning_replay(attempt_dir: Path | str) -> TuningReplay:
    """从 attempt 证据只读重建回放机器人并校验保存物理参数。

    流程：校验 attempt 目录结构 → 加载/校验 ``completion.json`` 与 artifacts
    摘要 → 要求 ``v12_episode/`` v2 产物（旧 attempt 显式拒绝）并把 completion
    已校验的三件 v2 产物路径绑定到固定布局真实消费路径 → 用
    ``load_episode_artifacts`` / ``build_replay_bundle`` 从保存配置、输入快照与
    模型依赖闭包重建 → 在 ``tasks/<phase>.jsonl`` 唯一定位任务并核对身份 →
    核对 v2 身份/数组宽度/时间轴 → 用保存闭包与冻结记录比对 → 比较规划侧标称
    快照 → 按 ``physics_snapshot.json`` 恢复执行侧绝对物理值并恰好刷新一次
    派生量 → 复核恢复结果与保存快照一致 → 读取并核对 trajectory 证据。

    Args:
        attempt_dir: ``<campaign_root>/raw/<task_id>/attempt-XXXX`` 目录。

    Returns:
        ``TuningReplay`` 重建结果（bundle、config、task、快照与摘要）。

    Raises:
        TuningReplayError: attempt 结构/摘要/身份/v2 产物/物理恢复任一校验失败。

    Note:
        本函数只读 attempt/campaign 文件并构造模型：不写 attempt/campaign 目录、
        不修改既有产物、不执行回合、不重新积分；但模型构建可能把 v2 快照中的
        模型依赖文件物化到进程临时目录（随重建 ``bundle`` 生命周期清理）。
        不宣称逐位复现当时的仿真终态。
    """
    modules = _load_scripts_modules()
    schema = modules.schema
    resolved, task_id, root = _resolve_attempt_dir(attempt_dir)
    completion = _load_completion(schema, resolved)
    if str(completion.task_id) != str(task_id):
        raise TuningReplayError(
            "completion.task_id 与目录 task_id 段不一致："
            f"{completion.task_id!r} != {task_id!r}"
        )
    verified_artifacts = _verify_artifacts(resolved, completion, schema)
    skip_hint = _v2_skip_hint(completion)
    for name in (
        "v12_episode",
        "v12_episode_npz",
        "v12_episode_snapshot",
    ):
        if name not in verified_artifacts:
            raise TuningReplayError(
                f"completion.artifacts 缺少 {name} 条目："
                "该 attempt 未保存 v2 配置/输入快照/模型闭包记录，拒绝重建"
                f"{skip_hint}"
            )
    if not str(completion.status).strip():
        raise TuningReplayError("completion.status 为空，无法确认记录状态")

    config_path = root / "config.yaml"
    if not config_path.is_file():
        raise TuningReplayError(f"campaign 缺少 config.yaml：{config_path}")
    try:
        campaign = schema.load_campaign(config_path)
    except (OSError, ValueError, TypeError) as exc:
        raise TuningReplayError(
            f"campaign config.yaml 无法恢复 CampaignConfig：{config_path}：{exc}"
        ) from exc
    task = _locate_task(root, campaign, task_id, schema)
    _verify_task_identity(task, campaign, schema)
    _verify_completion_metadata(completion, task)
    _verify_attempt_binding(task, resolved, root)

    # SP02：v2 产物是唯一重建来源；旧 attempt 在这里被显式拒绝。
    v2_dir = _resolve_v2_dir(resolved)
    # F-SP01：把已校验路径绑定到真实消费路径，且必须在模型构建之前完成。
    _verify_v2_consumption_binding(v2_dir, verified_artifacts)
    v2 = _load_v2_artifacts(v2_dir)
    payload = v2.payload
    config = v2.config
    _verify_v2_identity(
        payload, config, v2.bundle, task, modules.cases, modules.worker
    )
    arrays = _verify_v2_arrays(v2.artifacts, payload, config)

    dependencies = payload.get("dependencies")
    if not isinstance(dependencies, Mapping):
        raise TuningReplayError("v2 payload.dependencies 必须是 JSON 对象")
    saved_entries = dependencies.get("files")
    if not isinstance(saved_entries, Sequence) or isinstance(
        saved_entries, (str, bytes)
    ):
        raise TuningReplayError("v2 payload.dependencies.files 必须是数组")
    dependency_source, dependency_count = _verify_model_dependencies(
        task, campaign, root, modules.gates, saved_entries
    )
    physics_override = _resolve_physics_override(task, campaign)

    snapshot_entry = verified_artifacts.get("physics_snapshot")
    if snapshot_entry is None:
        raise TuningReplayError(
            "completion.artifacts 缺少 physics_snapshot 条目："
            "该 attempt 无可恢复的执行侧物理参数"
        )
    snapshot = _load_physics_snapshot(Path(snapshot_entry["path"]), schema)
    _verify_physics_snapshot_schema(snapshot)
    _verify_snapshot_condition(task, snapshot)

    from src.sim.episode.physics import capture_physics_snapshot

    bundle = v2.bundle
    if str(bundle.robot_id) != str(config.robot_id):
        raise TuningReplayError(
            "重建 bundle.robot_id 与保存配置不一致："
            f"{bundle.robot_id!r} != {config.robot_id!r}"
        )
    exec_indices = _verify_bundle_joint_binding(bundle)
    planning_count = len(tuple(bundle.joint_names))
    joint_count = len(payload.get("joint_names") or ())
    if len(exec_indices) != joint_count:
        raise TuningReplayError(
            "bundle.active_dof_indices 数量与 joint_names 不一致："
            f"{len(exec_indices)} != {joint_count}"
        )
    saved_execution = _normalize_snapshot_section(
        snapshot["execution"],
        label="physics_snapshot.execution",
        index_count=len(exec_indices),
        require_derived=False,
    )
    saved_planning = _normalize_snapshot_section(
        snapshot["planning"],
        label="physics_snapshot.planning",
        index_count=planning_count,
        require_derived=False,
    )
    planning_has_derived = all(
        key in snapshot["planning"] for key in DERIVED_SECTION_KEYS
    )
    execution_has_derived = all(
        key in snapshot["execution"] for key in DERIVED_SECTION_KEYS
    )
    try:
        fresh = capture_physics_snapshot(bundle, physics_override)
    except (ValueError, TypeError) as exc:
        raise TuningReplayError(
            f"重建 bundle 无法捕获标称物理快照：{exc}"
        ) from exc
    fresh_planning = _normalize_snapshot_section(
        fresh["planning"],
        label="重建 planning",
        index_count=planning_count,
        require_derived=planning_has_derived,
    )
    diff = _compare_snapshot_section(
        saved_planning, fresh_planning, label="planning"
    )
    if diff is not None:
        raise TuningReplayError(
            "重建后的 planning 模型不是标称估计（与保存快照 planning 段不一致）："
            f"{diff}"
        )
    _restore_execution_physics(bundle, saved_execution, indices=exec_indices)
    restored_restitution = _apply_saved_restitution(bundle, snapshot)
    try:
        restored = capture_physics_snapshot(bundle, physics_override)
    except (ValueError, TypeError) as exc:
        raise TuningReplayError(
            f"恢复后无法捕获执行侧物理快照：{exc}"
        ) from exc
    restored_execution = _normalize_snapshot_section(
        restored["execution"],
        label="恢复后 execution",
        index_count=len(exec_indices),
        require_derived=execution_has_derived,
    )
    diff = _compare_snapshot_section(
        saved_execution, restored_execution, label="execution"
    )
    if diff is not None:
        raise TuningReplayError(
            "恢复后的执行侧物理量与保存快照不一致（模型文件/派生量可能漂移）："
            f"{diff}"
        )

    frame_count = int(arrays["time"].shape[0])
    trajectory: dict[str, np.ndarray] | None = None
    trajectory_entry = verified_artifacts.get("trajectory")
    if trajectory_entry is not None:
        trajectory = _load_trajectory_evidence(
            Path(trajectory_entry["path"]),
            dt=float(config.dt),
            joint_count=joint_count,
            frame_count=frame_count,
            arrays=arrays,
        )

    summary: dict[str, Any] = {
        "attempt_id": completion.attempt_id,
        "task_id": task.task_id,
        "phase": task.phase,
        "mode": task.mode,
        "campaign_id": campaign.campaign_id,
        "physics_condition": task.physics_condition_id,
        "artifact_names": sorted(verified_artifacts),
        "artifact_count": len(verified_artifacts),
        "model_dependency_source": dependency_source,
        "model_dependency_count": dependency_count,
        "robot_id": str(bundle.robot_id),
        "joint_names": list(payload.get("joint_names") or ()),
        "active_dof_indices": list(exec_indices),
        "dt": float(config.dt),
        "v2_schema": str(payload.get("schema")),
        "v2_frame_count": frame_count,
        "frame_count": (
            None if trajectory is None else int(trajectory["time"].shape[0])
        ),
        "planning_nominal": True,
        "execution_derived_fields_verified": execution_has_derived,
        "applied_restitution": restored_restitution,
        "completion_status": completion.status,
    }
    replay = TuningReplay(
        attempt_dir=resolved,
        campaign_root=root,
        campaign=campaign,
        task=task,
        physics_override=physics_override,
        config=config,
        bundle=bundle,
        completion=completion,
        physics_snapshot=snapshot,
        trajectory=trajectory,
        model_dependency_source=dependency_source,
        summary=summary,
    )
    LOGGER.info(
        "回放重建完成：task=%s phase=%s condition=%s frames=%s",
        replay.task.task_id,
        replay.task.phase,
        replay.task.physics_condition_id,
        replay.frame_count,
    )
    return replay


def load_tuning_replay_bundle(attempt_dir: Path | str) -> V12RobotBundle:
    """从 attempt 证据重建并返回恢复保存物理参数后的 ``V12RobotBundle``。

    Args:
        attempt_dir: ``<campaign_root>/raw/<task_id>/attempt-XXXX`` 目录。

    Returns:
        恢复执行侧保存物理参数、规划侧保持标称的 V12 机器人 bundle。

    Raises:
        TuningReplayError: 与 :func:`load_tuning_replay` 相同。
    """
    return load_tuning_replay(attempt_dir).bundle


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """构造只读回放 CLI 解析器。"""
    parser = argparse.ArgumentParser(
        prog="tuning_replay",
        description=(
            "从 R1D 调参 attempt 证据离线重建回放机器人"
            "（只读，不写 attempt，不重新积分）。"
        ),
    )
    parser.add_argument(
        "--attempt-dir",
        type=Path,
        required=True,
        help="attempt 目录：<campaign_root>/raw/<task_id>/attempt-XXXX",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口：重建 attempt 回放并打印摘要（操作员界面）。"""
    _ensure_repo_root_on_path()
    args = _build_parser().parse_args(argv)
    try:
        replay = load_tuning_replay(args.attempt_dir)
    except (TuningReplayError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    summary = replay.summary
    print(f"attempt: {replay.attempt_dir}")
    print(f"campaign_root: {replay.campaign_root}")
    print(
        "task: "
        f"{summary['task_id']} phase={summary['phase']} mode={summary['mode']}"
    )
    print(f"physics_condition: {summary['physics_condition']}")
    print(
        f"robot_id: {summary['robot_id']} "
        f"joints={len(summary['joint_names'])} "
        f"active_dof_indices={summary['active_dof_indices']}"
    )
    print(
        f"dt: {summary['dt']} frame_count: {summary['frame_count']} "
        f"planning_nominal: {summary['planning_nominal']}"
    )
    print(
        "model_dependency: "
        f"source={summary['model_dependency_source']} "
        f"count={summary['model_dependency_count']}"
    )
    print(
        "artifacts: "
        f"{summary['artifact_count']} {summary['artifact_names']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
