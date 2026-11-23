"""尝试证据综合校验与不可达证据。

覆盖 completion 解析、重评分逐键比对、身份/摘要绑定、降级诊断与
``_evidence_is_complete``；有效终态绝不单独由 ``completion.json`` 决定。

重评分与评分契约经 :mod:`scoring_contract` 取得（唯一 import
``assessment.scoring`` 的模块），本模块不直接依赖评分实现。
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

from scripts.exp.r1d_tuning_schema import (
    ATTEMPT_SCHEMA_VERSION,
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSIONS,
    TASK_SCHEMA_VERSION_V2,
    TASK_SCHEMA_VERSION_V3,
    AttemptResult,
    TaskSpec,
    atomic_write_text,
    canonical_json,
    sha256_file,
    sha256_payload,
)
from scripts.exp.tuning_evidence.arrays import _array_values_of_evidence
from scripts.exp.tuning_evidence.attempt_records import (
    read_attempt_resolution,
    read_input_validation,
)
from scripts.exp.tuning_evidence.codec import (
    _decode_int,
    _decode_optional_str,
    _decode_sha256,
)
from scripts.exp.tuning_evidence.constants import (
    _COMPLETE_ARRAY_NAMES,
    EVIDENCE_JSON_ARTIFACT,
    EVIDENCE_JSON_NAME,
    EVIDENCE_NPZ_ARTIFACT,
    EVIDENCE_SCHEMA,
    INPUT_VALIDATION_NAME,
    VALIDATION_STATUSES,
)
from scripts.exp.tuning_evidence.errors import (
    EvidenceIdentityError,
    EvidenceIncompleteError,
    EvidenceIntegrityError,
)
from scripts.exp.tuning_evidence.identity import (
    _attempt_id_from_dir,
    _check_input_validation_identity,
    _check_protocol_identity,
    _check_resolution_identity,
    _evidence_identity_for_write,
    _protocol_from_task,
    _require_protocol,
    _resolve_within_root,
    _task_identity,
)
from scripts.exp.tuning_evidence.rows import (
    _base_row,
    _fill_evaluation_fields,
    _finalize_row,
    _set_completion_row_fields,
    _set_row_artifact_digests,
)
from scripts.exp.tuning_evidence.scoring_contract import (
    EVALUATION_SCHEMA,
    evaluate_evidence,
    evaluate_unreachable,
)
from scripts.exp.tuning_evidence.store import (
    _artifact_entry,
    _build_evaluation_evidence,
    _read_evidence_document,
    _read_json_file,
    _require_digest_artifact,
    _verify_artifact_entries,
)
from src.sim.episode.assessment.records import EvaluationEvidence
from src.sim.episode.evaluation_protocol import EvaluationProtocol

#: completion.execution_metadata 中记录“实际生效物理身份”的字段名；与 worker
#: 写入路径（``scripts/exp/_run_r1d_tuning_episode.py``）保持同一事实来源。
_EFFECTIVE_PHYSICS_IDENTITY_FIELD = "effective_physics_identity"

#: v12 回合产物 artifact 键（worker 在 attempt 目录写
#: ``v12_episode/v12_episode.json``，其顶层持久化 ``physics_identity``）。
_V12_EPISODE_ARTIFACT = "v12_episode"


def write_unreachable_evidence(
    evaluation: Mapping[str, Any],
    protocol: EvaluationProtocol,
    destination: Path,
    *,
    identity: Mapping[str, str],
    evaluation_contract_version: str | None = None,
) -> dict[str, dict[str, Any]]:
    """写入球不可达的专门失败证据（只写 ``evidence.json``）。

    不可达结果使用 ``kind="unreachable"`` 专用格式，不伪造任何轨迹数组；
    写入函数会按 :func:`evaluate_unreachable` 重算固定失败字典并逐键比对，
    杜绝伪造“已观察失败”。

    Args:
        evaluation: ``evaluate_unreachable`` 返回的固定失败字典。
        protocol: 评价协议。
        destination: attempt 目录。
        identity: 六个身份键。
        evaluation_contract_version: 本轮生效评分合同版本；``None`` 表示
            保持调用方默认（本函数不自行推断，保持写入路径显式）。

    Returns:
        ``{"evidence_json": {path, sha256, size}}``。

    Raises:
        ValueError: 结果不是合法不可达失败格式、身份/协议不符，或版本非法。
    """
    if not isinstance(evaluation, Mapping):
        raise TypeError(
            f"evaluation 必须是映射：{type(evaluation).__name__}"
        )
    protocol = _require_protocol(protocol)
    destination = Path(destination)
    normalized_identity = _evidence_identity_for_write(destination, identity)
    _check_protocol_identity(protocol, normalized_identity)
    if evaluation_contract_version is not None:
        _normalize_contract_version(
            evaluation_contract_version, field="write_unreachable_evidence"
        )

    evaluation_dict = dict(evaluation)
    reason = evaluation_dict.get("failure_reason")
    if not isinstance(reason, str) or not reason:
        raise ValueError(
            "不可达证据的 failure_reason 必须是非空字符串（不可达原因）"
        )
    expected = evaluate_unreachable(
        protocol,
        reason=reason,
        evaluation_contract_version=evaluation_contract_version,
    )
    if evaluation_dict != expected:
        raise ValueError(
            "不可达证据与 evaluate_unreachable 固定失败字典不一致："
            "不得伪造不可达结果"
        )

    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / EVIDENCE_JSON_NAME
    payload = {
        "schema": EVIDENCE_SCHEMA,
        "kind": "unreachable",
        "identity": normalized_identity,
        "protocol": protocol.to_dict(),
        "protocol_hash": protocol.hash,
        "evaluation": evaluation_dict,
        "evaluation_sha256": sha256_payload(evaluation_dict),
    }
    atomic_write_text(json_path, canonical_json(payload) + "\n")
    return {EVIDENCE_JSON_ARTIFACT: _artifact_entry(json_path)}


def _build_unreachable_evaluation(
    payload: Mapping[str, Any],
    protocol: EvaluationProtocol,
    verified: Mapping[str, Path],
    *,
    evaluation_contract_version: str | None = None,
) -> dict[str, Any]:
    """由已校验 JSON 重建并核对不可达固定失败字典。

    重算时必须使用与写入/重评分一致的生效版本（``evaluation_contract_version``），
    否则版本字段（legacy 19 键 vs v2/v3 23 键）会与已存记录不逐字节一致。
    """
    if payload.get("kind") != "unreachable":
        raise EvidenceIntegrityError(
            f"read_unreachable_evidence 只接受 kind='unreachable'："
            f"{payload.get('kind')!r}"
        )
    evaluation = payload.get("evaluation")
    if not isinstance(evaluation, Mapping):
        raise EvidenceIntegrityError("unreachable 证据缺少 evaluation 字典")
    evaluation_dict = dict(evaluation)
    stored_sha = payload.get("evaluation_sha256")
    if not isinstance(stored_sha, str) or stored_sha != sha256_payload(evaluation_dict):
        raise EvidenceIntegrityError(
            "unreachable 证据的 evaluation_sha256 与内容不符"
        )
    if evaluation_dict.get("schema") != EVALUATION_SCHEMA:
        raise EvidenceIntegrityError(
            f"不可达评价 schema 不支持：{evaluation_dict.get('schema')!r}"
        )
    if evaluation_dict.get("status") != "failed":
        raise EvidenceIntegrityError("不可达评价 status 必须为 'failed'")
    if evaluation_dict.get("safe_complete_success") is not False:
        raise EvidenceIntegrityError(
            "不可达评价的 safe_complete_success 必须为 False"
        )
    if evaluation_dict.get("contact_success") is not False:
        raise EvidenceIntegrityError("不可达评价的 contact_success 必须为 False")
    if evaluation_dict.get("protocol_hash") != protocol.hash:
        raise EvidenceIdentityError(
            "不可达评价的 protocol_hash 与协议不一致"
        )
    reason = evaluation_dict.get("failure_reason")
    if not isinstance(reason, str) or not reason:
        raise EvidenceIntegrityError("不可达评价缺少 failure_reason")
    expected = evaluate_unreachable(
        protocol,
        reason=reason,
        evaluation_contract_version=evaluation_contract_version,
    )
    if evaluation_dict != expected:
        raise EvidenceIntegrityError(
            "不可达评价与 evaluate_unreachable 固定失败字典不一致"
        )
    return evaluation_dict


def read_unreachable_evidence(
    source: Path,
    *,
    identity: Mapping[str, str],
    artifacts: Mapping[str, Any],
    evaluation_contract_version: str | None = None,
) -> tuple[dict[str, Any], EvaluationProtocol]:
    """读回球不可达专门失败证据（``kind="unreachable"``）。

    ``evaluation_contract_version`` 必须与写入时一致；调用方通常先由
    已存 evaluation 记录解析版本后再传入。
    """
    payload, protocol, _root, verified = _read_evidence_document(
        Path(source), identity=identity, artifacts=artifacts
    )
    _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    evaluation = _build_unreachable_evaluation(
        payload,
        protocol,
        verified,
        evaluation_contract_version=evaluation_contract_version,
    )
    return evaluation, protocol


def _load_completion(
    completion_path: Path, task: TaskSpec, attempt_id: str
) -> AttemptResult:
    """解析 completion.json 并核对任务身份（不据此单独决定有效终态）。"""
    try:
        completion = AttemptResult.load(completion_path)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        raise EvidenceIntegrityError(
            f"completion.json 无法解析：{exc}"
        ) from exc
    if completion.schema_version != ATTEMPT_SCHEMA_VERSION:
        raise EvidenceIntegrityError(
            f"completion schema 不支持：{completion.schema_version!r}"
        )
    if completion.task_id != task.task_id:
        raise EvidenceIdentityError(
            f"completion.task_id 与任务不一致：{completion.task_id!r}"
        )
    if completion.attempt_id != attempt_id:
        raise EvidenceIdentityError(
            f"completion.attempt_id 与目录不一致：{completion.attempt_id!r}"
        )
    metadata = completion.execution_metadata
    if isinstance(metadata, Mapping):
        expected_metadata = {
            "mode": task.mode,
            "candidate_id": task.candidate_id,
            "case_id": task.case_id,
            "physics_condition_id": task.physics_condition_id,
        }
        for field, value in expected_metadata.items():
            if field in metadata and metadata[field] != value:
                raise EvidenceIdentityError(
                    f"completion.execution_metadata.{field} 与任务不一致："
                    f"{metadata[field]!r} != {value!r}"
                )
    return completion


def _require_mapping_artifacts(completion: AttemptResult) -> Mapping[str, Any]:
    """completion.artifacts 必须是映射。"""
    artifacts = completion.artifacts
    if not isinstance(artifacts, Mapping):
        raise EvidenceIntegrityError("completion.artifacts 必须是映射")
    return artifacts


def _read_completion_evaluation_artifact(
    completion: AttemptResult, attempt_dir: Path
) -> dict[str, Any] | None:
    """读取并校验 completion 中记录的 evaluation.json（若有）。"""
    artifacts = _require_mapping_artifacts(completion)
    entry = artifacts.get("evaluation")
    if entry is None:
        return None
    if isinstance(entry, str):
        relative = entry
        expected_sha256 = None
        expected_size = None
    elif isinstance(entry, Mapping):
        relative = entry.get("path")
        if not isinstance(relative, str) or not relative:
            raise EvidenceIntegrityError("evaluation artifact 缺少合法 path")
        expected_sha256 = _decode_sha256(
            entry.get("sha256"), field="artifact.evaluation.sha256"
        )
        raw_size = entry.get("size")
        expected_size = (
            _decode_int(raw_size, field="artifact.evaluation.size")
            if raw_size is not None
            else None
        )
    else:
        raise EvidenceIntegrityError(
            "evaluation artifact 条目格式不支持："
            f"{type(entry).__name__}"
        )
    path = _resolve_within_root(
        attempt_dir.resolve(), relative, field="artifact 'evaluation'"
    )
    if not path.is_file():
        raise EvidenceIntegrityError("completion 记录的 evaluation.json 缺失")
    if expected_size is not None and path.stat().st_size != expected_size:
        raise EvidenceIntegrityError("evaluation.json 大小与 completion 记录不符")
    if expected_sha256 is not None and sha256_file(path) != expected_sha256:
        raise EvidenceIntegrityError("evaluation.json 摘要与 completion 记录不符")
    payload = _read_json_file(path, what="evaluation.json")
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError("evaluation.json 顶层必须是字典")
    return dict(payload)


def _normalize_contract_version(version: Any, *, field: str) -> str:
    """校验评分合同版本属于白名单，返回原字符串。"""
    if (
        not isinstance(version, str)
        or version not in EVALUATION_CONTRACT_VERSIONS
    ):
        raise EvidenceIntegrityError(
            f"{field} 的评分合同版本不支持：{version!r}；"
            f"可用版本：{list(EVALUATION_CONTRACT_VERSIONS)}"
        )
    return version


def _evaluation_contract_version_from_evaluation(
    evaluation: Mapping[str, Any] | None,
) -> str | None:
    """从已存 evaluation 字典读回评分合同版本（旧结果无该键→None）。"""
    if not isinstance(evaluation, Mapping):
        return None
    version = evaluation.get("evaluation_contract_version")
    if version is None:
        return None
    return _normalize_contract_version(version, field="已存 evaluation")


def _completion_recorded_contract_version(
    completion: AttemptResult, attempt_dir: Path
) -> str | None:
    """从 completion 已记录内容读回评分合同版本。

    读取顺序：completion 声明的 ``evaluation.json`` → ``completion.metrics``
    → ``completion.execution_metadata``；旧 v2/legacy completion 这些位置都
    没有版本字段，返回 ``None``，由调用方按 legacy 处理。
    """
    recorded_evaluation = _read_completion_evaluation_artifact(
        completion, attempt_dir
    )
    version = _evaluation_contract_version_from_evaluation(recorded_evaluation)
    if version is not None:
        return version
    metrics = completion.metrics
    if isinstance(metrics, Mapping):
        version = metrics.get("evaluation_contract_version")
        if version is not None:
            return _normalize_contract_version(
                version, field="completion.metrics"
            )
    metadata = completion.execution_metadata
    if isinstance(metadata, Mapping):
        version = metadata.get("evaluation_contract_version")
        if version is not None:
            return _normalize_contract_version(
                version, field="completion.execution_metadata"
            )
    return None


def _resolve_rescore_contract_version(
    task: TaskSpec,
    *,
    explicit: str | None = None,
    recorded_evaluation: Mapping[str, Any] | None = None,
) -> str:
    """解析重评分使用的评分合同版本。

    解析顺序：显式参数 > 已完成记录（completion/evaluation 已存）> 任务
    ``evaluation_contract_version``（v3）> ``legacy_v1``。显式版本与已存
    记录冲突时报错，禁止用不同合同版本重评分已完成的回合（旧 v2 结果必须
    显式传 v2，不能因默认 v3 推断而改变语义）。

    Args:
        task: 被校验任务。
        explicit: 调用方显式指定版本（可空）。
        recorded_evaluation: completion 记录的 evaluation.json（可空）。

    Returns:
        白名单内的生效版本字符串。

    Raises:
        EvidenceIntegrityError: 版本不在白名单，或显式版本与已存记录冲突。
    """
    version: str | None = None
    if explicit is not None:
        version = _normalize_contract_version(
            explicit, field="evaluation_contract_version 显式参数"
        )
    recorded = _evaluation_contract_version_from_evaluation(recorded_evaluation)
    if recorded is not None:
        if version is not None and version != recorded:
            raise EvidenceIntegrityError(
                "显式评分合同版本与已完成记录的版本不一致："
                f"{version!r} != {recorded!r}"
            )
        version = recorded
    if version is not None:
        return version
    task_version = task.evaluation_contract_version
    if task_version is not None:
        return _normalize_contract_version(
            task_version, field="task.evaluation_contract_version"
        )
    return EVALUATION_CONTRACT_VERSION_LEGACY


def _require_verifiable_task(task: TaskSpec) -> TaskSpec:
    """要求任务为可执行且有科学载荷摘要的 v2/v3 任务（v1 旧任务只读）。"""
    if task.schema_version not in (
        TASK_SCHEMA_VERSION_V2,
        TASK_SCHEMA_VERSION_V3,
    ):
        raise ValueError(
            "v1 任务不可执行：证据校验要求 "
            f"{TASK_SCHEMA_VERSION_V2} 或 {TASK_SCHEMA_VERSION_V3}"
            f"（当前 {task.schema_version!r}），请重新物化任务"
        )
    if task.task_payload_sha256 is None:
        raise ValueError(
            "任务缺少 task_payload_sha256 科学载荷摘要，不能进行证据校验"
        )
    if not task.is_executable:
        raise ValueError(
            f"任务不可执行：task_id={task.task_id} schema={task.schema_version!r}"
        )
    return task


def _check_completion_metrics(
    completion: AttemptResult, rescored: Mapping[str, Any]
) -> None:
    """completion.metrics 与重评分结果必须一致，冲突即损坏。"""
    metrics = completion.metrics
    if not isinstance(metrics, Mapping):
        raise EvidenceIntegrityError("completion.metrics 必须是映射")
    for key in ("status", "safe_complete_success", "failure_reason"):
        if key in metrics and metrics[key] != rescored[key]:
            raise EvidenceIntegrityError(
                f"completion.metrics[{key!r}] 与重评分结果冲突："
                f"{metrics[key]!r} != {rescored[key]!r}"
            )


@lru_cache(maxsize=1)
def _effective_physics_identity_version() -> str:
    """返回有效物理身份版本常量（延迟导入，保持证据模块 import 轻量）。

    ``src.sim.episode.physics`` 顶层会间接加载 MuJoCo；证据校验模块在
    import 期不得加载模型，因此这里在首次真正核对物理身份时才导入，保持
    与 ``src.sim.episode.physics.EFFECTIVE_PHYSICS_IDENTITY_VERSION``
    的单一事实来源，不在本模块复制字符串常量。
    """
    from src.sim.episode.physics import (
        EFFECTIVE_PHYSICS_IDENTITY_VERSION,
    )

    return EFFECTIVE_PHYSICS_IDENTITY_VERSION


def _physics_identity_fields(
    identity: Any, *, source: str
) -> tuple[str, str]:
    """提取并校验物理身份映射的版本与 hash（非法即证据冲突）。

    Args:
        identity: 待校验的身份值（应为映射）。
        source: 错误消息中的来源描述（completion 字段或 v12 产物）。

    Returns:
        ``(version, hash)``；hash 保持原大小写，由调用方按小写比较。

    Raises:
        EvidenceIntegrityError: 非映射、版本不受支持、hash 缺失或非法。
    """
    if not isinstance(identity, Mapping):
        raise EvidenceIntegrityError(
            f"{source} 必须是映射，实际为 {type(identity).__name__}"
        )
    expected_version = _effective_physics_identity_version()
    version = identity.get("version")
    if version != expected_version:
        raise EvidenceIntegrityError(
            f"{source} version 不受支持：{version!r}"
            f" != {expected_version!r}"
        )
    raw_hash = identity.get("hash")
    if not isinstance(raw_hash, str) or not raw_hash:
        raise EvidenceIntegrityError(f"{source} hash 缺失或非法：{raw_hash!r}")
    return str(version), raw_hash


class _V12ArtifactIdentity(NamedTuple):
    """v12 产物物理身份的三态结果（R3-02）。

    ``declared`` 表示 completion 是否声明了已通过摘要核验的 v12 产物；
    ``identity`` 是产物顶层的 ``physics_identity`` 映射。两者组合区分：

    * ``declared=False, identity=None``：未声明产物（既有兼容边界）；
    * ``declared=True, identity=None``：已声明产物但身份缺失/显式 ``null``
      （v3 正常终态必须阻断，未形成模型的异常终态仍允许）；
    * ``declared=True, identity=<映射>``：已记录身份，走既有版本/hash 核对。
    """

    declared: bool
    identity: Mapping[str, Any] | None


def _v12_artifact_physics_identity(
    verified: Mapping[str, Path],
) -> _V12ArtifactIdentity:
    """读取已核验 v12 回合产物顶层的 ``physics_identity``（三态，R3-02）。

    只在 completion 确实声明且已通过摘要校验时读取；缺失 v12 产物不是
    R2-03 的强制项（不可达事件/非有限内容会跳过产物写入），因此“未声明
    产物”与“已声明产物顶层未记录身份”必须使用不同状态表达，由
    :func:`_require_physics_identity_binding` 按有效终态决定后者是否强制。
    产物存在但身份字段不是映射时抛完整性错误，不得静默忽略。

    Args:
        verified: ``_verify_artifact_entries`` 返回的 artifact 名 → 绝对路径。

    Returns:
        三态结果；未声明产物为 ``declared=False``，已声明但缺失/``null``
        为 ``declared=True`` 且 ``identity=None``。

    Raises:
        EvidenceIntegrityError: 产物 JSON 无法读取，或 ``physics_identity``
            不是映射。
    """
    path = verified.get(_V12_EPISODE_ARTIFACT)
    if path is None:
        return _V12ArtifactIdentity(declared=False, identity=None)
    payload = _read_json_file(path, what=f"v12 产物 {_V12_EPISODE_ARTIFACT}")
    if not isinstance(payload, Mapping):
        raise EvidenceIntegrityError(f"v12 产物顶层必须是映射：{path}")
    identity = payload.get("physics_identity")
    if identity is None:
        # 已声明产物但缺失/显式 null：保留“产物存在”事实，是否强制由绑定
        # 函数按有效终态决定（正常终态必须阻断，异常终态不得伪造身份）。
        return _V12ArtifactIdentity(declared=True, identity=None)
    if not isinstance(identity, Mapping):
        raise EvidenceIntegrityError(
            "v12 产物 physics_identity 必须是映射，实际为 "
            f"{type(identity).__name__}"
        )
    return _V12ArtifactIdentity(declared=True, identity=identity)


def _require_physics_identity_binding(
    task: TaskSpec,
    completion: AttemptResult,
    *,
    effective_status: str,
    artifact: _V12ArtifactIdentity | None = None,
) -> Mapping[str, Any] | None:
    """绑定任务期望与 completion/v12 产物记录的实际生效物理身份（R2-03）。

    worker 在正常成功路径把 ``effective_physics_identity`` 写入
    ``completion.execution_metadata``；v12 回合产物顶层也可能持久化同一
    ``physics_identity``。离线 verify/rescore 必须与 worker 使用同一语义，
    否则同一合法 v3 任务会出现 worker 拒绝、verify 仍 validated 的矛盾。

    规则：

    * v3 且任务携带 ``effective_physics_hash`` 时，``ok``/``failed`` 正常
      终态必须存在实际身份，且版本、hash 均与任务期望一致；
    * 未声明 v12 产物保持既有兼容边界；已声明且摘要核验通过的产物顶层
      ``physics_identity`` 缺失/``null`` 与“completion 缺少身份”同义，
      正常终态必须拒绝（R3-02），不得因另一个身份入口存在而跳过；
    * ``timeout``/``error``/``interrupted``/``unknown`` 允许缺失（失败/超时
      尚未形成模型身份，不得伪造），但一旦 completion 或产物记录身份就必须
      核对；
    * v2 legacy 缺字段保持兼容（不新增强制）；completion 与产物同时记录身份
      时必须同源一致，避免两个入口对同一事实给出不同判断。

    Args:
        task: v2/v3 可执行任务（调用方已完成 ``_require_verifiable_task``）。
        completion: 已解析的 ``completion.json`` 记录。
        effective_status: 运行判定给出的有效终态。
        artifact: v12 产物身份三态（未声明/缺失/已记录）；``None`` 等价于
            未声明产物。

    Returns:
        经核对的实际物理身份映射；任意入口都未记录时为 ``None``。

    Raises:
        EvidenceIntegrityError: 正常终态缺失身份（completion 或已声明 v12
            产物）、版本/hash 冲突，或 completion 与产物身份不一致。
    """
    expected_hash = task.effective_physics_hash
    require_task_binding = (
        task.schema_version == TASK_SCHEMA_VERSION_V3
        and isinstance(expected_hash, str)
        and bool(expected_hash)
    )
    metadata = completion.execution_metadata
    recorded: Any = None
    if isinstance(metadata, Mapping):
        recorded = metadata.get(_EFFECTIVE_PHYSICS_IDENTITY_FIELD)
    recorded_version = ""
    recorded_hash = ""
    requires_record = require_task_binding and effective_status in (
        "ok",
        "failed",
    )
    if recorded is None:
        if requires_record:
            raise EvidenceIntegrityError(
                "v3 任务正常终态（ok/failed）缺少 "
                "completion.execution_metadata."
                f"{_EFFECTIVE_PHYSICS_IDENTITY_FIELD}，无法证明实际生效"
                "物理身份与 task.effective_physics_hash 一致"
            )
    else:
        recorded_version, recorded_hash = _physics_identity_fields(
            recorded,
            source=(
                "completion.execution_metadata."
                f"{_EFFECTIVE_PHYSICS_IDENTITY_FIELD}"
            ),
        )
    artifact_fields: tuple[str, str] | None = None
    if artifact is not None and artifact.declared:
        if artifact.identity is None:
            # R3-02：已声明且摘要核验通过的产物缺身份，与 completion 缺身份
            # 同义；正常终态不得因另一入口存在而跳过该必需事实。
            if requires_record:
                raise EvidenceIntegrityError(
                    "v3 任务正常终态（ok/failed）已声明 v12 产物 "
                    f"{_V12_EPISODE_ARTIFACT} 但缺少 physics_identity，"
                    "无法证明产物实际生效物理身份与 "
                    "task.effective_physics_hash 一致"
                )
        else:
            artifact_fields = _physics_identity_fields(
                artifact.identity, source="v12 产物 physics_identity"
            )
    if require_task_binding:
        expected = str(expected_hash).lower()
        if recorded_hash and recorded_hash.lower() != expected:
            raise EvidenceIntegrityError(
                "completion.execution_metadata."
                f"{_EFFECTIVE_PHYSICS_IDENTITY_FIELD}.hash 与 "
                f"task.effective_physics_hash 冲突："
                f"{recorded_hash} != {expected_hash}"
            )
        if (
            artifact_fields is not None
            and artifact_fields[1].lower() != expected
        ):
            raise EvidenceIntegrityError(
                "v12 产物 physics_identity.hash 与 "
                f"task.effective_physics_hash 冲突："
                f"{artifact_fields[1]} != {expected_hash}"
            )
    if (
        recorded is not None
        and artifact_fields is not None
        and (recorded_version, recorded_hash.lower())
        != (artifact_fields[0], artifact_fields[1].lower())
    ):
        raise EvidenceIntegrityError(
            "completion.execution_metadata."
            f"{_EFFECTIVE_PHYSICS_IDENTITY_FIELD} 与 v12 产物 "
            "physics_identity 不一致："
            f"{recorded_hash}/{recorded_version} != "
            f"{artifact_fields[1]}/{artifact_fields[0]}"
        )
    if recorded is not None:
        return dict(recorded)
    if artifact is not None and artifact.identity is not None:
        return dict(artifact.identity)
    return None


def verify_attempt_evidence(
    task: TaskSpec,
    completion_path: Path,
    *,
    evaluation_contract_version: str | None = None,
) -> dict[str, Any]:
    """校验一次 attempt 的完整证据链，返回 S3 唯一消费的规范行。

    判定顺序（合同 B / plan L68）：

    1. 运行判定记录缺失 → ``unknown``（不晋级），``success=False``；
    2. 记录明确 ``invalid``（输入/产物身份损坏）→ 返回 ``invalid`` 行阻断；
    3. 主动中断 → ``interrupted`` 非终态行；
    4. ``validated`` 但缺少输入验证记录 → 降级 ``unknown``；
    5. ``validated`` + ``ok``/``failed``：必须有完整证据且重评分与
       completion 记录的 ``evaluation.json`` 全字典相等，否则抛错；
    6. ``validated`` + ``timeout``/``error``：有完整证据保留诊断值但主成功
       仍为 ``False``；无完整证据则诊断 ``unknown``；证据损坏仍抛错；
    7. 不可达专门格式单独校验，成功必为 ``False``。

    Args:
        task: v2/v3 可执行任务（v1 旧任务只读，拒绝校验）。
        completion_path: 真实 ``completion.json`` 路径（``attempt_dir`` 为其父目录）。
        evaluation_contract_version: 显式重评分合同版本；``None`` 时按
            completion/evaluation 已存版本 → 任务版本 → ``legacy_v1``
            的顺序解析（见 ``_resolve_rescore_contract_version``）。

    Returns:
        规范行 dict（JSON 可序列化），键集合见模块文档与 S2 报告。

    Raises:
        ValueError: v1 任务不可执行、身份冲突。
        EvidenceIntegrityError: 记录/证据/摘要损坏或内容冲突（阻断 phase）。
    """
    task = _require_verifiable_task(task)
    completion_path = Path(completion_path)
    attempt_dir = completion_path.parent
    attempt_id = _attempt_id_from_dir(attempt_dir)
    protocol = _protocol_from_task(task)
    identity = _task_identity(task, attempt_id)
    row = _base_row(task, attempt_id)
    _set_row_artifact_digests(row, attempt_dir)

    input_validation = read_input_validation(attempt_dir)
    resolution = read_attempt_resolution(attempt_dir)

    if resolution is not None:
        _check_resolution_identity(resolution, task, attempt_id)
        validation_status = str(resolution["validation_status"])
        effective_status = str(resolution["effective_status"])
        error_kind = resolution.get("error_kind")
        reason = resolution.get("reason")
        row["resolution_reason"] = reason
        if input_validation is not None:
            # resolution 已明确隔离为输入完整性无效时，validated=False 是
            # 期望事实而非身份冲突；其余情况仍要求 validated=True。
            _check_input_validation_identity(
                input_validation,
                task,
                attempt_id,
                require_validated=not (
                    validation_status == "invalid"
                    and error_kind == "input_integrity_error"
                ),
            )
        if validation_status == "invalid" or error_kind in (
            "input_integrity_error",
            "artifact_integrity_error",
        ):
            if error_kind is None:
                raise EvidenceIdentityError(
                    "resolution 标记 invalid 但未给出输入/产物损坏原因"
                )
            return _finalize_row(
                row,
                effective_status=effective_status,
                validation_status="invalid",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or str(error_kind),
                error_kind=str(error_kind) if error_kind is not None else None,
            )
        if effective_status == "interrupted" or error_kind == "interrupted":
            # R1-06：中断分支必须先核对运行判定绑定的记录摘要，再保持非终态。
            # 允许缺少完整轨迹，但任何已声明的 artifact 损坏都不得被忽略。
            _check_resolution_binding(
                resolution,
                completion_exists=completion_path.is_file(),
                completion_sha256=row["completion_sha256"],
                input_validation_exists=(
                    attempt_dir / INPUT_VALIDATION_NAME
                ).is_file(),
                input_validation_sha256=row["input_validation_sha256"],
            )
            if completion_path.is_file():
                completion = _load_completion(
                    completion_path, task, attempt_id
                )
                _set_completion_row_fields(row, completion)
                declared_artifacts = _require_mapping_artifacts(completion)
                verified_paths: dict[str, Path] = {}
                if declared_artifacts:
                    verified_paths = _verify_artifact_entries(
                        attempt_dir, declared_artifacts
                    )
                # R2-03：中断允许缺失身份，但已记录身份必须与任务/产物核对。
                _require_physics_identity_binding(
                    task,
                    completion,
                    effective_status="interrupted",
                    artifact=_v12_artifact_physics_identity(
                        verified_paths
                    ),
                )
            return _finalize_row(
                row,
                effective_status="interrupted",
                validation_status=(
                    validation_status
                    if validation_status in VALIDATION_STATUSES
                    else "unknown"
                ),
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "interrupted",
                error_kind="interrupted",
            )
        _check_resolution_binding(
            resolution,
            completion_exists=completion_path.is_file(),
            completion_sha256=row["completion_sha256"],
            input_validation_exists=(
                attempt_dir / INPUT_VALIDATION_NAME
            ).is_file(),
            input_validation_sha256=row["input_validation_sha256"],
        )
        row["error_kind"] = (
            str(error_kind) if error_kind is not None else None
        )
        if validation_status == "unknown":
            # R2-01：非终态/unknown 也要核验已声明产物；坏产物不得被
            # unknown 降级掩盖（损坏优先于「无法完全验证」）。
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "validation_unknown",
                error_kind=row["error_kind"],
            )
        if input_validation is None:
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason="input_validation_missing",
                error_kind=row["error_kind"],
            )
        if validation_status != "validated":
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "validation_status_unknown",
                error_kind=row["error_kind"],
            )
        if effective_status in ("ok", "failed"):
            if not completion_path.is_file():
                raise EvidenceIntegrityError(
                    "resolution 认为有效正常终态但 completion.json 缺失"
                )
            completion = _load_completion(completion_path, task, attempt_id)
            _set_completion_row_fields(row, completion)
            return _verify_normal_evaluation(
                row,
                task=task,
                attempt_dir=attempt_dir,
                completion=completion,
                completion_path=completion_path,
                protocol=protocol,
                identity=identity,
                effective_status=effective_status,
                requested_contract_version=evaluation_contract_version,
            )
        if effective_status in ("timeout", "error"):
            if not completion_path.is_file():
                return _finalize_row(
                    row,
                    effective_status=effective_status,
                    validation_status="validated",
                    diagnostic_status="unknown",
                    safe_complete_success=False,
                    success=False,
                    failure_reason=reason or effective_status,
                    error_kind=row["error_kind"] or effective_status,
                )
            completion = _load_completion(completion_path, task, attempt_id)
            _set_completion_row_fields(row, completion)
            return _verify_degraded_diagnostics(
                row,
                task=task,
                attempt_dir=attempt_dir,
                completion=completion,
                protocol=protocol,
                identity=identity,
                effective_status=effective_status,
                resolution_reason=reason,
                requested_contract_version=evaluation_contract_version,
            )
        if effective_status == "unknown":
            _verify_declared_completion_artifacts(
                attempt_dir=attempt_dir,
                completion_path=completion_path,
                task=task,
                attempt_id=attempt_id,
                row=row,
            )
            return _finalize_row(
                row,
                effective_status="unknown",
                validation_status="unknown",
                diagnostic_status="unknown",
                safe_complete_success=False,
                success=False,
                failure_reason=reason or "effective_status_unknown",
                error_kind=row["error_kind"],
            )
        raise ValueError(
            f"resolution.effective_status 与 validated 状态组合非法："
            f"{effective_status!r}"
        )

    # 运行判定缺失：即使 completion 看起来正常，也不得晋级；但已存在的
    # completion 及其声明 artifact 仍必须完整可核验（损坏优先于 unknown，
    # 否则坏产物会被 resolution 缺失降级掩盖）。
    if input_validation is not None:
        _check_input_validation_identity(
            input_validation, task, attempt_id, require_validated=False
        )
    if completion_path.is_file():
        completion = _load_completion(completion_path, task, attempt_id)
        declared_artifacts = _require_mapping_artifacts(completion)
        verified_paths: dict[str, Path] = {}
        if declared_artifacts:
            verified_paths = _verify_artifact_entries(
                attempt_dir, declared_artifacts
            )
        # R2-03：判定缺失同样不得掩盖已记录物理身份与任务/v12 产物冲突。
        _require_physics_identity_binding(
            task,
            completion,
            effective_status="unknown",
            artifact=_v12_artifact_physics_identity(verified_paths),
        )
    _set_row_artifact_digests(row, attempt_dir)
    return _finalize_row(
        row,
        effective_status="unknown",
        validation_status="unknown",
        diagnostic_status="unknown",
        safe_complete_success=False,
        success=False,
        failure_reason="resolution_missing",
        error_kind=None,
    )


def _verify_declared_completion_artifacts(
    *,
    attempt_dir: Path,
    completion_path: Path,
    task: TaskSpec,
    attempt_id: str,
    row: dict[str, Any],
) -> None:
    """核验现存 completion 已声明的产物（R2-01 非终态/unknown 分支）。

    中断/unknown 允许缺少完整轨迹，但运行判定既然绑定了 completion，它声明的
    每个 artifact 都必须完整可核验；缺失、大小或摘要不符时抛
    ``EvidenceIntegrityError``，不得降级为 unknown。completion 不存在是合法
    事实，由调用方按 unknown/interrupted 处理。

    Args:
        attempt_dir: attempt 目录。
        completion_path: ``completion.json`` 路径。
        task: v2 可执行任务。
        attempt_id: attempt 目录名。
        row: 规范行（用于回填 completion 状态/时间字段）。

    Raises:
        EvidenceIntegrityError: completion 身份/schema 冲突，或声明产物损坏。
    """
    if not completion_path.is_file():
        return
    completion = _load_completion(completion_path, task, attempt_id)
    _set_completion_row_fields(row, completion)
    declared_artifacts = _require_mapping_artifacts(completion)
    verified_paths: dict[str, Path] = {}
    if declared_artifacts:
        verified_paths = _verify_artifact_entries(attempt_dir, declared_artifacts)
    # R2-03：unknown 降级不允许掩盖已记录身份与任务/v12 产物的冲突。
    _require_physics_identity_binding(
        task,
        completion,
        effective_status="unknown",
        artifact=_v12_artifact_physics_identity(verified_paths),
    )


def _check_resolution_binding(
    resolution: Mapping[str, Any],
    *,
    completion_exists: bool,
    completion_sha256: str | None,
    input_validation_exists: bool,
    input_validation_sha256: str | None,
) -> None:
    """运行判定的摘要绑定必须与实际文件一致（不绑定也算冲突）。"""
    recorded_completion = resolution.get("completion_sha256")
    if recorded_completion is not None:
        if not completion_exists or completion_sha256 is None:
            raise EvidenceIntegrityError(
                "resolution 绑定了 completion 摘要但 completion.json 缺失"
            )
        if completion_sha256 != recorded_completion:
            raise EvidenceIntegrityError(
                "completion.json 摘要与运行判定绑定值不符（文件被替换）"
            )
    elif completion_exists:
        raise EvidenceIntegrityError(
            "completion.json 存在但运行判定未绑定其摘要（无法证明一致性）"
        )
    recorded_input = resolution.get("input_validation_sha256")
    if recorded_input is not None:
        if not input_validation_exists or input_validation_sha256 is None:
            raise EvidenceIntegrityError(
                "resolution 绑定了 input_validation 摘要但记录文件缺失"
            )
        if input_validation_sha256 != recorded_input:
            raise EvidenceIntegrityError(
                "input_validation.json 摘要与运行判定绑定值不符（文件被替换）"
            )
    elif input_validation_exists:
        raise EvidenceIntegrityError(
            "input_validation.json 存在但运行判定未绑定其摘要（无法证明一致性）"
        )


def _verify_normal_evaluation(
    row: dict[str, Any],
    *,
    task: TaskSpec,
    attempt_dir: Path,
    completion: AttemptResult,
    completion_path: Path,
    protocol: EvaluationProtocol,
    identity: Mapping[str, str],
    effective_status: str,
    requested_contract_version: str | None = None,
) -> dict[str, Any]:
    """校验 validated ok/failed：完整证据 + 重评分与记录逐字典相等。"""
    artifacts = _require_mapping_artifacts(completion)
    if EVIDENCE_JSON_ARTIFACT not in artifacts:
        raise EvidenceIntegrityError(
            "ok/failed 终态缺少 evidence_json artifact，不能用 CSV/completion 替代证据"
        )
    payload, protocol_read, _root, verified = _read_evidence_document(
        attempt_dir, identity=identity, artifacts=artifacts
    )
    _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    # R2-03：正常终态必须先把“任务期望的生效物理身份”与 completion/v12
    # 产物记录的实际身份绑定，再做重评分；缺失/冲突不得作为 validated 通过。
    _require_physics_identity_binding(
        task,
        completion,
        effective_status=effective_status,
        artifact=_v12_artifact_physics_identity(verified),
    )
    recorded = _read_completion_evaluation_artifact(completion, attempt_dir)
    # 重评分版本在读取证据后、评分前解析：显式参数 > 已存记录 > 任务版本
    # > legacy_v1；旧 v2 完成记录没有版本字段时按 legacy 处理，不得被默认
    # v3 推断改变结果。
    contract_version = _resolve_rescore_contract_version(
        task,
        explicit=requested_contract_version,
        recorded_evaluation=recorded,
    )
    kind = payload.get("kind")
    if kind == "unreachable":
        _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
        unreachable = _build_unreachable_evaluation(
            payload,
            protocol_read,
            verified,
            evaluation_contract_version=contract_version,
        )
        if recorded is not None and recorded != unreachable:
            raise EvidenceIntegrityError(
                "不可达证据与 completion 记录的 evaluation.json 不一致"
            )
        if completion.status != effective_status:
            raise EvidenceIntegrityError(
                "completion.status 与运行判定 effective_status 不一致："
                f"{completion.status!r} != {effective_status!r}"
            )
        _fill_evaluation_fields(row, unreachable)
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="known",
            safe_complete_success=False,
            success=False,
            failure_reason=str(unreachable.get("failure_reason")),
            kind="unreachable",
        )
    if kind != "evaluation":
        raise EvidenceIntegrityError(f"ok/failed 终态证据 kind 非法：{kind!r}")
    _require_digest_artifact(artifacts, EVIDENCE_NPZ_ARTIFACT)
    evidence = _build_evaluation_evidence(payload, verified)
    if not _evidence_is_complete(evidence):
        raise EvidenceIncompleteError(
            "ok/failed 终态证据不完整，不能支持重新评分"
        )
    rescored = evaluate_evidence(
        evidence,
        protocol_read,
        evaluation_contract_version=contract_version,
    )
    if recorded is None:
        raise EvidenceIntegrityError(
            "ok/failed 终态缺少 completion 记录的 evaluation.json，"
            "无法证明重评分一致"
        )
    if recorded != rescored:
        raise EvidenceIntegrityError(
            "证据重评分结果与 completion 记录的 evaluation.json 不逐键一致"
        )
    if completion.status != effective_status:
        raise EvidenceIntegrityError(
            "completion.status 与运行判定 effective_status 不一致："
            f"{completion.status!r} != {effective_status!r}"
        )
    if rescored.get("status") != completion.status:
        raise EvidenceIntegrityError(
            "重评分 status 与 completion.status 不一致："
            f"{rescored.get('status')!r} != {completion.status!r}"
        )
    _check_completion_metrics(completion, rescored)
    if completion_path.is_file() is not True:  # 防御性：调用方已检查
        raise EvidenceIntegrityError("completion.json 缺失")
    _fill_evaluation_fields(row, rescored)
    safe_complete_success = bool(rescored.get("safe_complete_success"))
    success = bool(
        effective_status in ("ok", "failed") and safe_complete_success
    )
    return _finalize_row(
        row,
        effective_status=effective_status,
        validation_status="validated",
        diagnostic_status="known",
        safe_complete_success=safe_complete_success,
        success=success,
        failure_reason=_decode_optional_str(
            rescored.get("failure_reason"), field="evaluation.failure_reason"
        ),
    )


def _verify_degraded_diagnostics(
    row: dict[str, Any],
    *,
    task: TaskSpec,
    attempt_dir: Path,
    completion: AttemptResult,
    protocol: EvaluationProtocol,
    identity: Mapping[str, str],
    effective_status: str,
    resolution_reason: str | None,
    requested_contract_version: str | None = None,
) -> dict[str, Any]:
    """validated timeout/error：有完整证据则保留诊断，但主成功永远为 False。"""
    artifacts = _require_mapping_artifacts(completion)
    # R1-06：任何已声明的 artifact 摘要不符都必须阻断，不能静默降级 unknown。
    verified_paths: dict[str, Path] = {}
    if artifacts:
        verified_paths = _verify_artifact_entries(attempt_dir, artifacts)
    # R2-03：timeout/error 允许缺失身份，但记录/产物一旦携带就必须核对。
    _require_physics_identity_binding(
        task,
        completion,
        effective_status=effective_status,
        artifact=_v12_artifact_physics_identity(verified_paths),
    )
    if EVIDENCE_JSON_ARTIFACT not in artifacts:
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason
            or completion.failure_reason
            or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    try:
        payload, protocol_read, _root, verified = _read_evidence_document(
            attempt_dir, identity=identity, artifacts=artifacts
        )
        _require_digest_artifact(artifacts, EVIDENCE_JSON_ARTIFACT)
    except EvidenceIncompleteError:
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    kind = payload.get("kind")
    recorded = _read_completion_evaluation_artifact(completion, attempt_dir)
    # 降级诊断同样按“显式 > 已存记录 > 任务版本 > legacy”解析版本后再评分；
    # 旧 v2/legacy 完成记录无版本字段时按 legacy 处理。
    contract_version = _resolve_rescore_contract_version(
        task,
        explicit=requested_contract_version,
        recorded_evaluation=recorded,
    )
    if kind == "unreachable":
        unreachable = _build_unreachable_evaluation(
            payload,
            protocol_read,
            verified,
            evaluation_contract_version=contract_version,
        )
        if recorded is not None and recorded != unreachable:
            raise EvidenceIntegrityError(
                "不可达证据与 completion 记录的 evaluation.json 不一致"
            )
        _fill_evaluation_fields(row, unreachable)
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="known",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason
            or str(unreachable.get("failure_reason")),
            error_kind=row["error_kind"] or effective_status,
            kind="unreachable",
        )
    if kind != "evaluation":
        raise EvidenceIntegrityError(f"证据 kind 非法：{kind!r}")
    _require_digest_artifact(artifacts, EVIDENCE_NPZ_ARTIFACT)
    try:
        evidence = _build_evaluation_evidence(payload, verified)
    except EvidenceIncompleteError:
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    if not _evidence_is_complete(evidence):
        return _finalize_row(
            row,
            effective_status=effective_status,
            validation_status="validated",
            diagnostic_status="unknown",
            safe_complete_success=False,
            success=False,
            failure_reason=resolution_reason or effective_status,
            error_kind=row["error_kind"] or effective_status,
        )
    rescored = evaluate_evidence(
        evidence,
        protocol_read,
        evaluation_contract_version=contract_version,
    )
    if recorded is not None and recorded != rescored:
        raise EvidenceIntegrityError(
            "timeout/error 场景证据重评分与 completion 记录的 evaluation.json 不一致"
        )
    _fill_evaluation_fields(row, rescored)
    safe_complete_success = bool(rescored.get("safe_complete_success"))
    return _finalize_row(
        row,
        effective_status=effective_status,
        validation_status="validated",
        diagnostic_status="known",
        safe_complete_success=safe_complete_success,
        success=False,
        failure_reason=resolution_reason
        or _decode_optional_str(
            rescored.get("failure_reason"), field="evaluation.failure_reason"
        )
        or effective_status,
        error_kind=row["error_kind"] or effective_status,
    )


def _evidence_is_complete(evidence: EvaluationEvidence) -> bool:
    """判断证据是否包含可重评分所需的全部历史与限位数组。"""
    values = _array_values_of_evidence(evidence)
    return all(values[name] is not None for name in _COMPLETE_ARRAY_NAMES)
