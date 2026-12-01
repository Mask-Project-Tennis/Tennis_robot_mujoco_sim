# ruff: noqa: I001, PLC0414, UP035, SIM102
# D1 契约 §6 要求显式 `import X as X` 重导出；生成器保留原文件 typing
# 导入与分组风格。BLE001/TRY004/SIM102 为拆分前旧代码既有告警，
# 行为不变，仅在此保留（记入报告）。

"""产物受控读取、新协议安全证据校验与严格来源解析（D1 + T3–T6）。

职责：

* :func:`load_episode_artifacts`：**单会话**受控读取（``artifact_commit.json``
  清单 → 登记文件完整性与哈希 → 完整物化 JSON/NPZ 数组），新协议返回带
  ``generation_id`` 的 :class:`EpisodeArtifacts`；纯旧格式保持原 v2 入口语义。
* :func:`_validate_new_protocol_payload`：新协议（T5/T6）安全证据校验——
  ``scene_snapshot`` 摘要按既有 canonical JSON 规则实算比对、必需角色摘要
  非空；任何新协议信号出现都不得降级 legacy。
* :func:`_verify_and_resolve_sources`：来源解析。新协议（T4）严格模式**只**
  接受快照清单内的角色副本（普通文件、非符号链接、不越界、哈希匹配），
  绝不回退仓库相对路径/记录来源/外部路径；旧格式保留原有“快照 → 外部
  兜底”兼容语义。
* :func:`_verify_model_assets` / :func:`_resolved_model_path` /
  :func:`_verify_loaded_model`：依赖资产与“实际加载模型”的哈希复核；新协议
  只认快照闭包，缺失即明确失败。

本模块的运行期直接依赖为 :mod:`types`、:mod:`encoding`、:mod:`config_codec`、
:mod:`source_paths`、:mod:`dependencies` 与 :mod:`transaction`。完整依赖图与
包级禁入入口以 ``src/sim/artifacts/README.md`` 为唯一事实来源。

``_resolved_model_path`` 语义上属于先解析来源再交给物化，定义在本模块；
:mod:`materialization` 以 ``as`` 重导出同一对象（旧 facade 路径兼容）。
"""

from __future__ import annotations

import logging
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

import numpy as np

from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_NAME as ARTIFACT_COMMIT_NAME,
    ARTIFACT_COMMIT_VERSION as ARTIFACT_COMMIT_VERSION,
    ARTIFACT_JSON_NAME as ARTIFACT_JSON_NAME,
    ARTIFACT_NPZ_NAME as ARTIFACT_NPZ_NAME,
    ArtifactInputSnapshot as ArtifactInputSnapshot,
    ArtifactIntegrityError as ArtifactIntegrityError,
    ASSET_XML_TAGS as ASSET_XML_TAGS,
    DEPENDENCY_ASSET_ROLES as DEPENDENCY_ASSET_ROLES,
    DEPENDENCY_ROLE_MODEL as DEPENDENCY_ROLE_MODEL,
    EPISODE_SCHEMA as EPISODE_SCHEMA,
    EpisodeArtifacts as EpisodeArtifacts,
    INCOMPLETE_MARKER_NAME as INCOMPLETE_MARKER_NAME,
    INPUT_SHA_ROLES as INPUT_SHA_ROLES,
    INPUT_SNAPSHOT_ROLES as INPUT_SNAPSHOT_ROLES,
    SNAPSHOT_DIR_NAME as SNAPSHOT_DIR_NAME,
    SNAPSHOT_MANIFEST_NAME as SNAPSHOT_MANIFEST_NAME,
    SNAPSHOT_ROLES as SNAPSHOT_ROLES,
)
from src.sim.artifacts.config_codec import config_from_dict as config_from_dict
from src.sim.artifacts.encoding import (
    _assets_digest as _assets_digest,
    _canonical_json as _canonical_json,
    _read_json as _read_json,
    _role_file_digest as _role_file_digest,
    _sha256_bytes as _sha256_bytes,
    _sha256_file as _sha256_file,
)
from src.sim.artifacts.source_paths import (
    _model_path_for_profile as _model_path_for_profile,
    _repo_root as _repo_root,
    _role_paths as _role_paths,
)
from src.sim.artifacts.dependencies import (
    _collect_verified_assets as _collect_verified_assets,
    _dependency_entries as _dependency_entries,
    _dependency_section as _dependency_section,
)
from src.sim.artifacts.transaction import (
    ArtifactReadSession as ArtifactReadSession,
    load_artifact_view as load_artifact_view,
)

_LOGGER = logging.getLogger(__name__)

#: 新协议读取时必须非空的角色摘要（T6/E-002）。``runtime``/``task``/``racket``
#: 允许为 None（resolve_v12_config 默认值），因此不列入必需集合。
_REQUIRED_SHA_ROLES: tuple[str, ...] = (
    "robot_profile",
    "model",
    "assets",
    "scene_snapshot",
)
#: v2 NPZ 必须存在的科学数组键（读取时完整物化，不返回 lazy 句柄）。
_ARRAY_KEYS: tuple[str, ...] = (
    "X",
    "U",
    "ball_pos",
    "ball_vel",
    "time",
    "racket_pos",
)
_NEW_PROTOCOL_FLAG_KEY = "artifact_commit_version"
#: 可选 ``objective`` 段（T8）支持的外层 schema 版本。
_OBJECTIVE_SECTION_SCHEMA_VERSION = 1


# ---------------------------------------------------------------------------
# 新协议判定（T5）
# ---------------------------------------------------------------------------


def _is_new_protocol(payload: Mapping[str, Any]) -> bool:
    """``payload`` 是否声明新协议（``artifact_commit_version`` 为当前版本）。"""
    return payload.get(_NEW_PROTOCOL_FLAG_KEY) == ARTIFACT_COMMIT_VERSION


def _path_present(path: Path) -> bool:
    """文件或符号链接是否存在（符号链接也算新协议信号）。"""
    return path.is_file() or path.is_symlink()


def _new_protocol_signals(payload: Mapping[str, Any], output_dir: Path) -> bool:
    """目录/载荷是否出现任一新协议信号（T5：任一信号都不得降级 legacy）。"""
    if payload.get(_NEW_PROTOCOL_FLAG_KEY) is not None:
        return True
    directory = Path(output_dir)
    return _path_present(directory / ARTIFACT_COMMIT_NAME) or _path_present(
        directory / INCOMPLETE_MARKER_NAME
    )


def _resolve_strict_flag(
    payload: Mapping[str, Any],
    output_dir: Path,
    strict: bool | None,
) -> bool:
    """决定来源解析是否走新协议严格模式。

    只要出现新协议信号就必须严格；显式 ``strict=False`` 不能把新协议降级
    成 legacy（T5 红线）。
    """
    if _new_protocol_signals(payload, Path(output_dir)):
        return True
    return bool(strict) if strict is not None else False


# ---------------------------------------------------------------------------
# 新协议安全证据校验（T6 / E-002）
# ---------------------------------------------------------------------------


def _is_empty_evidence_value(value: Any) -> bool:
    """判断快照角色证据值是否为空（None/空串/空容器）。"""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, Mapping):
        return len(value) == 0
    if isinstance(value, (list, tuple, set, frozenset)):
        return len(value) == 0
    return False


def _scene_snapshot_problems(payload: Mapping[str, Any]) -> list[str]:
    """按既有 canonical JSON 规则校验 ``scene_snapshot`` 摘要（E-002）。

    规则：``scene_snapshot`` 必须是非空对象；``input_sha256["scene_snapshot"]``
    必须是非空字符串且等于 ``sha256(_canonical_json(scene))``；若
    ``scene_snapshot["roles"]`` 是 Mapping，则其中属于 ``SNAPSHOT_ROLES``
    的键值必须非空。只校验 payload 内的规范化内容，不重算
    ``snapshot/scene.json`` 文件字节（缩进不同，T6 明确不混用）。
    """
    problems: list[str] = []
    sha_table = payload.get("input_sha256")
    sha_table = sha_table if isinstance(sha_table, Mapping) else {}
    digest = sha_table.get("scene_snapshot")
    scene = payload.get("scene_snapshot")
    if not isinstance(digest, str) or not digest.strip():
        problems.append(
            "payload.input_sha256 缺少 scene_snapshot 摘要（新协议不得为空）"
        )
    if not isinstance(scene, Mapping) or not scene:
        problems.append("payload.scene_snapshot 必须是非空对象")
        return problems
    if isinstance(digest, str) and digest.strip():
        actual = _sha256_bytes(_canonical_json(scene).encode("utf-8"))
        if actual != digest:
            problems.append(
                "scene_snapshot 摘要与场景内容不一致（场景被篡改/损坏）："
                f"期望 {digest}，实际 {actual}"
            )
    roles = scene.get("roles")
    if isinstance(roles, Mapping):
        for role in SNAPSHOT_ROLES:
            if role in roles and _is_empty_evidence_value(roles.get(role)):
                problems.append(f"scene_snapshot.roles[{role!r}] 不得为空")
    return problems


def _objective_value_problems(value: Any, path: str) -> list[str]:
    """递归校验一个值是否为 JSON-safe 原生值（T8 目标证据可选段）。

    允许类型：``None``/``bool``/``str``/``int``/有限 ``float``/字符串键
    ``Mapping``/``list``/``tuple``。拒绝 numpy 标量/数组、非有限浮点数、
    非字符串键与其它自定义对象——这些值即使能被 Python 内存对象保存，也不能
    写入 ``allow_nan=False`` 的 JSON 产物。

    Args:
        value: 待校验值（目标证据的任意一层）。
        path: 当前值的逻辑路径（用于问题信息定位）。

    Returns:
        问题描述列表；空列表表示该值 JSON-safe。
    """
    if value is None or isinstance(value, (bool, str)):
        return []
    if isinstance(value, np.ndarray):
        return [f"{path} 是 numpy 数组（shape={value.shape}），不是 JSON 原生列表"]
    if isinstance(value, np.generic):
        return [f"{path} 是 numpy 标量（dtype={value.dtype}），不是 JSON 原生类型"]
    if isinstance(value, float):
        if not np.isfinite(value):
            return [f"{path} 是非有限浮点数（NaN/Infinity），不可写入 JSON 产物"]
        return []
    if isinstance(value, int):
        return []
    if isinstance(value, Mapping):
        problems: list[str] = []
        for key, item in value.items():
            if not isinstance(key, str):
                problems.append(f"{path} 的键 {key!r} 不是字符串")
                continue
            problems.extend(_objective_value_problems(item, f"{path}.{key}"))
        return problems
    if isinstance(value, (list, tuple)):
        problems = []
        for index, item in enumerate(value):
            problems.extend(_objective_value_problems(item, f"{path}[{index}]"))
        return problems
    return [f"{path} 的类型 {type(value).__name__} 不是 JSON 原生类型"]


def _objective_section_problems(payload: Mapping[str, Any]) -> list[str]:
    """校验可选 ``objective`` 段，返回问题列表（缺失返回空，兼容旧产物）。

    存在时必须满足：``objective`` 是 Mapping；``schema_version`` 是整数 ``1``
    （布尔 ``True`` 不算）；``evidence`` 是 Mapping 且递归 JSON-safe（数值
    有限、数组已编码为列表、键均为字符串）。缺失时**不补填、不报错**——旧
    产物保持旧键集，读取方按“无目标证据”处理。

    Args:
        payload: 已解析的 ``v12_episode_v2`` payload。

    Returns:
        问题描述列表；空列表表示通过（含“缺失”这一兼容路径）。
    """
    if "objective" not in payload:
        return []
    section = payload["objective"]
    if not isinstance(section, Mapping):
        return [(
            "payload.objective 必须是对象，"
            f"收到 {type(section).__name__}"
        )]
    problems: list[str] = []
    version = section.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        problems.append(
            "payload.objective.schema_version 必须是整数 1，"
            f"收到 {version!r}"
        )
    elif version != _OBJECTIVE_SECTION_SCHEMA_VERSION:
        problems.append(
            "payload.objective.schema_version 必须是 1，"
            f"收到 {version!r}"
        )
    evidence = section.get("evidence")
    if not isinstance(evidence, Mapping):
        problems.append(
            "payload.objective.evidence 必须是对象，"
            f"收到 {type(evidence).__name__}"
        )
    else:
        problems.extend(
            _objective_value_problems(evidence, "payload.objective.evidence")
        )
    return problems


def _validate_new_protocol_payload(
    payload: Mapping[str, Any],
    output_dir: Path,
) -> list[str]:
    """校验新协议 payload 的安全与目标证据，返回问题列表（空表示通过）。

    与旧格式的差别：旧产物缺字段只按兼容规则告警（见
    :func:`_verify_and_resolve_sources` legacy 分支），**不得**把新协议空摘要
    当作 legacy 跳过。错误信息带产物目录，便于定位是哪一代被破坏。

    ``objective``（T8）是可选段：缺失表示旧产物/未采集目标证据，不补填也
    不报错；存在时按 :func:`_objective_section_problems` 严格校验。
    """
    problems: list[str] = []
    sha_table = payload.get("input_sha256")
    if not isinstance(sha_table, Mapping):
        problems.append("payload.input_sha256 不是对象，缺少安全证据")
    else:
        for role in _REQUIRED_SHA_ROLES:
            value = sha_table.get(role)
            if not isinstance(value, str) or not value.strip():
                problems.append(f"payload.input_sha256 缺少必需角色摘要：{role}")
    problems.extend(_scene_snapshot_problems(payload))
    problems.extend(_objective_section_problems(payload))
    if problems:
        _LOGGER.warning(
            "新协议产物安全证据不完整（目录 %s）：%s",
            output_dir,
            "; ".join(problems),
        )
    return problems


# ---------------------------------------------------------------------------
# 快照 manifest 与角色文件
# ---------------------------------------------------------------------------


def _snapshot_entries_from_manifest(
    manifest: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """从快照清单对象提取 ``role -> entry`` 映射（磁盘/会话内读取共用）。"""
    entries: dict[str, dict[str, Any]] = {}
    for entry in manifest.get("files", []):
        if isinstance(entry, Mapping) and entry.get("role"):
            entries[str(entry["role"])] = dict(entry)
    return entries


def _snapshot_entries(output_dir: Path) -> dict[str, dict[str, Any]]:
    """读取快照 manifest，返回 ``role -> entry`` 映射（缺失则空）。"""
    manifest_path = Path(output_dir) / SNAPSHOT_DIR_NAME / SNAPSHOT_MANIFEST_NAME
    if not manifest_path.is_file():
        return {}
    return _snapshot_entries_from_manifest(_read_json(manifest_path))
def _external_source_for_role(
    payload: Mapping[str, Any], role: str
) -> Path | None:
    """按 payload 的 config 快照解析角色的外部源文件路径。"""
    config = config_from_dict(payload["config"])
    return _role_paths(config).get(role)
def _strict_snapshot_path(
    output_dir: Path,
    relative: str,
    role: str,
) -> tuple[Path | None, list[str]]:
    """严格解析快照内角色文件路径（T4），返回 ``(路径, 问题列表)``。

    约束：相对 POSIX 路径、无 ``..``/空段/反斜杠、逐级不允许符号链接、
    必须是普通文件、``resolve()`` 后仍位于本代快照目录内。任何一项不满足
    都返回问题而不是抛异常（由调用方聚合后统一拒绝）。
    """
    if not relative:
        return None, [f"{role} 快照条目缺少 relative_path"]
    if "\\" in relative:
        return None, [f"{role} 快照相对路径含反斜杠，拒绝解析：{relative}"]
    posix = PurePosixPath(relative)
    if posix.is_absolute():
        return None, [f"{role} 快照相对路径不得为绝对路径：{relative}"]
    if any(part in ("", "..") for part in posix.parts):
        return None, [f"{role} 快照相对路径不得包含 .. 或空段：{relative}"]
    root = (Path(output_dir) / SNAPSHOT_DIR_NAME).resolve()
    current = root
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            return None, [f"{role} 快照路径含符号链接，拒绝消费：{relative}"]
    if not current.is_file():
        return None, [f"{role} 快照文件缺失或不是普通文件：{relative}"]
    try:
        resolved = current.resolve()
    except OSError as exc:  # pragma: no cover - 并发删除/权限问题
        return None, [f"{role} 快照文件无法解析：{relative}（{exc}）"]
    if not resolved.is_relative_to(root):
        return None, [f"{role} 快照路径逃逸出本代快照目录，拒绝回放：{relative}"]
    return resolved, []
def _resolve_snapshot_sources_strict(
    payload: Mapping[str, Any],
    output_dir: Path,
) -> tuple[dict[str, Path], list[str]]:
    """严格来源解析（T4）：只从快照 manifest 角色条目取已校验副本。

    每个出现的角色：manifest 条目必须有 sha256，且与
    ``payload.input_sha256`` 一致；文件必须通过
    :func:`_strict_snapshot_path` 的普通文件/非符号链接/不越界约束；字节
    摘要（EOL 归一化角色按归一化规则）必须与清单一致。``model`` 角色必须
    存在且匹配，否则明确失败，绝不回退仓库相对路径或记录来源。
    """
    entries = _snapshot_entries(output_dir)
    sha_table = payload.get("input_sha256")
    sha_table = sha_table if isinstance(sha_table, Mapping) else {}
    resolved: dict[str, Path] = {}
    problems: list[str] = []
    for role in SNAPSHOT_ROLES:
        entry = entries.get(role)
        expected = str(sha_table.get(role) or "")
        if entry is None:
            if expected or role in ("robot_profile", "model"):
                problems.append(
                    f"{role} 快照清单条目缺失（新协议不得回退仓库/外部来源）"
                )
            continue
        entry_sha = str(entry.get("sha256") or "")
        if not entry_sha:
            problems.append(f"{role} 快照清单条目缺少 sha256，无法校验")
            continue
        if expected and entry_sha != expected:
            problems.append(
                f"{role} 快照清单摘要与产物 input_sha256 不一致"
                f"（清单被篡改/跨代）：{entry_sha} != {expected}"
            )
            continue
        candidate, role_problems = _strict_snapshot_path(
            output_dir, str(entry.get("relative_path") or ""), role
        )
        problems.extend(role_problems)
        if candidate is None:
            continue
        try:
            actual = _role_file_digest(candidate, role)
        except OSError as exc:  # pragma: no cover - 并发删除/权限问题
            problems.append(f"{role} 快照副本不可读：{candidate}（{exc}）")
            continue
        if actual != entry_sha:
            problems.append(
                f"{role} 快照副本哈希与清单不一致（快照被篡改/损坏，拒绝回放）："
                f"{candidate}"
            )
            continue
        resolved[role] = candidate
    if "model" not in resolved:
        problems.append(
            "model 快照副本缺失或哈希不一致，新协议不得回退外部模型"
        )
    return resolved, problems
# ---------------------------------------------------------------------------
# 依赖资产校验（T4/T6）
# ---------------------------------------------------------------------------


def _verify_new_protocol_assets(
    payload: Mapping[str, Any],
    output_dir: Path,
) -> list[str]:
    """新协议依赖闭包校验：只认快照内副本（T4），失败返回问题列表。"""
    directory = Path(output_dir)
    problems: list[str] = []
    section = _dependency_section(payload)
    if not isinstance(section, Mapping) or int(section.get("version") or 0) < 1:
        return [
            (
                "新协议 payload 缺少 dependencies 段（装配依赖清单），"
                "无法证明装配闭包"
            )
        ]
    raw_files = [
        dict(item) for item in section.get("files") or [] if isinstance(item, Mapping)
    ]
    if not raw_files:
        problems.append("新协议依赖清单 files 为空，无法证明装配闭包")
    try:
        entries, _legacy = _dependency_entries(payload)
    except ValueError as exc:
        return [f"新协议依赖清单无法解析：{exc}"]
    for item in entries:
        if not str(item.get("snapshot_path") or ""):
            label = str(item.get("asset_id") or item.get("relative_path") or "<未知>")
            problems.append(
                f"依赖条目缺少 snapshot_path，新协议不得回退仓库/记录来源：{label}"
            )
    view: dict[str, Any] = {
        "dependencies": section,
        "snapshot_dir": str(directory / SNAPSHOT_DIR_NAME),
    }
    _resolved, dependency_problems = _collect_verified_assets(
        view, _repo_root(), snapshot_only=True
    )
    problems.extend(dependency_problems)
    missing_dependencies = [
        str(item) for item in section.get("missing") or []
    ]
    if missing_dependencies:
        problems.append(
            "写入时装配依赖缺失（回放无法保证装配闭包）："
            + ", ".join(missing_dependencies)
        )
    assets_section = payload.get("assets")
    if not isinstance(assets_section, Mapping):
        problems.append("新协议 payload 缺少 assets 段")
        return problems
    asset_files = [
        dict(item)
        for item in assets_section.get("files") or []
        if isinstance(item, Mapping)
    ]
    dependency_assets = [
        item for item in entries if str(item.get("role")) in DEPENDENCY_ASSET_ROLES
    ]
    dependency_index = {
        (str(item.get("role")), str(item.get("sha256"))): item
        for item in dependency_assets
    }
    for item in asset_files:
        kind = str(item.get("kind") or "")
        sha = str(item.get("sha256") or "")
        if (kind, sha) not in dependency_index:
            problems.append(
                "payload.assets.files 与依赖清单不一致（kind="
                f"{kind or '<空>'}，sha256={sha[:12] or '<空>'}…）"
            )
    if len(asset_files) != len(dependency_assets):
        problems.append(
            f"payload.assets.files 条目数({len(asset_files)})与依赖清单资产条目"
            f"({len(dependency_assets)})不一致"
        )
    expected_digest = str(sha_table_value(payload, "assets") or "")
    if not expected_digest:
        problems.append("payload.input_sha256 缺少 assets 摘要（新协议不得为空）")
    elif _assets_digest(asset_files) != expected_digest:
        problems.append("依赖资产聚合哈希不一致（input_sha256['assets']）")
    return problems


def sha_table_value(payload: Mapping[str, Any], role: str) -> Any:
    """读取 ``payload.input_sha256[role]``（非 Mapping 时返回 None）。"""
    sha_table = payload.get("input_sha256")
    if not isinstance(sha_table, Mapping):
        return None
    return sha_table.get(role)


def _verify_model_assets(
    payload: Mapping[str, Any],
    output_dir: Path,
    *,
    strict: bool | None = None,
) -> list[str]:
    """校验依赖资产（mesh/texture）哈希，返回问题列表（空表示通过）。

    新协议（T4）走 :func:`_verify_new_protocol_assets`：依赖清单必须存在且
    每项有 ``snapshot_path``，只允许快照内副本（普通文件/非符号链接/不越界/
    哈希匹配），``payload.assets.files`` 与依赖条目集合与哈希一致，
    ``input_sha256["assets"]`` 重算一致；任何外部回退都会被记为问题。

    旧格式保留原兼容逻辑：新产物（``input_sha256`` 含 ``assets`` 键）逐个
    校验 payload 记录的资产文件并核对聚合哈希；候选顺序为仓库内路径 →
    产物记录的来源 → 快照副本，前两类存在但哈希不符即拒绝。旧产物没有
    该段时只告警跳过（legacy）。

    Args:
        payload: ``v12_episode_v2`` 产物字典。
        output_dir: 产物目录（快照位于其下的 ``snapshot/``）。
        strict: 是否强制新协议严格校验；``None`` 时按 payload 是否声明新
            协议自动判定。

    Returns:
        问题列表；空列表表示资产字节与写入时一致。
    """
    use_strict = _is_new_protocol(payload) if strict is None else bool(strict)
    if use_strict:
        return _verify_new_protocol_assets(payload, Path(output_dir))
    sha_table = payload.get("input_sha256") or {}
    if "assets" not in sha_table:
        _LOGGER.warning(
            "产物缺少依赖资产哈希（旧 artifact），跳过 mesh/texture 校验：%s",
            output_dir,
        )
        return []
    expected_digest = str(sha_table.get("assets") or "")
    section = payload.get("assets") or {}
    files = [dict(item) for item in section.get("files") or [] if isinstance(item, Mapping)]
    missing_at_write = [str(item) for item in section.get("missing") or []]

    problems: list[str] = []
    if missing_at_write:
        problems.append(
            "写入时依赖资产缺失（回放无法保证几何一致）："
            + ", ".join(missing_at_write)
        )

    dependency_section = _dependency_section(payload)
    dependency_files = [
        dict(item)
        for item in (dependency_section or {}).get("files") or []
        if isinstance(item, Mapping)
    ]
    snapshot_dir = Path(output_dir) / SNAPSHOT_DIR_NAME

    def _snapshot_candidates_for(item: Mapping[str, Any]) -> list[Path]:
        """该资产在快照内的副本候选（自身字段优先，再按依赖清单同源条目）。"""
        candidates: list[Path] = []
        own = item.get("snapshot_path")
        if own:
            candidates.append(snapshot_dir / str(own))
        expected_sha = str(item.get("sha256") or "")
        raw_source = str(item.get("source") or "")
        source_path = Path(raw_source).resolve() if raw_source else None
        for dependency in dependency_files:
            if str(dependency.get("role")) not in ASSET_XML_TAGS:
                continue
            if str(dependency.get("sha256") or "") != expected_sha:
                continue
            recorded = str(dependency.get("source") or "")
            if source_path is not None and recorded:
                if Path(recorded).resolve() != source_path:
                    continue
            snapshot_path = dependency.get("snapshot_path")
            if not snapshot_path:
                continue
            candidate = snapshot_dir / str(snapshot_path)
            if candidate not in candidates:
                candidates.append(candidate)
        return candidates

    manifest_path = Path(output_dir) / SNAPSHOT_DIR_NAME / SNAPSHOT_MANIFEST_NAME
    manifest: dict[str, Any] | None = None
    manifest_files: list[dict[str, Any]] | None = None
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        manifest_assets = manifest.get("assets")
        # 仅当 manifest 的 assets 段确实带 files 键时才逐项比对：快照整体
        # 缺失或旧产物没有该段时，不能凭空要求条目数相等（评审 R12）。
        if isinstance(manifest_assets, Mapping) and "files" in manifest_assets:
            manifest_files = [
                dict(item)
                for item in manifest_assets.get("files") or []
                if isinstance(item, Mapping)
            ]
    if manifest_files is not None:
        if len(manifest_files) != len(files):
            problems.append(
                "manifest 依赖资产条目数"
                f"({len(manifest_files)})与 payload({len(files)})不一致"
            )
        else:
            manifest_sha = {
                str(item.get("relative_path")): str(item.get("sha256"))
                for item in manifest_files
            }
            for item in files:
                relative = str(item.get("relative_path"))
                if manifest_sha.get(relative) != str(item.get("sha256")):
                    problems.append(f"manifest 依赖资产哈希被篡改/不一致：{relative}")

    verified: list[dict[str, Any]] = []
    for item in files:
        relative = str(item.get("relative_path") or "")
        expected_sha = str(item.get("sha256") or "")
        source = str(item.get("source") or "")
        # 第一优先级：仓库内路径与产物记录的来源；只要文件存在就以它们的
        # 字节为准（存在但哈希不符 = 篡改，必须拒绝，不能用快照掩盖）
        direct: list[Path] = []
        if relative and not relative.startswith("external/"):
            direct.append(_repo_root() / relative)
        if source:
            direct.append(Path(source))
        found: Path | None = None
        for candidate in direct:
            if candidate.is_file() and _sha256_file(candidate) == expected_sha:
                found = candidate
                break
        if found is None and not any(candidate.is_file() for candidate in direct):
            # 来源整体消失（换机/清理旧检出）：回退快照副本（M05），仍按同一
            # sha256 校验字节，校验强度不变
            for candidate in _snapshot_candidates_for(item):
                if candidate.is_file() and _sha256_file(candidate) == expected_sha:
                    found = candidate
                    break
        if found is None:
            problems.append(f"依赖资产缺失或哈希不一致：{relative}（source={source}）")
        else:
            verified.append({"relative_path": relative, "sha256": expected_sha})
    if expected_digest and _assets_digest(verified) != expected_digest:
        problems.append("依赖资产聚合哈希不一致（input_sha256['assets']）")

    # F08：装配依赖闭包逐条目校验（按稳定逻辑 asset_id 报错），并核对
    # 快照 manifest 与 payload 的依赖清单一致——防止清单被改小/替换后
    # 仍宣称"闭包已验证"。旧 artifact 没有该段时跳过（legacy 已在上层告警）。
    if (
        dependency_section is not None
        and int(dependency_section.get("version") or 0) >= 1
    ):
        view: dict[str, Any] = {
            "dependencies": dependency_section,
            "snapshot_dir": str(Path(output_dir) / SNAPSHOT_DIR_NAME),
        }
        _resolved, dependency_problems = _collect_verified_assets(view, _repo_root())
        problems.extend(dependency_problems)
        missing_dependencies = [
            str(item) for item in dependency_section.get("missing") or []
        ]
        if missing_dependencies:
            problems.append(
                "写入时装配依赖缺失（回放无法保证装配闭包）："
                + ", ".join(missing_dependencies)
            )
        payload_dependencies = [
            dict(item)
            for item in dependency_section.get("files") or []
            if isinstance(item, Mapping)
        ]
        if manifest is not None and isinstance(manifest.get("dependencies"), Mapping):
            manifest_dependencies = [
                dict(item)
                for item in (manifest.get("dependencies") or {}).get("files") or []
                if isinstance(item, Mapping)
            ]
            if len(manifest_dependencies) != len(payload_dependencies):
                problems.append(
                    "manifest 装配依赖条目数"
                    f"({len(manifest_dependencies)})与 payload"
                    f"({len(payload_dependencies)})不一致"
                )
            else:
                manifest_sha = {
                    str(item.get("asset_id")): str(item.get("sha256"))
                    for item in manifest_dependencies
                }
                for item in payload_dependencies:
                    asset_id = str(item.get("asset_id"))
                    if manifest_sha.get(asset_id) != str(item.get("sha256")):
                        problems.append(
                            f"manifest 装配依赖条目被篡改/不一致：{asset_id}"
                        )
    return problems
def _verify_and_resolve_sources(
    payload: Mapping[str, Any],
    output_dir: Path,
    *,
    strict: bool | None = None,
) -> dict[str, Path]:
    """校验来源并返回回放可用的 ``role -> Path``（T4 严格/legacy 兼容）。

    新协议（任一信号出现）走严格模式：只从 ``snapshot/manifest.json`` 的
    角色条目取摘要并解析本代快照内文件——必须是普通文件、非符号链接、
    ``resolve()`` 后仍在快照目录内、哈希与本代记录一致；``model`` 角色必须
    存在且匹配。**禁止**仓库相对路径/记录来源/外部路径兜底，失败信息前缀
    ``回放来源不可信：``，异常类型 :class:`ArtifactIntegrityError`。

    纯旧格式（无清单、payload 无版本字段、无中断标记）保持原兼容语义：
    快照优先、外部源兜底，``model`` 快照副本存在但哈希不一致时硬拒绝。

    Args:
        payload: v2 产物 payload。
        output_dir: 产物目录（快照根目录）。
        strict: 是否强制严格模式；``None`` 时按目录/载荷信号自动判定；
            新协议信号出现时忽略 ``strict=False``。

    Returns:
        ``role -> Path``（仅包含通过校验的角色）。

    Raises:
        ArtifactIntegrityError: 新协议快照/依赖闭包缺失、越界、符号链接、
            哈希不符或摘要缺失；旧格式则抛 ``ValueError``（同一前缀）。
    """
    directory = Path(output_dir)
    use_strict = _resolve_strict_flag(payload, directory, strict)
    if not use_strict:
        return _verify_and_resolve_sources_legacy(payload, directory)
    problems = list(_validate_new_protocol_payload(payload, directory))
    resolved, role_problems = _resolve_snapshot_sources_strict(payload, directory)
    problems.extend(role_problems)
    problems.extend(_verify_model_assets(payload, directory, strict=True))
    if problems:
        raise ArtifactIntegrityError(
            "回放来源不可信：新协议快照闭包缺失/被篡改或不一致，拒绝回放。"
            f" 详情：{'; '.join(problems)}"
        )
    return resolved
def _verify_and_resolve_sources_legacy(
    payload: Mapping[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """旧格式（legacy）来源解析：快照优先、外部源兜底，保持拆分前语义。"""
    sha_section = payload.get("input_sha256")
    sha_section = sha_section if isinstance(sha_section, Mapping) else {}
    if not str(sha_section.get("scene_snapshot") or ""):
        _LOGGER.warning(
            "旧产物缺少 scene_snapshot 摘要，跳过场景校验（legacy）：%s",
            output_dir,
        )
    expected: dict[str, str] = {
        role: str(sha_section.get(role, "") or "")
        for role in INPUT_SHA_ROLES
        if role not in {"scene_snapshot", "assets"}
    }
    entries = _snapshot_entries(output_dir)
    resolved: dict[str, Path] = {}
    problems: list[str] = []
    role_failures: dict[str, list[str]] = {}
    tampered_snapshots: dict[str, list[str]] = {}
    for role, digest in expected.items():
        if not digest:
            continue
        candidates: list[tuple[str, Path]] = []
        # 机器人描述优先用外部原文件：其相对 model_path 需要按原始目录
        # 解析（快照副本会指向快照内未复制的 mesh 资产，无法编译）；
        # runtime/task/racket/model 优先用快照副本，保证外部修改不影响回放。
        external = _external_source_for_role(payload, role)
        entry = entries.get(role)
        snapshot_path: Path | None = None
        if entry is not None and entry.get("relative_path"):
            snapshot_path = (
                Path(output_dir)
                / SNAPSHOT_DIR_NAME
                / str(entry["relative_path"])
            )
        if role == "robot_profile":
            if external is not None:
                candidates.append(("external", Path(external)))
            if snapshot_path is not None:
                candidates.append(("snapshot", snapshot_path))
        else:
            if snapshot_path is not None:
                candidates.append(("snapshot", snapshot_path))
            if external is not None:
                candidates.append(("external", Path(external)))
        if not candidates:
            role_failures[role] = ["无可用候选来源（快照与外部配置均缺失）"]
            continue
        chosen: Path | None = None
        failures: list[str] = []
        snapshot_mismatch = False
        for origin, candidate_path in candidates:
            if not candidate_path.is_file():
                failures.append(f"{origin} 文件缺失：{candidate_path}")
                continue
            try:
                actual = _role_file_digest(candidate_path, role)
            except OSError as exc:  # pragma: no cover - 并发删除/权限问题
                failures.append(f"{origin} 文件不可读：{candidate_path}（{exc}）")
                continue
            if actual == digest:
                chosen = candidate_path
                break
            failures.append(f"{origin} 哈希不一致：{candidate_path}")
            if origin == "snapshot":
                snapshot_mismatch = True
        if chosen is not None:
            resolved[role] = chosen
        if snapshot_mismatch and role == "model":
            # R11：模型快照存在但内容与产物记录不符 → 快照被篡改/损坏，硬拒绝，
            # 不允许“外部文件碰巧匹配”掩盖快照损坏。其他角色按 R12 语义：
            # 匹配的外部候选即可清除该角色的失败（成功候选优先）。
            tampered_snapshots[role] = failures
        elif chosen is None:
            role_failures[role] = failures
    for role, failures in tampered_snapshots.items():
        problems.append(
            f"{role} 快照副本哈希与产物记录不一致（快照被篡改/损坏，"
            f"拒绝回放）：{'; '.join(failures)}"
        )
    for role, failures in role_failures.items():
        problems.append(f"{role} 所有候选来源均不可用：{'; '.join(failures)}")
    problems.extend(_verify_model_assets(payload, output_dir, strict=False))
    if problems:
        raise ValueError(
            "回放来源不可信：快照缺失/损坏且外部文件哈希不一致，拒绝回放。"
            f" 详情：{'; '.join(problems)}"
        )
    return resolved
def _resolved_model_path(
    payload: Mapping[str, Any], sources: Mapping[str, Path]
) -> Path | None:
    """解析回放要加载的机器人模型文件路径（新协议只认快照）。

    评审 R11：:func:`_verify_and_resolve_sources` 选出的
    ``sources["model"]`` 才是通过哈希校验的模型快照，回放必须加载它；
    旧格式在快照缺失时才从 robot profile 解析外部模型。新协议（T4）必须
    严格返回 ``sources["model"]``：缺失即 :class:`ArtifactIntegrityError`，
    绝不外部回退。
    """
    if _is_new_protocol(payload):
        snapshot_model = sources.get("model")
        if snapshot_model is None:
            raise ArtifactIntegrityError(
                "新协议回放缺少经过校验的快照模型来源（model 角色），"
                "拒绝回退外部模型"
            )
        return Path(snapshot_model)
    snapshot_model = sources.get("model")
    if snapshot_model is not None:
        return Path(snapshot_model)
    profile_path = sources.get("robot_profile")
    if profile_path is None:
        profile_path = _external_source_for_role(payload, "robot_profile")
    if profile_path is None:
        return None
    try:
        return Path(_model_path_for_profile(Path(profile_path)))
    except (OSError, ValueError):
        return None
def _verify_loaded_model(
    payload: Mapping[str, Any],
    sources: Mapping[str, Path],
) -> Path | None:
    """校验回放**实际加载**的模型文件哈希（评审 B1 修复）。

    ``_verify_and_resolve_sources`` 已校验快照/外部候选副本，这里对最终
    交给 ``build_v12_robot`` 的模型文件再比对一次 ``input_sha256["model"]``，
    保证“校验的文件 = 消费的文件”。新协议（T4）缺失/哈希不符一律抛
    :class:`ArtifactIntegrityError`，不做任何外部回退。

    Args:
        payload: v2 产物 payload。
        sources: :func:`_verify_and_resolve_sources` 返回的已校验来源。

    Returns:
        实际将加载的模型路径（旧格式无 profile 时为 None）。

    Raises:
        ArtifactIntegrityError: 新协议模型缺失或哈希不一致。
        FileNotFoundError: 旧格式模型文件不存在。
        ValueError: 实际加载模型哈希与 ``input_sha256["model"]`` 不一致。
    """
    model_path = _resolved_model_path(payload, sources)
    if model_path is None:
        return None
    model_path = Path(model_path)
    new_protocol = _is_new_protocol(payload)
    if not model_path.is_file():
        if new_protocol:
            raise ArtifactIntegrityError(
                f"新协议回放模型文件缺失（快照闭包不完整）：{model_path}"
            )
        raise FileNotFoundError(f"回放模型文件缺失：{model_path}")
    expected = str(sha_table_value(payload, "model") or "")
    if not expected:
        if new_protocol:
            raise ArtifactIntegrityError(
                f"新协议产物缺少模型文件哈希（input_sha256['model']）：{model_path}"
            )
        _LOGGER.warning(
            "产物缺少模型文件哈希（旧 artifact），跳过回放模型文件校验：%s",
            model_path,
        )
        return model_path
    actual = _sha256_file(model_path)
    if actual != expected:
        if new_protocol:
            raise ArtifactIntegrityError(
                "新协议回放模型文件哈希不一致，拒绝回放："
                f"{model_path}（期望 {expected}，实际 {actual}）"
            )
        raise ValueError(
            "回放模型文件哈希不一致，拒绝回放："
            f"{model_path}（期望 {expected}，实际 {actual}）"
        )
    return model_path
def _artifacts_from_view(view: Any, directory: Path) -> EpisodeArtifacts:
    """把受控读取视图转成 :class:`EpisodeArtifacts`（含 schema/NPZ 校验）。

    供 :func:`load_episode_artifacts` 与回放模块在**同一**受控读取会话内
    复用：数组已由会话完整物化到内存，这里只做 schema、新协议安全证据与
    NPZ 必需键校验，不再重复读盘或再次获取产物锁。

    Args:
        view: :class:`ArtifactReadView`（payload/arrays/generation_id/legacy）。
        directory: 产物目录（用于安全证据错误信息）。

    Returns:
        校验后的 :class:`EpisodeArtifacts`。

    Raises:
        ArtifactIntegrityError: 新协议安全证据不完整。
        ValueError: schema 不是 ``v12_episode_v2`` 或 NPZ 缺键。
    """
    directory = Path(directory)
    payload = dict(view.payload)
    if payload.get("schema") != EPISODE_SCHEMA:
        raise ValueError(
            f"产物 schema 不是 {EPISODE_SCHEMA}：{payload.get('schema')!r}"
        )
    if not view.legacy:
        problems = _validate_new_protocol_payload(payload, directory)
        if problems:
            raise ArtifactIntegrityError(
                "新协议产物安全证据不完整，拒绝读取："
                f"{'; '.join(problems)}（目录 {directory}）"
            )
    missing = [key for key in _ARRAY_KEYS if key not in view.arrays]
    if missing:
        raise ValueError(f"产物 NPZ 缺少数组：{missing}")
    arrays = {
        key: np.asarray(view.arrays[key], dtype=float) for key in _ARRAY_KEYS
    }
    return EpisodeArtifacts(
        payload=payload,
        arrays=arrays,
        directory=directory,
        generation_id=view.generation_id,
    )
def _load_input_snapshots(
    payload: Mapping[str, Any],
    output_dir: Path,
    *,
    session: ArtifactReadSession | None = None,
) -> dict[str, ArtifactInputSnapshot]:
    """读取 payload 声明的输入快照原始字节（B2/T7，中性数据合同）。

    只读取 ``input_sha256`` 中声明过的 :data:`INPUT_SNAPSHOT_ROLES` 角色：
    从快照清单找到登记条目、按读取端同一套“非符号链接/不越界”规则解析
    路径、读回字节并复核 ``清单 sha256 == payload sha256 == 实算 sha256``。
    历史产物无该字段时返回空映射（语义为“未知”，不补填、不猜测）。

    R1-E10：传入 ``session`` 时，快照清单与输入字节都在**同一**受控读取
    会话内读取（新协议按提交清单复核 sha256/size），从而保证输入字节与
    payload/NPZ 同代；不传时保持旧行为（仅当调用方已自行持有会话，或产物
    为纯旧格式时使用）。

    Args:
        payload: 已读取的产物 payload。
        output_dir: 产物目录（用于定位 ``snapshot/``）。
        session: 可选的同代 :class:`ArtifactReadSession`；新协议必须传入，
            否则锁释放后二次读盘会与并发发布形成混代窗口。

    Returns:
        角色到 :class:`ArtifactInputSnapshot` 的映射（未声明时为空）。

    Raises:
        ArtifactIntegrityError: 声明摘要非字符串、清单缺登记、路径非法或
            文件字节/大小与声明不一致。
    """
    sha_section = payload.get("input_sha256")
    if not isinstance(sha_section, Mapping):
        return {}
    declared: dict[str, str] = {}
    for role in INPUT_SNAPSHOT_ROLES:
        value = sha_section.get(role)
        if value is None or value == "":
            continue
        if not isinstance(value, str):
            raise ArtifactIntegrityError(
                f"产物 payload.input_sha256[{role!r}] 不是字符串：{type(value)!r}"
            )
        declared[role] = value
    if not declared:
        return {}
    directory = Path(output_dir)
    # 新协议在受控会话内读取：清单与字节都经提交清单复核，避免锁释放后
    # 二次读盘拿到下一代字节（R1-E10 混代窗口）。
    in_session = session is not None and not session.load_view().legacy
    if in_session:
        assert session is not None  # 供类型检查收窄；运行时已由上面的条件保证
        entries = _snapshot_entries_from_manifest(
            session.read_registered_json(
                f"{SNAPSHOT_DIR_NAME}/{SNAPSHOT_MANIFEST_NAME}"
            )
        )
    else:
        entries = _snapshot_entries(directory)
    snapshots: dict[str, ArtifactInputSnapshot] = {}
    for role, digest in declared.items():
        entry = entries.get(role)
        if entry is None:
            raise ArtifactIntegrityError(
                f"产物声明了输入快照 {role!r}，但快照清单缺少该角色登记（目录 {directory}）"
            )
        relative = entry.get("relative_path")
        if not isinstance(relative, str):
            raise ArtifactIntegrityError(
                f"输入快照 {role!r} 的清单登记缺少 relative_path（目录 {directory}）"
            )
        path, problems = _strict_snapshot_path(directory, relative, role)
        if path is None or problems:
            raise ArtifactIntegrityError(
                f"输入快照 {role!r} 路径不可信：{'; '.join(problems)}"
                f"（相对路径 {relative!r}，目录 {directory}）"
            )
        if in_session:
            assert session is not None
            raw_bytes = session.read_registered_bytes(
                f"{SNAPSHOT_DIR_NAME}/{relative}"
            )
        else:
            raw_bytes = path.read_bytes()
        actual = _sha256_bytes(raw_bytes)
        if entry.get("sha256") != digest or actual != digest:
            raise ArtifactIntegrityError(
                f"输入快照 {role!r} 内容与声明摘要不一致："
                f"清单 {entry.get('sha256')!r} / 实算 {actual!r} / 声明 {digest!r}"
            )
        size = entry.get("size")
        if not isinstance(size, int) or size != len(raw_bytes):
            raise ArtifactIntegrityError(
                f"输入快照 {role!r} 文件大小与清单登记不一致："
                f"{size!r} != {len(raw_bytes)}"
            )
        snapshots[role] = ArtifactInputSnapshot(
            role=role,
            sha256=digest,
            raw_bytes=raw_bytes,
            relative_path=relative,
        )
    return snapshots


def load_episode_artifacts(output_dir: Path) -> EpisodeArtifacts:
    """读取 ``v12_episode_v2`` 产物（JSON + NPZ）。

    新协议（T3/T5）：通过 :class:`ArtifactReadSession` 单会话持锁读取——
    先按 ``artifact_commit.json`` 校验全部登记文件（缺失/符号链接/大小/
    哈希），再完整物化 JSON/NPZ 数组；返回的 :class:`EpisodeArtifacts`
    带 ``generation_id``（与清单同代），供回放侧做跨代绑定；若 payload 声明
    了输入快照角色（B2/T7），同时按角色物化加载时原始字节到
    :attr:`EpisodeArtifacts.input_snapshots`，源文件删除/改写不影响读取。

    R1-E10：payload/NPZ 与输入快照字节必须在本代**同一**会话内一次性物化。
    调用 :func:`load_artifact_view`（返回即释放锁）后再读输入快照字节会让
    并发发布的新代字节与上一代 payload 摘要相撞；因此这里持锁读完快照字节
    才返回。合法 A→B 覆盖后，本函数要么返回完整 A（已物化），要么在目标
    被占用时抛 :class:`ArtifactBusyError`，绝不返回混代内容。

    纯旧格式（无清单、payload 无版本字段、无中断标记）保持原入口语义：缺
    JSON/NPZ 抛 ``FileNotFoundError``，schema/NPZ 键错误抛 ``ValueError``，
    ``generation_id`` 为 ``None``。新协议任何完整性问题都抛
    :class:`ArtifactIntegrityError`，不降级为 legacy。

    Raises:
        FileNotFoundError: 旧格式 JSON 或 NPZ 缺失。
        ArtifactBusyError: 目标目录正被其它受控操作占用（写入/发布/读取）。
        IncompleteArtifactError: 目录存在发布中断标记。
        ArtifactIntegrityError: 新协议清单/文件/安全证据不一致。
        ValueError: schema 不是 ``v12_episode_v2`` 或 NPZ 缺键。
    """
    directory = Path(output_dir)
    with ArtifactReadSession(directory) as session:
        artifacts = _artifacts_from_view(session.load_view(), directory)
        # B2/T7 + R1-E10：输入快照字节与 payload/NPZ 在同一会话内物化；
        # ``input_snapshots`` 是 init=False 的受控读取附加字段，不改变构造
        # 签名；冻结 dataclass 用 object.__setattr__ 写入一次，之后视为只读。
        object.__setattr__(
            artifacts,
            "input_snapshots",
            _load_input_snapshots(
                artifacts.payload, directory, session=session
            ),
        )
        return artifacts
