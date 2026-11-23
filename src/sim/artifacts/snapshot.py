# ruff: noqa: I001, PLC0414, UP035
# D1 契约 §6 要求显式 `import X as X` 重导出；生成器保留原文件 typing
# 导入与分组风格。BLE001/TRY004/SIM102 为拆分前旧代码既有告警，
# 行为不变，仅在此保留（记入报告）。

"""产物写入与快照元数据（D1 / T1–T2）。

组合 :mod:`serialization`（payload/数组）、:mod:`encoding`（规范化与
哈希）、:mod:`source_paths`（角色路径）、:mod:`dependencies`（依赖闭包）
与 :mod:`transaction`（锁/暂存/清单/发布），把 ``v12_episode.json`` /
``v12_episode.npz`` / ``snapshot/`` / ``artifact_commit.json`` 作为**同一个
提交**发布：全部内容先在目标同父目录的暂存目录生成并校验，持锁后才触碰
目标目录；清单最后替换，``.artifact_incomplete`` 标记清除成功才算完成。

本模块的运行期直接依赖为 :mod:`types`、:mod:`encoding`、:mod:`serialization`、
:mod:`source_paths`、:mod:`dependencies` 与 :mod:`transaction`
（``V12EpisodeResult`` 仅作类型检查引用）。完整依赖图与包级禁入入口以
``src/sim/artifacts/README.md`` 为唯一事实来源。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
    from src.sim.episode.types import V12EpisodeResult

from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_NAME as ARTIFACT_COMMIT_NAME,
    ARTIFACT_COMMIT_VERSION as ARTIFACT_COMMIT_VERSION,
    ARTIFACT_JSON_NAME as ARTIFACT_JSON_NAME,
    ARTIFACT_NPZ_NAME as ARTIFACT_NPZ_NAME,
    DEPENDENCY_MANIFEST_VERSION as DEPENDENCY_MANIFEST_VERSION,
    EPISODE_SCHEMA as EPISODE_SCHEMA,
    INPUT_SHA_ROLES as INPUT_SHA_ROLES,
    SNAPSHOT_CONFIG_NAME as SNAPSHOT_CONFIG_NAME,
    SNAPSHOT_DIR_NAME as SNAPSHOT_DIR_NAME,
    SNAPSHOT_FILES_DIR_NAME as SNAPSHOT_FILES_DIR_NAME,
    SNAPSHOT_MANIFEST_NAME as SNAPSHOT_MANIFEST_NAME,
    SNAPSHOT_ROLES as SNAPSHOT_ROLES,
    SNAPSHOT_SCENE_NAME as SNAPSHOT_SCENE_NAME,
    CompatProjection as CompatProjection,
)
from src.sim.artifacts.encoding import (
    _is_eol_normalized_role as _is_eol_normalized_role,
    _read_normalized_text as _read_normalized_text,
    _sha256_bytes as _sha256_bytes,
    _sha256_file as _sha256_file,
)
from src.sim.artifacts.serialization import (
    _arrays_from_result as _arrays_from_result,
    build_episode_payload as build_episode_payload,
)
from src.sim.artifacts.source_paths import _role_paths as _role_paths
from src.sim.artifacts.dependencies import (
    _build_dependency_entries as _build_dependency_entries,
    _snapshot_relative_path as _snapshot_relative_path,
    _write_dependency_copies as _write_dependency_copies,
)
from src.sim.artifacts.transaction import (
    acquire_artifact_lock as acquire_artifact_lock,
    build_commit_manifest as build_commit_manifest,
    new_generation_id as new_generation_id,
    normalize_relative_path as normalize_relative_path,
    publish_staged_artifacts as publish_staged_artifacts,
    staging_directory as staging_directory,
    write_commit_manifest as write_commit_manifest,
)

_LOGGER = logging.getLogger(__name__)
_ARRAY_KEYS = ("X", "U", "ball_pos", "ball_vel", "time", "racket_pos")


def _write_snapshot(
    output_dir: Path,
    config: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """复制配置源文件到快照目录，返回 (manifest 条目表, input_sha256)。

    Returns:
        ``(entries_by_role, input_sha256)``：条目表含 role/source/
        relative_path/sha256/size；``input_sha256`` 只含 INPUT_SHA_ROLES 中
        实际存在的角色（缺失角色为空串），并额外包含 scene_snapshot
        （由调用方在写入前补齐）。
    """
    snapshot_dir = output_dir / SNAPSHOT_DIR_NAME
    files_dir = snapshot_dir / SNAPSHOT_FILES_DIR_NAME
    if snapshot_dir.exists():
        import shutil

        shutil.rmtree(snapshot_dir)
    files_dir.mkdir(parents=True, exist_ok=True)

    entries_by_role: dict[str, dict[str, Any]] = {}
    input_sha256: dict[str, str] = {}
    for role in SNAPSHOT_ROLES:
        source = _role_paths(config).get(role)
        if source is None:
            continue
        source = Path(source)
        if not source.is_file():
            _LOGGER.warning("快照源文件不存在，跳过角色 %s：%s", role, source)
            input_sha256[role] = ""
            continue
        relative = Path(SNAPSHOT_FILES_DIR_NAME) / _snapshot_relative_path(source)
        dest = snapshot_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if _is_eol_normalized_role(role):
            # 文本配置按 LF 归一化写快照：快照字节与 input_sha256 同源，
            # 换机/换行尾设置后仍能逐字节复现。
            dest.write_bytes(_read_normalized_text(source))
            digest = _sha256_bytes(dest.read_bytes())
            size = int(dest.stat().st_size)
        else:
            import shutil

            shutil.copy2(source, dest)
            digest = _sha256_file(dest)
            size = int(dest.stat().st_size)
        entries_by_role[role] = {
            "role": role,
            "source": str(source.resolve()),
            "relative_path": relative.as_posix(),
            "sha256": digest,
            "size": size,
        }
        input_sha256[role] = digest
    return entries_by_role, input_sha256


def _write_snapshot_metadata(
    output_dir: Path,
    entries: Mapping[str, Mapping[str, Any]],
    payload: Mapping[str, Any],
) -> Path:
    """写快照的三个元数据文件并返回快照目录。"""
    snapshot_dir = output_dir / SNAPSHOT_DIR_NAME
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    assets_section = payload.get("assets") or {}
    manifest = {
        "schema": EPISODE_SCHEMA,
        "episode_schema": payload.get("schema"),
        "robot_id": payload.get("robot_id"),
        # 新协议存储代（T1）：快照自身也记录，便于诊断；权威清单仍是
        # 根目录 artifact_commit.json（不哈希自身）。
        "artifact_commit_version": payload.get("artifact_commit_version"),
        "generation_id": payload.get("generation_id"),
        "files": [dict(entries[role]) for role in SNAPSHOT_ROLES if role in entries],
        # 装配依赖闭包清单（F08）：与 payload["dependencies"] 同源，回放按
        # asset_id 解析哈希匹配文件；旧 artifact 无此段 → legacy 分支。
        "dependency_manifest_version": payload.get("dependency_manifest_version"),
        "dependency_manifest_source": payload.get("dependency_manifest_source"),
        "dependencies": payload.get("dependencies"),
        # 依赖资产（mesh/texture）逐文件条目：legacy 只记录路径与哈希；
        # 新协议已把闭包复制进 snapshot/files/assets/（snapshot_path）。
        "assets": {
            "status": assets_section.get("status"),
            "count": assets_section.get("count"),
            "digest": assets_section.get("digest"),
            "missing": [str(item) for item in assets_section.get("missing") or []],
            "files": [dict(item) for item in assets_section.get("files") or []],
        },
    }
    (snapshot_dir / SNAPSHOT_MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (snapshot_dir / SNAPSHOT_CONFIG_NAME).write_text(
        json.dumps(
            payload.get("config", {}), ensure_ascii=False, indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    (snapshot_dir / SNAPSHOT_SCENE_NAME).write_text(
        json.dumps(
            payload.get("scene_snapshot", {}),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return snapshot_dir


def _write_compat_projection(
    staging_dir: Path, projection: CompatProjection
) -> tuple[str, ...]:
    """把兼容投影 JSON/NPZ 写进暂存目录，返回登记用的文件名元组。"""
    json_posix = normalize_relative_path(projection.json_name)
    npz_posix = normalize_relative_path(projection.npz_name)
    for posix in (json_posix, npz_posix):
        if len(posix.parts) != 1:
            raise ValueError(f"兼容投影文件名必须是暂存根下单文件名：{posix.as_posix()}")
    reserved = {ARTIFACT_JSON_NAME, ARTIFACT_NPZ_NAME, ARTIFACT_COMMIT_NAME}
    if json_posix.as_posix() in reserved or npz_posix.as_posix() in reserved:
        raise ValueError(
            "兼容投影文件名不得与协议产物/清单同名："
            f"{json_posix.as_posix()}, {npz_posix.as_posix()}"
        )
    json_path = staging_dir / json_posix.as_posix()
    npz_path = staging_dir / npz_posix.as_posix()
    json_path.write_text(
        # 兼容投影保持旧 v1 写法的 allow_nan=True（字段忠实优先）；
        # v2 协议 JSON 仍严格 allow_nan=False。
        json.dumps(
            projection.payload, ensure_ascii=False, indent=2, allow_nan=True
        )
        + "\n",
        encoding="utf-8",
    )
    arrays = {
        str(name): np.asarray(value) for name, value in projection.arrays.items()
    }
    np.savez(npz_path, **arrays)  # type: ignore[arg-type]
    return (json_posix.as_posix(), npz_posix.as_posix())


def _validate_staged_artifacts(
    staging_dir: Path,
    payload: Mapping[str, Any],
    compat_names: tuple[str, ...],
) -> None:
    """发布前校验暂存内容可被读取端解析（防损坏内容进入目标目录）。"""
    from src.sim.artifacts.encoding import _read_json

    json_path = staging_dir / ARTIFACT_JSON_NAME
    npz_path = staging_dir / ARTIFACT_NPZ_NAME
    if not json_path.is_file() or not npz_path.is_file():
        raise ValueError(f"暂存目录缺少 v2 产物文件：{staging_dir}")
    written = _read_json(json_path)
    if written.get("schema") != EPISODE_SCHEMA:
        raise ValueError(f"暂存 payload schema 非法：{written.get('schema')!r}")
    if written.get("artifact_commit_version") != ARTIFACT_COMMIT_VERSION:
        raise ValueError(
            "暂存 payload 的 artifact_commit_version 非法："
            f"{written.get('artifact_commit_version')!r}"
        )
    if written.get("generation_id") != payload.get("generation_id"):
        raise ValueError(
            "暂存 payload generation_id 与本次写入不一致："
            f"{written.get('generation_id')!r} != {payload.get('generation_id')!r}"
        )
    sha_section = written.get("input_sha256")
    if not isinstance(sha_section, Mapping):
        raise TypeError("暂存 payload.input_sha256 必须是对象")
    for role in INPUT_SHA_ROLES:
        if not isinstance(sha_section.get(role), str):
            raise TypeError(f"暂存 payload.input_sha256 缺少角色：{role}")
    with np.load(npz_path, allow_pickle=False) as archive:
        names = set(archive.files)
        missing = [name for name in _ARRAY_KEYS if name not in names]
        if missing:
            raise ValueError(f"暂存 NPZ 缺少数组键：{missing}")
        for name in _ARRAY_KEYS:
            np.array(archive[name], copy=True)
    snapshot_manifest = staging_dir / SNAPSHOT_DIR_NAME / SNAPSHOT_MANIFEST_NAME
    if not snapshot_manifest.is_file():
        raise ValueError(f"暂存目录缺少快照清单：{snapshot_manifest}")
    json.loads(snapshot_manifest.read_text(encoding="utf-8"))
    for name in compat_names:
        path = staging_dir / name
        if not path.is_file():
            raise ValueError(f"暂存目录缺少兼容投影文件：{path}")
        if name.endswith(".json"):
            json.loads(path.read_text(encoding="utf-8"))
        else:
            with np.load(path, allow_pickle=False) as archive:
                for array_name in archive.files:
                    np.array(archive[array_name], copy=True)


def write_episode_artifacts(
    result: V12EpisodeResult,
    output_dir: Path,
) -> dict[str, Any]:
    """把回合结果写为 ``v12_episode_v2`` JSON + NPZ + 快照的事务提交（T1–T2）。

    这是保持 p0 冻结签名（``result, output_dir``）的公开入口；需要同事务
    生成兼容投影（如 R1D ``r1d_episode.*``）的内部调用方使用
    :func:`write_episode_artifacts_with_projection`。两者是同一事务实现，
    不存在第二套写盘逻辑。

    Args:
        result: 回合结果（成功或失败均可）。
        output_dir: 输出目录（不存在则创建）。

    Returns:
        写入的 payload 字典。
    """
    return write_episode_artifacts_with_projection(
        result, output_dir, compat_projection=None
    )


def write_episode_artifacts_with_projection(
    result: V12EpisodeResult,
    output_dir: Path,
    *,
    compat_projection: CompatProjection | None = None,
) -> dict[str, Any]:
    """事务写入 v2 产物与可选兼容投影（内部共享入口，不加入包聚合导出）。

    全部内容在目标同父目录的暂存目录生成并校验，随后持目标锁按
    “清理旧代受控文件 → 替换 JSON/NPZ/兼容投影 → 替换快照目录 → 最后替换
    清单 → 清除中断标记”的顺序发布。``compat_projection``（如 R1D 的
    ``r1d_episode.*``）与 v2 产物处于同一提交，不会被单独发布。

    Args:
        result: 回合结果（成功或失败均可）。
        output_dir: 输出目录（不存在则创建）。
        compat_projection: 可选兼容投影；其数组须含全部 NPZ 键（含
            ``schema``/``simulation_only``）。

    Returns:
        写入的 payload 字典。

    Raises:
        NonFiniteArtifactContentError: 回合数组含非有限值（科学内容无法物化，
            调用方可显式跳过写出）。
        ValueError: 数组形状/对齐/joint_names 不一致，或依赖闭包不完整/
            摘要漂移/暂存校验失败等产物完整性错误。
        ArtifactBusyError: 目标目录已被其它受控操作占用。
        IncompleteArtifactError: 目标目录存在发布中断标记或清除标记失败。
        OSError: 目录/文件写入失败。
    """
    from src.sim.episode.types import V12EpisodeResult  # 延迟导入避免环

    if not isinstance(result, V12EpisodeResult):
        raise TypeError(
            f"write_episode_artifacts 只接受 V12EpisodeResult，收到 {type(result)!r}"
        )
    output = Path(output_dir)
    generation = new_generation_id()
    with staging_directory(output) as staging:
        arrays = _arrays_from_result(result)
        payload = build_episode_payload(result, generation_id=generation)

        entries, snapshot_sha = _write_snapshot(staging, result.config)
        for role in ("robot_profile", "runtime", "task", "racket", "model"):
            if snapshot_sha.get(role):
                payload["input_sha256"][role] = snapshot_sha[role]
        # F08：装配依赖闭包（模板/include/兄弟片段/网格/纹理）。条目来自
        # 装配过程本身（result.model_dependency_manifest）；字段尚未落地时
        # 按配置推导并显式标记 derived（弱证据，不假装已验证闭包）。
        dependency_entries, dependency_source, dependency_missing = (
            _build_dependency_entries(result, payload)
        )
        # 新协议（T4）：复制全部依赖条目进快照，实现自包含闭包。
        _write_dependency_copies(
            staging, dependency_entries, entries, copy_all=True
        )
        payload["dependency_manifest_version"] = DEPENDENCY_MANIFEST_VERSION
        payload["dependency_manifest_source"] = dependency_source
        payload["dependencies"] = {
            "version": DEPENDENCY_MANIFEST_VERSION,
            "source": dependency_source,
            "files": [dict(entry) for entry in dependency_entries],
            "missing": list(dependency_missing),
        }
        _write_snapshot_metadata(staging, entries, payload)

        compat_names: tuple[str, ...] = ()
        if compat_projection is not None:
            compat_names = _write_compat_projection(staging, compat_projection)

        json_path = staging / ARTIFACT_JSON_NAME
        json_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        np.savez(
            staging / ARTIFACT_NPZ_NAME,
            schema=np.array(EPISODE_SCHEMA),
            simulation_only=np.array(True),
            **arrays,  # type: ignore[arg-type]
        )
        _validate_staged_artifacts(staging, payload, compat_names)
        manifest = build_commit_manifest(
            staging,
            generation_id=generation,
            compat_names=compat_names,
        )
        write_commit_manifest(staging, manifest)
        with acquire_artifact_lock(output, purpose="write"):
            publish_staged_artifacts(
                staging, output, expected_generation_id=generation
            )
    _LOGGER.info(
        "v2 产物已写入 %s（robot=%s, hit=%s, physical=%s, generation_id=%s）",
        output,
        payload["robot_id"],
        payload["hit"]["legacy_hit_type"],
        payload["hit"]["physical_hit_type"],
        generation,
    )
    return payload
