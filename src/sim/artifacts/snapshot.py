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

S5 起本模块同时承载 R1D 旧 ``r1d_sim_episode_v1`` 兼容投影写入口
:func:`write_v12_r1d_artifacts`（从 ``src/sim/r1d_runner.py`` 归位）：它只
读取结果对象的中性字段构造投影，再调用本模块的事务写链，与 v2 产物同一
提交发布；不 import 任何回合/目标/控制器实现模块。

本模块的运行期直接依赖为 :mod:`types`、:mod:`encoding`、:mod:`serialization`、
:mod:`source_paths`、:mod:`dependencies` 与 :mod:`transaction`
（不 import 回合实现层：写盘只消费
:class:`~src.sim.artifacts.types.EpisodeResultLike` 中性结构合同）。
完整依赖图与包级禁入入口以
``src/sim/artifacts/README.md`` 为唯一事实来源。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查（p0 冻结注解）
    from src.sim.episode.types import V12EpisodeResult

from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_NAME as ARTIFACT_COMMIT_NAME,
    ARTIFACT_COMMIT_VERSION as ARTIFACT_COMMIT_VERSION,
    ARTIFACT_JSON_NAME as ARTIFACT_JSON_NAME,
    ARTIFACT_NPZ_NAME as ARTIFACT_NPZ_NAME,
    DEPENDENCY_MANIFEST_VERSION as DEPENDENCY_MANIFEST_VERSION,
    EPISODE_SCHEMA as EPISODE_SCHEMA,
    INPUT_SHA_ROLES as INPUT_SHA_ROLES,
    INPUT_SNAPSHOT_ROLES as INPUT_SNAPSHOT_ROLES,
    SNAPSHOT_CONFIG_NAME as SNAPSHOT_CONFIG_NAME,
    SNAPSHOT_DIR_NAME as SNAPSHOT_DIR_NAME,
    SNAPSHOT_FILES_DIR_NAME as SNAPSHOT_FILES_DIR_NAME,
    SNAPSHOT_INPUTS_DIRNAME as SNAPSHOT_INPUTS_DIRNAME,
    SNAPSHOT_MANIFEST_NAME as SNAPSHOT_MANIFEST_NAME,
    SNAPSHOT_ROLES as SNAPSHOT_ROLES,
    SNAPSHOT_SCENE_NAME as SNAPSHOT_SCENE_NAME,
    ArtifactIntegrityError as ArtifactIntegrityError,
    CompatProjection as CompatProjection,
    EpisodeResultLike as EpisodeResultLike,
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


def _normalize_input_snapshots(
    input_snapshots: Mapping[str, Any] | None,
) -> list[tuple[str, bytes, str]]:
    """把调用方投影的输入快照整理为 ``(role, raw_bytes, sha256)``。

    接受两类中性输入：一是 ``raw_bytes``/``sha256`` 映射（writer 公开合同），
    二是任意带 ``raw_bytes``/``sha256`` 属性的对象（例如
    :class:`src.ilqt.objectives.types.ObjectiveInputSnapshot`）。artifacts 不
    import 该类型、不解析内容，只做角色白名单与内容哈希一致性校验。

    Args:
        input_snapshots: 角色到中性输入快照数据的映射；``None`` 表示不携带。

    Returns:
        按 :data:`INPUT_SNAPSHOT_ROLES` 顺序排列的 ``(role, raw_bytes, sha256)``。

    Raises:
        TypeError: 映射结构或 ``raw_bytes``/``sha256`` 类型非法。
        ValueError: 角色不在白名单内。
        ArtifactIntegrityError: 声明 ``sha256`` 与实际字节不一致。
    """
    if input_snapshots is None:
        return []
    if not isinstance(input_snapshots, Mapping):
        raise TypeError(
            "input_snapshots 必须是角色到中性输入快照数据的映射，"
            f"收到 {type(input_snapshots)!r}"
        )
    normalized: list[tuple[str, bytes, str]] = []
    for role in INPUT_SNAPSHOT_ROLES:
        if role not in input_snapshots:
            continue
        value = input_snapshots[role]
        if isinstance(value, Mapping):
            raw_bytes = value.get("raw_bytes")
            declared = value.get("sha256")
        else:
            raw_bytes = getattr(value, "raw_bytes", None)
            declared = getattr(value, "sha256", None)
        if isinstance(raw_bytes, bytearray):
            raw_bytes = bytes(raw_bytes)
        if not isinstance(raw_bytes, bytes):
            raise TypeError(
                f"输入快照 {role!r} 的 raw_bytes 必须是 bytes，收到 {type(raw_bytes)!r}"
            )
        if not isinstance(declared, str):
            raise TypeError(
                f"输入快照 {role!r} 的 sha256 必须是字符串，收到 {type(declared)!r}"
            )
        digest = _sha256_bytes(raw_bytes)
        if digest != declared:
            raise ArtifactIntegrityError(
                f"输入快照 {role!r} 声明 sha256 与加载时字节不一致："
                f"{declared!r} != {digest!r}"
            )
        normalized.append((role, raw_bytes, digest))
    unknown = [str(role) for role in input_snapshots if str(role) not in INPUT_SNAPSHOT_ROLES]
    if unknown:
        raise ValueError(
            "未声明的输入快照角色（不得新增无合同数据通道）："
            f"{unknown}；允许的角色为 {INPUT_SNAPSHOT_ROLES}"
        )
    return normalized


def _project_input_snapshots_from_result(
    result: Any,
) -> Mapping[str, Any] | None:
    """从回合结果已冻结的 ``input_snapshots`` 投影出中性输入快照映射。

    公开入口 ``write_episode_artifacts(result, output_dir)`` 保持 p0 冻结的
    两参数签名，因此写盘所需的中性输入快照必须从结果对象自身投影，不能靠
    调用方另传关键字参数，更不能静默丢弃（R1-E9）。artifacts 层只按
    ``role``/``sha256``/``raw_bytes`` 读取，不 import 目标类型、不解析内容。

    Args:
        result: 回合结果对象；可带 ``input_snapshots`` 属性（元组/列表/映射
            等可迭代快照集合，元素为带 ``role``/``sha256``/``raw_bytes`` 的
            中性对象或映射）。

    Returns:
        角色到快照对象的映射；结果未携带快照时返回 ``None``（保持旧产物
        不写 ``inputs/<role>.bin`` 的既有语义）。

    Raises:
        TypeError: ``input_snapshots`` 不是可迭代快照集合，或元素缺少非空
            字符串 ``role``。
        ValueError: 同一结果内出现重复角色（不得让后一条静默覆盖前一条）。
    """
    snapshots = getattr(result, "input_snapshots", None)
    if not snapshots:
        return None
    if isinstance(snapshots, Mapping):
        return dict(snapshots)
    if isinstance(snapshots, (str, bytes)):
        raise TypeError(
            "result.input_snapshots 必须是快照集合，"
            f"收到 {type(snapshots)!r}"
        )
    try:
        iterator = iter(snapshots)
    except TypeError as exc:
        raise TypeError(
            "result.input_snapshots 必须是可迭代的快照集合，"
            f"收到 {type(snapshots)!r}"
        ) from exc
    projection: dict[str, Any] = {}
    for snapshot in iterator:
        role = getattr(snapshot, "role", None)
        if isinstance(snapshot, Mapping):
            role = snapshot.get("role")
        if not isinstance(role, str) or not role:
            raise TypeError(
                "result.input_snapshots 的元素必须携带非空字符串 role，"
                f"收到 {snapshot!r}"
            )
        if role in projection:
            raise ValueError(
                f"result.input_snapshots 中存在重复角色：{role!r}"
            )
        projection[role] = snapshot
    return projection


def _write_snapshot(
    output_dir: Path,
    config: Any,
    *,
    input_snapshots: Mapping[str, Any] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """复制配置源文件与输入快照到快照目录，返回 (manifest 条目表, input_sha256)。

    Args:
        output_dir: 暂存目录（其下写 ``snapshot/``）。
        config: 回合解析配置（按角色提供机器人/运行时/任务/球拍/模型来源）。
        input_snapshots: 可选的中性输入快照投影（角色 → ``raw_bytes`` +
            ``sha256``，可带 ``source_path`` 仅作诊断）；加载时字节被逐字节
            落盘到 ``snapshot/files/inputs/<role>.bin``，不回读当前源路径。

    Returns:
        ``(entries_by_role, input_sha256)``：条目表含 role/source/
        relative_path/sha256/size（输入快照条目不含 source 路径，避免把
        装载时刻的路径身份写进语义证据）；``input_sha256`` 含快照角色与
        输入快照角色，缺失的配置角色为空串，``scene_snapshot`` 由调用方在
        写入前补齐。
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
    for role, raw_bytes, digest in _normalize_input_snapshots(input_snapshots):
        relative = (
            Path(SNAPSHOT_FILES_DIR_NAME)
            / SNAPSHOT_INPUTS_DIRNAME
            / f"{role}.bin"
        )
        dest = snapshot_dir / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        # 加载时原始字节原样落盘：源文件后续删除/改写不影响本产物。
        dest.write_bytes(raw_bytes)
        entries_by_role[role] = {
            "role": role,
            "relative_path": relative.as_posix(),
            "sha256": digest,
            "size": len(raw_bytes),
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
        "files": [
            dict(entries[role])
            for role in (*SNAPSHOT_ROLES, *INPUT_SNAPSHOT_ROLES)
            if role in entries
        ],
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


def _validate_staged_input_snapshots(
    staging_dir: Path,
    sha_section: Mapping[str, Any],
    manifest_payload: Mapping[str, Any],
) -> None:
    """校验暂存输入快照：清单登记、文件字节与声明摘要三方一致。

    输入快照是中性数据（``role``/``sha256``/``raw_bytes``），发布前必须
    证明“写入的字节 == 登记哈希 == payload 声明哈希”，避免损坏或张冠李戴
    的内容进入目标目录。
    """
    registered_files = manifest_payload.get("files")
    entries: dict[str, Mapping[str, Any]] = {}
    if isinstance(registered_files, list):
        for item in registered_files:
            if isinstance(item, Mapping) and isinstance(item.get("role"), str):
                entries[str(item["role"])] = item
    snapshot_root = (staging_dir / SNAPSHOT_DIR_NAME).resolve()
    for role in INPUT_SNAPSHOT_ROLES:
        digest = sha_section.get(role)
        if digest is None or digest == "":
            continue
        if not isinstance(digest, str):
            raise TypeError(f"暂存 payload.input_sha256[{role!r}] 必须是字符串")
        entry = entries.get(role)
        if entry is None:
            raise ValueError(f"暂存快照清单缺少输入快照角色登记：{role}")
        if entry.get("sha256") != digest:
            raise ArtifactIntegrityError(
                f"输入快照 {role!r} 清单摘要与 payload 声明不一致："
                f"{entry.get('sha256')!r} != {digest!r}"
            )
        relative = entry.get("relative_path")
        if not isinstance(relative, str) or not relative:
            raise ValueError(f"输入快照 {role!r} 缺少相对路径登记")
        path = (staging_dir / SNAPSHOT_DIR_NAME / relative).resolve()
        if not path.is_relative_to(snapshot_root) or not path.is_file():
            raise ValueError(f"输入快照 {role!r} 文件越界或缺失：{relative}")
        raw_bytes = path.read_bytes()
        if _sha256_bytes(raw_bytes) != digest:
            raise ArtifactIntegrityError(f"输入快照 {role!r} 文件内容与登记哈希不一致")
        size = entry.get("size")
        if not isinstance(size, int) or size != len(raw_bytes):
            raise ArtifactIntegrityError(
                f"输入快照 {role!r} 文件大小与登记不一致：{size!r} != {len(raw_bytes)}"
            )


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
    manifest_payload = json.loads(snapshot_manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest_payload, Mapping):
        raise TypeError("暂存快照清单必须是 JSON 对象")
    _validate_staged_input_snapshots(staging_dir, sha_section, manifest_payload)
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

    这是保持 p0 冻结行为（``result, output_dir`` 必选参数）的公开入口；需要
    同事务生成兼容投影（如 R1D ``r1d_episode.*``）的内部调用方使用
    :func:`write_episode_artifacts_with_projection`。两者是同一事务实现，
    不存在第二套写盘逻辑。

    Args:
        result: 回合结果（成功或失败均可）；只需满足
            :class:`~src.sim.artifacts.types.EpisodeResultLike` 中性结构合同。
        output_dir: 输出目录（不存在则创建）。

    Returns:
        写入的 payload 字典。

    Note:
        保持 p0 冻结的两参数签名（调用方不传 ``input_snapshots``）。若结果
        对象自身已冻结 ``input_snapshots``（B2/T7 加载时字节），本入口会从
        结果字段投影并可靠写盘，不会静默丢弃；没有快照的旧结果保持旧产物
        布局（不写 ``inputs/<role>.bin``、不补收 ``input_sha256`` 角色）。
        需要同事务兼容投影（如 R1D ``r1d_episode.*``）的内部调用方仍使用
        :func:`write_episode_artifacts_with_projection`。
    """
    return write_episode_artifacts_with_projection(
        result, output_dir, compat_projection=None
    )


def write_episode_artifacts_with_projection(
    result: V12EpisodeResult,
    output_dir: Path,
    *,
    compat_projection: CompatProjection | None = None,
    input_snapshots: Mapping[str, Any] | None = None,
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
        input_snapshots: 可选的中性输入快照投影（角色 → 加载时 ``raw_bytes``
            + ``sha256``）；值可带 ``source_path`` 仅作诊断，写盘永不回读。
            为 ``None`` 时回落到 ``result.input_snapshots`` 的已冻结投影，
            保证公开入口与内部共享入口对同一结果写盘一致。

    Returns:
        写入的 payload 字典。

    Raises:
        TypeError: 结果对象不满足中性结构合同，或其 ``input_snapshots``
            不是可迭代快照集合/元素缺少角色。
        NonFiniteArtifactContentError: 回合数组含非有限值（科学内容无法物化，
            调用方可显式跳过写出）。
        ValueError: 数组形状/对齐/joint_names 不一致，或依赖闭包不完整/
            摘要漂移/暂存校验失败等产物完整性错误；输入快照角色不在白名单
            （不得新增无合同数据通道）。
        ArtifactIntegrityError: 输入快照声明摘要与实际加载时字节不一致。
        ArtifactBusyError: 目标目录已被其它受控操作占用。
        IncompleteArtifactError: 目标目录存在发布中断标记或清除标记失败。
        OSError: 目录/文件写入失败。
    """
    if not isinstance(result, EpisodeResultLike):
        raise TypeError(
            "write_episode_artifacts 只接受满足回合结果中性结构合同的对象"
            f"（V12EpisodeResult 或等价结构），收到 {type(result)!r}"
        )
    # R1-E9：调用方未显式给投影时，回落到结果对象已冻结的 input_snapshots。
    # 显式参数优先（CLI/worker 路径可继续传加载时投影），两者对同一结果的
    # 加载时字节/哈希必须一致；任何不支持/不一致都在写盘前明确报错。
    projection = (
        _project_input_snapshots_from_result(result)
        if input_snapshots is None
        else input_snapshots
    )
    output = Path(output_dir)
    generation = new_generation_id()
    with staging_directory(output) as staging:
        arrays = _arrays_from_result(result)
        payload = build_episode_payload(result, generation_id=generation)

        entries, snapshot_sha = _write_snapshot(
            staging, result.config, input_snapshots=projection
        )
        for role, digest in snapshot_sha.items():
            if digest:
                payload["input_sha256"][role] = digest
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


# ---------------------------------------------------------------------------
# R1D 旧 v1 兼容投影写入口（S5：从 ``src/sim/r1d_runner.py`` 归位）
# ---------------------------------------------------------------------------

#: R1D 旧 ``r1d_sim_episode_v1`` 兼容投影的文件名与 schema 标识。
#: 它们是 v1 消费者合同的一部分，随 ``artifact_commit.json`` 以
#: ``compat_json``/``compat_npz`` 登记；不得改名或改变键义。
_R1D_COMPAT_JSON_NAME = "r1d_episode.json"
_R1D_COMPAT_NPZ_NAME = "r1d_episode.npz"
_R1D_COMPAT_SCHEMA = "r1d_sim_episode_v1"


def write_v12_r1d_artifacts(
    result: V12EpisodeResult,
    output_dir: Path,
) -> dict[str, Any]:
    """把 V12 共享管线结果写成 v2 产物 + 旧 ``r1d_sim_episode_v1`` 兼容投影。

    T1/T2：v2 JSON/NPZ/snapshot 与 ``r1d_episode.json`` / ``r1d_episode.npz``
    兼容投影在**同一个**工件事务里暂存、校验并一次发布；兼容投影由 writer
    序列化并登记进 ``artifact_commit.json``（``kind=compat_json/compat_npz``），
    不再先发布 v2 再单独写 v1。投影字段名/键义/数组键 ``t`` 逐字保持，
    旧 R1D 消费方与 T5 回归测试不受影响。

    本入口只消费结果对象已冻结的中性字段（``metrics`` / ``X`` / ``U`` /
    ``ball_pos`` / ``ball_vel`` / ``time`` / ``input_snapshots``），不 import
    任何回合/目标/控制器实现模块；输入快照不在此处另建投影，而是委托共享
    写链从 ``result.input_snapshots`` 统一投影（与公开入口同一 helper），随
    本代产物冻结字节；重复角色等合同违规由该 helper 在暂存前拒绝。

    Args:
        result: :class:`src.sim.episode.types.V12EpisodeResult` 实例（R1D
            回合结果，``metrics["r1d_artifact"]`` 携带旧 v1 元数据）。
        output_dir: 产物输出目录（不存在则创建）。

    Returns:
        旧 schema 的 JSON payload（可直接 ``json.dumps``）。

    Raises:
        ValueError: 结果不含 R1D 元数据（非 R1D 回合），投影内容无法物化，
            或 ``result.input_snapshots`` 含重复角色（共享写链在暂存前拒绝）。
        ArtifactBusyError: 目标目录已被其它受控操作占用。
        IncompleteArtifactError: 目标目录存在发布中断标记。
    """
    artifact = result.metrics.get("r1d_artifact")
    if artifact is None:
        raise ValueError(
            "write_v12_r1d_artifacts 只接受 R1D 回合结果"
            "（metrics['r1d_artifact'] 缺失）"
        )
    output = Path(output_dir)
    # T1：兼容投影只构造内容，序列化/登记/发布由工件事务统一完成。
    compat_payload = json.loads(json.dumps(artifact, ensure_ascii=False))
    compat_arrays = {
        "X": np.asarray(result.X, dtype=np.float64),
        "U": np.asarray(result.U, dtype=np.float64).reshape(-1, result.U.shape[-1]),
        "ball_pos": np.asarray(result.ball_pos, dtype=np.float64),
        "ball_vel": np.asarray(result.ball_vel, dtype=np.float64),
        "t": np.asarray(result.time, dtype=np.float64),
        "simulation_only": np.array(True),
        "schema": np.array(_R1D_COMPAT_SCHEMA),
    }
    # B2/T7：目标输入快照不在此处另建 role 投影（避免与共享 helper 两份
    # 逻辑），由 ``write_episode_artifacts_with_projection`` 回落到同一文件的
    # ``_project_input_snapshots_from_result(result)`` 统一投影：重复角色拒绝、
    # Mapping/对象两种中性形状与“无快照不写 inputs/”的合同全部复用同一入口。
    write_episode_artifacts_with_projection(
        result,
        output,
        compat_projection=CompatProjection(
            json_name=_R1D_COMPAT_JSON_NAME,
            npz_name=_R1D_COMPAT_NPZ_NAME,
            payload=compat_payload,
            arrays=compat_arrays,
        ),
    )
    _LOGGER.info(
        "R1D 共享管线产物写出: %s（X %s, U %s；含 r1d_episode.* 兼容投影）",
        output / _R1D_COMPAT_NPZ_NAME,
        result.X.shape,
        result.U.shape,
    )
    return compat_payload
