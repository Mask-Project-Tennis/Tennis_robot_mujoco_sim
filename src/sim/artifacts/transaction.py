"""产物事务：互斥锁、发布中断标记、提交清单与受控读取会话（T1–T3）。

本模块实现 ``contracts.md`` 的 T1/T2/T3 中与“文件系统事务”有关的部分：

* :class:`ArtifactLock` / :func:`acquire_artifact_lock`：同一父目录下以
  规范化目标路径为键的独占互斥锁。锁文件使用 ``O_CREAT | O_EXCL`` 独占创建，
  跨进程不可双持；同一进程内同一线程可重入（内部读取会话复用），其它线程
  立即得到 :class:`~src.sim.artifacts.types.ArtifactBusyError`。进程强退遗留
  的锁文件不会被自动修补，后续操作直接拒绝。
* 发布中断标记 ``.artifact_incomplete``：发布开始后、成功线性化点之前存在；
  读取与再次发布都必须明确拒绝，不降级 legacy。
* 提交清单 ``artifact_commit.json``：记录同一代 JSON/NPZ/快照闭包/兼容投影的
  相对路径、SHA-256、字节数与 generation_id；不哈希自身，拒绝越界/绝对/
  重复路径。
* :func:`publish_staged_artifacts`：先暂存生成并校验全部内容，再持锁按
  “清理上一代受控文件 → 替换协议文件与快照目录 → 最后替换清单 → 清除标记”
  的顺序发布。清除标记失败视为发布未完成。
* :class:`ArtifactReadSession` / :class:`ArtifactReadView`：受控读取会话。
  持锁读取清单/JSON/NPZ、校验全部登记文件后返回已完整物化的数组；新协议
  任何信号出现都不得降级 legacy；纯旧格式（无清单、payload 无
  ``artifact_commit_version``、无中断标记）保持原兼容读取。

设计约束：

* 本模块只依赖 :mod:`types` 与 :mod:`encoding`，不 import
  :mod:`validation` / :mod:`replay` / :mod:`materialization`，避免循环依赖；
* 不做 GPU/渲染/硬件访问，不启动常驻服务；
* 不保证掉电持久性、NFS 一致性或未经本包协作的外部直接读取。
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import threading
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Self

import numpy as np

from src.sim.artifacts.encoding import _read_json, _sha256_bytes, _sha256_file
from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_KINDS,
    ARTIFACT_COMMIT_NAME,
    ARTIFACT_COMMIT_VERSION,
    ARTIFACT_JSON_NAME,
    ARTIFACT_LOCK_SUFFIX,
    ARTIFACT_NPZ_NAME,
    COMPAT_PROJECTION_WATCH_NAMES,
    EPISODE_SCHEMA,
    INCOMPLETE_MARKER_NAME,
    SNAPSHOT_CONFIG_NAME,
    SNAPSHOT_DIR_NAME,
    SNAPSHOT_FILES_DIR_NAME,
    SNAPSHOT_MANIFEST_NAME,
    SNAPSHOT_SCENE_NAME,
    ArtifactBusyError,
    ArtifactIntegrityError,
    IncompleteArtifactError,
)

_LOGGER = logging.getLogger(__name__)

_SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")
_GENERATION_PATTERN = re.compile(r"[A-Za-z0-9._-]{1,128}")
_REQUIRED_KINDS = frozenset(
    {"artifact_json", "artifact_npz", "snapshot_manifest", "snapshot_config", "snapshot_scene"}
)

# ---------------------------------------------------------------------------
# 互斥锁
# ---------------------------------------------------------------------------


@dataclass
class _LockHolder:
    """进程内锁记录（同一线程可重入；其它线程/进程互斥）。"""

    pid: int
    thread_id: int
    depth: int
    lock_path: Path
    purpose: str
    token: str


_LOCK_REGISTRY: dict[str, _LockHolder] = {}
_LOCK_REGISTRY_GUARD = threading.Lock()

#: 允许同线程重入的只读用途：嵌套读取会话可在同一线程内复用锁；
#: 写入/发布用途绝不重入（即使同一线程），避免读会话持有期间被新代覆盖。
_READ_LOCK_PURPOSES = frozenset({"artifact-read"})


def canonical_target_dir(target_dir: Path | str) -> Path:
    """返回产物目标目录的规范化绝对路径（不要求目录已存在）。"""
    return Path(target_dir).expanduser().resolve()


def _lock_path_for(target: Path) -> Path:
    """锁文件放在目标目录的父目录，snapshot 替换不会带走它。"""
    return target.parent / f".{target.name}{ARTIFACT_LOCK_SUFFIX}"


def _busy_message(target: Path, lock_path: Path, detail: str) -> str:
    return (
        f"产物目录正被其它受控操作占用：{target}（锁文件 {lock_path}，{detail}）。"
        "本实现不等待、不按时间偷锁；请等待对方结束。若确认进程已强退，"
        "必须由人工核实后删除遗留锁文件，本进程不会自动修补。"
    )


class ArtifactLock:
    """已持有的产物目录互斥锁；同线程重入时只释放一次外层锁。"""

    def __init__(self, canonical: str, lock_path: Path, purpose: str, *, reentrant: bool):
        self._canonical = canonical
        self._lock_path = lock_path
        self._purpose = purpose
        self._reentrant = reentrant
        self._released = False

    @property
    def path(self) -> Path:
        """锁文件路径（用于诊断/测试断言）。"""
        return self._lock_path

    @property
    def reentrant(self) -> bool:
        """本次获取是否为同线程重入。"""
        return self._reentrant

    def release(self) -> None:
        """释放锁（重复调用安全）。"""
        if self._released:
            return
        self._released = True
        _release_lock(self._canonical, self._lock_path)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> Literal[False]:
        self.release()
        return False


def acquire_artifact_lock(
    target_dir: Path | str, *, purpose: str = "artifact"
) -> ArtifactLock:
    """获取产物目录独占锁；冲突立即抛 :class:`ArtifactBusyError`。

    Args:
        target_dir: 产物目标目录（可不存在，父目录会被创建）。
        purpose: 锁用途（写入/读取/测试），写入锁文件便于诊断。

    Returns:
        已持有的 :class:`ArtifactLock`（可作上下文管理器）。

    Raises:
        ArtifactBusyError: 其它进程/线程已持有同一目标目录的锁，或存在
            强退遗留锁文件。
        OSError: 父目录或锁文件无法创建。
    """
    target = canonical_target_dir(target_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    canonical = str(target)
    lock_path = _lock_path_for(target)
    payload = json.dumps(
        {
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            "purpose": str(purpose),
            "target": canonical,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "token": uuid.uuid4().hex,
        },
        ensure_ascii=False,
        indent=2,
    )
    with _LOCK_REGISTRY_GUARD:
        holder = _LOCK_REGISTRY.get(canonical)
        if holder is not None:
            same_thread = (
                holder.pid == os.getpid()
                and holder.thread_id == threading.get_ident()
            )
            if (
                same_thread
                and str(purpose) in _READ_LOCK_PURPOSES
                and holder.purpose in _READ_LOCK_PURPOSES
            ):
                holder.depth += 1
                _LOGGER.debug(
                    "复用产物锁（同线程只读重入）：%s depth=%s",
                    canonical,
                    holder.depth,
                )
                return ArtifactLock(canonical, lock_path, purpose, reentrant=True)
            if same_thread:
                detail = (
                    f"同一线程 pid={holder.pid} thread={holder.thread_id} "
                    f"purpose={holder.purpose} 持有；写入/发布用途不允许重入"
                )
            else:
                detail = (
                    f"本进程 pid={holder.pid} thread={holder.thread_id} "
                    f"purpose={holder.purpose} 持有"
                )
            raise ArtifactBusyError(_busy_message(target, lock_path, detail))
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError as exc:
            raise ArtifactBusyError(
                _busy_message(target, lock_path, "锁文件已存在")
            ) from exc
        try:
            try:
                os.write(fd, payload.encode("utf-8"))
                os.fsync(fd)
            finally:
                os.close(fd)
        except BaseException:
            # 锁文件是本次以 O_EXCL 新建的：写入/落盘失败时必须清理，否则后续
            # 读取会被残留锁文件误判为 busy（R1-ART-02）。此路径不得登记
            # registry，也不得吞掉原异常。
            try:
                lock_path.unlink()
            except FileNotFoundError:  # pragma: no cover - 极端竞态下的防御分支
                pass
            except OSError:  # pragma: no cover - 清理失败仅告警，保留原异常
                _LOGGER.warning("清理创建失败的产物锁文件失败：%s", lock_path)
            raise
        _LOCK_REGISTRY[canonical] = _LockHolder(
            pid=os.getpid(),
            thread_id=threading.get_ident(),
            depth=1,
            lock_path=lock_path,
            purpose=str(purpose),
            token="",
        )
    return ArtifactLock(canonical, lock_path, purpose, reentrant=False)


def _release_lock(canonical: str, lock_path: Path) -> None:
    with _LOCK_REGISTRY_GUARD:
        holder = _LOCK_REGISTRY.get(canonical)
        if holder is None:
            raise ArtifactIntegrityError(
                f"释放未由本进程持有的产物锁：{canonical}（锁文件 {lock_path}）"
            )
        if holder.pid != os.getpid() or holder.thread_id != threading.get_ident():
            raise ArtifactIntegrityError(
                "产物锁只能由持有它的线程释放："
                f"持有 pid={holder.pid} thread={holder.thread_id}，"
                f"当前 pid={os.getpid()} thread={threading.get_ident()}"
            )
        if holder.depth > 1:
            holder.depth -= 1
            return
        del _LOCK_REGISTRY[canonical]
    try:
        lock_path.unlink()
    except FileNotFoundError:  # pragma: no cover - 手动清理过的防御分支
        _LOGGER.warning("产物锁文件已不存在，按已释放处理：%s", lock_path)


def _require_lock_held(target: Path) -> None:
    """发布前断言当前线程确实持有目标锁（防止未加锁的误用）。"""
    canonical = str(target)
    with _LOCK_REGISTRY_GUARD:
        holder = _LOCK_REGISTRY.get(canonical)
        if (
            holder is None
            or holder.pid != os.getpid()
            or holder.thread_id != threading.get_ident()
        ):
            raise ArtifactIntegrityError(
                f"发布必须在当前线程持有产物锁时进行：{canonical}；"
                "请先 acquire_artifact_lock 再调用 publish_staged_artifacts"
            )


# ---------------------------------------------------------------------------
# 发布中断标记
# ---------------------------------------------------------------------------


def incomplete_marker_path(target_dir: Path | str) -> Path:
    """返回发布中断标记路径。"""
    return canonical_target_dir(target_dir) / INCOMPLETE_MARKER_NAME


def read_incomplete_marker(target_dir: Path | str) -> dict[str, Any] | None:
    """读取发布中断标记；不存在返回 ``None``，损坏时返回空字典。"""
    path = incomplete_marker_path(target_dir)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        _LOGGER.warning("发布中断标记无法解析，按存在处理：%s", path)
        return {}
    return raw if isinstance(raw, dict) else {}


def _ensure_not_incomplete(target: Path) -> None:
    marker = read_incomplete_marker(target)
    if marker is None:
        return
    raise IncompleteArtifactError(
        f"产物目录存在发布中断标记 {target / INCOMPLETE_MARKER_NAME}"
        f"（generation_id={marker.get('generation_id')!r}，"
        f"pid={marker.get('pid')!r}）：上一次发布未完成，读取与再次发布都必须"
        "明确拒绝；首版不提供自动修补，请人工确认后清理标记。"
    )


def write_incomplete_marker(target_dir: Path | str, generation_id: str) -> Path:
    """在目标目录写入发布中断标记（独占创建，关闭后返回路径）。"""
    target = canonical_target_dir(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    path = target / INCOMPLETE_MARKER_NAME
    payload = json.dumps(
        {
            "artifact_commit_version": ARTIFACT_COMMIT_VERSION,
            "generation_id": str(generation_id),
            "pid": os.getpid(),
            "thread_id": threading.get_ident(),
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
        ensure_ascii=False,
        indent=2,
    )
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise IncompleteArtifactError(
            f"产物目录已存在发布中断标记 {path}：上一次发布未完成，拒绝覆盖"
        ) from exc
    try:
        os.write(fd, payload.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return path


def clear_incomplete_marker(target_dir: Path | str) -> None:
    """清除发布中断标记；清除失败视为发布未完成。"""
    path = incomplete_marker_path(target_dir)
    try:
        path.unlink()
    except FileNotFoundError as exc:
        raise IncompleteArtifactError(
            f"发布中断标记在清除前消失：{path}；无法证明本次发布完整，按未完成处理"
        ) from exc
    except OSError as exc:
        raise IncompleteArtifactError(
            f"清除发布中断标记失败：{path}：{exc}；本次发布按未完成处理"
        ) from exc


# ---------------------------------------------------------------------------
# 暂存目录与提交清单
# ---------------------------------------------------------------------------


@contextmanager
def staging_directory(target_dir: Path | str) -> Iterator[Path]:
    """在目标目录同父目录创建独占暂存目录，退出时清理。

    暂存目录名为 ``.<目标目录名>.staging-<随机后缀>``，与目标目录同级，
    保证发布时可以用 ``os.replace`` 做同文件系统原子替换；失败/异常时
    暂存内容被清理（但不会掩盖调用方异常）。
    """
    target = canonical_target_dir(target_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{target.name}.staging-", dir=str(target.parent))
    )
    _LOGGER.debug("创建产物暂存目录：%s（目标 %s）", staging, target)
    try:
        yield staging
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def new_generation_id() -> str:
    """生成新的存储代标识（只用于受控读取绑定，不参与科学身份）。"""
    return uuid.uuid4().hex


def _normalize_relative(relative: str) -> PurePosixPath:
    if not isinstance(relative, str) or not relative:
        raise ArtifactIntegrityError(f"产物相对路径必须为非空字符串：{relative!r}")
    if "\\" in relative:
        raise ArtifactIntegrityError(f"产物相对路径不得含反斜杠：{relative!r}")
    posix = PurePosixPath(relative)
    if posix.is_absolute() or any(part in {"", ".", ".."} for part in posix.parts):
        raise ArtifactIntegrityError(f"产物相对路径越界/非法：{relative!r}")
    return posix


def normalize_relative_path(relative: str) -> PurePosixPath:
    """校验并返回产物内相对路径（拒绝绝对/越界/反斜杠/空段）。

    Raises:
        ArtifactIntegrityError: 路径非法或越界。
    """
    return _normalize_relative(relative)


def _safe_join(root: Path, relative: str) -> Path:
    posix = _normalize_relative(relative)
    candidate = root.joinpath(*posix.parts)
    try:
        resolved_root = root.resolve()
        resolved = candidate.resolve()
    except (OSError, RuntimeError) as exc:
        raise ArtifactIntegrityError(f"产物路径无法解析：{relative!r}：{exc}") from exc
    if not resolved.is_relative_to(resolved_root):
        raise ArtifactIntegrityError(f"产物路径逃逸出目标目录：{relative!r}")
    return candidate


def _iter_staged_files(staging: Path) -> Iterator[tuple[str, Path]]:
    for path in sorted(staging.rglob("*")):
        if path.is_symlink():
            raise ArtifactIntegrityError(f"暂存目录不得含符号链接：{path}")
        if path.is_file():
            yield path.relative_to(staging).as_posix(), path


def _classify_kind(relative: str, compat_names: frozenset[str]) -> str:
    if relative == ARTIFACT_JSON_NAME:
        return "artifact_json"
    if relative == ARTIFACT_NPZ_NAME:
        return "artifact_npz"
    if relative.startswith(f"{SNAPSHOT_DIR_NAME}/"):
        rest = relative[len(SNAPSHOT_DIR_NAME) + 1 :]
        if rest == SNAPSHOT_MANIFEST_NAME:
            return "snapshot_manifest"
        if rest == SNAPSHOT_CONFIG_NAME:
            return "snapshot_config"
        if rest == SNAPSHOT_SCENE_NAME:
            return "snapshot_scene"
        if rest.startswith(f"{SNAPSHOT_FILES_DIR_NAME}/"):
            return "snapshot_file"
        raise ArtifactIntegrityError(f"暂存快照含未约定文件：{relative}")
    if relative in compat_names:
        return "compat_json" if relative.endswith(".json") else "compat_npz"
    raise ArtifactIntegrityError(f"暂存目录含未登记文件：{relative}")


def build_commit_manifest(
    staging_dir: Path | str,
    *,
    generation_id: str,
    episode_schema: str = EPISODE_SCHEMA,
    compat_names: Sequence[str] = (),
) -> dict[str, Any]:
    """为暂存目录内容构建 ``artifact_commit.json``（不写入文件）。

    Args:
        staging_dir: 已完成全部内容生成的暂存目录。
        generation_id: 本代标识。
        episode_schema: 产物 schema（保持 ``v12_episode_v2``）。
        compat_names: 兼容投影文件名（相对暂存根，必须已存在）。

    Returns:
        清单字典（已通过 :func:`validate_commit_manifest` 自检）。

    Raises:
        ArtifactIntegrityError: 有未登记文件、缺必需文件或投影文件名非法。
    """
    staging = Path(staging_dir)
    compat = frozenset(str(name) for name in compat_names)
    for name in compat:
        posix = _normalize_relative(name)
        if len(posix.parts) != 1:
            raise ArtifactIntegrityError(f"兼容投影文件名必须是暂存根下单文件名：{name!r}")
    entries: list[dict[str, Any]] = []
    for relative, path in _iter_staged_files(staging):
        if relative == ARTIFACT_COMMIT_NAME:
            continue
        entries.append(
            {
                "path": relative,
                "sha256": _sha256_file(path),
                "size": int(path.stat().st_size),
                "kind": _classify_kind(relative, compat),
            }
        )
    entries.sort(key=lambda item: item["path"])
    manifest: dict[str, Any] = {
        "artifact_commit_version": ARTIFACT_COMMIT_VERSION,
        "generation_id": str(generation_id),
        "episode_schema": str(episode_schema),
        "files": entries,
    }
    validate_commit_manifest(manifest)
    return manifest


def validate_commit_manifest(
    manifest: Mapping[str, Any], *, require_complete: bool = True
) -> None:
    """校验提交清单结构与路径约束（不访问文件系统）。

    Raises:
        ArtifactIntegrityError: 版本/代标识/路径/摘要/类型/重复项不合规。
    """
    if not isinstance(manifest, Mapping):
        raise ArtifactIntegrityError("产物提交清单必须是 JSON 对象")
    version = manifest.get("artifact_commit_version")
    if version != ARTIFACT_COMMIT_VERSION:
        raise ArtifactIntegrityError(
            "不支持的产物提交清单版本："
            f"{version!r} != {ARTIFACT_COMMIT_VERSION}（本实现只接受版本 1）"
        )
    generation = manifest.get("generation_id")
    if not isinstance(generation, str) or not _GENERATION_PATTERN.fullmatch(generation):
        raise ArtifactIntegrityError(f"清单 generation_id 非法：{generation!r}")
    schema = manifest.get("episode_schema")
    if not isinstance(schema, str) or not schema:
        raise ArtifactIntegrityError(f"清单 episode_schema 非法：{schema!r}")
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise ArtifactIntegrityError("清单 files 必须是非空列表")
    seen: set[str] = set()
    kinds: set[str] = set()
    for index, entry in enumerate(files):
        if not isinstance(entry, Mapping):
            raise ArtifactIntegrityError(f"清单 files[{index}] 必须是对象")
        relative = entry.get("path")
        _normalize_relative(relative)  # type: ignore[arg-type]
        if relative == ARTIFACT_COMMIT_NAME:
            raise ArtifactIntegrityError("清单不得把自身登记为受控文件")
        assert isinstance(relative, str)
        if relative in seen:
            raise ArtifactIntegrityError(f"清单含重复路径：{relative}")
        seen.add(relative)
        digest = entry.get("sha256")
        if not isinstance(digest, str) or not _SHA256_PATTERN.fullmatch(digest):
            raise ArtifactIntegrityError(
                f"清单文件 {relative} 的 sha256 非法：{digest!r}"
            )
        size = entry.get("size")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactIntegrityError(f"清单文件 {relative} 的 size 非法：{size!r}")
        kind = entry.get("kind")
        if kind not in ARTIFACT_COMMIT_KINDS:
            raise ArtifactIntegrityError(
                f"清单文件 {relative} 的 kind 非法：{kind!r}"
            )
        kinds.add(kind)
    if require_complete and not _REQUIRED_KINDS.issubset(kinds):
        missing = sorted(_REQUIRED_KINDS - kinds)
        raise ArtifactIntegrityError(f"清单缺少必需文件类型：{missing}")


def write_commit_manifest(
    staging_dir: Path | str, manifest: Mapping[str, Any]
) -> Path:
    """把已校验清单写入暂存目录（发布时最后替换到目标目录）。"""
    validate_commit_manifest(manifest)
    path = Path(staging_dir) / ARTIFACT_COMMIT_NAME
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def read_commit_manifest(manifest_path: Path | str) -> dict[str, Any]:
    """读取并校验提交清单文件。"""
    path = Path(manifest_path)
    try:
        raw = _read_json(path)
    except (OSError, ValueError) as exc:
        raise ArtifactIntegrityError(f"产物提交清单无法解析：{path}：{exc}") from exc
    validate_commit_manifest(raw)
    return raw


def manifest_paths(manifest: Mapping[str, Any]) -> frozenset[str]:
    """返回清单登记的相对路径集合。"""
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ArtifactIntegrityError("清单 files 必须是非空列表")
    return frozenset(str(entry["path"]) for entry in files)


def verify_manifest_files(root: Path | str, manifest: Mapping[str, Any]) -> None:
    """核对目标/暂存目录中清单登记文件的完整性（缺失/大小/哈希漂移）。

    Raises:
        ArtifactIntegrityError: 任一受控文件缺失、为符号链接或摘要不一致。
    """
    root_path = Path(root)
    for entry in manifest["files"]:
        relative = str(entry["path"])
        path = _safe_join(root_path, relative)
        if path.is_symlink():
            raise ArtifactIntegrityError(f"受控产物不得为符号链接：{relative}")
        if not path.is_file():
            raise ArtifactIntegrityError(f"清单登记的受控文件缺失：{relative}")
        size = int(path.stat().st_size)
        if size != int(entry["size"]):
            raise ArtifactIntegrityError(
                f"受控文件大小不符：{relative}（清单 {entry['size']}，实际 {size}）"
            )
        digest = _sha256_file(path)
        if digest != entry["sha256"]:
            raise ArtifactIntegrityError(
                f"受控文件摘要不符：{relative}（清单 {entry['sha256']}，实际 {digest}）"
            )


def _unlink_quiet(path: Path) -> None:
    try:
        if path.is_symlink() or path.is_file():
            path.unlink()
    except FileNotFoundError:  # pragma: no cover - 上一代已被清理
        return


def publish_staged_artifacts(
    staging_dir: Path | str,
    target_dir: Path | str,
    *,
    expected_generation_id: str,
) -> None:
    """把已校验的暂存内容发布为目标目录的新一代（T2 顺序）。

    调用方必须已在当前线程持有目标目录的 :class:`ArtifactLock`；本函数
    不获取锁。成功返回时``.artifact_incomplete`` 已清除、清单已发布；
    任何异常都会保留不完整标记（若已写入）并释放本进程锁由调用方负责。

    Args:
        staging_dir: 暂存目录（含 JSON/NPZ/snapshot/兼容投影/清单）。
        target_dir: 目标产物目录。
        expected_generation_id: 期望发布的代标识（必须与清单一致）。

    Raises:
        ArtifactIntegrityError: 暂存清单缺失/不一致、目标旧清单损坏等。
        IncompleteArtifactError: 目标目录已有发布中断标记或清除标记失败。
        OSError: 文件替换失败。
    """
    staging = canonical_target_dir(staging_dir)
    target = canonical_target_dir(target_dir)
    _require_lock_held(target)

    manifest_path = staging / ARTIFACT_COMMIT_NAME
    if not manifest_path.is_file():
        raise ArtifactIntegrityError(
            f"暂存目录缺少提交清单 {ARTIFACT_COMMIT_NAME}：{staging}"
        )
    manifest = read_commit_manifest(manifest_path)
    if manifest["generation_id"] != str(expected_generation_id):
        raise ArtifactIntegrityError(
            "暂存清单 generation_id 与本次发布不一致："
            f"{manifest['generation_id']!r} != {expected_generation_id!r}"
        )
    verify_manifest_files(staging, manifest)

    _ensure_not_incomplete(target)

    old_paths: frozenset[str] = frozenset()
    target_manifest = target / ARTIFACT_COMMIT_NAME
    if target_manifest.is_file() or target_manifest.is_symlink():
        old_manifest = read_commit_manifest(target_manifest)
        old_paths = manifest_paths(old_manifest)
    new_paths = manifest_paths(manifest)

    target.mkdir(parents=True, exist_ok=True)
    write_incomplete_marker(target, str(manifest["generation_id"]))
    try:
        # 1) 只清理上一代清单登记的受控文件；其它日志/产物不动。
        for relative in sorted(old_paths - new_paths):
            _unlink_quiet(_safe_join(target, relative))
        # 兼容投影旧文件不属于“清单登记路径”（legacy 无清单）：新协议若
        # 不发布兼容投影，必须显式移除旧 r1d_episode.*，否则读取端会因
        # 未登记兼容副本拒绝整个目录。
        for name in COMPAT_PROJECTION_WATCH_NAMES:
            if name not in new_paths:
                _unlink_quiet(target / name)
        # 2) 先替换根级协议文件（JSON/NPZ/兼容投影）。
        snapshot_prefix = f"{SNAPSHOT_DIR_NAME}/"
        snapshot_entries: list[Mapping[str, Any]] = []
        for entry in manifest["files"]:
            relative = str(entry["path"])
            if relative.startswith(snapshot_prefix):
                snapshot_entries.append(entry)
                continue
            source = _safe_join(staging, relative)
            destination = _safe_join(target, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, destination)
        # 3) 整体替换快照目录（暂存侧已完整构建）。
        snapshot_source = staging / SNAPSHOT_DIR_NAME
        if not snapshot_source.is_dir():
            raise ArtifactIntegrityError(
                f"暂存目录缺少快照目录 {SNAPSHOT_DIR_NAME}/：{staging}"
            )
        snapshot_destination = target / SNAPSHOT_DIR_NAME
        if snapshot_destination.is_symlink() or snapshot_destination.is_file():
            snapshot_destination.unlink()
        elif snapshot_destination.exists():
            shutil.rmtree(snapshot_destination)
        os.replace(snapshot_source, snapshot_destination)
        # 4) 暂存内容必须全部被发布，不得留下未登记文件。
        leftovers = [
            relative
            for relative, _ in _iter_staged_files(staging)
            if relative != ARTIFACT_COMMIT_NAME
        ]
        if leftovers:
            raise ArtifactIntegrityError(
                f"发布后暂存目录仍有未登记文件：{sorted(leftovers)[:10]}"
            )
        # 5) 清单最后发布（同目录 os.replace），再清除不完整标记。
        os.replace(manifest_path, target / ARTIFACT_COMMIT_NAME)
        clear_incomplete_marker(target)
    except BaseException:
        _LOGGER.exception("产物发布失败，保留不完整标记等待人工处置：%s", target)
        raise
    _LOGGER.info(
        "v2 产物已发布 %s（generation_id=%s，受控文件 %s 个）",
        target,
        manifest["generation_id"],
        len(manifest["files"]),
    )


# ---------------------------------------------------------------------------
# 受控读取会话
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ArtifactReadView:
    """一次受控读取会话物化出的同代产物视图。"""

    payload: dict[str, Any]
    arrays: dict[str, np.ndarray]
    manifest: dict[str, Any] | None
    generation_id: str | None
    legacy: bool
    directory: Path

    @property
    def file_paths(self) -> frozenset[str]:
        """本代清单登记的受控相对路径（legacy 为空集）。"""
        return frozenset() if self.manifest is None else manifest_paths(self.manifest)


class ArtifactReadSession:
    """持锁读取同一代产物并完整物化数组（T3）。

    用法::

        with ArtifactReadSession(directory) as session:
            view = session.load_view()
            model_bytes = session.read_registered_bytes("snapshot/manifest.json")
    """

    def __init__(self, target_dir: Path | str):
        self._target = canonical_target_dir(target_dir)
        self._lock: ArtifactLock | None = None
        self._view: ArtifactReadView | None = None

    @property
    def directory(self) -> Path:
        """被读取的规范化产物目录。"""
        return self._target

    def __enter__(self) -> Self:
        self._lock = acquire_artifact_lock(self._target, purpose="artifact-read")
        try:
            _ensure_not_incomplete(self._target)
        except BaseException:
            self._lock.release()
            self._lock = None
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> Literal[False]:
        if self._lock is not None:
            self._lock.release()
            self._lock = None
        return False

    def load_view(self) -> ArtifactReadView:
        """读取清单/JSON/NPZ 并校验全部受控文件后返回视图（结果缓存）。"""
        if self._view is not None:
            return self._view
        if self._lock is None:
            raise RuntimeError("ArtifactReadSession 必须先通过 with 进入")
        payload_path = self._target / ARTIFACT_JSON_NAME
        npz_path = self._target / ARTIFACT_NPZ_NAME
        manifest_path = self._target / ARTIFACT_COMMIT_NAME
        if manifest_path.is_file() or manifest_path.is_symlink():
            # 新协议：先读清单并按清单校验全部受控文件（缺失/篡改均为完整性问题），
            # 再解析 JSON/NPZ，避免把受控文件缺失误报成 legacy 的 FileNotFoundError。
            try:
                manifest = read_commit_manifest(manifest_path)
            except (OSError, ValueError) as exc:
                raise ArtifactIntegrityError(
                    f"产物提交清单无法解析：{manifest_path}：{exc}"
                ) from exc
            verify_manifest_files(self._target, manifest)
            registered = manifest_paths(manifest)
            for required in (ARTIFACT_JSON_NAME, ARTIFACT_NPZ_NAME):
                if required not in registered:
                    raise ArtifactIntegrityError(f"清单未登记必需产物文件：{required}")
            try:
                payload = _read_json(payload_path)
            except (OSError, ValueError) as exc:
                raise ArtifactIntegrityError(
                    f"产物 JSON 无法解析：{payload_path}：{exc}"
                ) from exc
            arrays = _load_npz_arrays(npz_path)
            payload_flag = payload.get("artifact_commit_version")
            if payload_flag != ARTIFACT_COMMIT_VERSION:
                raise ArtifactIntegrityError(
                    "产物目录存在提交清单但 payload 缺少合法的 "
                    f"artifact_commit_version（实际 {payload_flag!r}）"
                )
            if payload.get("generation_id") != manifest["generation_id"]:
                raise ArtifactIntegrityError(
                    "payload generation_id 与清单不一致："
                    f"{payload.get('generation_id')!r} != {manifest['generation_id']!r}"
                )
            schema = payload.get("schema")
            if manifest["episode_schema"] != schema:
                raise ArtifactIntegrityError(
                    "清单 episode_schema 与 payload schema 不一致："
                    f"{manifest['episode_schema']!r} != {schema!r}"
                )
            unregistered = [
                name
                for name in COMPAT_PROJECTION_WATCH_NAMES
                if (self._target / name).is_file() and name not in registered
            ]
            if unregistered:
                raise ArtifactIntegrityError(
                    "新协议产物目录含未登记兼容副本，拒绝消费："
                    f"{unregistered}（必须由 writer 在清单中登记）"
                )
            self._view = ArtifactReadView(
                payload=payload,
                arrays=arrays,
                manifest=manifest,
                generation_id=str(manifest["generation_id"]),
                legacy=False,
                directory=self._target,
            )
            return self._view
        # legacy：无清单且 payload 无新协议标志，保持拆分前错误契约。
        if not payload_path.is_file():
            raise FileNotFoundError(f"缺少产物 JSON：{payload_path}")
        if not npz_path.is_file():
            raise FileNotFoundError(f"缺少产物 NPZ：{npz_path}")
        payload = _read_json(payload_path)
        # R1-ART-01：键存在即声明了新协议，值即使为 null/未知版本也不能降级
        # 成 legacy（否则序列化异常/截断的新产物会被当成旧格式静默读取）。
        if "artifact_commit_version" in payload:
            raise ArtifactIntegrityError(
                "payload 声明了 artifact_commit_version（新协议，实际 "
                f"{payload.get('artifact_commit_version')!r}）但缺少 "
                f"{ARTIFACT_COMMIT_NAME}；不得按 legacy 读取"
            )
        arrays = _load_npz_arrays(npz_path)
        self._view = ArtifactReadView(
            payload=payload,
            arrays=arrays,
            manifest=None,
            generation_id=None,
            legacy=True,
            directory=self._target,
        )
        return self._view

    def read_registered_bytes(self, relative: str) -> bytes:
        """读取受控文件原始字节；新协议必须已在清单登记且摘要一致。"""
        view = self.load_view()
        posix = _normalize_relative(relative)
        key = posix.as_posix()
        if view.legacy:
            return (self._target / Path(*posix.parts)).read_bytes()
        entry = _manifest_entry_by_path(view.manifest, key)
        if entry is None:
            raise ArtifactIntegrityError(
                f"新协议产物目录未登记文件 {key!r}，拒绝消费（兼容投影必须由 "
                "writer 在提交清单中登记）"
            )
        path = _safe_join(self._target, key)
        if path.is_symlink() or not path.is_file():
            raise ArtifactIntegrityError(f"受控文件缺失或为符号链接：{key}")
        data = path.read_bytes()
        if len(data) != int(entry["size"]):
            raise ArtifactIntegrityError(f"受控文件大小不符：{key}")
        if _sha256_bytes(data) != entry["sha256"]:
            raise ArtifactIntegrityError(f"受控文件摘要不符：{key}")
        return data

    def read_registered_json(self, relative: str) -> dict[str, Any]:
        """读取受控 JSON 文件并返回对象。"""
        data = self.read_registered_bytes(relative)
        try:
            raw = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ArtifactIntegrityError(
                f"受控 JSON 无法解析：{relative}：{exc}"
            ) from exc
        if not isinstance(raw, dict):
            raise ArtifactIntegrityError(f"受控 JSON 顶层必须是对象：{relative}")
        return raw

    def read_registered_npz(self, relative: str) -> dict[str, np.ndarray]:
        """读取受控 NPZ 文件并完整物化为内存数组。"""
        data = self.read_registered_bytes(relative)
        try:
            with np.load(_BytesPath(data), allow_pickle=False) as archive:
                return {
                    name: np.array(archive[name], copy=True)
                    for name in archive.files
                }
        except (ValueError, OSError) as exc:
            raise ArtifactIntegrityError(
                f"受控 NPZ 无法解析：{relative}：{exc}"
            ) from exc


def _manifest_entry_by_path(
    manifest: Mapping[str, Any] | None, relative: str
) -> Mapping[str, Any] | None:
    if manifest is None:
        return None
    for entry in manifest["files"]:
        if entry["path"] == relative:
            return entry
    return None


class _BytesPath:
    """给 ``np.load`` 提供内存字节的极小只读 file-like 包装（支持 with）。"""

    def __init__(self, data: bytes):
        self._data = data
        self._position = 0

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            chunk = self._data[self._position :]
            self._position = len(self._data)
            return chunk
        chunk = self._data[self._position : self._position + size]
        self._position += len(chunk)
        return chunk

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self._position = offset
        elif whence == 1:
            self._position += offset
        elif whence == 2:
            self._position = len(self._data) + offset
        else:  # pragma: no cover - np.load 不会用到其它 whence
            raise ValueError(f"不支持 whence={whence}")
        return self._position

    def tell(self) -> int:
        return self._position

    def seekable(self) -> bool:
        """np.load 的 zipfile 访问要求声明可 seek。"""
        return True

    def readable(self) -> bool:
        """只读包装。"""
        return True

    def close(self) -> None:
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> Literal[False]:
        return False


def _load_npz_arrays(npz_path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(npz_path, allow_pickle=False) as archive:
            return {
                name: np.array(archive[name], copy=True) for name in archive.files
            }
    except (ValueError, OSError) as exc:
        raise ArtifactIntegrityError(f"产物 NPZ 无法解析：{npz_path}：{exc}") from exc


@contextmanager
def artifact_read_session(target_dir: Path | str) -> Iterator[ArtifactReadSession]:
    """打开受控读取会话（上下文管理器语法糖）。"""
    with ArtifactReadSession(target_dir) as session:
        yield session


def load_artifact_view(target_dir: Path | str) -> ArtifactReadView:
    """一次性完成受控读取并释放锁，返回物化视图。"""
    with ArtifactReadSession(target_dir) as session:
        return session.load_view()
