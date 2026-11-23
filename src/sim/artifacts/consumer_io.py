"""活跃消费者（脚本/绘图/视频核验）的统一受控产物读取入口（B2/T1 + R1-ART-01）。

本模块把三类判断收敛到一处，避免各脚本各复制一套协议细节：

* :func:`has_protocol_signal` —— 目录是否带新协议信号（提交清单
  ``artifact_commit.json``、发布中断标记 ``.artifact_incomplete``、或 payload
  **存在** ``artifact_commit_version`` 键）。三者皆无才是 legacy 目录。
* :func:`open_consumer_artifacts` —— 唯一的公共消费者入口。它在**同一个
  artifact 读互斥范围**内完成“判格式 + 完整物化读取”：先取得目录读锁，
  锁内再判断新协议/legacy，然后才返回可读视图；视图存活期间锁一直持有，
  退出时释放。这样 writer 在 legacy→新代发布切换期间无法让消费者读到
  “旧 legacy 数据 + writer 已进入发布”的混合状态。
* :func:`load_legacy_episode_npz` —— 独立旧格式 episode NPZ（含 ``metadata``
  字段）的显式加载；位于受控协议目录内或使用协议文件名的 NPZ 明确拒绝，
  防止把 ``v12_episode.npz`` 当旧格式文件裸读。读取同样在父目录读锁内进行。

本模块只读，不写产物文件、不发布；为建立互斥会在产物目录的父目录创建
``.{目录名}.artifact.lock`` 读锁文件（由 :func:`acquire_artifact_lock` 管理）。
调用方仍应把 busy/incomplete/摘要漂移等异常当作显式失败处理，不得降级为
legacy。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.sim.artifacts.transaction import (
    ArtifactLock,
    ArtifactReadSession,
    acquire_artifact_lock,
)
from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_NAME,
    ARTIFACT_JSON_NAME,
    ARTIFACT_NPZ_NAME,
    INCOMPLETE_MARKER_NAME,
    ArtifactIntegrityError,
)

#: 新协议信号文件（存在任一即按新协议目录处理，不得降级 legacy）。
_PROTOCOL_SIGNAL_NAMES = (ARTIFACT_COMMIT_NAME, INCOMPLETE_MARKER_NAME)

#: 协议产物 NPZ 文件名；不能被当作独立旧格式 episode NPZ 裸读。
_PROTOCOL_EPISODE_NPZ_NAMES = frozenset({ARTIFACT_NPZ_NAME, "r1d_episode.npz"})

#: 向上探测协议信号的祖先层数（覆盖 snapshot/files/assets 内的嵌套文件）。
_ANCESTOR_PROBE_DEPTH = 4

#: payload 中的新协议标志键；键存在即代表新协议（值可为 null/未知版本）。
ARTIFACT_COMMIT_VERSION_KEY = "artifact_commit_version"


def has_protocol_signal(artifact_dir: str | Path) -> bool:
    """探测产物目录是否带新协议信号（T1）。

    三个信号任一成立即视为新协议目录：提交清单、发布中断标记、payload
    **存在** ``artifact_commit_version`` 键。注意：键存在但值为 ``null``、
    非法字符串或未知版本同样算新协议信号（损坏的新产物），不得降级 legacy；
    只有三信号完全缺失才是 legacy。**不得**用“目录里有 r1d_episode.*”或
    “缺 r1d_episode.*”推断协议，避免把 legacy 目录误判成新协议。

    Args:
        artifact_dir: 产物目录（可为不存在的路径）。

    Returns:
        带新协议信号时为 True。
    """
    directory = Path(artifact_dir)
    if not directory.is_dir():
        return False
    for name in _PROTOCOL_SIGNAL_NAMES:
        if (directory / name).exists():
            return True
    payload_path = directory / ARTIFACT_JSON_NAME
    if not payload_path.is_file():
        return False
    try:
        raw = json.loads(payload_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(raw, dict) and ARTIFACT_COMMIT_VERSION_KEY in raw


def _read_legacy_json(path: Path) -> Any:
    """按 legacy 语义裸读 JSON（错误类型/文案保持旧的直接读取行为）。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少产物 JSON：{path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _load_legacy_npz(path: Path) -> dict[str, np.ndarray]:
    """按 legacy 语义完整物化 NPZ（不返回 lazy 句柄）。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少产物 NPZ：{path}")
    with np.load(path, allow_pickle=False) as data:
        return {name: np.array(data[name], copy=True) for name in data.files}


def _protocol_ancestor(path: Path) -> Path | None:
    """返回 ``path`` 的祖先中含新协议信号的目录（若有）。"""
    current = path.parent
    for _ in range(_ANCESTOR_PROBE_DEPTH):
        if current == current.parent:
            return None
        if has_protocol_signal(current):
            return current
        current = current.parent
    return None


@dataclass
class ConsumerArtifactAccess:
    """一次消费者读取的只读视图（统一新协议/legacy 两种目录形态）。

    视图由 :func:`open_consumer_artifacts` 在持有目录读锁的前提下创建；
    ``with`` 退出（或显式 :meth:`close`）之前，对 ``read_json`` / ``read_npz``
    / ``read_bytes`` 的调用都在同一把读锁内完成。

    Attributes:
        directory: 产物目录（规范化前的调用方路径）。
        legacy: 是否为无新协议信号的 legacy 目录。
        generation_id: 新协议产物代际；legacy 为 None。
        payload: ``v12_episode.json`` 的 payload（未请求时为 None）。
        arrays: ``v12_episode.npz`` 的完整数组（未请求时为 None）。
    """

    directory: Path
    legacy: bool
    generation_id: str | None
    payload: dict[str, Any] | None = None
    arrays: dict[str, np.ndarray] | None = None
    _session: ArtifactReadSession | None = field(default=None, repr=False)
    _lock: ArtifactLock | None = field(default=None, repr=False)

    @property
    def file_paths(self) -> frozenset[str]:
        """新协议提交清单登记的全部相对路径；legacy 目录为空集合。"""
        if self._session is None:
            return frozenset()
        return self._session.load_view().file_paths

    def read_json(self, name: str = ARTIFACT_JSON_NAME) -> Any:
        """读取目录内 JSON：新协议必须已登记，legacy 直接裸读（均在读锁内）。

        Args:
            name: 相对文件名（默认 ``v12_episode.json``）。

        Returns:
            解析后的 JSON 值。
        """
        if self._session is not None:
            return self._session.read_registered_json(name)
        return _read_legacy_json(self.directory / name)

    def read_npz(self, name: str = ARTIFACT_NPZ_NAME) -> dict[str, np.ndarray]:
        """读取目录内 NPZ 并完整物化：新协议必须已登记，legacy 直接裸读（均在读锁内）。

        Args:
            name: 相对文件名（默认 ``v12_episode.npz``）。

        Returns:
            数组名到数组的字典。
        """
        if self._session is not None:
            return self._session.read_registered_npz(name)
        return _load_legacy_npz(self.directory / name)

    def read_bytes(self, name: str) -> bytes:
        """读取目录内文件字节：新协议必须已登记且摘要一致，legacy 直接读（均在读锁内）。

        Args:
            name: 相对文件名。

        Returns:
            文件字节。
        """
        if self._session is not None:
            return self._session.read_registered_bytes(name)
        return (self.directory / name).read_bytes()

    def close(self) -> None:
        """释放受控读取会话与目录读锁（重复调用安全）。"""
        session = self._session
        self._session = None
        if session is not None:
            session.__exit__(None, None, None)
        lock = self._lock
        self._lock = None
        if lock is not None:
            lock.release()


@contextmanager
def _open_locked_consumer_view(
    directory: Path,
    *,
    load_arrays: bool,
    load_payload: bool,
) -> Iterator[ConsumerArtifactAccess]:
    """在目录读锁内完成“判格式 + 完整物化读取”的内部唯一入口。

    修复 R1-ART-01：格式探测与真正读取必须在同一个锁范围内完成，禁止先在
    锁外探测、再在锁外（或另一次加锁）读取。

    Args:
        directory: 产物目录。
        load_arrays: 是否把 ``v12_episode.npz`` 数组暴露到视图。
        load_payload: 是否把 ``v12_episode.json`` payload 暴露到视图。

    Yields:
        :class:`ConsumerArtifactAccess` 只读视图；退出时释放锁与会话。
    """
    lock = acquire_artifact_lock(directory, purpose="artifact-read")
    session: ArtifactReadSession | None = None
    try:
        if has_protocol_signal(directory):
            # 新协议：读锁内进入受控会话并完整物化 payload/数组/清单。
            # 同线程只读用途可重入，会话内部会再取一次读锁（depth +1）。
            session = ArtifactReadSession(directory)
            session.__enter__()
            view = session.load_view()
            yield ConsumerArtifactAccess(
                directory=directory,
                legacy=False,
                generation_id=view.generation_id,
                payload=view.payload if load_payload else None,
                arrays=view.arrays if load_arrays else None,
                _session=session,
                _lock=lock,
            )
            return
        # 真正 legacy（三信号全无）：仍在读锁内完成裸读；锁保持到视图关闭。
        payload: dict[str, Any] | None = None
        arrays: dict[str, np.ndarray] | None = None
        if load_payload:
            payload = _read_legacy_json(directory / ARTIFACT_JSON_NAME)
        if load_arrays:
            arrays = _load_legacy_npz(directory / ARTIFACT_NPZ_NAME)
        yield ConsumerArtifactAccess(
            directory=directory,
            legacy=True,
            generation_id=None,
            payload=payload,
            arrays=arrays,
            _lock=lock,
        )
    finally:
        # 视图 close() 可能已提前释放；session/lock 的退出均幂等。
        if session is not None:
            session.__exit__(None, None, None)
        lock.release()


@contextmanager
def open_consumer_artifacts(
    artifact_dir: str | Path,
    *,
    load_arrays: bool = True,
    load_payload: bool = True,
) -> Iterator[ConsumerArtifactAccess]:
    """打开消费者只读视图：读锁内判格式，新协议完整物化、legacy 保持旧裸读语义。

    Args:
        artifact_dir: 产物目录。
        load_arrays: 是否预加载 ``v12_episode.npz`` 的全部数组。
        load_payload: 是否预加载 ``v12_episode.json`` 的 payload。

    Yields:
        :class:`ConsumerArtifactAccess` 只读视图；退出时释放会话与读锁。

    Raises:
        IncompleteArtifactError: 目录带发布中断标记（优先于任何回退）。
        ArtifactBusyError: 目录正被写入/发布（读锁冲突）。
        ArtifactIntegrityError: 清单/登记文件/摘要/未登记兼容副本校验失败。
        FileNotFoundError: legacy 目录缺少请求的 JSON/NPZ。
    """
    directory = Path(artifact_dir)
    with _open_locked_consumer_view(
        directory,
        load_arrays=load_arrays,
        load_payload=load_payload,
    ) as access:
        yield access


def load_legacy_episode_npz(path: str | Path) -> dict[str, Any]:
    """加载独立旧格式 episode NPZ（含 ``metadata`` 字段）。

    该格式由历史渲染/核验脚本使用（NPZ 内嵌 ``metadata`` JSON 字符串），
    不属于 T1 的受控 v12 产物协议。读取前先在 NPZ 所在目录取得 artifact 读锁，
    并在**锁内**重新探测协议祖先，避免“先无锁探测、后裸读”的窗口（R1-ART-01）。
    若 NPZ 位于受控新协议目录内（含其 snapshot 闭包）或使用协议文件名，则
    明确拒绝，避免把 ``v12_episode.npz`` 当作旧格式文件裸读后静默读到错误数据。

    Args:
        path: 旧格式 episode NPZ 路径。

    Returns:
        完整物化的数组字典（含原始 ``metadata`` 条目）。

    Raises:
        FileNotFoundError: 路径不是文件。
        ArtifactBusyError: NPZ 所在目录正被写入/发布（读锁冲突）。
        ArtifactIntegrityError: NPZ 属于受控新协议产物或使用协议文件名。
        ValueError: NPZ 缺少 ``metadata`` 字段（不是旧格式 episode）。
    """
    episode_path = Path(path)
    if not episode_path.is_file():
        raise FileNotFoundError(f"episode NPZ 不存在：{episode_path}")
    if episode_path.name in _PROTOCOL_EPISODE_NPZ_NAMES:
        # 文件名判断无需读盘即可安全完成；先拒绝，避免在协议目录上取锁。
        raise ArtifactIntegrityError(
            f"{episode_path.name} 是协议产物文件，不能按独立旧格式 episode "
            f"NPZ 裸读：{episode_path}；请使用受控读取入口读取协议目录"
        )
    lock = acquire_artifact_lock(episode_path.parent, purpose="artifact-read")
    try:
        ancestor = _protocol_ancestor(episode_path)
        if ancestor is not None:
            raise ArtifactIntegrityError(
                "episode NPZ 位于受控新协议产物目录中，必须经受控读取入口物化，"
                f"禁止裸读：{episode_path}（协议目录 {ancestor}）"
            )
        try:
            with np.load(episode_path, allow_pickle=True) as data:
                arrays = {
                    name: np.array(data[name], copy=True) for name in data.files
                }
        except (OSError, ValueError) as exc:
            raise ValueError(f"episode NPZ 无法读取：{episode_path}：{exc}") from exc
        if "metadata" not in arrays:
            raise ValueError(
                "episode NPZ 缺少 metadata 字段，不是旧格式 episode；"
                f"若为受控协议产物请用受控读取入口：{episode_path}"
            )
        return arrays
    finally:
        lock.release()
