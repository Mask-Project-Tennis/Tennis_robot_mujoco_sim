# D1 契约 §6 要求显式 `import X as X` 重导出；生成器保留原文件 typing
# 导入与分组风格。BLE001/TRY004/SIM102 为拆分前旧代码既有告警，
# 行为不变，仅在此保留（记入报告）。

"""V12 回合产物共享类型与 schema 常量（D1）。

本模块是 :class:`EpisodeArtifacts` / :class:`EpisodeReplayResult` 的**唯一
类定义**所在，同时集中定义产物 schema 版本、文件名、快照角色、依赖清单
角色等只读常量。其他 artifacts 子模块只从本模块导入，不重复定义。

设计约束：

* 不 import 任何 artifacts 内部模块（依赖图最底层）；
* 不 import MuJoCo、不做文件 IO；
* 字段顺序 / 类型 / ``frozen=True`` 与迁移前逐字一致。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_LOGGER = logging.getLogger(__name__)


class NonFiniteArtifactContentError(ValueError):
    """回合科学内容含非有限数组，无法物化为 v2 产物。

    该异常只表示“科学结果本身包含 NaN/Inf，无法用 v2 产物表达”：调用方
    （调参 worker）可以显式跳过 v2 写出并保留原始回合状态与失败原因，
    但仍必须保留其它已写证据。产物完整性错误（缺装配依赖清单、数组形状
    不一致、依赖摘要漂移、坏配置等）继续抛普通 ``ValueError``，不得被
    降级为科学失败。

    继承 ``ValueError`` 保持既有调用方对“内容不可物化”的捕获兼容。
    """


class ArtifactBusyError(ValueError):
    """产物目录已被其它写入者/读取者持有互斥锁（T1）。

    约定冲突时**立即**失败，不等待、不按时间阈值偷锁；调用方应把该异常
    视为受控协作范围内的正常拒绝，不得重试抢占或直接改写文件。
    """


class IncompleteArtifactError(ValueError):
    """产物目录存在发布中断标记或清单清除未完成（T2/T3）。

    该状态只能人工确认后清理，读取方不得降级 legacy、不得自动修补锁或
    标记；首版不提供自动恢复。
    """


class ArtifactIntegrityError(ValueError):
    """产物清单/文件摘要/跨代绑定不一致（T1/T3/T4）。

    例如清单缺文件、哈希漂移、路径越界、未登记兼容副本、跨代回放等；
    该异常表示“受控产物已不可信”，调用方不得吞掉后继续消费。
    """


EPISODE_SCHEMA = "v12_episode_v2"
ARTIFACT_JSON_NAME = "v12_episode.json"
ARTIFACT_NPZ_NAME = "v12_episode.npz"
#: 产物提交清单（T1）：同代 JSON/NPZ/快照闭包/兼容投影的路径、SHA-256、字节数。
ARTIFACT_COMMIT_NAME = "artifact_commit.json"
ARTIFACT_COMMIT_VERSION = 1
#: 发布中断标记（T2）：存在即表示该目录不是完整的一代，读取必须明确拒绝。
INCOMPLETE_MARKER_NAME = ".artifact_incomplete"
#: 同父目录互斥锁文件名前缀（T1）：``.<目标目录名>.artifact.lock``。
ARTIFACT_LOCK_SUFFIX = ".artifact.lock"
#: 兼容投影受控读取名单（T1）：新协议目录中出现但未登记在清单时拒绝消费。
COMPAT_PROJECTION_WATCH_NAMES: tuple[str, ...] = (
    "r1d_episode.json",
    "r1d_episode.npz",
)
ARTIFACT_COMMIT_KINDS: frozenset[str] = frozenset(
    {
        "artifact_json",
        "artifact_npz",
        "snapshot_manifest",
        "snapshot_config",
        "snapshot_scene",
        "snapshot_file",
        "compat_json",
        "compat_npz",
    }
)
SNAPSHOT_DIR_NAME = "snapshot"
SNAPSHOT_FILES_DIR_NAME = "files"
SNAPSHOT_MANIFEST_NAME = "manifest.json"
SNAPSHOT_CONFIG_NAME = "resolved_config.json"
SNAPSHOT_SCENE_NAME = "scene.json"
UNITS: dict[str, str] = {
    "position": "m",
    "linear_velocity": "m/s",
    "velocity": "m/s",
    "angle": "rad",
    "angular_velocity": "rad/s",
    "time": "s",
    "distance": "m",
    "control_torque": "N*m",
    "control_position": "rad",
}
SNAPSHOT_ROLES: tuple[str, ...] = (
    "robot_profile",
    "runtime",
    "task",
    "racket",
    "model",
)
INPUT_SHA_ROLES: tuple[str, ...] = (
    "robot_profile",
    "runtime",
    "task",
    "racket",
    "model",
    "assets",
    "scene_snapshot",
)
EOL_NORMALIZED_ROLES: tuple[str, ...] = (
    "robot_profile",
    "runtime",
    "task",
    "racket",
)
ASSET_XML_TAGS: tuple[str, ...] = ("mesh", "texture")
_ASSET_TAG_PATTERN = re.compile(
    r"<(mesh|texture)\b([^>]*?)/?>", re.IGNORECASE | re.DOTALL
)
_ASSET_FILE_ATTR_PATTERN = re.compile(
    r"""\bfile\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE
)
_COMPILER_OR_INCLUDE_PATTERN = re.compile(
    r"<(?P<tag>compiler|include)\b(?P<attrs>[^>]*?)/?>",
    re.IGNORECASE,
)
_ASSET_DIR_ATTRS: dict[str, str] = {
    "mesh": "meshdir",
    "texture": "texturedir",
}
DEPENDENCY_MANIFEST_VERSION = 1
DEPENDENCY_ROLE_MODEL = "model"
DEPENDENCY_ROLE_INCLUDE = "include"
DEPENDENCY_ROLE_ARM_FRAGMENT = "arm_fragment"
DEPENDENCY_ROLE_MESH = "mesh"
DEPENDENCY_ROLE_TEXTURE = "texture"
DEPENDENCY_XML_ROLES = frozenset(
    {
        DEPENDENCY_ROLE_MODEL,
        DEPENDENCY_ROLE_INCLUDE,
        DEPENDENCY_ROLE_ARM_FRAGMENT,
    }
)
DEPENDENCY_ASSET_ROLES = frozenset(
    {DEPENDENCY_ROLE_MESH, DEPENDENCY_ROLE_TEXTURE}
)
_DEPENDENCY_COPY_DIRNAME = "assets"
_INCLUDE_TAG_PATTERN = re.compile(r"<include\b[^>]*?/?>", re.IGNORECASE)
_MAX_INCLUDE_DEPTH = 8
REQUIRE_RESULT_DEPENDENCY_MANIFEST: bool = True
_CONFIG_PATH_FIELDS = (
    "robot_profile_path",
    "runtime_path",
    "racket_path",
    "task_path",
    "output_dir",
)
_CONFIG_ARRAY_FIELDS = ("target_center", "kp", "kd")
@dataclass(frozen=True)
class EpisodeArtifacts:
    """已落盘的 v2 产物（payload + 数组 + 目录 + 提交代）。

    ``generation_id`` 为 ``artifact_commit.json`` 记录的存储代标识（T3）：
    新协议产物非空；纯旧格式为 ``None``（legacy）。该字段只用于受控读取
    与跨代绑定，**不参与**算法评分/科学输入身份（T8）。
    """

    payload: dict[str, Any]
    arrays: dict[str, np.ndarray]
    directory: Path
    generation_id: str | None = None

    #: 便捷访问（与 NPZ 键一一对应）
    @property
    def X(self) -> np.ndarray:
        return self.arrays["X"]

    @property
    def U(self) -> np.ndarray:
        return self.arrays["U"]

    @property
    def ball_pos(self) -> np.ndarray:
        return self.arrays["ball_pos"]

    @property
    def ball_vel(self) -> np.ndarray:
        return self.arrays["ball_vel"]

    @property
    def time(self) -> np.ndarray:
        return self.arrays["time"]

    @property
    def racket_pos(self) -> np.ndarray:
        return self.arrays["racket_pos"]
@dataclass(frozen=True)
class EpisodeReplayResult:
    """回放结果（按名重建状态；不修改产物文件）。"""

    payload: dict[str, Any]
    ball_positions: np.ndarray
    racket_positions: np.ndarray
    speed: float
    viewer_opened: bool
    directory: Path


@dataclass(frozen=True)
class CompatProjection:
    """``write_episode_artifacts`` 同事务发布的兼容投影数据（T1）。

    只携带“投影本该写出的内容”，序列化与文件发布由 writer/事务层统一
    完成，避免 artifacts 反向 import runner/episode。``arrays`` 必须包含
    NPZ 所需的全部键（含 ``schema``/``simulation_only`` 等元数据数组），
    且每个值都能被 :func:`numpy.asarray` 物化。
    """

    json_name: str
    npz_name: str
    payload: Mapping[str, Any]
    arrays: Mapping[str, Any]
