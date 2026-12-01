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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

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

#: 可随回合结果一起落盘的“输入快照”角色（B2/T7）。
#: 目标实现（如 ``joint_reference``）只把加载时的原始字节与内容哈希作为
#: 中性数据投影进来；产物层不解释其内部格式，也不 import 目标实现。
INPUT_SNAPSHOT_ROLES: tuple[str, ...] = ("joint_reference",)
#: 输入快照在 ``snapshot/files/`` 下的子目录名。
SNAPSHOT_INPUTS_DIRNAME = "inputs"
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
class ArtifactInputSnapshot:
    """产物快照中保存的输入原始字节（中性数据合同，B2/T7）。

    目标实现把“声明输入文件”的加载时字节与内容哈希交给 artifacts 落盘；
    读取端按角色还原该字节，可用于在源文件删除/改写后重建目标。产物层
    只校验 ``sha256`` 与 ``raw_bytes`` 一致，不解析内容、不依赖目标类型。

    Attributes:
        role: 输入角色（取值必须属于 :data:`INPUT_SNAPSHOT_ROLES`）。
        sha256: 加载时内容摘要（十六进制小写）。
        raw_bytes: 加载时原始字节（逐字节原样保存）。
        relative_path: 快照内相对路径（``snapshot/`` 下，posix 形式）。
    """

    role: str
    sha256: str
    raw_bytes: bytes
    relative_path: str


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
    #: 本次产物登记的输入快照（按角色索引）；历史产物无该字段时为空映射，
    #: 语义为“未知”，读取端不得补填或猜测来源。``init=False``：该映射由
    #: 受控读取在构造后附加，不改变 p0 冻结的构造签名（B2/T7）。
    input_snapshots: Mapping[str, ArtifactInputSnapshot] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )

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

@runtime_checkable
class EpisodeResultLike(Protocol):
    """写盘所依赖的回合结果**中性结构合同**（B2/T7，结构化子类型）。

    artifacts 只消费下列公开字段；真实结果类型
    ``src.sim.episode.types.V12EpisodeResult`` 天然满足该协议。使用结构化
    检查而不是 ``isinstance(实现类)``，产物层因此不必在运行期反向 import
    回合实现层（依赖方向：artifacts 只消费中性数据合同）。
    """

    config: Any
    robot_id: str
    mode: str
    joint_names: tuple[str, ...]
    racket_id: str
    X: np.ndarray
    U: np.ndarray
    ball_pos: np.ndarray
    ball_vel: np.ndarray
    time: np.ndarray
    racket_pos: np.ndarray
    hit_type: str
    hit_step: int | None
    active_contact: bool
    passive_contact: bool
    v_ee_at_hit: np.ndarray
    ball_out_speed: float
    ball_out_vy: float
    model_dependency_manifest: Any
    metrics: Any
