"""R1D V12 T7 调参 campaign 的冻结协议、身份与序列化层（T0）。

本模块只依赖标准库与 NumPy，不导入 MuJoCo；它定义调参实验的不可变数据
结构、规范 JSON、SHA256 身份和任务清单读写。科学协议（评价时间轴、物理
失配条件、候选空间）一旦发布只增不改；任何影响科学结果的字段都必须进入
``task_id``，否则续跑与审计无法区分不同实验。

设计约束
--------
- **不依赖仿真**：T0 只做纯 Python 配置/数据生成，不创建 ``RM65Env``。
- **不可变**：所有 dataclass 都是 ``frozen=True``；数组以 tuple 或 list
  形式保存，避免调用方原地修改。
- **字节级稳定**：规范 JSON 使用 ``sort_keys``、紧凑分隔符和 UTF-8；
  浮点身份使用 ``float.hex()``，避免十进制往返误差。
- **身份分层**：candidate/case/task/campaign 各有独立摘要；输出根、worker
  数、机器名和启动时间不进入 ``task_id``。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Schema 版本
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "r1d_tuning_v1"
CAMPAIGN_SCHEMA_VERSION = "r1d_tuning_campaign_v1"
CANDIDATE_SCHEMA_VERSION = "r1d_tuning_candidate_v1"
CASE_SCHEMA_VERSION = "r1d_tuning_case_v1"
TASK_SCHEMA_VERSION = "r1d_tuning_task_v1"
ATTEMPT_SCHEMA_VERSION = "r1d_tuning_attempt_v1"
PHYSICS_SCHEMA_VERSION = "r1d_tuning_physics_v1"

PHASES: tuple[str, ...] = ("P0", "P1", "P2", "P3", "P4")
MODES: tuple[str, ...] = ("torque", "position")
ATTEMPT_STATUSES: tuple[str, ...] = (
    "ok",
    "failed",
    "timeout",
    "error",
    "interrupted",
)

#: 评价协议 v1 的默认值（冻结设计 `docs/experiments/design/r1d_v12_parallel_tuning.md` §3）。
EVALUATION_TOTAL_STEPS = 500
EVALUATION_MIN_POST_CONTACT_STEPS = 100
EVALUATION_CONTACT_DEADLINE_STEP = 400
EVALUATION_SETTLE_WINDOW_STEPS = 20
EVALUATION_QDOT_LIMIT_RAD_S = 0.5
EVALUATION_QDOT_RATIO_LIMIT = 0.1
EVALUATION_TCP_LIMIT_M_S = 0.1
EVALUATION_K_HIT_REMAINING = 99
EVALUATION_TIMEOUT_S = 900.0
EVALUATION_CONTACT_MIN_FACE_SPEED_M_S = 0.3

#: 物理失配条件（设计 §4.5）；``restitution=None`` 表示沿用标称值。
DEFAULT_PHYSICAL_CONDITIONS: tuple[PhysicalCondition, ...] = (
    ("nominal", 1.0, 1.0, 1.0, None, "标称"),
    ("damping_x0p5", 0.5, 1.0, 1.0, None, "执行侧 damping ×0.5"),
    ("damping_x1p5", 1.5, 1.0, 1.0, None, "执行侧 damping ×1.5"),
    ("armature_x0p5", 1.0, 0.5, 1.0, None, "执行侧 armature ×0.5"),
    ("armature_x2", 1.0, 2.0, 1.0, None, "执行侧 armature ×2"),
    ("racket_mass_x0p9", 1.0, 1.0, 0.9, None, "球拍质量 ×0.9"),
    ("racket_mass_x1p1", 1.0, 1.0, 1.1, None, "球拍质量 ×1.1"),
    ("restitution_0p65", 1.0, 1.0, 1.0, 0.65, "执行侧 restitution=0.65"),
    ("restitution_0p85", 1.0, 1.0, 1.0, 0.85, "执行侧 restitution=0.85"),
    (
        "combined_hardest",
        0.5,
        2.0,
        1.1,
        0.85,
        "组合最难：damping ×0.5、armature ×2、质量 ×1.1、restitution=0.85",
    ),
)


# ---------------------------------------------------------------------------
# 通用 JSON / 哈希 / 原子写
# ---------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """把配置/身份对象转换为可稳定序列化的 JSON 原生值。

    Args:
        value: 任意嵌套的 Python/NumPy 对象。

    Returns:
        JSON 原生对象（dict/list/str/int/float/bool/None）。

    Raises:
        TypeError: 遇到未声明转换规则的对象。
        ValueError: 浮点数为 NaN/Inf。
    """
    if dataclasses.is_dataclass(value):
        to_dict = getattr(value, "to_dict", None)
        if callable(to_dict):
            return to_dict()
        return {
            field.name: to_jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return to_jsonable(value.item())
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"JSON 不支持 NaN/Inf：{value!r}")
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    raise TypeError(f"无法序列化的对象类型：{type(value).__name__}")


def canonical_json(value: Any) -> str:
    """返回字节级稳定的规范 JSON 文本。"""
    return json.dumps(
        to_jsonable(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    """计算 UTF-8 文本的 SHA256 十六进制摘要。"""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_payload(value: Any) -> str:
    """计算规范 JSON 身份载荷的 SHA256 十六进制摘要。"""
    return sha256_text(canonical_json(value))


def sha256_file(path: Path) -> str:
    """按块计算文件 SHA256；文件不存在时抛 ``FileNotFoundError``。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """同目录临时文件 + ``os.replace`` 原子写文本。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def atomic_write_json(path: Path, payload: Any) -> None:
    """按规范 JSON 原子写文件（末尾带换行，便于 diff）。"""
    atomic_write_text(path, canonical_json(payload) + "\n")


def load_json(path: Path) -> Any:
    """读取 JSON 文件。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _float_hex(value: float) -> str:
    """浮点的精确身份表示；拒绝 NaN/Inf。"""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"身份字段不允许 NaN/Inf：{value!r}")
    return number.hex()


def _float_hex_tuple(values: Sequence[float]) -> list[str]:
    """三维浮点向量的精确身份表示。"""
    return [_float_hex(item) for item in values]


def _as_float_tuple(values: Sequence[float], *, name: str) -> tuple[float, float, float]:
    """校验并转换为三元浮点 tuple。"""
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size != 3:
        raise ValueError(f"{name} 必须是 3 维，实际 {array.size}")
    result = tuple(float(item) for item in array)
    if not all(math.isfinite(item) for item in result):
        raise ValueError(f"{name} 含 NaN/Inf：{result}")
    return result  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 评价协议
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationProtocol:
    """评价协议 v1 的不可变参数。

    时序固定为 2.5s/500 步；合格接触后至少观察 100 步；末段 20 步要求
    关节速度和 TCP 速度稳定。安全过滤全程不使用终段豁免。
    """

    protocol_version: str = "v1"
    total_steps: int = EVALUATION_TOTAL_STEPS
    min_post_contact_steps: int = EVALUATION_MIN_POST_CONTACT_STEPS
    contact_deadline_step: int = EVALUATION_CONTACT_DEADLINE_STEP
    settle_window_steps: int = EVALUATION_SETTLE_WINDOW_STEPS
    qdot_limit_rad_s: float = EVALUATION_QDOT_LIMIT_RAD_S
    qdot_ratio_limit: float = EVALUATION_QDOT_RATIO_LIMIT
    tcp_limit_m_s: float = EVALUATION_TCP_LIMIT_M_S
    k_hit_remaining: int = EVALUATION_K_HIT_REMAINING
    timeout_s: float = EVALUATION_TIMEOUT_S
    contact_min_face_speed_m_s: float = EVALUATION_CONTACT_MIN_FACE_SPEED_M_S
    recovery_hold: bool = True
    legacy_post_hit_hold_steps: int = 20

    def __post_init__(self) -> None:
        """校验时间轴与阈值；错误在设计期暴露。"""
        if self.total_steps <= 0:
            raise ValueError("total_steps 必须为正")
        if self.min_post_contact_steps < 0:
            raise ValueError("min_post_contact_steps 不能为负")
        if self.contact_deadline_step <= 0:
            raise ValueError("contact_deadline_step 必须为正")
        if self.contact_deadline_step + self.min_post_contact_steps > self.total_steps:
            raise ValueError(
                "contact_deadline_step + min_post_contact_steps 不能超过 total_steps"
            )
        if self.settle_window_steps <= 0:
            raise ValueError("settle_window_steps 必须为正")
        if self.qdot_limit_rad_s <= 0 or self.qdot_ratio_limit <= 0:
            raise ValueError("qdot 限值必须为正")
        if self.tcp_limit_m_s <= 0:
            raise ValueError("tcp 限值必须为正")
        if self.k_hit_remaining < 0:
            raise ValueError("k_hit_remaining 不能为负")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须为正")
        if self.contact_min_face_speed_m_s < 0:
            raise ValueError("contact_min_face_speed_m_s 不能为负")

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EvaluationProtocol:
        """从 JSON 字典恢复。"""
        return cls(**dict(payload))

    @property
    def hash(self) -> str:
        """评价协议摘要；任何字段变化都会改变它。"""
        return sha256_payload(self.to_dict())


# ---------------------------------------------------------------------------
# 物理失配条件
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhysicalCondition:
    """P3 的单个执行侧物理失配条件。

    ``restitution=None`` 表示沿用标称 ``scene.bounce_restitution``；
    ``apply_to`` 目前只允许 ``execution_only``，规划模型必须保持标称。
    """

    condition_id: str
    damping_scale: float
    armature_scale: float
    racket_mass_scale: float
    restitution: float | None
    notes: str = ""
    apply_to: str = "execution_only"

    def __post_init__(self) -> None:
        """校验条件 ID、缩放系数与作用范围。"""
        if not self.condition_id:
            raise ValueError("condition_id 不能为空")
        for name in ("damping_scale", "armature_scale", "racket_mass_scale"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} 必须为正有限数，实际 {value!r}")
        if self.restitution is not None and not 0.0 <= float(self.restitution) <= 1.0:
            raise ValueError("restitution 必须在 [0, 1]")
        if self.apply_to != "execution_only":
            raise ValueError("物理失配只允许 apply_to='execution_only'")

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PhysicalCondition:
        """从 JSON 字典恢复。"""
        return cls(**dict(payload))

    def actual_restitution(self, nominal: float) -> float:
        """返回该条件下的实际恢复系数。"""
        return float(nominal if self.restitution is None else self.restitution)

    @property
    def is_nominal(self) -> bool:
        """是否为标称条件。"""
        return self.condition_id == "nominal"

    @property
    def hash(self) -> str:
        """条件摘要。"""
        return sha256_payload(self.to_dict())


# ---------------------------------------------------------------------------
# 候选
# ---------------------------------------------------------------------------


def compute_candidate_id(mode: str, control_identity: Mapping[str, Any]) -> str:
    """候选 ID = 模式 + 展开后控制配置摘要。"""
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode!r}")
    digest = sha256_payload(
        {"schema": CANDIDATE_SCHEMA_VERSION, "mode": mode, "control": control_identity}
    )[:16]
    return f"{mode}-{digest}"


@dataclass(frozen=True)
class CandidateSpec:
    """一个控制参数候选（每模式 48 组，第 0 组为基线）。"""

    schema_version: str
    candidate_id: str
    mode: str
    ordinal: int
    is_baseline: bool
    overrides: dict[str, Any]
    control_identity: dict[str, Any]
    generator_version: str
    follow_enabled: bool | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        """校验 ID 与模式一致性。"""
        if self.schema_version != CANDIDATE_SCHEMA_VERSION:
            raise ValueError(
                f"候选 schema 版本不支持：{self.schema_version!r}"
            )
        if self.mode not in MODES:
            raise ValueError(f"未知模式：{self.mode!r}")
        expected = compute_candidate_id(self.mode, self.control_identity)
        if self.candidate_id != expected:
            raise ValueError(
                f"candidate_id 与 control_identity 不一致："
                f"{self.candidate_id!r} != {expected!r}"
            )
        if self.ordinal < 0:
            raise ValueError("ordinal 不能为负")

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CandidateSpec:
        """从 JSON 字典恢复。"""
        return cls(**dict(payload))

    @property
    def hash(self) -> str:
        """候选文件内容摘要。"""
        return sha256_payload(self.to_dict())


# ---------------------------------------------------------------------------
# 来球 case
# ---------------------------------------------------------------------------


def compute_case_id(
    p0: Sequence[float],
    v0: Sequence[float],
    *,
    generator_version: str,
    noise_protocol: str,
    noise_seed: int | None,
) -> str:
    """case ID = 初始球状态 + 噪声协议/seed + 生成器版本摘要。"""
    payload = {
        "schema": CASE_SCHEMA_VERSION,
        "p0": _float_hex_tuple(p0),
        "v0": _float_hex_tuple(v0),
        "generator_version": generator_version,
        "noise_protocol": noise_protocol,
        "noise_seed": noise_seed,
    }
    return f"case-{sha256_payload(payload)[:16]}"


@dataclass(frozen=True)
class CaseSpec:
    """一个共享来球 case；不同候选和两模式必须消费同一 p0/v0。"""

    schema_version: str
    case_id: str
    phase: str
    seed: int
    p0: tuple[float, float, float]
    v0: tuple[float, float, float]
    p_hit: tuple[float, float, float]
    generator_version: str
    generator: dict[str, Any]
    noise_protocol: str
    noise_seed: int | None

    def __post_init__(self) -> None:
        """校验 case 身份与数值。"""
        if self.schema_version != CASE_SCHEMA_VERSION:
            raise ValueError(f"case schema 版本不支持：{self.schema_version!r}")
        if self.phase not in PHASES:
            raise ValueError(f"未知阶段：{self.phase!r}")
        _as_float_tuple(self.p0, name="p0")
        _as_float_tuple(self.v0, name="v0")
        _as_float_tuple(self.p_hit, name="p_hit")
        expected = compute_case_id(
            self.p0,
            self.v0,
            generator_version=self.generator_version,
            noise_protocol=self.noise_protocol,
            noise_seed=self.noise_seed,
        )
        if self.case_id != expected:
            raise ValueError(
                f"case_id 与 p0/v0 不一致：{self.case_id!r} != {expected!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CaseSpec:
        """从 JSON 字典恢复。"""
        return cls(**dict(payload))

    @property
    def hash(self) -> str:
        """case 文件内容摘要。"""
        return sha256_payload(self.to_dict())


# ---------------------------------------------------------------------------
# 任务
# ---------------------------------------------------------------------------


def compute_task_id(identity: Mapping[str, Any]) -> str:
    """任务 ID = 科学身份载荷的 SHA256（64 位十六进制）。"""
    return sha256_payload(identity)


def build_task_identity(
    *,
    code_identity_hash: str,
    physics_model_hash: str,
    mode: str,
    candidate_id: str,
    case_id: str,
    physics_condition: PhysicalCondition,
    evaluation_protocol_hash: str,
) -> dict[str, Any]:
    """构造 task_id 的科学身份载荷。

    输出路径、worker 数、机器名和启动时间不进入该载荷。
    """
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode!r}")
    return {
        "schema": TASK_SCHEMA_VERSION,
        "code_identity_hash": code_identity_hash,
        "physics_model_hash": physics_model_hash,
        "mode": mode,
        "candidate_id": candidate_id,
        "case_id": case_id,
        "physics_condition": physics_condition.to_dict(),
        "evaluation_protocol_hash": evaluation_protocol_hash,
    }


@dataclass(frozen=True)
class TaskSpec:
    """一个不可变调参任务。

    除身份字段外，保存完整 V12 argv、展开后的 task_overrides、有效配置
    快照、球初态、物理条件和评价协议；T1 不得依赖 CLI 默认值重新推导。
    """

    schema_version: str
    task_id: str
    campaign_id: str
    phase: str
    mode: str
    candidate_id: str
    case_id: str
    physics_condition_id: str
    evaluation_protocol_hash: str
    code_identity_hash: str
    physics_model_hash: str
    identity: dict[str, Any]
    argv: tuple[str, ...]
    task_overrides: dict[str, Any]
    effective_config: dict[str, Any]
    ball_initial_state: dict[str, tuple[float, float, float]]
    physics_condition: dict[str, Any]
    evaluation_protocol: dict[str, Any]
    inputs: dict[str, str]
    output_template: str = "raw/{task_id}/attempt-{attempt:04d}"

    def __post_init__(self) -> None:
        """校验 schema、阶段、模式与 task_id。"""
        if self.schema_version != TASK_SCHEMA_VERSION:
            raise ValueError(f"task schema 版本不支持：{self.schema_version!r}")
        if self.phase not in PHASES:
            raise ValueError(f"未知阶段：{self.phase!r}")
        if self.mode not in MODES:
            raise ValueError(f"未知模式：{self.mode!r}")
        expected = compute_task_id(self.identity)
        if self.task_id != expected:
            raise ValueError(
                f"task_id 与 identity 不一致：{self.task_id!r} != {expected!r}"
            )
        if "{" not in self.output_template:
            raise ValueError("output_template 必须包含 attempt 占位符")

    def attempt_dir(self, campaign_root: Path, attempt: int) -> Path:
        """返回第 ``attempt`` 次尝试的目录。"""
        if attempt <= 0:
            raise ValueError("attempt 必须从 1 开始")
        relative = self.output_template.format(
            task_id=self.task_id, attempt=int(attempt)
        )
        return Path(campaign_root) / relative

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。

        ``dataclasses.asdict`` 会保留 tuple；这里统一转成 list，保证
        “写入 JSONL → 读回 → 再写”得到同一份规范 JSON。
        """
        payload = dataclasses.asdict(self)
        payload["argv"] = list(self.argv)
        payload["ball_initial_state"] = {
            key: list(value) for key, value in self.ball_initial_state.items()
        }
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TaskSpec:
        """从 JSON 字典恢复。"""
        return cls(**dict(payload))


def write_tasks(path: Path, tasks: Sequence[TaskSpec]) -> int:
    """按 JSONL 原子写任务清单，返回任务数。

    每行是规范 JSON；写入前检查 ``task_id`` 唯一，重复任务直接失败，
    不静默去重。
    """
    seen: set[str] = set()
    lines: list[str] = []
    for task in tasks:
        if task.task_id in seen:
            raise ValueError(f"任务清单出现重复 task_id：{task.task_id}")
        seen.add(task.task_id)
        lines.append(canonical_json(task.to_dict()))
    atomic_write_text(path, "\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def read_tasks(path: Path) -> list[TaskSpec]:
    """读取 JSONL 任务清单并校验每行。"""
    path = Path(path)
    tasks: list[TaskSpec] = []
    if not path.is_file():
        return tasks
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} JSON 解析失败：{exc}") from exc
        tasks.append(TaskSpec.from_dict(payload))
    return tasks


def load_task(path: Path, task_id: str) -> TaskSpec:
    """按 ``task_id`` 在 JSONL 清单中查找任务；找不到抛 ``KeyError``。"""
    for task in read_tasks(path):
        if task.task_id == task_id:
            return task
    raise KeyError(f"{path} 中找不到 task_id={task_id!r}")


# ---------------------------------------------------------------------------
# 单次尝试结果
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AttemptResult:
    """一次实际启动的终态或中间结果；不覆盖旧 attempt。"""

    schema_version: str
    task_id: str
    attempt_id: str
    status: str
    failure_reason: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Any] = field(default_factory=dict)
    wall_time_s: float | None = None
    started_utc: str | None = None
    finished_utc: str | None = None
    execution_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """校验状态与 attempt 命名。"""
        if self.schema_version != ATTEMPT_SCHEMA_VERSION:
            raise ValueError(
                f"attempt schema 版本不支持：{self.schema_version!r}"
            )
        if self.status not in ATTEMPT_STATUSES:
            raise ValueError(f"未知尝试状态：{self.status!r}")
        if not self.attempt_id.startswith("attempt-"):
            raise ValueError("attempt_id 必须形如 attempt-0001")
        if self.wall_time_s is not None and self.wall_time_s < 0:
            raise ValueError("wall_time_s 不能为负")

    @property
    def is_terminal(self) -> bool:
        """是否为终态（``ok``/``failed``/``timeout``/``error``）。"""
        return self.status in {"ok", "failed", "timeout", "error"}

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> AttemptResult:
        """从 JSON 字典恢复。"""
        return cls(**dict(payload))

    def save(self, path: Path) -> None:
        """原子写 ``completion.json`` 内容。"""
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> AttemptResult:
        """读取并校验结果文件。"""
        return cls.from_dict(load_json(path))


# ---------------------------------------------------------------------------
# Campaign 配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CampaignConfig:
    """调参 campaign 的冻结配置（YAML 的 Python 形态）。"""

    schema_version: str
    campaign_id: str
    design_hash: str
    code_identity: dict[str, Any]
    scenario_path: str
    robot_profile_path: str
    runtime_path: str
    racket_path: str
    task_config_path: str
    robot_model_path: str
    baseline: dict[str, dict[str, Any]]
    candidate_generator: dict[str, Any]
    case_generator: dict[str, Any]
    phase_seed_ranges: dict[str, tuple[int, int]]
    physical_conditions: tuple[PhysicalCondition, ...]
    evaluation_protocol: EvaluationProtocol
    paths: dict[str, str]
    timeout_s: float
    workers_default: int
    noise_protocol: str
    physics_estimates: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """校验 campaign 配置的自洽性。"""
        if self.schema_version != CAMPAIGN_SCHEMA_VERSION:
            raise ValueError(
                f"campaign schema 版本不支持：{self.schema_version!r}"
            )
        if not self.campaign_id:
            raise ValueError("campaign_id 不能为空")
        if set(self.baseline) != set(MODES):
            raise ValueError(f"baseline 必须且只能包含 {MODES}")
        if set(self.phase_seed_ranges) != set(PHASES):
            raise ValueError(f"phase_seed_ranges 必须且只能包含 {PHASES}")
        for phase, (start, end) in self.phase_seed_ranges.items():
            if start > end:
                raise ValueError(f"{phase} seed 范围 start > end")
            if phase != "P0" and start in range(100):
                raise ValueError(f"{phase} 不得复用历史 0–99 seed")
        if not self.physical_conditions:
            raise ValueError("physical_conditions 不能为空")
        ids = [condition.condition_id for condition in self.physical_conditions]
        if len(ids) != len(set(ids)):
            raise ValueError("physical_conditions 出现重复 condition_id")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s 必须为正")
        if self.workers_default <= 0:
            raise ValueError("workers_default 必须为正")
        for key in (
            "candidates",
            "cases",
            "tasks",
            "raw",
            "decisions",
            "reports",
            "physics",
        ):
            if key not in self.paths:
                raise ValueError(f"paths 缺少 {key!r}")

    def baseline_overrides(self, mode: str) -> dict[str, Any]:
        """返回某模式的基线任务覆盖副本。"""
        if mode not in MODES:
            raise ValueError(f"未知模式：{mode!r}")
        return dict(self.baseline[mode])

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        payload = dataclasses.asdict(self)
        payload["physical_conditions"] = [
            condition.to_dict() for condition in self.physical_conditions
        ]
        payload["evaluation_protocol"] = self.evaluation_protocol.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CampaignConfig:
        """从 JSON/YAML 字典恢复。"""
        data = dict(payload)
        data["physical_conditions"] = tuple(
            PhysicalCondition.from_dict(item)
            for item in data.get("physical_conditions", ())
        )
        data["evaluation_protocol"] = EvaluationProtocol.from_dict(
            data["evaluation_protocol"]
        )
        ranges = data.get("phase_seed_ranges", {})
        data["phase_seed_ranges"] = {
            str(phase): (int(value[0]), int(value[1]))
            for phase, value in ranges.items()
        }
        return cls(**data)


def code_identity_digest(code_identity: Mapping[str, Any]) -> str:
    """计算代码内容摘要；排除只表示工作区位置的 ``repo_root``。

    输出根/工作树路径不应改变科学任务身份；相同提交与相同未跟踪内容
    在不同 worktree 下必须得到相同摘要。
    """
    payload = {
        key: value for key, value in code_identity.items() if key != "repo_root"
    }
    return sha256_payload(payload)


def compute_campaign_id(config: CampaignConfig) -> str:
    """计算可读 campaign 前缀 + 身份摘要（不依赖日期）。"""
    payload = {
        "schema": CAMPAIGN_SCHEMA_VERSION,
        "design_hash": config.design_hash,
        "code_identity_hash": code_identity_digest(config.code_identity),
        "candidate_generator": config.candidate_generator,
        "case_generator": config.case_generator,
        "phase_seed_ranges": config.phase_seed_ranges,
        "physical_conditions": [
            condition.to_dict() for condition in config.physical_conditions
        ],
        "evaluation_protocol_hash": config.evaluation_protocol.hash,
        "baseline": config.baseline,
        "physics_estimates": config.physics_estimates,
    }
    digest = sha256_payload(payload)[:12]
    return f"r1d-t7-{digest}"


def collect_code_identity(repo_root: Path) -> dict[str, Any]:
    """采集当前代码身份：干净提交优先；脏树保存 diff/未跟踪清单摘要。

    该函数只调用 ``git`` 与 ``platform``，不导入 MuJoCo。
    """
    repo_root = Path(repo_root)

    def _git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        return completed.stdout.strip()

    commit = _git("rev-parse", "HEAD") or None
    status = _git("status", "--porcelain")
    tracked_diff = _git("diff", "--binary")
    untracked = _git("ls-files", "--others", "--exclude-standard")
    untracked_files: list[dict[str, Any]] = []
    for relative in sorted(line for line in untracked.splitlines() if line.strip()):
        path = repo_root / relative
        try:
            digest = sha256_file(path)
            size = path.stat().st_size
        except OSError:
            digest = None
            size = None
        untracked_files.append(
            {"path": relative, "sha256": digest, "size": size}
        )
    return {
        "schema": "r1d_tuning_code_identity_v1",
        "repo_root": str(repo_root),
        "git_commit": commit,
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
        "tracked_diff_sha256": sha256_text(tracked_diff),
        "untracked_manifest": untracked_files,
        "python_version": sys.version.split()[0],
        "numpy_version": np.__version__,
        "platform": platform.platform(),
    }


def load_campaign(path: Path) -> CampaignConfig:
    """从 YAML 加载 campaign 配置并补全 campaign/code 身份。

    若 YAML 的 ``campaign_id`` 为 ``"auto"``（推荐）或空，则按冻结设计、
    代码身份、候选/ case 生成器、seed 分区、物理条件与评价协议计算。
    """
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"campaign 配置必须是映射：{path}")
    data = dict(raw)

    repo_root = Path(__file__).resolve().parents[2]
    code_identity = data.get("code_identity")
    if code_identity in (None, "auto"):
        data["code_identity"] = collect_code_identity(repo_root)
    elif not isinstance(code_identity, Mapping):
        raise ValueError("code_identity 必须是映射或 'auto'")

    design_source = data.pop("design_source", None)
    if design_source:
        design_path = repo_root / str(design_source)
        data["design_hash"] = sha256_file(design_path)
    elif not data.get("design_hash"):
        raise ValueError("campaign 配置必须提供 design_source 或 design_hash")

    data.setdefault("campaign_id", "auto")
    if data["campaign_id"] in (None, "", "auto"):
        data["campaign_id"] = "pending"

    config = CampaignConfig.from_dict(data)
    if config.campaign_id == "pending":
        config = replace(config, campaign_id=compute_campaign_id(config))
    return config


def compute_physics_model_hash(
    *,
    file_paths: Mapping[str, Path],
    estimates: Mapping[str, Any],
    schema: str = PHYSICS_SCHEMA_VERSION,
) -> str:
    """按文件哈希 + 物理估计值计算执行/规划模型身份摘要。"""
    files: dict[str, dict[str, Any]] = {}
    for name, path in file_paths.items():
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"物理模型文件不存在：{path}")
        files[str(name)] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "size": path.stat().st_size,
        }
    return sha256_payload(
        {"schema": schema, "files": files, "estimates": dict(estimates)}
    )


# ---------------------------------------------------------------------------
# 轻量 schema 校验
# ---------------------------------------------------------------------------


_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    "candidate": (
        "schema_version",
        "candidate_id",
        "mode",
        "ordinal",
        "is_baseline",
        "overrides",
        "control_identity",
        "generator_version",
    ),
    "case": (
        "schema_version",
        "case_id",
        "phase",
        "seed",
        "p0",
        "v0",
        "p_hit",
        "generator_version",
        "generator",
        "noise_protocol",
        "noise_seed",
    ),
    "task": (
        "schema_version",
        "task_id",
        "campaign_id",
        "phase",
        "mode",
        "candidate_id",
        "case_id",
        "physics_condition_id",
        "evaluation_protocol_hash",
        "code_identity_hash",
        "physics_model_hash",
        "identity",
        "argv",
        "task_overrides",
        "effective_config",
        "ball_initial_state",
        "physics_condition",
        "evaluation_protocol",
        "inputs",
        "output_template",
    ),
    "attempt": (
        "schema_version",
        "task_id",
        "attempt_id",
        "status",
    ),
    "campaign": (
        "schema_version",
        "campaign_id",
        "design_hash",
        "code_identity",
        "baseline",
        "candidate_generator",
        "case_generator",
        "phase_seed_ranges",
        "physical_conditions",
        "evaluation_protocol",
        "paths",
        "timeout_s",
        "workers_default",
        "noise_protocol",
    ),
}


def validate_payload(kind: str, payload: Mapping[str, Any]) -> None:
    """校验某类 JSON 载荷的必填字段；未知 kind 直接报错。"""
    required = _REQUIRED_FIELDS.get(kind)
    if required is None:
        raise ValueError(f"未知载荷类型：{kind!r}")
    missing = [name for name in required if name not in payload]
    if missing:
        raise ValueError(f"{kind} 载荷缺少字段：{missing}")
