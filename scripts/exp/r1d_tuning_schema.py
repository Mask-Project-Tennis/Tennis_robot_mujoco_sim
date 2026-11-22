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

from src.sim.episode.evaluation_protocol import EvaluationProtocol

# ---------------------------------------------------------------------------
# Schema 版本
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "r1d_tuning_v1"
CAMPAIGN_SCHEMA_VERSION = "r1d_tuning_campaign_v1"
CANDIDATE_SCHEMA_VERSION = "r1d_tuning_candidate_v1"
CASE_SCHEMA_VERSION = "r1d_tuning_case_v1"
TASK_SCHEMA_VERSION = "r1d_tuning_task_v1"
#: 任务载荷身份 v2：task_id 绑定科学载荷与 phase/campaign_id；v1 仅作历史只读。
TASK_SCHEMA_VERSION_V2 = "r1d_tuning_task_v2"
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
# P4 锁参
# ---------------------------------------------------------------------------


def normalize_p4_selection(payload: Mapping[str, Any]) -> dict[str, str | None]:
    """把 P4 锁参记录规范化为 ``{已知 mode: 单个候选或 None}``。

    该函数是**唯一的形状解析实现**：启动门禁（``r1d_tuning_gates``）与
    结果提取器（``extract_r1d_tuning_results``）共用它，保证两侧对同一份
    ``P4_lock.json`` 得到一致的候选集合，避免把列表 ``str()`` 化成
    ``"['cand']"`` 之类的伪候选 ID。它只处理形状，不读文件、不看 P3 决策
    或任务清单；候选授权/子集校验仍由调用方负责。

    接受两种顶层形状：

    - 直接 mode 映射：``{"torque": "torque-xxx", "position": null}``；
    - 含 ``selected`` 的包裹对象：``{"selected": {...}}``（其余键忽略）。

    值规范化规则：

    - ``None`` 或空列表 → ``None``（该模式未锁参）；
    - 字符串 → 原样保留（包括空字符串，其后仍由候选合法性检查拒绝）；
    - 单元素列表且元素为字符串 → 该字符串；
    - 多项列表、非字符串元素、bool/数字等不支持类型 → ``ValueError``。

    缺失的 mode 不补 ``None``：调用方沿用旧语义用 ``dict.get(mode)`` 读取，
    未出现的 mode 视为未选择；本函数不凭空补候选。

    Args:
        payload: 已从 JSON 读出的锁参顶层对象。

    Returns:
        新字典，键为字符串 mode，值为单个候选 ID 或 ``None``。

    Raises:
        ValueError: 顶层/``selected`` 不是映射、含未知 mode，或模式值类型
            不受支持。
    """
    if not isinstance(payload, Mapping):
        # PT-R3-05 契约：形状错误统一抛 ValueError，门禁/提取器两侧共用同一异常类型。
        raise ValueError(  # noqa: TRY004
            f"P4 锁参顶层必须是对象，实际 {type(payload).__name__}"
        )
    raw_selected = payload.get("selected", payload)
    if not isinstance(raw_selected, Mapping):
        raise ValueError(  # noqa: TRY004
            "P4 锁参缺少 selected 映射，实际 "
            f"{type(raw_selected).__name__}"
        )
    normalized: dict[str, str | None] = {}
    for mode, value in raw_selected.items():
        mode_name = str(mode)
        if mode_name not in MODES:
            raise ValueError(f"P4 锁参含未知 mode：{mode_name!r}")
        candidate: str | None
        if value is None:
            candidate = None
        elif isinstance(value, str):
            candidate = value
        elif isinstance(value, list):
            if not value:
                candidate = None
            elif len(value) == 1 and isinstance(value[0], str):
                candidate = value[0]
            else:
                raise ValueError(
                    f"P4 锁参 {mode_name!r} 的 selected 列表必须为 0/1 项："
                    f"{value!r}"
                )
        else:
            raise ValueError(
                f"P4 锁参 {mode_name!r} 的值类型不支持：{value!r}"
            )
        normalized[mode_name] = candidate
    return normalized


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


#: 任务科学载荷的固定字段集合（顺序仅用于错误消息与代码可读性）。
#:
#: 输出路径、worker 数、机器名、启动时间、attempt 目录等**执行环境**字段
#: 一律不在此集合内，从结构上禁止它们进入 ``task_payload_digest``。
TASK_PAYLOAD_FIELDS: tuple[str, ...] = (
    "mode",
    "effective_config",
    "task_overrides",
    "ball_initial_state",
    "physics_condition",
    "evaluation_protocol",
)


def task_payload_digest(payload: Mapping[str, Any]) -> str:
    """计算任务科学载荷的 SHA256 摘要（64 位小写十六进制）。

    固定只摘要 :data:`TASK_PAYLOAD_FIELDS` 中的六个科学字段；调用方传入
    多余字段（例如 ``argv``、``output_template``、``workers``）会被拒绝，
    以免输出路径、机器名或时间等执行环境信息污染任务身份。字段值经
    ``canonical_json`` 规范化（排序键、紧凑分隔、拒绝 NaN/Inf）后再哈希，
    因此同一科学载荷无论从内存还是从 JSONL 读回，摘要一致。

    Args:
        payload: 科学载荷映射，必须且只能包含六个固定字段。

    Returns:
        64 位小写十六进制 SHA256 摘要。

    Raises:
        ValueError: 缺少或多出固定字段，或字段值含 NaN/Inf 等不可规范化的值。
    """
    if not isinstance(payload, Mapping):
        raise TypeError(f"任务科学载荷必须是映射：{type(payload).__name__}")
    keys = set(payload.keys())
    expected = set(TASK_PAYLOAD_FIELDS)
    missing = sorted(expected - keys)
    if missing:
        raise ValueError(f"任务科学载荷缺少字段：{missing}")
    unexpected = sorted(keys - expected)
    if unexpected:
        raise ValueError(
            "任务科学载荷包含非科学字段（输出路径/worker/机器/时间等不得"
            f"进入摘要）：{unexpected}"
        )
    return sha256_payload(
        {field_name: payload[field_name] for field_name in TASK_PAYLOAD_FIELDS}
    )


def build_task_identity(
    *,
    code_identity_hash: str,
    physics_model_hash: str,
    mode: str,
    candidate_id: str,
    case_id: str,
    physics_condition: PhysicalCondition,
    evaluation_protocol_hash: str,
    phase: str | None = None,
    campaign_id: str | None = None,
    payload_sha256: str | None = None,
) -> dict[str, Any]:
    """构造 task_id 的科学身份载荷。

    默认（``phase``/``campaign_id``/``payload_sha256`` 全为 ``None``）返回
    v1 身份，逐字保持旧行为，供历史任务只读解析。三者同时给出时返回 v2
    身份：在 v1 字段基础上追加 ``phase``、``campaign_id`` 与科学载荷摘要
    ``payload_sha256``，使 task_id 同时绑定阶段、campaign 和科学载荷。
    只提供其中一部分视为调用错误，避免产生“半 v2”身份。

    输出路径、worker 数、机器名和启动时间不进入该载荷。
    """
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode!r}")
    provided = (phase is not None, campaign_id is not None, payload_sha256 is not None)
    if not any(provided):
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
    if not all(provided):
        raise ValueError(
            "v2 task identity 必须同时提供 phase、campaign_id、payload_sha256"
        )
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    if not isinstance(campaign_id, str) or not campaign_id:
        raise ValueError(f"campaign_id 必须为非空字符串：{campaign_id!r}")
    if (
        not isinstance(payload_sha256, str)
        or len(payload_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in payload_sha256)
    ):
        raise ValueError(
            f"payload_sha256 必须为 64 位小写十六进制字符串：{payload_sha256!r}"
        )
    return {
        "schema": TASK_SCHEMA_VERSION_V2,
        "code_identity_hash": code_identity_hash,
        "physics_model_hash": physics_model_hash,
        "mode": mode,
        "candidate_id": candidate_id,
        "case_id": case_id,
        "physics_condition": physics_condition.to_dict(),
        "evaluation_protocol_hash": evaluation_protocol_hash,
        "phase": phase,
        "campaign_id": campaign_id,
        "payload_sha256": payload_sha256,
    }


#: v2 task identity 的规范键集合；identity 不得含未绑定顶层字段，也不得缺键。
TASK_IDENTITY_V2_FIELDS: frozenset[str] = frozenset(
    {
        "schema",
        "code_identity_hash",
        "physics_model_hash",
        "mode",
        "candidate_id",
        "case_id",
        "physics_condition",
        "evaluation_protocol_hash",
        "phase",
        "campaign_id",
        "payload_sha256",
    }
)


@dataclass(frozen=True)
class TaskSpec:
    """一个不可变调参任务。

    除身份字段外，保存完整 V12 argv、展开后的 task_overrides、有效配置
    快照、球初态、物理条件和评价协议；T1 不得依赖 CLI 默认值重新推导。

    v1 任务只作历史只读解析（``is_executable`` 为 ``False``，不可执行）；
    v2 任务在构造/读回时重新计算科学载荷摘要，校验 task_id 与科学载荷、
    phase、campaign_id 以及顶层字段全部一致。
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
    task_payload_sha256: str | None = None

    def __post_init__(self) -> None:
        """校验 schema、阶段、模式与 task_id；v2 额外校验科学载荷绑定。"""
        if self.schema_version not in (
            TASK_SCHEMA_VERSION,
            TASK_SCHEMA_VERSION_V2,
        ):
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
        if self.schema_version == TASK_SCHEMA_VERSION_V2:
            self._validate_v2()

    def science_payload(self) -> dict[str, Any]:
        """返回进入 ``task_payload_sha256`` 的固定科学载荷。

        Returns:
            仅含 :data:`TASK_PAYLOAD_FIELDS` 六个字段的普通 dict；输出路径、
            argv、worker、机器名和时间一律不在其中。
        """
        return {
            "mode": self.mode,
            "effective_config": self.effective_config,
            "task_overrides": self.task_overrides,
            "ball_initial_state": self.ball_initial_state,
            "physics_condition": self.physics_condition,
            "evaluation_protocol": self.evaluation_protocol,
        }

    def _validate_v2(self) -> None:
        """校验 v2 任务：identity 结构、顶层一致性、载荷与协议摘要。

        Raises:
            ValueError: 任一身份字段、载荷摘要或协议摘要不一致；错误消息
                包含冲突字段与实际值，便于审计定位。
        """
        identity = self.identity
        if not isinstance(identity, Mapping):
            # 合同 A 要求 v2 任一身份不符统一抛 ValueError（便于读取端审计）。
            raise ValueError(  # noqa: TRY004
                f"v2 task identity 必须是映射：{type(identity).__name__}"
            )
        if identity.get("schema") != TASK_SCHEMA_VERSION_V2:
            raise ValueError(
                "v2 task 的 identity schema 必须为 "
                f"{TASK_SCHEMA_VERSION_V2!r}：{identity.get('schema')!r}"
            )
        identity_keys = set(identity.keys())
        expected_keys = set(TASK_IDENTITY_V2_FIELDS)
        if identity_keys != expected_keys:
            missing = sorted(expected_keys - identity_keys)
            unexpected = sorted(identity_keys - expected_keys)
            raise ValueError(
                "v2 task identity 字段与规范不一致："
                f"缺少 {missing}，多出 {unexpected}"
            )

        # 顶层字段必须与 identity 对应字段逐项一致；只改嵌套 identity 会被这里拒绝。
        for field_name in (
            "campaign_id",
            "phase",
            "mode",
            "candidate_id",
            "case_id",
            "code_identity_hash",
            "physics_model_hash",
            "evaluation_protocol_hash",
        ):
            top_value = getattr(self, field_name)
            nested_value = identity[field_name]
            if top_value != nested_value:
                raise ValueError(
                    f"v2 task 顶层 {field_name} 与 identity 不一致："
                    f"{top_value!r} != {nested_value!r}"
                )

        # 物理条件必须与 identity 中的嵌套快照完全一致，并绑定顶层 condition_id。
        try:
            task_condition = PhysicalCondition.from_dict(self.physics_condition)
            identity_condition = PhysicalCondition.from_dict(
                identity["physics_condition"]
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"v2 task physics_condition 无法解析：{exc}"
            ) from exc
        if identity_condition.to_dict() != task_condition.to_dict():
            raise ValueError(
                "v2 task identity physics_condition 与顶层 physics_condition 不一致"
            )
        if self.physics_condition_id != task_condition.condition_id:
            raise ValueError(
                "v2 task physics_condition_id 与 physics_condition 不一致："
                f"{self.physics_condition_id!r} != {task_condition.condition_id!r}"
            )

        # 评价协议摘要必须与协议实际内容一致（不得只信顶层字符串）。
        try:
            protocol = EvaluationProtocol.from_dict(self.evaluation_protocol)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"v2 task evaluation_protocol 无法解析：{exc}") from exc
        if self.evaluation_protocol_hash != protocol.hash:
            raise ValueError(
                "v2 task evaluation_protocol_hash 与 evaluation_protocol 实际"
                f"摘要不一致：{self.evaluation_protocol_hash!r} != {protocol.hash!r}"
            )

        # task_id 必须绑定科学载荷：从顶层科学字段重算摘要，不能只信嵌套 identity。
        if self.task_payload_sha256 is None:
            raise ValueError(
                "v2 task 缺少 task_payload_sha256，无法校验科学载荷绑定；"
                "请使用 v2 生成流程重新物化"
            )
        try:
            actual_payload_sha256 = task_payload_digest(self.science_payload())
        except ValueError as exc:
            raise ValueError(
                f"v2 task 科学载荷无法摘要：{exc}"
            ) from exc
        if identity["payload_sha256"] != self.task_payload_sha256:
            raise ValueError(
                "v2 task identity payload_sha256 与顶层 task_payload_sha256 "
                f"不一致：{identity['payload_sha256']!r} != "
                f"{self.task_payload_sha256!r}"
            )
        if self.task_payload_sha256 != actual_payload_sha256:
            raise ValueError(
                "v2 task task_payload_sha256 与科学载荷摘要不一致："
                f"{self.task_payload_sha256!r} != {actual_payload_sha256!r}"
            )

    @property
    def is_executable(self) -> bool:
        """是否可被 runner/worker 执行（仅 v2 任务可执行）。"""
        return (
            self.schema_version == TASK_SCHEMA_VERSION_V2
            and self.task_payload_sha256 is not None
        )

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


def assert_task_executable(task: TaskSpec) -> None:
    """断言任务可执行；v1 旧任务一律拒绝，要求重新物化为 v2。

    runner 与 worker 在执行前必须调用本函数；本函数不自动改写旧文件，
    只给出可审计的拒绝原因。S1 提供 API，worker 执行层接入由 S4 完成。

    Args:
        task: 待执行任务。

    Raises:
        ValueError: 任务为 v1 旧 schema 或缺少科学载荷摘要（不可执行）。
    """
    if task.is_executable:
        return
    raise ValueError(
        "任务不可执行："
        f"task_id={task.task_id!r} schema={task.schema_version!r}；"
        "v1 旧任务只有身份摘要、未绑定科学载荷，请重新物化为 "
        f"{TASK_SCHEMA_VERSION_V2} 任务（不自动改写旧文件）"
    )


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
        "task_payload_sha256",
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
