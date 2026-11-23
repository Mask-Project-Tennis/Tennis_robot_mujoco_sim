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

from src.sim.episode.evaluation_protocol import (
    EvaluationProtocol,
    parse_protocol_strict,
)

# ---------------------------------------------------------------------------
# Schema 版本
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "r1d_tuning_v1"
CAMPAIGN_SCHEMA_VERSION = "r1d_tuning_campaign_v1"
#: 评分合同版本白名单（与 ``assessment.scoring`` 的常量逐字一致）。
#:
#: 脚本层不 import 评估实现（避免把 numpy/MuJoCo 评价依赖带进 schema 模块），
#: 因此在本模块冻结同一组字面量；不一致会由测试与 evidence 校验暴露。
EVALUATION_CONTRACT_VERSION_LEGACY = "legacy_v1"
EVALUATION_CONTRACT_VERSION_SAFETY_V2 = "r1d_execution_safety_v2"
EVALUATION_CONTRACT_VERSION_V3 = "r1d_protocol_scoring_v3"
EVALUATION_CONTRACT_VERSIONS: tuple[str, ...] = (
    EVALUATION_CONTRACT_VERSION_LEGACY,
    EVALUATION_CONTRACT_VERSION_SAFETY_V2,
    EVALUATION_CONTRACT_VERSION_V3,
)
#: 当前评分合同版本（默认新评分 = v3）。
#:
#: 新任务的自动 campaign id 把该版本计入摘要：代码/评分语义变化后旧自动
#: campaign id 不再被重新计算命中，旧缓存不会被当作新语义结果复用。
SCORING_CONTRACT_VERSION = EVALUATION_CONTRACT_VERSION_V3
CANDIDATE_SCHEMA_VERSION = "r1d_tuning_candidate_v1"
CASE_SCHEMA_VERSION = "r1d_tuning_case_v1"
TASK_SCHEMA_VERSION = "r1d_tuning_task_v1"
#: 任务载荷身份 v2：task_id 绑定科学载荷与 phase/campaign_id；v1 仅作历史只读。
TASK_SCHEMA_VERSION_V2 = "r1d_tuning_task_v2"
#: 任务载荷身份 v3：在 v2 六字段科学载荷上追加评分合同版本与执行侧有效物理
#: 身份摘要；v2 任务保持六字段（旧 task id 逐字节不变），v3 任务记录新语义。
TASK_SCHEMA_VERSION_V3 = "r1d_tuning_task_v3"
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

#: v3 任务科学载荷字段：v2 六字段后按固定顺序追加两个新科学字段。
#:
#: * ``evaluation_contract_version``：本任务执行/评分生效的评分合同版本；
#: * ``effective_physics_hash``：本任务执行侧**有效物理身份**摘要。物化时按
#:   ``(mode, candidate 生效配置, physics_condition)`` 用与 worker 相同的
#:   权威构建路径真实派生（``build_v12_robot`` → ``apply_physics_override``
#:   → 快照 ``effective_physics_identity``），因此同一 campaign 内不同模式/
#:   物理条件可得到不同任务身份；旧的 campaign 级物理文件摘要（见
#:   ``_campaign_effective_physics_hash``）只用于 campaign 身份/固定输入清单，
#:   不得再复制给全部任务。
TASK_PAYLOAD_FIELDS_V3: tuple[str, ...] = TASK_PAYLOAD_FIELDS + (
    "evaluation_contract_version",
    "effective_physics_hash",
)

#: v3 相对 v2 追加的字段（固定顺序，写入/读回共用）。
TASK_PAYLOAD_V3_EXTRA_FIELDS: tuple[str, ...] = (
    "evaluation_contract_version",
    "effective_physics_hash",
)

#: 允许的科学载荷字段元组集合；其它组合一律拒绝，避免 v2/v3 混写。
_SUPPORTED_PAYLOAD_FIELD_SETS: frozenset[tuple[str, ...]] = frozenset(
    {TASK_PAYLOAD_FIELDS, TASK_PAYLOAD_FIELDS_V3}
)


def _require_sha256_hex(name: str, value: Any) -> str:
    """校验 64 位小写十六进制摘要字符串并原样返回。

    Args:
        name: 字段名（用于错误消息）。
        value: 实际取值。

    Returns:
        校验通过的摘要字符串。

    Raises:
        ValueError: 不是 64 位小写十六进制字符串。
    """
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(ch not in "0123456789abcdef" for ch in value)
    ):
        raise ValueError(f"{name} 必须为 64 位小写十六进制字符串：{value!r}")
    return value


def _require_evaluation_contract_version(value: Any) -> str:
    """校验评分合同版本属于冻结白名单并原样返回。

    Args:
        value: 实际取值。

    Returns:
        白名单内的版本字符串。

    Raises:
        ValueError: 不是白名单内的字符串。
    """
    if not isinstance(value, str) or value not in EVALUATION_CONTRACT_VERSIONS:
        raise ValueError(
            f"不支持的评分合同版本：{value!r}；"
            f"可用版本：{list(EVALUATION_CONTRACT_VERSIONS)}"
        )
    return value


def build_task_payload(
    *,
    mode: str,
    effective_config: Mapping[str, Any],
    task_overrides: Mapping[str, Any],
    ball_initial_state: Mapping[str, Any],
    physics_condition: Mapping[str, Any],
    evaluation_protocol: Mapping[str, Any],
    schema_version: str = TASK_SCHEMA_VERSION_V3,
    evaluation_contract_version: str | None = None,
    effective_physics_hash: str | None = None,
) -> dict[str, Any]:
    """按任务 schema 版本构造固定顺序的任务科学载荷字典。

    v2 保持六字段（旧 task id 逐字节不变）；v3 在六字段后追加评分合同版本与
    执行侧有效物理身份摘要。调用方必须显式提供 v3 两个新字段。

    Args:
        mode: 任务模式（``torque``/``position``）。
        effective_config: 展开后的有效配置快照。
        task_overrides: 任务覆盖。
        ball_initial_state: 球初态。
        physics_condition: 物理条件快照。
        evaluation_protocol: 评价协议字典。
        schema_version: 任务 schema 版本（v2 或 v3）。
        evaluation_contract_version: v3 必填的评分合同版本。
        effective_physics_hash: v3 必填的执行侧有效物理身份摘要。

    Returns:
        键顺序固定的科学载荷字典（v2 六键或 v3 八键）。

    Raises:
        ValueError: 模式未知、schema 版本不支持、v2 携带 v3 字段，或 v3 缺少/
            非法字段。
    """
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode!r}")
    payload: dict[str, Any] = {
        "mode": mode,
        "effective_config": dict(effective_config),
        "task_overrides": dict(task_overrides),
        "ball_initial_state": dict(ball_initial_state),
        "physics_condition": dict(physics_condition),
        "evaluation_protocol": dict(evaluation_protocol),
    }
    if schema_version == TASK_SCHEMA_VERSION_V2:
        if evaluation_contract_version is not None or effective_physics_hash is not None:
            raise ValueError(
                "v2 任务科学载荷不得包含 v3 专用字段"
                "（evaluation_contract_version/effective_physics_hash）"
            )
        return payload
    if schema_version != TASK_SCHEMA_VERSION_V3:
        raise ValueError(f"task schema 版本不支持：{schema_version!r}")
    payload["evaluation_contract_version"] = _require_evaluation_contract_version(
        evaluation_contract_version
    )
    payload["effective_physics_hash"] = _require_sha256_hex(
        "effective_physics_hash", effective_physics_hash
    )
    return payload


def task_payload_digest(
    payload: Mapping[str, Any], *, payload_fields: Sequence[str] | None = None
) -> str:
    """计算任务科学载荷的 SHA256 摘要（64 位小写十六进制）。

    默认按载荷内容推断字段集合：含 v3 字段时摘要
    :data:`TASK_PAYLOAD_FIELDS_V3` 八字段，否则摘要
    :data:`TASK_PAYLOAD_FIELDS` 六字段。也可用 ``payload_fields`` 显式指定，
    仅接受这两个冻结集合之一。字段值经 ``canonical_json`` 规范化（排序键、
    紧凑分隔、拒绝 NaN/Inf）后再哈希，因此同一科学载荷无论从内存还是从
    JSONL 读回，摘要一致。

    Args:
        payload: 科学载荷映射，必须且只能包含所选字段集合中的字段。
        payload_fields: 可选的冻结字段元组（v2 六字段或 v3 八字段）。

    Returns:
        64 位小写十六进制 SHA256 摘要。

    Raises:
        TypeError: ``payload`` 不是映射。
        ValueError: 字段集合不受支持、缺少或多出字段，或含 NaN/Inf。
    """
    if not isinstance(payload, Mapping):
        raise TypeError(f"任务科学载荷必须是映射：{type(payload).__name__}")
    fields = _resolve_payload_fields(payload, payload_fields=payload_fields)
    keys = set(payload.keys())
    expected = set(fields)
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
        {field_name: payload[field_name] for field_name in fields}
    )


def _resolve_payload_fields(
    payload: Mapping[str, Any], *, payload_fields: Sequence[str] | None
) -> tuple[str, ...]:
    """确定科学载荷的冻结字段集合（v2 六字段或 v3 八字段）。

    Args:
        payload: 科学载荷映射。
        payload_fields: 调用方显式指定的字段元组；``None`` 时按载荷键推断。

    Returns:
        冻结字段元组。

    Raises:
        ValueError: 显式字段集合不受支持，或推断结果不唯一。
    """
    if payload_fields is not None:
        fields = tuple(payload_fields)
        if fields not in _SUPPORTED_PAYLOAD_FIELD_SETS:
            raise ValueError(f"不支持的任务科学载荷字段集合：{list(fields)}")
        return fields
    keys = set(payload)
    present = [field for field in TASK_PAYLOAD_V3_EXTRA_FIELDS if field in keys]
    if not present:
        return TASK_PAYLOAD_FIELDS
    if len(present) == len(TASK_PAYLOAD_V3_EXTRA_FIELDS):
        return TASK_PAYLOAD_FIELDS_V3
    missing = [field for field in TASK_PAYLOAD_V3_EXTRA_FIELDS if field not in keys]
    raise ValueError(
        "v3 任务科学载荷必须同时包含 evaluation_contract_version 与 "
        f"effective_physics_hash；缺少：{missing}"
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
    evaluation_contract_version: str | None = None,
    effective_physics_hash: str | None = None,
) -> dict[str, Any]:
    """构造 task_id 的科学身份载荷。

    默认（``phase``/``campaign_id``/``payload_sha256`` 全为 ``None``）返回
    v1 身份，逐字保持旧行为，供历史任务只读解析。三者同时给出时返回 v2
    身份：在 v1 字段基础上追加 ``phase``、``campaign_id`` 与科学载荷摘要
    ``payload_sha256``。

    额外同时提供 ``evaluation_contract_version`` 与
    ``effective_physics_hash`` 时返回 v3 身份：在 v2 字段基础上再追加这两个
    新字段，``schema`` 改为 :data:`TASK_SCHEMA_VERSION_V3`。只提供其中一部分
    视为调用错误，避免产生“半 v2/半 v3”身份。

    输出路径、worker 数、机器名和启动时间不进入该载荷。
    """
    if mode not in MODES:
        raise ValueError(f"未知模式：{mode!r}")
    provided = (phase is not None, campaign_id is not None, payload_sha256 is not None)
    v3_provided = (
        evaluation_contract_version is not None,
        effective_physics_hash is not None,
    )
    if not any(provided):
        if any(v3_provided):
            raise ValueError(
                "v3 task identity 必须同时提供 phase、campaign_id、payload_sha256"
            )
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
    if any(v3_provided) and not all(v3_provided):
        raise ValueError(
            "v3 task identity 必须同时提供 evaluation_contract_version 与 "
            "effective_physics_hash"
        )
    if phase not in PHASES:
        raise ValueError(f"未知阶段：{phase!r}")
    if not isinstance(campaign_id, str) or not campaign_id:
        raise ValueError(f"campaign_id 必须为非空字符串：{campaign_id!r}")
    payload_sha256 = _require_sha256_hex("payload_sha256", payload_sha256)
    identity: dict[str, Any] = {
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
    if all(v3_provided):
        identity["schema"] = TASK_SCHEMA_VERSION_V3
        identity["evaluation_contract_version"] = (
            _require_evaluation_contract_version(evaluation_contract_version)
        )
        identity["effective_physics_hash"] = _require_sha256_hex(
            "effective_physics_hash", effective_physics_hash
        )
    return identity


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

#: v3 task identity 的规范键集合：v2 全集 + 评分合同版本 + 有效物理身份摘要。
TASK_IDENTITY_V3_FIELDS: frozenset[str] = frozenset(
    TASK_IDENTITY_V2_FIELDS | set(TASK_PAYLOAD_V3_EXTRA_FIELDS)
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
    evaluation_contract_version: str | None = None
    effective_physics_hash: str | None = None

    def __post_init__(self) -> None:
        """校验 schema、阶段、模式与 task_id；v2/v3 额外校验科学载荷绑定。"""
        if self.schema_version not in (
            TASK_SCHEMA_VERSION,
            TASK_SCHEMA_VERSION_V2,
            TASK_SCHEMA_VERSION_V3,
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
        elif self.schema_version == TASK_SCHEMA_VERSION_V3:
            self._validate_v3()

    def science_payload(self) -> dict[str, Any]:
        """返回进入 ``task_payload_sha256`` 的固定科学载荷。

        v2 任务返回 :data:`TASK_PAYLOAD_FIELDS` 六字段；v3 任务在六字段后
        追加 ``evaluation_contract_version`` 与 ``effective_physics_hash``。

        Returns:
            科学载荷普通 dict；输出路径、argv、worker、机器名和时间一律不在其中。
        """
        payload: dict[str, Any] = {
            "mode": self.mode,
            "effective_config": self.effective_config,
            "task_overrides": self.task_overrides,
            "ball_initial_state": self.ball_initial_state,
            "physics_condition": self.physics_condition,
            "evaluation_protocol": self.evaluation_protocol,
        }
        if self.schema_version == TASK_SCHEMA_VERSION_V3:
            payload["evaluation_contract_version"] = self.evaluation_contract_version
            payload["effective_physics_hash"] = self.effective_physics_hash
        return payload

    def _validate_v2(self) -> None:
        """校验 v2 任务：不得携带 v3 专用字段，其余走 v2 身份绑定校验。

        Raises:
            ValueError: 带 v3 专用字段，或身份/载荷/协议任一不一致。
        """
        if (
            self.evaluation_contract_version is not None
            or self.effective_physics_hash is not None
        ):
            raise ValueError(
                "v2 task 不得携带 v3 专用身份字段"
                "（evaluation_contract_version/effective_physics_hash）"
            )
        self._validate_identity_binding(require_v3=False)

    def _validate_v3(self) -> None:
        """校验 v3 任务：v2 身份绑定 + 评分合同版本 + 有效物理身份摘要。

        Raises:
            ValueError: 新字段缺失/非法，或身份/载荷/协议任一不一致。
        """
        self._validate_identity_binding(require_v3=True)

    def _validate_identity_binding(self, *, require_v3: bool) -> None:
        """校验任务身份绑定（v2 与 v3 共用；v3 追加两个新字段校验）。

        Args:
            require_v3: ``True`` 时按 v3 规则校验（schema、identity 键集、
                载荷八字段摘要与两个新字段）；``False`` 时保持 v2 原有规则。

        Raises:
            ValueError: 任一身份字段、载荷摘要或协议摘要不一致；错误消息
                包含冲突字段与实际值，便于审计定位。
        """
        label = "v3" if require_v3 else "v2"
        expected_schema = (
            TASK_SCHEMA_VERSION_V3 if require_v3 else TASK_SCHEMA_VERSION_V2
        )
        identity_fields = (
            TASK_IDENTITY_V3_FIELDS if require_v3 else TASK_IDENTITY_V2_FIELDS
        )
        payload_fields = (
            TASK_PAYLOAD_FIELDS_V3 if require_v3 else TASK_PAYLOAD_FIELDS
        )
        identity = self.identity
        if not isinstance(identity, Mapping):
            # 合同 A 要求任一身份不符统一抛 ValueError（便于读取端审计）。
            raise ValueError(  # noqa: TRY004
                f"{label} task identity 必须是映射：{type(identity).__name__}"
            )
        if identity.get("schema") != expected_schema:
            raise ValueError(
                f"{label} task 的 identity schema 必须为 "
                f"{expected_schema!r}：{identity.get('schema')!r}"
            )
        identity_keys = set(identity.keys())
        expected_keys = set(identity_fields)
        if identity_keys != expected_keys:
            missing = sorted(expected_keys - identity_keys)
            unexpected = sorted(identity_keys - expected_keys)
            raise ValueError(
                f"{label} task identity 字段与规范不一致："
                f"缺少 {missing}，多出 {unexpected}"
            )

        # 顶层字段必须与 identity 对应字段逐项一致；只改嵌套 identity 会被这里拒绝。
        top_level_fields = [
            "campaign_id",
            "phase",
            "mode",
            "candidate_id",
            "case_id",
            "code_identity_hash",
            "physics_model_hash",
            "evaluation_protocol_hash",
        ]
        if require_v3:
            top_level_fields.extend(TASK_PAYLOAD_V3_EXTRA_FIELDS)
        for field_name in top_level_fields:
            top_value = getattr(self, field_name)
            nested_value = identity[field_name]
            if top_value != nested_value:
                raise ValueError(
                    f"{label} task 顶层 {field_name} 与 identity 不一致："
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
                f"{label} task physics_condition 无法解析：{exc}"
            ) from exc
        if identity_condition.to_dict() != task_condition.to_dict():
            raise ValueError(
                f"{label} task identity physics_condition 与顶层 physics_condition 不一致"
            )
        if self.physics_condition_id != task_condition.condition_id:
            raise ValueError(
                f"{label} task physics_condition_id 与 physics_condition 不一致："
                f"{self.physics_condition_id!r} != {task_condition.condition_id!r}"
            )

        # 评价协议摘要必须与协议实际内容一致（不得只信顶层字符串）。
        # v3 新任务读回走严格解析（未知键直接拒绝）；v2 保持历史宽松解析。
        try:
            if require_v3:
                protocol = parse_protocol_strict(self.evaluation_protocol)
            else:
                protocol = EvaluationProtocol.from_dict(self.evaluation_protocol)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{label} task evaluation_protocol 无法解析：{exc}"
            ) from exc
        if self.evaluation_protocol_hash != protocol.hash:
            raise ValueError(
                f"{label} task evaluation_protocol_hash 与 evaluation_protocol 实际"
                f"摘要不一致：{self.evaluation_protocol_hash!r} != {protocol.hash!r}"
            )

        if require_v3:
            # 新字段必须以顶层值为准，且格式合法（身份摘要已在 identity 中核对）。
            _require_evaluation_contract_version(self.evaluation_contract_version)
            _require_sha256_hex(
                "effective_physics_hash", self.effective_physics_hash
            )

        # task_id 必须绑定科学载荷：从顶层科学字段重算摘要，不能只信嵌套 identity。
        if self.task_payload_sha256 is None:
            raise ValueError(
                f"{label} task 缺少 task_payload_sha256，无法校验科学载荷绑定；"
                f"请使用 {label} 生成流程重新物化"
            )
        try:
            actual_payload_sha256 = task_payload_digest(
                self.science_payload(), payload_fields=payload_fields
            )
        except ValueError as exc:
            raise ValueError(
                f"{label} task 科学载荷无法摘要：{exc}"
            ) from exc
        if identity["payload_sha256"] != self.task_payload_sha256:
            raise ValueError(
                f"{label} task identity payload_sha256 与顶层 task_payload_sha256 "
                f"不一致：{identity['payload_sha256']!r} != "
                f"{self.task_payload_sha256!r}"
            )
        if self.task_payload_sha256 != actual_payload_sha256:
            raise ValueError(
                f"{label} task task_payload_sha256 与科学载荷摘要不一致："
                f"{self.task_payload_sha256!r} != {actual_payload_sha256!r}"
            )

    @property
    def is_executable(self) -> bool:
        """是否可被 runner/worker 执行（v2/v3 且载荷摘要存在）。"""
        return (
            self.schema_version in (TASK_SCHEMA_VERSION_V2, TASK_SCHEMA_VERSION_V3)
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
        if self.schema_version != TASK_SCHEMA_VERSION_V3:
            # v2/v1 任务保持旧 JSON 键集合（不写两个 None 新字段），避免旧任务
            # 文件字节漂移；v3 任务才输出这两个身份字段。
            payload.pop("evaluation_contract_version", None)
            payload.pop("effective_physics_hash", None)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TaskSpec:
        """从 JSON 字典恢复。"""
        return cls(**dict(payload))


def assert_task_executable(task: TaskSpec) -> None:
    """断言任务可执行；v1 旧任务一律拒绝，要求重新物化为 v2/v3。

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
        f"{TASK_SCHEMA_VERSION_V2} 或 {TASK_SCHEMA_VERSION_V3} 任务"
        "（不自动改写旧文件）"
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
    #: campaign 的任务 schema 版本：v3（新默认）或 v2（仅旧 YAML 缺键读入时）。
    task_schema_version: str = TASK_SCHEMA_VERSION_V3
    #: v3 campaign 的执行侧有效物理身份摘要（物理文件哈希 + estimates）。
    effective_physics_hash: str | None = None

    def __post_init__(self) -> None:
        """校验 campaign 配置的自洽性。"""
        if self.schema_version != CAMPAIGN_SCHEMA_VERSION:
            raise ValueError(
                f"campaign schema 版本不支持：{self.schema_version!r}"
            )
        if self.task_schema_version not in (
            TASK_SCHEMA_VERSION_V2,
            TASK_SCHEMA_VERSION_V3,
        ):
            raise ValueError(
                f"campaign task_schema_version 不支持：{self.task_schema_version!r}"
            )
        if self.task_schema_version == TASK_SCHEMA_VERSION_V2:
            if self.effective_physics_hash is not None:
                raise ValueError(
                    "v2 campaign 不得携带 effective_physics_hash（v3 专用）"
                )
        elif self.effective_physics_hash is not None:
            _require_sha256_hex(
                "effective_physics_hash", self.effective_physics_hash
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
        """从 JSON/YAML 字典恢复。

        ``task_schema_version`` 缺键时按 v2 处理（旧 YAML 保持历史 v2 行为与
        旧自动 campaign id，不自动升级）；显式声明 v3 的新配置才启用严格协议
        解析（``parse_protocol_strict``）与 v3 身份字段。
        """
        data = dict(payload)
        task_schema_version = data.get(
            "task_schema_version", TASK_SCHEMA_VERSION_V2
        )
        if task_schema_version not in (
            TASK_SCHEMA_VERSION_V2,
            TASK_SCHEMA_VERSION_V3,
        ):
            raise ValueError(
                f"campaign task_schema_version 不支持：{task_schema_version!r}"
            )
        data["task_schema_version"] = task_schema_version
        data["physical_conditions"] = tuple(
            PhysicalCondition.from_dict(item)
            for item in data.get("physical_conditions", ())
        )
        protocol_payload = data["evaluation_protocol"]
        data["evaluation_protocol"] = (
            parse_protocol_strict(protocol_payload)
            if task_schema_version == TASK_SCHEMA_VERSION_V3
            else EvaluationProtocol.from_dict(protocol_payload)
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
    """计算可读 campaign 前缀 + 身份摘要（不依赖日期）。

    v2 campaign 保持历史载荷（评分合同版本取 ``r1d_execution_safety_v2``，
    不含 v3 字段），旧 YAML 的 ``campaign_id: auto`` 摘要不变；v3 campaign
    额外把评分合同版本（v3）、任务 schema 版本与执行侧有效物理身份摘要计入
    身份，使新语义 campaign 得到新 id。
    """
    is_v3 = config.task_schema_version == TASK_SCHEMA_VERSION_V3
    payload: dict[str, Any] = {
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
        # B3/S8：评分合同版本进入 campaign 身份。旧 YAML 中显式 campaign_id
        # 原样保留（不自动升级）；``auto`` 的新 campaign 得到新摘要，避免旧
        # 缓存被当作新评分语义命中。v2 campaign 保持历史版本字面量，保证旧
        # 自动 campaign id 逐字节不变。
        "evaluation_contract_version": (
            SCORING_CONTRACT_VERSION
            if is_v3
            else EVALUATION_CONTRACT_VERSION_SAFETY_V2
        ),
        "baseline": config.baseline,
        "physics_estimates": config.physics_estimates,
    }
    if is_v3:
        payload["task_schema_version"] = TASK_SCHEMA_VERSION_V3
        # campaign 级物理输入摘要：只绑定 campaign 身份/固定输入清单（任务级
        # 执行侧物理身份由 ``build_phase_tasks`` 逐任务真实派生，不读取该值）。
        # 直接调用 ``compute_campaign_id`` 的路径（未经 ``load_campaign``
        # 填充）也要有确定值：缺失时按同一六文件口径现算。
        payload["effective_physics_hash"] = (
            config.effective_physics_hash
            or _campaign_effective_physics_hash(config)
        )
    digest = sha256_payload(payload)[:12]
    return f"r1d-t7-{digest}"


def _campaign_physics_input_files(config: CampaignConfig) -> dict[str, Path]:
    """返回 campaign 的六个物理输入文件（与 cases 的物理身份口径一致）。

    Args:
        config: campaign 配置。

    Returns:
        角色名到绝对路径的映射（scenario/robot_profile/runtime/racket/
        task_config/robot_model）。
    """
    repo_root = Path(__file__).resolve().parents[2]
    return {
        "scenario": repo_root / config.scenario_path,
        "robot_profile": repo_root / config.robot_profile_path,
        "runtime": repo_root / config.runtime_path,
        "racket": repo_root / config.racket_path,
        "task_config": repo_root / config.task_config_path,
        "robot_model": repo_root / config.robot_model_path,
    }


def _campaign_effective_physics_hash(config: CampaignConfig) -> str:
    """按 campaign 的物理文件与 estimates 计算 campaign 级物理输入摘要。

    该值只用于 campaign 身份与固定输入清单（manifest）；任务级执行侧有效
    物理身份由 ``scripts.exp.r1d_tuning_cases.build_phase_tasks`` 按每个
    ``(mode, candidate, physics_condition)`` 真实构建派生，二者语义不同。
    """
    return compute_physics_model_hash(
        file_paths=_campaign_physics_input_files(config),
        estimates=config.physics_estimates,
    )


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
    """从 YAML 加载 campaign 配置并补全 campaign/code/有效物理身份。

    若 YAML 的 ``campaign_id`` 为 ``"auto"``（推荐）或空，则按冻结设计、
    代码身份、候选/ case 生成器、seed 分区、物理条件与评价协议计算。
    ``task_schema_version`` 缺键按 v2 处理（旧 YAML 行为不变）；显式 v3 且未
    提供 ``effective_physics_hash`` 时，按六个物理输入文件与
    ``physics_estimates`` 计算并回填。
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
    if (
        config.task_schema_version == TASK_SCHEMA_VERSION_V3
        and config.effective_physics_hash is None
    ):
        # 旧 v3 campaign 的 campaign 级 auto 回填：仅用于 campaign_id/manifest
        # 等 campaign 级判据；物化任务时不读取该值（逐任务真实派生，故不会
        # 覆盖已派生的任务身份，也不会把旧 v2 campaign 自动升级为 v3）。
        config = replace(
            config,
            effective_physics_hash=_campaign_effective_physics_hash(config),
        )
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
