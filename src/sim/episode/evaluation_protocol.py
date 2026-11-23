"""R1D 调参评价协议 v1 的唯一事实来源（T1）。

本模块只依赖标准库，定义评价协议 :class:`EvaluationProtocol` 以及规范
JSON/SHA256 工具。``src.sim.episode.evaluation`` 与
``scripts.exp.r1d_tuning_schema`` 均以绝对 import 转发到本模块的同一类对象，
不得保留第二份实现，从而保证两个旧路径、``from_dict`` 与 worker 使用完全
相同的默认值、哈希和校验规则。

设计约束：

* 不导入 NumPy、MuJoCo 或 ``src`` 其它模块，保证 import 轻量；
* 默认字典与 SHA256 冻结（``protocol_version='v1'``），字段值不做任何类型
  规范化（不允许把 ``900.0`` 改写为 ``900``，避免哈希漂移）；
* 校验全部位于 ``__post_init__``，直接构造、``from_dict`` 与 worker 一致；
* 新配置加载必须使用 :func:`parse_protocol_strict`（未知键直接拒绝）；
  :meth:`EvaluationProtocol.from_dict` 仅用于历史/legacy 证据的宽松读回，
  不得用于新配置入口；
* 错误消息使用中文 ``ValueError``，便于在配置期定位非法字段。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

#: 唯一受支持的评价协议版本。
PROTOCOL_VERSION = "v1"

#: 评价协议的全部合法字段名（与 :class:`EvaluationProtocol` 声明字段一一对应）。
#: 供 :func:`parse_protocol_strict` 拒绝新配置中的未知键；历史宽松读回仍由
#: :meth:`EvaluationProtocol.from_dict` 忽略未知键。
PROTOCOL_KEYS: frozenset[str] = frozenset(
    {
        "protocol_version",
        "total_steps",
        "min_post_contact_steps",
        "contact_deadline_step",
        "settle_window_steps",
        "qdot_limit_rad_s",
        "qdot_ratio_limit",
        "tcp_limit_m_s",
        "k_hit_remaining",
        "timeout_s",
        "contact_min_face_speed_m_s",
        "recovery_hold",
        "legacy_post_hit_hold_steps",
    }
)

__all__ = [
    "PROTOCOL_KEYS",
    "PROTOCOL_VERSION",
    "EvaluationProtocol",
    "canonical_json",
    "parse_protocol_strict",
    "sha256_text",
]


def canonical_json(payload: Any) -> str:
    """返回排序键、紧凑分隔、UTF-8 且拒绝 NaN/Inf 的规范 JSON 文本。

    Args:
        payload: JSON 可序列化对象。

    Returns:
        规范 JSON 文本（``sort_keys=True``、``separators=(",", ":")``、
        ``ensure_ascii=False``、``allow_nan=False``）。

    Raises:
        ValueError: 负载包含 NaN/Inf 等 ``allow_nan=False`` 拒绝的值。
    """
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_text(text: str) -> str:
    """返回文本 UTF-8 编码后的 SHA256 十六进制摘要。

    Args:
        text: 待摘要文本。

    Returns:
        64 位小写十六进制摘要字符串。
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _require_native_int(name: str, value: Any, *, minimum: int) -> None:
    """校验字段为原生 int（拒绝 bool/float/字符串）且不小于 ``minimum``。

    Args:
        name: 字段名（用于错误消息）。
        value: 实际取值。
        minimum: 允许的最小值（``1`` 表示必须为正，``0`` 表示非负）。

    Raises:
        ValueError: 类型不是原生 int，或取值小于 ``minimum``。
    """
    if type(value) is not int:
        raise ValueError(
            f"{name} 必须为原生 int（不接受 bool、float 或字符串）：{value!r}"
        )
    if value < minimum:
        expectation = "正整数" if minimum == 1 else "非负整数"
        raise ValueError(f"{name} 必须为{expectation}：{value!r}")


def _require_finite_number(name: str, value: Any) -> None:
    """校验字段为原生 int/float 且数值有限（拒绝 bool 与数值字符串）。

    Args:
        name: 字段名（用于错误消息）。
        value: 实际取值。

    Raises:
        ValueError: 类型不是原生 int/float，或数值为 NaN/Inf。
    """
    value_type = type(value)
    if value_type is not int and value_type is not float:
        raise ValueError(
            f"{name} 必须为原生 int/float（不接受 bool 或字符串）：{value!r}"
        )
    if not math.isfinite(value):
        raise ValueError(f"{name} 必须为有限数值（不接受 NaN/Inf）：{value!r}")


@dataclass(frozen=True)
class EvaluationProtocol:
    """完整安全击球评价协议 v1（冻结默认字典与 SHA256）。

    时序固定为 2.5 s / 500 步；合格接触后至少观察 100 步；末段 20 步要求
    关节速度和 TCP 速度稳定。安全过滤全程不使用终段豁免。

    Attributes:
        protocol_version: 协议版本，仅接受字符串 ``"v1"``。
        total_steps: 评价期总物理步数，必须为原生正整数。
        min_post_contact_steps: 合格接触后至少观察的物理步数，原生非负整数。
        contact_deadline_step: 允许判为合格接触的最晚步，原生非负整数。
        settle_window_steps: 末段稳定检查窗口，必须为原生正整数。
        qdot_limit_rad_s: 末段关节速度绝对上限，非负有限数值。
        qdot_ratio_limit: 末段关节速度相对 ``qdot_max`` 上限，非负有限数值。
        tcp_limit_m_s: 末段 TCP 速度上限，非负有限数值。
        k_hit_remaining: 安全滤波器的击球剩余步（默认 99，禁用终段豁免），
            必须为原生正整数。
        timeout_s: 调度器墙钟超时，必须为正的有限数值。
        contact_min_face_speed_m_s: 合格接触的最小拍面速度，非负有限数值。
        recovery_hold: 是否执行恢复保持，必须为 bool。
        legacy_post_hit_hold_steps: 旧 20 步保持步数（评价模式不得使用），
            原生非负整数。
    """

    protocol_version: str = PROTOCOL_VERSION
    total_steps: int = 500
    min_post_contact_steps: int = 100
    contact_deadline_step: int = 400
    settle_window_steps: int = 20
    qdot_limit_rad_s: float = 0.5
    qdot_ratio_limit: float = 0.1
    tcp_limit_m_s: float = 0.1
    k_hit_remaining: int = 99
    timeout_s: float = 900.0
    contact_min_face_speed_m_s: float = 0.3
    recovery_hold: bool = True
    legacy_post_hit_hold_steps: int = 20

    def __post_init__(self) -> None:
        """校验全部字段；直接构造与 ``from_dict`` 使用同一规则。

        Raises:
            ValueError: 任一字段违反冻结契约（类型、范围或窗口关系）。
        """
        if not isinstance(self.protocol_version, str) or (
            self.protocol_version != PROTOCOL_VERSION
        ):
            raise ValueError(
                "protocol_version 必须为字符串 "
                f"{PROTOCOL_VERSION!r}：{self.protocol_version!r}"
            )
        _require_native_int("total_steps", self.total_steps, minimum=1)
        _require_native_int(
            "min_post_contact_steps", self.min_post_contact_steps, minimum=0
        )
        _require_native_int(
            "contact_deadline_step", self.contact_deadline_step, minimum=0
        )
        _require_native_int(
            "settle_window_steps", self.settle_window_steps, minimum=1
        )
        _require_native_int("k_hit_remaining", self.k_hit_remaining, minimum=1)
        _require_native_int(
            "legacy_post_hit_hold_steps",
            self.legacy_post_hit_hold_steps,
            minimum=0,
        )
        if (
            self.contact_deadline_step + self.min_post_contact_steps
            > self.total_steps
        ):
            raise ValueError(
                "contact_deadline_step + min_post_contact_steps 不能超过 "
                "total_steps（否则合格接触后无法完成观察）："
                f"{self.contact_deadline_step} + {self.min_post_contact_steps} "
                f"> {self.total_steps}"
            )
        for name in (
            "qdot_limit_rad_s",
            "qdot_ratio_limit",
            "tcp_limit_m_s",
            "contact_min_face_speed_m_s",
        ):
            value = getattr(self, name)
            _require_finite_number(name, value)
            if value < 0:
                raise ValueError(f"{name} 必须为非负有限数值：{value!r}")
        _require_finite_number("timeout_s", self.timeout_s)
        if self.timeout_s <= 0:
            raise ValueError(f"timeout_s 必须为正的有限数值：{self.timeout_s!r}")
        if type(self.recovery_hold) is not bool:
            raise ValueError(
                f"recovery_hold 必须为 bool（不接受 int/字符串）："
                f"{self.recovery_hold!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典（字段顺序与声明顺序一致）。

        Returns:
            13 个字段的普通 dict，值保持构造时的原始类型。
        """
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EvaluationProtocol:
        """历史宽松解析：忽略未知键、缺失键用默认值。

        .. warning::
            本方法仅供**历史/legacy 证据读回**使用（旧记录可能带有已废弃的
            扩展键）。新配置、新任务物化与新任务读回必须使用
            :func:`parse_protocol_strict`，未知键会被直接拒绝，避免拼写错误
            被静默忽略后使用默认值。

        Args:
            payload: 协议字典（允许包含未知扩展键）。

        Returns:
            校验后的协议实例。

        Raises:
            ValueError: 提供的已知字段违反冻结契约。
        """
        known = {item.name for item in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})

    @property
    def hash(self) -> str:
        """返回协议规范 JSON 的 SHA256（进入 task 身份）。

        Returns:
            规范 JSON 文本的 64 位小写十六进制摘要。
        """
        return sha256_text(canonical_json(self.to_dict()))


def parse_protocol_strict(payload: Mapping[str, Any]) -> EvaluationProtocol:
    """严格解析新配置协议字典：拒绝非映射与任何未知键。

    与 :meth:`EvaluationProtocol.from_dict` 的区别只在入口宽松度：缺失键仍用
    默认值，已知字段仍走 ``__post_init__`` 的冻结校验；未知键一律拒绝，防止
    配置拼写错误被静默忽略后使用默认值。

    Args:
        payload: 新配置/新任务物化提供的协议字典。

    Returns:
        校验后的协议实例。

    Raises:
        ValueError: ``payload`` 不是映射、包含未知键，或已知字段违反冻结契约。
    """
    if not isinstance(payload, Mapping):
        # design §2 明确要求非映射输入抛 ValueError（而非 TypeError）：
        # 配置文件加载/任务物化都把该错误当作配置内容错误聚合处理。
        raise ValueError(  # noqa: TRY004
            f"评价协议必须为映射（Mapping）：{type(payload).__name__}"
        )
    unknown = sorted(set(payload) - PROTOCOL_KEYS)
    if unknown:
        raise ValueError(
            f"评价协议包含未知键：{unknown}；"
            f"可用键：{sorted(PROTOCOL_KEYS)}"
        )
    return EvaluationProtocol.from_dict(payload)
