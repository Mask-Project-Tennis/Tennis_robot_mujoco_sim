"""R1D 显式 timing 实验的时序数据、严格输入验证与候选接纳窗口。

本模块只承载时序实验的**纯数据**、**时间输入校验**与**候选接纳共同窗口**，
不持有规划环境、不改控制器状态，也不启动后台线程：

- :class:`TimingExperimentSpec`：一回合的虚拟延迟/发球等待配置；
- :class:`PlanTiming`：单次规划请求/结果的时序事实（请求序号、提交时刻、
  可见时刻、相对发球的物理步原点）；
- :class:`PlanWindow` / :func:`remaining_plan_window`：候选接纳的共同整数步
  窗口（elapsed、可用行数与拒绝原因），供 ordinary/timed 两个接纳点共用
  （S2：候选接纳共同窗口）；
- :func:`validate_runtime_s` / :func:`resolve_ready_runtime_s` 等校验与换算
  助手：虚拟时钟 ``r`` 只能有限非负且单调前进，负值/NaN/Inf/bool 都在入口
  拒绝，不夹成 0。

时间口径（plan.md §2.2）：``r`` 是回合虚拟运行时间；发球前 ``r`` 为准备
时钟，发球后 ``r = release_runtime_s + n * dt``（``n`` 为从发球起已完成的
物理步数）。本模块不读取 wall clock，``time.perf_counter`` 只可用于诊断，
不得混入 ``r``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

# 可见性比较的浮点容差：虚拟时刻由 ``release + n*dt`` 累加得到，
# 与 ``submitted + delay`` 的浮点舍入可能相差 1 ulp；这里只吸收该量级
# 误差（绝对值 1e-12 秒），不放宽“就绪前不可见”的语义。
_VISIBILITY_EPS_S = 1e-12


def _validate_real(value: object, *, name: str) -> float:
    """校验有限非负实数并归一化为 ``float``。

    Args:
        value: 待校验值；``bool`` 虽为 ``int`` 子类也明确拒绝。
        name: 用于错误信息的字段名。

    Returns:
        归一化后的 ``float``。

    Raises:
        TypeError: 传入 bool 或非数值类型。
        ValueError: 传入负值、NaN 或 Inf。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{name} 必须是有限非负实数（不接受 bool/非数值），"
            f"实际类型 {type(value).__name__}"
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须是有限值，实际 {value!r}")
    if result < 0.0:
        raise ValueError(f"{name} 必须非负，实际 {value!r}")
    return result


def _validate_non_negative_int(value: object, *, name: str) -> int:
    """校验非负整数并归一化为 ``int``（拒绝 bool）。

    Args:
        value: 待校验值。
        name: 用于错误信息的字段名。

    Returns:
        归一化后的 ``int``。

    Raises:
        TypeError: 传入 bool 或非整数。
        ValueError: 传入负整数。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} 必须是非负整数，实际类型 {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} 必须非负，实际 {value!r}")
    return int(value)


def validate_runtime_s(value: float, *, name: str = "runtime_s") -> float:
    """校验虚拟运行时间：有限、非负、非 bool，返回 ``float``。

    Args:
        value: 虚拟运行时间（秒）。
        name: 用于错误信息的字段名。

    Returns:
        归一化后的虚拟运行时间。

    Raises:
        TypeError: 传入 bool 或非数值类型。
        ValueError: 传入负值、NaN 或 Inf。
    """
    return _validate_real(value, name=name)


def validate_request_id(value: int, *, name: str = "request_id") -> int:
    """校验回合内规划请求序号：非负整数（从 0 递增，拒绝 bool）。

    Args:
        value: 请求序号。
        name: 用于错误信息的字段名。

    Returns:
        归一化后的请求序号。

    Raises:
        TypeError: 传入 bool 或非整数。
        ValueError: 传入负整数。
    """
    return _validate_non_negative_int(value, name=name)


def normalize_delay_cycle_s(
    values: tuple[float, ...] | list[float],
    *,
    name: str = "replan_delay_cycle_s",
) -> tuple[float, ...]:
    """归一化逐次重规划延迟周期：非空、逐值有限非负。

    Args:
        values: 延迟周期（秒）；接受 tuple/list，逐值写回为 ``float``。
        name: 用于错误信息的字段名。

    Returns:
        归一化后的不可变周期元组。

    Raises:
        TypeError: 传入字符串/字节或非序列类型。
        ValueError: 周期为空，或存在负值/NaN/Inf/bool。
    """
    if isinstance(values, (str, bytes)) or not isinstance(values, (tuple, list)):
        raise TypeError(
            f"{name} 必须是延迟数值序列（tuple/list），"
            f"实际类型 {type(values).__name__}"
        )
    cycle = tuple(
        _validate_real(value, name=f"{name}[{index}]")
        for index, value in enumerate(values)
    )
    if not cycle:
        raise ValueError(f"{name} 不能为空：至少需要一个重规划延迟")
    return cycle


def resolve_ready_runtime_s(
    submitted_runtime_s: float, delay_s: float | None
) -> float | None:
    """由提交时刻与延迟换算结果可见时刻。

    Args:
        submitted_runtime_s: 请求提交时的虚拟运行时间（秒）。
        delay_s: 虚拟延迟（秒）；``None`` 表示该结果永不交付。

    Returns:
        ``submitted_runtime_s + delay_s``；``delay_s is None`` 时返回 ``None``。

    Raises:
        TypeError: 入参为 bool/非数值。
        ValueError: 入参为负值/NaN/Inf。
    """
    submitted = validate_runtime_s(submitted_runtime_s, name="submitted_runtime_s")
    if delay_s is None:
        return None
    delay = _validate_real(delay_s, name="delay_s")
    return submitted + delay


@dataclass(frozen=True)
class TimingExperimentSpec:
    """一回合显式 timing 实验的虚拟延迟配置。

    Attributes:
        prepare_wait_s: 发球等待 ``W``（秒）。有限值表示发球逻辑时刻固定为
            ``W``；``None`` 表示等有效首结果就绪才发球。
        first_response_delay_s: 首响应虚拟延迟 ``D0``（秒），覆盖本球窗口/
            IK/Tube/方向准备、首求解及结果准备的完整链路；``None`` 表示
            本实验首响应永不交付（只允许有限 ``W``）。
        replan_delay_cycle_s: 后续每次成功重规划的延迟周期 ``D_i``（秒）；
            非空，按提交序循环取值。
        exhaustion_policy: 当前计划耗尽后的行为，``"jt"`` 或 ``"stop"``。
    """

    prepare_wait_s: float | None
    first_response_delay_s: float | None
    replan_delay_cycle_s: tuple[float, ...]
    exhaustion_policy: Literal["jt", "stop"]

    def __post_init__(self) -> None:
        """严格校验时间输入并归一化存储（不静默夹值）。

        Raises:
            TypeError: 时间字段为 bool/非数值，或周期不是数值序列。
            ValueError: 时间字段为负/NaN/Inf，周期为空，耗尽策略非法，
                或首响应永不交付却要求无限等待发球（无法运行）。
        """
        wait = (
            None
            if self.prepare_wait_s is None
            else _validate_real(self.prepare_wait_s, name="prepare_wait_s")
        )
        first_delay = (
            None
            if self.first_response_delay_s is None
            else _validate_real(
                self.first_response_delay_s, name="first_response_delay_s"
            )
        )
        cycle = normalize_delay_cycle_s(self.replan_delay_cycle_s)
        if self.exhaustion_policy not in ("jt", "stop"):
            raise ValueError(
                "exhaustion_policy 必须是 'jt' 或 'stop'，"
                f"实际 {self.exhaustion_policy!r}"
            )
        if wait is None and first_delay is None:
            # 首响应永不交付 + 无限等待发球 = 回合永远不推进，开始前拒绝。
            raise ValueError(
                "prepare_wait_s=None 且 first_response_delay_s=None 是无限等待："
                "首响应永不交付时不允许用 None 无限等待发球"
            )
        object.__setattr__(self, "prepare_wait_s", wait)
        object.__setattr__(self, "first_response_delay_s", first_delay)
        object.__setattr__(self, "replan_delay_cycle_s", cycle)


@dataclass(frozen=True)
class PlanTiming:
    """单次规划请求/结果的时序事实（与 ``generation`` 正交，不重复保存代际）。

    Attributes:
        request_id: 回合内请求序号，从 0 递增；busy 拒绝不占用序号。
        submitted_runtime_s: 请求提交时的虚拟运行时间（秒）。
        ready_runtime_s: 结果可见时刻（秒）；``None`` 表示永不交付
            （例如 ``first_response_delay_s=None`` 的首响应）。
        origin_step: 该请求相对发球的物理步原点；预告首轨迹为 0，发球后为
            实际观测物理步 ``n``。
    """

    request_id: int
    submitted_runtime_s: float
    ready_runtime_s: float | None
    origin_step: int

    def __post_init__(self) -> None:
        """严格校验序号/时刻/原点，并拒绝 ready 早于提交的非法记录。

        Raises:
            TypeError: 序号/原点为 bool/非整数，或时刻为 bool/非数值。
            ValueError: 序号/原点为负，时刻为负/NaN/Inf，或
                ``ready_runtime_s < submitted_runtime_s``。
        """
        request_id = _validate_non_negative_int(self.request_id, name="request_id")
        submitted = _validate_real(
            self.submitted_runtime_s, name="submitted_runtime_s"
        )
        origin_step = _validate_non_negative_int(self.origin_step, name="origin_step")
        ready: float | None
        if self.ready_runtime_s is None:
            ready = None
        else:
            ready = _validate_real(self.ready_runtime_s, name="ready_runtime_s")
            if ready < submitted:
                raise ValueError(
                    "ready_runtime_s 不得早于 submitted_runtime_s："
                    f"{ready!r} < {submitted!r}"
                )
        object.__setattr__(self, "request_id", request_id)
        object.__setattr__(self, "submitted_runtime_s", submitted)
        object.__setattr__(self, "ready_runtime_s", ready)
        object.__setattr__(self, "origin_step", origin_step)

    def is_ready_at(self, runtime_s: float) -> bool:
        """判断给定虚拟时刻结果是否可见（``None`` 表示永不交付）。

        Args:
            runtime_s: 待比较的虚拟运行时间（秒）。

        Returns:
            ``ready_runtime_s is not None`` 且 ``runtime_s >= ready_runtime_s``。
        """
        ready = self.ready_runtime_s
        if ready is None:
            return False
        return float(runtime_s) + _VISIBILITY_EPS_S >= ready


@dataclass(frozen=True)
class PlanWindow:
    """候选接纳的共同整数步窗口（elapsed/可用行数/拒绝原因）。

    本类型只是 :func:`remaining_plan_window` 的纯结果记录，不持有计划、
    数组、代际或可见时钟。

    Attributes:
        elapsed_steps: 当前边界相对轨迹原点的已过步数
            （``current_step - origin_step``）；仅 ``negative_elapsed``
            拒绝时出现负值。
        available_steps: 从当前边界起可安装的源行数；任一检查拒绝时为 0。
        rejection: 拒绝原因；``None`` 表示窗口有效：
            ``"negative_elapsed"`` 当前步早于原点、
            ``"source_expired"`` 源为空或已耗尽、
            ``"hit_expired"`` 已到/越过击球期限。
    """

    elapsed_steps: int
    available_steps: int
    rejection: Literal["negative_elapsed", "source_expired", "hit_expired"] | None


def remaining_plan_window(
    *,
    origin_step: int,
    current_step: int,
    source_length: int,
    k_hit: int,
) -> PlanWindow:
    """计算候选接纳的共同整数步窗口（ordinary/timed 两个接纳点共用）。

    判定顺序固定：负 elapsed → 源耗尽 → 击球期限；前一步的拒收优先，
    避免两个接纳点对同一结果给出不同原因码。函数不拥有状态、数组、代际
    或可见时钟，只消费调用方显式给出的整数物理步事实。

    Args:
        origin_step: 该候选源相对发球的物理步原点（非负整数）。
        current_step: 接纳判定的当前物理步边界（非负整数）。
        source_length: 候选源实际可安装的行数（非负整数；0 表示空源）。
        k_hit: 该候选的击球期限步数（非负整数；``elapsed >= k_hit`` 即过期）。

    Returns:
        :class:`PlanWindow`：窗口有效时
        ``available_steps = source_length - elapsed_steps``；任一检查拒绝时
        ``available_steps = 0`` 并给出对应的 ``rejection``。

    Raises:
        TypeError: 任一入参为 bool 或非整数。
        ValueError: 任一入参为负整数。
    """
    origin = _validate_non_negative_int(origin_step, name="origin_step")
    current = _validate_non_negative_int(current_step, name="current_step")
    length = _validate_non_negative_int(source_length, name="source_length")
    hit = _validate_non_negative_int(k_hit, name="k_hit")
    elapsed = current - origin
    if elapsed < 0:
        return PlanWindow(
            elapsed_steps=elapsed,
            available_steps=0,
            rejection="negative_elapsed",
        )
    if length <= 0 or elapsed >= length:
        return PlanWindow(
            elapsed_steps=elapsed,
            available_steps=0,
            rejection="source_expired",
        )
    if elapsed >= hit:
        return PlanWindow(
            elapsed_steps=elapsed,
            available_steps=0,
            rejection="hit_expired",
        )
    return PlanWindow(
        elapsed_steps=elapsed,
        available_steps=length - elapsed,
        rejection=None,
    )
