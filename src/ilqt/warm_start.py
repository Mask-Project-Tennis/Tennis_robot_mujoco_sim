"""热启动来源（WarmStartSource）——按绝对时间轴保存已安装控制序列的合同。

背景（B1/T2）：旧实现把上一次规划的 ``U_prev`` 尾部当作“相对下一次请求的
未来窗口”传给求解器；异步模式下再用固定 ``replan_interval`` 预扣一次偏移。
两道相对时间假设叠加后，跨多次 FAR_JT / 异步接受的请求会读到过期或错位的
控制尾部。本模块用冻结值对象把“完整源序列 + 其第 0 行对应的绝对请求步 +
代际”作为唯一事实：调用方只在真正安装一条规划序列时创建它，之后按当前
绝对步``step - request_step``取未来窗口，不再做相对预扣。

合同：
- ``controls`` 在构造时拷贝并置为只读，外部修改不会污染缓存；
- ``request_step`` 是 ``controls[0]`` 对应的绝对回合步；
- ``remaining(step, generation)``：
  - ``step < request_step`` → 拒绝（`ValueError`）；
  - 代际不符或窗口耗尽 → 返回形状正确的 ``(0, nu)`` 空数组；
  - 否则返回 ``controls[step - request_step:]`` 的可写拷贝（不与缓存别名）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 允许的来源种类（仅用于诊断/报告，不参与数值）。
SOURCE_KINDS: tuple[str, ...] = (
    "first_plan",
    "sync_accepted",
    "async_accepted",
    "jt",
)


@dataclass(frozen=True)
class WarmStartSource:
    """一条已安装控制序列及其绝对时间轴锚点（只读值对象）。

    Attributes:
        controls: 完整源控制序列，形状 ``(n, nu)``；第 0 行对应
            ``request_step``。构造后只读。
        request_step: ``controls[0]`` 对应的绝对回合步（非负）。
        generation: 该来源所属的规划代际；代际不符时窗口视为空。
        source_kind: 来源种类，取 ``SOURCE_KINDS`` 之一，仅用于诊断。
    """

    controls: np.ndarray
    request_step: int
    generation: int
    source_kind: str

    def __post_init__(self) -> None:
        controls = np.array(self.controls, dtype=np.float64, copy=True)
        if controls.ndim != 2:
            raise ValueError(
                f"WarmStartSource.controls 必须是二维数组，实际 shape={controls.shape}"
            )
        controls.setflags(write=False)
        object.__setattr__(self, "controls", controls)

        request_step = int(self.request_step)
        if request_step < 0:
            raise ValueError(
                f"WarmStartSource.request_step 必须非负，实际 {self.request_step!r}"
            )
        object.__setattr__(self, "request_step", request_step)
        object.__setattr__(self, "generation", int(self.generation))
        if self.source_kind not in SOURCE_KINDS:
            raise ValueError(
                f"非法 WarmStartSource.source_kind={self.source_kind!r}；"
                f"可选值为 {SOURCE_KINDS}"
            )

    @property
    def nu(self) -> int:
        """控制维数（空序列时仍可由调用方以 ``numpy`` 列数推导）。"""
        return int(self.controls.shape[1])

    @property
    def n_steps(self) -> int:
        """源序列行数。"""
        return int(self.controls.shape[0])

    def remaining(self, *, step: int, generation: int) -> np.ndarray:
        """取绝对步 ``step`` 处仍可执行的未来窗口。

        Args:
            step: 当前绝对回合步（非负整数）。
            generation: 当前规划代际。

        Returns:
            形状 ``(k, nu)`` 的可写拷贝；``k = n_steps - (step - request_step)``。
            代际不符或已耗尽时返回 ``(0, nu)``。

        Raises:
            ValueError: ``step < request_step``（请求早于来源锚点，属调用方错误）。
        """
        step = int(step)
        if step < self.request_step:
            raise ValueError(
                "WarmStartSource.remaining: step 早于 request_step，"
                f"step={step} request_step={self.request_step}"
            )
        empty: np.ndarray = np.zeros((0, self.nu), dtype=np.float64)
        if int(generation) != self.generation:
            return empty
        offset = step - self.request_step
        if offset >= self.n_steps:
            return empty
        # 拷贝返回：调用方（PlanRequest/求解器）可自由改写，不污染缓存。
        return np.array(self.controls[offset:], dtype=np.float64, copy=True)
