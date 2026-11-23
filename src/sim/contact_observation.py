"""禁止接触观测器 — 基于真实已执行物理步的独立接触采样（B3/S6）。

本模块是 contracts S1/S3 与 B3 设计 §1 的唯一实现，职责单一：在仿真物理步
真实执行之后，**只读**复用该步的积分器接触与本步结束位形，独立记录 R1D 保护
几何对（``protected_geom_pairs``）的接触距离证据。它不参与规划、不改变
动力学、不额外推进物理步，也不复用 live :class:`mujoco.MjData` 的任何存储。

采样时刻与两个阶段
------------------
``ProfileSimEnv.step`` 在父类 ``BoundRobotEnv.step``（``mj_step``）返回后、
解析地面弹跳之前调用 :meth:`ContactObservation.on_step`：

1. ``integrator_contacts``：复制 live ``data.contact[:ncon]`` 的
   (geom1, geom2, dist)。MuJoCo 在 ``mj_step`` 内先做位置相关计算（碰撞检测与
   约束求解）再做积分，因此步返回后的 ``data.contact`` 正是本物理步积分时使用
   的接触，对应时间 ``t_before``；
2. ``post_state_query``：把 live ``qpos`` 复制进观察器私有的 ``MjData`` 并
   ``mj_forward``，扫描该位形下的接触，对应时间 ``t_after``。

两个阶段都只用于记录，绝不写回 live ``data``（state/ctrl/qfrc/warm-start/
掩码均不改），也绝不调用 ``mj_step``。因此观测器开启/关闭对正常动力学轨迹
逐位无影响（S6 对照要求）。

违例判定与去重
--------------
``dist <= 0`` 记为实际观测到的禁止接触（observed violation），``dist > 0``
只作为诊断记录（例如 pair margin 通道的正距离），不计入违例。同一物理步、
同一 protected pair、同一采样阶段最多一条事件（该阶段内多条匹配接触取最小
``dist``）；同一物理步无论多少对/多少阶段违例，``observed_forbidden_contact_steps``
最多 +1。事件中的 ``physical_step`` 是自本回合执行物理步 0 起递增的真实物理
步编号（与 MPC logical step 无关）；initial 位形检查不计入
``executed_physical_steps``，其事件的 ``physical_step`` 为 ``None``。

生命周期与相位
--------------
- :meth:`check_initial` 只调用一次，检查 reset 后的初始位形；
- :meth:`begin_phase` 只允许按 ``first_plan_flight → execution → post_hit →
  recovery`` 向前推进（允许同相重复，不允许回退）；``initial`` 只能由
  :meth:`check_initial` 隐含；
- :meth:`on_step` 由 :meth:`ProfileSimEnv.step <src.sim.profile_sim_env.ProfileSimEnv.step>`
  调用，每调用一次 ``executed_physical_steps`` +1；
- :meth:`finalize` 输出 contracts S3 的同源规范化快照（未知值一律 ``None``，
  不伪造 0）。

时间合同（R1-05）
-----------------
观察器不再以 ``on_step`` 调用次数自证覆盖完整：

- 首次 :meth:`bind_live_data` 若 live data 暴露有限 ``time`` 且模型
  ``timestep`` 为正，启用严格时间合同，记录初始 live 时间与物理步长；
- :meth:`on_step` 采样前校验本步时间窗口：``t_after`` 与当前 live
  ``data.time`` 一致、跨度约等于 ``dt``、首个采样从初始 live 时间开始、
  后续采样衔接上次采样终点；重复采样、区间重叠/时间回退、中间跳步、非法
  参数都写入明确原因，但不阻止采样、不丢弃已观测事件；
- :meth:`finalize` 用 live ``data.time`` 与初始 live 时间独立计算
  ``round((live_t-initial)/dt)``，作为 ``executed_physical_steps`` 的权威值；
- 观察次数与权威步数不一致（漏采或重复采样）、尾部未采样、live 时间非整步
  对齐、步内采样异常、时钟不可用，都令 ``sampling_complete=False``；
  ``incomplete_reasons`` 给出明确原因并保留已观测事件，不补造事件、不伪造 0；
- 旧式测试替身（live data 无 ``time``）保持按 ``on_step`` 调用次数计数的
  兼容回退，真实执行路径（``ProfileSimEnv`` 绑定真实 ``MjData``）走严格合同。

故障语义
--------
采样期间的任何异常（含 live data 未绑定、接触数据损坏、``mj_forward`` 抛错）
都被本模块吞掉并锁存：``observation_error=f"{type}: {msg}"``、
``stop_reason="observation_error"``、``sampling_complete=False``，已采集的
证据保留，绝不向调用方抛异常。执行层据 ``stop_reason`` 结构化停止，而不是
中断整个回合；真实违例（``observed_forbidden_contact``）与观测故障
（``observation_error``）是两个不同的停止原因。

live data 绑定
--------------
设计给定构造签名 ``ContactObservation(model, pairs)`` 与
``on_step(*, t_before, t_after)``，二者都不携带 live ``MjData``。因此由执行
环境显式注入只读引用：``ProfileSimEnv.set_contact_observer`` 内部调用
:meth:`ContactObservation.bind_live_data`。该引用只用于立即复制（contact /
qpos），不保存采样结果，也不替代私有 ``MjData``。

本模块导入期不加载模型、不启动仿真、不写文件。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

logger = logging.getLogger(__name__)

# contracts S3：安全证据快照版本。
OBSERVATION_VERSION = 1

# 观测相位（顺序即合法推进顺序；initial 只能由 check_initial 隐含）。
PHASES = ("initial", "first_plan_flight", "execution", "post_hit", "recovery")

# 采样阶段（contracts S3 event.sampling_stage 仅取这两个值）。
SAMPLING_STAGES = ("integrator_contacts", "post_state_query")

# 安全证据 applicability（contracts S3）。
APPLICABLE = "applicable"
NOT_APPLICABLE = "not_applicable"
UNKNOWN = "unknown"

# 观测停止原因（contracts S4：真实违例与观测故障互不冒充）。
STOP_OBSERVED_FORBIDDEN_CONTACT = "observed_forbidden_contact"
STOP_OBSERVATION_ERROR = "observation_error"

# 相位名到序号：None 视为最前，用于 begin_phase 的向前校验。
_PHASE_INDEX: dict[str, int] = {name: index for index, name in enumerate(PHASES)}

# R1-05 时间合同容差（秒）：绝对下限防止 dt 极小时误判合法步，相对项吸收
# 长时间累积的浮点误差（MuJoCo ``data.time`` 为 double）。
_TIME_TOLERANCE_FLOOR = 1e-9
_TIME_TOLERANCE_RELATIVE = 1e-9


@dataclass(frozen=True)
class ObservedContactEvent:
    """单条保护几何对接触事件（contracts S3 ``event`` 的冻结记录）。

    Attributes:
        physical_step: 真实执行物理步编号（自 0 起）；initial 位形为 ``None``。
        phase: 采样时观测器相位（PHASES 之一；未设置相位时为 ``"unknown"``）。
        sampling_stage: 采样阶段（SAMPLING_STAGES 之一）。
        time_s: 该阶段对应时间（integrator 用 t_before，状态查询用 t_after）。
        geom_names: 保护几何对的 geom 名（无名 geom 为空字符串）。
        min_distance_m: 该 pair 在该阶段内的最小接触距离（米）。
    """

    physical_step: int | None
    phase: str
    sampling_stage: str
    time_s: float
    geom_names: tuple[str, str]
    min_distance_m: float | None

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 安全的 dict（contracts S3 同源快照字段）。

        Returns:
            含 physical_step/phase/sampling_stage/time_s/geom_names/
            min_distance_m 的 dict；``geom_names`` 为长度为 2 的字符串列表。
        """
        return {
            "physical_step": (
                None if self.physical_step is None else int(self.physical_step)
            ),
            "phase": str(self.phase),
            "sampling_stage": str(self.sampling_stage),
            "time_s": float(self.time_s),
            "geom_names": [str(self.geom_names[0]), str(self.geom_names[1])],
            "min_distance_m": (
                None if self.min_distance_m is None else float(self.min_distance_m)
            ),
        }


class ContactObservation:
    """R1D 保护几何对的独立接触观测器（design §1、contracts S1/S3）。

    构造后需由执行环境 :meth:`bind_live_data` 注入只读 live ``MjData``；
    采样只在观察器私有的 ``MjData`` 上计算，live 数据仅被复制、从不被写回。

    Attributes:
        model: 只读 MuJoCo 模型（geom 查询与私有 MjData 构造来源）。
        pairs: 只读 geom ID 对元组（已由 assembly ``_resolve_geom_pairs`` 解析）。
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        pairs: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    ) -> None:
        """创建观测器并分配独立 ``MjData``（不触碰任何 live 状态）。

        Args:
            model: MuJoCo 模型（只读；用于 geom 名解析与私有数据分配）。
            pairs: 保护几何对 ``((geom1_id, geom2_id), ...)``，必须非空且
                ID 位于 ``[0, model.ngeom)``。

        Raises:
            ValueError: pairs 为空、结构不合法或 geom ID 越界。
        """
        self._model = model
        self._pairs = self._validate_pairs(model, pairs)
        # 独立 MjData：所有后置位形查询只写这一份，绝不与 live 数据混用。
        self._data = mujoco.MjData(model)
        self._live_data: Any | None = None

        # 生命周期与证据状态。
        self._phase: str | None = None
        self._initial_checked: bool = False
        self._initial_forbidden_contact: bool | None = None
        self._stop_reason: str | None = None
        self._observation_error: str | None = None
        self._executed_physical_steps: int = 0
        self._violating_physical_steps: set[int] = set()
        self._events: list[ObservedContactEvent] = []
        self._incomplete_reasons: list[str] = []

        # R1-05：物理步/时间边界独立校验状态。绑定 live data 且其暴露有限
        # ``time``、``model.opt.timestep`` 为正时启用严格时间合同（真实执行
        # 路径）；旧式手工替身（无 ``time``）保持按 ``on_step`` 调用次数回退。
        self._time_contract_enabled: bool = False
        self._initial_live_time: float = 0.0
        self._physics_timestep: float = 0.0
        self._last_sample_start_time: float | None = None
        self._last_sample_end_time: float | None = None

    # ------------------------------------------------------------ 只读属性

    @property
    def model(self) -> mujoco.MjModel:
        """只读 MuJoCo 模型。"""
        return self._model

    @property
    def pairs(self) -> tuple[tuple[int, int], ...]:
        """只读保护几何 ID 对（保持装配顺序）。"""
        return self._pairs

    @property
    def phase(self) -> str | None:
        """当前相位；未调用 ``check_initial``/``begin_phase`` 前为 ``None``。"""
        return self._phase

    @property
    def observation_error(self) -> str | None:
        """采样故障描述 ``"{type}: {msg}"``；无故障为 ``None``。"""
        return self._observation_error

    @property
    def stop_reason(self) -> str | None:
        """锁存的观测停止原因；未停止为 ``None``。

        取值仅为 :data:`STOP_OBSERVED_FORBIDDEN_CONTACT`（真实违例）或
        :data:`STOP_OBSERVATION_ERROR`（观测故障）。
        """
        return self._stop_reason

    @property
    def initial_forbidden_contact(self) -> bool | None:
        """初始位形是否违例；未检查为 ``None``。"""
        return self._initial_forbidden_contact

    @property
    def executed_physical_steps(self) -> int:
        """已观测的物理步调用次数（每 ``on_step`` 一次；不含 initial）。

        注意：该值只是观察器被调用的次数，不是独立核实的物理步数。启用严格
        时间合同（绑定 live data 且其暴露 ``time``）时，权威物理步数由
        :meth:`finalize` 用 live ``data.time`` 与初始时间独立计算并写入快照
        ``executed_physical_steps``。
        """
        return self._executed_physical_steps

    @property
    def observed_forbidden_contact_steps(self) -> int:
        """观测到禁止接触的物理步数（按物理步去重，最多每步 +1）。"""
        return len(self._violating_physical_steps)

    @property
    def events(self) -> tuple[ObservedContactEvent, ...]:
        """全部已记录事件（按发生顺序；含诊断性正距离事件）。"""
        return tuple(self._events)

    @property
    def sampling_complete(self) -> bool:
        """采样覆盖是否可判定为完整（无已知漏采/故障/未知步进）。"""
        return not self._collect_incomplete_reasons()

    # ------------------------------------------------------------ 生命周期

    def bind_live_data(self, live_data: Any) -> None:
        """绑定只读 live ``MjData`` 引用（由执行环境在挂接观察器时调用）。

        只保存引用供采样时立即复制（``contact`` 与 ``qpos``），不保存采样结果、
        不写回任何字段；观测器所有后置位形计算仍在其私有 ``MjData`` 上进行。

        R1-05：首次绑定且 live data 暴露有限 ``time``、模型 ``timestep`` 为正
        时，记录初始 live 时间与物理步长，启用严格时间合同（后续 ``on_step``
        的 ``t_before``/``t_after`` 与 live 时钟独立核对，``finalize`` 据此计算
        权威物理步数）。旧式测试替身（无 ``time``）保持调用次数回退。

        Args:
            live_data: live MuJoCo ``MjData``（需具备 ``qpos``/``contact``/
                ``ncon`` 成员；可选 ``time`` 用于严格时间合同）。

        Raises:
            ValueError: ``live_data`` 为空或缺少采样所需成员。
        """
        if live_data is None:
            raise ValueError("bind_live_data 需要非空 live MjData")
        missing = [
            name
            for name in ("qpos", "contact", "ncon")
            if not hasattr(live_data, name)
        ]
        if missing:
            raise ValueError(
                f"live data 缺少采样所需成员 {missing!r}（需为 MuJoCo MjData）"
            )
        # 仅首次绑定初始化时间合同：重复 bind（如 unreachable 路径补挂接）
        # 不得把已采样后的 live 时间误当初始时间。
        if self._live_data is None:
            self._init_time_contract(live_data)
        self._live_data = live_data

    def check_initial(
        self, qpos: np.ndarray, *, time_s: float = 0.0
    ) -> bool:
        """检查 reset 后初始位形是否已有禁止接触（只可调用一次）。

        在观察器私有 ``MjData`` 上写入给定 ``qpos`` 并 ``mj_forward``，扫描
        全部保护几何对；初始检查不计入 ``executed_physical_steps``。违例时
        锁存 ``stop_reason=observed_forbidden_contact``，并记录
        ``phase="initial"``、``physical_step=None`` 的事件（每个违例 pair 一条）。

        Args:
            qpos: 初始广义位置 ``(model.nq,)``。
            time_s: 记录到事件中的初始时间（秒）。

        Returns:
            ``True`` 表示初始位形存在 ``dist <= 0`` 的保护几何对接触。

        Raises:
            RuntimeError: 重复调用（只可调用一次）。
            ValueError: 此前已 ``begin_phase``、qpos 形状不符或含非有限值。
        """
        if self._initial_checked:
            raise RuntimeError(
                "check_initial 只可调用一次（初始位形检查已执行）"
            )
        if self._phase is not None:
            raise ValueError(
                "check_initial 必须发生在任何 begin_phase 之前"
                f"（当前 phase={self._phase!r}）"
            )
        qpos_arr = np.asarray(qpos, dtype=np.float64)
        expected = (int(self._model.nq),)
        if qpos_arr.shape != expected:
            raise ValueError(
                f"初始 qpos 形状应为 {expected}，实际 {qpos_arr.shape}"
            )
        if not bool(np.all(np.isfinite(qpos_arr))):
            raise ValueError("初始 qpos 含非有限值")

        self._initial_checked = True
        self._phase = "initial"
        # 初始检查只做位置相关计算：qvel 清零不影响接触几何。
        self._data.qpos[:] = qpos_arr
        self._data.qvel[:] = 0.0
        mujoco.mj_forward(self._model, self._data)
        contacts = self._scan_contacts(self._data)

        violating_count = 0
        for pair in self._pairs:
            min_distance = self._min_pair_distance(pair, contacts)
            if min_distance is None or min_distance > 0.0:
                continue
            violating_count += 1
            self._events.append(
                self._make_event(
                    physical_step=None,
                    phase="initial",
                    sampling_stage="post_state_query",
                    time_s=float(time_s),
                    pair=pair,
                    min_distance_m=min_distance,
                )
            )
        self._initial_forbidden_contact = violating_count > 0
        if self._initial_forbidden_contact:
            self._stop_reason = STOP_OBSERVED_FORBIDDEN_CONTACT
        return bool(self._initial_forbidden_contact)

    def begin_phase(self, phase: str) -> None:
        """推进观测相位（允许同相重复，允许向前跳过，禁止回退）。

        合法顺序为 ``first_plan_flight → execution → post_hit → recovery``；
        ``None``（尚未开始）视为最前，可直接进入任一向后相位（例如
        first_plan_flight 未启用时 ``execute`` 直接进入 ``execution``）。
        ``initial`` 只能由 :meth:`check_initial` 隐含设置，不可显式进入。

        Args:
            phase: 目标相位（PHASES 之一且不为 ``"initial"``）。

        Raises:
            ValueError: 相位名未知、显式为 ``"initial"`` 或相对当前相位回退。
        """
        if phase not in _PHASE_INDEX:
            raise ValueError(
                f"未知观测相位 {phase!r}（合法值：{PHASES}）"
            )
        if phase == "initial":
            raise ValueError(
                "initial 相位只能由 check_initial 隐含设置，不可显式 begin_phase"
            )
        current_index = -1 if self._phase is None else _PHASE_INDEX[self._phase]
        target_index = _PHASE_INDEX[phase]
        if target_index < current_index:
            raise ValueError(
                f"观测相位不允许回退：{self._phase!r} → {phase!r}"
            )
        self._phase = phase

    def on_step(self, *, t_before: float, t_after: float) -> None:
        """观测一个真实已执行物理步（两阶段采样，异常锁存不抛）。

        Args:
            t_before: 本物理步开始时间（秒，即父 ``step`` 前的 ``data.time``）。
            t_after: 本物理步结束时间（秒，即父 ``step`` 后的 ``data.time``）。

        采样异常不会向外抛：锁存 ``observation_error`` 与
        ``stop_reason="observation_error"``，已采集证据保留，后续调用不再重复
        采样（``executed_physical_steps`` 仍按真实物理步计数）。

        R1-05：采样前先按严格时间合同独立校验本步时间窗口（首个采样须从初始
        live 时间开始、后续须衔接上次采样终点、单步跨度须约等于 ``dt``，
        且 ``t_after`` 须与 live ``data.time`` 一致）。校验只把明确原因写入
        ``incomplete_reasons``，不阻止采样、不丢事件；事件 ``physical_step``
        在严格模式下由时间窗口推导（而非调用序号），因此漏采/重复采样不会
        错位真实物理步编号。
        """
        # 真实物理步计数：父 step 已完整执行，失败采样也如实计数。
        self._executed_physical_steps += 1
        if self._observation_error is not None:
            # 故障已锁存：不再重复采样/重复报错（停止传播由执行层负责）。
            return

        physical_step = self._validate_step_window(
            t_before=t_before, t_after=t_after
        )
        phase = self._phase if self._phase is not None else UNKNOWN
        if self._phase is None:
            # 相位未知说明该步未经受控生命周期包装：覆盖不可判定为完整。
            self._record_incomplete("phase_not_set")

        stage = "integrator_contacts"
        try:
            live_data = self._require_live_data()
            # 阶段 1：积分器接触（mj_step 内位置计算阶段产生，对应 t_before）。
            integrator_contacts = self._copy_integrator_contacts(live_data)
            self._record_stage_events(
                physical_step=physical_step,
                phase=phase,
                stage=stage,
                time_s=float(t_before),
                contacts=integrator_contacts,
            )
            # 阶段 2：步后位形状态查询（私有 MjData + mj_forward，对应 t_after）。
            stage = "post_state_query"
            post_state_contacts = self._query_post_state_contacts()
            self._record_stage_events(
                physical_step=physical_step,
                phase=phase,
                stage=stage,
                time_s=float(t_after),
                contacts=post_state_contacts,
            )
        except Exception as exc:  # noqa: BLE001 - 观测故障必须锁存而非中断回合
            self._latch_observation_error(stage=stage, exc=exc)

    def finalize(
        self,
        *,
        safety_stop_count: int | None,
        emergency_stop_count: int | None,
    ) -> dict[str, Any]:
        """输出 contracts S3 的同源规范化安全证据快照。

        未知值一律 ``None``（不伪造 0）；只要存在已知漏采/故障/未知步进，
        ``sampling_complete=False`` 且 ``incomplete_reasons`` 给出明确原因，
        已观测到的真实违例计数仍保留（S3 允许“已知计数 + 不完整”并存）。

        R1-05：启用严格时间合同时，``executed_physical_steps`` 用 live
        ``data.time`` 与绑定初始时间独立计算（``round((live_t-initial)/dt)``），
        是已执行物理步数的权威值；观察器 ``on_step`` 调用次数与权威值不一致、
        尾部漏采、中间漏采、重复采样、步长/时钟参数不匹配或步内异常都会写入
        ``incomplete_reasons`` 并令 ``sampling_complete=False``。

        Args:
            safety_stop_count: 本回合实际锁存的安全停止次数（0/1）；未知传
                ``None``。
            emergency_stop_count: 规划安全器已制动触发次数；未知传 ``None``。

        Returns:
            含 version/applicability/sampling_complete/executed_physical_steps/
            observed_forbidden_contact_steps/initial_forbidden_contact/
            first_observed_forbidden_contact/events/safety_stop_count/
            emergency_stop_count/incomplete_reasons/observation_error 的 dict。
        """
        reasons = self._collect_incomplete_reasons()
        # R1-05：启用严格时间合同时，用 live ``data.time`` 与绑定初始时间独立
        # 计算已执行物理步数作为权威值；旧式替身（无 live 时钟）回退调用次数。
        authoritative_steps = self._authoritative_physical_steps()
        executed_steps = (
            int(self._executed_physical_steps)
            if authoritative_steps is None
            else int(authoritative_steps)
        )
        return {
            "version": OBSERVATION_VERSION,
            "applicability": APPLICABLE,
            "sampling_complete": not reasons,
            "executed_physical_steps": executed_steps,
            "observed_forbidden_contact_steps": len(self._violating_physical_steps),
            "initial_forbidden_contact": self._initial_forbidden_contact,
            "first_observed_forbidden_contact": self._first_violation_event(),
            "events": [event.to_dict() for event in self._events],
            "safety_stop_count": (
                None if safety_stop_count is None else int(safety_stop_count)
            ),
            "emergency_stop_count": (
                None
                if emergency_stop_count is None
                else int(emergency_stop_count)
            ),
            "incomplete_reasons": reasons,
            "observation_error": self._observation_error,
        }

    @classmethod
    def not_applicable(
        cls,
        *,
        safety_stop_count: int | None = None,
        emergency_stop_count: int | None = None,
    ) -> dict[str, Any]:
        """生成“观测不适用”的规范化安全证据（RM65/旧 fake 路径）。

        观测不适用时不得用空保护对集证明安全：``applicability=not_applicable``，
        观测计数字段一律 ``None``、``events=[]``、``sampling_complete=False``；
        回合级停止计数（``safety_stop_count``/``emergency_stop_count``）按调用方
        已掌握的事实原样透传。

        Args:
            safety_stop_count: 本回合实际锁存的安全停止次数；未知传 ``None``。
            emergency_stop_count: 规划安全器已制动触发次数；未知传 ``None``。

        Returns:
            与 :meth:`finalize` 同键集合的 dict。
        """
        return {
            "version": OBSERVATION_VERSION,
            "applicability": NOT_APPLICABLE,
            "sampling_complete": False,
            "executed_physical_steps": None,
            "observed_forbidden_contact_steps": None,
            "initial_forbidden_contact": None,
            "first_observed_forbidden_contact": None,
            "events": [],
            "safety_stop_count": (
                None if safety_stop_count is None else int(safety_stop_count)
            ),
            "emergency_stop_count": (
                None
                if emergency_stop_count is None
                else int(emergency_stop_count)
            ),
            "incomplete_reasons": [],
            "observation_error": None,
        }

    # ------------------------------------------------------------ 内部采样

    @staticmethod
    def _validate_pairs(
        model: mujoco.MjModel,
        pairs: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    ) -> tuple[tuple[int, int], ...]:
        """校验保护 geom ID 对（非空、二元、ID 在模型范围内）。

        Raises:
            ValueError: 结构非法、为空或 ID 越界。
        """
        if pairs is None:
            raise ValueError("protected pairs 不能为空（至少一对保护几何）")
        try:
            raw_pairs = tuple(tuple(pair) for pair in pairs)
        except TypeError as exc:
            raise ValueError(
                f"protected pairs 必须是 (geom1_id, geom2_id) 序列：{pairs!r}"
            ) from exc
        if not raw_pairs:
            raise ValueError("protected pairs 不能为空（至少一对保护几何）")
        ngeom = int(model.ngeom)
        resolved: list[tuple[int, int]] = []
        for pair in raw_pairs:
            if len(pair) != 2:
                raise ValueError(
                    f"每个保护对必须恰好含 2 个 geom ID，收到 {pair!r}"
                )
            ids: list[int] = []
            for item in pair:
                try:
                    geom_id = int(item)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"保护对 geom ID 必须为整数，收到 {item!r}"
                    ) from exc
                if geom_id < 0 or geom_id >= ngeom:
                    raise ValueError(
                        f"保护对 geom ID {geom_id} 超出模型范围 [0, {ngeom})"
                    )
                ids.append(geom_id)
            resolved.append((ids[0], ids[1]))
        return tuple(resolved)

    def _require_live_data(self) -> Any:
        """返回已绑定的 live data；未绑定时抛 ``RuntimeError``（由调用方锁存）。"""
        if self._live_data is None:
            raise RuntimeError(
                "观测器未绑定 live data（需先 bind_live_data 或经 "
                "ProfileSimEnv.set_contact_observer 挂接）"
            )
        return self._live_data

    # ------------------------------------------------ 时间合同（R1-05）

    def _init_time_contract(self, live_data: Any) -> None:
        """绑定 live data 时初始化严格时间合同状态（无 ``time`` 则回退）。

        旧式测试替身只提供 ``qpos``/``contact``/``ncon`` 而无 ``time``，此时
        保持按 ``on_step`` 调用次数计数的兼容回退；真实 ``MjData`` 暴露有限
        ``time`` 且模型 ``timestep`` 为正时启用严格时间合同。

        Args:
            live_data: 即将绑定的 live ``MjData``（此时尚未写入 ``_live_data``）。
        """
        live_time = getattr(live_data, "time", None)
        try:
            timestep = float(self._model.opt.timestep)
        except (TypeError, ValueError):
            timestep = 0.0
        if live_time is None:
            # 无 live 时钟：兼容旧式手工 on_step 替身（按调用次数计数）。
            return
        try:
            initial_time = float(live_time)
        except (TypeError, ValueError):
            self._record_incomplete("live_data_time_unavailable")
            return
        if (
            not math.isfinite(initial_time)
            or not math.isfinite(timestep)
            or timestep <= 0.0
        ):
            # 时钟或物理步长不可核实：不臆造权威步数，回退调用次数并记录原因。
            self._record_incomplete("live_data_time_unavailable")
            return
        self._time_contract_enabled = True
        self._initial_live_time = initial_time
        self._physics_timestep = timestep
        self._last_sample_start_time = None
        self._last_sample_end_time = initial_time

    def _time_tolerance(self, *values: float) -> float:
        """时间容差（秒）：绝对下限 + 相对项（吸收长回合浮点累积误差）。"""
        scale = abs(self._physics_timestep)
        for value in values:
            scale = max(scale, abs(value))
        return max(_TIME_TOLERANCE_FLOOR, _TIME_TOLERANCE_RELATIVE * scale)

    def _validate_step_window(self, *, t_before: float, t_after: float) -> int:
        """校验本物理步时间窗口，返回用于事件的物理步编号。

        严格模式（live data 暴露 ``time``）下逐项核对：窗口有限且不倒流、
        单步跨度约等于 ``dt``、``t_after`` 与 live ``data.time`` 一致、首个
        采样从初始 live 时间开始、后续采样衔接上次采样终点；重复采样、区间
        重叠/时间回退、中间跳步分别写明确原因。所有异常只记录
        ``incomplete_reasons``，不阻止采样、不丢事件，也不向外抛。

        回退模式（旧式替身无 live 时钟）返回调用序号 - 1，行为与修复前一致。

        Args:
            t_before: 本物理步开始时间（秒）。
            t_after: 本物理步结束时间（秒）。

        Returns:
            事件的 ``physical_step``：严格模式由
            ``round((t_before-initial)/dt)`` 推导（漏采/重复采样不会错位真实
            物理步编号）；回退模式为 ``on_step`` 调用序号 - 1。
        """
        fallback_step = max(0, self._executed_physical_steps - 1)
        if not self._time_contract_enabled:
            return fallback_step

        try:
            t_before_value = float(t_before)
            t_after_value = float(t_after)
        except (TypeError, ValueError):
            self._record_incomplete("sample_time_invalid")
            return fallback_step

        if not (
            math.isfinite(t_before_value) and math.isfinite(t_after_value)
        ):
            self._record_incomplete("sample_time_invalid")
            return fallback_step

        tolerance = self._time_tolerance(t_before_value, t_after_value)

        # 1) 窗口自身合法性：跨度必须为正且约等于一个物理步。
        elapsed = t_after_value - t_before_value
        if elapsed <= 0.0:
            self._record_incomplete("sample_time_regression")
        elif abs(elapsed - self._physics_timestep) > tolerance:
            self._record_incomplete("sample_step_span_mismatch")

        # 2) 与 live 时钟对齐：on_step 的 t_after 必须等于当前 data.time。
        live_time = getattr(self._live_data, "time", None)
        if live_time is not None:
            try:
                live_time_value = float(live_time)
            except (TypeError, ValueError):
                live_time_value = math.nan
            if math.isfinite(live_time_value) and (
                abs(live_time_value - t_after_value) > tolerance
            ):
                self._record_incomplete("sample_time_argument_mismatch")

        # 3) 采样连续性：首步须从初始时间开始，后续须衔接上次采样终点。
        if self._last_sample_start_time is None:
            if abs(t_before_value - self._initial_live_time) > tolerance:
                self._record_incomplete("first_sample_time_mismatch")
        else:
            expected_start = self._last_sample_end_time
            if expected_start is None:  # pragma: no cover - 状态自洽保护
                expected_start = self._initial_live_time
            if abs(t_before_value - expected_start) <= tolerance:
                pass  # 正常衔接
            elif abs(
                t_before_value - (expected_start - self._physics_timestep)
            ) <= tolerance:
                self._record_incomplete("sample_time_duplicate")
            elif t_before_value < expected_start - tolerance:
                self._record_incomplete("sample_time_overlap")
            else:
                self._record_incomplete("sample_time_gap")

        # 4) 维护已采样区间上界：重复/回退采样不得把上界推后。
        if self._last_sample_start_time is None or (
            self._last_sample_end_time is not None
            and t_after_value > self._last_sample_end_time
        ):
            self._last_sample_end_time = t_after_value
            self._last_sample_start_time = t_before_value

        step = round(
            (t_before_value - self._initial_live_time)
            / self._physics_timestep
        )
        return max(0, step)

    def _live_clock_progress(self) -> tuple[float, float] | None:
        """返回 ``(live_time, raw_steps)``；未启用合同或时钟不可用返回 ``None``。"""
        if not self._time_contract_enabled or self._live_data is None:
            return None
        try:
            live_time_value = float(self._live_data.time)
        except (AttributeError, TypeError, ValueError):
            return None
        if not math.isfinite(live_time_value):
            return None
        raw_steps = (
            live_time_value - self._initial_live_time
        ) / self._physics_timestep
        return live_time_value, raw_steps

    def _authoritative_physical_steps(self) -> int | None:
        """用 live ``data.time`` 独立计算已执行物理步数（不启用合同返回 ``None``）。"""
        progress = self._live_clock_progress()
        if progress is None:
            return None
        _, raw_steps = progress
        return max(0, round(raw_steps))

    def _collect_time_contract_reasons(self) -> list[str]:
        """独立核对 live 时钟推进与采样覆盖，返回时间合同不完整原因。"""
        if not self._time_contract_enabled:
            return []
        progress = self._live_clock_progress()
        if progress is None:
            return ["live_data_time_unavailable"]
        live_time_value, raw_steps = progress
        reasons: list[str] = []
        rounded_steps = round(raw_steps)
        step_tolerance = max(
            _TIME_TOLERANCE_FLOOR,
            _TIME_TOLERANCE_RELATIVE * max(1.0, abs(raw_steps)),
        )
        if abs(raw_steps - rounded_steps) > step_tolerance:
            reasons.append("live_time_not_step_aligned")
        if max(0, rounded_steps) != self._executed_physical_steps:
            # 观察器调用次数与 live 时钟权威步数不一致：存在漏采或重复采样。
            reasons.append("sample_count_mismatch")
        half_step = 0.5 * self._physics_timestep
        if self._last_sample_end_time is None:
            if live_time_value > self._initial_live_time + half_step:
                reasons.append("tail_not_sampled")
        elif live_time_value > self._last_sample_end_time + half_step:
            # 最后一次采样之后 live data 仍在推进：尾部漏采。
            reasons.append("tail_not_sampled")
        return reasons

    def _copy_integrator_contacts(
        self, live_data: Any
    ) -> list[tuple[int, int, float]]:
        """复制 live ``data.contact[:ncon]`` 为 (geom1, geom2, dist) 列表。

        Raises:
            ValueError: 接触数量、geom ID 或距离数据损坏（非有限/越界）。
        """
        ncon = int(live_data.ncon)
        if ncon < 0:
            raise ValueError(f"live data.ncon 非法：{ncon}")
        contacts: list[tuple[int, int, float]] = []
        for index in range(ncon):
            contact = live_data.contact[index]
            contacts.append(self._normalize_contact(contact))
        return contacts

    def _query_post_state_contacts(self) -> list[tuple[int, int, float]]:
        """把 live qpos 复制进私有 MjData，``mj_forward`` 后扫描接触。

        只做位置相关计算（qvel 不参与接触几何），因此私有数据 qvel 清零；
        live 数据只读复制，不被写回。

        Raises:
            ValueError: live qpos 形状不符或非有限值。
        """
        live_data = self._require_live_data()
        qpos = np.array(live_data.qpos, dtype=np.float64, copy=True)
        expected = (int(self._model.nq),)
        if qpos.shape != expected:
            raise ValueError(
                f"live qpos 形状应为 {expected}，实际 {qpos.shape}"
            )
        if not bool(np.all(np.isfinite(qpos))):
            raise ValueError("live qpos 含非有限值")
        self._data.qpos[:] = qpos
        self._data.qvel[:] = 0.0
        mujoco.mj_forward(self._model, self._data)
        return self._scan_contacts(self._data)

    def _scan_contacts(
        self, data: mujoco.MjData
    ) -> list[tuple[int, int, float]]:
        """扫描给定 MjData 的全部接触为 (geom1, geom2, dist) 列表。

        Raises:
            ValueError: geom ID 越界或距离非有限（数据损坏）。
        """
        ncon = int(data.ncon)
        if ncon < 0:
            raise ValueError(f"data.ncon 非法：{ncon}")
        contacts: list[tuple[int, int, float]] = []
        for index in range(ncon):
            contacts.append(self._normalize_contact(data.contact[index]))
        return contacts

    def _normalize_contact(self, contact: Any) -> tuple[int, int, float]:
        """规范化并校验单条 MuJoCo 接触记录。

        Raises:
            ValueError: geom ID 越界或距离非有限（接触数据损坏）。
        """
        geom1 = int(contact.geom1)
        geom2 = int(contact.geom2)
        distance = float(contact.dist)
        ngeom = int(self._model.ngeom)
        for geom_id in (geom1, geom2):
            if geom_id < 0 or geom_id >= ngeom:
                raise ValueError(
                    f"接触 geom ID {geom_id} 超出模型范围 [0, {ngeom})"
                )
        if not np.isfinite(distance):
            raise ValueError(f"接触距离非有限：{distance!r}")
        return geom1, geom2, distance

    @staticmethod
    def _pair_matches(pair: tuple[int, int], geom1: int, geom2: int) -> bool:
        """判断 MuJoCo 接触 (geom1, geom2) 是否命中无序保护对。"""
        first, second = pair
        return (geom1 == first and geom2 == second) or (
            geom1 == second and geom2 == first
        )

    def _min_pair_distance(
        self, pair: tuple[int, int], contacts: list[tuple[int, int, float]]
    ) -> float | None:
        """返回该保护对在给定接触集合中的最小距离；未接触为 ``None``。"""
        min_distance: float | None = None
        for geom1, geom2, distance in contacts:
            if not self._pair_matches(pair, geom1, geom2):
                continue
            if min_distance is None or distance < min_distance:
                min_distance = distance
        return min_distance

    def _record_stage_events(
        self,
        *,
        physical_step: int,
        phase: str,
        stage: str,
        time_s: float,
        contacts: list[tuple[int, int, float]],
    ) -> None:
        """按“每物理步 × 每 pair × 每阶段至多一条”记录事件并累计违例步。"""
        for pair in self._pairs:
            min_distance = self._min_pair_distance(pair, contacts)
            if min_distance is None:
                continue
            self._events.append(
                self._make_event(
                    physical_step=physical_step,
                    phase=phase,
                    sampling_stage=stage,
                    time_s=time_s,
                    pair=pair,
                    min_distance_m=min_distance,
                )
            )
            # 违例按物理步去重：同一步多对/两阶段都违例也只计 1 步。
            if min_distance <= 0.0:
                self._violating_physical_steps.add(physical_step)
                # contracts S4：实际违例必须锁存 observed_forbidden_contact，
                # 供执行层（SimComponent.execution_stop_reason）逐物理步检查。
                # 观测故障优先级更高：已锁存 observation_error 时不覆盖。
                if self._stop_reason is None:
                    self._stop_reason = STOP_OBSERVED_FORBIDDEN_CONTACT

    def _make_event(
        self,
        *,
        physical_step: int | None,
        phase: str,
        sampling_stage: str,
        time_s: float,
        pair: tuple[int, int],
        min_distance_m: float,
    ) -> ObservedContactEvent:
        """构造事件（geom 名从只读模型解析，无名 geom 为空字符串）。"""
        geom_names: tuple[str, str] = (
            str(self._model.geom(pair[0]).name),
            str(self._model.geom(pair[1]).name),
        )
        return ObservedContactEvent(
            physical_step=physical_step,
            phase=phase,
            sampling_stage=sampling_stage,
            time_s=float(time_s),
            geom_names=geom_names,
            min_distance_m=float(min_distance_m),
        )

    # ------------------------------------------------------------ 故障/完整性

    def _latch_observation_error(self, *, stage: str, exc: Exception) -> None:
        """锁存观测故障：写 observation_error/stop_reason/不完整原因，不抛。"""
        error = f"{type(exc).__name__}: {exc}"
        self._observation_error = error
        # 观测故障停止执行；真实违例证据（此前事件/计数）保留，不冒充故障。
        self._stop_reason = STOP_OBSERVATION_ERROR
        self._record_incomplete(f"sampling_error:{stage}")
        logger.exception(
            "接触观测采样异常（stage=%s，已锁存并结构化停止）：%s",
            stage,
            error,
        )

    def _record_incomplete(self, reason: str) -> None:
        """追加不完整原因（同一原因只记一次）。"""
        if reason not in self._incomplete_reasons:
            self._incomplete_reasons.append(reason)

    def _collect_incomplete_reasons(self) -> list[str]:
        """汇总当前可判定的不完整原因（未知值不伪造覆盖）。

        判据来自观察器可核实的事实：采样故障、live data 未绑定、initial
        检查缺失、相位未知/只停在 initial 却已有执行步；启用严格时间合同时
        再独立核对 live ``data.time`` 与采样记录——观察次数与权威物理步数
        不一致（漏采/重复采样）、尾部未采样、live 时间非整步对齐、时钟不可用
        都写入明确原因。已知原因之外不臆造 ``sampling_complete``。
        """
        reasons = list(self._incomplete_reasons)
        if self._live_data is None and "live_data_not_bound" not in reasons:
            reasons.append("live_data_not_bound")
        if not self._initial_checked and "initial_check_missing" not in reasons:
            reasons.append("initial_check_missing")
        if (
            self._executed_physical_steps > 0
            and self._phase == "initial"
            and "phase_transition_missing" not in reasons
        ):
            reasons.append("phase_transition_missing")
        if self._observation_error is not None and not any(
            reason.startswith("sampling_error:") for reason in reasons
        ):
            reasons.append("sampling_error:unknown_stage")
        # R1-05：live 时钟独立校验结果（去重后追加）。
        for reason in self._collect_time_contract_reasons():
            if reason not in reasons:
                reasons.append(reason)
        return reasons

    def _first_violation_event(self) -> dict[str, Any] | None:
        """返回执行步中的首条违例事件 dict（排除 initial 与正距离诊断）。"""
        for event in self._events:
            if event.physical_step is None:
                continue
            if event.min_distance_m is not None and event.min_distance_m <= 0.0:
                return event.to_dict()
        return None


def build_contact_observer(
    model: mujoco.MjModel,
    pairs: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> ContactObservation:
    """为已解析的保护几何 ID 对构造观测器（assembly R1D 分支唯一入口）。

    观测器构造后仍需由执行环境挂接并绑定 live data：装配侧的固定顺序是
    ``observer = build_contact_observer(execution.model, pairs)`` →
    ``execution.set_contact_observer(observer)`` →
    ``observer.check_initial(np.array(execution.data.qpos, copy=True))``。

    Args:
        model: MuJoCo 执行模型（只读）。
        pairs: 已经 ``_resolve_geom_pairs`` 解析的 geom ID 对，必须非空。

    Returns:
        :class:`ContactObservation`（尚未绑定 live data）。

    Raises:
        ValueError: pairs 为空或结构/ID 非法。
    """
    if pairs is None or len(tuple(pairs)) == 0:
        raise ValueError(
            "build_contact_observer 需要非空 protected pairs（禁止用空集证明安全）"
        )
    return ContactObservation(model, pairs)


# 设计文档以 ``ContactObserver`` 指代观测器协议；实现即 ContactObservation，
# 保留别名便于类型注解与既有计划文字对照（同一对象，不产生第二份实现）。
ContactObserver = ContactObservation


__all__ = [
    "APPLICABLE",
    "NOT_APPLICABLE",
    "OBSERVATION_VERSION",
    "PHASES",
    "SAMPLING_STAGES",
    "STOP_OBSERVATION_ERROR",
    "STOP_OBSERVED_FORBIDDEN_CONTACT",
    "UNKNOWN",
    "ContactObservation",
    "ContactObserver",
    "ObservedContactEvent",
    "build_contact_observer",
]
