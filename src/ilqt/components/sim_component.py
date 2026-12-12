"""仿真执行+诊断一体化组件（共享模块）。

从 ``scripts/rm65_mpc_v12.py`` 的 ``_V12SimComponent`` 提取为共享模块，
供 V12 / V11 等脚本复用，实现 ``ExecutorComponent`` Protocol。

Task 3.9 起按 ``SimExecutionEnv`` 协议（见 protocols.py）而非 RM65Env
具体类型消费环境：RM65Env（旧路径）与 ProfileSimEnv（R1D 路径）走同一
执行组件。R1D 通过可选接触 ID 配置（``ball_geom_id`` +
``racket_geom_ids``，来自 3.2 场景解析）启用按 geom ID 的接触判定；
缺省不传则保持旧 geom 名子串路径，RM65 行为逐字不变。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from src.ilqt.components.execution_physics import (
    ACTIVE_HIT_FACE_SPEED_THRESHOLD as _EXEC_ACTIVE_SPEED_THRESHOLD,
)
from src.ilqt.components.execution_physics import (
    REBOUND_RESTITUTION,
    ExecutionPhysicsFacts,
    collision_gate_enabled,
    compute_rebound_velocity,
    contact_face_speed,
    gravity_feedforward,
    is_ball_racket_contact,
    refresh_kinematic_queries,
)
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.step_context import ExecutionTarget
from src.ilqt.tube_types import HittingTube, TubeConfig

if TYPE_CHECKING:
    from src.ilqt.components.protocols import SimExecutionEnv

logger = logging.getLogger(__name__)

# 主动命中判定的拍面速度阈值 [m/s]（接触时拍速 > 该值为主动击球，
# ≤ 为被动接触；V11 约定，R1D 复用同一阈值）
ACTIVE_HIT_FACE_SPEED_THRESHOLD = _EXEC_ACTIVE_SPEED_THRESHOLD

#: ``execute_unplanned`` 允许的控制来源（显式 timing 的 WAIT/停止/失败相位）。
UNPLANNED_CONTROL_SOURCES: tuple[str, ...] = (
    "startup_hold",
    "policy_stop",
    "planner_failure",
)

# 球-拍接近门控的 V12 缺省几何（RM65 旧路径逐字保持；R1D 由
# bundle.racket / 场景参数注入覆盖，见 Task 5 brief §4.5）
DEFAULT_BALL_RADIUS = 0.033
DEFAULT_RACKET_RADIUS = 0.12
DEFAULT_PROXIMITY_MARGIN = 0.03

# 命中口径规则标识（T6：写入指标/产物，便于跨机器人对照与审计）
LEGACY_HIT_RULE = "first_ball_racket_contact_in_collision_window"
PHYSICAL_HIT_RULE = "first_physical_face_contact_face_speed_0p3"

# MuJoCo 关节传动类型编号（``mjtTrn.mjTRN_JOINT``）；模型替身不含该字段时跳过
# 传动类型检查，避免为了取 dof 地址而在本模块 import mujoco。
_MJ_TRN_JOINT = 0


def _coerce_active_dof_indices(
    raw: Any,
    *,
    source: str,
) -> tuple[int, ...]:
    """把地址事实规范为整数元组，拒绝非整数/布尔值（不静默截断）。

    Args:
        raw: dof 地址序列（显式参数或绑定属性）。
        source: 来源说明，用于错误信息定位。

    Returns:
        整数 dof 地址元组，保持传入顺序（绑定顺序可能不是升序）。

    Raises:
        ValueError: 序列含布尔值或非整数元素。
    """
    parsed: list[int] = []
    for value in raw:
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, np.integer)
        ):
            raise ValueError(  # noqa: TRY004 - PT-R1-01 合同：地址校验统一 ValueError
                f"{source} 含非整数 dof 地址 {value!r}"
                f"（类型 {type(value).__name__}）：主动关节地址必须是整数索引"
            )
        parsed.append(int(value))
    return tuple(parsed)


def _model_actuated_dof_indices(
    model: Any,
    *,
    nu: int,
) -> tuple[int, ...]:
    """从执行模型前 ``nu`` 个关节传动执行器解析主动 dof 地址。

    真实 RM65 模型的右臂 6 个执行器在前（地址 0..5，与旧前缀一致）；
    R1D 单臂执行模型只有 7 个关节执行器，且球自由关节 dof 在前，主动
    关节为 6..12（非前缀）。解析只依据 ``actuator_trnid`` /
    ``actuator_trntype`` / ``jnt_dofadr``，不假设连续前缀。

    Args:
        model: MuJoCo MjModel（调用方保证 ``actuator_trnid`` 与
            ``jnt_dofadr`` 同时存在）。
        nu: 执行环境控制维数。

    Returns:
        主动关节 dof 地址元组（执行器顺序，长度 ``nu``）。

    Raises:
        ValueError: 执行器数不足、执行器非关节传动或关节地址非法。
    """
    trnid = np.asarray(model.actuator_trnid)
    jnt_dofadr = np.asarray(model.jnt_dofadr)
    trntype = getattr(model, "actuator_trntype", None)
    njnt = int(getattr(model, "njnt", 0) or 0)
    model_nu = getattr(model, "nu", None)
    if isinstance(model_nu, (int, np.integer)) and int(model_nu) < nu:
        raise ValueError(
            f"执行模型执行器数 nu={int(model_nu)} 少于执行环境 NU={nu}，"
            "无法从模型事实确定主动关节 dof 地址"
        )
    if trnid.shape[0] < nu:
        raise ValueError(
            f"执行模型 actuator_trnid 行数 {trnid.shape[0]} 少于执行环境 "
            f"NU={nu}，无法从模型事实确定主动关节 dof 地址"
        )
    indices: list[int] = []
    for actuator in range(nu):
        if trntype is not None and int(trntype[actuator]) != _MJ_TRN_JOINT:
            raise ValueError(
                f"执行器 {actuator} 不是关节传动"
                f"（actuator_trntype={int(trntype[actuator])}），"
                "无法确定主动 dof 地址"
            )
        joint = int(trnid[actuator][0])
        if joint < 0 or joint >= int(jnt_dofadr.shape[0]):
            raise ValueError(f"执行器 {actuator} 的关节地址非法：{joint}")
        if njnt > 0 and joint >= njnt:
            raise ValueError(
                f"执行器 {actuator} 的关节地址越界（njnt={njnt}）：{joint}"
            )
        indices.append(int(jnt_dofadr[joint]))
    return tuple(indices)


def _validate_active_dof_indices(
    indices: tuple[int, ...],
    *,
    nu: int,
    nv: int,
    actuated_dofs: frozenset[int] | None = None,
) -> tuple[int, ...]:
    """校验主动关节 dof 地址（长度/重复/范围/是否执行器驱动 dof）。

    Args:
        indices: 主动关节在广义速度/力向量中的 dof 地址（绑定顺序）。
        nu: 执行环境控制维数。
        nv: 执行模型广义速度维数；``0`` 表示未知（仅做长度/重复检查）。
        actuated_dofs: 模型执行器驱动的 dof 集合；提供时拒绝指向球自由
            关节或其他非执行器 dof 的地址（``None`` 表示模型事实不可用）。

    Returns:
        原样返回校验通过的地址元组（保留传入顺序，不强制升序）。

    Raises:
        ValueError: 长度与 ``nu`` 不符、地址重复、为负、越界或不是执行器
            驱动的关节 dof。
    """
    if len(indices) != nu:
        raise ValueError(
            f"主动关节 dof 地址长度 {len(indices)} 与 NU={nu} 不符：{indices}"
        )
    if len(set(indices)) != len(indices):
        raise ValueError(f"主动关节 dof 地址存在重复：{indices}")
    negative = [index for index in indices if index < 0]
    if negative:
        raise ValueError(f"主动关节 dof 地址不得为负：{negative}")
    if nv > 0:
        out_of_range = [index for index in indices if index >= nv]
        if out_of_range:
            raise ValueError(
                f"主动关节 dof 地址越界（nv={nv}）：{out_of_range}"
            )
    if actuated_dofs is not None:
        non_actuated = [
            index for index in indices if index not in actuated_dofs
        ]
        if non_actuated:
            raise ValueError(
                f"主动关节 dof 地址 {non_actuated} 不是执行器驱动的关节 "
                "dof（可能指向球自由关节或非主动关节）；"
                f"模型主动 dof={sorted(actuated_dofs)}，收到 {indices}"
            )
    return indices


def _resolve_active_dof_indices(
    env: SimExecutionEnv,
    *,
    nu: int,
    explicit: tuple[int, ...] | None,
) -> tuple[int, ...]:
    """确定主动关节在广义速度/力向量中的 dof 地址（唯一解析入口）。

    解析顺序（PT-R1-01：真实执行环境必须按绑定/模型取地址，不得假设
    主动关节位于 ``[:nu]`` 连续前缀）：

    1. 调用方显式传入（V12 assembly 从 ``bundle.active_dof_indices`` 注入）；
    2. 环境绑定属性 ``env.binding.qvel_indices``（``BoundRobotEnv`` 路径）；
    3. 执行模型前 ``nu`` 个关节传动执行器的 ``jnt_dofadr`` 目标。

    三者均不可用时**拒绝构造**：生产实现不得为轻量测试替身猜测
    ``[:nu]`` 前缀地址；测试替身应显式注入地址，或使用真实绑定/模型
    事实。地址只校验、不重排：绑定顺序（可非升序、非连续）原样保留，
    保证按地址取力与既有科学行为一致。

    Args:
        env: 仿真执行环境。
        nu: 执行环境控制维数。
        explicit: 调用方显式传入的 dof 地址；``None`` 表示未提供。

    Returns:
        主动关节 dof 地址元组（长度 ``nu``，绑定顺序）。

    Raises:
        ValueError: 无法确定地址（缺显式/绑定/模型事实）、模型事实不完整，
            或地址长度/类型/重复/范围/非执行器 dof 非法。
    """
    model = getattr(env, "model", None)
    nv = 0
    model_nv = getattr(model, "nv", None)
    if isinstance(model_nv, (int, np.integer)) and int(model_nv) > 0:
        nv = int(model_nv)
    trnid = getattr(model, "actuator_trnid", None)
    jnt_dofadr = getattr(model, "jnt_dofadr", None)
    has_model_facts = trnid is not None and jnt_dofadr is not None
    if has_model_facts:
        model_indices = _model_actuated_dof_indices(model, nu=nu)
        actuated_dofs: frozenset[int] | None = frozenset(model_indices)
    else:
        model_indices = None
        actuated_dofs = None
        if trnid is not None or jnt_dofadr is not None:
            raise ValueError(
                f"{type(env).__name__} 的模型事实不完整"
                "（actuator_trnid 与 jnt_dofadr 必须同时存在），"
                "无法确定主动关节 dof 地址"
            )
    if explicit is not None:
        return _validate_active_dof_indices(
            _coerce_active_dof_indices(
                explicit, source="显式 active_dof_indices",
            ),
            nu=nu,
            nv=nv,
            actuated_dofs=actuated_dofs,
        )
    binding = getattr(env, "binding", None)
    binding_qvel = (
        getattr(binding, "qvel_indices", None) if binding is not None else None
    )
    if binding_qvel is not None and len(binding_qvel) > 0:
        return _validate_active_dof_indices(
            _coerce_active_dof_indices(
                binding_qvel, source="env.binding.qvel_indices",
            ),
            nu=nu,
            nv=nv,
            actuated_dofs=actuated_dofs,
        )
    if model_indices is not None:
        return _validate_active_dof_indices(
            model_indices, nu=nu, nv=nv,
        )
    raise ValueError(
        f"无法确定主动关节 dof 地址：{type(env).__name__} 既没有显式传入的 "
        "active_dof_indices，也没有真实绑定（binding.qvel_indices）或可验证"
        "的 MuJoCo 模型事实（model.actuator_trnid + model.jnt_dofadr）。"
        "生产实现禁止按 [:nu] 前缀猜测地址；请从真实 V12/R1D bundle 注入 "
        "bundle.active_dof_indices，或使用具备真实绑定/模型事实的执行环境。"
    )


@dataclass(frozen=True)
class ContactEvent:
    """一个球—拍接触事件（同一物理步采集，含正距离接近事件）。

    字段与 T6 契约逐字一致：``step`` / ``time_s`` 为该物理步（``step *
    dt``）；``distance_m`` 直接取 MuJoCo ``contact.dist``（正值为接近
    margin，负值为真实穿透）；``physical_contact`` 仅在 ``dist <= 0`` 时
    为 True；``face_speed_m_s`` 取**同一物理步**的拍面/末端速度；命中
    分类按拍面 + 物理接触 + 速度阈值（0.3 m/s）判定。
    """

    step: int
    time_s: float
    ball_geom_name: str
    other_geom_name: str
    surface_kind: str
    distance_m: float
    face_speed_m_s: float
    physical_contact: bool
    hit_type: str

    def to_dict(self) -> dict[str, object]:
        """返回 JSON 可序列化的字段字典（键名与契约一致）。"""
        return {
            "step": int(self.step),
            "time_s": float(self.time_s),
            "ball_geom_name": self.ball_geom_name,
            "other_geom_name": self.other_geom_name,
            "surface_kind": self.surface_kind,
            "distance_m": float(self.distance_m),
            "face_speed_m_s": float(self.face_speed_m_s),
            "physical_contact": bool(self.physical_contact),
            "hit_type": self.hit_type,
        }


@dataclass(frozen=True)
class PostHitStepResult:
    """击球后保持阶段单步物理推进与同刻观测快照。

    由 :meth:`SimComponent.execute_post_hit_step` 返回：所有字段都是该
    物理步完成后的只读副本，调用方无需再查询执行环境即可写入轨迹记录。

    Attributes:
        arm_state: 本物理步末的完整臂状态 ``[q, qdot]``，形状 ``(2n,)``。
        ball_pos: 本物理步末球位置，形状 ``(3,)``。
        ball_vel: 本物理步末球速度，形状 ``(3,)``；球速观测故障时为
            ``NaN`` 占位，并同时提供 ``observation_error``。
        tcp_pos: 运动学刷新后的当步最新拍面中心位置，形状 ``(3,)``
            （与主段"先刷新、再记录"口径一致，不滞后一步）。
        observation_error: 球速观测故障说明；无故障时为 ``None``。
    """

    arm_state: np.ndarray
    ball_pos: np.ndarray
    ball_vel: np.ndarray
    tcp_pos: np.ndarray
    observation_error: str | None = None


def classify_surface_kind(geom_name: str) -> str:
    """按拍 geom 名称判定接触面类型。

    Args:
        geom_name: 球拍侧 geom 名称（如 ``r_racket_face`` /
            ``racket_frame`` / ``racket_handle``）。

    Returns:
        ``"face"`` / ``"frame"`` / ``"handle"`` / ``"other"``。
    """
    name = str(geom_name).lower()
    if "face" in name:
        return "face"
    if "frame" in name or "throat" in name:
        return "frame"
    if "handle" in name:
        return "handle"
    return "other"


def classify_contact_hit_type(
    surface_kind: str,
    physical_contact: bool,
    face_speed_m_s: float,
) -> str:
    """按接触面/物理接触/拍速分类单个事件命中类型。

    Args:
        surface_kind: 接触面类型（见 :func:`classify_surface_kind`）。
        physical_contact: 是否为真实物理接触（``dist <= 0``）。
        face_speed_m_s: 同一物理步的拍面速度 [m/s]。

    Returns:
        ``"active"``（拍面真实接触且拍速 > 0.3）、``"passive"``（拍面
        真实接触但拍速 ≤ 0.3）或 ``"miss"``。
    """
    if surface_kind == "face" and physical_contact:
        if float(face_speed_m_s) > ACTIVE_HIT_FACE_SPEED_THRESHOLD:
            return "active"
        return "passive"
    return "miss"



def _hold_control_for(
    arm_state: np.ndarray,
    *,
    q_hold: np.ndarray,
    is_position_mode: bool,
    control_range: Any,
) -> np.ndarray:
    """等待/首次飞行保持控制律（唯一实现，供两条执行路径共用）。

    R1-12：本函数是等待/发球前保持律的唯一实现，禁止在调用方复制同一
    PD/裁剪公式；位置模式直接保持冻结的 ``q_hold``，力矩模式使用同一
    ``100*(q_ref-q) - 10*qdot`` 增益并裁剪到 ``ctrl_range``。

    Args:
        arm_state: 当前完整臂状态 ``[q, qdot]``，形状 ``(2*nq,)``。
        q_hold: 进入等待相位时冻结的保持目标关节角，形状 ``(nq,)``。
        is_position_mode: 执行环境是否为位置模式。
        control_range: 执行环境控制范围 ``(nu, 2)``。

    Returns:
        未经安全滤波的保持控制，形状 ``(nu,)``。
    """
    q_ref = np.asarray(q_hold, dtype=np.float64).ravel()
    if is_position_mode:
        return q_ref.copy()
    arm = np.asarray(arm_state, dtype=np.float64).ravel()
    ctrl_range = np.asarray(control_range, dtype=np.float64)
    return np.clip(
        100.0 * (q_ref - arm[: q_ref.size]) - 10.0 * arm[q_ref.size :],
        ctrl_range[:, 0],
        ctrl_range[:, 1],
    )


class SimComponent:
    """仿真执行+诊断一体化组件（实现 Executor + Diagnostics Protocol）。

    封装 V11 主循环中 step_full 前后的所有仿真专属逻辑：

      - PRE-step 诊断（distances / normal_align / ball_near / tube_ready）
      - 碰撞窗口管理（set_arm_collision）
      - 前向物理步进（step_full）
      - X 平面墙执行层锁存停止（仅 RM65：``x_wall_enabled`` 且
        ``hard_x_body_ids`` 非空时；越界只锁存
        ``execution_stop_reason="x_wall_violation"``，不做 PD 推回，
        一个逻辑步只推进一次 dt；R1D 两参数缺省即完全跳过）
      - 接触检测 + 弹性反弹
      - 执行层指标累积（max_qdot / max_tcp / max_face）
      - history 记录（X / U / ball_pos / ball_vel / tcp_speed / tau）

    对齐 V11 ``rm65_mpc_v11.py`` 1428-2123 行的逐步仿真逻辑。
    """

    def __init__(
        self,
        env: SimExecutionEnv,
        robot_limits: RobotLimits,
        init_q: np.ndarray,
        is_position_mode: bool,
        hard_x_body_ids: list[int],
        initial_hitting_tube: HittingTube | None,
        tube_cfg: TubeConfig,
        dt: float,
        always_collision: bool = False,
        ball_geom_id: int | None = None,
        racket_geom_ids: tuple[int, ...] | None = None,
        ball_radius: float = DEFAULT_BALL_RADIUS,
        racket_radius: float = DEFAULT_RACKET_RADIUS,
        proximity_margin: float = DEFAULT_PROXIMITY_MARGIN,
        active_dof_indices: tuple[int, ...] | None = None,
        *,
        x_wall_limit: float | None = None,
        x_wall_enabled: bool = False,
    ) -> None:
        """初始化仿真组件。

        Args:
            env: 仿真执行环境（RM65Env / ProfileSimEnv，按
                ``SimExecutionEnv`` 协议消费）。
            robot_limits: 关节约束参数。
            init_q: 初始关节角度（PD 推回用）。
            is_position_mode: 位置模式标志。
            hard_x_body_ids: X 平面墙刚体 IDs（R1D 传空列表/墙关闭时完全
                跳过 X 墙检查，避免一个逻辑步额外 step_full 推进两次）。
            initial_hitting_tube: 初始候选窗口（tube_ready 诊断用）。
            tube_cfg: Tube 配置。
            dt: 仿真时间步长。
            always_collision: 击球前球-拍碰撞常开（chat14 碰撞窗口验证，
                绕过 k_hit/距离窗口判定，仅批量验证实验用）。
            ball_geom_id: 球碰撞 geom id（R1D 按解析 ID 判定接触；
                须与 racket_geom_ids 同时提供或同时缺省）。
            racket_geom_ids: 拍碰撞 geom id 元组（3.2 场景解析结果）。
            ball_radius: 球半径 [m]（球-拍接近门控；缺省为 V12 RM65 旧值
                0.033，R1D 由场景参数提供）。
            racket_radius: 球拍等效半径 [m]（缺省 0.12 保持 RM65 旧判据；
                R1D 由 ``bundle.racket.face_semi_axes`` 提供）。
            proximity_margin: 接近门控余量 [m]（缺省 0.03 保持 RM65 旧判据）。
            active_dof_indices: 主动关节在广义速度/力向量中的 dof 地址
                （绑定顺序，PT-R1-01）。V12 assembly 从
                ``bundle.active_dof_indices`` 显式注入；缺省时依次从
                ``env.binding.qvel_indices``、执行模型关节传动目标推导，
                不得假设主动关节位于 ``[:nu]`` 连续前缀（R1D 球自由关节
                dof 0..5 在前）。三者均缺失时拒绝构造，不回退前缀猜测；
                非法地址（长度/类型/负值/越界/重复/指向球自由关节）拒绝。
            x_wall_limit: 世界坐标系 X 平面墙阈值 [m]（C-003/C-008）。
                启用时越界判定为 ``env.data.xpos[bid, 0] > x_wall_limit``；
                缺省 ``None`` 且未启用时完全不检查。
            x_wall_enabled: 是否启用执行层 X 墙锁存停止。缺省 ``False``
                保持旧行为（不检查、不停止）；R1D 装配不传即无墙。

        Raises:
            ValueError: ball_geom_id 与 racket_geom_ids 只提供其一
                （接触 ID 配置不完整，不得静默退回子串猜测）；或
                无法确定主动关节 dof 地址（缺显式/绑定/模型事实、模型
                事实不完整），或 active_dof_indices 非法；或
                ``x_wall_enabled=True`` 时 ``x_wall_limit`` 非有限值
                （不得静默退回硬编码阈值或无检查）。
        """
        if (ball_geom_id is None) != (racket_geom_ids is None):
            raise ValueError(
                "接触 ID 配置不完整：ball_geom_id 与 racket_geom_ids 必须"
                "同时提供（R1D 按解析 geom ID 判定）或同时缺省"
                "（旧 RM65 geom 名子串路径）"
            )
        if x_wall_enabled and (
            x_wall_limit is None or not np.isfinite(float(x_wall_limit))
        ):
            raise ValueError(
                "x_wall_enabled=True 时必须提供有限 x_wall_limit，收到 "
                f"{x_wall_limit!r}"
            )
        self._env = env
        self._limits = robot_limits
        self._init_q = init_q
        self._is_position_mode = is_position_mode
        self._hard_x_body_ids = hard_x_body_ids
        # C-003/C-008：执行层 X 墙（锁存停止，不做 PD 推回）
        self._x_wall_enabled = bool(x_wall_enabled)
        self._x_wall_limit = (
            None if x_wall_limit is None else float(x_wall_limit)
        )
        self._execution_stop_reason: str | None = None
        self._initial_tube = initial_hitting_tube
        # timed 首输入入口是否已调用过：允许一次真实交付（含首次显式
        # ``None``）；构造阶段已提供非空 Tube 时禁止再用该入口覆盖。
        self._initial_tube_install_called: bool = False
        self._tube_cfg = tube_cfg
        self._dt = dt
        self._always_collision = always_collision
        self._contact_geom_ids: tuple[int, tuple[int, ...]] | None = (
            None
            if ball_geom_id is None or racket_geom_ids is None
            else (int(ball_geom_id), tuple(int(g) for g in racket_geom_ids))
        )
        # 球-拍接近门控几何（Task 5：参数化，旧 RM65 缺省值逐位不变）
        for _name, _value in (
            ("ball_radius", ball_radius),
            ("racket_radius", racket_radius),
            ("proximity_margin", proximity_margin),
        ):
            if not np.isfinite(float(_value)) or float(_value) < 0.0:
                raise ValueError(
                    f"{_name} 必须为非负有限值，收到 {_value!r}"
                )
        self.ball_radius = float(ball_radius)
        self.racket_radius = float(racket_radius)
        self.proximity_margin = float(proximity_margin)
        # 与旧表达式 (0.033 + 0.12 + 0.03) 相同的相加次序，保证 RM65
        # 缺省判据逐位不变。
        self._ball_near_threshold = (
            self.ball_radius + self.racket_radius + self.proximity_margin
        )
        self._nu = env.NU
        self._nq = env.NQ
        # PT-R1-01：主动关节 dof 地址在构造时冻结，取广义力/前馈偏置一律
        # 按该地址索引，禁止 `[:nu]` 前缀假设（R1D 球 dof 在前）。
        self._active_dof_indices = _resolve_active_dof_indices(
            env, nu=int(self._nu), explicit=active_dof_indices,
        )

        # history 列表（ball_vel_history 与 ball_pos_history 严格同帧对齐，
        # 见 R07：每逻辑步末追加该步最终球速度，含击球反弹后的速度）
        self.X_history: list[np.ndarray] = []
        self.U_history: list[np.ndarray] = []
        self.ball_pos_history: list[np.ndarray] = []
        self.ball_vel_history: list[np.ndarray] = []
        self.distances_history: list[float] = []
        self.normal_align_history: list[float] = []
        self.ball_near_history: list[bool] = []
        self.tube_ready_history: list[bool] = []
        self.pos_error_history: list[float] = []
        # 调参评价协议：逐步 TCP 速度与驱动关节力矩（仅记录，不改变控制）。
        self.tcp_speed_history: list[float] = []
        self.tau_history: list[np.ndarray] = []

        # 执行层指标
        self.max_qdot_ratio: float = 0.0
        self.max_tcp_speed: float = 0.0
        self.max_racket_face_speed: float = 0.0
        self.total_mpc_steps: int = 0

        # 击球追踪
        self.ball_was_hit: bool = False
        self.hit_step: int = -1
        self.p_ee_at_hit: np.ndarray | None = None
        self.ball_pos_at_hit: np.ndarray | None = None
        self.v_ee_at_hit: float | None = None
        self.active_contact: bool = False
        self.passive_contact: bool = False

        # 出球质量（chat12 审稿 C6：击球后球的反弹速度）
        self.ball_out_speed: float | None = None
        self.ball_out_vy: float | None = None

        # T6：本次回合采集到的全部球—拍接触事件（同一步多事件全保留），
        # 以及独立于 legacy 口径的 physical 命中判定（首帧拍面真实接触）。
        self.contact_events: list[ContactEvent] = []
        self.physical_hit: bool = False
        self.physical_hit_type: str = "miss"
        self.physical_hit_step: int = -1

        self._step_count: int = 0
        # R1-P05：真实执行物理步索引（含等待首计划的 execute_unplanned、
        # 主段 execute；尾段由 execute_post_hit_step 推进）。与主循环计划
        # ``_step_count`` 分开：前者是安全窗口/预测事实的唯一步号来源，
        # 后者保留原主段 budget/index 语义。
        self._physical_step: int = 0
        # 无计划相位标志：等待首计划/策略停止/规划失败时由
        # ``execute_unplanned`` 置真，普通 ``execute`` 复位；用于让预测侧
        # ``prediction_facts().k_hit`` 返回 None，不把窗口事实伪装成 0。
        self._unplanned_phase: bool = False
        # R1-06：timed 阶段契约默认关闭。启用后由
        # ``prepare_execution_step`` 在安全滤波前交付本步相位与目标事实，
        # 保证“滤波器看到的窗口”与“执行器实际使用的窗口”同源；旧装配/
        # 旧测试替身不启用，逐字保持旧语义。
        self._timed_phase_contract: bool = False
        self._prepared_step_phase: str | None = None
        self._prepared_physical_step: int | None = None
        # 本步已交付的执行目标（只读引用，不复制 p_hit/n_des 数据）。
        # 执行成功后保留末次目标/步供 post_hit 事实查询；``execute`` 只用
        # ``_prepared_physical_step`` 与权威 ``_physical_step`` 相等判定
        # “本步已准备”，不建立第二套消费游标（旧准备不得授权下一次执行）。
        self._prepared_target: ExecutionTarget | None = None
        # R2-07/R2-09：执行证据与半帧事实。只通过只读属性对外暴露，
        # 不写入 ``get_metrics`` 旧键集（避免改变既有产物序列化口径）。
        # ``step_full`` 成功后物理推进事实立即固化；记录/诊断抛错只锁存
        # ``_record_error`` 并回滚半帧 history，不回退已推进物理计数。
        self._completed_execute_count: int = 0
        self._execute_attempts: int = 0
        self._record_error: dict[str, Any] | None = None
        self._last_executed_facts: dict[str, Any] | None = None
        # assemble_episode 会把初始状态放到 X_history[0]；评价时需扣除
        # 这一帧，避免把 500 个物理步统计成 501 帧。
        self.history_includes_initial_state: bool = False

    # ── ExecutorComponent Protocol ──────────────────────────────────────

    def get_arm_state(self) -> np.ndarray:
        """返回当前臂状态 [q(n), qdot(n)]，形状 (2n,)（n=env.NQ）。"""
        return self._env.get_arm_state()

    def install_initial_hitting_tube(
        self,
        initial_hitting_tube: HittingTube | None,
    ) -> None:
        """安装显式 timing 首输入携带的初始候选 Tube（只允许交付一次）。

        显式 timing 路径先以无 Tube 构造 World 阶段执行端，待首响应整包
        可见、被接纳且发球边界到达后，由编排层把首响应数据里的初始候选
        窗口一次性交给执行端。本方法只安装数据引用，不读取任何规划器对象。

        构造阶段已提供非空 Tube 的普通路径不得被本入口覆盖；每回合只允许
        交付一次（首次显式 ``None`` 也计一次真实交付）。

        Args:
            initial_hitting_tube: 首响应 Target 携带的初始候选窗口，允许
                ``None``（表示该次交付确实没有候选窗口）。

        Raises:
            RuntimeError: 本入口已被调用过，或构造阶段已提供非空 Tube。
        """
        if self._initial_tube_install_called:
            raise RuntimeError(
                "SimComponent 初始命中窗口已交付，禁止重复安装"
            )
        if self._initial_tube is not None:
            raise RuntimeError(
                "构造阶段已提供初始命中窗口，禁止用 timed 首输入入口覆盖"
            )
        self._initial_tube_install_called = True
        self._initial_tube = initial_hitting_tube

    def prediction_facts(self) -> ExecutionPhysicsFacts:
        """导出预测侧可复用的执行层只读物理事实（R1-S04）。

        击球窗口事实只来自本步经 :meth:`prepare_execution_step` 交付的只读
        执行目标；执行端不再反查规划器私有字段。无已交付目标时
        ``k_hit=None``，不用 0/99 伪装未知窗口。

        Returns:
            ``ExecutionPhysicsFacts``：``k_hit`` 为本步执行窗口，
            ``step`` 为与既有口径一致的物理步号。
        """
        ball_geom_id: int | None = None
        racket_geom_ids: tuple[int, ...] | None = None
        if self._contact_geom_ids is not None:
            ball_geom_id = int(self._contact_geom_ids[0])
            racket_geom_ids = tuple(int(v) for v in self._contact_geom_ids[1])
        target = self._prepared_target
        k_hit: int | None
        if self._unplanned_phase or target is None:
            k_hit = None
        else:
            k_hit = int(target.k_hit)
        if self._timed_phase_contract:
            step = (
                int(self._prepared_physical_step)
                if self._prepared_physical_step is not None
                else int(self._physical_step)
            )
        else:
            step = int(self._physical_step)
        return ExecutionPhysicsFacts(
            k_hit=k_hit,
            step=step,
            ball_was_hit=bool(self.ball_was_hit),
            always_collision=bool(self._always_collision),
            ball_geom_id=ball_geom_id,
            racket_geom_ids=racket_geom_ids,
        )

    def enable_timed_phase_contract(self) -> None:
        """启用 timed 阶段“滤波/执行同源事实”契约（默认关闭）。

        仅显式 timing 回合在首输入交付完成后启用；旧 ``execute`` / 旧装配
        路径不启用，保持逐字旧行为。
        """
        self._timed_phase_contract = True

    def prepare_execution_step(
        self,
        target: ExecutionTarget | None,
        *,
        phase: str | None = None,
        physical_step: int | None = None,
    ) -> None:
        """在安全滤波前交付本步执行目标与相位事实（唯一准备入口）。

        编排层把本步 MPC 返回的目标引用（或显式 ``None``）交给执行端；
        安全滤波、``execute`` 与单击执行消费同一份 prepared 事实，保证
        “滤波看到的窗口”与“执行实际使用的窗口”同源。本方法只记录引用
        与标量事实，不复制目标数组、不推进物理、不产生控制。

        相位语义：普通路径 ``phase=None``，保留原记录相位口径；显式
        timing 相位允许 ``waiting`` / ``active`` / ``policy_stop`` /
        ``planner_failure`` / ``recovery``。``active`` 必须携带非空执行
        目标；其余相位由编排层显式交付 ``None``（无窗口），执行端不得
        回退到“控制器当前窗口”猜测。

        Args:
            target: 本步已接纳执行目标的只读引用；无已接受窗口时为
                ``None``（不得用零初始化数组冒充）。
            phase: 显式 timing 相位；普通路径为 ``None``。
            physical_step: 本步在发球后绝对物理步号；``None`` 时取执行端
                自己的权威物理步号。

        Raises:
            ValueError: phase 非法或 physical_step 越界/倒退。
        """
        if phase is not None:
            allowed = (
                "waiting",
                "active",
                "policy_stop",
                "planner_failure",
                "recovery",
            )
            if phase not in allowed:
                raise ValueError(
                    f"prepare_execution_step 非法相位 {phase!r}，允许 {allowed}"
                )
        if physical_step is None:
            n = int(self._physical_step)
        else:
            n = int(physical_step)
            if n < 0:
                raise ValueError(
                    f"physical_step 必须非负，收到 {physical_step!r}"
                )
            if n > int(self._physical_step):
                raise ValueError(
                    "prepare_execution_step physical_step 超出执行器物理步："
                    f"{n} > {int(self._physical_step)}"
                )
        self._prepared_step_phase = phase
        self._prepared_physical_step = n
        self._prepared_target = target
        # 无目标相位一律无“当前击球窗口”，防止滤波器把猜测窗口当作
        # 可豁免预算；真实碰撞门控仍由 ballistic 事实决定。
        self._unplanned_phase = target is None

    # ── R2-07/R2-09：执行证据只读事实 ──────────────────────────────────

    @property
    def physical_step(self) -> int:
        """发球后已完成的绝对物理步数（R2-07 的唯一步号来源）。

        包含等待首计划的 ``execute_unplanned`` 步、主段 ``execute`` 步与
        击球后保持段的 ``execute_post_hit_step`` 步；与主控制逻辑
        ``_step_count`` 分离，接触/预测事实一律使用本步号。

        Returns:
            已完成物理步数（非负整数）。
        """
        return int(self._physical_step)

    @property
    def logical_step(self) -> int:
        """主控制逻辑步计数（旧 budget/index 语义，仅主段 execute 递增）。"""
        return int(self._step_count)

    @property
    def completed_execute_count(self) -> int:
        """完整返回的 ``execute``/``execute_unplanned`` 次数（R2-09）。

        每次 execute 完整返回（``_execute_common`` 成功结束）即为 +1；执行
        自身抛错（含半帧记录故障）不计入。runner/recovery 可在 execute
        返回后、任何可能抛错的 hook 之前读取本属性并写入 metrics，保证
        完整返回次数不因 hook 故障而丢失。

        Returns:
            完整返回次数（非负整数）。
        """
        return int(self._completed_execute_count)

    @property
    def completed_execute_calls(self) -> int:
        """``completed_execute_count`` 的只读别名（runner/recovery 兼容名）。"""
        return int(self._completed_execute_count)

    @property
    def execute_attempts(self) -> int:
        """进入 ``execute``/``execute_unplanned`` 的尝试次数（含异常半帧）。"""
        return int(self._execute_attempts)

    @property
    def record_error(self) -> dict[str, Any] | None:
        """最近一次 post-step 记录故障的结构化证据（只读副本）。

        ``env.step_full`` 已成功推进物理步后，若诊断/接触/击球/
        ``_record_step_histories`` 任一处抛错，本属性给出明确失败/截断
        信息（error_type/error_message/source/physical_step_index/
        physical_step_count/logical_step/phase/history_truncated/
        history_rows）。无故障时为 ``None``；返回浅拷贝，调用方无法篡改
        内部证据。
        """
        if self._record_error is None:
            return None
        return dict(self._record_error)

    @property
    def last_executed_facts(self) -> dict[str, Any] | None:
        """最近一个已推进物理步的执行事实（只读副本，hook 前可查）。

        包含本步控制、臂/球状态、相位与来源、物理步/逻辑步计数以及
        ``history_committed``（是否在记录故障前完整写入 history）。供
        runner/recovery 在 hooks 前固定 consumed 证据，不依赖可抛错记录。
        """
        if self._last_executed_facts is None:
            return None
        return dict(self._last_executed_facts)

    @property
    def execution_stop_reason(self) -> str | None:
        """执行侧结构化停止原因（只读可选字段，contracts S4）。

        优先返回环境挂接的 ``contact_observer.stop_reason``：
        ``observed_forbidden_contact``（真实禁止接触）或
        ``observation_error``（观测故障）；观测器未停止/未挂接时回退到
        本组件锁存的执行层原因（C-003/C-008：``x_wall_violation``）。
        两者均无时返回 ``None``。旧执行环境没有 ``contact_observer``
        属性时同样返回锁存值（不新增必须方法、不改变既有执行环境接口）。
        """
        observer = getattr(self._env, "contact_observer", None)
        if observer is not None:
            observed = getattr(observer, "stop_reason", None)
            if observed is not None:
                return observed
        return self._execution_stop_reason

    def get_observation_facts(self) -> dict[str, bool]:
        """只读当下已知观测事实的独立标量副本（未知键省略）。

        执行侧只暴露两个已由接触观察器维护的标量事实：

        * ``sampling_complete``：采样覆盖是否可判定完整；
        * ``initial_forbidden_contact``：初始位形是否已存在禁止接触。

        仅当观察器已挂接且对应事实已知时写入键；已知 ``False`` 必须保留，
        未检查/未知（``None``）或不适用的键省略（不使用 ``bool(None)``
        伪造假值）。每次调用返回新字典、读取当下值：不推进物理、不采样、
        不调用 :meth:`ContactObservation.finalize`、不缓存，调用方修改自己
        的返回值不影响观察器或后续查询。

        Returns:
            观测事实字典；无观察器时为空字典。
        """
        observer = getattr(self._env, "contact_observer", None)
        if observer is None:
            return {}
        facts: dict[str, bool] = {}
        sampling_complete = getattr(observer, "sampling_complete", None)
        if sampling_complete is not None:
            facts["sampling_complete"] = bool(sampling_complete)
        initial_contact = getattr(observer, "initial_forbidden_contact", None)
        if initial_contact is not None:
            facts["initial_forbidden_contact"] = bool(initial_contact)
        return facts

    def check_x_wall_stop(self) -> str | None:
        """POST-step 补查 X 平面墙并锁存执行层停止原因（C-003/C-008）。

        本方法是 X 墙判定的**唯一实现**：``execute``（含无计划相位）的
        前向物理步进后由 :meth:`_finish_executed_step`（经
        :meth:`_execute_common` 调度）调用，击球后保持段则由
        :meth:`execute_post_hit_step` 在每次 ``step_full`` 返回后调用，
        保证全部实际步进路径使用同一规则，不复制墙参数/比较式。
        重复调用幂等——已锁存时不再比较、不重复累加任何计数；关闭 X 墙
        （R1D 缺省）或未解析硬约束 body 时直接返回。

        Returns:
            本次检查后的执行层锁存原因（仅 ``"x_wall_violation"`` 或
            ``None``；观测器原因由 ``execution_stop_reason`` 属性合并）。
        """
        env = self._env
        # 墙判定读的是最新几何位置；显式刷新 kinematics→comPos 查询量，
        # 不依赖 mj_forward、不改积分器状态。
        refresh_kinematic_queries(env)
        if (
            self._x_wall_enabled
            and self._hard_x_body_ids
            and self._execution_stop_reason is None
        ):
            x_wall_limit = self._x_wall_limit
            if x_wall_limit is not None and any(
                env.data.xpos[bid, 0] > x_wall_limit
                for bid in self._hard_x_body_ids
            ):
                self._execution_stop_reason = "x_wall_violation"
        return self._execution_stop_reason

    def hold_target(self, arm_state: np.ndarray) -> np.ndarray:
        """取完整臂状态中的保持目标关节角（进入等待相位时冻结一次）。

        Args:
            arm_state: 当前完整机械臂状态 ``[q, qdot]``，形状 ``2*nq``。

        Returns:
            保持目标关节角副本，形状 ``(nq,)``。
        """
        arm = np.asarray(arm_state, dtype=np.float64).ravel()
        if arm.size < self._nq:
            raise ValueError(
                f"arm_state 维度应至少为 {self._nq}，实际 {arm.size}"
            )
        return arm[: self._nq].copy()

    def wait_hold_control(
        self,
        arm_state: np.ndarray,
        *,
        q_hold: np.ndarray,
    ) -> np.ndarray:
        """返回等待首计划/发球保持相位的受检前控制（默认主入口）。

        保持律的唯一实现（位置模式直接保持传入的 ``q_hold``；力矩模式用
        统一 PD 增益与 ``ctrl_range`` 裁剪），显式 timing 模式逐物理步复用
        同一控制知识而不复制公式。

        Args:
            arm_state: 当前完整机械臂状态 ``[q, qdot]``，形状 (nx,)。
            q_hold: 进入等待相位时冻结的保持目标关节角，形状 (nq,)。

        Returns:
            未经安全滤波的保持控制，形状 (nu,)。
        """
        arm = np.asarray(arm_state, dtype=np.float64).ravel()
        q_ref = np.asarray(q_hold, dtype=np.float64).ravel()
        if q_ref.size != self._nq:
            raise ValueError(
                f"q_hold 维度应为 {self._nq}，实际 {q_ref.size}"
            )
        return _hold_control_for(
            arm,
            q_hold=q_ref,
            is_position_mode=bool(self._is_position_mode),
            control_range=self._env.control_range,
        )

    def stop_braking_control(self, arm_state: np.ndarray) -> np.ndarray:
        """返回策略停止/规划失败观察相位的前控制（既有制动律）。

        不新增控制律：位置模式直接返回当前关节角（保持），力矩模式复用
        :func:`src.ilqt.components.predictive_safety.braking_control` 的
        ``-20*qdot + g(q)`` 并裁剪到 ``ctrl_range``；制动律定义仍只保留
        在安全模块一处。

        Args:
            arm_state: 当前完整机械臂状态 ``[q, qdot]``，形状 (nx,)。

        Returns:
            未经安全滤波的制动控制，形状 (nu,)。
        """
        # 延迟导入避免执行组件在 import 期依赖安全模块的重型依赖链。
        from src.ilqt.components.predictive_safety import braking_control

        arm = np.asarray(arm_state, dtype=np.float64).ravel()
        model = getattr(self._env, "model", None)
        if model is not None and hasattr(model, "nq"):
            # 真实执行模型走唯一制动律的隐式 Euler 稳定离散（B1R2）：与安全滤波、
            # 初值修复同源；位置模式在该函数内直接返回保持角。
            u_brake = braking_control(
                arm,
                is_position_mode=bool(self._is_position_mode),
                nq=self._nq,
                env=self._env,
            )
        else:
            gravity = None
            if not self._is_position_mode:
                gravity = gravity_feedforward(self._env, arm)
            u_brake = braking_control(
                arm,
                is_position_mode=bool(self._is_position_mode),
                nq=self._nq,
                gravity=gravity,
            )
        ctrl_range = np.asarray(self._env.control_range, dtype=np.float64)
        return np.clip(u_brake, ctrl_range[:, 0], ctrl_range[:, 1])

    # ── 执行侧观察相位与只读事实（S1：观察边界收拢）───────────────────
    #
    # 编排层只发“进入哪个观察相位”的窄指令，执行端维护落实方式；调用方不再
    # 通过执行环境私有属性寻找 contact_observer。观察器可选：旧执行环境/
    # 基本执行器没有该能力时相位入口安全 no-op，事实查询返回空字典。

    def begin_execution_phase(self, *, timed_serving: bool = False) -> None:
        """声明进入执行观察相位（幂等、只向前；无观察器时 no-op）。

        普通路径由主执行步在首次真实执行前调用：仅当观察器仍处
        ``None``/``initial``/``first_plan_flight`` 时前进到 ``execution``，
        已进入执行之后不重复声明、不回退。

        ``timed_serving`` 仅供 timed 路径在其既有位置调用：保留原
        ``first_plan_flight → execution`` 的尝试顺序，观察器已处更后相位时
        由 ``ValueError`` 跳过（相位只允许向前）。

        Args:
            timed_serving: 是否按 timed 路径的既有尝试顺序推进；默认
                ``False`` 表示普通主段入口。
        """
        observer = getattr(self._env, "contact_observer", None)
        if observer is None:
            return
        begin_phase = getattr(observer, "begin_phase", None)
        if not callable(begin_phase):
            return
        if timed_serving:
            try:
                begin_phase("first_plan_flight")
                begin_phase("execution")
            except ValueError:
                # 相位只允许向前推进；已处于 execution 之后时保持现状。
                logger.debug("timed 回合观测相位推进跳过（已处于执行相位之后）")
            return
        current = getattr(observer, "phase", None)
        if current in (None, "initial", "first_plan_flight"):
            begin_phase("execution")

    def begin_post_hit_phase(self) -> None:
        """声明进入击球后保持观察相位（同相重复合法；无观察器时 no-op）。

        调用方必须在原门禁通过、读取入口臂状态之后、进入保持步循环之前
        调用本入口；错误传播保持原样（回退等真实非法相位不得被吞掉）。
        """
        observer = getattr(self._env, "contact_observer", None)
        if observer is None:
            return
        begin_phase = getattr(observer, "begin_phase", None)
        if not callable(begin_phase):
            return
        begin_phase("post_hit")

    def begin_recovery_phase(self) -> bool:
        """把接触观察器单调推进到 ``recovery`` 相位（R2-07 制动观察）。

        策略停止后的制动观察阶段由 runner 调用本入口：观察器只允许向前
        推进，本方法在需要时经普通执行入口先到 ``execution`` 再到
        ``recovery``，绝不回退到 ``execution``。已在 ``recovery`` 时幂等
        返回 ``False``；旧执行环境没有 ``contact_observer``（未挂接观察器）
        时安全 no-op 返回 ``False``，不新增执行环境必须接口。

        Returns:
            本次调用是否真正推进了观察相位。
        """
        observer = getattr(self._env, "contact_observer", None)
        if observer is None:
            return False
        begin_phase = getattr(observer, "begin_phase", None)
        if not callable(begin_phase):
            return False
        current = getattr(observer, "phase", None)
        if current == "recovery":
            return False
        # first_plan_flight→execution→recovery：复用普通执行入口消除
        # 早期相位集合的重复判断，避免跨相位跳跃掩盖“执行阶段已发生”。
        self.begin_execution_phase()
        begin_phase("recovery")
        return True

    def execute(self, u_cmd: np.ndarray) -> None:
        """执行控制指令 — 封装 V11 逐步仿真逻辑。

        只消费本步经 :meth:`prepare_execution_step` 交付的只读执行目标：
        普通/随挥/终态步使用已接纳窗口，显式 timing 的 recovery 相位允许
        显式 ``None`` 目标。执行端不保存、不反查规划器对象或其私有数组，
        也不复制目标数组。未准备，或准备步与执行端权威物理步不一致
        （准备已过期/执行已推进）时显式报错，禁止静默沿用上一步目标；
        无计划步进必须走 :meth:`execute_unplanned`。

        Args:
            u_cmd: 安全滤波后的控制指令 (n,)。

        Raises:
            RuntimeError: 本步未准备、准备步与权威物理步不一致（旧准备
                不能授权下一次 execute），或本步无可执行目标。
        """
        self._execute_attempts += 1
        if self._prepared_physical_step is None:
            raise RuntimeError(
                "execute 前必须调用 prepare_execution_step 交付本步执行"
                "目标与相位事实"
            )
        if int(self._prepared_physical_step) != int(self._physical_step):
            raise RuntimeError(
                "prepare_execution_step 准备步已过期/与权威物理步不一致："
                f"准备步 {int(self._prepared_physical_step)}，当前物理步 "
                f"{int(self._physical_step)}；旧准备步不能授权下一次 "
                "execute，必须按当前物理步重新调用 prepare_execution_step"
            )
        target = self._prepared_target
        if target is None and not (
            self._timed_phase_contract
            and self._prepared_step_phase == "recovery"
        ):
            raise RuntimeError(
                "本步无可执行目标：普通/timed active 步必须交付 "
                "ExecutionTarget；无计划步应走 execute_unplanned"
            )
        # 成功后保留末次目标/步供 post_hit 事实查询（不清空）；下一次
        # execute 因权威物理步已前进而步号不相等被拒绝。
        self._unplanned_phase = target is None
        self._execute_common(
            u_cmd,
            k_hit=None if target is None else int(target.k_hit),
            p_hit=None if target is None else target.p_hit,
            n_des=None if target is None else target.n_des,
            advance_observer_phase=True,
        )

    def execute_unplanned(
        self,
        u_cmd: np.ndarray,
        *,
        control_source: Literal[
            "startup_hold", "policy_stop", "planner_failure"
        ],
        physical_step: int,
    ) -> None:
        """执行一个"无已接受计划"的受检物理步（显式 timing 相位）。

        与普通 ``execute`` 共用同一物理步/接触/反弹/history 记录原语，但
        **不读取**任何执行目标或规划器私有字段：等待首计划、策略停止
        与规划失败相位只执行安全滤波后的控制，仍观察真实球—拍接触、禁止
        接触与 X 墙锁存。目标相关的诊断历史记录 NaN（明确表示无目标），
        不伪造零误差。

        Args:
            u_cmd: 安全滤波后的控制指令，形状 (n,)。
            control_source: 控制来源，仅允许 ``startup_hold`` /
                ``policy_stop`` / ``planner_failure``。
            physical_step: 该物理步在"发球后已完成物理步数"坐标系中的
                编号；必须与执行器实际物理步计数一致（错位即报错，不吞
                已执行半帧）。

        Raises:
            ValueError: 控制来源不在白名单内。
            RuntimeError: ``physical_step`` 与实际物理步计数不一致。
        """
        if control_source not in UNPLANNED_CONTROL_SOURCES:
            raise ValueError(
                "execute_unplanned 控制来源非法: "
                f"{control_source!r}，仅允许 {UNPLANNED_CONTROL_SOURCES}"
            )
        if int(physical_step) != int(self._physical_step):
            raise RuntimeError(
                "execute_unplanned physical_step 与执行器实际物理步不一致: "
                f"传入 {int(physical_step)}，实际 {int(self._physical_step)}"
            )
        self._execute_attempts += 1
        self._unplanned_phase = True
        self._execute_common(
            u_cmd,
            k_hit=None,
            p_hit=None,
            n_des=None,
            advance_observer_phase=False,
            step_override=int(self._physical_step),
            update_logical_step=False,
            control_source=control_source,
        )

    def execute_post_hit_step(self, u_cmd: np.ndarray) -> PostHitStepResult:
        """推进一个击球后保持物理步并原子提交同帧观测与 6 类 history。

        本方法是 ``post_hit`` 保持段物理步进、权威物理步递增、运动学刷新、
        X 墙锁存与 6 类逐物理步 history 写入的**唯一实现**（替代旧旁路
        直调 ``env.step_full`` + 外部反射 ``_record_step_histories``）：

        1. ``env.step_full(u)``（若其自身抛异常则原样上抛，不改
           ``_physical_step``、不写 history）；
        2. 立即递增权威物理步 ``_physical_step``（物理已推进的事实先固化）；
        3. 单轨读取本步球速：``step_full`` 返回后统一调用
           ``env.get_ball_vel()``（与 R6-C 真实执行环境步后观测契约一致，
           不因 ``step_full`` 第 3 项非 ``None`` 而短路）；普通观测异常在
           保留已执行帧的前提下以 ``NaN`` 球速 + ``observation_error`` 标记；
        4. 在记录块前快照 history 长度并保护下，依次执行
           :meth:`check_x_wall_stop`（内部刷新运动学并锁存 X 墙）、读取刷新
           后的最新 ``tcp_pos``、调用 :meth:`_record_step_histories` 追加
           6 类同帧历史；记录块内异常按 ``_execute_common`` 同一合同锁存
           ``record_error(source="post_hit")``、回滚半帧后重抛。

        本方法**不**修改主段 ``_step_count``（logical_step）、
        ``total_mpc_steps``、``_completed_execute_count``、
        ``_execute_attempts``、5 类主段诊断历史或击球/反弹状态。

        Args:
            u_cmd: 本物理步实际执行（已经安全滤波）的控制指令，形状 (n,)。

        Returns:
            ``PostHitStepResult``：本步末臂状态/球位姿、刷新后的最新
            ``tcp_pos`` 与可选观测故障说明。

        Raises:
            BaseException: ``step_full`` 自身异常原样上抛（物理步未确认
                完成）；记录/诊断块异常在锁存半帧证据并回滚 history 后
                原样重抛。
        """
        u_arr = np.asarray(u_cmd, dtype=np.float64).copy()
        # 物理推进：只有 step_full 成功返回才确认本步已执行；自身异常时
        # 不得递增物理步，也不得伪装 history。第 3 项球速不再作为旁路数据
        # 直接采用——步后球速必须统一经 get_ball_vel() 读取，否则真实执行
        # 环境的观测异常降级分支会成为不可达死代码（R6-C 契约）。
        x_new, ball_pos_new, _ = self._env.step_full(u_arr)
        physical_step_index = int(self._physical_step)
        self._physical_step = physical_step_index + 1

        observation_error: str | None = None
        ball_vel_post: np.ndarray
        try:
            ball_vel_post = np.asarray(
                self._env.get_ball_vel(), dtype=np.float64,
            ).copy()
        except (KeyboardInterrupt, SystemExit):
            # 协作式中断必须穿透，不能当作观测故障吞掉。
            raise
        except Exception as exc:  # noqa: BLE001 - 仅普通观测异常降级为 NaN 标记，键盘/退出中断已单独重抛
            observation_error = (
                "post-hit observation failed after executed step: "
                f"{type(exc).__name__}: {exc}"
            )
            ball_vel_post = np.full(3, np.nan, dtype=np.float64)
            logger.error(
                "击球后保持步观测失败（物理步 %d 已执行，保留该帧并"
                "以 NaN 标记球速）：%s",
                physical_step_index,
                observation_error,
            )

        history_lengths = self._history_lengths()
        try:
            # 先刷新运动学并做 X 墙锁存，再取当步最新 tcp_pos，最后原子
            # 追加 6 类 history：保证 recorder 的 tcp_pos 不滞后一步。
            self.check_x_wall_stop()
            tcp_pos = np.asarray(
                self._env.get_ee_pos(), dtype=np.float64,
            ).copy()
            self._record_step_histories(
                x_new, u_arr, ball_pos_new, ball_vel_post,
            )
        except BaseException as exc:
            self._latch_record_error(
                exc,
                source="post_hit",
                physical_step_index=physical_step_index,
                history_lengths=history_lengths,
            )
            self._rollback_step_histories(history_lengths)
            raise

        return PostHitStepResult(
            arm_state=np.asarray(x_new, dtype=np.float64).copy(),
            ball_pos=np.asarray(ball_pos_new, dtype=np.float64).copy(),
            ball_vel=ball_vel_post,
            tcp_pos=tcp_pos,
            observation_error=observation_error,
        )

    # 约定：本方法保留旧 ``execute`` 的全部物理/接触/记录语义，并把
    # 目标/窗口事实参数化；``execute`` 与 ``execute_unplanned`` 只是两个
    # 事实来源不同，不产生第二份物理实现。
    def _execute_common(
        self,
        u_cmd: np.ndarray,
        *,
        k_hit: int | None,
        p_hit: np.ndarray | None,
        n_des: np.ndarray | None,
        advance_observer_phase: bool,
        step_override: int | None = None,
        update_logical_step: bool = True,
        control_source: str | None = None,
    ) -> None:
        env = self._env
        # R2-07：timed 契约开启后本步步号取“发球后绝对物理步”，与
        # ``prediction_facts().step`` 同源；旧路径仍用逻辑 ``_step_count``
        # （逐位不变）。``step_override`` 是无计划步的显式物理步号。
        if step_override is not None:
            step = int(step_override)
        elif self._timed_phase_contract:
            step = int(self._physical_step)
        else:
            step = int(self._step_count)
        # R2-07：无已接受计划（k_hit=None）时不得读取旧初始窗口方向做
        # 诊断；旧路径有计划时保持原诊断来源。
        plan_available = k_hit is not None

        # ---- B3/S4：声明 execution 相位（recovery 相位由 recovery 侧先行设置，
        # 此处只在初始/首次飞行相位时推进，绝不覆盖 recovery）----
        # ``initial`` 相位由装配阶段的 ``check_initial`` 隐含设置；即使本回合
        # 未执行 first_plan_flight 直接步进，首个 execute 也必须从 initial
        # 前进到 execution（否则真实回合相位停在 initial 被判不完整）。
        # S1：早期相位集合知识只在执行组件的窄入口维护，不在调用点重复。
        if advance_observer_phase:
            self.begin_execution_phase()

        # ---- PRE-step 诊断（V11 1428-1471）----
        refresh_kinematic_queries(env)
        ball_pos = env.get_ball_pos()
        p_ee_cur = env.get_ee_pos()
        n_rack_cur = env.get_ee_normal()
        dist_cur = float(np.linalg.norm(p_ee_cur - ball_pos))
        self.distances_history.append(dist_cur)

        # normal_align：无已接受目标（等待/停止/失败相位）时记录 NaN，
        # 让证据层能区分"无计划"与"目标误差为零"，不用零向量伪装目标。
        # R2-07：无计划步（k_hit=None）不读旧 ``_initial_tube`` 方向，避免
        # 把上一计划窗口伪装成本步目标；有计划时保持旧诊断来源。
        if (
            plan_available
            and self._initial_tube is not None
            and len(self._initial_tube.n_racket_des) > 0
        ):
            n_des_cur: np.ndarray | None = self._initial_tube.n_racket_des[0]
        else:
            n_des_cur = n_des
        n_align = (
            float(n_rack_cur @ n_des_cur)
            if n_des_cur is not None
            else float("nan")
        )
        self.normal_align_history.append(n_align)

        # ball_near（Task 5：球/拍半径由构造参数提供，缺省值与旧判据逐位一致）
        is_ball_near = (dist_cur < self._ball_near_threshold) and (
            abs(n_align) > 0.7
        )
        self.ball_near_history.append(is_ball_near)

        # tube_ready（R2-07：仅已有接受计划时计算；无计划步固定 False，
        # 不借旧初始窗口的 p_ball/best_k 伪造窗口就绪诊断）
        is_tube_ready = False
        if (
            plan_available
            and self._initial_tube is not None
            and len(self._initial_tube.p_ball) > 0
        ):
            window_half_steps = round(self._tube_cfg.window_half_ms / 1000.0 / self._dt)
            tube_center = self._initial_tube.best_k
            if abs(step - tube_center) <= window_half_steps:
                v_ball_mean = np.mean(self._initial_tube.v_ball, axis=0)
                v_norm_ball = np.linalg.norm(v_ball_mean)
                d_ball = v_ball_mean / v_norm_ball if v_norm_ball > 1e-6 else np.array([0.0, -1.0, 0.0])
                P_perp = np.eye(3) - np.outer(d_ball, d_ball)
                best_idx = int(np.argmin(np.abs(self._initial_tube.k_candidates - tube_center)))
                p_ref = self._initial_tube.p_ball[best_idx]
                dp = p_ee_cur - p_ref
                perp_dist = float(np.linalg.norm(P_perp @ dp))
                if perp_dist < 0.15 and abs(n_align) > 0.7:
                    is_tube_ready = True
        self.tube_ready_history.append(is_tube_ready)

        # ---- 碰撞窗口管理（V11 1914-1923）----
        # --always-collision（chat14 验证）：击球前常开，绕过 k_hit/距离窗口
        # 判定，用于核对"窗口外本会发生的接触被屏蔽"是否改变裁决
        enable_collision = collision_gate_enabled(
            ball_was_hit=self.ball_was_hit,
            always_collision=self._always_collision,
            k_hit=k_hit,
            distance=dist_cur,
        )
        env.set_arm_collision(enable_collision)

        # 记录碰撞前的球速度（用于弹性反弹计算，get_ball_vel 已返回 copy）
        ball_vel_before_step = env.get_ball_vel()

        # ---- 前向物理步进 ----
        x_new, ball_pos_new, ball_vel_new = env.step_full(u_cmd)

        # ---- R2-07 半帧证据：物理推进事实先于可能抛错的记录/诊断固化 ----
        # step_full 成功返回即表示本步物理已推进：物理步计数、逻辑步计数与
        # 执行事实必须先固定；之后 ``_record_step_histories``/诊断/击球记录
        # 任一处抛错都不得把已推进物理步回退为 0，也不得补成功 U。已追加的
        # 半帧 history 在 except 中按步前快照回滚，避免同帧历史错位。
        physical_step_index = int(self._physical_step)
        self._physical_step = physical_step_index + 1
        if update_logical_step:
            self._step_count += 1
        # R2-07：接触/命中证据步号——timed 契约为绝对物理步，旧路径为逻辑步。
        record_step = (
            physical_step_index if self._timed_phase_contract else step
        )
        execution_kind = (
            "unplanned" if step_override is not None else "planned"
        )
        self._last_executed_facts = {
            "control": np.asarray(u_cmd, dtype=np.float64).copy(),
            "arm_state": np.asarray(x_new, dtype=np.float64).copy(),
            "ball_pos": np.asarray(ball_pos_new, dtype=np.float64).copy(),
            "ball_vel": np.asarray(ball_vel_new, dtype=np.float64).copy(),
            "phase": self._prepared_step_phase,
            "control_source": control_source,
            "execution_kind": execution_kind,
            "physical_step_index": physical_step_index,
            "physical_step_count": int(self._physical_step),
            "logical_step": int(self._step_count),
            "history_committed": False,
        }
        history_lengths = self._history_lengths()
        try:
            self._finish_executed_step(
                u_cmd=u_cmd,
                x_new=x_new,
                ball_pos_new=ball_pos_new,
                ball_vel_new=ball_vel_new,
                record_step=record_step,
                enable_collision=enable_collision,
                ball_vel_before_step=ball_vel_before_step,
                p_hit=p_hit,
            )
        except BaseException as exc:
            self._latch_record_error(
                exc,
                source=execution_kind,
                physical_step_index=physical_step_index,
                history_lengths=history_lengths,
            )
            self._rollback_step_histories(history_lengths)
            raise
        self._last_executed_facts["history_committed"] = True
        # R2-09：完整返回计数在 execute 返回边界前固定，hooks 抛错不丢失。
        self._completed_execute_count += 1

    def _finish_executed_step(
        self,
        *,
        u_cmd: np.ndarray,
        x_new: np.ndarray,
        ball_pos_new: np.ndarray,
        ball_vel_new: np.ndarray,
        record_step: int,
        enable_collision: bool,
        ball_vel_before_step: np.ndarray,
        p_hit: np.ndarray | None,
    ) -> None:
        """完成一个已推进物理步的 X 墙/接触/诊断/击球/history 记录。

        由 :meth:`_execute_common` 在 ``env.step_full`` 成功返回后调用；
        本方法只做诊断与记录，不再推进物理。``record_step`` 是写入接触/
        命中证据的步号（timed 契约为发球后绝对物理步，旧路径为逻辑步，
        逐位保持）。物理步计数与完整返回计数由调用方在可能抛错的记录之前
        固化，因此本方法抛错不会丢失“物理已推进”的事实。

        Args:
            u_cmd: 本物理步实际执行控制，形状 (nu,)。
            x_new: 本物理步末臂状态 [q, qdot]，形状 (2n,)。假设
                ``step_full`` 已更新环境状态。
            ball_pos_new: 本物理步末球位置，形状 (3,)。
            ball_vel_new: 本物理步末球速度（击球反弹前），形状 (3,)。
            record_step: 接触/命中证据的步号。
            enable_collision: 本步碰撞门控是否开启。
            ball_vel_before_step: 本物理步前球速度，形状 (3,)。
            p_hit: 本步接受计划的目标拍面位置，无计划时为 ``None``。

        Raises:
            Exception: 环境诊断/接触/记录任一环节故障（原样上抛，由调用方
                记录半帧证据并回滚 history）。
        """
        env = self._env
        # ---- POST-step X 平面墙执行层锁存（C-003/C-008）----
        # 越界只锁存结构化停止原因，**不做** PD 推回：一次 execute 只推进
        # 一个 dt，因此本步真实 X/U/history/接触证据不被隐藏的补步覆盖。
        # runner 的 S4 通道读到该原因后一步即停（不计 safe_steps）。
        # R1D（无 x_wall 参数）或墙关闭时完全跳过，行为与旧实现一致。
        # 判定规则集中在 check_x_wall_stop（post_hit 直接步进路径共用）。
        self.check_x_wall_stop()

        # ---- 接触检测（V11 2036-2062；R1D 按解析 geom ID + 真实接触过滤）----
        ball_racket_hit = False
        if enable_collision and not self.ball_was_hit:
            # T6：先采集本物理步的全部球—拍接触事件（含正距离 margin），
            # 再执行下方 legacy 第一接触判定（判据/阈值/break 一字不改）。
            self._collect_contact_events(record_step)
            n_contacts = env.data.ncon
            if n_contacts > 0:
                for ci in range(n_contacts):
                    c = env.data.contact[ci]
                    if self._is_ball_racket_contact(c):
                        ball_racket_hit = True
                        if self._contact_geom_ids is not None:
                            # R1D：拍面中心线速度标量（ProfileSimEnv 绑定
                            # TCP site 即拍面中心，无连杆偏移）
                            contact_speed = env.get_racket_face_speed()
                        else:
                            # 旧 RM65 路径：末端线速度模（行为逐字保留）
                            ee_vel = env.get_ee_vel()
                            contact_speed = float(np.linalg.norm(ee_vel))
                        self.v_ee_at_hit = contact_speed
                        if contact_speed > ACTIVE_HIT_FACE_SPEED_THRESHOLD:
                            self.active_contact = True
                        else:
                            self.passive_contact = True
                        break

        # ---- 碰撞恢复 ----
        env.set_arm_collision(True)

        # ---- history 记录（V11 2067-2069；六类统一在步末追加）----
        # X/U/ball_pos 与 ball_vel/tcp/tau 由 _record_step_histories 按固定
        # 顺序一次追加（C-004：execute/execute_unplanned 同口径同顺序）。

        # ---- pos_error 记录（V11 2071-2073）----
        refresh_kinematic_queries(env)
        pos_err = (
            float(np.linalg.norm(env.get_ee_pos() - p_hit))
            if p_hit is not None
            else float("nan")
        )
        self.pos_error_history.append(pos_err)

        # ---- 执行层指标（V11 2090-2098）----
        qdot_cur = x_new[self._nq:]
        qdot_ratio = float(np.max(np.abs(qdot_cur) / np.maximum(self._limits.qdot_max, 1e-8)))
        racket_speed = float(np.linalg.norm(env.get_ee_vel()))
        face_speed = env.get_racket_face_speed()
        self.max_qdot_ratio = max(self.max_qdot_ratio, qdot_ratio)
        self.max_tcp_speed = max(self.max_tcp_speed, racket_speed)
        self.max_racket_face_speed = max(self.max_racket_face_speed, face_speed)
        self.total_mpc_steps += 1

        # ---- 击球追踪 + 弹性反弹（V11 2105-2123）----
        if ball_racket_hit and not self.ball_was_hit:
            self.ball_was_hit = True
            self.hit_step = record_step
            refresh_kinematic_queries(env)
            self.p_ee_at_hit = env.get_ee_pos().copy()
            self.ball_pos_at_hit = ball_pos_new.copy()
            # 反弹物理委托到 replay.py 共享函数（消除重复公式）
            n_racket = env.get_ee_normal()
            v_ee = env.get_ee_vel()
            v_ball_rebound = compute_rebound_velocity(ball_vel_before_step, v_ee, n_racket, e=REBOUND_RESTITUTION)
            env.set_ball_vel(v_ball_rebound)
            # 本逻辑步的最终球速度取反弹后的速度（与 set_ball_vel 写入的
            # env 状态一致，保证 ball_vel_history 记录的是该帧真实速度）
            ball_vel_new = v_ball_rebound
            # 出球质量记录：反弹速度模长 + Y 分量（来球自 -Y 飞来，出球应朝 +Y）
            self.ball_out_speed = float(np.linalg.norm(v_ball_rebound))
            self.ball_out_vy = float(v_ball_rebound[1])

        # ---- 球速度 history（R07：与 ball_pos 同帧，取本逻辑步最终速度）----
        # 与 X/U/ball_pos/tcp/tau 一起由统一 helper 按固定顺序追加。
        self._record_step_histories(
            x_new, u_cmd, ball_pos_new, ball_vel_new,
        )

    def _history_lengths(self) -> dict[str, int]:
        """快照六类逐步 history 的当前长度（半帧故障回滚/证据用）。"""
        return {
            "X_history": len(self.X_history),
            "U_history": len(self.U_history),
            "ball_pos_history": len(self.ball_pos_history),
            "ball_vel_history": len(self.ball_vel_history),
            "tcp_speed_history": len(self.tcp_speed_history),
            "tau_history": len(self.tau_history),
        }

    def _rollback_step_histories(self, lengths: dict[str, int]) -> None:
        """把六类逐步 history 回滚到 ``lengths`` 快照（同帧对齐）。

        仅在 ``env.step_full`` 已成功推进、但后续记录/诊断抛错时调用：
        已追加的“半帧”行被截断，避免出现 U/X/球帧数不一致的伪造历史。
        诊断类 history（distances 等）不在此列——它们不是执行事实主证据，
        且可能先于六类 history 追加。

        Args:
            lengths: :meth:`_history_lengths` 返回的步前长度快照。
        """
        for name, length in lengths.items():
            history = getattr(self, name)
            del history[int(length):]

    def _latch_record_error(
        self,
        exc: BaseException,
        *,
        source: str,
        physical_step_index: int,
        history_lengths: dict[str, int],
    ) -> None:
        """锁存“物理已推进但记录/诊断失败”的结构化截断证据。

        Args:
            exc: 记录/诊断环节抛出的原始异常。
            source: 失败入口（``planned``/``unplanned``/``post_hit``）。
            physical_step_index: 已推进物理步的绝对索引。
            history_lengths: 步前六类 history 长度快照。
        """
        self._record_error = {
            "error_type": type(exc).__name__,
            "error_message": str(exc),
            "source": source,
            "physical_step_index": int(physical_step_index),
            "physical_step_count": int(self._physical_step),
            "logical_step": int(self._step_count),
            "phase": self._prepared_step_phase,
            "history_truncated": True,
            "history_rows": dict(history_lengths),
        }

    def _record_step_histories(
        self,
        x_new: np.ndarray,
        u_cmd: np.ndarray,
        ball_pos_new: np.ndarray,
        ball_vel_new: np.ndarray,
    ) -> None:
        """追加一个物理步的六类 history（主段与尾段执行入口共用）。

        顺序固定为 X / U / ball_pos / ball_vel / tcp_speed / tau；``execute``、
        ``execute_unplanned`` 与 ``execute_post_hit_step`` 均经本方法追加，
        保证主段与击球后保持段产出的 history 严格同帧对齐。仅记录，不参与
        任何控制或数值计算。

        Args:
            x_new: 本物理步末臂状态 [q, qdot]，形状 (2n,)。
            u_cmd: 本物理步实际控制指令，形状 (n,)。
            ball_pos_new: 本物理步末球位置，形状 (3,)。
            ball_vel_new: 本物理步末球速度（含击球反弹后速度），形状 (3,)。
        """
        self.X_history.append(np.asarray(x_new, dtype=np.float64).copy())
        self.U_history.append(np.asarray(u_cmd, dtype=np.float64).copy())
        self.ball_pos_history.append(
            np.asarray(ball_pos_new, dtype=np.float64).copy()
        )
        self.ball_vel_history.append(
            np.asarray(ball_vel_new, dtype=np.float64).copy()
        )
        # 调参评价 history（只记录，不改变上面任何控制/数值）
        env = self._env
        self.tcp_speed_history.append(float(np.linalg.norm(env.get_ee_vel())))
        active_dofs = list(self._active_dof_indices)
        self.tau_history.append(
            (
                np.asarray(env.data.qfrc_actuator, dtype=np.float64)[active_dofs]
                + np.asarray(env.data.qfrc_applied, dtype=np.float64)[active_dofs]
            ).copy()
        )

    def _current_contact_speed(self) -> float:
        """取当前物理步的拍面速度标量 [m/s]（委托单一执行物理实现）。

        R1D（注入接触 ID）用 ``get_racket_face_speed()``；RM65 旧路径用
        末端线速度模（与 legacy 判定逐字一致）。
        """
        return contact_face_speed(self._env, self.prediction_facts())

    def _is_ball_racket_contact(self, contact: Any) -> bool:
        """判断一个 MuJoCo 接触是否为球—拍物理接触（委托单一实现）。

        R2-S01：判据集中在 ``execution_physics.is_ball_racket_contact``；
        R1D 要求 ``contact.dist <= 0``，旧 RM65 名称判据不加 dist 过滤，
        与执行层语义逐位一致。

        Args:
            contact: MuJoCo ``data.contact[i]``。

        Returns:
            True 表示该接触为球—拍命中接触。
        """
        facts = self.prediction_facts()
        return is_ball_racket_contact(
            contact,
            ball_geom_id=facts.ball_geom_id,
            racket_geom_ids=facts.racket_geom_ids,
            model=self._env.model,  # type: ignore[union-attr]
        )

    def _is_ball_racket_pair(self, contact: Any) -> bool:
        """判断接触是否为球—拍对（**不做** dist 过滤，供事件采集用）。

        与 :meth:`_is_ball_racket_contact` 的区别：后者是 legacy 命中判据
        （R1D 要求 ``dist <= 0``），本方法只判断 geom 对，以便把正距离
        margin 接近也记录为 ``ContactEvent``（``physical_contact=False``）。
        """
        if self._contact_geom_ids is not None:
            ball_id, racket_ids = self._contact_geom_ids
            g1, g2 = int(contact.geom1), int(contact.geom2)
            return (g1 == ball_id and g2 in racket_ids) or (
                g2 == ball_id and g1 in racket_ids
            )
        g1 = self._env.model.geom(contact.geom1).name  # type: ignore[union-attr]
        g2 = self._env.model.geom(contact.geom2).name  # type: ignore[union-attr]
        return ("ball" in g1 or "ball" in g2) and (
            "racket" in g1 or "racket" in g2
        )

    def _contact_geom_names(self, contact: Any) -> tuple[str, str]:
        """返回 ``(球 geom 名, 拍 geom 名)``（顺序无关的接触对）。"""
        g1 = self._env.model.geom(contact.geom1).name  # type: ignore[union-attr]
        g2 = self._env.model.geom(contact.geom2).name  # type: ignore[union-attr]
        if self._contact_geom_ids is not None:
            ball_id = self._contact_geom_ids[0]
            if int(contact.geom1) == ball_id:
                return g1, g2
            return g2, g1
        if "ball" in g1:
            return g1, g2
        return g2, g1

    def _collect_contact_events(self, step: int) -> None:
        """采集当前物理步的全部球—拍接触事件（T6 契约）。

        扫描 ``env.data.ncon`` 全部接触，命中球—拍对的接触逐个记录为
        :class:`ContactEvent`（同一步多事件全保留）；同一物理步的拍速只
        取一次。首个 ``physical_contact and surface_kind == "face"`` 事件
        决定 ``physical_hit / physical_hit_type / physical_hit_step``。

        Args:
            step: 当前执行步编号（时间 = ``step * dt``）。
        """
        n_contacts = int(self._env.data.ncon)
        if n_contacts <= 0:
            return
        speed = self._current_contact_speed()
        for ci in range(n_contacts):
            c = self._env.data.contact[ci]
            if not self._is_ball_racket_pair(c):
                continue
            ball_name, racket_name = self._contact_geom_names(c)
            distance = float(c.dist)
            physical = distance <= 0.0
            surface_kind = classify_surface_kind(racket_name)
            event = ContactEvent(
                step=int(step),
                time_s=float(step) * float(self._dt),
                ball_geom_name=str(ball_name),
                other_geom_name=str(racket_name),
                surface_kind=surface_kind,
                distance_m=distance,
                face_speed_m_s=speed,
                physical_contact=physical,
                hit_type=classify_contact_hit_type(
                    surface_kind, physical, speed,
                ),
            )
            self.contact_events.append(event)
            if (
                not self.physical_hit
                and event.physical_contact
                and event.surface_kind == "face"
            ):
                self.physical_hit = True
                self.physical_hit_type = event.hit_type
                self.physical_hit_step = int(step)

    def contact_summary(self) -> dict:
        """汇总新旧命中口径（供 ``metrics``/产物写入）。

        Returns:
            扁平字典：``physical_hit`` / ``physical_hit_type`` /
            ``physical_hit_step`` / ``legacy_hit`` / ``legacy_hit_type`` /
            ``legacy_hit_rule`` / ``physical_hit_rule`` /
            ``legacy_vs_physical_divergence`` / ``contact_events``。
        """
        legacy_hit = bool(self.ball_was_hit)
        if self.active_contact:
            legacy_hit_type = "active"
        elif self.passive_contact:
            legacy_hit_type = "passive"
        else:
            legacy_hit_type = "miss"

        divergence: dict[str, object] | None = None
        if legacy_hit != self.physical_hit:
            divergence = {
                "legacy_hit": legacy_hit,
                "legacy_hit_type": legacy_hit_type,
                "physical_hit": self.physical_hit,
                "physical_hit_type": self.physical_hit_type,
                "reason": (
                    "legacy_hit_without_physical_face_contact"
                    if legacy_hit
                    else "physical_hit_without_legacy_hit"
                ),
            }
        elif self.physical_hit and legacy_hit_type != self.physical_hit_type:
            divergence = {
                "legacy_hit": legacy_hit,
                "legacy_hit_type": legacy_hit_type,
                "physical_hit": self.physical_hit,
                "physical_hit_type": self.physical_hit_type,
                "reason": (
                    "hit_type_mismatch_legacy_first_contact_vs_first_"
                    "physical_face"
                ),
            }

        return {
            "physical_hit": self.physical_hit,
            "physical_hit_type": self.physical_hit_type,
            "physical_hit_step": self.physical_hit_step,
            "legacy_hit": legacy_hit,
            "legacy_hit_type": legacy_hit_type,
            "legacy_hit_rule": LEGACY_HIT_RULE,
            "physical_hit_rule": PHYSICAL_HIT_RULE,
            "legacy_vs_physical_divergence": divergence,
            "contact_events": [event.to_dict() for event in self.contact_events],
        }

    # ── 指标汇总 ─────────────────────────────────────────────────────────

    def get_metrics(self) -> dict:
        """返回汇总指标字典（只含执行端自身物理/诊断事实）。

        规划失败遥测的最终键 ``planning_failed``/``planner_error`` 由编排层
        （EpisodeRunner）汇总，执行端不再重复上报（B1/D4，S11/C-002 语义已
        迁移）；本方法正常路径键集合与旧路径逐字一致（产物哈希不漂移）。
        """
        metrics = {
            "X_history": self.X_history,
            "U_history": self.U_history,
            "ball_pos_history": self.ball_pos_history,
            "distances_history": self.distances_history,
            "normal_align_history": self.normal_align_history,
            "ball_near_history": self.ball_near_history,
            "tube_ready_history": self.tube_ready_history,
            "pos_error_history": self.pos_error_history,
            "tcp_speed_history": self.tcp_speed_history,
            "tau_history": self.tau_history,
            "max_qdot_ratio": self.max_qdot_ratio,
            "max_tcp_speed": self.max_tcp_speed,
            "max_racket_face_speed": self.max_racket_face_speed,
            "total_mpc_steps": self.total_mpc_steps,
            "ball_was_hit": self.ball_was_hit,
            "hit_step": self.hit_step,
            "p_ee_at_hit": self.p_ee_at_hit,
            "ball_pos_at_hit": self.ball_pos_at_hit,
            "v_ee_at_hit": self.v_ee_at_hit,
            "active_contact": self.active_contact,
            "passive_contact": self.passive_contact,
            "ball_out_speed": self.ball_out_speed,
            "ball_out_vy": self.ball_out_vy,
            # 球-拍接近门控几何事实（Task 5：随产物记录，便于跨机器人对照）
            "proximity": {
                "ball_radius": self.ball_radius,
                "racket_radius": self.racket_radius,
                "proximity_margin": self.proximity_margin,
                "ball_near_threshold": self._ball_near_threshold,
            },
            # T6：新旧命中口径独立汇总（含全部接触事件）
            **self.contact_summary(),
        }
        return metrics
