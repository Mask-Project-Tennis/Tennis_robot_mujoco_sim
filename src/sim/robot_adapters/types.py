"""V12 机器人适配层共享类型与装配 helper（C1 拆分后的最底层模块）。

本模块由 ``src/sim/v12_robot_adapter.py`` 纯结构搬迁而来，职责：

- 定义 :class:`SimulationEnv` 结构协议（RM65 与 R1D 执行环境共同满足）；
- 定义 :class:`V12RobotBundle` 机器人事实集合，以及 :class:`XWallSpec` /
  :class:`ReplayState` / :class:`RobotGeometry` 数据事实；
- 提供 ``Array`` 类型别名；
- 提供 RM65 / R1D 两条装配路径共享的几何解析、增益广播与执行器配置 helper
  （按依赖方向放在最底层，供 :mod:`~src.sim.robot_adapters.rm65` 与
  :mod:`~src.sim.robot_adapters.r1d` 复用，避免任一装配模块成为另一模块的依赖）。

设计约束：
- 本模块不依赖 ``src.sim.episode`` / ``src.sim.artifacts`` / ``src.sim.v12_episode``；
- 顶层不加载模型、不启动仿真/线程、不写文件；
- 类型字段、私有字段、property 与错误文本均为原样搬迁，未改 ABI。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import mujoco
import numpy as np
from numpy.typing import NDArray

from src.ilqt.robot_limits import RobotLimits
from src.robot.model_factory import RacketAssembly, RobotModelBundle

if TYPE_CHECKING:
    from src.ilqt.robot_env_protocol import RobotEnv
    from src.sim.v12_config import ResolvedV12Config

Array = NDArray[np.float64]


@runtime_checkable
class SimulationEnv(Protocol):
    """V12 执行环境结构协议（``RM65Env`` / R1D ``ProfileSimEnv`` 共同满足）。

    管线只依赖本协议；实现方必须自洽地提供关节状态、球状态、末端几何与
    执行器配置入口。协议不规定内部数组布局，主动关节名与 qpos/qvel 地址
    由 ``V12RobotBundle`` 的按名绑定承载。
    """

    #: 主动关节自由度
    NQ: int
    #: 模型速度维数（RM65 含左臂与球 = 18；R1D 含球 = 13）
    NV: int
    #: 控制维数
    NU: int
    #: 执行环境状态维数（主动臂 q + qdot）
    NX: int
    #: MuJoCo 模型
    model: mujoco.MjModel
    #: MuJoCo 数据
    data: mujoco.MjData

    @property
    def dt(self) -> float:
        """仿真步长（秒）。"""

    @property
    def control_range(self) -> Array:
        """控制量允许范围，形状 ``(NU, 2)``。"""

    @property
    def torque_max(self) -> Array:
        """执行器力矩上限（绝对值），形状 ``(NU,)``。"""

    def get_arm_state(self) -> Array:
        """读取主动臂状态 ``[q, qdot]``。"""

    def set_arm_state(self, x: Array) -> None:
        """写入主动臂状态 ``[q, qdot]`` 并前向运动学。"""

    def reset(self, q0: Array | None = None) -> Array:
        """复位到初始姿态并返回主动臂状态。"""

    def get_ball_state(self) -> tuple[Array, Array]:
        """读取球位置与速度。"""

    def get_ball_pos(self) -> Array:
        """读取球位置，形状 ``(3,)``。"""

    def get_ball_vel(self) -> Array:
        """读取球速度，形状 ``(3,)``。"""

    def set_ball_state(self, pos: Array, vel: Array) -> None:
        """写入球位置与速度。"""

    def set_ball_vel(self, vel: Array) -> None:
        """只写入球速度（支持 3 维线速度或 6 维线速度+角速度）。"""

    def step_full(self, u: Array) -> tuple[Array, Array, Array]:
        """前进一步并返回 ``(主动臂状态, 球位置, 球速度)``。"""

    def get_ee_pos(self) -> Array:
        """读取球拍中心世界坐标，形状 ``(3,)``。"""

    def get_ee_vel(self) -> Array:
        """读取球拍中心世界线速度，形状 ``(3,)``。"""

    def get_ee_normal(self) -> Array:
        """读取拍面法向单位向量，形状 ``(3,)``。"""

    def get_racket_face_speed(self) -> float:
        """读取拍面中心速度标量（m/s）。"""

    def get_ee_angular_vel(self) -> Array:
        """读取末端角速度，形状 ``(3,)``。"""

    def step(self, u: Array) -> Array:
        """施加控制前进一步并返回主动臂状态。"""

    def set_arm_collision(self, enabled: bool) -> None:
        """开/关臂与球的碰撞通道（不改变非球几何掩码）。"""

    def update_kinematics(self) -> None:
        """刷新运动学量。"""

    def configure_actuator_mode(
        self,
        mode: str,
        kp: Array | None = None,
        kd: Array | None = None,
    ) -> None:
        """切换力矩/位置执行器模式。"""

    def configure_feedforward(self, enabled: bool) -> None:
        """开/关位置模式重力前馈。"""


@dataclass(frozen=True)
class XWallSpec:
    """X 墙语义描述 — 把 T0 的“世界 X 平面墙”抽象为可映射规格。

    Attributes:
        mode: ``"world_x"`` 表示世界坐标平面墙；``"body_plane"`` 表示以
            ``body_names`` 指向的机体系对称面为参照的平面。
        limit: 允许越界的坐标上限（世界系或机体局部系，按 ``mode`` 解释）。
        body_names: 用于 X 墙检查的几何体名称（RM65 为右臂链路）；
            R1D 为躯干体。
        protected_geom_names: 需要显式保护（禁止与球/自身接触）的几何名。
        enabled: 该墙是否在运行期启用。
        coordinate_frame: 坐标参照说明（``"world"`` / ``"torso_local"``）。
    """

    mode: Literal["world_x", "body_plane"]
    limit: float
    body_names: tuple[str, ...]
    protected_geom_names: tuple[str, ...]
    enabled: bool
    coordinate_frame: str


@dataclass(frozen=True)
class ReplayState:
    """按关节名的回放状态 — 不硬编码关节数，不假设前六维。

    Attributes:
        joint_positions: 关节名 → 关节角（弧度）。
        joint_velocities: 关节名 → 关节角速度（rad/s）。
        ball_position: 球世界位置，形状 ``(3,)``。
        ball_velocity: 球世界线速度，形状 ``(3,)``。
    """

    joint_positions: Mapping[str, float]
    joint_velocities: Mapping[str, float]
    ball_position: Array
    ball_velocity: Array


@dataclass(frozen=True)
class RobotGeometry:
    """机器人几何事实 — 名称与 MuJoCo 编译后 ID 一并给出。

    Attributes:
        racket_center_site: 球拍中心 site 名。
        racket_center_site_id: 球拍中心 site id。
        racket_face_geom: 拍面 geom 名。
        racket_face_geom_id: 拍面 geom id。
        ball_geom: 球 geom 名。
        ball_geom_id: 球 geom id。
        racket_body: 拍体 body 名。
        racket_body_id: 拍体 body id。
        flange_body: 法兰 body 名（拍体的安装父体）。
        flange_body_id: 法兰 body id。
        ball_joint: 球自由关节名。
        ball_joint_id: 球自由关节 id。
        racket_geom_names: 拍体下的全部 geom 名（手柄 + 拍面等）。
    """

    racket_center_site: str
    racket_center_site_id: int
    racket_face_geom: str
    racket_face_geom_id: int
    ball_geom: str
    ball_geom_id: int
    racket_body: str
    racket_body_id: int
    flange_body: str
    flange_body_id: int
    ball_joint: str
    ball_joint_id: int
    racket_geom_names: tuple[str, ...]


@dataclass
class V12RobotBundle:
    """V12 机器人事实集合 — 执行/规划环境、限位、几何与安全语义。

    该对象是 T5 ``run_v12_episode`` 构造仿真闭环的唯一机器人来源；它只提供
    事实与轻量访问器，不构造 ``EpisodeRunner``、不调用脚本 ``main()``。

    Attributes:
        robot_id: 机器人标识（``"rm65"`` / ``"unitree_r1d"``）。
        joint_names: 主动关节名（RM65 6 个，R1D 7 个，顺序为绑定顺序）。
        execution: 执行环境（``SimulationEnv``）。
        planning: 规划环境（``RobotEnv``；RM65 与 execution 为同一对象）。
        robot_limits: 关节/速度/力矩限位。
        init_q: 主动关节初始角，形状 ``(NQ,)``。
        geometry: 几何事实。
        protected_contacts: 禁止接触的几何对（名称对，空元组表示无显式对）。
        x_wall: X 墙语义映射。
        planning_env_factory: 构造独立规划环境实例的工厂（异步重规划用）；
            每次调用必须返回全新的 model/data，不得共享可变状态。
        backend: 实际求解后端事实（``"cpp"`` / ``"python"``）。
        racket: R1D 球拍装配参数化事实（RM65 为 None，走 legacy 模型内嵌球拍）。
        robot_model_bundle: R1D 模型/绑定/球拍装配原始事实（RM65 为 None）。
        physics_identity: A-102 有效物理身份（以构建后模型实际数组为准计算，
            R1D 装配时写入；RM65 及旧构造保持 ``None``）。
        ball_physics: 球物理解析值（R1D 来自 task/overlay 的
            ``BallPhysicsConfig``；RM65 保持 ``None``）。
    """

    robot_id: str
    joint_names: tuple[str, ...]
    execution: SimulationEnv
    planning: RobotEnv
    robot_limits: RobotLimits
    init_q: Array
    geometry: RobotGeometry
    protected_contacts: tuple[tuple[str, str], ...]
    x_wall: XWallSpec
    planning_env_factory: Callable[[], RobotEnv]
    backend: str = "auto"
    racket: RacketAssembly | None = None
    robot_model_bundle: RobotModelBundle | None = None
    _qpos_indices: tuple[int, ...] = field(default=(), repr=False)
    _qvel_indices: tuple[int, ...] = field(default=(), repr=False)
    _ball_qpos_start: int = field(default=-1, repr=False)
    _ball_qvel_start: int = field(default=-1, repr=False)
    # 调参评价恢复保持用的冻结 runtime PD 增益（position 模式由 actuator 使用；
    # torque 模式只用于恢复保持，不参与主控制）。旧构造点保持 None。
    hold_kp: Array | None = None
    hold_kd: Array | None = None
    # A-102 有效物理身份：R1D 装配时以构建后模型数组计算一次；旧构造/RM65
    # 保持 None（产物侧据此区分“未记录”与“已记录”，不回填、不伪造）。
    physics_identity: dict[str, Any] | None = None
    # 球物理解析值（C 的 BallPhysicsConfig 或等价字典）；None 表示未解析。
    ball_physics: Any = None

    @property
    def active_dof_indices(self) -> tuple[int, ...]:
        """主动关节在广义速度/力向量中的 dof 地址（只读，绑定顺序）。

        地址来自绑定事实 ``_qvel_indices``（按 ``active_joint_names`` 解析的
        ``jnt_dofadr``），消费方必须按该地址取 ``qfrc_actuator`` /
        ``qfrc_applied`` / ``mj_rne`` 偏置，不得用 ``[:nu]`` 前缀切片：
        R1D 执行模型 ``nv=13`` 时球自由关节 dof 为 ``0..5``，主动关节 dof
        为 ``6..12``，前缀切片会把球分量混入。

        Returns:
            主动关节 dof 地址，长度等于执行环境 ``NU``。

        Raises:
            ValueError: 绑定缺失/长度与 ``NU`` 不符/地址越界/地址重复。
        """
        indices = tuple(int(index) for index in self._qvel_indices)
        nu = int(self.execution.NU)
        if not indices:
            raise ValueError(
                f"{self.robot_id} bundle 未提供主动关节 dof 地址"
                "（_qvel_indices 为空，无法按绑定顺序取广义力）"
            )
        if len(indices) != nu:
            raise ValueError(
                f"主动关节 dof 地址长度 {len(indices)} 与执行环境 NU={nu} 不符"
            )
        if len(set(indices)) != len(indices):
            raise ValueError(f"主动关节 dof 地址存在重复：{indices}")
        nv = int(self.execution.model.nv)
        out_of_range = [index for index in indices if index < 0 or index >= nv]
        if out_of_range:
            raise ValueError(
                f"主动关节 dof 地址越界（执行模型 nv={nv}）：{out_of_range}"
            )
        return indices

    def reset(self) -> Array:
        """复位执行环境与规划环境，返回执行环境主动臂状态。

        Returns:
            主动臂状态 ``[q, qdot]``，形状 ``(NX,)``。
        """
        arm_state = np.asarray(
            self.execution.reset(self.init_q),
            dtype=np.float64,
        ).copy()
        if self.planning is not self.execution:
            self.planning.reset(self.init_q)
            ball_pos = self.execution.get_ball_pos()
            ball_vel = self.execution.get_ball_vel()
            self.planning.set_ball_state(ball_pos.copy(), ball_vel.copy())
        return arm_state

    def joint_qpos_index(self, joint_name: str) -> int:
        """按关节名返回 qpos 地址。

        Args:
            joint_name: 主动关节名。

        Returns:
            qpos 中的地址。

        Raises:
            KeyError: 关节名不在本 bundle 的主动关节集合内。
        """
        try:
            offset = self.joint_names.index(joint_name)
        except ValueError as exc:
            raise KeyError(
                f"关节 {joint_name!r} 不在 {self.robot_id} 主动关节集合 "
                f"{self.joint_names!r} 中"
            ) from exc
        return self._qpos_indices[offset]

    def get_replay_state(self) -> ReplayState:
        """按关节名读取回放状态（不硬编码 6 维）。

        Returns:
            当前执行环境关节位置/速度（按名）与球位置/线速度。

        Raises:
            RuntimeError: bundle 未提供按名绑定信息。
        """
        if not self._qpos_indices or self._ball_qpos_start < 0:
            raise RuntimeError(
                f"{self.robot_id} bundle 缺少按名绑定/球地址，无法读取回放状态"
            )
        data = self.execution.data
        qpos = np.asarray(data.qpos)
        qvel = np.asarray(data.qvel)
        positions = {
            name: float(qpos[index])
            for name, index in zip(self.joint_names, self._qpos_indices)
        }
        velocities = {
            name: float(qvel[index])
            for name, index in zip(self.joint_names, self._qvel_indices)
        }
        ball_position = np.array(
            qpos[self._ball_qpos_start : self._ball_qpos_start + 3],
            dtype=np.float64,
            copy=True,
        )
        ball_velocity = np.array(
            qvel[self._ball_qvel_start : self._ball_qvel_start + 3],
            dtype=np.float64,
            copy=True,
        )
        return ReplayState(
            joint_positions=positions,
            joint_velocities=velocities,
            ball_position=ball_position,
            ball_velocity=ball_velocity,
        )

    def set_replay_state(self, state: ReplayState) -> None:
        """按关节名写回放状态（不硬编码 6 维）。

        Args:
            state: 关节名 → 位置/速度映射，以及球位置/线速度。

        Raises:
            ValueError: 缺失某个主动关节名。
        """
        missing = [
            name for name in self.joint_names if name not in state.joint_positions
        ]
        if missing:
            raise ValueError(
                f"回放状态缺少关节位置：{missing!r}（需要 {self.joint_names!r}）"
            )
        missing_vel = [
            name for name in self.joint_names if name not in state.joint_velocities
        ]
        if missing_vel:
            raise ValueError(
                f"回放状态缺少关节速度：{missing_vel!r}（需要 {self.joint_names!r}）"
            )
        q = np.array(
            [state.joint_positions[name] for name in self.joint_names],
            dtype=np.float64,
        )
        qdot = np.array(
            [state.joint_velocities[name] for name in self.joint_names],
            dtype=np.float64,
        )
        self.execution.set_arm_state(np.concatenate([q, qdot]))
        self.execution.set_ball_state(
            np.asarray(state.ball_position, dtype=np.float64).copy(),
            np.asarray(state.ball_velocity, dtype=np.float64).copy(),
        )


def _mj_id(model: mujoco.MjModel, objtype: int, name: str, context: str) -> int:
    """按名称查询 MuJoCo 对象 id，缺失时给出明确错误。

    Args:
        model: MuJoCo 模型。
        objtype: ``mujoco.mjtObj`` 类型常量。
        name: 对象名。
        context: 错误信息中的上下文（中文说明）。

    Returns:
        对象 id。

    Raises:
        ValueError: 名称在模型中不存在。
    """
    obj_id = mujoco.mj_name2id(model, objtype, name)
    if obj_id < 0:
        raise ValueError(f"{context} {name!r} 不存在于模型中")
    return int(obj_id)


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    """按 body id 反查名称。

    Args:
        model: MuJoCo 模型。
        body_id: body id。

    Returns:
        body 名称。

    Raises:
        ValueError: body id 无名称（匿名 body 不可用于按名保护配置）。
    """
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(body_id))
    if name is None:
        raise ValueError(f"body id {body_id} 没有名称，无法参与按名保护配置")
    return str(name)


def _body_geom_names(model: mujoco.MjModel, body_id: int) -> tuple[str, ...]:
    """返回 body 下全部 geom 名。

    Args:
        model: MuJoCo 模型。
        body_id: body id。

    Returns:
        geom 名称元组。
    """
    start = int(model.body_geomadr[body_id])
    count = int(model.body_geomnum[body_id])
    names: list[str] = []
    for geom_id in range(start, start + count):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if name is None:
            raise ValueError(
                f"body {_body_name(model, body_id)!r} 下 geom id {geom_id} 无名称"
            )
        names.append(str(name))
    return tuple(names)


def _is_body_in_subtree(
    model: mujoco.MjModel, body_id: int, ancestor_id: int
) -> bool:
    """判断 body 是否位于 ancestor body 的子树内（含自身）。

    MuJoCo 的 world body（id 0）以自身为父，因此向上遍历到自父即终止。

    Args:
        model: MuJoCo 模型。
        body_id: 待判断 body id。
        ancestor_id: 子树根 body id。

    Returns:
        在子树内返回 True。
    """
    current = int(body_id)
    ancestor = int(ancestor_id)
    while True:
        if current == ancestor:
            return True
        parent = int(model.body_parentid[current])
        if parent == current:
            return False
        current = parent


def _validate_racket_face_contract(
    model: mujoco.MjModel,
    *,
    racket_body: str,
    racket_body_id: int,
    racket_center_site: str,
    racket_center_site_id: int,
    racket_face_geom: str,
    racket_face_geom_id: int,
    face_tolerance_m: float,
) -> None:
    """校验 TCP/拍面几何契约（A-104：不造校准，只拒绝不自洽模型）。

    校验项：

    1. ``racket_center`` site 必须直接挂在拍体 body 上（TCP 与拍体同刚体）；
    2. 拍体下每个 ``racket_geom`` 的 body 必须位于拍体子树内；
    3. 拍面 geom 的 body 必须位于拍体子树内；
    4. 初始位形（``qpos0``）下 ``racket_center`` site 世界坐标到拍面 geom
       中心距离不得超过 ``geom_rbound + face_tolerance_m``。

    Args:
        model: MuJoCo 模型。
        racket_body: 拍体 body 名（错误信息用）。
        racket_body_id: 拍体 body id。
        racket_center_site: 球拍中心 site 名（错误信息用）。
        racket_center_site_id: 球拍中心 site id。
        racket_face_geom: 拍面 geom 名（错误信息用）。
        racket_face_geom_id: 拍面 geom id。
        face_tolerance_m: 拍面容差（米）。

    Raises:
        ValueError: 任一项不自洽（错误信息含实测与期望值）。
    """
    tolerance = float(face_tolerance_m)
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError(
            "face_tolerance_m 必须为非负有限值，"
            f"收到 {face_tolerance_m!r}"
        )
    # 1) TCP site 必须挂在拍体 body 上（site_bodyid 是权威事实）。
    site_body_id = int(model.site_bodyid[racket_center_site_id])
    if site_body_id != int(racket_body_id):
        raise ValueError(
            f"球拍中心 site {racket_center_site!r} 必须挂在拍体 "
            f"{racket_body!r} 上：实测 site body id={site_body_id}，"
            f"期望拍体 body id={int(racket_body_id)}"
        )
    # 2) 拍体下全部 geom 必须属于拍体子树。
    for geom_name in _body_geom_names(model, racket_body_id):
        geom_id = _mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_name, "球拍 geom")
        geom_body_id = int(model.geom_bodyid[geom_id])
        if not _is_body_in_subtree(model, geom_body_id, racket_body_id):
            raise ValueError(
                f"拍体 {racket_body!r} 下 geom {geom_name!r} 的 body 不在拍体"
                f"子树内：实测 geom body id={geom_body_id}，期望子树根 "
                f"body id={int(racket_body_id)}"
            )
    # 3) 拍面 geom 必须属于拍体子树（允许挂在拍体的子 body 上）。
    face_body_id = int(model.geom_bodyid[racket_face_geom_id])
    if not _is_body_in_subtree(model, face_body_id, racket_body_id):
        raise ValueError(
            f"拍面 geom {racket_face_geom!r} 不属于拍体 {racket_body!r} "
            f"子树：实测 geom body id={face_body_id}，期望子树根 "
            f"body id={int(racket_body_id)}"
        )
    # 4) 初始位形下的 TCP—拍面中心距离容差：只校验、不做校准。
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    mujoco.mj_kinematics(model, data)
    site_pos = np.asarray(
        data.site_xpos[racket_center_site_id], dtype=np.float64
    )
    face_pos = np.asarray(
        data.geom_xpos[racket_face_geom_id], dtype=np.float64
    )
    distance = float(np.linalg.norm(site_pos - face_pos))
    rbound = float(model.geom_rbound[racket_face_geom_id])
    allowed = rbound + tolerance
    if not np.isfinite(distance) or distance > allowed:
        raise ValueError(
            f"球拍中心 site {racket_center_site!r} 初始位形到拍面 geom "
            f"{racket_face_geom!r} 中心距离 {distance!r} m 超过允许 "
            f"{allowed!r} m（拍面 rbound={rbound!r} + "
            f"face_tolerance_m={tolerance!r}）；实测 site="
            f"{site_pos.tolist()}、拍面中心={face_pos.tolist()}；"
            "拒绝静默校准，请修正模型/site/geom 定义"
        )


def _resolve_geometry(
    model: mujoco.MjModel,
    *,
    racket_center_site: str,
    racket_face_geom: str,
    racket_body: str,
    ball_geom: str,
    ball_joint: str,
    flange_body: str | None = None,
    require_tcp_in_racket: bool = True,
    face_tolerance_m: float = 0.05,
) -> RobotGeometry:
    """解析机器人几何事实（名称 + 编译后 id）。

    Args:
        model: MuJoCo 模型。
        racket_center_site: 球拍中心 site 名。
        racket_face_geom: 拍面 geom 名。
        racket_body: 拍体 body 名。
        ball_geom: 球 geom 名。
        ball_joint: 球自由关节名。
        flange_body: 法兰 body 名；None 时取拍体父 body。
        require_tcp_in_racket: 是否校验 TCP/拍面几何契约（A-104）。默认 True；
            旧模型/测试如显式关闭则跳过契约校验（仍解析 id）。
        face_tolerance_m: TCP site 到拍面 geom 中心的附加容差（米）。

    Returns:
        :class:`RobotGeometry`。

    Raises:
        ValueError: 名称缺失，或 ``require_tcp_in_racket`` 为真且 TCP/拍面
            契约不自洽。
    """
    racket_body_id = _mj_id(model, mujoco.mjtObj.mjOBJ_BODY, racket_body, "拍体")
    racket_center_site_id = _mj_id(
        model, mujoco.mjtObj.mjOBJ_SITE, racket_center_site, "球拍中心 site"
    )
    racket_face_geom_id = _mj_id(
        model, mujoco.mjtObj.mjOBJ_GEOM, racket_face_geom, "拍面 geom"
    )
    if require_tcp_in_racket:
        _validate_racket_face_contract(
            model,
            racket_body=racket_body,
            racket_body_id=racket_body_id,
            racket_center_site=racket_center_site,
            racket_center_site_id=racket_center_site_id,
            racket_face_geom=racket_face_geom,
            racket_face_geom_id=racket_face_geom_id,
            face_tolerance_m=float(face_tolerance_m),
        )
    if flange_body is None:
        flange_body = _body_name(model, int(model.body_parentid[racket_body_id]))
    return RobotGeometry(
        racket_center_site=racket_center_site,
        racket_center_site_id=racket_center_site_id,
        racket_face_geom=racket_face_geom,
        racket_face_geom_id=racket_face_geom_id,
        ball_geom=ball_geom,
        ball_geom_id=_mj_id(model, mujoco.mjtObj.mjOBJ_GEOM, ball_geom, "球 geom"),
        racket_body=racket_body,
        racket_body_id=racket_body_id,
        flange_body=flange_body,
        flange_body_id=_mj_id(
            model, mujoco.mjtObj.mjOBJ_BODY, flange_body, "法兰 body"
        ),
        ball_joint=ball_joint,
        ball_joint_id=_mj_id(
            model, mujoco.mjtObj.mjOBJ_JOINT, ball_joint, "球自由关节"
        ),
        racket_geom_names=_body_geom_names(model, racket_body_id),
    )


def _broadcast_gain(value: object, count: int, name: str) -> Array:
    """把标量/长度 1/长度 n 的增益广播为长度 n 数组。

    Args:
        value: 增益值（标量、长度 1 或长度 ``count`` 的序列）。
        count: 主动关节数。
        name: 用于错误信息的字段名。

    Returns:
        形状 ``(count,)`` 的 float64 数组。

    Raises:
        ValueError: 长度既不是 1 也不是 ``count``，或含非有限值。
    """
    array = np.asarray(value, dtype=np.float64).reshape(-1)
    if array.size == 1:
        array = np.full(count, float(array[0]), dtype=np.float64)
    elif array.size != count:
        raise ValueError(
            f"{name} 长度应为 1 或 {count}，实际为 {array.size}"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} 含非有限值：{array.tolist()}")
    return array


def _apply_actuator_configuration(
    env: SimulationEnv,
    config: ResolvedV12Config,
    *,
    runtime_kp: Array | None = None,
    runtime_kd: Array | None = None,
) -> None:
    """按 resolved 配置统一配置执行器模式（两种机器人同源分支）。

    RM65 与 R1D 的力矩/位置模式、增益广播、前馈开关都走本函数，避免两条
    构造路径出现行为分叉（brief §4.5）。

    Args:
        env: 目标执行/规划环境。
        config: resolved V12 配置。
        runtime_kp: position 模式下 config.kp 为 None 时的运行参数回退。
        runtime_kd: position 模式下 config.kd 为 None 时的运行参数回退。

    Raises:
        ValueError: actuator_mode 非法，或 position 模式缺少 kp/kd。
    """
    mode = str(config.actuator_mode)
    if mode == "torque":
        env.configure_actuator_mode("torque")
        return
    if mode != "position":
        raise ValueError(
            f"未知 actuator_mode={mode!r}，只支持 'torque' / 'position'"
        )
    kp_source = config.kp if config.kp is not None else runtime_kp
    kd_source = config.kd if config.kd is not None else runtime_kd
    if kp_source is None or kd_source is None:
        raise ValueError(
            "position 模式必须提供 kp/kd：resolved 配置缺失时需由 runtime "
            "参数回退（RM65 走 CLI/默认配置，R1D 走 runtime kp/kd）"
        )
    kp = _broadcast_gain(kp_source, int(env.NU), "kp")
    kd = _broadcast_gain(kd_source, int(env.NU), "kd")
    env.configure_actuator_mode("position", kp, kd)
    feedforward = True if config.feedforward is None else bool(config.feedforward)
    env.configure_feedforward(feedforward)
