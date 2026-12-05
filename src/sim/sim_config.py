"""R1D 仿真任务配置（SimTaskConfig）与严格仿真预检 — 阶段 3 Task 3.1。

职责：
- ``SimTaskConfig``：冻结 dataclass，描述一次仿真击球任务的几何名称、
  工作空间、球初态、步数上限、执行器模式与三个透传配置节
  （solver/mpc/cost，键由 3.5-3.8 消费方定义）。schema version=1；
  未知字段拒绝；数组复制为只读副本（不与输入别名）。
- ``load_sim_task_config``：从 YAML 加载并对照 ``RobotProfile`` 校验
  侧别（robot_id + joint_names 逐项同序），不靠文件名猜测侧别。
- ``validate_simulation_inputs``：严格仿真预检 — 先经 ``load_robot_model``
  从 ``model.jnt_range`` 回填 q_lower/q_upper（模型是位置限位唯一权威），
  再做 ``purpose="simulation"`` 完整性校验（未知/None 限值不得进入
  仿真执行器）；位置模式还要求 kp/kd 完整。

依赖方向：本模块（sim 层）依赖 robot 层（profile/runtime/model_factory，
后者引入 MuJoCo）；纯参数模块 ``runtime_parameters`` 不反向依赖本模块。
球的 free joint / geom 名称与保护 geom 对在此仅作字符串约定，存在性
校验由 3.2 的 ``build_tennis_scene`` 在带球场景中执行。

单位约定：m、s、rad、rad/s、rad/s²、N·m。
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NoReturn, cast

import numpy as np
import yaml

from src.robot.constants import (
    BALL_MASS,
    BALL_RADIUS,
    BOUNCE_RESTITUTION,
    BOUNCE_TANGENTIAL_FRICTION,
    R1D_RACKET_BODY,
)
from src.robot.robot_profile import RobotProfile
from src.robot.runtime_parameters import (
    RobotRuntimeParameters,
    validate_runtime_parameters,
)

logger = logging.getLogger(__name__)

# §共享接口契约中的数组类型别名
Array = np.ndarray

# 当前支持的仿真任务配置 schema 版本（必须为整数 1）
SUPPORTED_SCHEMA_VERSION = 1

# 合法执行器模式（位置模式为仿真 PD，不预设阶段 4 SDK 控制模式）
_ACTUATOR_MODES: tuple[str, ...] = ("torque", "position")

# 任务配置文件允许的顶层字段（未知字段一律拒绝，防拼写错误静默生效）
_TASK_FIELDS = (
    "schema_version",
    "robot_id",
    "joint_names",
    "ball_joint_name",
    "ball_geom_name",
    "racket_geom_names",
    "protected_geom_pairs",
    "workspace_center",
    "workspace_radius",
    "initial_ball_position",
    "initial_ball_velocity",
    "max_steps",
    "actuator_mode",
    "solver_config",
    "mpc_config",
    "cost_config",
)

# (3,) 只读向量字段
_VECTOR_FIELDS = (
    "workspace_center",
    "initial_ball_position",
    "initial_ball_velocity",
)

# 三个透传配置节（值结构由 3.5-3.8 消费方定义，此处只要求映射结构）
_CONFIG_SECTIONS = ("solver_config", "mpc_config", "cost_config")

# 任务配置文件可选顶层字段（缺省不报错；缺省语义见 resolve_ball_physics 等）
_OPTIONAL_TASK_FIELDS = ("physics", "racket_body_name")

# physics 节允许的键与必填键（ball_mass 可省略，缺省用 constants.BALL_MASS）
_PHYSICS_FIELDS = (
    "source",
    "provisional",
    "ball_radius",
    "bounce_restitution",
    "bounce_friction",
    "ball_mass",
)
_PHYSICS_REQUIRED_FIELDS = (
    "source",
    "provisional",
    "ball_radius",
    "bounce_restitution",
    "bounce_friction",
)


@dataclass(frozen=True)
class BallPhysicsConfig:
    """球物理参数（半径/恢复系数/切向摩擦/质量）— ``physics`` 节解析结果。

    数值来自仿真任务配置的 ``physics`` 节；缺节时由
    :func:`resolve_ball_physics` 回退到 ``src/robot/constants.py`` 的标称值并
    保留 provisional 语义。所有数值为仿真/估算口径，不得转述为真机实测值。

    Attributes:
        ball_radius: 球半径（m），有限正数。
        bounce_restitution: 法向恢复系数，范围 [0, 1]。
        bounce_friction: 落地弹跳切向速度保留比例，范围 [0, 1]
            （0=完全吸收切向速度，1=无切向损失）。
        ball_mass: 球质量（kg），有限正数。
        source: 数值来源说明（任务配置路径或 "constants.py"）。
        provisional: 是否为临时/估算值；True 表示非真机权威数值。
    """

    ball_radius: float
    bounce_restitution: float
    bounce_friction: float
    ball_mass: float
    source: str
    provisional: bool

    def __post_init__(self) -> None:
        """校验数值有限性/范围与来源元数据（bool 不作为数值接受）。"""
        context = "构造输入"
        object.__setattr__(
            self,
            "ball_radius",
            _positive_float(self.ball_radius, "ball_radius", context),
        )
        object.__setattr__(
            self,
            "ball_mass",
            _positive_float(self.ball_mass, "ball_mass", context),
        )
        for name in ("bounce_restitution", "bounce_friction"):
            value = _finite_float(getattr(self, name), name, context)
            if not 0.0 <= value <= 1.0:
                _reject(name, f"{value} 超出 [0, 1]", context)
            object.__setattr__(self, name, value)
        if not isinstance(self.source, str) or not self.source.strip():
            _reject("source", "必须是非空字符串", context)
        if not isinstance(self.provisional, bool):
            _reject("provisional", "必须是布尔值", context)


@dataclass(frozen=True)
class SimTaskConfig:
    """仿真击球任务配置 — 几何名称/工作空间/球初态/执行器模式。

    Attributes:
        robot_id: 机器人身份标识，须与 profile.robot_id 一致。
        joint_names: 主动关节名，须与 profile.active_joint_names 逐项同序
            （task 配置以 robot_id+joint_names 校验侧别，不靠文件名猜测）。
        ball_joint_name: 网球 free joint 名（3.2 带球场景按名组装/解析）。
        ball_geom_name: 网球碰撞 geom 名。
        racket_geom_names: 球拍碰撞 geom 名元组（至少一个）。
        protected_geom_pairs: 禁止接触的 geom 名对（碰撞保护语义，
            由 3.2 解析为 geom id 对；球拍击球接触不在此列）。
        workspace_center: (3,) 击球工作区中心（世界系，m）。
        workspace_radius: 工作区半径（m），须为正。
        initial_ball_position: (3,) 球初始位置（世界系，m）。
        initial_ball_velocity: (3,) 球初始速度（世界系，m/s）。
        max_steps: 单次 episode 最大步数（正整数）。
        actuator_mode: 执行器模式，"torque" 或 "position"（仿真 PD）。
        solver_config: 求解器透传配置（3.5 消费）。
        mpc_config: MPC 透传配置（3.8 消费）。
        cost_config: 代价权重透传配置（3.6 消费）。
        ball_physics: 可选球物理参数；None = 未提供 physics 节，由
            :func:`resolve_ball_physics` 回退 constants 标称值并 warning。
        racket_body_name: 球拍安装链根 body 名（默认 constants.R1D_RACKET_BODY），
            供带球场景跳过拍子树 geom 时按名解析，不再硬编码字面量。
    """

    robot_id: str
    joint_names: tuple[str, ...]
    ball_joint_name: str
    ball_geom_name: str
    racket_geom_names: tuple[str, ...]
    protected_geom_pairs: tuple[tuple[str, str], ...]
    workspace_center: Array
    workspace_radius: float
    initial_ball_position: Array
    initial_ball_velocity: Array
    max_steps: int
    actuator_mode: Literal["torque", "position"]
    solver_config: dict[str, Any]
    mpc_config: dict[str, Any]
    cost_config: dict[str, Any]
    ball_physics: BallPhysicsConfig | None = None
    racket_body_name: str = R1D_RACKET_BODY

    def __post_init__(self) -> None:
        """冻结数组为只读 float64 副本、dict 浅拷贝、校验标量与名称。"""
        context = f"robot_id: {self.robot_id}"
        object.__setattr__(self, "joint_names", tuple(self.joint_names))
        object.__setattr__(
            self, "racket_geom_names", tuple(self.racket_geom_names)
        )
        object.__setattr__(
            self,
            "protected_geom_pairs",
            tuple(
                (str(pair[0]), str(pair[1]))
                for pair in self.protected_geom_pairs
            ),
        )
        for field in _VECTOR_FIELDS:
            object.__setattr__(
                self, field, _readonly_vector(getattr(self, field), field, context)
            )
        object.__setattr__(
            self,
            "workspace_radius",
            _positive_float(self.workspace_radius, "workspace_radius", context),
        )
        object.__setattr__(
            self, "max_steps", _positive_int(self.max_steps, "max_steps", context)
        )
        if self.actuator_mode not in _ACTUATOR_MODES:
            _reject(
                "actuator_mode",
                f"{self.actuator_mode!r} 不在支持模式 {_ACTUATOR_MODES} 中",
                context,
            )
        for field in _CONFIG_SECTIONS:
            value = getattr(self, field)
            if not isinstance(value, dict):
                _reject(field, "必须是映射结构", context)
            object.__setattr__(self, field, dict(value))
        if self.ball_physics is not None and not isinstance(
            self.ball_physics, BallPhysicsConfig
        ):
            _reject(
                "ball_physics", "必须是 BallPhysicsConfig 或 None", context
            )
        if not isinstance(self.racket_body_name, str) or not (
            self.racket_body_name.strip()
        ):
            _reject("racket_body_name", "必须是非空字符串", context)
        object.__setattr__(self, "racket_body_name", self.racket_body_name.strip())
        _check_names(self, context)


def load_sim_task_config(path: Path, profile: RobotProfile) -> SimTaskConfig:
    """从 YAML 文件加载仿真任务配置并对照 profile 校验侧别。

    Args:
        path: 任务配置 YAML 文件路径（如 configs/r1d_sim_left.yaml）。
        profile: 机器人描述，作为身份与关节顺序的校验基准。

    Returns:
        不可变的 SimTaskConfig 实例（数组为只读副本）。

    Raises:
        FileNotFoundError: 任务配置文件不存在或不是常规文件。
        ValueError: 结构错误、未知/缺失字段、schema 版本不支持、
            向量维数/NaN/非正标量、actuator_mode 非法，或
            robot_id/joint_names 与 profile 不一致（不靠文件名猜测侧别）。
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"任务配置文件不存在或不是常规文件: {path}")

    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"任务配置文件必须是映射结构（文件: {path}）")

    # 未知字段检查（先于字段级校验，尽早暴露拼写错误）
    known_fields = set(_TASK_FIELDS) | set(_OPTIONAL_TASK_FIELDS)
    unknown = sorted(map(str, set(raw) - known_fields))
    if unknown:
        raise ValueError(f"未知字段 {unknown}（文件: {path}）")
    for field in _TASK_FIELDS:
        if field not in raw:
            raise ValueError(f"缺少字段 {field}（文件: {path}）")

    _require_schema_version(raw, path)

    robot_id = _require_str(raw, "robot_id", path)
    if robot_id != profile.robot_id:
        _reject(
            "robot_id",
            f"'{robot_id}' 与 profile.robot_id '{profile.robot_id}' 不一致"
            f"（任务配置: {path}）",
            f"robot_id: {profile.robot_id}",
        )

    joint_names = _require_name_list(raw, "joint_names", path)
    if joint_names != tuple(profile.active_joint_names):
        _reject(
            "joint_names",
            f"{list(joint_names)} 与 profile.active_joint_names "
            f"{list(profile.active_joint_names)} 不一致（须逐项同序；"
            f"任务配置: {path}）",
            f"robot_id: {profile.robot_id}",
        )

    vectors = {
        field: _require_vector(raw, field, path) for field in _VECTOR_FIELDS
    }

    return SimTaskConfig(
        robot_id=robot_id,
        joint_names=joint_names,
        ball_joint_name=_require_str(raw, "ball_joint_name", path),
        ball_geom_name=_require_str(raw, "ball_geom_name", path),
        racket_geom_names=_require_name_list(
            raw, "racket_geom_names", path, allow_empty=False
        ),
        protected_geom_pairs=_require_pair_list(raw, path),
        workspace_center=vectors["workspace_center"],
        workspace_radius=_positive_float(
            raw["workspace_radius"], "workspace_radius", f"文件: {path}"
        ),
        initial_ball_position=vectors["initial_ball_position"],
        initial_ball_velocity=vectors["initial_ball_velocity"],
        max_steps=_positive_int(raw["max_steps"], "max_steps", f"文件: {path}"),
        actuator_mode=cast(
            Literal["torque", "position"], _require_actuator_mode(raw, path)
        ),
        solver_config=_require_mapping(raw, "solver_config", path),
        mpc_config=_require_mapping(raw, "mpc_config", path),
        cost_config=_require_mapping(raw, "cost_config", path),
        ball_physics=_require_ball_physics(raw, path),
        racket_body_name=_require_optional_name(
            raw, "racket_body_name", path, default=R1D_RACKET_BODY
        ),
    )


def resolve_ball_physics(task: SimTaskConfig) -> BallPhysicsConfig:
    """解析生效的球物理参数（缺 physics 节回退 constants 标称值并 warning）。

    供 ``build_tennis_scene``/``ProfileSimEnv``/R1D 构建链读取「唯一生效」的
    球半径、恢复系数、切向摩擦与质量，避免各处再写字面量副本。

    Args:
        task: 仿真任务配置；``ball_physics`` 非 None 时直接返回其配置。

    Returns:
        生效的 BallPhysicsConfig；缺节时返回由 ``src/robot/constants.py``
        标称值构造的配置（source="constants.py"、provisional=True）。
    """
    if task.ball_physics is not None:
        return task.ball_physics
    logger.warning(
        "仿真任务配置未提供 physics 节，球物理回退 src/robot/constants.py "
        "标称值（ball_radius=%s, bounce_restitution=%s, bounce_friction=%s, "
        "ball_mass=%s；为 provisional 标称口径，不代表真机权威测量）",
        BALL_RADIUS,
        BOUNCE_RESTITUTION,
        BOUNCE_TANGENTIAL_FRICTION,
        BALL_MASS,
    )
    return BallPhysicsConfig(
        ball_radius=BALL_RADIUS,
        bounce_restitution=BOUNCE_RESTITUTION,
        bounce_friction=BOUNCE_TANGENTIAL_FRICTION,
        ball_mass=BALL_MASS,
        source="constants.py",
        provisional=True,
    )


def validate_simulation_inputs(
    profile: RobotProfile,
    parameters: RobotRuntimeParameters,
    task: SimTaskConfig,
) -> None:
    """严格仿真预检：模型回填 q 限位后校验限值完整性与侧别一致性。

    流程：
    1. task 与 profile 的身份/关节序一致性（防御手构对象，与加载路径
       同规则）；
    2. ``load_robot_model`` 组装模型并从 ``model.jnt_range`` 回填
       q_lower/q_upper（模型是位置限位唯一权威；显式提供且不一致即拒绝）；
    3. ``validate_runtime_parameters(purpose="simulation")``：全部动态
       限值必须完整有限，未知（None）限值不得进入仿真执行器；
    4. ``actuator_mode == "position"`` 时 kp/kd 必须完整（仿真 PD 增益）。

    Args:
        profile: 机器人描述（robot_id 须为 unitree_r1d）。
        parameters: 仿真运行参数（q_lower/q_upper 通常为 None，由模型回填）。
        task: 仿真任务配置。

    Raises:
        ValueError: 身份/关节序不一致、模型组装或限位回填失败、
            simulation 完整性校验失败，或位置模式缺 kp/kd。
    """
    # MuJoCo 模型装配只在真正做仿真预检时局部导入：纯配置解析（如 plan-only
    # 清单展开）不得因导入本模块而加载 MuJoCo。模型装配与校验语义不变。
    from src.robot.model_factory import load_robot_model

    context = f"robot_id: {profile.robot_id}，来源: {parameters.source}"
    if task.robot_id != profile.robot_id:
        _reject(
            "robot_id",
            f"task.robot_id '{task.robot_id}' 与 profile.robot_id "
            f"'{profile.robot_id}' 不一致",
            context,
        )
    if tuple(task.joint_names) != tuple(profile.active_joint_names):
        _reject(
            "joint_names",
            f"task {list(task.joint_names)} 与 profile.active_joint_names "
            f"{list(profile.active_joint_names)} 不一致（须逐项同序）",
            context,
        )

    # 先模型回填 q 限位（jnt_range），再做 simulation 完整性预检；
    # load_robot_model 内部含模型形状/初态/显式限位一致性校验。
    bundle = load_robot_model(profile, parameters)
    validate_runtime_parameters(
        bundle.parameters, profile, purpose="simulation"
    )

    # 位置模式是仿真 PD：必须有 kp/kd 才能构成执行器闭环
    if task.actuator_mode == "position":
        missing = [
            field
            for field in ("kp", "kd")
            if getattr(bundle.parameters, field) is None
        ]
        if missing:
            _reject(
                "/".join(missing),
                "position 模式需要完整 kp/kd 仿真 PD 增益，"
                "当前为 None（不得隐式补默认值）",
                context,
            )


# ---------- 底层校验/转换辅助 ----------


def _reject(field: str, message: str, context: str) -> NoReturn:
    """抛出含字段名与上下文的 ValueError（统一错误格式）。

    Raises:
        ValueError: 始终抛出（NoReturn 供类型收窄）。
    """
    raise ValueError(f"字段 {field} {message}（{context}）")


def _readonly_vector(value: Any, field: str, context: str) -> Array:
    """把 (3,) 向量复制为只读 float64 副本并校验有限性。

    Raises:
        ValueError: 形状不是 (3,) 或含 NaN/Inf。
    """
    array = np.array(value, dtype=np.float64)
    if array.shape != (3,):
        _reject(field, f"形状 {array.shape} 应为 (3,)", context)
    if not bool(np.all(np.isfinite(array))):
        _reject(field, "含 NaN/Inf", context)
    array.setflags(write=False)
    return array


def _positive_float(value: Any, field: str, context: str) -> float:
    """把标量转为严格正的有限 float。

    Raises:
        ValueError: 值是 bool、非数值、NaN/Inf 或非正数。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _reject(field, "必须是数值标量（bool 不作为数值接受）", context)
    result = float(value)
    if not math.isfinite(result):
        _reject(field, "含 NaN/Inf", context)
    if not result > 0:
        _reject(field, f"{result} 必须为正数", context)
    return result


def _finite_float(value: Any, field: str, context: str) -> float:
    """把标量转为有限 float（bool/非数值/NaN/Inf 拒绝）。

    Raises:
        ValueError: 值是 bool、非数值类型或 NaN/Inf。
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _reject(field, "必须是数值标量（bool 不作为数值接受）", context)
    result = float(value)
    if not math.isfinite(result):
        _reject(field, "含 NaN/Inf", context)
    return result


def _positive_int(value: Any, field: str, context: str) -> int:
    """把标量转为严格正整数（bool 拒绝）。

    Raises:
        ValueError: 值是 bool、非整数类型或非正数。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        _reject(field, "必须是整数（bool 不作为整数接受）", context)
    if value <= 0:
        _reject(field, f"{value} 必须为正整数", context)
    return value


def _check_names(task: SimTaskConfig, context: str) -> None:
    """校验名称类字段：非空、无重复、保护对结构完整。"""
    if not task.joint_names:
        _reject("joint_names", "不能为空", context)
    for field, names in (
        ("joint_names", task.joint_names),
        ("racket_geom_names", task.racket_geom_names),
    ):
        if any(not str(name).strip() for name in names):
            _reject(field, "含空字符串元素", context)
        duplicates = sorted(
            {name for name in names if names.count(name) > 1}
        )
        if duplicates:
            _reject(field, f"存在重复名称: {duplicates}", context)
    if not task.racket_geom_names:
        _reject("racket_geom_names", "不能为空（至少一个球拍 geom）", context)
    if not task.protected_geom_pairs:
        _reject("protected_geom_pairs", "不能为空（至少一对保护几何）", context)
    for pair in task.protected_geom_pairs:
        if len(pair) != 2:
            _reject(
                "protected_geom_pairs",
                f"{list(pair)} 必须是两个名称的 geom 对",
                context,
            )
        if any(not str(name).strip() for name in pair):
            _reject("protected_geom_pairs", "含空字符串名称", context)


# ---------- YAML 解析辅助（错误消息均含文件路径） ----------


def _require_schema_version(raw: dict[str, Any], path: Path) -> int:
    """校验 schema_version 字段（bool 不视为合法整数，必须为 1）。"""
    value = raw.get("schema_version")
    if isinstance(value, bool) or not isinstance(value, int):
        _reject("schema_version", "必须是整数", f"文件: {path}")
    if value != SUPPORTED_SCHEMA_VERSION:
        _reject(
            "schema_version",
            f"不支持: {value}（当前支持 {SUPPORTED_SCHEMA_VERSION}）",
            f"文件: {path}",
        )
    return value


def _require_str(raw: dict[str, Any], field: str, path: Path) -> str:
    """校验非空字符串字段。"""
    value = raw.get(field)
    if not isinstance(value, str) or not value.strip():
        _reject(field, "必须是非空字符串", f"文件: {path}")
    return value


def _require_ball_physics(
    raw: dict[str, Any], path: Path
) -> BallPhysicsConfig | None:
    """解析可选 physics 节：null/缺省 → None；映射 → 严格解析球物理参数。

    节内 source/provisional/ball_radius/bounce_restitution/bounce_friction
    必填，ball_mass 可省略（缺省 constants.BALL_MASS）；未知键拒绝。

    Raises:
        ValueError: 结构错误、未知/缺失键、类型不符或数值越界。
    """
    value = raw.get("physics")
    if value is None:
        return None
    if not isinstance(value, dict):
        _reject("physics", "必须是映射结构或 null", f"文件: {path}")
    unknown = sorted(map(str, set(value) - set(_PHYSICS_FIELDS)))
    if unknown:
        _reject("physics", f"含未知键 {unknown}", f"文件: {path}")
    for key in _PHYSICS_REQUIRED_FIELDS:
        if key not in value:
            _reject("physics", f"缺少键 {key}", f"文件: {path}")

    source = value["source"]
    if not isinstance(source, str) or not source.strip():
        _reject("physics.source", "必须是非空字符串", f"文件: {path}")
    provisional = value["provisional"]
    if not isinstance(provisional, bool):
        _reject("physics.provisional", "必须是布尔值", f"文件: {path}")

    scalars = {
        field: _finite_float(
            value[field], f"physics.{field}", f"文件: {path}"
        )
        for field in (
            "ball_radius",
            "bounce_restitution",
            "bounce_friction",
        )
    }
    if "ball_mass" in value:
        ball_mass = _finite_float(
            value["ball_mass"], "physics.ball_mass", f"文件: {path}"
        )
    else:
        ball_mass = BALL_MASS

    return BallPhysicsConfig(
        ball_radius=scalars["ball_radius"],
        bounce_restitution=scalars["bounce_restitution"],
        bounce_friction=scalars["bounce_friction"],
        ball_mass=ball_mass,
        source=source.strip(),
        provisional=provisional,
    )


def _require_optional_name(
    raw: dict[str, Any], field: str, path: Path, *, default: str
) -> str:
    """解析可选名称字段：缺省/None → default；给出时须为非空字符串。"""
    value = raw.get(field)
    if value is None:
        return default
    if not isinstance(value, str) or not value.strip():
        _reject(field, "必须是非空字符串", f"文件: {path}")
    return value.strip()


def _require_name_list(
    raw: dict[str, Any], field: str, path: Path, *, allow_empty: bool = True
) -> tuple[str, ...]:
    """校验名称列表字段：字符串列表、元素非空且不重复。"""
    value = raw.get(field)
    if not isinstance(value, list) or any(
        not isinstance(item, str) for item in value
    ):
        _reject(field, "必须是字符串列表", f"文件: {path}")
    if not allow_empty and not value:
        _reject(field, "不能为空列表", f"文件: {path}")
    names = tuple(value)
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        _reject(field, f"存在重复名称: {duplicates}", f"文件: {path}")
    if any(not n.strip() for n in names):
        _reject(field, "含空字符串元素", f"文件: {path}")
    return names


def _require_pair_list(
    raw: dict[str, Any], path: Path
) -> tuple[tuple[str, str], ...]:
    """校验 protected_geom_pairs：非空、每项为两个非空字符串的列表。"""
    value = raw.get("protected_geom_pairs")
    if not isinstance(value, list) or not value:
        _reject("protected_geom_pairs", "必须是非空列表", f"文件: {path}")
    pairs: list[tuple[str, str]] = []
    for item in value:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or any(not isinstance(name, str) or not name.strip() for name in item)
        ):
            _reject(
                "protected_geom_pairs",
                f"{item} 必须是两个非空字符串名称的列表",
                f"文件: {path}",
            )
        pairs.append((item[0], item[1]))
    return tuple(pairs)


def _require_vector(raw: dict[str, Any], field: str, path: Path) -> Array:
    """校验 (3,) 数值向量字段（bool/字符串/NaN/Inf 拒绝）。"""
    value = raw.get(field)
    if not isinstance(value, list):
        _reject(field, "必须是数值列表", f"文件: {path}")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float))
        for item in value
    ):
        _reject(
            field, "必须是数值列表（bool/字符串不作为数值接受）", f"文件: {path}"
        )
    return _readonly_vector(value, field, f"文件: {path}")


def _require_actuator_mode(raw: dict[str, Any], path: Path) -> str:
    """校验 actuator_mode 字面量。"""
    value = raw.get("actuator_mode")
    if not isinstance(value, str) or value not in _ACTUATOR_MODES:
        _reject(
            "actuator_mode",
            f"{value!r} 不在支持模式 {_ACTUATOR_MODES} 中",
            f"文件: {path}",
        )
    return value


def _require_mapping(raw: dict[str, Any], field: str, path: Path) -> dict[str, Any]:
    """校验透传配置节为映射结构（键结构由 3.5-3.8 消费方定义）。"""
    value = raw.get(field)
    if not isinstance(value, dict):
        _reject(field, "必须是映射结构", f"文件: {path}")
    return dict(value)
