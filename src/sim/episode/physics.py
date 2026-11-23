"""R1D 调参 P3 物理失配覆盖（T1）。

设计原则（见 ``docs/experiments/design/r1d_v12_parallel_tuning.md`` §5/§6）：

* **只改执行模型**（``bundle.execution``）；规划模型（``bundle.planning``）
  始终保持标称估计，不允许把“执行侧真实参数”泄漏进规划器；
* **共享模型拒绝**：执行/规划必须是独立 ``MjModel`` 实例（``execution is
  planning`` 或 ``execution.model is planning.model`` 一律 ``ValueError``），
  且在参数 mutation 之前拒绝，避免污染规划模型；该前置拒绝路径不写执行模型。
  写入开始后的底层刷新或其他异常不做通用事务回滚保证；
* 每个条件在构造环境后、首次 ``reset``/首步前应用；
* **派生常量审计**：快照额外记录 ``dof_M0`` / ``dof_invweight0`` 与球拍
  ``body_subtreemass`` / ``body_invweight0``（均为 ``mj_setConst`` 派生量）。
  参数 mutation 全部完成后，只在执行模型上调用一次
  :func:`src.utils.mujoco_model_state.refresh_model_constants`（内部用 scratch
  ``MjData`` 调 ``mj_setConst``）；不重建环境、不调用 reset/forward/step，
  live ``MjData`` 仍由常规 reset/forward 更新；
* 每个条件的快照保存执行/规划两套实际数组（含派生常量）与 SHA256，产物可
  审计、可还原；``sha256`` 现在覆盖含新增派生字段的完整状态，因此同参数
  快照的 sha256 与 S2 修复前不同属预期，旧读者忽略未知字段即可
  （schema 仍为 ``r1d_tuning_physics_v1``，新增字段为向后兼容增量）；
* 球拍质量缩放同时缩放质量与主惯量，保持几何/质心不变；
* **有效物理身份**（A-102）：:func:`effective_physics_identity` 以构建后
  ``MjModel`` 实际数组为准计算 ``r1d_effective_physics_v1`` 身份（文件哈希
  只是物理文件哈希，不含生效条件/运行时注入值，二者语义不同）；同一回合
  只计算一次，写入 ``V12RobotBundle.physics_identity`` 与产物。

本模块不导入 episode 执行/编排模块，只依赖 ``V12RobotBundle`` 的公开事实
与 MuJoCo 模型字段。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from src.robot.constants import R1D_RACKET_BODY
from src.utils.mujoco_model_state import refresh_model_constants

PHYSICS_SCHEMA = "r1d_tuning_physics_v1"

# R1D 球拍刚体名：单一来源 ``src/robot/constants.py``（A-104）；本模块私有别名
# 与 constants 同对象，禁止出现第二份字符串副本。
_R1D_RACKET_BODY: str = R1D_RACKET_BODY

# R1D 标称执行侧弹跳恢复系数（T7 冻结值）。
_DEFAULT_RESTITUTION = 0.75

# 有效物理身份版本（A-102）：以构建后模型对象为准，而不是物理文件 sha256。
EFFECTIVE_PHYSICS_IDENTITY_VERSION = "r1d_effective_physics_v1"

# 身份 hash 覆盖的 opt 字段：整型/枚举与浮点分开比较（浮点用 1e-12 容差）。
_OPT_INT_FIELDS = ("integrator", "cone", "jacobian", "solver", "iterations")
_OPT_FLOAT_FIELDS = ("timestep", "tolerance")

# 身份 hash 覆盖的执行器数组（个别字段在旧 MuJoCo 上可能缺失，用 getattr 兼容）。
_ACTUATOR_ARRAY_FIELDS = (
    "gainprm",
    "biasprm",
    "biastype",
    "ctrlrange",
    "forcerange",
    "ctrllimited",
    "forcelimited",
    "gear",
    "dyntype",
    "dynprm",
)

# 身份 hash 覆盖的关节数组（execution/planning 两模型逐关节比较）。
_JOINT_ARRAY_FIELDS = ("dof_damping", "dof_armature", "dof_frictionloss")

# 关节数组的中文标签（错误信息里指出具体不一致字段）。
_JOINT_ARRAY_LABELS = {
    "dof_damping": "关节阻尼",
    "dof_armature": "关节 armature",
    "dof_frictionloss": "关节摩擦损失",
}


def _canonical_json(payload: Any) -> str:
    """返回排序、紧凑、拒绝 NaN 的规范 JSON 文本。"""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _sha256_payload(payload: Any) -> str:
    """返回规范 JSON 的 SHA256。"""
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    """返回数组 dtype/shape/内容的 SHA256。"""
    arr = np.ascontiguousarray(array, dtype=np.float64)
    digest = hashlib.sha256()
    digest.update(str(arr.shape).encode("utf-8"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PhysicsOverride:
    """P3 物理失配条件（只作用于执行模型）。

    Attributes:
        condition_id: 条件标识（进入 task 身份与物理快照）。
        damping_scale: 关节阻尼乘数。
        armature_scale: 关节 armature 乘数。
        racket_mass_scale: 球拍质量/惯量乘数。
        restitution: 执行侧弹跳恢复系数；``None`` 表示保持标称值。
        apply_to: 仅允许 ``"execution_only"``。
        notes: 人工备注。
    """

    condition_id: str = "nominal"
    damping_scale: float = 1.0
    armature_scale: float = 1.0
    racket_mass_scale: float = 1.0
    restitution: float | None = None
    apply_to: str = "execution_only"
    notes: str = ""

    def __post_init__(self) -> None:
        """校验乘数/恢复系数/作用域。"""
        if not str(self.condition_id):
            raise ValueError("condition_id 不能为空")
        for name in (
            "damping_scale",
            "armature_scale",
            "racket_mass_scale",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} 必须为正有限值，收到 {value!r}")
        if self.restitution is not None:
            value = float(self.restitution)
            if not math.isfinite(value) or value < 0.0 or value > 1.0:
                raise ValueError(
                    f"restitution 必须在 [0,1] 内，收到 {self.restitution!r}"
                )
        if str(self.apply_to) != "execution_only":
            raise ValueError(
                "P3 物理覆盖只允许 apply_to='execution_only'，"
                f"收到 {self.apply_to!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        """转换为 JSON 原生字典。"""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PhysicsOverride:
        """从 T0 ``PhysicalCondition`` 字典恢复；忽略未知键。"""
        known = {item.name for item in dataclasses.fields(cls)}
        return cls(**{key: value for key, value in payload.items() if key in known})


def _active_qvel_indices(bundle: Any) -> tuple[int, ...]:
    """返回执行模型主动关节的 qvel 地址。"""
    indices = tuple(int(i) for i in getattr(bundle, "_qvel_indices", ()))
    if not indices:
        raise ValueError(
            "V12RobotBundle 缺少 _qvel_indices，无法应用 P3 关节物理覆盖"
        )
    return indices


def _planning_qvel_indices(bundle: Any, model: Any) -> tuple[int, ...]:
    """按关节名返回规划模型的 qvel 地址。

    执行模型含球自由关节，arm 的 qvel 地址会整体后移；规划模型不含球，
    因此不能复用执行模型的 ``_qvel_indices``。
    """
    import mujoco

    indices: list[int] = []
    for name in getattr(bundle, "joint_names", ()):
        joint_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, str(name)))
        if joint_id < 0:
            raise ValueError(f"规划模型中找不到关节 {name!r}")
        indices.append(int(model.jnt_dofadr[joint_id]))
    if not indices:
        raise ValueError("V12RobotBundle 缺少 joint_names，无法索引规划模型")
    return tuple(indices)


def _body_id(model: Any, name: str) -> int:
    """按名查 MuJoCo body id；缺失抛 ``ValueError``。"""
    import mujoco

    bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    if bid < 0:
        raise ValueError(f"执行模型中找不到 body {name!r}，无法缩放球拍质量")
    return bid


def _validate_qvel_indices(model: Any, indices: tuple[int, ...], *, label: str) -> None:
    """校验 qvel 地址落在模型 ``nv`` 范围内。

    该校验在任何 mutation 之前执行：坏地址走该前置拒绝路径时执行模型尚未
    写入。写入开始后的异常（含底层 ``mj_setConst`` 或数组写入异常）不在此
    承诺内，本模块不做通用回滚。
    """
    nv = int(model.nv)
    for index in indices:
        if index < 0 or index >= nv:
            raise ValueError(
                f"{label}模型 qvel 地址越界：{index!r} 不在 [0, {nv}) 范围内"
            )


def _model_state(model: Any, indices: tuple[int, ...], body_id: int) -> dict[str, Any]:
    """抓取一个模型的参数数组与 ``mj_setConst`` 派生常量。

    旧字段（``dof_damping`` / ``dof_armature`` / ``racket_body_mass`` /
    ``racket_body_inertia``）名与含义不变；新增派生字段用于审计刷新是否生效，
    均为 JSON 原生 float/list。
    """
    idx = np.asarray(indices, dtype=np.int64)
    return {
        "dof_damping": np.asarray(model.dof_damping[idx], dtype=np.float64).tolist(),
        "dof_armature": np.asarray(
            model.dof_armature[idx], dtype=np.float64
        ).tolist(),
        "racket_body_mass": float(model.body_mass[body_id]),
        "racket_body_inertia": np.asarray(
            model.body_inertia[body_id], dtype=np.float64
        ).tolist(),
        "racket_body_subtreemass": float(model.body_subtreemass[body_id]),
        "racket_body_invweight0": np.asarray(
            model.body_invweight0[body_id], dtype=np.float64
        ).tolist(),
        "dof_M0": np.asarray(model.dof_M0[idx], dtype=np.float64).tolist(),
        "dof_invweight0": np.asarray(
            model.dof_invweight0[idx], dtype=np.float64
        ).tolist(),
    }


def _snapshot_model(model: Any, indices: tuple[int, ...], body_id: int) -> dict[str, Any]:
    """抓取模型数组并附带 SHA256。"""
    state = _model_state(model, indices, body_id)
    return {
        **state,
        "sha256": _sha256_payload(state),
    }


def _movable_joint_entries(model: Any) -> list[tuple[str, int]]:
    """返回非自由关节的 ``(关节名, qvel 地址)`` 列表（按模型关节顺序）。

    执行模型含球自由关节（球 dof 在前），规划模型是 bare 模型；身份计算
    按关节名对齐两侧，不能假设 qvel 地址相同。
    """
    import mujoco

    entries: list[tuple[str, int]] = []
    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        entries.append(
            (
                str(name) if name else f"joint_{joint_id}",
                int(model.jnt_dofadr[joint_id]),
            )
        )
    if not entries:
        raise ValueError("模型中不存在非自由关节，无法计算有效物理身份")
    return entries


def _actuator_entries(model: Any) -> list[tuple[str, int]]:
    """返回执行器的 ``(执行器名, id)`` 列表（按模型执行器顺序）。"""
    import mujoco

    entries: list[tuple[str, int]] = []
    for actuator_id in range(int(model.nu)):
        name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id
        )
        entries.append(
            (
                str(name) if name else f"actuator_{actuator_id}",
                int(actuator_id),
            )
        )
    if not entries:
        raise ValueError("模型中不存在执行器，无法计算有效物理身份")
    return entries


def _free_joint_body_id(model: Any) -> int | None:
    """返回首个自由关节（球）的 body id；无自由关节时返回 ``None``。"""
    import mujoco

    for joint_id in range(int(model.njnt)):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            return int(model.jnt_bodyid[joint_id])
    return None


def _body_id_or_none(model: Any, name: str) -> int | None:
    """按名查 body id；缺失返回 ``None``（身份计算对规划侧 body 宽容）。"""
    import mujoco

    body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    return body_id if body_id >= 0 else None


def _geom_payloads(model: Any, body_id: int) -> list[dict[str, Any]]:
    """抓取某 body 下全部 geom 的关键数组（球/拍面接触物理进身份 hash）。"""
    import mujoco

    payloads: list[dict[str, Any]] = []
    for geom_id in range(int(model.ngeom)):
        if int(model.geom_bodyid[geom_id]) != int(body_id):
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        payloads.append(
            {
                "name": str(name) if name else f"geom_{geom_id}",
                "type": int(model.geom_type[geom_id]),
                "size": np.asarray(
                    model.geom_size[geom_id], dtype=np.float64
                ).tolist(),
                "friction": np.asarray(
                    model.geom_friction[geom_id], dtype=np.float64
                ).tolist(),
                "solref": np.asarray(
                    model.geom_solref[geom_id], dtype=np.float64
                ).tolist(),
                "solimp": np.asarray(
                    model.geom_solimp[geom_id], dtype=np.float64
                ).tolist(),
                "margin": float(model.geom_margin[geom_id]),
            }
        )
    return payloads


def _pair_payloads(model: Any) -> list[dict[str, Any]]:
    """抓取接触对（球—拍）的摩擦/求解器参数；无 pair 时返回空列表。"""
    payloads: list[dict[str, Any]] = []
    for pair_id in range(int(model.npair)):
        payloads.append(
            {
                "friction": np.asarray(
                    model.pair_friction[pair_id], dtype=np.float64
                ).tolist(),
                "solref": np.asarray(
                    model.pair_solref[pair_id], dtype=np.float64
                ).tolist(),
                "solimp": np.asarray(
                    model.pair_solimp[pair_id], dtype=np.float64
                ).tolist(),
                "margin": float(model.pair_margin[pair_id]),
            }
        )
    return payloads


def _actuator_payload(model: Any, actuator_ids: list[int]) -> dict[str, Any]:
    """抓取身份 hash 覆盖的全部执行器数组（按执行器 id 顺序）。"""
    payload: dict[str, Any] = {}
    for field in _ACTUATOR_ARRAY_FIELDS:
        array = getattr(model, f"actuator_{field}", None)
        if array is None:
            payload[field] = None
            continue
        values = np.asarray(array)
        payload[field] = values[actuator_ids].tolist()
    return payload


def _opt_payload(model: Any) -> dict[str, Any]:
    """抓取身份 hash 覆盖的积分器/求解器选项。"""
    payload: dict[str, Any] = {}
    for field in _OPT_INT_FIELDS:
        payload[field] = int(getattr(model.opt, field))
    for field in _OPT_FLOAT_FIELDS:
        payload[field] = float(getattr(model.opt, field))
    return payload


def _model_physics_payload(
    model: Any, *, include_ball: bool, include_racket: bool
) -> dict[str, Any]:
    """把一个模型的关键物理数组整理成可 canonical JSON 的字典。

    Args:
        model: ``mujoco.MjModel``。
        include_ball: 是否抓取球自由体及其 geom（只有执行模型有球）。
        include_racket: 是否抓取球拍 body 与 geom 数组。

    Returns:
        JSON 原生字典（关节/执行器/opt 必有；球/拍体按开关出现）。
    """
    joints = _movable_joint_entries(model)
    joint_payload: dict[str, Any] = {
        field: [
            float(np.asarray(getattr(model, field))[dof_index])
            for _, dof_index in joints
        ]
        for field in _JOINT_ARRAY_FIELDS
    }
    actuators = _actuator_entries(model)
    actuator_ids = [actuator_id for _, actuator_id in actuators]
    payload: dict[str, Any] = {
        "joint_names": [name for name, _ in joints],
        "joints": joint_payload,
        "actuator_names": [name for name, _ in actuators],
        "actuators": _actuator_payload(model, actuator_ids),
        "opt": _opt_payload(model),
        "pairs": _pair_payloads(model),
    }
    if include_racket:
        racket_body_id = _body_id_or_none(model, _R1D_RACKET_BODY)
        if racket_body_id is None:
            payload["racket"] = None
        else:
            payload["racket"] = {
                "body_name": _R1D_RACKET_BODY,
                "mass": float(model.body_mass[racket_body_id]),
                "inertia": np.asarray(
                    model.body_inertia[racket_body_id], dtype=np.float64
                ).tolist(),
                "subtreemass": float(model.body_subtreemass[racket_body_id]),
                "invweight0": np.asarray(
                    model.body_invweight0[racket_body_id], dtype=np.float64
                ).tolist(),
                "geoms": _geom_payloads(model, racket_body_id),
            }
    if include_ball:
        ball_body_id = _free_joint_body_id(model)
        if ball_body_id is None:
            payload["ball"] = None
        else:
            name = None
            import mujoco

            raw_name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, ball_body_id
            )
            name = str(raw_name) if raw_name else f"body_{ball_body_id}"
            payload["ball"] = {
                "body_name": name,
                "mass": float(model.body_mass[ball_body_id]),
                "geoms": _geom_payloads(model, ball_body_id),
            }
    return payload


def _override_payload(override: Any) -> dict[str, Any] | None:
    """把物理覆盖条件整理成 JSON 原生字典（``None`` 表示标称）。"""
    if override is None:
        return None
    if isinstance(override, PhysicsOverride):
        return override.to_dict()
    if isinstance(override, Mapping):
        return dict(override)
    to_dict = getattr(override, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    raise TypeError(
        "override 必须是 PhysicsOverride、映射或带 to_dict() 的对象，"
        f"收到 {type(override).__name__}"
    )


def _ball_physics_payload(ball_physics: Any) -> Any:
    """把球物理参数（C 的 BallPhysicsConfig 或映射）整理成 JSON 原生结构。"""
    if ball_physics is None:
        return None
    if dataclasses.is_dataclass(ball_physics) and not isinstance(
        ball_physics, type
    ):
        # cast：``is_dataclass`` 的类型收窄不足以让 mypy 排除 type[Dataclass]。
        return dataclasses.asdict(cast(Any, ball_physics))
    if isinstance(ball_physics, Mapping):
        return dict(ball_physics)
    to_dict = getattr(ball_physics, "to_dict", None)
    if callable(to_dict):
        return dict(to_dict())
    raise TypeError(
        "ball_physics 必须是数据类、映射或带 to_dict() 的对象，"
        f"收到 {type(ball_physics).__name__}"
    )


def _applied_restitution(override: Any) -> float | None:
    """返回覆盖条件显式声明的恢复系数（标称条件为 ``None``）。"""
    if override is None:
        return None
    if isinstance(override, Mapping):
        value = override.get("restitution")
    else:
        value = getattr(override, "restitution", None)
    return None if value is None else float(value)


def _assert_planning_parity(
    execution_model: Any,
    planning_model: Any,
    override: Any,
) -> dict[str, bool]:
    """校验规划/执行两模型同构（A-102 前置校验），不一致直接抛错。

    比较范围（design §3.2）：关节 dof 数组（按关节名对齐）、执行器数组
    （按执行器名对齐）、opt 积分器/求解器选项。若传入 ``override``，说明
    执行模型已被按 scale 覆盖，此时按“规划 = 执行 / scale”反推比较，验证
    覆盖确实只作用于执行侧且乘数生效。球/接触数组只有执行模型持有，不参与
    本校验（analysis-s13 §7.4）。

    Returns:
        ``{"joints": True, "actuators": True, "opt": True}``。

    Raises:
        ValueError: 任一同构字段不一致（错误信息含字段与两侧实测值摘要）。
    """
    execution_joints = _movable_joint_entries(execution_model)
    planning_joints = _movable_joint_entries(planning_model)
    execution_names = [name for name, _ in execution_joints]
    planning_names = [name for name, _ in planning_joints]
    if execution_names != planning_names:
        raise ValueError(
            "有效物理身份要求规划/执行模型关节同构，当前关节名不一致："
            f"execution={execution_names}, planning={planning_names}"
        )
    scales = {
        "dof_damping": (
            float(override.damping_scale)
            if override is not None and hasattr(override, "damping_scale")
            else 1.0
        ),
        "dof_armature": (
            float(override.armature_scale)
            if override is not None and hasattr(override, "armature_scale")
            else 1.0
        ),
        "dof_frictionloss": 1.0,
    }
    for field in _JOINT_ARRAY_FIELDS:
        execution_array = np.asarray(
            [
                float(np.asarray(getattr(execution_model, field))[dof_index])
                for _, dof_index in execution_joints
            ],
            dtype=np.float64,
        )
        planning_array = np.asarray(
            [
                float(np.asarray(getattr(planning_model, field))[dof_index])
                for _, dof_index in planning_joints
            ],
            dtype=np.float64,
        )
        scale = scales[field]
        expected = execution_array / scale
        if scale == 1.0:
            matched = np.array_equal(planning_array, expected)
        else:
            matched = np.allclose(
                planning_array, expected, rtol=1e-12, atol=1e-15
            )
        if not matched:
            label = _JOINT_ARRAY_LABELS[field]
            raise ValueError(
                f"有效物理身份前置校验失败：{label}规划/执行不一致"
                f"（planning={planning_array.tolist()}, "
                f"execution={execution_array.tolist()}, 覆盖 scale={scale}）；"
                "规划模型必须与执行模型同构，核对 runtime 参数注入路径"
            )

    execution_actuators = _actuator_entries(execution_model)
    planning_actuators = _actuator_entries(planning_model)
    execution_actuator_names = [name for name, _ in execution_actuators]
    planning_actuator_names = [name for name, _ in planning_actuators]
    if execution_actuator_names != planning_actuator_names:
        raise ValueError(
            "有效物理身份要求规划/执行模型执行器同构，当前执行器名不一致："
            f"execution={execution_actuator_names}, "
            f"planning={planning_actuator_names}"
        )
    execution_actuator_ids = [actuator_id for _, actuator_id in execution_actuators]
    planning_actuator_ids = [actuator_id for _, actuator_id in planning_actuators]
    for field in _ACTUATOR_ARRAY_FIELDS:
        # 命名与上方关节数组区分：mypy 会按首次赋值推断同一函数内变量类型，
        # 执行器数组可能是 None（MuJoCo 某些模型无该字段），故用独立局部名。
        actuator_execution = getattr(execution_model, f"actuator_{field}", None)
        actuator_planning = getattr(planning_model, f"actuator_{field}", None)
        if actuator_execution is None and actuator_planning is None:
            continue
        if (actuator_execution is None) != (actuator_planning is None):
            raise ValueError(
                f"有效物理身份前置校验失败：执行器数组 actuator_{field} "
                "仅一侧存在，无法比较规划/执行同构性"
            )
        if not np.array_equal(
            np.asarray(actuator_execution)[execution_actuator_ids],
            np.asarray(actuator_planning)[planning_actuator_ids],
        ):
            raise ValueError(
                f"有效物理身份前置校验失败：执行器数组 actuator_{field} "
                "规划/执行不一致；规划模型必须与执行模型同构"
            )

    execution_opt = _opt_payload(execution_model)
    planning_opt = _opt_payload(planning_model)
    for field in _OPT_INT_FIELDS:
        if execution_opt[field] != planning_opt[field]:
            raise ValueError(
                f"有效物理身份前置校验失败：opt.{field} 规划/执行不一致"
                f"（execution={execution_opt[field]!r}, "
                f"planning={planning_opt[field]!r}）"
            )
    for field in _OPT_FLOAT_FIELDS:
        if not math.isclose(
            execution_opt[field], planning_opt[field], rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                f"有效物理身份前置校验失败：opt.{field} 规划/执行不一致"
                f"（execution={execution_opt[field]!r}, "
                f"planning={planning_opt[field]!r}）"
            )
    return {"joints": True, "actuators": True, "opt": True}


def effective_physics_identity(
    *,
    execution_model: Any,
    planning_model: Any,
    override: Any = None,
    ball_physics: Any = None,
) -> dict[str, Any]:
    """计算有效物理身份（A-102）：以构建后模型实际数组为准的科学身份。

    hash 的 canonical payload 覆盖：执行/规划两模型的关节
    ``dof_damping`` / ``dof_armature`` / ``dof_frictionloss``、执行器
    ``gainprm`` / ``biasprm`` / ``biastype`` / ``ctrlrange`` /
    ``forcerange`` / ``gear`` / ``dyntype``（及受限位标志与 ``dynprm``）、
    opt ``timestep`` / ``integrator`` / ``cone`` / ``jacobian`` /
    ``solver`` / ``iterations`` / ``tolerance``、执行侧球体（质量与 geom
    尺寸/摩擦/求解器参考）、球拍 body 质量/惯量/子树质量与拍面 geom、接触
    对参数、球物理解析值、生效覆盖条件与 scale。规划/执行不同构时在计算
    hash **之前**抛 ``ValueError``（正常路径不进入 hash 分歧）。

    Args:
        execution_model: 执行侧 ``mujoco.MjModel``（含球自由关节）。
        planning_model: 规划侧 ``mujoco.MjModel``（bare 模型）。
        override: 生效的 :class:`PhysicsOverride` 或映射；``None`` 为标称。
        ball_physics: 球物理解析值（C 的 ``BallPhysicsConfig`` 或映射）。

    Returns:
        身份字典：``version`` / ``hash`` / ``available`` / ``scope`` /
        ``inputs``（各段摘要 sha256）/ ``parity``。``available=False`` 只在
        模型缺失时出现（``hash`` 为 ``None``），正常路径恒为 True。
    """
    version = EFFECTIVE_PHYSICS_IDENTITY_VERSION
    if execution_model is None or planning_model is None:
        return {
            "version": version,
            "hash": None,
            "available": False,
            "scope": {
                "execution": execution_model is not None,
                "planning": planning_model is not None,
                "ball": False,
                "racket": False,
            },
            "inputs": {},
            "parity": {},
        }
    if execution_model is planning_model:
        raise ValueError(
            "有效物理身份要求执行/规划为独立 MjModel 实例；当前两侧是同一"
            "对象，无法校验规划同构性（拒绝静默接受）"
        )
    parity = _assert_planning_parity(
        execution_model, planning_model, override
    )
    execution_payload = _model_physics_payload(
        execution_model, include_ball=True, include_racket=True
    )
    planning_payload = _model_physics_payload(
        planning_model, include_ball=False, include_racket=True
    )
    override_payload = _override_payload(override)
    ball_payload = _ball_physics_payload(ball_physics)
    applied_restitution = _applied_restitution(override)
    canonical_payload = {
        "version": version,
        "execution": execution_payload,
        "planning": planning_payload,
        "ball_physics": ball_payload,
        "override": override_payload,
        "applied_restitution": applied_restitution,
    }
    identity_hash = _sha256_payload(canonical_payload)

    def _section_digest(section: Mapping[str, Any]) -> dict[str, Any]:
        """把一段模型 payload 折叠成逐项 sha256 摘要。"""
        return {
            key: (
                None if value is None else _sha256_payload(value)
            )
            for key, value in section.items()
            if key not in {"joint_names", "actuator_names"}
        }

    execution_summary = _section_digest(execution_payload)
    planning_summary = _section_digest(planning_payload)
    return {
        "version": version,
        "hash": identity_hash,
        "available": True,
        "scope": {
            "execution": True,
            "planning": True,
            "ball": execution_payload.get("ball") is not None,
            "racket": execution_payload.get("racket") is not None,
        },
        "inputs": {
            "execution": execution_summary,
            "planning": planning_summary,
            "ball_physics": ball_payload,
            "override": override_payload,
            "applied_restitution": applied_restitution,
        },
        "parity": parity,
    }


def apply_physics_override(
    bundle: Any,
    override: PhysicsOverride,
    *,
    nominal_restitution: float = _DEFAULT_RESTITUTION,
    ball_physics: Any = None,
) -> dict[str, Any]:
    """把 P3 物理条件应用到执行模型并返回可审计快照。

    快照内的 ``physics_identity`` 与 :func:`effective_physics_identity`
    同口径，覆盖执行/规划实际数组、生效覆盖条件与球物理解析值（R1-09）：
    调用方应把与本次回合相同的 ``ball_physics`` 传入，使快照身份与任务
    物化时派生的 ``effective_physics_hash`` 一致。

    Args:
        bundle: ``V12RobotBundle``。
        override: 物理条件。
        nominal_restitution: 标称弹跳恢复系数（执行侧未覆盖时使用）。
        ball_physics: 球物理解析值（``BallPhysicsConfig`` 或等价映射）；
            None 表示未解析（身份 ``ball_physics`` 段为 None，保持旧调用
            方语义不变）。本函数**不**从 bundle 自动读取，避免隐式改变
            旧调用点的身份口径。

    Returns:
        物理快照字典（schema/condition/execution/planning/nominal）。

    Raises:
        ValueError: 执行/规划不是独立模型（同一环境或共享 ``MjModel``）、
            缺 qvel 地址/球拍 body、缩放后球拍质量非正。
    """
    execution = bundle.execution
    planning = bundle.planning
    # 第一步：在任何读取/mutation 之前拒绝共享模型（含不同环境对象但共享
    # 同一 MjModel 实例的情况），避免把执行侧参数污染进规划模型。
    if execution is planning or execution.model is planning.model:
        raise ValueError(
            "P3 物理覆盖要求执行/规划为独立模型；当前 execution.model 与 "
            "planning.model 是同一对象（或同一环境），拒绝污染规划模型"
        )

    exec_model = execution.model
    plan_model = planning.model
    # 参数/索引/body/质量等校验全部前置：这些前置拒绝路径不写执行模型；
    # 写入开始后若底层刷新或其他异常发生，本函数不做通用回滚保证。
    indices = _active_qvel_indices(bundle)
    plan_indices = _planning_qvel_indices(bundle, plan_model)
    _validate_qvel_indices(exec_model, indices, label="执行")
    _validate_qvel_indices(plan_model, plan_indices, label="规划")
    body_id = _body_id(exec_model, _R1D_RACKET_BODY)
    plan_body_id = _body_id(plan_model, _R1D_RACKET_BODY)
    mass = float(exec_model.body_mass[body_id])
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError(f"球拍 body 质量非正：{mass!r}")
    scaled_mass = mass * float(override.racket_mass_scale)
    if not math.isfinite(scaled_mass) or scaled_mass <= 0.0:
        raise ValueError(
            f"球拍缩放后质量非正：{scaled_mass!r}（原质量 {mass!r}，"
            f"乘数 {override.racket_mass_scale!r}）"
        )
    scaled_inertia = (
        np.asarray(exec_model.body_inertia[body_id], dtype=np.float64)
        * float(override.racket_mass_scale)
    )
    # 恢复系数写入仍在刷新之后（保持原语义、只写执行侧），但先在此完成
    # 校验：非法值走该前置拒绝路径时尚未写入；写入开始后的异常无通用回滚。
    applied_restitution = float(nominal_restitution)
    if override.restitution is not None:
        applied_restitution = float(override.restitution)
    if not math.isfinite(applied_restitution) or applied_restitution < 0.0:
        raise ValueError(
            f"applied restitution 必须为非负有限值，收到 {applied_restitution!r}"
        )

    # 执行侧关节阻尼/armature。
    for index in indices:
        exec_model.dof_damping[index] = float(exec_model.dof_damping[index]) * float(
            override.damping_scale
        )
        exec_model.dof_armature[index] = float(exec_model.dof_armature[index]) * float(
            override.armature_scale
        )

    # 执行侧球拍质量/惯量：按比例缩放，保持质心/几何不变。
    exec_model.body_mass[body_id] = scaled_mass
    exec_model.body_inertia[body_id] = scaled_inertia

    # 全部参数 mutation 完成后刷新执行模型派生常量恰好一次（即使全 1.0
    # 标称条件也刷新，修复参数被外部直接改写后的 stale 状态）。刷新只建
    # scratch MjData 调 mj_setConst：不重建环境、不 reset/forward/step、
    # 不触碰 live data；规划模型不刷新、不改动。
    refresh_model_constants(exec_model)

    # 执行侧解析弹跳恢复系数（刷新之后、返回之前；规划侧 BallPredictor
    # 保持标称，不写恢复系数）；数值已在 mutation 前完成校验。
    if hasattr(execution, "set_bounce_restitution"):
        execution.set_bounce_restitution(applied_restitution)
    else:  # pragma: no cover - 仅非 ProfileSimEnv 的防御路径
        execution.bounce_restitution = applied_restitution

    # 有效物理身份在覆盖生效后、返回前计算一次（A-102：先应用后计算）；
    # 覆盖条件参与 hash，规划/执行同构校验按 scale 反推验证。R1-09：
    # 球物理解析值同样进入 hash（调用方显式传入，缺省 None 保持旧口径）。
    physics_identity = effective_physics_identity(
        execution_model=exec_model,
        planning_model=plan_model,
        override=override,
        ball_physics=ball_physics,
    )

    return {
        "schema": PHYSICS_SCHEMA,
        "condition": override.to_dict(),
        "nominal_restitution": float(nominal_restitution),
        "applied_restitution": float(applied_restitution),
        "execution": _snapshot_model(exec_model, indices, body_id),
        "planning": _snapshot_model(plan_model, plan_indices, plan_body_id),
        "physics_identity": physics_identity,
    }


def capture_physics_snapshot(
    bundle: Any,
    override: PhysicsOverride,
    *,
    nominal_restitution: float = _DEFAULT_RESTITUTION,
) -> dict[str, Any]:
    """只读抓取当前执行/规划模型快照（不应用覆盖）。"""
    execution = bundle.execution
    planning = bundle.planning
    indices = _active_qvel_indices(bundle)
    plan_indices = _planning_qvel_indices(bundle, planning.model)
    body_id = _body_id(execution.model, _R1D_RACKET_BODY)
    plan_body_id = _body_id(planning.model, _R1D_RACKET_BODY)
    return {
        "schema": PHYSICS_SCHEMA,
        "condition": override.to_dict(),
        "nominal_restitution": float(nominal_restitution),
        "applied_restitution": float(
            getattr(execution, "bounce_restitution", nominal_restitution)
        ),
        "execution": _snapshot_model(execution.model, indices, body_id),
        "planning": _snapshot_model(planning.model, plan_indices, plan_body_id),
    }


def physics_snapshot_sha256(snapshot: Mapping[str, Any]) -> str:
    """返回物理快照（排除自身 sha 字段）的 SHA256。"""
    payload = {
        key: value
        for key, value in snapshot.items()
        if key not in {"sha256", "generated_utc"}
    }
    return _sha256_payload(payload)


def arrays_equal_snapshot(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    """比较两份物理快照的数值数组（供测试验证执行/规划分层与旧快照兼容）。

    旧四字段（``dof_damping`` / ``dof_armature`` / ``racket_body_mass`` /
    ``racket_body_inertia``）是必填项，保持原有语义：任一侧缺失都判不等
    （不会因为另一侧也缺失而被普遍跳过；``np.asarray(None)`` 为 NaN，与自身
    亦不相等）。

    S2 新增的四派生常量字段（``racket_body_subtreemass`` /
    ``racket_body_invweight0`` / ``dof_M0`` / ``dof_invweight0``）属于向后兼容
    增量字段，按“存在性 + 数值”比较：

    * 双方都缺失：跳过该字段（旧 v1 快照缺全部新字段时仍可自比较相等）；
    * 仅单边缺失：视为旧/新快照混比，直接返回 False（拒绝不完整状态）；
    * 双方都存在：逐字段比较数值，任一不一致即返回 False。

    Args:
        left: 一份物理快照字典。
        right: 另一份物理快照字典。

    Returns:
        ``execution`` / ``planning`` 两段内全部被比较字段一致时 True。
    """
    legacy_keys = (
        "dof_damping",
        "dof_armature",
        "racket_body_mass",
        "racket_body_inertia",
    )
    derived_keys = (
        "racket_body_subtreemass",
        "racket_body_invweight0",
        "dof_M0",
        "dof_invweight0",
    )
    for section in ("execution", "planning"):
        left_section = left.get(section, {})
        right_section = right.get(section, {})
        # 旧四必填字段：行为与 S2 修复前完全一致（缺失即不等，不跳过）。
        for key in legacy_keys:
            if not np.array_equal(
                np.asarray(left_section.get(key), dtype=np.float64),
                np.asarray(right_section.get(key), dtype=np.float64),
            ):
                return False
        # 新增派生字段：向后兼容旧 v1 快照，双方都缺才跳过。
        for key in derived_keys:
            left_has = key in left_section
            right_has = key in right_section
            if left_has != right_has:
                return False
            if not left_has:
                continue
            if not np.array_equal(
                np.asarray(left_section[key], dtype=np.float64),
                np.asarray(right_section[key], dtype=np.float64),
            ):
                return False
    return True
