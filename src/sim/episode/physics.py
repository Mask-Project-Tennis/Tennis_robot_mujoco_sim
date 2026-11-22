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
* 球拍质量缩放同时缩放质量与主惯量，保持几何/质心不变。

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
from typing import Any

import numpy as np

from src.utils.mujoco_model_state import refresh_model_constants

PHYSICS_SCHEMA = "r1d_tuning_physics_v1"

# R1D 球拍刚体名：与 ``src/sim/v12_robot_adapter.py::_R1D_RACKET_BODY`` 一致。
_R1D_RACKET_BODY = "r1d_racket"

# R1D 标称执行侧弹跳恢复系数（T7 冻结值）。
_DEFAULT_RESTITUTION = 0.75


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


def apply_physics_override(
    bundle: Any,
    override: PhysicsOverride,
    *,
    nominal_restitution: float = _DEFAULT_RESTITUTION,
) -> dict[str, Any]:
    """把 P3 物理条件应用到执行模型并返回可审计快照。

    Args:
        bundle: ``V12RobotBundle``。
        override: 物理条件。
        nominal_restitution: 标称弹跳恢复系数（执行侧未覆盖时使用）。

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

    return {
        "schema": PHYSICS_SCHEMA,
        "condition": override.to_dict(),
        "nominal_restitution": float(nominal_restitution),
        "applied_restitution": float(applied_restitution),
        "execution": _snapshot_model(exec_model, indices, body_id),
        "planning": _snapshot_model(plan_model, plan_indices, plan_body_id),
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
