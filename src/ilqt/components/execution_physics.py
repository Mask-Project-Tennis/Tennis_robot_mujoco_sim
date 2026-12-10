"""执行层物理语义的单一实现（供执行组件与隔离预测共用）。

本模块只包含被 ``SimComponent.execute`` 与 ``PredictiveSafetyFilter`` 共同
依赖的常量和小型纯函数，不持有任何组件实例；它不导入 ``src.sim``，避免
依赖方向倒置。

R1-S04：预测侧必须复用执行层同一碰撞窗口、球—拍接触判据与 X 墙比较，而
不是复制阈值。执行组件负责指标/history 记账；这里只表达物理语义。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

# 碰撞窗口阈值（与 V11/执行层一致；执行组件从这里单一引用）。
BALL_NEAR_DISTANCE_M: float = 0.35
COLLISION_WINDOW_NEAR_K_HIT: int = 30
COLLISION_WINDOW_ALWAYS_K_HIT: int = 10
# 球—拍弹性反弹恢复系数（与地面弹跳系数不同；见 replay.compute_rebound_velocity）。
REBOUND_RESTITUTION: float = 0.8
# 主动/被动击球判据（拍面速度阈值，m/s）。
ACTIVE_HIT_FACE_SPEED_THRESHOLD: float = 0.3


def refresh_kinematic_queries(env: Any) -> None:
    """刷新 FK/雅可比查询所需运动学量，且不改变积分器状态。

    官方 ``mj_jac`` 依赖 ``mj_kinematics`` 与 ``mj_comPos`` 共同建立的
    ``xpos/site_xpos/cdof``；只调用 ``mj_kinematics`` 会使雅可比使用陈旧
    ``cdof``。本函数显式补齐这两步并失效 Python 侧雅可比缓存，不调用
    ``mj_forward``，因此不改 ``qacc``/``qfrc_applied``/求解器热启动、不
    推进物理步，也不重建已发生的接触事实。

    Args:
        env: 含真实 ``model``/``data`` 的环境；测试替身回退到其
            ``update_kinematics`` 并尽力清缓存。
    """
    model = getattr(env, "model", None)
    data = getattr(env, "data", None)
    refreshed = False
    if model is not None and data is not None:
        import mujoco  # type: ignore[import-untyped]

        # 测试替身可能只伪造 model.nq 而 data 并非 MjData；此时必须回退到
        # 环境自己的 update_kinematics，不能把伪对象传给 mujoco.mj_kinematics。
        if isinstance(model, mujoco.MjModel) and isinstance(data, mujoco.MjData):
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            refreshed = True
    if not refreshed:
        update = getattr(env, "update_kinematics", None)
        if callable(update):
            update()
    invalidate = getattr(env, "_invalidate_jacobian_cache", None)
    if callable(invalidate):
        invalidate()


@dataclass(frozen=True)
class ExecutionPhysicsFacts:
    """单次执行步开始前的执行层只读物理事实（R1-S04）。"""

    k_hit: int | None
    """执行层本步执行窗口（规划器发布的本步剩余击球步数）。

    来自本步经 ``prepare_execution_step`` 交付的已接纳执行目标；``None``
    表示当前没有已交付的执行窗口（等待首计划/策略停止/规划失败/恢复
    的无计划相位）：不得触发终段速度豁免，也不得以 0/99 伪装窗口。
    该值是规划器在该结果返回边界的执行窗口：正常消费分支已先递减，
    初始/随挥/恢复等分支保留当前窗口，不能一律理解为“每步都已递减”。
    """

    step: int
    """执行层物理步计数（``SimComponent`` 的权威物理步号）。"""

    ball_was_hit: bool
    """本回合是否已发生球—拍命中。"""

    always_collision: bool
    """是否启用 ``--always-collision`` 常开对照。"""

    ball_geom_id: int | None
    """球 geom id（R1D 显式；RM65 由 name 匹配时为 None）。"""

    racket_geom_ids: tuple[int, ...] | None
    """拍面 geom id（R1D 显式；RM65 为 None 时用 name 判据）。"""


def arm_qpos_qvel_indices(env: Any, nq: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """返回被执行器/模型绑定的臂 qpos/qvel 索引（没有绑定时取前 ``nq`` 个）。

    该函数只读取环境绑定元数据，不修改环境；RM65 的右臂固定位于
    ``qpos[0:NQ]``/``qvel[0:NQ]``，R1D 使用绑定给出的显式索引。

    Args:
        env: 机器人执行/预测环境。
        nq: 臂关节数。

    Returns:
        ``(qpos_indices, qvel_indices)``，长度均为 ``nq``。
    """
    qpos = getattr(env, "_qpos_indices", None)
    qvel = getattr(env, "_qvel_indices", None)
    if qpos is not None and qvel is not None:
        return (
            np.asarray(qpos, dtype=np.int64),
            np.asarray(qvel, dtype=np.int64),
        )
    indices = np.arange(int(nq), dtype=np.int64)
    return indices, indices


@dataclass(frozen=True)
class _ArmActuatorMapping:
    """固定线性 joint-motor 的臂执行器映射（重力与制动共用唯一实现）。"""

    joint_ids: NDArray[np.int64]
    """臂局部索引 → 模型 joint id。"""

    actuator_for_local: NDArray[np.int64]
    """臂局部索引 → actuator id。"""

    scale: NDArray[np.float64]
    """臂局部索引 → ``gear * gainprm[0]``（广义力矩 = scale * ctrl）。"""


def _resolve_arm_actuator_mapping(env: Any, nq: int) -> _ArmActuatorMapping:
    """解析并验证“臂关节 → 执行器”的精确映射（不支持即 fail-closed）。

    只接受可精确双向映射的配置：每个臂关节恰有一个 ``joint`` transmission
    的 motor（``dyntype=none``/``biastype=none``/``gaintype=fixed``）、有限
    非零 ``gear``/``gainprm``；其余模型显式 ``ValueError``，绝不把关节
    力矩默认当控制量。

    Args:
        env: 真实执行/预测环境（须有真实 ``MjModel`` 与臂索引绑定）。
        nq: 臂关节数。

    Returns:
        映射结构（局部索引 → joint/actuator/ctrl 缩放）。

    Raises:
        ValueError: 执行器模型不受支持或映射非双射/不完整。
    """
    import mujoco  # type: ignore[import-untyped]

    model = getattr(env, "model", None)
    if model is None or not hasattr(model, "nq"):
        raise ValueError("臂执行器映射需要真实 MjModel（测试替身不支持）")
    nu = int(getattr(model, "nu", 0))
    if nu < int(nq):
        raise ValueError(f"臂执行器映射执行器不足：nu={nu}, nq={int(nq)}")
    qpos_idx, _qvel_idx = arm_qpos_qvel_indices(env, int(nq))
    joint_ids = np.empty(int(nq), dtype=np.int64)
    # 由臂 qpos 地址反查 1-DoF joint id（R1D 的球 free joint 在前，不能用
    # ``range(nq)`` 假设关节 id 与臂局部索引相同）。
    for local, qpos_addr in enumerate(np.asarray(qpos_idx, dtype=np.int64)):
        matches = [
            joint
            for joint in range(int(model.njnt))
            if int(model.jnt_qposadr[joint]) == int(qpos_addr)
            and int(model.jnt_type[joint])
            in (
                int(mujoco.mjtJoint.mjJNT_HINGE),
                int(mujoco.mjtJoint.mjJNT_SLIDE),
            )
        ]
        if len(matches) != 1:
            raise ValueError(
                f"臂执行器映射无法确定 qpos {qpos_addr} 对应的臂关节：{matches}"
            )
        joint_ids[local] = matches[0]
    actuator_for_local = np.full(int(nq), -1, dtype=np.int64)
    scale = np.zeros(int(nq), dtype=np.float64)
    used = np.zeros(int(nq), dtype=bool)
    for act in range(nu):
        trntype = int(model.actuator_trntype[act])
        if trntype != int(mujoco.mjtTrn.mjTRN_JOINT):
            if act < int(nq):
                raise ValueError(
                    f"臂执行器映射不支持 actuator {act} transmission={trntype}"
                )
            continue
        joint_id = int(model.actuator_trnid[act, 0])
        if joint_id not in joint_ids:
            if act < int(nq):
                raise ValueError(
                    f"臂执行器映射 actuator {act} 关节 {joint_id} 不在臂关节集合"
                )
            continue
        local = int(np.where(joint_ids == joint_id)[0][0])
        dyntype = int(model.actuator_dyntype[act])
        biastype = int(model.actuator_biastype[act])
        gaintype = int(model.actuator_gaintype[act])
        if gaintype != int(mujoco.mjtGain.mjGAIN_FIXED):
            raise ValueError(
                f"臂执行器映射不支持 actuator {act} gaintype={gaintype}"
                "（仅支持固定线性 motor）"
            )
        if dyntype != int(mujoco.mjtDyn.mjDYN_NONE) or biastype != int(
            mujoco.mjtBias.mjBIAS_NONE
        ):
            raise ValueError(
                f"臂执行器映射不支持 actuator {act} dyntype={dyntype} "
                f"biastype={biastype}（仅支持 motor）"
            )
        gear = float(model.actuator_gear[act, 0])
        gain = float(model.actuator_gainprm[act, 0])
        if not np.isfinite(gear) or not np.isfinite(gain) or gear == 0.0 or gain == 0.0:
            raise ValueError(
                f"臂执行器映射 actuator {act} gear/gain 非法：{gear}/{gain}"
            )
        if used[local]:
            raise ValueError(
                f"臂执行器映射非双射：关节 {joint_id} 被多个执行器驱动"
            )
        used[local] = True
        actuator_for_local[local] = act
        scale[local] = gear * gain
    if not used.all():
        missing = np.flatnonzero(~used).tolist()
        raise ValueError(f"臂执行器映射缺少臂执行器：局部索引 {missing}")
    return _ArmActuatorMapping(
        joint_ids=joint_ids,
        actuator_for_local=actuator_for_local,
        scale=scale,
    )


def gravity_feedforward(
    env: Any,
    arm_state: NDArray[np.floating],
    *,
    scratch: Any | None = None,
) -> NDArray[np.floating]:
    """计算臂在当前构型下的广义重力力矩 ``qfrc_bias``（关节空间）。

    该值是**广义关节力矩**，不是执行器 ``ctrl``。用于控制前必须通过
    :func:`gravity_control_feedforward` 按 actuator transmission/gain/gear
    映射；未绑定 V12 的历史调用不得把本函数返回值直接当 ctrl。

    这里用独立 ``MjData`` 快照调用 ``mj_forward`` 后读取 ``qfrc_bias``
    （qvel/qacc 置零，仅剩重力项）；输入环境不被修改。轻量测试替身无
    真实 ``MjModel`` 时返回零向量并声明能力边界。

    Args:
        env: 提供 ``model``/``data`` 的机器人环境。
        arm_state: 臂状态 ``[q, qdot]``，形状 ``(2*nq,)``。
        scratch: 可选复用的 ``MjData``。

    Returns:
        关节空间重力力矩，长度 ``nq``（执行前需映射为 ctrl）。
    """
    state = np.asarray(arm_state, dtype=np.float64)
    if state.ndim != 1 or state.size % 2 != 0:
        raise ValueError(f"arm_state 形状应为 (2*nq,)，实际 {state.shape}")
    nq = int(state.size // 2)
    model = getattr(env, "model", None)
    data = getattr(env, "data", None)
    if model is None or not hasattr(model, "nq"):
        return np.zeros(nq, dtype=np.float64)
    import mujoco  # type: ignore[import-untyped]

    if scratch is None:
        scratch = mujoco.MjData(model)
    try:
        mujoco.mj_copyData(scratch, model, data)
        qpos_idx, qvel_idx = arm_qpos_qvel_indices(env, nq)
        scratch.qpos[qpos_idx] = state[:nq]
        scratch.qvel[:] = 0.0
        scratch.qacc[:] = 0.0
        scratch.qfrc_applied[:] = 0.0
        mujoco.mj_forward(model, scratch)
        tau = np.asarray(scratch.qfrc_bias[qvel_idx], dtype=np.float64).copy()
    except mujoco.FatalError as exc:  # pragma: no cover - 真实模型损坏路径
        raise RuntimeError(f"重力力矩计算失败：{exc}") from exc
    return tau


def gravity_control_feedforward(
    env: Any,
    arm_state: NDArray[np.floating],
    *,
    scratch: Any | None = None,
) -> NDArray[np.floating]:
    """把重力广义力矩按真实执行器模型映射为控制空间 ``ctrl``。

    R5-02：``qfrc_bias`` 与 actuator ``ctrl`` 不是同一个量。仅支持可被
    精确验证的执行器配置：每个臂关节恰有一个 ``joint`` transmission 的
    motor（``dyntype=none``、``biastype=none``）执行器、单位传动比
    （``moment=1``）、有限正 ``gear`` 与 ``gainprm``；此时
    ``ctrl_i = tau_j / (gear_i * gain_i)``。其他模型（position/slider/
    tendon transmission、非 motor bias/dyn、非有限或零增益、关节与执行器
    数量不匹配）显式拒绝，绝不把关节力矩默认当 ctrl。

    Args:
        env: 真实执行环境（须有 ``model``/``data`` 与臂索引）。
        arm_state: 臂状态 ``[q, qdot]``，形状 ``(2*nq,)``。
        scratch: 可选复用的 ``MjData``。

    Returns:
        执行器顺序的重力补偿 ``ctrl``，长度 ``nq``。

    Raises:
        ValueError: 执行器模型不受支持（无法精确映射）。
        RuntimeError: 真实模型计算失败。
    """
    state = np.asarray(arm_state, dtype=np.float64)
    if state.ndim != 1 or state.size % 2 != 0 or not np.isfinite(state).all():
        raise ValueError("重力前馈 ctrl 映射需要有限、形状 (2*nq,) 的 arm_state")
    nq = int(state.size // 2)
    model = getattr(env, "model", None)
    if model is None or not hasattr(model, "nq"):
        # 轻量测试替身：无真实执行器可映射，显式拒绝而不是猜 first-nq。
        raise ValueError("重力前馈 ctrl 映射需要真实 MjModel（测试替身不支持）")
    mapping = _resolve_arm_actuator_mapping(env, nq)
    tau = gravity_feedforward(env, arm_state, scratch=scratch)
    ctrl = tau / mapping.scale
    # 饱和会破坏精确补偿语义：不得把部分补偿冒充完整前馈。
    limited = np.asarray(
        model.actuator_ctrllimited[list(mapping.actuator_for_local)],
        dtype=np.int32,
    ) != 0
    lo = np.asarray(
        model.actuator_ctrlrange[list(mapping.actuator_for_local), 0],
        dtype=np.float64,
    )
    hi = np.asarray(
        model.actuator_ctrlrange[list(mapping.actuator_for_local), 1],
        dtype=np.float64,
    )
    saturated = limited & ((ctrl < lo) | (ctrl > hi))
    if bool(np.any(saturated)):
        raise ValueError("重力前馈 ctrl 映射在 actuator ctrlrange 处饱和，无法精确补偿")
    return ctrl


def arm_bias_and_mass(
    env: Any,
    arm_state: NDArray[np.floating],
    *,
    scratch: Any | None = None,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """在独立 ``MjData`` 快照上返回臂的广义偏置力与关节空间质量阵。

    偏置力 ``qfrc_bias`` 含重力与当前速度下的科氏/离心项（由 ``arm_state``
    的 ``qdot`` 段定义），质量阵取 ``mj_fullM`` 的臂关节子块；两者都在同一
    次 ``mj_forward`` 后读取。输入环境不被修改，可复用的 ``scratch`` 由
    调用方按模型隔离持有。

    Args:
        env: 真实执行/预测环境（须有 ``model``/``data`` 与臂索引绑定）。
        arm_state: 臂状态 ``[q, qdot]``，形状 ``(2*nq,)``。
        scratch: 可选复用的 ``MjData``。

    Returns:
        ``(bias, M_arm)``：广义偏置力 ``(nq,)`` 与质量阵 ``(nq, nq)``。

    Raises:
        ValueError: 状态/模型非法。
        RuntimeError: 真实模型计算失败。
    """
    import mujoco  # type: ignore[import-untyped]

    state = np.asarray(arm_state, dtype=np.float64)
    if state.ndim != 1 or state.size % 2 != 0 or not np.isfinite(state).all():
        raise ValueError("臂偏置/质量阵需要有限、形状 (2*nq,) 的 arm_state")
    nq = int(state.size // 2)
    model = getattr(env, "model", None)
    data = getattr(env, "data", None)
    if model is None or not hasattr(model, "nq") or data is None:
        raise ValueError("臂偏置/质量阵需要真实 MjModel 环境状态")
    if scratch is None:
        scratch = mujoco.MjData(model)
    qpos_idx, qvel_idx = arm_qpos_qvel_indices(env, nq)
    nv = int(model.nv)
    try:
        mujoco.mj_copyData(scratch, model, data)
        scratch.qpos[np.asarray(qpos_idx, dtype=np.int64)] = state[:nq]
        scratch.qvel[np.asarray(qvel_idx, dtype=np.int64)] = state[nq:]
        scratch.qacc[:] = 0.0
        scratch.qfrc_applied[:] = 0.0
        mujoco.mj_forward(model, scratch)
        bias = np.asarray(scratch.qfrc_bias[qvel_idx], dtype=np.float64).copy()
        M = np.zeros((nv, nv), dtype=np.float64)
        mujoco.mj_fullM(model, M, scratch.qM)
        sel = np.asarray(qvel_idx, dtype=np.int64)
        M_arm = np.asarray(M[np.ix_(sel, sel)], dtype=np.float64).copy()
    except mujoco.FatalError as exc:  # pragma: no cover - 真实模型损坏路径
        raise RuntimeError(f"臂偏置/质量阵计算失败：{exc}") from exc
    return bias, M_arm


def discrete_damping_control(
    env: Any,
    arm_state: NDArray[np.floating],
    *,
    damping_rate: float,
    scratch: Any | None = None,
    gravity_control: NDArray[np.floating] | None = None,
) -> NDArray[np.floating]:
    """以原连续阻尼律的隐式 Euler 离散实现关节阻尼控制（控制空间）。

    原连续制动/保持律是 ``u = -k*qdot + g(q)``：``k`` 是**广义力矩阻尼
    系数**（单位 N·m·s/rad，历史增益力矩制动 20、击打后保持 10，不新增
    参数），``g(q)`` 是关节空间重力广义力（不含科氏/离心项）。直接按
    ``dt`` 显式施加时，低惯量关节的离散映射 ``I - k*dt*M^{-1}`` 会出现
    |λ|>1（R1D 腕部 Mjj≈0.0148、k*dt/M≈6.75 或 10.4），扰动后速度交替
    增长并在扭矩上限饱和，形成极限环与关节漂移（B1R 已确认的 900 预算
    恢复失败根因）。

    本实现保持**同一阻尼系数 k、同一模型与 dt、同一重力项 g(q)**，把原
    连续律按隐式 Euler 稳定离散：令 ``K = k*I``、``b`` 为同一执行模型的
    带速度广义偏置力，目标速度

    ``(M(q) + dt*K) qdot_next = M(q) qdot + dt*(f - b)``

    随后施加力矩 ``tau = f - K qdot_next``、``ctrl = tau/(gear*gain)``；
    其中 ``f`` 是关节空间重力补偿力矩（``f = S*g_ctrl``，``g_ctrl`` 才是
    控制空间补偿；默认 ``f = g(q)``）。质量阵与关节耦合进入离散动力学
    （不同惯量有不同收敛速度），而施加力矩只保留原重力补偿与阻尼项——
    不显式抵消科氏/离心项；``b-f`` 是显式预测项的偏置残差，默认
    ``f = g(q)`` 时即同一执行模型的科氏/离心项。``dt→0`` 时
    ``qdot_next→qdot``、``tau→-k*qdot+f``；默认 ``f = g(q)`` 时即原连续律
    ``-k*qdot+g``。静止 ``qdot=0`` 且 ``f = g(q)``（默认路径）时
    ``qdot_next=0``、``tau=f``（与重力前馈一致），故默认静止保持行为不变；
    注入补偿不等于模型重力时一般 ``qdot_next≠0``、``tau≠f``，不声称静止保持。

    ``gravity_control`` 是注入式的控制空间重力补偿数组（``g_ctrl``，来自
    执行策略合同，不是调参项）：提供时 ``f = S*gravity_control``
    （``S = gear*gain``）并同时进入速度解与施加力矩；``None`` 时保持内部
    模型纯重力 ``g(q)``，默认路径的运算顺序与数值逐位不变。注入数组的形状
    /有限性在唯一边界验证，非法即显式 ``ValueError``。

    该函数同时服务执行安全滤波（紧急制动与完整有限恢复续段）、候选准入
    初值修复、策略停止制动与击打后保持段，保证预测与真实停止同源；返回
    值未裁剪，调用方负责投影到控制盒，任何真实执行前仍须走调用方完整
    安全验证。

    Args:
        env: 真实执行/预测环境（须有 ``model``/``data``/``dt`` 与臂索引绑定）。
        arm_state: 臂状态 ``[q, qdot]``，形状 ``(2*nq,)``。
        damping_rate: 连续力矩阻尼系数 ``k``（历史增益 20/10，不另设参数）。
        scratch: 可选复用的 ``MjData``。
        gravity_control: 可选的控制空间重力补偿 ``g_ctrl``（策略返回值），
            形状 ``(nq,)``、有限；None 表示使用内部模型重力。

    Returns:
        执行器顺序的未裁剪制动控制 ``ctrl``，长度 ``nq``。

    Raises:
        ValueError: 状态/模型/阻尼率非法、``gravity_control`` 形状或数值非法，
            或执行器不可精确映射。
        RuntimeError: 真实模型计算失败、隐式方程求解失败或结果非有限。
    """
    state = np.asarray(arm_state, dtype=np.float64)
    if state.ndim != 1 or state.size % 2 != 0 or not np.isfinite(state).all():
        raise ValueError("离散制动需要有限、形状 (2*nq,) 的 arm_state")
    nq = int(state.size // 2)
    dt = float(getattr(env, "dt", 0.0))
    if not np.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"离散制动需要正的有限 dt，实际 {dt!r}")
    rate = float(damping_rate)
    if not np.isfinite(rate) or rate < 0.0:
        raise ValueError(f"离散制动阻尼率非法：{damping_rate!r}")
    mapping = _resolve_arm_actuator_mapping(env, nq)
    gravity_ctrl: NDArray[np.float64] | None = None
    if gravity_control is not None:
        # 注入数组的唯一边界：shape/finite 一次校验，后续只做确定性换算。
        gravity_ctrl = np.asarray(gravity_control, dtype=np.float64)
        if gravity_ctrl.shape != (nq,):
            raise ValueError(
                f"gravity_control 形状应为 ({nq},)，实际 {gravity_ctrl.shape}"
            )
        if not np.isfinite(gravity_ctrl).all():
            raise ValueError("gravity_control 需要有限的控制空间重力补偿值")
    qdot = np.asarray(state[nq:], dtype=np.float64).copy()
    bias, M_arm = arm_bias_and_mass(env, state, scratch=scratch)
    if gravity_ctrl is None:
        # 默认路径：内部模型纯重力，保持原有运算顺序与数值。
        gravity_joint = np.asarray(
            gravity_feedforward(env, state, scratch=scratch), dtype=np.float64
        )
    else:
        # 注入路径：控制空间 g_ctrl 经同一映射转为关节空间 f=S*g_ctrl。
        gravity_joint = (
            np.asarray(mapping.scale, dtype=np.float64) * gravity_ctrl
        )
    # 隐式 Euler：以带速度偏置与补偿力矩之差作显式预测项（默认路径即科氏/
    # 离心项；注入补偿不等于模型重力时是偏置残差 b-f，不改运算顺序）。
    bias_residual = np.asarray(bias, dtype=np.float64) - gravity_joint
    k_mat = rate * np.eye(nq, dtype=np.float64)
    try:
        qdot_next = np.linalg.solve(
            np.asarray(M_arm, dtype=np.float64) + dt * k_mat,
            np.asarray(M_arm, dtype=np.float64) @ qdot - dt * bias_residual,
        )
    except np.linalg.LinAlgError as exc:  # pragma: no cover - 质量阵损坏路径
        raise RuntimeError(f"离散制动隐式求解失败：{exc}") from exc
    tau = -k_mat @ qdot_next + gravity_joint
    ctrl = tau / mapping.scale
    if not np.isfinite(ctrl).all():  # pragma: no cover - 数值损坏路径
        raise RuntimeError("离散制动控制计算出现非有限值")
    return np.asarray(ctrl, dtype=np.float64)


class ActuatorGravityPolicy:
    """按调用时环境状态计算 actuator 空间重力补偿的窄策略对象。

    R6-B：上下文 fork/worker 必须保留重力策略语义而不是共享单个绑定 live
    环境的闭包。本对象不绑定任何 live 环境或共享 ``MjData``：每次调用用
    传入环境的完整 ``data`` 快照在**按模型隔离的 scratch** 上计算
    ``qfrc_bias`` 并映射为 ctrl；``fork()`` 返回独立 scratch 的新实例，
    供后台 worker 独占使用。

    仅支持可精确映射的固定线性 joint-motor（见
    :func:`gravity_control_feedforward`）；不支持模型在计算时抛
    ``ValueError``（fail-closed），不静默退化为零。
    """

    def __init__(self) -> None:
        self._scratch: dict[int, Any] = {}

    def fork(self) -> ActuatorGravityPolicy:
        """创建拥有独立 scratch 的策略副本（不共享可变状态）。"""
        return ActuatorGravityPolicy()

    def __call__(
        self, env: Any, arm_state: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        model = getattr(env, "model", None)
        if model is None or not hasattr(model, "nq"):
            raise ValueError("重力前馈策略需要真实 MjModel 环境状态")
        import mujoco  # type: ignore[import-untyped]

        key = id(model)
        scratch = self._scratch.get(key)
        if scratch is None:
            scratch = mujoco.MjData(model)
            self._scratch[key] = scratch
        return gravity_control_feedforward(env, arm_state, scratch=scratch)


def make_gravity_feedforward(
    env: Any,
) -> Callable[[NDArray[np.floating]], NDArray[np.floating]]:
    """构造复用 ``MjData`` 的 actuator 空间 ``g_ctrl(q)`` 闭包。

    闭包返回**控制空间**重力补偿，可直接叠加到力矩控制；不支持的执行器
    模型在调用时抛 ``ValueError``（fail-closed），不静默退化为零。
    """
    import mujoco  # type: ignore[import-untyped]

    model = getattr(env, "model", None)
    scratch = mujoco.MjData(model) if hasattr(model, "nq") else None

    def _feedforward(arm_state: NDArray[np.floating]) -> NDArray[np.floating]:
        return gravity_control_feedforward(env, arm_state, scratch=scratch)

    return _feedforward


def collision_gate_enabled(
    *,
    ball_was_hit: bool,
    always_collision: bool,
    k_hit: int | None,
    distance: float,
) -> bool:
    """执行层球—拍碰撞窗口判定（唯一实现）。

    Args:
        ball_was_hit: 本回合是否已命中。
        always_collision: always-collision 对照开关。
        k_hit: 执行层动态击球倒计时；``None`` 表示无已接受击球窗口。
        distance: 拍面中心到球的世界距离（米）。

    Returns:
        是否启用球—拍碰撞。

    无窗口（``k_hit=None``）时只要尚未命中就保留碰撞通道：等待/停止相位
    的真实首次接触必须能被执行层观察到，不得因缺少窗口而屏蔽真实接触；
    已命中后与旧语义一致不再重复启用。
    """
    if ball_was_hit:
        return False
    if k_hit is None:
        return True
    return bool(
        always_collision
        or (int(k_hit) <= COLLISION_WINDOW_NEAR_K_HIT and float(distance) < BALL_NEAR_DISTANCE_M)
        or int(k_hit) <= COLLISION_WINDOW_ALWAYS_K_HIT
    )


def compute_rebound_velocity(
    v_ball_pre: NDArray[np.floating],
    v_ee: NDArray[np.floating],
    n_racket: NDArray[np.floating],
    e: float = REBOUND_RESTITUTION,
) -> NDArray[np.floating]:
    """球—拍弹性反弹速度（执行层唯一实现，R2-S01）。

    与旧 ``src.sim.replay.compute_rebound_velocity`` 逐位一致，包括分母
    ``norm + 1e-8`` 的数值语义；旧入口保留为同一函数对象别名，执行与
    预测必须共同调用本函数，不得复制公式。

    ``v_ball_new = v_ball_pre - (1+e) * v_rel_n * n_hat``。
    """
    n_arr = np.asarray(n_racket, dtype=np.float64).reshape(3)
    n_hat = n_arr / (np.linalg.norm(n_arr) + 1e-8)
    v_rel_n = float(
        np.dot(
            np.asarray(v_ball_pre, dtype=np.float64)
            - np.asarray(v_ee, dtype=np.float64),
            n_hat,
        )
    )
    return (
        np.asarray(v_ball_pre, dtype=np.float64)
        - (1.0 + float(e)) * v_rel_n * n_hat
    )


# 旧名兼容：``src.sim.replay`` 以同一对象别名导出。
rebound_velocity = compute_rebound_velocity


def is_ball_racket_contact(
    contact: Any,
    *,
    ball_geom_id: int | None,
    racket_geom_ids: tuple[int, ...] | None,
    model: Any,
) -> bool:
    """球—拍命中接触判据（执行层与预测共用的唯一实现，R2-S01）。

    - R1D（两个 geom ID 事实均存在）：按解析 geom ID 匹配，并要求
      ``contact.dist <= 0``（真实物理接触；拒绝 pair_margin 正距离幽灵点）。
    - 旧 RM65（无解析 ID）：geom 名子串 ``ball``/``racket``，不追加
      ``dist`` 过滤，保持 V11 逐位语义。
    """
    g1 = int(contact.geom1)
    g2 = int(contact.geom2)
    if ball_geom_id is not None and racket_geom_ids is not None:
        racket_set = {int(v) for v in racket_geom_ids}
        return bool(
            ((g1 == int(ball_geom_id) and g2 in racket_set)
             or (g2 == int(ball_geom_id) and g1 in racket_set))
            and float(contact.dist) <= 0.0
        )
    return bool(
        (
            _geom_name_matches(model, g1, ("ball",))
            and _geom_name_matches(model, g2, ("racket",))
        )
        or (
            _geom_name_matches(model, g2, ("ball",))
            and _geom_name_matches(model, g1, ("racket",))
        )
    )


def contact_face_speed(env: Any, facts: ExecutionPhysicsFacts) -> float:
    """命中接触的拍面速度标量（执行层唯一实现，保持两条路径原语义）。"""
    if facts.ball_geom_id is not None and facts.racket_geom_ids is not None:
        speed_fn = getattr(env, "get_racket_face_speed", None)
        if callable(speed_fn):
            return float(speed_fn())
    vel_fn = getattr(env, "get_ee_vel", None)
    if callable(vel_fn):
        return float(np.linalg.norm(np.asarray(vel_fn(), dtype=np.float64)))
    return 0.0


def find_ball_racket_contact(env: Any, facts: ExecutionPhysicsFacts) -> float | None:
    """在 ``env.data.contact`` 中查找首个球—拍接触，返回拍面速度（m/s）。

    只读；不修改接触缓存/观察器。``env`` 为隔离预测环境或真实执行环境。
    """
    data = getattr(env, "data", None)
    if data is None:
        return None
    model = getattr(env, "model", None)
    ncon = int(getattr(data, "ncon", 0))
    if ncon <= 0:
        return None
    for ci in range(ncon):
        contact = data.contact[ci]
        if not is_ball_racket_contact(
            contact,
            ball_geom_id=facts.ball_geom_id,
            racket_geom_ids=facts.racket_geom_ids,
            model=model,
        ):
            continue
        return contact_face_speed(env, facts)
    return None


def _geom_name_matches(model: Any, geom_id: int, tokens: tuple[str, ...]) -> bool:
    name: str | None = None
    try:
        import mujoco  # type: ignore[import-untyped]

        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id))
    except Exception:  # noqa: BLE001  # pragma: no cover - 防御性
        name = None
    if not name:
        # 测试/轻量替身可能只提供 ``model.geom(id).name``（无真实 MjModel），
        # 与旧 RM65 路径的读取方式一致；真实 MuJoCo 优先走 mj_id2name。
        try:
            fetched = model.geom(int(geom_id))
            name = str(getattr(fetched, "name", "") or "")
        except Exception:  # noqa: BLE001  # pragma: no cover - 防御性
            return False
    if not name:
        return False
    # R3-S01：恢复 R2-S01 之前的 RM65 名称语义——大小写敏感、只匹配
    # ``ball``/``racket`` 原词，不扩展 paddle/blade 等别名。
    return any(token in name for token in tokens)


def x_wall_violation_reason(
    env: Any, body_ids: tuple[int, ...] | list[int], limit: float
) -> str | None:
    """检查给定状态下的 X 平面墙（只读；返回首个违规原因）。"""
    data = getattr(env, "data", None)
    if data is None or not body_ids:
        return None
    for bid in body_ids:
        value = float(data.xpos[int(bid), 0])
        if value > float(limit):
            return f"x wall violated, body_id={int(bid)} x={value:.6f} > {float(limit)}"
    return None
