"""预测性安全滤波 — beta 递降 + X 平面墙预判 + 紧急制动 + 可选禁止对碰撞检查。

实现 ``SafetyComponent`` Protocol。对齐 V11 主循环（``rm65_mpc_v11.py``
1925-2004 行）的硬约束两层结构：

  层 1 — X 平面墙预判：机械臂连杆不越过身体中线 (X ≤ -0.1)，
          用 ``apply_control_beta`` 做 [1.0, 0.6, 0.3, 0.0] 递降，
          取第一个预测状态满足 X 墙的控制。
  层 2 — 关节约束安全滤波：``strict_braking_check`` 检查
          q 限位 / qdot 制动感知 / TCP 速度。失败时对层 1 结果做
          [0.8, 0.6, 0.4, 0.2, 0.0] 递降；全失败 → 紧急制动。

阶段 3 · Task 3.7 扩展（R1D 多机器人路径）：

  - **可选碰撞检查注入**（``contact_checker``）：注入后在独立数据上做
    显式禁止对的预测接触检查（3.7 ``ForbiddenContactChecker``），与
    层 2 复用同一 beta 递降策略 —— 力矩 beta 与位置插值的每个候选都
    经**实际预测终态**逐一验证；初态（当前位形）已穿透时立即判不安全。
    R1D 世界没有 RM65 的身体中线语义，应 ``enable_x_wall=False`` 并
    注入检查器（X 墙与禁止对检查正交，可同时启用）；
  - **"尝试了制动" ≠ "已验证安全"**：注入碰撞检查时，全部候选失败
    返回 ``is_safe=False``（EpisodeRunner 据此停止回合），不给未验证
    的紧急制动无条件放行；**无注入的旧调用保持 RM65 语义**（紧急制动
    视为 ``is_safe=True``，episode 不中止，回归见 test_sim_components）；
  - X 平面墙 body 名在启用时**全部必须存在**（构造即解析，缺失抛
    ValueError），不再静默丢弃未知名而得到空列表空真放行；
  - 控制裁剪范围优先取 ``env.control_range``（绑定序，n 维），无该
    属性的旧环境回退 ``model.actuator_ctrlrange[:NU]``（RM65 前缀布局）。

仿真 (RM65Env) 与真机 (PlanningEnv) 具有同等预测能力（都实现
``step_from_state``），故本组件两者通用。

能力声明（不宣称的部分）：本滤波是**离散一步**预测检查 —— 每个候选
只验证 ``step_from_state`` 的下一步终态，不保证步间连续轨迹无碰撞
（步内扫掠穿透可能不被观测）；它是仿真闭环中的保护性拒绝条件，
**不构成真机安全认证**。
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import mujoco
import numpy as np
from numpy.typing import NDArray

from src.ilqt.components.execution_physics import (
    ExecutionPhysicsFacts,
    collision_gate_enabled,
    discrete_damping_control,
    find_ball_racket_contact,
    gravity_feedforward,
    rebound_velocity,
    refresh_kinematic_queries,
    x_wall_violation_reason,
)
from src.ilqt.robot_limits import RobotLimits, strict_braking_check
from src.ilqt.utils import apply_control_beta

if TYPE_CHECKING:
    # 仅类型标注：注入对象为 duck-type（须有 has_contact_at_q(q) -> bool），
    # 运行时不强制 isinstance，避免组件层对 src.sim 的硬依赖
    from src.sim.collision_checks import ForbiddenContactChecker

logger = logging.getLogger(__name__)

# X 平面墙：机械臂连杆不可越过的身体中线（世界坐标系 X 坐标上限）
_X_WALL_LIMIT: float = -0.1

# 制动/保持力矩阻尼系数（单位 N·m·s/rad）：历史 ``-20*qdot``（力矩制动）
# 与 ``-10*qdot``（击打后保持）的连续时间增益；唯一来源，不新增控制参数。
_BRAKING_DAMPING_RATE: float = 20.0

# X 平面墙检查的刚体名（公共常量 — V12 和 PredictiveSafetyFilter 共用）
X_WALL_BODY_NAMES: tuple[str, ...] = (
    "r_link1",
    "r_link2",
    "r_link3",
    "r_link4",
    "r_link5",
    "r_link6",
    "r_flange",
    "r_racket_body",
)


def braking_control(
    arm_state: NDArray[np.floating],
    *,
    is_position_mode: bool,
    nq: int,
    gravity: NDArray[np.floating] | None = None,
    env: Any | None = None,
    scratch: Any | None = None,
    damping_rate: float = _BRAKING_DAMPING_RATE,
) -> NDArray[np.floating]:
    """唯一紧急制动控制律：位置模式保持当前 q；力矩模式为阻尼制动。

    力矩模式的物理律是连续时间阻尼 ``u = -k*qdot + g(q)``（``k`` 为
    ``damping_rate``：历史力矩阻尼系数 20，单位 N·m·s/rad；``g`` 为关节
    空间重力广义力，原式只含重力项）。传入真实模型环境 ``env`` 时，用
    :func:`execution_physics.discrete_damping_control` 保持**同一阻尼系数、
    同一模型与 dt**，按隐式 Euler 离散原连续律（``(M+dt*K)qdot_next =
    M qdot - dt*C qdot`` 后施加 ``tau=-K qdot_next+g``）。稳定性保证只针对
    **该阻尼子问题**：当前状态冻结质量阵、``K=k*I``、无显式耦合项进入、
    执行器未饱和、按上式隐式求解时，离散特征值 ``m_i/(m_i+dt*k)``
    （``m_i>0`` 为冻结质量阵特征值）在任意正 dt 下均位于单位圆内、形式
    稳定；质量阵/耦合进入离散动力学，``dt→0`` 严格回到原律，且施加力矩
    不显式抵消科氏/离心项。全机器人闭环/执行路径仍含以偏置差形式进入
    显式预测项、施加力矩不抵消的科氏/离心项，以及关节非线性、控制/力矩
    饱和与执行器积分器，故该结论**不等于**全系统任意 dt 稳定；已验范围
    是 B1R2 的冻结模型、单位 N·m·s/rad、``dt=0.005 s``、900 步主段预算与
    ``tests/test_braking_discrete_stability.py`` 的对应断言，未做任意 dt
    的全系统实验。低惯量关节不再出现显式离散阻尼的 |λ|>1 失稳、扭矩
    饱和极限环与漂移；静止时 ``qdot=0`` 退化为重力补偿，与旧行为一致。
    未绑定真实模型（轻量测试替身/历史调用）时保持显式式
    ``-k*qdot + gravity``，语义逐位不变。

    该函数是执行安全器、可行初值生成、策略停止制动共用的唯一控制律来源；
    返回值未裁剪，调用方负责投影到控制盒，并在任何真实执行前走完整安全
    验证。

    Args:
        arm_state: 臂状态 ``[q, qdot]``（至少 ``2*nq`` 维）。
        is_position_mode: 是否位置执行器模式。
        nq: 臂关节数。
        gravity: 力矩模式的控制空间重力补偿 ``g_ctrl(q)``；真实模型分支把它交给
            :func:`execution_physics.discrete_damping_control` 的隐式离散（同时进入
            速度解与输出力矩），None 表示内部模型重力；未绑定真实模型的显式路径
            中 None 等价零。
        env: 可选真实执行/预测环境；提供时走隐式 Euler 离散实现（稳定性范围见上文）。
        scratch: 可选复用的 ``MjData``（隐式离散实现用）。
        damping_rate: 连续时间阻尼率 ``k``（默认历史增益 20，不新增调参）。

    Returns:
        控制命令向量，长度 ``nq``；返回值未裁剪。
    """
    state = np.asarray(arm_state, dtype=np.float64)
    if is_position_mode:
        return np.array(state[:nq], dtype=np.float64)
    model = getattr(env, "model", None) if env is not None else None
    if model is not None and hasattr(model, "nq"):
        # 调用方已取得的控制空间重力补偿（策略注入值）必须随隐式离散
        # 同时进入速度解与输出力矩，不能退化为内部模型默认重力。
        return discrete_damping_control(
            env,
            state,
            damping_rate=float(damping_rate),
            scratch=scratch,
            gravity_control=gravity,
        )
    u = -float(damping_rate) * np.asarray(state[nq:], dtype=np.float64)
    if gravity is not None:
        u = u + np.asarray(gravity, dtype=np.float64)
    return u

def clone_prediction_environment(env: Any) -> Any:
    """克隆一个环境用于隔离预测（独立 live MjData，不触碰输入环境）。

    浅拷贝环境对象后替换其 live ``data`` 与私有 ``_scratch`` 为新的
    ``MjData``，并用 ``mj_copyData`` 复制调用时刻的完整 live 状态（qpos/
    qvel/act/time/warmstart/ctrl 等）。模型独立深拷贝（含碰撞开关
    ``geom_contype/geom_conaffinity/pair_margin`` 等动态数组），预测不得
    写回 live 模型；雅可比缓存清空，避免把旧数据缓存的列带进预测。

    Args:
        env: 具备 ``model``/``data`` 属性的机器人环境。

    Returns:
        独立环境副本；对其 ``step``/``set_arm_state`` 不修改原环境。
    """
    clone = copy.copy(env)
    model = env.model
    # R1-S04：真实 MuJoCo 模型必须独立深拷贝。执行层每步会改
    # ``geom_contype/geom_conaffinity``（碰撞窗口）与 ``pair_margin``
    # （episode 接触开关）；浅拷贝共享模型会把预测副作用写进 live 模型。
    if isinstance(model, mujoco.MjModel):
        model = copy.deepcopy(model)
        clone.model = model
        # 模型副本的碰撞备份必须从副本自身重建，不能继承 live 的备份。
        for attr in ("_arm_contype_save", "_arm_conaffinity_save"):
            if hasattr(clone, attr):
                delattr(clone, attr)
    data = mujoco.MjData(model)
    mujoco.mj_copyData(data, model, env.data)
    clone.data = data
    if hasattr(clone, "_scratch"):
        clone._scratch = mujoco.MjData(model)
    # R2-S01/S04：预测直接走纯物理步进 + 真值读取，不经过观测管线
    # （preprocessor/estimator 会推进 Python 状态并改变 live 观测计数）。
    # 克隆上的观测态显式清空，确保 step_full 即使被调用也不会推进估计器。
    for attr in ("_preprocessor", "_estimator", "_cached_ball_state"):
        if hasattr(clone, attr):
            try:
                setattr(clone, attr, None)
            except AttributeError as exc:
                # R5-03：只读 property 会继续共享 live 观测/估计状态；
                # 无法隔离时必须 fail-closed，不能吞错后拿共享状态预测。
                raise RuntimeError(
                    f"预测隔离失败：{type(env).__name__}.{attr} 为只读且仍共享 live 状态"
                ) from exc
            if getattr(clone, attr) is not None:
                raise RuntimeError(
                    f"预测隔离失败：{type(env).__name__}.{attr} 清空后仍可见共享值"
                )
    # I3：预测步不得触发 live 接触观察器/时间合同（R1D ProfileSimEnv 在
    # ``step`` 中调用 ``self._contact_observer.on_step``；浅拷贝会共享该
    # 引用）。隔离副本必须显式解绑观察器，其他运行期缓存一并清空。
    for attr in ("_contact_observer", "_jacp_cache", "_jacr_cache"):
        if hasattr(clone, attr):
            try:
                setattr(clone, attr, None)
            except AttributeError:
                pass
    return clone


@dataclass(frozen=True)
class RecoveryWindow:
    """有限恢复预算窗口（T5）：单次 filter 前的执行事实快照。

    Attributes:
        physical_step: 当前待执行物理步的绝对步号（从 0 起）。
        remaining_main_steps: 计入当前待执行步在内的剩余主段步数。
        remaining_post_hit_steps: 主段结束后仍必须验证的尾段步数。

    Raises:
        ValueError: 任一计数字段为负，或窗口总预算为 0。
    """

    physical_step: int
    remaining_main_steps: int
    remaining_post_hit_steps: int

    def __post_init__(self) -> None:
        if int(self.physical_step) < 0:
            raise ValueError("RecoveryWindow.physical_step 必须非负")
        if int(self.remaining_main_steps) < 0:
            raise ValueError("RecoveryWindow.remaining_main_steps 必须非负")
        if int(self.remaining_post_hit_steps) < 0:
            raise ValueError("RecoveryWindow.remaining_post_hit_steps 必须非负")
        if int(self.remaining_main_steps) + int(self.remaining_post_hit_steps) <= 0:
            raise ValueError("RecoveryWindow 有限恢复预算必须大于 0")

    @classmethod
    def for_braking_continuation(
        cls, *, physical_step: int, total_steps: int
    ) -> RecoveryWindow:
        """构造 timed 制动续段窗口 ``(n, T−n, 0)``（R1-06）。

        当前候选步使用真实相位事实，其后每一步都按既有制动律在有限预算
        内验证；不再沿用 ``(n, 0, T−n)`` 的旧恢复语义。

        Args:
            physical_step: 当前待执行物理步 n。
            total_steps: 原评价协议总观察步数 T。

        Returns:
            :class:`RecoveryWindow`。

        Raises:
            ValueError: ``T <= n``（无剩余预算，不构造窗口）。
        """
        n = int(physical_step)
        total = int(total_steps)
        if total <= n:
            raise ValueError(
                f"制动续段窗口要求 total_steps>physical_step，收到 {n}/{total}"
            )
        return cls(
            physical_step=n,
            remaining_main_steps=total - n,
            remaining_post_hit_steps=0,
        )



def _callable_accepts_kwarg(fn: Any, name: str) -> bool:
    """Return whether ``fn`` declares keyword parameter ``name``.

    R6-B：尾段控制注入是可选的窄能力；旧测试替身可能只接受位置参数。
    仅在生产装配注入带 ``env`` 参数的新闭包时传递隔离环境，避免改变
    既有调用协议或静默吞掉内部 TypeError。
    """
    if not callable(fn):
        return False
    try:
        import inspect

        return name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _physical_ball_truth(env: Any) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """读取物理球真值（绕过执行层估计器/缓存；无该 API 时退回 get_ball_state）。"""
    truth = getattr(env, "get_ball_truth_state", None)
    if callable(truth):
        pos, vel = truth()
        return (
            np.asarray(pos, dtype=np.float64).copy(),
            np.asarray(vel, dtype=np.float64).copy(),
        )
    pos, vel = env.get_ball_state()
    return (
        np.asarray(pos, dtype=np.float64).copy(),
        np.asarray(vel, dtype=np.float64).copy(),
    )


@dataclass
class _PredictionWorkspace:
    """隔离预测工作区（R1-S04）：模型/数据/Python 运行期状态的唯一快照。

    每个 ``filter`` 入口从 live 环境抓一次完整 ``MjData`` 快照与物理球真值；
    每个候选 ``reset`` 回该快照，逐步推进后不会写回 live 环境。模型深拷贝
    一次（约 ms 级），候选间只做 ``mj_copyData``（约 0.03 ms）。

    Attributes:
        env: 隔离克隆环境（独立 MjModel 与 MjData）。
        snapshot: filter 入口的完整 MjData 快照。
        enabled_contype/enabled_conaffinity: 碰撞启用态数组（reset 时恢复）。
        enabled_pair_margin: R1D 球—拍 pair margin 启用态数组。
        facts: 执行层只读物理事实（k_hit/ball_was_hit/geom ids 等）。
        ball_was_hit: 回放中演化的命中状态。
    """

    env: Any
    query_env: Any
    snapshot: mujoco.MjData
    enabled_contype: NDArray[np.integer]
    enabled_conaffinity: NDArray[np.integer]
    enabled_pair_margin: NDArray[np.floating] | None
    facts: ExecutionPhysicsFacts
    ball_was_hit: bool
    gravity_scratch: Any
    # R5-01：执行层在 step_full 前通过 ``get_ball_vel()`` 读取的球速
    # （上一物理步 observe 写入的缓存/估计值），不是预测端物理真值。
    # filter 入口抓取一次，供候选首步反弹使用同一输入语义。
    entry_ball_velocity: NDArray[np.floating]

    @classmethod
    def create(cls, live_env: Any, facts: ExecutionPhysicsFacts) -> _PredictionWorkspace:
        """从 live 环境创建隔离工作区（模型深拷贝一次）。"""
        clone = clone_prediction_environment(live_env)
        model = clone.model
        snapshot = mujoco.MjData(model)
        mujoco.mj_copyData(snapshot, model, clone.data)
        enabled_contype = np.asarray(model.geom_contype, dtype=np.int32).copy()
        enabled_conaffinity = np.asarray(model.geom_conaffinity, dtype=np.int32).copy()
        pair_margin: NDArray[np.floating] | None = None
        if hasattr(model, "pair_margin"):
            pair_margin = np.asarray(model.pair_margin, dtype=np.float64).copy()
        # RM65 set_arm_collision(True) 需要备份数组；克隆模型不继承 live 备份。
        if callable(getattr(clone, "set_arm_collision", None)):
            ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
            if ball_body >= 0:
                geom_start = int(model.body_geomadr[ball_body])
                clone._arm_contype_save = np.asarray(  # type: ignore[attr-defined]
                    enabled_contype[:geom_start]
                ).copy()
                clone._arm_conaffinity_save = np.asarray(  # type: ignore[attr-defined]
                    enabled_conaffinity[:geom_start]
                ).copy()
        query_env = copy.copy(clone)
        query_env.data = mujoco.MjData(model)
        mujoco.mj_copyData(query_env.data, model, clone.data)
        if hasattr(query_env, "_scratch"):
            query_env._scratch = mujoco.MjData(model)
        for attr in ("_jacp_cache", "_jacr_cache", "_cached_ball_state"):
            if hasattr(query_env, attr):
                setattr(query_env, attr, None)
        return cls(
            env=clone,
            query_env=query_env,
            snapshot=snapshot,
            enabled_contype=enabled_contype,
            enabled_conaffinity=enabled_conaffinity,
            enabled_pair_margin=pair_margin,
            facts=facts,
            ball_was_hit=bool(facts.ball_was_hit),
            gravity_scratch=mujoco.MjData(model),
            entry_ball_velocity=np.asarray(
                live_env.get_ball_vel(), dtype=np.float64
            ).copy(),
        )

    def capture(self, live_env: Any, facts: ExecutionPhysicsFacts) -> None:
        """抓取新 filter 入口的完整 live 数据快照与执行层事实。"""
        model = self.env.model
        mujoco.mj_copyData(self.snapshot, model, live_env.data)
        # R2-S01：执行层每次 execute 结束都会恢复碰撞启用态；filter 入口
        # 是新的执行边界，按 live 当前启用态刷新快照（含 pair_margin）。
        self.enabled_contype = np.asarray(
            live_env.model.geom_contype, dtype=np.int32
        ).copy()
        self.enabled_conaffinity = np.asarray(
            live_env.model.geom_conaffinity, dtype=np.int32
        ).copy()
        if self.enabled_pair_margin is not None and hasattr(
            live_env.model, "pair_margin"
        ):
            self.enabled_pair_margin = np.asarray(
                live_env.model.pair_margin, dtype=np.float64
            ).copy()
        self.facts = facts
        self.ball_was_hit = bool(facts.ball_was_hit)
        self.entry_ball_velocity = np.asarray(
            live_env.get_ball_vel(), dtype=np.float64
        ).copy()

    def reset(self) -> None:
        """恢复 filter 入口快照与启用态碰撞数组/缓存。"""
        model = self.env.model
        mujoco.mj_copyData(self.env.data, model, self.snapshot)
        model.geom_contype[:] = self.enabled_contype
        model.geom_conaffinity[:] = self.enabled_conaffinity
        if self.enabled_pair_margin is not None:
            model.pair_margin[:] = self.enabled_pair_margin
        for attr in (
            "_cached_ball_state",
            "_jacp_cache",
            "_jacr_cache",
        ):
            if hasattr(self.env, attr):
                setattr(self.env, attr, None)
        invalidate = getattr(self.env, "_invalidate_jacobian_cache", None)
        if callable(invalidate):
            invalidate()
        self.ball_was_hit = bool(self.facts.ball_was_hit)
        refresh_kinematic_queries(self.env)

    def distance(self) -> float:
        """当前克隆状态下拍面中心到物理球真值的距离（米）。"""
        env = self.env
        refresh_kinematic_queries(env)
        # 先读真值位置（避免 get_ball_pos 的缓存/估计路径）。
        truth = getattr(env, "get_ball_truth_state", None)
        if callable(truth):
            ball_pos, _ = truth()
        else:
            ball_pos, _ = env.get_ball_state()
        return float(
            np.linalg.norm(
                np.asarray(env.get_ee_pos(), dtype=np.float64)
                - np.asarray(ball_pos, dtype=np.float64)
            )
        )

    def gravity(self, arm_state: NDArray[np.floating]) -> NDArray[np.floating]:
        """当前预测状态下力矩制动/保持所需的重力前馈 ``g(q)``（R4-03）。"""
        return gravity_feedforward(
            self.env, arm_state, scratch=self.gravity_scratch
        )

    def step(self, u: NDArray[np.floating]) -> NDArray[np.floating]:
        """在克隆上推进一个纯物理步并返回臂状态（R2-S01）。"""
        env = self.env
        # R2-S01：不调用 step_full → observe，避免 preprocessor/estimator
        # 推进；物理步进后球状态从 data 真值读取。
        result = env.step(u)
        if isinstance(result, tuple):
            result = result[0]
        # 官方 jac 依赖 kinematics + comPos；mj_step 后 pin/接触开关可能改写
        # 部分状态，显式刷新查询量（不改积分器状态、不推进物理）。
        refresh_kinematic_queries(env)
        return np.asarray(result, dtype=np.float64)

    def ball_velocity(self) -> NDArray[np.floating]:
        """克隆的物理球速度（真值路径，绕过估计器/缓存）。"""
        return np.asarray(
            _physical_ball_truth(self.env)[1], dtype=np.float64
        ).copy()

    def set_ball_velocity(self, vel: NDArray[np.floating]) -> None:
        """在克隆上写入反弹后球速度。"""
        self.env.set_ball_vel(np.asarray(vel, dtype=np.float64))

    def set_collision(self, enabled: bool) -> None:
        """设置克隆的球—拍碰撞开关（仅真实模型克隆支持）。"""
        setter = getattr(self.env, "set_arm_collision", None)
        if callable(setter):
            setter(bool(enabled))


class PredictiveSafetyFilter:
    """预测性安全滤波 — 使用 ``env.step_from_state`` 逐步预测。

    实现 ``SafetyComponent`` Protocol。

    beta 递降策略对齐 V11：

      - X 平面墙层: ``[1.0, 0.6, 0.3, 0.0]``。
      - 关节约束层: ``[0.8, 0.6, 0.4, 0.2, 0.0]``（不含 1.0，因层 1
        输出已在 beta=1.0 下做过关节检查）。
      - 力矩模式: ``u_try = beta * u``；位置模式: ``u_try = q + beta*(u-q)``。
      - 注入碰撞检查时每个候选额外验证预测终态无禁止对接触。

    全部 beta 失败时进入紧急制动（位置模式 hold 当前 q，力矩模式施加
    ``-20*qdot`` 阻尼力矩）：

      - **无注入（RM65 旧语义）**：制动视为 ``is_safe=True``（episode
        不中止，与 V11 一致）；
      - **注入 contact_checker（R1D）**：制动只是"尝试了制动"，未经
        验证 → 返回 ``is_safe=False``（停止回合），不给未验证制动
        无条件放行。

    Attributes:
        k_hit_remaining: 距击球剩余步数。由上层每拍更新，用于终段豁免
            (``k_hit ≤ terminal_exempt_steps`` 时跳过 qdot/TCP 检查)。
            默认 99 = 全程无豁免。
        emergency_stop_count: 累计紧急制动次数（供诊断读取）。

    Args:
        env: RobotEnv 实例（须有 ``step_from_state`` / ``set_arm_state`` /
            ``update_kinematics`` / ``get_ball_state`` / ``set_ball_state`` /
            ``dt`` / ``actuator_mode``）。
        robot_limits: RobotLimits 实例（维数 n 通用）。
        is_position_mode: 位置模式时用 q 插值，力矩模式用力矩缩放。
        arm_nq: 臂关节数（默认 6；R1D 为 7）。
        enable_x_wall: 是否启用 X 平面墙预判（默认 True，对齐 V11）。
            启用时 RM65 body 名必须全部存在于模型（缺失即构造失败）。
        contact_checker: 可选禁止对碰撞检查器（须有
            ``has_contact_at_q(q) -> bool``，如 3.7
            ``ForbiddenContactChecker.from_env(env, pairs)``）。None =
            不注入（旧 RM65 默认行为，语义不变）。

    Raises:
        ValueError: enable_x_wall=True 且模型缺少任一 X 墙 body 名
            （不再空列表空真放行）。
    """

    # R2-P01：物理事实缓存默认值；测试/兼容路径可能 object.__new__ 构造。
    _facts_snapshot: ExecutionPhysicsFacts | None = None

    def __init__(
        self,
        env: object,
        robot_limits: RobotLimits,
        is_position_mode: bool = False,
        arm_nq: int = 6,
        enable_x_wall: bool = True,
        contact_checker: ForbiddenContactChecker | None = None,
        *,
        x_wall_body_names: tuple[str, ...] | None = None,
        x_wall_limit: float | None = None,
        recovery_tail_control: Callable[[NDArray[np.floating]], NDArray[np.floating]]
        | None = None,
        require_recovery_window: bool = False,
        gravity_control: Callable[[Any, NDArray[np.floating]], NDArray[np.floating]]
        | None = None,
    ) -> None:
        """初始化预测性安全滤波器。

        Args:
            env: 规划/仿真环境。
            robot_limits: 关节约束参数。
            is_position_mode: 是否位置模式。
            arm_nq: 臂关节数。
            enable_x_wall: 是否启用 X 平面墙。
            contact_checker: 可选禁止对碰撞检查器（None = 旧默认）。
            x_wall_body_names: T4 新增 keyword-only。X 平面墙检查的刚体名
                元组；None 时保持 RM65 共享常量 ``X_WALL_BODY_NAMES``
                （旧行为逐位不变）。供 V12RobotBundle 的 ``x_wall`` 配置
                显式映射“世界 X 平面 + 检查刚体”，不在组件层硬编码单一
                机器人布局。
            x_wall_limit: T4 新增 keyword-only。世界坐标系 X 坐标上限
                （米）；None 时保持 RM65 常量 ``-0.1``。R1D 的机体坐标
                中线保护由 contact_checker 承担（``enable_x_wall=False``），
                此处只表达“世界 X 平面”这一语义，不照搬 RM65 数值。

        Raises:
            ValueError: enable_x_wall=True 且 X 墙 body 名缺失。
        """
        self._env = env
        self._limits = robot_limits
        # R4-03：力矩制动/保持的重力前馈复用同一 MjData 快照。
        self._gravity_scratch: Any | None = None
        self._is_position_mode = is_position_mode
        self._nq = arm_nq
        self._enable_x_wall = enable_x_wall
        self._contact_checker = contact_checker
        # X 墙语义参数（None → RM65 旧常量，T0 行为逐位不变）
        self._x_wall_body_names: tuple[str, ...] = (
            X_WALL_BODY_NAMES if x_wall_body_names is None else tuple(x_wall_body_names)
        )
        self._x_wall_limit: float = (
            _X_WALL_LIMIT if x_wall_limit is None else float(x_wall_limit)
        )

        # dt / NU 从环境读取（运行时固定）
        self._dt: float = float(env.dt)  # type: ignore[attr-defined]
        nu = getattr(env, "NU", arm_nq)
        self._nu: int = int(nu)

        # beta 递降表（对齐 V11）
        self._beta_list_x: list[float] = [1.0, 0.6, 0.3, 0.0]
        self._beta_list_safety: list[float] = [0.8, 0.6, 0.4, 0.2, 0.0]

        # T5：尾段控制函数与有限恢复窗口均由上层（assembly）注入/提供；
        # None 时完全保持旧的一步预测语义，不声称有限恢复已验证。
        self._recovery_tail_control = recovery_tail_control
        self._tail_control_accepts_env = _callable_accepts_kwarg(
            recovery_tail_control, "env"
        )
        self._require_recovery_window = bool(require_recovery_window)
        # R5-02：重力前馈只在 V12 装配显式绑定 actuator 映射策略时启用；
        # 默认 None 保持 6eb 历史 API 的纯阻尼/位置保持语义。
        self._gravity_control = gravity_control
        self._recovery_window: RecoveryWindow | None = None
        # R1-P05：窗口单次消费/过期事实。physical_step 必须严格递增，
        # 同一步/更早步重复安装不得被当成新窗口；reset 由组装层在
        # 新回合边界调用 ``reset_recovery_tracking``。
        self._last_consumed_physical_step: int | None = None
        self._invalid_recovery_window_reason: str | None = None
        self._recovery_epoch: int = 0
        # R1-S04：执行层物理视图（SimComponent 只读引用）与隔离工作区。
        self._physics_view: object | None = None
        self._workspace: _PredictionWorkspace | None = None
        self._facts_snapshot: ExecutionPhysicsFacts | None = None
        self._workspace_error: str | None = None
        self._prediction_error: str | None = None
        self._window_epoch: int | None = None
        # I2：经一步+后续验证通过的制动候选次数（诊断/测试读取）。
        self.verified_braking_count: int = 0

        # 运行时状态（上层每拍更新）
        self.k_hit_remaining: int = 99
        # 显式 timing 模式：候选步沿用当前接受窗口倒计时，进入"当前候选
        # 一步 + 其后既有制动"的有限恢复续段后不再有击球窗口（k_hit=None）。
        # 关闭时完全保持旧协议模式语义（续段沿用同一 k_hit_remaining）。
        self._timed_braking_continuation: bool = False
        self.emergency_stop_count: int = 0
        # 最近一次 filter 的拒绝原因（调参评价统计用；不改变返回值语义）。
        self.last_stop_reason: str | None = None

        # X 平面墙 body IDs：启用时构造即解析（缺失即失败，不空真放行）
        self._x_wall_body_ids: list[int] | None = None
        if self._enable_x_wall:
            self._x_wall_body_ids = self._resolve_x_wall_body_ids()

    # ── 内部辅助 ───────────────────────────────────────────────────────────

    def bind_execution_physics(self, view: object | None) -> None:
        """绑定执行层物理视图（R1-S04）。

        生产 ``assemble_episode`` 在构造 ``SimComponent`` 后传入该对象；预测
        步会读取其 ``ball_was_hit``/``_always_collision`` 复用真实碰撞窗口
        判定。未绑定时保守地启用碰撞（与旧一步预测的模型残留态一致）。

        Args:
            view: ``SimComponent`` 或具备同名属性的只读视图，或 ``None``。
        """
        self._physics_view = view

    @staticmethod
    def _set_prediction_collision(env: object, enabled: bool) -> None:
        """设置预测环境碰撞开关；仅有真实 MjModel 的执行环境支持。"""
        setter = getattr(env, "set_arm_collision", None)
        if callable(setter):
            setter(bool(enabled))

    def _resolve_x_wall_body_ids(self) -> list[int]:
        """解析 X 平面墙刚体 IDs（按名查找；任一缺失即失败）。

        旧实现对未知名静默丢弃可得空列表，``all()`` 空真放行 —— 已废弃：
        名单中任一 body 不存在说明模型不是 RM65 布局（或名单漂移），
        必须显式失败，不允许以空集冒充 X 墙保护。

        Raises:
            ValueError: 任一 X 墙 body 名在模型中不存在。
        """
        model = self._env.model  # type: ignore[attr-defined]
        ids: list[int] = []
        missing: list[str] = []
        for name in self._x_wall_body_names:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                missing.append(name)
            else:
                ids.append(int(bid))
        if missing:
            raise ValueError(
                f"X 平面墙 body 名缺失 {missing}（模型非 RM65 布局；"
                "缺失不得空真放行 —— R1D 等多机器人场景应 "
                "enable_x_wall=False 并注入 contact_checker 显式禁止对检查）"
            )
        return ids

    def _control_range(self) -> NDArray[np.floating]:
        """读取控制裁剪范围 (NU,2)：优先 env.control_range（绑定序）。"""
        rng = getattr(self._env, "control_range", None)
        if rng is not None:
            return np.asarray(rng, dtype=np.float64)
        model = self._env.model  # type: ignore[attr-defined]
        return np.asarray(
            model.actuator_ctrlrange[: self._nu], dtype=np.float64
        )

    def set_timed_braking_continuation(self, enabled: bool) -> None:
        """设置有限恢复续段是否按"无击球窗口"处理（显式 timing 模式）。

        Args:
            enabled: True 时，候选步使用执行层当前窗口事实（可无窗口），
                其后制动续段一律以 ``k_hit=None`` 验证（不触发终段豁免、
                保持首次真实接触通道）；False 保持旧协议模式逐位语义。
        """
        self._timed_braking_continuation = bool(enabled)

    def _candidate_k_hit(
        self, facts: ExecutionPhysicsFacts
    ) -> int | None:
        """候选当前步使用的 k_hit（timed 模式允许 None）。"""
        if self._timed_braking_continuation:
            # R1-06：timed 相位的事实窗口只用于碰撞门控，绝不进入
            # strict_braking_check 的终段豁免预算（None 永不触发豁免）。
            return None
        return int(self.k_hit_remaining)

    def _continuation_k_hit(
        self, facts: ExecutionPhysicsFacts, index: int
    ) -> int | None:
        """有限恢复续段第 index 步使用的 k_hit（timed 模式续段无窗口）。"""
        if not self._timed_braking_continuation:
            return int(self.k_hit_remaining)
        # R1-06：timed 候选步与续段一律无豁免预算。
        return None

    def set_recovery_window(self, window: RecoveryWindow | None) -> None:
        """设置/清除下一次 ``filter`` 使用的有限恢复窗口。

        每个窗口只消费一次；上层每步在 ``filter`` 前重新设置。``None``
        表示本步无有限恢复事实，不改变旧一步预测行为，也不声称已验证。

        Args:
            window: 有限恢复预算窗口，或 ``None``。

        Raises:
            TypeError: 传入对象不是 :class:`RecoveryWindow`。
        """
        if window is not None and not isinstance(window, RecoveryWindow):
            raise TypeError("recovery window 必须是 RecoveryWindow 或 None")
        if (
            window is not None
            and self._last_consumed_physical_step is not None
            and int(window.physical_step) <= self._last_consumed_physical_step
        ):
            # R1-P05：过期/重复步号的窗口不设置，记录原因让 filter
            # fail-closed；不得把旧窗口再当成本步已验证事实。
            self._recovery_window = None
            self._invalid_recovery_window_reason = (
                "recovery window stale: physical_step "
                f"{int(window.physical_step)} <= last consumed "
                f"{self._last_consumed_physical_step}"
            )
            return
        self._recovery_window = window
        self._window_epoch = int(self._recovery_epoch)

    def reset_recovery_tracking(self) -> None:
        """新回合边界推进窗口 epoch 并清空消费/过期跟踪（P05 epoch）。

        不静默清除尚未消费的窗口：旧 epoch 的窗口若在 reset 后到达 filter，
        必须被 epoch 校验显式拒绝，而不是被当成“无窗口”降级为旧一步语义。
        """
        self._last_consumed_physical_step = None
        self._invalid_recovery_window_reason = None
        self._recovery_epoch += 1

    def _prediction_facts(self) -> ExecutionPhysicsFacts:
        """读取执行层只读物理事实；未绑定 view 时保守启用碰撞。"""
        view = self._physics_view
        if view is not None:
            fn = getattr(view, "prediction_facts", None)
            if callable(fn):
                facts = fn()
                if isinstance(facts, ExecutionPhysicsFacts):
                    return facts
            return ExecutionPhysicsFacts(
                k_hit=int(getattr(view, "_k_hit", self.k_hit_remaining)),
                step=int(getattr(view, "_step_count", -1)),
                ball_was_hit=bool(getattr(view, "ball_was_hit", False)),
                always_collision=bool(getattr(view, "_always_collision", False)),
                ball_geom_id=None,
                racket_geom_ids=None,
            )
        return ExecutionPhysicsFacts(
            k_hit=int(self.k_hit_remaining),
            step=-1,
            ball_was_hit=False,
            always_collision=False,
            ball_geom_id=None,
            racket_geom_ids=None,
        )

    def _ensure_workspace(self) -> _PredictionWorkspace | None:
        """为本次 filter 准备隔离工作区；真实模型失败即 fail-closed。"""
        env = self._env
        model = getattr(env, "model", None)
        if not isinstance(model, mujoco.MjModel) or not hasattr(env, "data"):
            return None
        try:
            facts = self._prediction_facts()
            if self._workspace is None:
                self._workspace = _PredictionWorkspace.create(env, facts)
            else:
                self._workspace.capture(env, facts)
        except Exception as exc:  # noqa: BLE001  # 生产路径禁止回退 live（R1-S04）
            self._workspace = None
            self._facts_snapshot = None
            self._workspace_error = (
                f"prediction isolation failed: {type(exc).__name__}: {exc}"
            )
            return None
        self._workspace_error = None
        self._facts_snapshot = facts
        return self._workspace

    def _gate_for_index(self, ws: _PredictionWorkspace, index: int) -> bool:
        """按执行层事实与回放序号判断是否启用球—拍碰撞。

        timed 续段（index>0 且启用制动续段上下文）没有击球窗口，按
        ``k_hit=None`` 保留首次真实接触通道；旧整数路径逐位不变。
        """
        facts = ws.facts
        if facts.k_hit is None:
            k_hit: int | None = None
        elif self._timed_braking_continuation and index > 0:
            k_hit = None
        else:
            k_hit = max(0, int(facts.k_hit) - int(index))
        return collision_gate_enabled(
            ball_was_hit=ws.ball_was_hit,
            always_collision=bool(facts.always_collision),
            k_hit=k_hit,
            distance=ws.distance(),
        )

    def _rebound_execution_inputs(
        self,
        ws: _PredictionWorkspace,
        ball_pre: NDArray[np.floating],
    ) -> None:
        """在真实命中的窄路径上按执行层顺序读取反弹输入并写回球速。

        执行层在接触判定后先恢复碰撞门控（R1D 内含 ``mj_forward``），再
        读取拍面法向/速度。本方法只负责同一基础物理语义：恢复门控后显式
        刷新 ``kinematics→comPos`` 查询量，再读取 ``v_ee``/``n`` 并写回
        ``rebound_velocity``；不推进 live、不重建已发生接触事实。

        Args:
            ws: 隔离预测工作区（已推进一个物理步）。
            ball_pre: 本步执行层真实 pre-step 球速。
        """
        ws.set_collision(True)
        refresh_kinematic_queries(ws.env)
        rebound = rebound_velocity(
            np.asarray(ball_pre, dtype=np.float64),
            np.asarray(ws.env.get_ee_vel(), dtype=np.float64),
            np.asarray(ws.env.get_ee_normal(), dtype=np.float64),
        )
        ws.set_ball_velocity(rebound)

    def _advance_main_step(
        self,
        ws: _PredictionWorkspace,
        u_try: NDArray[np.floating],
        *,
        index: int,
        ball_pre: NDArray[np.floating],
        enable_collision: bool | None = None,
    ) -> NDArray[np.floating]:
        """主段/预测共用的窄物理步原语（执行层同源顺序）。

        顺序固定为：按执行事实决定碰撞门控 → 物理前进一步 → 刷新
        FK/jac 查询量 → 若本步真实命中则恢复门控并刷新后再读反弹输入。
        主段预测与有限恢复主段都调用本方法，避免两处顺序漂移。

        Args:
            ws: 隔离工作区（调用方已 ``reset``）。
            u_try: 本步控制。
            index: 相对 filter 入口的回放序号（用于 k_hit 门控）。
            ball_pre: 执行层 pre-step 球速（仅命中帧使用）。
            enable_collision: 显式门控（相位同源）；None 表示按主段计算。

        Returns:
            下一步臂状态。
        """
        enable = (
            self._gate_for_index(ws, index)
            if enable_collision is None
            else bool(enable_collision)
        )
        ws.set_collision(enable)
        x_next = np.asarray(ws.step(u_try), dtype=np.float64)
        if enable and not ws.ball_was_hit:
            speed = find_ball_racket_contact(ws.env, ws.facts)
            if speed is not None:
                ws.ball_was_hit = True
                self._rebound_execution_inputs(ws, ball_pre)
        ws.set_collision(True)
        return x_next

    def _advance_tail_step(
        self,
        ws: _PredictionWorkspace,
        u_try: NDArray[np.floating],
    ) -> NDArray[np.floating]:
        """尾段窄物理步：保持碰撞启用、复用基础物理规则、不触发击球反弹。

        真实 post-hit 直步路径不做球—拍接触判定/自定义反弹，仅推进
        ``env.step``（含地面解析弹跳）；预测尾段镜像同一语义。

        Args:
            ws: 隔离工作区。
            u_try: 尾段控制。

        Returns:
            下一步臂状态。
        """
        ws.set_collision(True)
        return np.asarray(ws.step(u_try), dtype=np.float64)

    def _predict_state(
        self,
        u_try: NDArray[np.floating],
        arm_state: NDArray[np.floating],
        ws: _PredictionWorkspace | None,
        *,
        enable_collision: bool | None = None,
    ) -> tuple[Any, NDArray[np.floating]]:
        """在隔离工作区上预测一步，不触碰 live 环境。

        Args:
            u_try: 待验证控制。
            arm_state: 当前真实臂状态。
            ws: 隔离工作区；None 仅限无真实 MjModel 的测试假环境。
            enable_collision: 显式碰撞门控（相位同源）；None 表示主段
                按 ``k_hit-index`` 计算。
        """
        if ws is not None:
            ws.reset()
            env = ws.env
            # 主段/有限恢复共用同一窄物理步原语；入口球速取执行层真实
            # pre-step 值（observe 缓存/估计），后续命中帧由工作区物理状态
            # 提供 ``ball_pre``。
            x_next = self._advance_main_step(
                ws,
                u_try,
                index=0,
                ball_pre=ws.entry_ball_velocity,
                enable_collision=enable_collision,
            )
            return env, x_next
        # 仅无真实 MjModel 的测试假环境：deepcopy 后预测，live 不被写。
        work: Any
        try:
            work = copy.deepcopy(self._env)
        except Exception as exc:
            raise RuntimeError(
                f"fake prediction isolation failed: {type(exc).__name__}: {exc}"
            ) from exc
        work.set_arm_state(arm_state)
        ball_pos, ball_vel = _physical_ball_truth(work)
        work.set_ball_state(ball_pos, ball_vel)
        x_next = np.asarray(
            work.step_from_state(arm_state, u_try), dtype=np.float64
        )
        return work, x_next

    @staticmethod
    def _safety_query_env(ws: _PredictionWorkspace | None, fallback: Any) -> Any:
        """安全查询专用环境：优先使用工作区的独立查询副本。

        ``strict_braking_check``/X 墙检查会在环境上 ``set_arm_state`` +
        ``mj_forward``；位置模式下这会改写连续积分状态。查询副本与预测
        物理环境分离，保证候选回放不被安全检查污染。
        """
        if ws is not None:
            return ws.query_env
        return fallback

    def _x_wall_only(
        self,
        u_try: NDArray[np.floating],
        arm_state: NDArray[np.floating],
        ws: _PredictionWorkspace | None,
        window: RecoveryWindow | None = None,
    ) -> bool:
        """层 1：只做一步预测并检查 X 平面墙（相位与候选验证一致）。"""
        if not self._enable_x_wall or not self._x_wall_body_ids:
            return True
        first_enable = (
            True
            if window is not None and int(window.remaining_main_steps) == 0
            else None
        )
        try:
            env, x_pred = self._predict_state(
                u_try, arm_state, ws, enable_collision=first_enable
            )
            query_env = self._safety_query_env(ws, env)
            return self._x_wall_reason(query_env, x_pred) is None
        except Exception as exc:  # noqa: BLE001 - 任何隔离失败均 fail-closed
            self._prediction_error = (
                f"x-wall prediction failed: {type(exc).__name__}: {exc}"
            )
            return False

    def _evaluate_candidate(
        self,
        u_try: NDArray[np.floating],
        arm_state: NDArray[np.floating],
        ws: _PredictionWorkspace | None,
        window: RecoveryWindow | None,
    ) -> tuple[bool, str]:
        """单候选：隔离一步硬条件 + X 墙 + 有限恢复（与执行层同一语义）。"""
        first_enable = (
            True
            if window is not None and int(window.remaining_main_steps) == 0
            else None
        )
        try:
            env, x_pred = self._predict_state(
                u_try, arm_state, ws, enable_collision=first_enable
            )
        except Exception as exc:  # noqa: BLE001 - 预测异常必须拒绝
            self._prediction_error = (
                f"isolated prediction failed: {type(exc).__name__}: {exc}"
            )
            return False, self._prediction_error
        try:
            if (
                self._contact_checker is not None
                and self._contact_checker.has_contact_at_q(
                    np.asarray(x_pred[: self._nq], dtype=np.float64)
                )
            ):
                return False, "forbidden contact predicted"
            query_env = self._safety_query_env(ws, env)
            check_env: object | None = (
                query_env if hasattr(query_env, "data") else None
            )
            facts = ws.facts if ws is not None else self._prediction_facts()
            ok, reason = strict_braking_check(
                arm_state,
                x_pred,
                u_try,
                self._limits,
                self._dt,
                k_hit_remaining=self._candidate_k_hit(facts),
                env=check_env,  # type: ignore[arg-type]
                actuator_mode=int(getattr(env, "actuator_mode", 0)),
            )
            if not ok:
                return False, reason
            if self._enable_x_wall:
                wall_reason = self._x_wall_reason(query_env, x_pred)
                if wall_reason is not None:
                    return False, wall_reason
            if window is not None:
                recovery_reason = self._finite_recovery_reason(
                    u_try, arm_state, window, ws
                )
                if recovery_reason is not None:
                    return False, recovery_reason
        except Exception as exc:  # noqa: BLE001 - 安全查询异常必须 fail-closed
            self._prediction_error = (
                f"candidate safety evaluation failed: "
                f"{type(exc).__name__}: {exc}"
            )
            return False, self._prediction_error
        return True, ""

    def _finite_recovery_reason(
        self,
        u_first: NDArray[np.floating],
        arm_state: NDArray[np.floating],
        window: RecoveryWindow,
        ws: _PredictionWorkspace | None = None,
    ) -> str | None:
        """从原始隔离快照连续回放完整剩余预算（R1-S04）。

        候选当前步 + 剩余主段既有制动律 + 尾段注入控制；逐步执行层同一
        硬条件（strict/TCP、禁止对、X 墙），主段按执行层事实逐步决定碰撞
        门控并演化命中/反弹，尾步与真实 post_hit 直步一致保持碰撞启用。
        live 环境、观察器、时钟不被写。
        """
        if self._recovery_tail_control is None:
            return None
        main_steps = int(window.remaining_main_steps)
        tail_steps = int(window.remaining_post_hit_steps)
        ctrl_range = np.asarray(
            ws.env.control_range if ws is not None else self._control_range(),
            dtype=np.float64,
        )
        ctrl_lo = ctrl_range[:, 0]
        ctrl_hi = ctrl_range[:, 1]
        current = np.asarray(arm_state, dtype=np.float64).copy()
        facts = ws.facts if ws is not None else self._prediction_facts()
        if ws is None:
            return self._finite_recovery_fake(
                u_first, current, window, ctrl_lo, ctrl_hi, facts
            )
        ws.reset()
        env = ws.env
        query_env = ws.query_env
        actuator_mode = int(getattr(env, "actuator_mode", 0))
        try:
            # R3-E03：与执行层连续 step 语义一致——直接以 filter 入口的
            # live 完整状态为起点连续积分，不做 set_arm_state/mj_forward。
            for index in range(main_steps + tail_steps):
                u_try: NDArray[np.float64]
                if index == 0:
                    u_try = np.asarray(u_first, dtype=np.float64)
                elif index < main_steps:
                    u_try = np.asarray(
                        self._braking_control_for(ws, current), dtype=np.float64
                    )
                else:
                    if self._tail_control_accepts_env:
                        u_try = np.asarray(
                            self._recovery_tail_control(current, env=env),  # type: ignore[call-arg]
                            dtype=np.float64,
                        )
                    else:
                        u_try = np.asarray(
                            self._recovery_tail_control(current),  # type: ignore[misc]
                            dtype=np.float64,
                        )
                u_try = np.clip(u_try, ctrl_lo, ctrl_hi)
                if index < main_steps:
                    # 主段与 ``_predict_state`` 共用同一窄物理步原语
                    # （门控→step→刷新→命中反弹顺序完全一致）。
                    ball_pre = (
                        np.asarray(ws.entry_ball_velocity, dtype=np.float64).copy()
                        if index == 0
                        else ws.ball_velocity()
                    )
                    x_next = np.asarray(
                        self._advance_main_step(
                            ws, u_try, index=index, ball_pre=ball_pre
                        ),
                        dtype=np.float64,
                    )
                else:
                    x_next = np.asarray(
                        self._advance_tail_step(ws, u_try), dtype=np.float64
                    )
                ok, reason = strict_braking_check(
                    current,
                    x_next,
                    u_try,
                    self._limits,
                    self._dt,
                    k_hit_remaining=self._continuation_k_hit(facts, index),
                    env=query_env,  # type: ignore[arg-type]
                    actuator_mode=actuator_mode,
                )
                if not ok:
                    return (
                        "recovery continuation rejected at step "
                        f"{window.physical_step + index}: {reason}"
                    )
                if self._contact_checker is not None and (
                    self._contact_checker.has_contact_at_q(
                        np.asarray(x_next[: self._nq], dtype=np.float64)
                    )
                ):
                    return (
                        "recovery continuation rejected at step "
                        f"{window.physical_step + index}: forbidden contact predicted"
                    )
                wall_reason = self._x_wall_reason(query_env, x_next)
                if wall_reason is not None:
                    return (
                        "recovery continuation rejected at step "
                        f"{window.physical_step + index}: {wall_reason}"
                    )
                current = x_next
            return None
        except Exception as exc:  # noqa: BLE001 - 任何异常必须 fail-closed
            return (
                "recovery continuation failed at step "
                f"{window.physical_step}: {type(exc).__name__}: {exc}"
            )

    def _finite_recovery_fake(
        self,
        u_first: NDArray[np.floating],
        arm_state: NDArray[np.floating],
        window: RecoveryWindow,
        ctrl_lo: NDArray[np.floating],
        ctrl_hi: NDArray[np.floating],
        facts: ExecutionPhysicsFacts,
    ) -> str | None:
        """无真实 MjModel 的测试假环境回放（不写 live；能力边界同旧测试）。"""
        main_steps = int(window.remaining_main_steps)
        tail_steps = int(window.remaining_post_hit_steps)
        work: Any
        try:
            work = copy.deepcopy(self._env)
        except Exception as exc:  # noqa: BLE001 - 隔离失败必须 fail-closed
            return (
                "recovery continuation isolation failed: "
                f"{type(exc).__name__}: {exc}"
            )
        current = np.asarray(arm_state, dtype=np.float64).copy()
        for index in range(main_steps + tail_steps):
            u_try: NDArray[np.float64]
            if index == 0:
                u_try = np.asarray(u_first, dtype=np.float64)
            elif index < main_steps:
                u_try = np.asarray(self._braking_control(current), dtype=np.float64)
            else:
                u_try = np.asarray(
                    self._recovery_tail_control(current), dtype=np.float64  # type: ignore[misc]
                )
            u_try = np.clip(u_try, ctrl_lo, ctrl_hi)
            x_next = np.asarray(
                work.step_from_state(current, u_try), dtype=np.float64  # type: ignore[attr-defined]
            )
            check_env = work if hasattr(work, "data") else None
            ok, reason = strict_braking_check(
                current,
                x_next,
                u_try,
                self._limits,
                self._dt,
                k_hit_remaining=self._continuation_k_hit(facts, index),
                env=check_env,  # type: ignore[arg-type]
                actuator_mode=int(getattr(work, "actuator_mode", 0)),
            )
            if not ok:
                return (
                    "recovery continuation rejected at step "
                    f"{window.physical_step + index}: {reason}"
                )
            if self._contact_checker is not None and (
                self._contact_checker.has_contact_at_q(x_next[: self._nq])
            ):
                return (
                    "recovery continuation rejected at step "
                    f"{window.physical_step + index}: forbidden contact predicted"
                )
            current = x_next
        return None

    def _x_wall_reason(
        self, env: Any, x: NDArray[np.floating]
    ) -> str | None:
        """检查给定臂状态是否满足 X 平面墙（未启用/无 body 时返回 None）。"""
        if not self._enable_x_wall or not self._x_wall_body_ids:
            return None
        env.set_arm_state(x)  # type: ignore[attr-defined]
        env.update_kinematics()  # type: ignore[attr-defined]
        return x_wall_violation_reason(
            env, tuple(self._x_wall_body_ids), self._x_wall_limit
        )

    def gravity_control_for(
        self, env: Any, arm_state: NDArray[np.floating]
    ) -> NDArray[np.floating] | None:
        """公共窄查询：当前 filter 绑定的控制空间重力补偿（未绑定/位置模式 None）。

        R5-02：尾段 ``post_hit_hold_control`` 等同一执行链路可复用该策略，
        避免各自硬编码 ``qfrc_bias`` 当 ctrl；未显式绑定的历史调用返回 None。
        """
        return self._gravity_for_env(env, arm_state)

    def _gravity_for_env(
        self,
        env: Any,
        arm_state: NDArray[np.floating],
        scratch: Any | None = None,
    ) -> NDArray[np.floating] | None:
        """为力矩模式计算控制空间 ``g_ctrl(q)``；未绑定/位置模式返回 None。

        R5-02：默认不启用重力补偿（保持历史 API 语义）；V12 装配通过
        ``gravity_control`` 显式注入 actuator 映射策略。策略失败必须抛出，
        由 filter 的 fail-closed 包装层拒绝，不得静默当零补偿继续。
        """
        if self._is_position_mode or self._gravity_control is None:
            return None
        return self._gravity_control(env, arm_state)

    def _braking_control(
        self, arm_state: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """紧急制动控制：位置模式 hold；力矩模式走唯一制动律。

        真实模型环境走原连续律的隐式 Euler 离散（稳定性范围见
        :func:`braking_control`；同阻尼系数、同模型/同 dt；dt→0 回到原律，
        且不显式抵消科氏项）；未绑定真实模型的轻量替身保留历史显式律
        ``-20*qdot + g(q)``。两种路径都来自 :func:`braking_control` 这一处
        控制律定义。

        V12 装配注入 ``gravity_control`` 策略时，真实模型分支必须先
        调用该策略取得当前 ``(env, state)`` 的控制空间重力补偿，再交给唯一
        制动律（同时进入隐式速度解与输出力矩）；策略异常沿既有 fail-closed
        路径传播，不回退模型默认重力。
        """
        model = getattr(self._env, "model", None)
        real_model = model is not None and hasattr(model, "nq")
        # 仅 V12 装配显式绑定重力前馈（gravity_control）时才启用模型级离散
        # 一致实现；历史直接构造的 filter（未绑定）保持纯阻尼 -20*qdot 的
        # 旧语义，不因本修复隐式加入重力补偿。
        if self._gravity_control is not None and real_model:
            if self._gravity_scratch is None:
                self._gravity_scratch = mujoco.MjData(model)  # type: ignore[attr-defined]
            gravity = self._gravity_for_env(
                self._env, arm_state, self._gravity_scratch
            )
            return braking_control(
                arm_state,
                is_position_mode=self._is_position_mode,
                nq=self._nq,
                gravity=gravity,
                env=self._env,
                scratch=self._gravity_scratch,
            )
        gravity = self._gravity_for_env(
            self._env, arm_state, self._gravity_scratch
        )
        return braking_control(
            arm_state,
            is_position_mode=self._is_position_mode,
            nq=self._nq,
            gravity=gravity,
        )

    def _braking_control_for(
        self, ws: _PredictionWorkspace, arm_state: NDArray[np.floating]
    ) -> NDArray[np.floating]:
        """预测工作区内的制动控制（真实克隆走隐式 Euler 离散，稳定性范围见
        :func:`braking_control`；R4-03/B1R2）。

        真实克隆同样先调用注入的 ``gravity_control`` 策略（使用
        ``ws.env``/当前预测状态与 workspace 独占 scratch），再把控制空间重力
        补偿交给唯一制动律；不得把策略当布尔开关绕过。
        """
        model = getattr(ws.env, "model", None)
        real_model = model is not None and hasattr(model, "nq")
        gravity = self._gravity_for_env(ws.env, arm_state, ws.gravity_scratch)
        if self._gravity_control is not None and real_model:
            return braking_control(
                arm_state,
                is_position_mode=self._is_position_mode,
                nq=self._nq,
                gravity=gravity,
                env=ws.env,
                scratch=ws.gravity_scratch,
            )
        return braking_control(
            arm_state,
            is_position_mode=self._is_position_mode,
            nq=self._nq,
            gravity=gravity,
        )

    def filter(
        self, u_cmd: NDArray[np.floating], arm_state: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], bool]:
        """安全滤波入口（R2-P01 异常 fail-closed 收口）。

        任何预测/工作区/接触事实/窗口事实取得异常都在本层转换成
        fail-closed：记录 ``last_stop_reason`` 与 ``emergency_stop_count``，
        返回制动控制且 ``is_safe=False``，绝不执行未经预测验证的候选。
        只放行 ``KeyboardInterrupt``/``SystemExit``（协作取消不在此层吞）。
        """
        try:
            return self._filter_impl(u_cmd, arm_state)
        except (KeyboardInterrupt, SystemExit):
            raise
        except Exception as exc:  # noqa: BLE001 - 预测事实异常必须 fail-closed
            self._workspace_error = (
                f"prediction failed: {type(exc).__name__}: {exc}"
            )
            self.last_stop_reason = self._workspace_error
            self.emergency_stop_count += 1
            logger.error(
                "[EMERGENCY_STOP] 预测事实异常（%s），拒绝执行且不补步",
                self._workspace_error,
            )
            try:
                return self._braking_control(arm_state), False
            except Exception:  # noqa: BLE001 - 连制动控制也不可用时保守零控制
                return np.zeros(int(self._nu), dtype=np.float64), False

    def _filter_impl(
        self, u_cmd: NDArray[np.floating], arm_state: NDArray[np.floating]
    ) -> tuple[NDArray[np.floating], bool]:
        """安全滤波 → (safe_u, is_safe)。

        R1-S04：所有预测均在隔离工作区完成，filter 不写 live 环境/模型/
        观察器；隔离失败（真实模型）即 fail-closed，不回退 live。其余语义
        保持 V11：层 0 初态禁止对 → 层 1 X 墙 beta → 层 2 候选逐步验证 →
        I2 已验证制动候选 → 紧急制动能力边界。
        """
        self.last_stop_reason = None
        window = self._recovery_window
        self._recovery_window = None
        invalid_window = self._invalid_recovery_window_reason
        self._invalid_recovery_window_reason = None
        previous_last_consumed = self._last_consumed_physical_step
        if window is not None:
            self._last_consumed_physical_step = int(window.physical_step)
        q = np.asarray(arm_state[: self._nq], dtype=np.float64)
        ctrl_range = self._control_range()
        ctrl_lo = ctrl_range[:, 0]
        ctrl_hi = ctrl_range[:, 1]

        ws = self._ensure_workspace()
        if window is not None:
            facts_for_window = (
                ws.facts if ws is not None else self._facts_snapshot
            )
            if facts_for_window is None:
                # 假环境（无真实 MjModel）没有隔离工作区；若上层绑定了
                # 执行物理视图（真实边界或测试视图），仍须用同一事实源
                # 校验窗口步，不能退化成“视为无步号”而放过不一致窗口。
                try:
                    facts_for_window = self._prediction_facts()
                except Exception:  # noqa: BLE001 - 事实取得失败即走 fail-closed
                    facts_for_window = None
                if facts_for_window is None:
                    facts_for_window = ExecutionPhysicsFacts(
                        k_hit=int(self.k_hit_remaining),
                        step=-1,
                        ball_was_hit=False,
                        always_collision=False,
                        ball_geom_id=None,
                        racket_geom_ids=None,
                    )
            expected_epoch = self._window_epoch
            if expected_epoch is None or int(expected_epoch) != int(
                self._recovery_epoch
            ):
                invalid_window = (
                    "recovery window epoch mismatch: window set in epoch "
                    f"{expected_epoch}, current epoch {self._recovery_epoch}"
                )
                window = None
            elif int(window.remaining_main_steps) == 0 and int(
                facts_for_window.step
            ) < 0:
                # 无真实执行边界（假环境）时，尾段窗口按已消费步连续递增；
                # 绑定真实边界视图时走下方 equality 校验。
                # 不随尾段增长；窗口步必须从尾段入口真实步连续递增。
                last_consumed = previous_last_consumed
                if last_consumed is not None:
                    expected_step = int(last_consumed) + 1
                    if int(window.physical_step) != expected_step:
                        invalid_window = (
                            "recovery window physical_step mismatch: window "
                            f"{int(window.physical_step)} != expected tail "
                            f"step {expected_step}"
                        )
                        window = None
            elif int(facts_for_window.step) >= 0 and int(
                window.physical_step
            ) != int(facts_for_window.step):
                invalid_window = (
                    "recovery window physical_step mismatch: window "
                    f"{int(window.physical_step)} != execution step "
                    f"{int(facts_for_window.step)}"
                )
                window = None
        if window is None and invalid_window is not None:
            self.emergency_stop_count += 1
            self.last_stop_reason = invalid_window
            logger.error(
                "[EMERGENCY_STOP] 有限恢复窗口事实不一致（%s），拒绝执行",
                invalid_window,
            )
            return self._braking_control(arm_state), False
        if ws is None and isinstance(getattr(self._env, "model", None), mujoco.MjModel):
            self.emergency_stop_count += 1
            self.last_stop_reason = (
                self._workspace_error or "prediction isolation failed"
            )
            logger.error(
                "[EMERGENCY_STOP] 隔离预测不可用（%s），拒绝执行",
                self.last_stop_reason,
            )
            return self._braking_control(arm_state), False

        # ---- 层 0: [注入] 初态禁止对接触检查（只读 q，不写 live）----
        if (
            self._contact_checker is not None
            and self._contact_checker.has_contact_at_q(q)
        ):
            self.emergency_stop_count += 1
            self.last_stop_reason = "forbidden_contact"
            logger.warning(
                "[FORBIDDEN_CONTACT] 初态已存在禁止对接触 → 不安全，"
                "停止回合（任何候选控制都无法验证安全）"
            )
            return self._braking_control(arm_state), False

        # ---- R1-P05: 过期/重复步号窗口 → fail-closed ----
        if invalid_window is not None:
            self.emergency_stop_count += 1
            self.last_stop_reason = invalid_window
            logger.error(
                "[EMERGENCY_STOP] 有限恢复窗口过期/重复（%s），拒绝执行",
                invalid_window,
            )
            return self._braking_control(arm_state), False

        # ---- I3: 启用有限恢复能力但本步无窗口 → fail-closed ----
        if window is None and self._require_recovery_window:
            self.emergency_stop_count += 1
            self.last_stop_reason = "recovery window missing"
            logger.error(
                "[EMERGENCY_STOP] 本步缺少有限恢复窗口（physical_step/"
                "remaining 预算）；启用能力的生产路径不得降级为未验证的一步检查"
            )
            return self._braking_control(arm_state), False

        # ---- 层 1: X 平面墙预判 ----
        u_xsafe = np.clip(
            apply_control_beta(u_cmd, q, 1.0, self._is_position_mode),
            ctrl_lo,
            ctrl_hi,
        )
        if self._enable_x_wall:
            for beta_x in self._beta_list_x:
                u_try = np.clip(
                    apply_control_beta(u_cmd, q, beta_x, self._is_position_mode),
                    ctrl_lo,
                    ctrl_hi,
                )
                if self._x_wall_only(u_try, arm_state, ws, window):
                    u_xsafe = u_try
                    break

        # ---- 层 2: 候选逐一经隔离预测 + 恢复验证 ----
        ok, reason = self._evaluate_candidate(
            u_xsafe, arm_state, ws, window
        )
        if ok:
            return u_xsafe, True

        for beta_s in self._beta_list_safety:
            u_try = np.clip(
                apply_control_beta(u_xsafe, q, beta_s, self._is_position_mode),
                ctrl_lo,
                ctrl_hi,
            )
            ok_s, candidate_reason = self._evaluate_candidate(
                u_try, arm_state, ws, window
            )
            if ok_s:
                logger.info("[SAFETY_FILTER] beta=%.1f: %s", beta_s, reason)
                return u_try, True
            reason = candidate_reason

        # ---- I2: 普通候选全失败 → 尝试已验证的制动候选 ----
        u_brake = np.clip(self._braking_control(arm_state), ctrl_lo, ctrl_hi)
        brake_ok, brake_reason = self._evaluate_candidate(
            u_brake, arm_state, ws, window
        )
        if brake_ok:
            self.verified_braking_count += 1
            self.last_stop_reason = None
            logger.info(
                "[SAFETY_FILTER] 普通候选全失败，制动候选经一步+完整有限恢复验证通过"
            )
            return u_brake, True

        # ---- 全部失败（含制动候选）→ 紧急制动 ----
        self.emergency_stop_count += 1
        self.last_stop_reason = brake_reason or reason
        capability = (
            self._recovery_tail_control is not None
            or self._contact_checker is not None
        )
        logger.warning(
            "[EMERGENCY_STOP] 安全滤波全 beta 失败: %s, %s",
            self.last_stop_reason,
            "安全保持/阻尼制动（启用恢复能力：制动亦未通过完整验证 → 不安全）"
            if capability
            else "safe_hold 阻尼制动",
        )
        if capability:
            return self._braking_control(arm_state), False
        return self._braking_control(arm_state), True
