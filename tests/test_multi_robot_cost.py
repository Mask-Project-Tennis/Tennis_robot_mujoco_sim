"""多维机器人成本/Tube 导数契约测试（阶段 3 · Task 3.6）。

核心断言组（brief + 施工计划 Task 3.6 + T3 目标重构合同）：
1. ``test_terminal_*``：n=6（合成链）/ n=7（真实 R1D 双侧）终端位置/速度/
   法向成本的方向导数与中心有限差分对照（T3 新口径 rtol=2e-3/atol=2e-5）；
   速度残差对 q 的依赖不可丢弃：完整速度雅可比 J_v=[J_vq, J_p] 进入一阶
   导数与 q-qdot 交叉块；第七 q/qdot 变化不能被忽略（lx[6]/lx[13] 非零且
   与 FD 一致）。二阶为显式标记的 Gauss-Newton 近似，只验对称/维数/约定。
2. ``test_running_*``：生产四运行项（ControlEffort/JointVelocity/TcpSoft/
   QdotLimit）的 lx (2n,)/lu (n,)/lxx (2n,2n)/luu (n,n)/l_ux (n,2n) 形状
   与数值；TcpSoft hinge 激活区使用完整速度雅可比（q 块非零，含 FD 与
   GN Hessian 公式对照）；精确二次项的二阶导数精确对照。
3. ``test_factory_*``：现行 ``DefaultObjectiveFactory`` 唯一装配路径
   （prepare→ObjectiveInputs→context→build_objective）的维度全部取自
   env/context（不依赖 cost term 默认 6）；RM65 缺省数值路径（终端调度
   全 1，不放大）不变。
4. ``test_tube_*`` / ``test_softmin_*``：Tube 走廊 hinge（远离转折处）
   与 softmin 终端聚合的一阶导数 FD 对照（全 Q_v，含 q 块与交叉块）；
   softmin 只替换击球终端，额外终端项在 none/tube_only/softmin_only/full
   四种消融模式下均保留（值/梯度已知的独立二次项对照）；softmin 值等于
   独立公式 -log(Σ w exp(-βc))/β；单候选退回普通终端；β/候选权重/
   候选点非法时快速失败；稳定 log-sum-exp。Gauss-Newton 二阶只验
   对称/维数/约定（softmin 为 weighted-GN，不含权重协方差项）。
5. ``test_fkcontext_*``：FKContext n 维缓冲、缓存语义（相同 x 跳过、新 x
   刷新），以及 T3 新增速度雅可比合同：qdot 块 == get_ee_jacp、q 块与
   独立中心差分（eps=1e-7/1e-6/2e-6 三档步长稳定）、默认/覆盖 epsilon、
   调用后环境状态恢复、异常注入时状态也恢复。

环境构造（3.3 交付 BoundRobotEnv）：
- n=7 真实 R1D 双侧裸模型（load_robot_model + RobotModelBundle）；
- n=6 自包含合成铰链链（本文件私有 XML，经 load_mujoco_model +
  bind_robot_model 组装，不走 RM65Env）。
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from src.ilqt.cost import CompositeCost, FKContext
from src.ilqt.cost_terms import (
    ControlEffortTerm,
    QdotLimitTerm,
    SmoothnessTerm,
    TcpSoftTerm,
    TerminalHitTerm,
)
from src.ilqt.objectives import PlanningObjective
from src.ilqt.objectives.factory import (
    DefaultObjectiveFactory,
    ObjectiveBuildContext,
    default_objective_spec,
    env_joint_names,
    objective_settings_from_config,
)
from src.ilqt.tube_cost import TubeHittingCostWrapper
from src.ilqt.tube_types import HittingTube, TubeConfig
from src.robot.model_binding import bind_robot_model
from src.robot.model_factory import RobotModelBundle, load_robot_model
from src.robot.robot_profile import RobotProfile, load_robot_profile
from src.robot.runtime_parameters import (
    RobotRuntimeParameters,
    load_runtime_parameters,
)
from src.sim.bound_robot_env import BoundRobotEnv
from src.utils.mujoco_loader import load_mujoco_model

# 仓库根目录（tests/ 的父目录）
REPO_ROOT = Path(__file__).resolve().parent.parent
# 固定随机种子（失败可复现）
_RNG_SEED = 202611163
# FD 方向导数默认步长（rad；中心差分）
_FD_EPS = 1e-6


# ---------- 用例载体 ----------


@dataclass
class CostCase:
    """单个测试用例的环境与姿态元数据。

    Attributes:
        name: 用例名（synthetic6 / r1d_left / r1d_right）。
        env: BoundRobotEnv 实例（n=6 或 7）。
        x: 测试姿态状态 [q, qdot]（雅可比非退化的固定姿态）。
    """

    name: str
    env: BoundRobotEnv
    x: np.ndarray

    @property
    def n(self) -> int:
        """主动关节自由度数。"""
        return self.env.NQ


# ---------- n=7 真实 R1D 用例（双侧裸模型） ----------


@lru_cache(maxsize=4)
def _r1d_profile(side: str) -> RobotProfile:
    """加载并缓存该侧 RobotProfile。"""
    return load_robot_profile(REPO_ROOT / "configs" / "robots" / f"r1d_{side}.yaml")


@lru_cache(maxsize=4)
def _r1d_parameters(side: str) -> RobotRuntimeParameters:
    """加载该侧仿真 runtime 参数（含有限 torque_max）。"""
    return load_runtime_parameters(
        REPO_ROOT / "configs" / "robots" / f"r1d_sim_runtime_{side}.yaml",
        _r1d_profile(side),
    )


# n=7 测试姿态：肘部弯曲 + 腕部三轴偏转（init_q 基础上扰动），
# 保证 J_p 全列非零（实测 min 列和 ≈ 0.076）且法向量远离坐标轴。
_R1D_Q = np.array([0.15, 0.45, -0.25, -0.95, 0.3, 0.5, 0.4])
_R1D_QDOT = np.array([0.4, -0.3, 0.6, 0.2, -0.5, 0.3, 0.7])


@lru_cache(maxsize=2)
def _r1d_case(side: str) -> CostCase:
    """构建真实 R1D 单侧用例（n=7）。"""
    bundle = load_robot_model(_r1d_profile(side), _r1d_parameters(side))
    env = BoundRobotEnv(bundle)
    x = np.concatenate([_R1D_Q, _R1D_QDOT])
    return CostCase(name=f"r1d_{side}", env=env, x=x)


# ---------- n=6 合成铰链链用例（自包含，不经 RM65Env） ----------

# 合成临时目录（模块级共享；进程退出时清理）
_SYNTH_DIR = Path(tempfile.mkdtemp(prefix="multi_robot_cost_synth_"))
_SYNTH_TCP_SITE = "tcp_site"


def _build_synth6_xml() -> str:
    """生成 n=6 合成铰链链 XML（各关节轴交错，保证雅可比列满秩）。"""
    # 由内向外折叠：j6 最内层（带 TCP site），j1 最外层挂在世界
    axes = ["0 1 0", "1 0 0", "0 1 0", "0 0 1", "1 0 0", "0 1 0"]
    chain = f'        <site name="{_SYNTH_TCP_SITE}" pos="0 0 -0.05" size="0.005" />\n'
    for i in reversed(range(6)):
        pos = "0 0 0.6" if i == 0 else "0 0 -0.12"
        chain = (
            f'      <body name="link{i + 1}" pos="{pos}">\n'
            f'        <joint name="j{i + 1}" type="hinge" axis="{axes[i]}"'
            ' range="-3 3" />\n'
            f'        <geom name="geom{i + 1}" type="capsule"'
            ' fromto="0 0 0 0 0 -0.12" size="0.015" mass="0.5"'
            ' contype="0" conaffinity="0" />\n'
            + chain
            + "      </body>\n"
        )
    actuators = "\n".join(
        f'    <motor name="m{j}" joint="j{j}" gear="1" />' for j in range(1, 7)
    )
    return (
        '<mujoco model="synthetic_cost6">\n'
        '  <compiler angle="radian" />\n'
        '  <option timestep="0.005" gravity="0 0 -9.81"'
        ' integrator="implicitfast" />\n'
        "  <worldbody>\n"
        f"{chain}"
        "  </worldbody>\n"
        "  <actuator>\n"
        f"{actuators}\n"
        "  </actuator>\n"
        "</mujoco>\n"
    )


@lru_cache(maxsize=1)
def _synth6_case() -> CostCase:
    """构建并缓存 n=6 合成链用例。"""
    model_path = _SYNTH_DIR / "synthetic_cost6.xml"
    model_path.write_text(_build_synth6_xml(), encoding="utf-8")
    joints = tuple(f"j{i}" for i in range(1, 7))
    profile = RobotProfile(
        schema_version=1,
        robot_id="synthetic_cost6",
        model_path=model_path,
        active_joint_names=joints,
        actuator_names=tuple(f"m{i}" for i in range(1, 7)),
        held_joint_names=(),
        tcp_site_name=_SYNTH_TCP_SITE,
    )
    parameters = RobotRuntimeParameters(
        robot_id="synthetic_cost6",
        joint_names=joints,
        dt=0.005,
        init_q=np.zeros(6),
        held_q=np.zeros(0),  # 无保持关节 → 空数组（None 会被规范化成长度 1）
        kp=None,
        kd=None,
        q_lower=None,
        q_upper=None,
        qdot_max=None,
        qddot_max=None,
        torque_max=np.full(6, 20.0),
        max_tcp_speed=None,
        scene=None,
        provisional_fields=(),
        source="synthetic-test",
    )
    model = load_mujoco_model(model_path)
    bundle = RobotModelBundle(
        profile=profile,
        parameters=parameters,
        model=model,
        binding=bind_robot_model(profile, model),
    )
    env = BoundRobotEnv(bundle)
    q = np.array([0.2, -0.35, 0.5, -0.4, 0.3, 0.6])
    qdot = np.array([0.1, 0.4, -0.2, 0.5, -0.3, 0.2])
    return CostCase(name="synthetic6", env=env, x=np.concatenate([q, qdot]))


def _cleanup_synth_dir() -> None:
    """进程退出时清理合成模型临时目录。"""
    shutil.rmtree(_SYNTH_DIR, ignore_errors=True)


atexit.register(_cleanup_synth_dir)


def _case(name: str) -> CostCase:
    """按名取用例（合成 n=6 或真实 R1D n=7）。"""
    if name == "synthetic6":
        return _synth6_case()
    side = name.removeprefix("r1d_")
    return _r1d_case(side)


_ALL_CASES = ("synthetic6", "r1d_left", "r1d_right")


# ---------- 通用测试辅助 ----------


def _random_direction(dim: int, seed: int) -> np.ndarray:
    """生成固定种子的单位随机方向 (dim,)。"""
    rng = np.random.default_rng(seed)
    d = rng.standard_normal(dim)
    return d / np.linalg.norm(d)


def _fd_directional(
    fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    d: np.ndarray,
    eps: float = _FD_EPS,
) -> float:
    """中心有限差分方向导数 (f(x+εd) - f(x-εd)) / 2ε。"""
    return (fn(x + eps * d) - fn(x - eps * d)) / (2.0 * eps)


def _fd_gradient(
    fn: Callable[[np.ndarray], float], x: np.ndarray, eps: float = _FD_EPS
) -> np.ndarray:
    """中心有限差分全梯度（逐坐标）。"""
    grad = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = eps
        grad[i] = (fn(x + e) - fn(x - e)) / (2.0 * eps)
    return grad


def _assert_directional_close(analytic: float, fd: float, label: str) -> None:
    """按 brief 口径断言方向导数一致（rtol=1e-3，atol 按量级缩放 1e-5）。"""
    tol = 1e-3 * abs(fd) + 1e-5 * max(1.0, abs(fd))
    assert abs(analytic - fd) <= tol, (
        f"{label}: analytic={analytic:.6e} fd={fd:.6e} tol={tol:.3e}"
    )


def _assert_contract_directional_close(
    analytic: float, fd: float, label: str
) -> None:
    """T3 合同口径：归一化方向导数与独立中心差分对照（rtol=2e-3/atol=2e-5）。

    Args:
        analytic: 解析全梯度与单位方向的点积（归一化方向导数）。
        fd: 同一单位方向的独立中心差分值。
        label: 断言失败时的定位标签。
    """
    tol = 2e-3 * abs(fd) + 2e-5
    assert abs(analytic - fd) <= tol, (
        f"{label}: analytic={analytic:.6e} fd={fd:.6e} tol={tol:.3e}"
    )


def _fd_velocity_jacobian_q(
    env: BoundRobotEnv, x: np.ndarray, eps: float
) -> np.ndarray:
    """独立中心差分求 v_ee 对 q 的雅可比块 (3, NQ)（不依赖 FKContext）。

    固定 qdot，对每个关节角加/减 eps 后读 ``env.get_ee_vel()``；无论是否
    异常都经 try/finally 恢复调用前状态（规划线程独占环境约定）。

    Args:
        env: 环境实例（BoundRobotEnv 等 RobotEnv 实现）。
        x: 完整状态 [q, qdot]，形状 (NX,)。
        eps: 关节角中心差分步长（rad）。

    Returns:
        速度对关节角的雅可比块 (3, NQ)。
    """
    n = env.NQ
    jac = np.zeros((3, n))
    try:
        for j in range(n):
            x_plus = x.copy()
            x_plus[j] += eps
            env.set_arm_state(x_plus)
            v_plus = env.get_ee_vel().copy()
            x_minus = x.copy()
            x_minus[j] -= eps
            env.set_arm_state(x_minus)
            v_minus = env.get_ee_vel().copy()
            jac[:, j] = (v_plus - v_minus) / (2.0 * eps)
    finally:
        env.set_arm_state(x)
    return jac


def _fd_position_jacobian(env: BoundRobotEnv, x: np.ndarray, eps: float) -> np.ndarray:
    """独立中心差分求 p_ee 对 q 的雅可比块 (3, NQ)（不依赖 get_ee_jacp）。"""
    n = env.NQ
    jac = np.zeros((3, n))
    try:
        for j in range(n):
            x_plus = x.copy()
            x_plus[j] += eps
            env.set_arm_state(x_plus)
            p_plus = env.get_ee_pos().copy()
            x_minus = x.copy()
            x_minus[j] -= eps
            env.set_arm_state(x_minus)
            p_minus = env.get_ee_pos().copy()
            jac[:, j] = (p_plus - p_minus) / (2.0 * eps)
    finally:
        env.set_arm_state(x)
    return jac


def _terminal_composite(
    case: CostCase,
    q_p: bool = True,
    q_v: bool = True,
    q_n: float = 0.0,
) -> CompositeCost:
    """构建仅含 TerminalHitTerm 的组合代价（终端导数隔离测试）。

    T3 合同：速度残差 v_ee-v_hit 对 q 的依赖经完整速度雅可比
    J_v=[J_vq, J_p] 进入一阶导数与 q-qdot 交叉块（不再丢 q 块）。
    一阶导数精确，二阶 Hessian 为显式标记的 Gauss-Newton 近似
    （丢弃残差二阶导，不宣称精确 Hessian）。

    Args:
        case: 测试用例。
        q_p: 是否启用位置项（Q_p 对角 [500,400,300]）。
        q_v: 是否启用速度项（Q_v 对角 [50,40,30]）。
        q_n: 法向项权重（0=禁用）。
    """
    env = case.env
    env.set_arm_state(case.x)
    p_ee = env.get_ee_pos().copy()
    v_ee = env.get_ee_vel().copy()
    p_hit = p_ee + np.array([0.05, -0.03, 0.02])
    v_hit = v_ee + np.array([0.2, -0.4, 0.1])
    n_des = np.array([0.3, 0.5, 0.8])
    n_des = n_des / np.linalg.norm(n_des)
    term = TerminalHitTerm(
        p_hit=p_hit,
        v_hit=v_hit,
        Q_p=np.diag([500.0, 400.0, 300.0]) if q_p else np.zeros((3, 3)),
        Q_v=np.diag([50.0, 40.0, 30.0]) if q_v else np.zeros((3, 3)),
        Q_n=q_n,
        n_des=n_des if q_n > 0 else None,
        NX=env.NX,
        NQ=env.NQ,
    )
    return CompositeCost(
        env, running_terms=[], terminal_terms=[term], hit_term=term
    )


def _tcp_term(case: CostCase, threshold_ratio: float) -> TcpSoftTerm:
    """按“倍率×当前 TCP 速度”构造独立 TcpSoftTerm（不修改产品实例私有字段）。

    Args:
        case: 测试用例。
        threshold_ratio: 阈值相对当前 TCP 速度的倍率。
    """
    env = case.env
    n = case.n
    env.set_arm_state(case.x)
    speed = float(np.linalg.norm(env.get_ee_vel()))
    return TcpSoftTerm(
        Q_tcp_soft=300.0,
        tcp_threshold=threshold_ratio * speed,
        NQ=n,
        NX=2 * n,
    )


# ---------- 1. 终端位置/速度/法向方向导数（n=6/7） ----------
#
# T3 合同（TerminalHitTerm）：h=[p_ee-p_hit; v_ee-v_hit]，
# J_h=[[J_p,0],[J_vq,J_p]]，Q=diag(Q_p,Q_v)，一阶导数含完整 q 块：
# - 位置项 l = ½‖p_ee(q)-p_hit‖²_Qp：对 q 精确（FK 一阶 = J_p），
#   不依赖 qdot → qdot 块两侧均为零；
# - 速度项 l = ½‖J_p(q)·qdot - v_hit‖²_Qv：对 qdot 精确（线性），且
#   经 J_vq=∂v_ee/∂q 对 q 的一阶导数不能再丢（T3 修正），q 块非零；
# - 法向项 l = ½Q_n‖n(q)-n_des‖²：对 q 精确（dn = skew(-n)·J_r 解析）。
# 二阶 Hessian 为显式 Gauss-Newton 近似（交叉块 J_vqᵀQ_vJ_p），只验约定。


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_terminal_position_directional_derivative_fd(case_name: str) -> None:
    """终端位置成本（仅 Q_p）全梯度与 FD 逐坐标对照。"""
    case = _case(case_name)
    cost = _terminal_composite(case, q_p=True, q_v=False, q_n=0.0)
    lx, _ = cost.terminal_derivatives(case.x)
    grad_fd = _fd_gradient(lambda x_: cost.terminal_cost(x_), case.x)
    np.testing.assert_allclose(lx, grad_fd, rtol=1e-3, atol=1e-3)
    # 位置项不依赖 qdot → qdot 块恰为零
    np.testing.assert_allclose(lx[case.n :], 0.0, atol=1e-12)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_terminal_velocity_directional_derivative_fd(case_name: str) -> None:
    """终端速度成本（仅 Q_v）：全梯度 FD 对照，q 块非零（T3 新增耦合）。

    速度项 q 块 = J_vqᵀ Q_v dv（J_vq = ∂v_ee/∂q），不再是 GN 丢弃零块；
    q 块数值由与 FKContext 独立的中心差分雅可比交叉验证。
    """
    case = _case(case_name)
    n = case.n
    cost = _terminal_composite(case, q_p=False, q_v=True, q_n=0.0)
    lx, _ = cost.terminal_derivatives(case.x)
    grad_fd = _fd_gradient(lambda x_: cost.terminal_cost(x_), case.x)
    np.testing.assert_allclose(lx, grad_fd, rtol=2e-3, atol=2e-5)
    # q 块非零（速度残差对 q 的真实依赖不能被静默吞掉）
    assert np.linalg.norm(lx[:n]) > 1e-6, "终端速度项 q 块不应恒为零"
    # 全梯度归一化方向导数（固定 seed、单位方向）按合同口径对照
    dx = _random_direction(2 * n, _RNG_SEED + 101)
    fd = _fd_directional(lambda x_: cost.terminal_cost(x_), case.x, dx)
    _assert_contract_directional_close(
        float(lx @ dx), fd, f"{case_name} 终端速度全梯度"
    )
    # q 块 = J_vqᵀ Q_v dv（独立 FD 雅可比，不依赖 FKContext.velocity_jacobian）
    term = cost.terminal_terms[0]
    cost.fk.update(case.x)
    J_vq = _fd_velocity_jacobian_q(case.env, case.x, _FD_EPS)
    dv = cost.fk.v_ee - term.v_hit
    np.testing.assert_allclose(
        lx[:n], J_vq.T @ term.Q_v @ dv, rtol=2e-3, atol=2e-5
    )


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_terminal_normal_directional_derivative_fd(case_name: str) -> None:
    """终端法向成本（仅 Q_n）全梯度与 FD 逐坐标对照（非退化法向姿态）。"""
    case = _case(case_name)
    cost = _terminal_composite(case, q_p=False, q_v=False, q_n=250.0)
    lx, _ = cost.terminal_derivatives(case.x)
    grad_fd = _fd_gradient(lambda x_: cost.terminal_cost(x_), case.x)
    np.testing.assert_allclose(lx, grad_fd, rtol=1e-3, atol=1e-3)
    # 法向不依赖 qdot → qdot 块恰为零
    np.testing.assert_allclose(lx[case.n :], 0.0, atol=1e-12)


@pytest.mark.parametrize("side", ["left", "right"])
def test_terminal_seventh_joint_not_ignored(side: str) -> None:
    """第七 q/qdot 变化不能被忽略：lx[6]/lx[13] 非零且与 FD 逐项一致。

    位置项精确子空间为 q、速度项精确子空间为 qdot；T3 起速度项对 q 的
    耦合（J_vq）进入一阶导数，故速度部分 q 块（lx[6]）也非零。
    """
    case = _r1d_case(side)
    n = case.n
    assert n == 7

    cost_pos = _terminal_composite(case, q_p=True, q_v=False, q_n=0.0)
    lx_pos, _ = cost_pos.terminal_derivatives(case.x)
    assert abs(lx_pos[6]) > 1e-6, "第七关节 q 的终端位置梯度不能恒为零"
    grad_fd = _fd_gradient(lambda x_: cost_pos.terminal_cost(x_), case.x)
    np.testing.assert_allclose(lx_pos, grad_fd, rtol=1e-3, atol=1e-3)

    cost_vel = _terminal_composite(case, q_p=False, q_v=True, q_n=0.0)
    lx_vel, _ = cost_vel.terminal_derivatives(case.x)
    assert abs(lx_vel[n + 6]) > 1e-6, "第七关节 qdot 的终端速度梯度不能恒为零"
    # T3：速度部分 q 块也非零（第七关节 q 的耦合不可丢）
    assert abs(lx_vel[6]) > 1e-9, "第七关节 q 的终端速度梯度不能恒为零"
    grad_fd_v = _fd_gradient(lambda x_: cost_vel.terminal_cost(x_), case.x)
    np.testing.assert_allclose(lx_vel, grad_fd_v, rtol=2e-3, atol=2e-5)

    # 第七 q/qdot 扰动确实改变终端代价值（不能被静默吞掉）
    c0 = cost_vel.terminal_cost(case.x)
    x7 = case.x.copy()
    x7[6] += 1e-3
    x7[n + 6] += 1e-3
    assert cost_vel.terminal_cost(x7) != pytest.approx(c0, rel=1e-12)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_terminal_derivatives_shapes_and_convention(case_name: str) -> None:
    """终端导数形状 (2n,)/(2n,2n)；T3 完整速度雅可比的逐块约定对照。

    约定（TerminalHitTerm docstring，J_vq = ∂v_ee/∂q）：
    - lx[:n] = J_pᵀ Q_p dp + J_vqᵀ Q_v dv + Q_n·J_nᵀ·n_err；
    - lx[n:] = J_pᵀ Q_v dv；
    - lxx[:n,:n] = J_pᵀ Q_p J_p + J_vqᵀ Q_v J_vq + Q_n·J_nᵀ J_n；
    - lxx[:n,n:] = J_vqᵀ Q_v J_p（及其转置，保持对称）；
    - lxx[n:,n:] = J_pᵀ Q_v J_p。
    二阶为 Gauss-Newton 近似：只验对称/维数/约定，不伪称精确 Hessian
    （GN 丢弃残差二阶项）。
    """
    case = _case(case_name)
    n = case.n
    cost = _terminal_composite(case, q_p=True, q_v=True, q_n=250.0)
    assert cost.hit_term is cost.terminal_terms[0]
    lx, lxx = cost.terminal_derivatives(case.x)
    assert lx.shape == (2 * n,)
    assert lxx.shape == (2 * n, 2 * n)
    np.testing.assert_allclose(lxx, lxx.T, atol=1e-9)

    env = case.env
    env.set_arm_state(case.x)
    fk = cost.fk
    fk.update(case.x)
    J_p = env.get_ee_jacp()
    J_v = fk.velocity_jacobian()  # (3, NX) = [J_vq, J_p]
    J_vq = J_v[:, :n]
    term = cost.hit_term
    dp = fk.p_ee - term.p_hit
    dv = fk.v_ee - term.v_hit
    n_err = fk.n_rack - term.n_des
    J_n = fk.J_n
    Qv_dv = term.Q_v @ dv
    # 一阶约定（法向贡献仅在 q 块：J_n 前 NQ 列非零）
    np.testing.assert_allclose(
        lx[:n],
        J_p.T @ term.Q_p @ dp
        + J_vq.T @ Qv_dv
        + term.Q_n * (J_n.T @ n_err)[:n],
        rtol=1e-9,
        atol=1e-9,
    )
    np.testing.assert_allclose(lx[n:], J_p.T @ Qv_dv, rtol=1e-9, atol=1e-9)
    # 二阶约定（Gauss-Newton，只验约定不伪称精确 Hessian）
    np.testing.assert_allclose(
        lxx[:n, :n] - term.Q_n * (J_n.T @ J_n)[:n, :n],
        J_p.T @ term.Q_p @ J_p + J_vq.T @ term.Q_v @ J_vq,
        rtol=1e-9,
        atol=1e-9,
    )
    Jvq_Qv_Jp = J_vq.T @ term.Q_v @ J_p
    np.testing.assert_allclose(lxx[:n, n:], Jvq_Qv_Jp, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(lxx[n:, :n], Jvq_Qv_Jp.T, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        lxx[n:, n:], J_p.T @ term.Q_v @ J_p, rtol=1e-9, atol=1e-9
    )


# ---------- 2. 运行项导数（形状/数值/FD） ----------


def _production_composite(
    case: CostCase,
    *,
    q_tcp_soft: float = 0.0,
    q_qdot_limit: float = 0.0,
) -> CompositeCost:
    """按生产四项组装运行代价（软惩罚可开关以便隔离 FD）。"""
    env = case.env
    n = case.n
    running: list = [
        ControlEffortTerm(R=0.02, actuator_mode=0, NU=env.NU),
        SmoothnessTerm(
            Q_qdot=0.05,
            Q_qddot=0.01,
            Q_du=0.2,
            NQ=env.NQ,
            NX=env.NX,
            NU=env.NU,
            dt=env.dt,
        ),
    ]
    if q_tcp_soft > 0:
        running.append(
            TcpSoftTerm(
                Q_tcp_soft=q_tcp_soft,
                tcp_threshold=0.05,  # 远低于测试姿态 TCP 速度（远离 hinge 转折）
                NQ=env.NQ,
                NX=env.NX,
            )
        )
    if q_qdot_limit > 0:
        running.append(
            QdotLimitTerm(
                Q_qdot_limit=q_qdot_limit,
                qdot_limit_thresholds=np.full(n, 0.05),  # 全部超限（远离转折）
                NQ=env.NQ,
                NX=env.NX,
            )
        )
    return CompositeCost(env, running_terms=running, terminal_terms=[])


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_running_derivatives_shapes(case_name: str) -> None:
    """运行导数形状：lx (2n,)/lu (n,)/lxx (2n,2n)/luu (n,n)/l_ux (n,2n)。"""
    case = _case(case_name)
    n = case.n
    cost = _production_composite(case)
    u = np.full(n, 0.3)
    cost.set_u_prev(np.zeros(n))
    lx, lu, lxx, lux, luu = cost.running_derivatives(case.x, u, k=5)
    assert lx.shape == (2 * n,)
    assert lu.shape == (n,)
    assert lxx.shape == (2 * n, 2 * n)
    assert lux.shape == (n, 2 * n)
    assert luu.shape == (n, n)
    # 约定：当前无运行项贡献控制-状态交叉项 → l_ux 恒零
    np.testing.assert_allclose(lux, 0.0, atol=1e-12)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_running_gradient_fd_smooth_terms(case_name: str) -> None:
    """平滑运行项（软惩罚关闭）lx/lu 与 FD 对照（精确二次项，一阶导精确）。"""
    case = _case(case_name)
    n = case.n
    cost = _production_composite(case)
    u = np.linspace(0.1, 0.5, n)
    cost.set_u_prev(np.linspace(-0.2, 0.1, n))
    lx, lu, _, _, _ = cost.running_derivatives(case.x, u, k=5)
    dx = _random_direction(2 * n, _RNG_SEED + 3)
    du = _random_direction(n, _RNG_SEED + 4)
    fd_x = _fd_directional(
        lambda x_: cost.running_cost(x_, u, k=5), case.x, dx
    )
    fd_u = _fd_directional(
        lambda u_: cost.running_cost(case.x, u_, k=5), u, du
    )
    _assert_directional_close(float(lx @ dx), fd_x, f"{case_name} 运行 lx")
    _assert_directional_close(float(lu @ du), fd_u, f"{case_name} 运行 lu")


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_running_gradient_fd_hinge_terms_away_from_kink(case_name: str) -> None:
    """hinge 项在远离转折处全梯度与 FD 对照（T3：TcpSoft q 块非零）。

    TcpSoft 的 v_tcp = J_p(q)·qdot 对 q 的真实依赖经完整速度雅可比
    J_v=[J_vq, J_p] 进入一阶导数（T3 修正），全状态方向 FD 应一致；
    QdotLimit 纯 qdot 依赖。两项在阈值远侧（激活区远离转折点）。
    """
    case = _case(case_name)
    n = case.n
    cost = _production_composite(case, q_tcp_soft=300.0, q_qdot_limit=150.0)
    u = np.full(n, 0.2)
    lx, lu, _, _, _ = cost.running_derivatives(case.x, u, k=5)
    # 全状态方向（含 q；TcpSoft 的 q 块不再按约定丢弃）
    dx = _random_direction(2 * n, _RNG_SEED + 5)
    fd_x = _fd_directional(
        lambda x_: cost.running_cost(x_, u, k=5), case.x, dx
    )
    _assert_contract_directional_close(
        float(lx @ dx), fd_x, f"{case.name} hinge 全梯度 lx"
    )
    # TcpSoft 激活区 q 块非零（qdot 项对 q 的耦合经 J_vq 进入梯度）
    assert np.linalg.norm(lx[:n]) > 1e-6, "TcpSoft 激活区 q 块不应恒为零"
    # hinge 项不依赖控制：lu 与 FD 一致
    du = _random_direction(n, _RNG_SEED + 6)
    fd_u = _fd_directional(
        lambda u_: cost.running_cost(case.x, u_, k=5), u, du
    )
    _assert_directional_close(float(lu @ du), fd_u, f"{case.name} hinge lu")


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_tcp_soft_gradient_full_fd(case_name: str) -> None:
    """TcpSoft hinge 激活区：全梯度 FD + GN Hessian 公式 + 阈值两侧定义。

    合同（T3）：
    - 一阶：∂l/∂x = Q·excess·J_vᵀ·v̂（J_v=[J_vq, J_p] 完整速度雅可比）；
    - 二阶：Gauss-Newton 近似 Q·J_vᵀ(v̂v̂ᵀ)J_v（仅激活集，阈值面单侧定义）。
    直接构造独立 ``TcpSoftTerm``（Q=300、NQ/NX 显式、阈值分别为
    0.5/2/0.25 倍当前 TCP 速度），不在产品实例上改 ``_threshold``；
    两侧测试点距阈值留出步长（不做跨阈值 FD）。
    """
    case = _case(case_name)
    env = case.env
    n = case.n
    x = case.x
    u = np.full(n, 0.25)
    env.set_arm_state(x)
    v_ee = env.get_ee_vel().copy()
    speed = float(np.linalg.norm(v_ee))
    assert speed > 1e-6
    fk = FKContext(env)

    # 阈值 = 0.5×当前速度 → 激活且远离阈值面（值/梯度有限）
    tcp = _tcp_term(case, 0.5)
    fk.update(x)
    lx = tcp.running_derivatives(x, u, 5, fk).l_x
    assert lx is not None
    dx = _random_direction(2 * n, _RNG_SEED + 111)

    def _tcp_running_cost(x_: np.ndarray) -> float:
        """先刷新 FK 再计值（独立 term 不隐式更新 FK 缓存）。"""
        fk.update(x_)
        return tcp.running_cost(x_, u, 5, fk)

    fd = _fd_directional(_tcp_running_cost, x, dx)
    _assert_contract_directional_close(
        float(lx @ dx), fd, f"{case_name} TcpSoft 激活区全梯度"
    )
    # 激活区 q 块与 qdot 块均非零（T3：速度雅可比完整进入梯度）
    assert np.linalg.norm(lx[:n]) > 1e-6
    assert np.linalg.norm(lx[n:]) > 1e-6

    # 独立 FD 雅可比（J_p 来自 get_ee_jacp 语义、J_vq 来自独立中心差分）
    # 重算 GN 公式逐块对照（不使用 FKContext.velocity_jacobian）
    fk.update(x)  # FD 后 fk 缓存已失效，先恢复到参考点
    J_p = env.get_ee_jacp()
    J_vq = _fd_velocity_jacobian_q(env, x, _FD_EPS)
    J_v = np.column_stack([J_vq, J_p])
    d = tcp.running_derivatives(x, u, 5, fk)
    v_hat = v_ee / speed
    excess = speed - tcp._threshold  # type: ignore[attr-defined]
    expected_lx = tcp._Q * excess * (J_v.T @ v_hat)  # type: ignore[attr-defined]
    H = tcp._Q * np.outer(v_hat, v_hat)  # type: ignore[attr-defined]
    expected_lxx = J_v.T @ H @ J_v
    np.testing.assert_allclose(d.l_x, expected_lx, rtol=2e-3, atol=2e-5)
    np.testing.assert_allclose(d.l_xx, expected_lxx, rtol=2e-3, atol=1e-6)

    # 阈值两侧：远高于速度 → hinge 未激活，值/梯度恰为零
    tcp_off = _tcp_term(case, 2.0)
    fk.update(x)
    assert tcp_off.running_cost(x, u, 5, fk) == 0.0
    d_off = tcp_off.running_derivatives(x, u, 5, fk)
    np.testing.assert_allclose(d_off.l_x, 0.0, atol=0.0)
    np.testing.assert_allclose(d_off.l_xx, 0.0, atol=0.0)
    # 低阈值 → 激活，值/梯度有限且非零
    tcp_on = _tcp_term(case, 0.25)
    fk.update(x)
    c_on = tcp_on.running_cost(x, u, 5, fk)
    d_on = tcp_on.running_derivatives(x, u, 5, fk)
    assert np.isfinite(c_on) and c_on > 0.0
    assert np.all(np.isfinite(d_on.l_x)) and np.all(np.isfinite(d_on.l_xx))
    assert np.linalg.norm(d_on.l_x) > 0.0


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_running_hessian_exact_quadratic_terms(case_name: str) -> None:
    """精确二次项二阶导数逐块对照：ControlEffort l_uu=R·I、Smoothness
    l_xx[n:,n:]=（Q_qdot+Q_qddot/dt²)·I、l_uu=Q_du·I；交叉项为零。"""
    case = _case(case_name)
    n = case.n
    cost = _production_composite(case)
    u = np.full(n, 0.3)
    cost.set_u_prev(np.zeros(n))
    _, _, lxx, lux, luu = cost.running_derivatives(case.x, u, k=5)
    np.testing.assert_allclose(luu, 0.02 * np.eye(n) + 0.2 * np.eye(n), rtol=1e-12)
    scale = 0.05 + 0.01 / (case.env.dt**2)
    np.testing.assert_allclose(lxx[n:, n:], scale * np.eye(n), rtol=1e-12)
    np.testing.assert_allclose(lxx[:n, :n], 0.0, atol=1e-12)
    np.testing.assert_allclose(lux, 0.0, atol=1e-12)


# ---------- 3. 现行工厂维度与权重消费（唯一装配路径） ----------


def _factory_settings(
    *,
    q_control_difference: float = 0.0,
    tcp_qdot_terms: bool = False,
) -> dict:
    """构造现行目标工厂 settings：权重显式给出，终端调度全 1（不放大）。

    Args:
        q_control_difference: 各阶段控制差分权重（0=不增广）。
        tcp_qdot_terms: 是否启用 TCP 软惩罚与 qdot 限位两个运行项。
    """
    phases = {
        stage: {
            "Q_velocity": 20.001,
            "Q_control_difference": q_control_difference,
            "Q_acceleration": 0.0,
        }
        for stage in ("far", "mid", "near")
    }
    settings: dict = {
        "R": 0.03,
        "normal_weight": 123.0,
        "Q_p_base": 7.0,
        "Q_v_base": 3.0,
        "terminal_schedule": {
            "Q_p_scale_far": 1.0,
            "Q_v_scale_far": 1.0,
            "Q_p_scale_near": 1.0,
            "Q_v_scale_near": 1.0,
            "sigmoid_center": 0.10,
            "sigmoid_width": 0.03,
        },
        "phases": phases,
        "r_decay": {"use_r_decay": False, "ratio": 0.4},
    }
    if tcp_qdot_terms:
        settings["Q_tcp_soft"] = 300.0
        settings["tcp_soft_ratio"] = 0.8
        settings["Q_qdot_limit"] = 150.0
        settings["qdot_limit_ratio"] = 0.8
    return settings


def _build_factory_objective(
    case: CostCase,
    settings: dict,
    *,
    k_hit: int = 5,
    horizon: int = 3,
    limits: dict | None = None,
) -> PlanningObjective:
    """按现行唯一装配路径构建目标：prepare→ObjectiveInputs→build_objective。

    Args:
        case: 测试用例（env 与参考状态）。
        settings: 目标专属 settings（显式权重，终端调度全 1）。
        k_hit: 规划命中步（阶段选择）。
        horizon: 局部代价步数。
        limits: 投影后的 limits 映射（TCP/qdot 项启用时提供）。
    """
    env = case.env
    env.set_arm_state(case.x)
    p_hit = env.get_ee_pos().copy() + np.array([0.02, 0.01, -0.01])
    joint_names = env_joint_names(env)
    factory = DefaultObjectiveFactory()
    inputs = factory.prepare(
        default_objective_spec(),
        dt=env.dt,
        joint_names=joint_names,
        actuator_mode="torque",
        settings=settings,
        base_dir=REPO_ROOT,
    )
    context = ObjectiveBuildContext(
        request_step=0,
        dt=env.dt,
        horizon=horizon,
        horizon_full=horizon,
        nq=env.NQ,
        nx=env.NX,
        nu=env.NU,
        joint_names=joint_names,
        actuator_mode="torque",
        k_hit=k_hit,
        x_current=case.x,
        p_hit=p_hit,
        p_schedule=p_hit,
        v_hit=np.zeros(3),
        n_des=np.array([0.0, 0.0, 1.0]),
        tube=None,
        ablation_mode="none",
        limits={} if limits is None else limits,
    )
    return factory(inputs, context, env)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_factory_dims_come_from_env(case_name: str) -> None:
    """现行工厂显式传 NQ/NX/NU：运行/终端导数缓冲维数全部随 env（n=7 非 6）。

    显式激活速度/TCP/Qdot 三个运行项分支（避免零项漏掉维度分支），并把局部
    物理维度 (2n, ...) 与 Qdu 增广后的求解器维度 (NX+NU, ...) 分开断言。
    """
    case = _case(case_name)
    n = case.n
    env = case.env
    env.set_arm_state(case.x)
    limits = {"max_tcp_speed": 10.0, "qdot_max": np.full(n, 3.0)}
    objective = _build_factory_objective(
        case,
        _factory_settings(q_control_difference=0.1, tcp_qdot_terms=True),
        limits=limits,
    )
    local = objective.local_cost
    assert {type(t).__name__ for t in local.running_terms} >= {
        "JointVelocityTerm",
        "TcpSoftTerm",
        "QdotLimitTerm",
    }
    u = np.full(n, 0.1)
    lx, lu, lxx, lux, luu = local.running_derivatives(case.x, u, k=3)
    tlx, tlxx = local.terminal_derivatives(case.x)
    assert lx.shape == (2 * n,) and lu.shape == (n,)
    assert lxx.shape == (2 * n, 2 * n) and luu.shape == (n, n)
    assert lux.shape == (n, 2 * n)
    assert tlx.shape == (2 * n,) and tlxx.shape == (2 * n, 2 * n)
    assert env.NX == 2 * n and env.NU == n
    # 各运行项导数缓冲维数与 env 一致（异常时上方求和即广播报错，此为显式断言）
    for t in local.running_terms:
        d = t.running_derivatives(case.x, u, 3, local.fk)
        if d.l_x is not None:
            assert d.l_x.shape == (2 * n,)
        if d.l_u is not None:
            assert d.l_u.shape == (n,)
        if d.l_xx is not None:
            assert d.l_xx.shape == (2 * n, 2 * n)
    for t in local.terminal_terms:
        d_term = t.terminal_derivatives(case.x, local.fk)
        if d_term.l_x is not None:
            assert d_term.l_x.shape == (2 * n,)
        if d_term.l_xx is not None:
            assert d_term.l_xx.shape == (2 * n, 2 * n)
    # Qdu 增广后的求解器维度与局部物理维度分开（局部 NX vs NX+NU）
    n_steps = 3
    X = np.zeros((n_steps + 1, env.NX))
    U = np.zeros((n_steps, env.NU))
    As = np.tile(np.eye(env.NX), (n_steps, 1, 1))
    Bs = np.zeros((n_steps, env.NX, env.NU))
    assert objective.requirements(n_steps).needs_control_augmentation is True
    problem = objective.prepare(X, U, As, Bs)
    assert problem.Z.shape == (n_steps + 1, env.NX + env.NU)
    assert problem.physical_nx == env.NX
    assert problem.stage_derivatives[0][0].shape == (env.NX + env.NU,)


def test_factory_rm65_default_unchanged_without_cost_config() -> None:
    """缺省路径：adapter→prepare→build，终端调度显式全 1，基底数值不变。

    原容差（默认 rtol=1e-7/atol=0）与 ``Q_n`` 精确相等断言保留；
    synthetic6 不是 RM65 数值金标准，只测维度/消费语义。
    """
    from src.ilqt.mpc_controller import MPCConfig

    case = _synth6_case()
    env = case.env
    env.set_arm_state(case.x)
    config = MPCConfig(
        R=0.03,
        Q_qdot_base=0.02,
        Q_qddot_base=0.01,
        Q_du_base=0.1,
        Q_tcp_soft=0.0,
        Q_qdot_limit=0.0,
        normal_weight=123.0,
        Q_p_base=np.full(3, 7.0),
        Q_v_base=np.full(3, 3.0),
    )
    settings = objective_settings_from_config(config)
    settings["terminal_schedule"] = {
        "Q_p_scale_far": 1.0,
        "Q_v_scale_far": 1.0,
        "Q_p_scale_near": 1.0,
        "Q_v_scale_near": 1.0,
        "sigmoid_center": 0.10,
        "sigmoid_width": 0.03,
    }
    objective = _build_factory_objective(case, settings)
    term = objective.local_cost.hit_term
    assert term is not None
    np.testing.assert_allclose(term.Q_p, 7.0 * np.eye(3))
    np.testing.assert_allclose(term.Q_v, 3.0 * np.eye(3))
    assert term.Q_n == 123.0
    ctrl = objective.local_cost.running_terms[0]
    u = np.full(6, 0.5)
    d = ctrl.running_derivatives(case.x, u, 0, objective.local_cost.fk)
    np.testing.assert_allclose(d.l_u, 0.03 * u)
    np.testing.assert_allclose(d.l_uu, 0.03 * np.eye(6))


# 旧 ``test_factory_cost_config_overrides_weights`` / ``test_factory_cost_config_rejects_unknown_keys``
# / ``test_factory_requires_terminal_weights_either_way`` 的责任已合并到
# ``tests/test_objective_factory.py`` 的 settings 规范化与 adapter 用例：
# 覆盖权重（Qp=2000I、Qv=diag(9,8,7)、Qn=2e5、R=.5）走
# ``test_objective_settings_cost_config_r_normal_and_terminal_effective_values``；
# 未知键（terminal_position_weight / tube.Q_p_tub）与缺失 Q_p_base/Q_v_base
# 由 ``test_normalize_settings_rejects_unknown_missing_or_invalid`` 覆盖；
# adapter 的 None→eye(3) 回退合同由
# ``test_objective_settings_adapter_terminal_bases_fall_back_to_eye`` 保留。
# 旧入口特有的“cost_config 不许 Q_p_base”语义随旧签名退出。


def test_cost_term_dimension_params_are_keyword_only() -> None:
    """NQ/NX/NU 为 keyword-only 参数（RM65 默认值 6/12/6 不变）。

    防止调用方按位置把 7 传进 n_des 之后的槽位——维度必须显式命名传递。
    """
    p = np.zeros(3)
    with pytest.raises(TypeError):
        TerminalHitTerm(p, p, np.eye(3), np.eye(3), 0.0, None, 14, 7)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ControlEffortTerm(1.0, None, None, 0, 7)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SmoothnessTerm(1.0, 1.0, 1.0, 7, 14, 7, 0.005)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        TcpSoftTerm(1.0, 1.0, 7, 14)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        QdotLimitTerm(1.0, np.ones(7), 7, 14)  # type: ignore[call-arg]
    # 缺省构造仍为 RM65 维度
    assert TerminalHitTerm(p, p, np.eye(3), np.eye(3))._derivs.l_x.shape == (12,)  # type: ignore[attr-defined]
    assert ControlEffortTerm(R=1.0)._derivs.l_u.shape == (6,)  # type: ignore[attr-defined]


# ---------- 4. Tube 走廊与 softmin 导数（远离转折/退化处） ----------


def _tube_hit_term(case: CostCase, q_n: float = 250.0) -> TerminalHitTerm:
    """构造 Tube/softmin 测试共用的终端击球项（已知权重，全 Q_v）。

    T3 起 softmin/终端一阶导数包含完整速度雅可比，不再需要把 Q_v 清零
    来隔离 q 子空间（旧 ``q_v=False`` hack 已删除）。

    Args:
        case: 测试用例。
        q_n: 法向项权重。
    """
    env = case.env
    env.set_arm_state(case.x)
    return TerminalHitTerm(
        p_hit=env.get_ee_pos() + np.array([0.05, -0.03, 0.02]),
        v_hit=env.get_ee_vel() + np.array([0.2, -0.4, 0.1]),
        Q_p=np.diag([500.0, 400.0, 300.0]),
        Q_v=np.diag([50.0, 40.0, 30.0]),
        Q_n=q_n,
        n_des=np.array([0.3, 0.5, 0.8018]),
        NX=env.NX,
        NQ=env.NQ,
    )


def _tube_base_cost(case: CostCase, q_n: float = 250.0) -> CompositeCost:
    """构建运行项为空的 base_cost（隔离 Tube 走廊/softmin 的 FD）。

    Args:
        case: 测试用例。
        q_n: 法向项权重。
    """
    term = _tube_hit_term(case, q_n=q_n)
    return CompositeCost(
        case.env, running_terms=[], terminal_terms=[term], hit_term=term
    )


def _make_tube(case: CostCase, p_ball: np.ndarray, k: int = 12) -> HittingTube:
    """构造单候选 HittingTube（走廊轴向 = 加权球速度方向 d_ball）。"""
    env = case.env
    env.set_arm_state(case.x)
    return HittingTube(
        k_candidates=np.array([k]),
        p_racket_des=p_ball.reshape(1, 3),
        v_racket_des=np.array([[0.0, -2.0, 0.0]]),
        n_racket_des=np.array([[0.0, 0.4, 0.9165]]),
        p_ball=p_ball.reshape(1, 3),
        v_ball=np.array([[0.2, 2.0, 0.5]]),  # 加权平均方向 → d_ball
        weights=np.array([1.0]),
        best_k=k,
    )


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_tube_corridor_gradient_fd_outside(case_name: str) -> None:
    """走廊外（margin≫0，远离 hinge 转折）一阶导数与 FD 对照 rtol=1e-3。"""
    case = _case(case_name)
    env = case.env
    env.set_arm_state(case.x)
    p_ee = env.get_ee_pos().copy()
    # 参考点沿近似垂直于 d_ball 的方向偏移 0.35m → margin = 0.35-0.12 = 0.23
    perp = np.array([0.9, -0.09, -0.04])  # 与 d_ball≈[0.097,0.970,0.242] 近似垂直
    tube = _make_tube(case, p_ee + 0.35 * perp)
    wrapper = TubeHittingCostWrapper(
        env, _tube_base_cost(case), tube, horizon=40,
        config=TubeConfig(Q_p_tube=800.0, corridor_radius=0.12),
    )
    u = np.zeros(case.n)
    lx, _, _, _, _ = wrapper.running_derivatives(case.x, u, k=12)
    # margin 为正（远离转折）的前置校验
    assert wrapper._last_tube_margins[12] > 0.15  # type: ignore[attr-defined]
    dx = _random_direction(2 * case.n, _RNG_SEED + 7)
    fd = _fd_directional(
        lambda x_: wrapper.running_cost(x_, u, k=12), case.x, dx
    )
    _assert_directional_close(float(lx @ dx), fd, f"{case_name} 走廊方向导数")


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_tube_corridor_zero_inside_and_shape_convention(case_name: str) -> None:
    """走廊内（perp_dist < 半宽，远离转折）零代价零梯度；二阶仅对称/维数。"""
    case = _case(case_name)
    env = case.env
    env.set_arm_state(case.x)
    p_ee = env.get_ee_pos().copy()
    perp = np.array([0.9, -0.09, -0.04])
    tube = _make_tube(case, p_ee + 0.05 * perp)  # perp_dist≈0.05 < 0.12
    wrapper = TubeHittingCostWrapper(
        env, _tube_base_cost(case), tube, horizon=40,
        config=TubeConfig(Q_p_tube=800.0),
    )
    u = np.zeros(case.n)
    k_in = 12
    assert wrapper.running_cost(case.x, u, k=k_in) == pytest.approx(0.0, abs=1e-12)
    lx, _, lxx, _, _ = wrapper.running_derivatives(case.x, u, k=k_in)
    np.testing.assert_allclose(lx, 0.0, atol=1e-12)
    np.testing.assert_allclose(lxx, 0.0, atol=1e-12)
    # 窗口外步不叠加走廊项
    assert wrapper.running_cost(case.x, u, k=3) == pytest.approx(0.0, abs=1e-12)
    # 走廊外形状/对称（Gauss-Newton 约定，不伪称精确 Hessian）
    tube_out = _make_tube(case, p_ee + 0.35 * perp)
    wrapper_out = TubeHittingCostWrapper(
        env, _tube_base_cost(case), tube_out, horizon=40,
        config=TubeConfig(Q_p_tube=800.0),
    )
    lx2, _, lxx2, _, _ = wrapper_out.running_derivatives(case.x, u, k=k_in)
    assert lx2.shape == (2 * case.n,)
    assert lxx2.shape == (2 * case.n, 2 * case.n)
    np.testing.assert_allclose(lxx2, lxx2.T, atol=1e-9)
    # 走廊不惩罚沿轴向超前/滞后：qdot 块为零（位置 hinge 仅依赖 q）
    np.testing.assert_allclose(lx2[case.n :], 0.0, atol=1e-12)


@pytest.mark.parametrize("side", ["left", "right"])
def test_tube_seventh_joint_sensitivity(side: str) -> None:
    """走廊梯度第七关节分量非零且与 FD 一致（第七 q 变化不能被忽略）。"""
    case = _r1d_case(side)
    env = case.env
    env.set_arm_state(case.x)
    p_ee = env.get_ee_pos().copy()
    perp = np.array([0.9, -0.09, -0.04])
    tube = _make_tube(case, p_ee + 0.35 * perp)
    wrapper = TubeHittingCostWrapper(
        env, _tube_base_cost(case), tube, horizon=40,
        config=TubeConfig(Q_p_tube=800.0),
    )
    u = np.zeros(case.n)
    lx, _, _, _, _ = wrapper.running_derivatives(case.x, u, k=12)
    assert abs(lx[6]) > 1e-9, "走廊梯度第七关节分量不能恒为零"
    e7 = np.zeros(2 * case.n)
    e7[6] = 1.0
    fd = _fd_directional(
        lambda x_: wrapper.running_cost(x_, u, k=12), case.x, e7
    )
    _assert_directional_close(float(lx[6]), fd, "走廊第七关节 FD")


def _multi_candidate_tube(case: CostCase) -> HittingTube:
    """构造 M=3 候选 tube（softmin 用）。

    候选围绕该 case 实际 FK 状态生成（位置偏移 1-2.5cm、速度偏移小量、
    法向 = 实际 n_rack 加小扰动后单位化），保证 β=1 下 softmin 权重
    α 非退化（既非单点独占也非对称均匀），且法向候选互相分离非退化。
    """
    env = case.env
    env.set_arm_state(case.x)
    p_ee = env.get_ee_pos().copy()
    v_ee = env.get_ee_vel().copy()
    n_rack = env.get_ee_normal().copy()
    p_ball = p_ee + np.array(
        [[0.0, 0.0, 0.0], [0.02, 0.0, 0.01], [-0.01, 0.015, -0.008]]
    )
    v_des = v_ee + np.array(
        [[0.0, -0.05, 0.0], [0.02, -0.08, 0.01], [-0.01, -0.02, -0.005]]
    )
    n_raw = n_rack + np.array(
        [[0.0, 0.0, 0.0], [0.08, -0.05, 0.04], [-0.05, 0.06, -0.03]]
    )
    n_des = n_raw / np.linalg.norm(n_raw, axis=1, keepdims=True)
    v_ball = np.tile(np.array([0.2, 2.0, 0.5]), (3, 1))
    return HittingTube(
        k_candidates=np.array([11, 12, 13]),
        p_racket_des=p_ball,
        v_racket_des=v_des,
        n_racket_des=n_des,
        p_ball=p_ball,
        v_ball=v_ball,
        weights=np.array([0.3, 0.4, 0.3]),
        best_k=12,
    )


# softmin 测试统一锐度（候选密近 + β=1 → α 非退化非单点）
_SOFTMIN_BETA = 1.0


@lru_cache(maxsize=1)
def _tennis_objectives():
    """延迟导入 objectives.tennis 公开接口（task-9 新增，导入期不阻塞既有用例）。"""
    from src.ilqt.objectives import ABLATION_MODES, assemble_tennis_local_cost

    return ABLATION_MODES, assemble_tennis_local_cost


@dataclass
class _SimpleTerminalDerivatives:
    """测试用终端导数容器（CompositeCost 只读取 l_x/l_xx 字段）。"""

    l_x: np.ndarray
    l_xx: np.ndarray


class _QuadraticQTerm:
    """测试用额外终端项 l = ½·Q_j·‖q-q_ref‖²（已知值/梯度/二阶，不需要 FK）。

    用于验证消融装配在 softmin 替换候选化击球终端时，额外终端项仍在
    none/tube_only/softmin_only/full 四模式中原样保留。
    """

    needs_fk = False

    def __init__(self, q_ref: np.ndarray, Q_j: float, *, NX: int, NQ: int) -> None:
        """初始化关节二次终端项。

        Args:
            q_ref: 参考关节角 (NQ,)。
            Q_j: 二次权重。
            NX: 状态维度。
            NQ: 关节维度。
        """
        self.q_ref = q_ref.copy()
        self._Q_j = float(Q_j)
        self._NX = NX
        self._NQ = NQ

    def terminal_cost(self, x: np.ndarray, fk) -> float:
        """终端代价 ½Q_j‖q-q_ref‖²（不依赖 fk）。"""
        dq = x[: self._NQ] - self.q_ref
        return 0.5 * self._Q_j * float(dq @ dq)

    def terminal_derivatives(
        self, x: np.ndarray, fk
    ) -> _SimpleTerminalDerivatives:
        """终端导数：l_x[:NQ]=Q_j·dq、l_xx[:NQ,:NQ]=Q_j·I，其余为零。"""
        dq = x[: self._NQ] - self.q_ref
        l_x = np.zeros(self._NX)
        l_x[: self._NQ] = self._Q_j * dq
        l_xx = np.zeros((self._NX, self._NX))
        l_xx[: self._NQ, : self._NQ] = self._Q_j * np.eye(self._NQ)
        return _SimpleTerminalDerivatives(l_x=l_x, l_xx=l_xx)


def _normal_hit_reference_value(case: CostCase, hit_term: TerminalHitTerm) -> float:
    """独立重算普通（非 softmin）击球终端值。"""
    env = case.env
    env.set_arm_state(case.x)
    dp = env.get_ee_pos() - hit_term.p_hit
    dv = env.get_ee_vel() - hit_term.v_hit
    n_err = env.get_ee_normal() - hit_term.n_des
    return 0.5 * float(
        dp @ hit_term.Q_p @ dp
        + dv @ hit_term.Q_v @ dv
        + hit_term.Q_n * float(n_err @ n_err)
    )


def _softmin_reference_value(
    case: CostCase,
    tube: HittingTube,
    hit_term: TerminalHitTerm,
    beta: float,
) -> float:
    """独立公式重算 softmin 终端值 -log(Σ w_i exp(-βc_i))/β（稳定 logsumexp）。"""
    env = case.env
    env.set_arm_state(case.x)
    p_ee = env.get_ee_pos()
    v_ee = env.get_ee_vel()
    n_rack = env.get_ee_normal()
    costs = np.zeros(len(tube.weights))
    for i in range(len(costs)):
        dp = p_ee - tube.p_ball[i]
        dv = v_ee - tube.v_racket_des[i]
        ne = n_rack - tube.n_racket_des[i]
        costs[i] = 0.5 * float(
            dp @ hit_term.Q_p @ dp
            + dv @ hit_term.Q_v @ dv
            + hit_term.Q_n * float(ne @ ne)
        )
    logits = np.log(tube.weights) - beta * costs
    return -float(np.logaddexp.reduce(logits)) / beta


def _clone_tube(
    tube: HittingTube,
    *,
    weights: np.ndarray | None = None,
    p_ball: np.ndarray | None = None,
) -> HittingTube:
    """复制 tube 并可选替换候选权重/候选位置（非法配置校验用例）。"""
    return HittingTube(
        k_candidates=tube.k_candidates.copy(),
        p_racket_des=(
            p_ball.copy() if p_ball is not None else tube.p_racket_des.copy()
        ),
        v_racket_des=tube.v_racket_des.copy(),
        n_racket_des=tube.n_racket_des.copy(),
        p_ball=p_ball.copy() if p_ball is not None else tube.p_ball.copy(),
        v_ball=tube.v_ball.copy(),
        weights=weights.copy() if weights is not None else tube.weights.copy(),
        best_k=tube.best_k,
    )


def _corridor_tube(case: CostCase) -> HittingTube:
    """构造 M=3 tube：候选整体沿近垂直方向偏离 p_ee 0.35，激活走廊 hinge。

    候选彼此仍有 1-2.5cm 小偏移 → softmin α 非退化；走廊参考点
    （best_k 对应候选）与 p_ee 的垂直距离 ≈0.32m ≫ corridor_radius=0.12m，
    因此走廊项在激活区、远离阈值转折点，且与 softmin 终端同时可用。
    """
    env = case.env
    env.set_arm_state(case.x)
    p_ee = env.get_ee_pos().copy()
    v_ee = env.get_ee_vel().copy()
    n_rack = env.get_ee_normal().copy()
    perp = np.array([0.9, -0.09, -0.04])  # 与 d_ball≈[0.097,0.970,0.242] 近似垂直
    p_ball = p_ee + 0.35 * perp + np.array(
        [[0.0, 0.0, 0.0], [0.02, 0.0, 0.01], [-0.01, 0.015, -0.008]]
    )
    v_des = v_ee + np.array(
        [[0.0, -0.05, 0.0], [0.02, -0.08, 0.01], [-0.01, -0.02, -0.005]]
    )
    n_raw = n_rack + np.array(
        [[0.0, 0.0, 0.0], [0.08, -0.05, 0.04], [-0.05, 0.06, -0.03]]
    )
    n_des = n_raw / np.linalg.norm(n_raw, axis=1, keepdims=True)
    v_ball = np.tile(np.array([0.2, 2.0, 0.5]), (3, 1))
    return HittingTube(
        k_candidates=np.array([11, 12, 13]),
        p_racket_des=p_ball,
        v_racket_des=v_des,
        n_racket_des=n_des,
        p_ball=p_ball,
        v_ball=v_ball,
        weights=np.array([0.3, 0.4, 0.3]),
        best_k=12,
    )


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_softmin_terminal_gradient_fd(case_name: str) -> None:
    """softmin 终端一阶导数与 FD 对照（全 Q_v、全状态方向，rtol=2e-3）。

    T3：softmin 一阶梯度 = Σ α_i ∇c_i，位置/速度两残差的 q 块与 qdot 块
    全部保留（不再用 Q_v=0 隔离 q 子空间）；FD 用固定 seed 单位方向。
    二阶为 weighted-GN：只验对称与交叉块 J_vqᵀ Q_v J_p 的解析形式
    （不含权重协方差项，不跨阈值做二阶 FD）。
    """
    case = _case(case_name)
    env = case.env
    n = case.n
    base = _tube_base_cost(case)
    tube = _multi_candidate_tube(case)
    wrapper = TubeHittingCostWrapper(
        env, base, tube, horizon=40,
        config=TubeConfig(use_softmin_terminal=True, softmin_beta=_SOFTMIN_BETA),
    )
    lx, lxx = wrapper.terminal_derivatives(case.x)
    alphas = wrapper._last_softmin_alphas  # type: ignore[attr-defined]
    assert 1e-3 < alphas.max() < 1.0 - 1e-3, f"softmin α 退化: {alphas}"
    assert lx.shape == (2 * n,)
    assert lxx.shape == (2 * n, 2 * n)
    # q 块与 qdot 块均非零（速度残差对 q 的耦合经 J_vq 进入 softmin 梯度）
    assert np.linalg.norm(lx[:n]) > 1e-6, "softmin q 块不应恒为零"
    assert np.linalg.norm(lx[n:]) > 1e-6
    # 全状态方向 FD
    dx = _random_direction(2 * n, _RNG_SEED + 8)
    fd = _fd_directional(lambda x_: wrapper.terminal_cost(x_), case.x, dx)
    _assert_contract_directional_close(
        float(lx @ dx), fd, f"{case_name} softmin 全梯度"
    )
    # 混合 q-qdot 归一化方向（交叉耦合的一阶表现）
    dq = _random_direction(n, _RNG_SEED + 12)
    dv = _random_direction(n, _RNG_SEED + 13)
    dx_mix = np.concatenate([dq, dv]) / np.sqrt(2.0)
    fd_mix = _fd_directional(
        lambda x_: wrapper.terminal_cost(x_), case.x, dx_mix
    )
    _assert_contract_directional_close(
        float(lx @ dx_mix), fd_mix, f"{case_name} softmin 混合方向"
    )
    # weighted-GN 交叉块 = J_vqᵀ Q_v J_p（独立 FD 速度雅可比重算）
    env.set_arm_state(case.x)
    term = base.hit_term
    J_p = env.get_ee_jacp()
    J_vq = _fd_velocity_jacobian_q(env, case.x, _FD_EPS)
    expected_cross = J_vq.T @ term.Q_v @ J_p
    np.testing.assert_allclose(
        lxx[:n, n:], expected_cross, rtol=2e-3, atol=2e-5
    )
    np.testing.assert_allclose(
        lxx[n:, :n], expected_cross.T, rtol=2e-3, atol=2e-5
    )
    np.testing.assert_allclose(lxx, lxx.T, atol=1e-9)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_softmin_terminal_value_matches_formula(case_name: str) -> None:
    """softmin 终端值 = -log(Σ w_i exp(-βc_i))/β（与逐候选公式独立重算对照）。"""
    case = _case(case_name)
    env = case.env
    tube = _multi_candidate_tube(case)
    base = _tube_base_cost(case)
    wrapper = TubeHittingCostWrapper(
        env, base, tube, horizon=40,
        config=TubeConfig(use_softmin_terminal=True, softmin_beta=_SOFTMIN_BETA),
    )
    env.set_arm_state(case.x)
    p_ee, v_ee, n_rack = env.get_ee_pos(), env.get_ee_vel(), env.get_ee_normal()
    Q_p, Q_v, Q_n = base.Q_p, base.Q_v, base.Q_n
    c = np.zeros(3)
    for i in range(3):
        dp = p_ee - tube.p_ball[i]
        dv = v_ee - tube.v_racket_des[i]
        ne = n_rack - tube.n_racket_des[i]
        c[i] = (
            0.5 * float(dp @ Q_p @ dp)
            + 0.5 * float(dv @ Q_v @ dv)
            + 0.5 * Q_n * float(ne @ ne)
        )
    beta = _SOFTMIN_BETA
    expected = -np.log(np.sum(tube.weights * np.exp(-beta * c))) / beta
    assert wrapper.terminal_cost(case.x) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("side", ["left", "right"])
def test_softmin_seventh_joint_sensitivity(side: str) -> None:
    """softmin 终端梯度第七 q/qdot 分量非零且与全状态 FD 一致（全 Q_v）。"""
    case = _r1d_case(side)
    env = case.env
    n = case.n
    tube = _multi_candidate_tube(case)
    wrapper = TubeHittingCostWrapper(
        env, _tube_base_cost(case), tube, horizon=40,
        config=TubeConfig(use_softmin_terminal=True, softmin_beta=_SOFTMIN_BETA),
    )
    lx, _ = wrapper.terminal_derivatives(case.x)
    assert abs(lx[6]) > 1e-9, "softmin 梯度第七关节 q 分量不能恒为零"
    assert abs(lx[n + 6]) > 1e-9, "softmin 梯度第七关节 qdot 分量不能恒为零"
    e7 = np.zeros(2 * n)
    e7[6] = 1.0
    fd_q = _fd_directional(lambda x_: wrapper.terminal_cost(x_), case.x, e7)
    _assert_contract_directional_close(float(lx[6]), fd_q, "softmin 第七 q FD")
    e14 = np.zeros(2 * n)
    e14[n + 6] = 1.0
    fd_v = _fd_directional(lambda x_: wrapper.terminal_cost(x_), case.x, e14)
    _assert_contract_directional_close(float(lx[n + 6]), fd_v, "softmin 第七 qdot FD")


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_softmin_preserves_extra_terminal(case_name: str) -> None:
    """softmin 只替换击球终端：额外终端项四消融模式下值/梯度均保留。

    额外项取与 q 相关的独立二次项 l=½·Q_j‖q-q_ref‖²（已知解析值/导数），
    逐模式验证：终端值 = 击球终端（softmin 或普通）+ extra；含/不含 extra
    两次装配的导数之差恰等于 extra 的解析导数。
    """
    ABLATION_MODES, assemble = _tennis_objectives()
    case = _case(case_name)
    env = case.env
    n = case.n
    x = case.x
    tube = _multi_candidate_tube(case)
    hit = _tube_hit_term(case)
    q_ref = x[:n] + np.full(n, 0.02)
    Q_j = 1200.0
    extra = _QuadraticQTerm(q_ref, Q_j, NX=env.NX, NQ=env.NQ)
    cfg = TubeConfig(
        use_softmin_terminal=True,
        softmin_beta=_SOFTMIN_BETA,
        Q_p_tube=800.0,
        corridor_radius=0.12,
    )
    dq = x[:n] - q_ref
    c_extra = 0.5 * Q_j * float(dq @ dq)
    grad_extra = np.zeros(2 * n)
    grad_extra[:n] = Q_j * dq
    lxx_extra = np.zeros((2 * n, 2 * n))
    lxx_extra[:n, :n] = Q_j * np.eye(n)
    ref_soft = _softmin_reference_value(case, tube, hit, _SOFTMIN_BETA)
    ref_hit = _normal_hit_reference_value(case, hit)
    for mode in ABLATION_MODES:
        lc = assemble(env, [], hit, (extra,), tube, cfg, mode, horizon=40)
        expected = (
            ref_soft if mode in ("softmin_only", "full") else ref_hit
        ) + c_extra
        assert lc.terminal_cost(x) == pytest.approx(expected, rel=1e-9, abs=1e-9)
        lx, lxx = lc.terminal_derivatives(x)
        lc_plain = assemble(env, [], hit, (), tube, cfg, mode, horizon=40)
        lx0, lxx0 = lc_plain.terminal_derivatives(x)
        np.testing.assert_allclose(lx - lx0, grad_extra, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(lxx - lxx0, lxx_extra, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_ablation_composition_matrix(case_name: str) -> None:
    """四消融模式组合矩阵：走廊只加在 tube_only/full，softmin 只在
    softmin_only/full 替换击球终端，extras 四模式均保留。

    用候选整体偏离走廊轴的 M=3 tube，使走廊项与 softmin 同时激活：
    - 运行代价：none/softmin_only 为 0；tube_only/full >0 且两者相等；
    - 终端值：softmin 模式等于独立 softmin 公式，普通模式等于独立普通值；
    - describe()：走廊描述符只出现在 corridor 模式，extra 终端描述符四模式均有。
    """
    ABLATION_MODES, assemble = _tennis_objectives()
    case = _case(case_name)
    env = case.env
    n = case.n
    x = case.x
    tube = _corridor_tube(case)
    hit = _tube_hit_term(case)
    extra = _QuadraticQTerm(x[:n] - 0.01, 500.0, NX=env.NX, NQ=env.NQ)
    cfg = TubeConfig(
        use_softmin_terminal=True,
        softmin_beta=_SOFTMIN_BETA,
        Q_p_tube=800.0,
        corridor_radius=0.12,
    )
    c_extra = extra.terminal_cost(x, None)
    ref_soft = _softmin_reference_value(case, tube, hit, _SOFTMIN_BETA)
    ref_hit = _normal_hit_reference_value(case, hit)
    u = np.zeros(n)
    running_values: dict[str, float] = {}
    for mode in ABLATION_MODES:
        lc = assemble(env, [], hit, (extra,), tube, cfg, mode, horizon=40)
        expected_term = (
            ref_soft if mode in ("softmin_only", "full") else ref_hit
        ) + c_extra
        assert lc.terminal_cost(x) == pytest.approx(
            expected_term, rel=1e-9, abs=1e-9
        )
        c_run = lc.running_cost(x, u, k=12)
        running_values[mode] = c_run
        ids = {d.id for d in lc.describe()}
        assert any(i.endswith("_QuadraticQTerm") for i in ids)
        if mode in ("tube_only", "full"):
            assert "running:tube_corridor" in ids
            assert c_run > 0.0, f"{mode} 走廊外候选应产生正走廊代价"
        else:
            assert "running:tube_corridor" not in ids
            assert c_run == pytest.approx(0.0, abs=1e-12)
    # tube_only 与 full 的走廊代价值一致（走廊与 softmin 终端互不影响）
    assert running_values["tube_only"] == pytest.approx(
        running_values["full"], rel=1e-12
    )
    # 非走廊模式的运行代价一致（均无运行项）
    assert running_values["none"] == pytest.approx(
        running_values["softmin_only"], rel=1e-12, abs=1e-12
    )


def test_softmin_single_candidate_fallback() -> None:
    """M<=1 时 softmin 退回普通击球终端（值/梯度 = 普通终端 + extras）。"""
    _ABLATION_MODES, assemble = _tennis_objectives()
    case = _synth6_case()
    env = case.env
    n = case.n
    x = case.x
    env.set_arm_state(x)
    p_ee = env.get_ee_pos().copy()
    tube = _make_tube(case, p_ee + np.array([0.01, -0.02, 0.005]))  # M=1
    hit = _tube_hit_term(case)
    extra = _QuadraticQTerm(x[:n] + 0.01, 500.0, NX=env.NX, NQ=env.NQ)
    cfg = TubeConfig(use_softmin_terminal=True, softmin_beta=_SOFTMIN_BETA)
    reference = _normal_hit_reference_value(case, hit) + extra.terminal_cost(
        x, None
    )
    lx_hit, _ = _tube_base_cost(case).terminal_derivatives(x)
    lx_extra = extra.terminal_derivatives(x, None).l_x
    for mode in ("softmin_only", "full"):
        lc = assemble(env, [], hit, (extra,), tube, cfg, mode, horizon=40)
        assert lc.terminal_cost(x) == pytest.approx(reference, rel=1e-9)
        lx, _ = lc.terminal_derivatives(x)
        np.testing.assert_allclose(
            lx, lx_hit + lx_extra, rtol=1e-9, atol=1e-9
        )


def test_softmin_rejects_invalid_config() -> None:
    """β/候选权重/候选点非法时快速失败（ValueError），不静默传播 NaN。"""
    case = _synth6_case()
    env = case.env
    x = case.x
    base = _tube_base_cost(case)
    tube = _multi_candidate_tube(case)

    def _build(
        beta: float = _SOFTMIN_BETA,
        *,
        weights: np.ndarray | None = None,
        p_ball: np.ndarray | None = None,
    ) -> TubeHittingCostWrapper:
        t = _clone_tube(tube, weights=weights, p_ball=p_ball)
        return TubeHittingCostWrapper(
            env,
            base,
            t,
            horizon=40,
            config=TubeConfig(use_softmin_terminal=True, softmin_beta=beta),
        )

    for bad_beta in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _build(beta=bad_beta).terminal_cost(x)
    for bad_weights in (
        np.zeros(3),
        np.array([np.nan, 1.0, 1.0]),
        np.array([-0.5, 1.0, 0.5]),
    ):
        with pytest.raises(ValueError):
            _build(weights=bad_weights).terminal_cost(x)
    bad_p_ball = tube.p_ball.copy()
    bad_p_ball[1, 0] = np.nan
    with pytest.raises(ValueError):
        _build(p_ball=bad_p_ball).terminal_cost(x)


def test_softmin_logsumexp_stable_under_large_beta() -> None:
    """βc 远大于 1（naive exp 下溢）时 softmin 值仍有限且等于稳定公式。"""
    case = _synth6_case()
    env = case.env
    x = case.x
    env.set_arm_state(x)
    p_ee = env.get_ee_pos().copy()
    v_ee = env.get_ee_vel().copy()
    n_rack = env.get_ee_normal().copy()
    # 三个候选均远离当前末端 → c 量级 ~1e2，β=50 时 βc ~ 1e4 会下溢
    p_ball = p_ee + np.array(
        [[0.5, 0.5, 0.5], [0.6, 0.4, 0.6], [-0.5, 0.6, 0.5]]
    )
    tube = HittingTube(
        k_candidates=np.array([11, 12, 13]),
        p_racket_des=p_ball,
        v_racket_des=np.tile(v_ee, (3, 1)),
        n_racket_des=np.tile(n_rack, (3, 1)),
        p_ball=p_ball,
        v_ball=np.tile(np.array([0.2, 2.0, 0.5]), (3, 1)),
        weights=np.array([0.3, 0.4, 0.3]),
        best_k=12,
    )
    hit = _tube_hit_term(case)
    beta = 50.0
    wrapper = TubeHittingCostWrapper(
        env,
        _tube_base_cost(case),
        tube,
        horizon=40,
        config=TubeConfig(use_softmin_terminal=True, softmin_beta=beta),
    )
    value = wrapper.terminal_cost(x)
    assert np.isfinite(value)
    reference = _softmin_reference_value(case, tube, hit, beta)
    assert np.isfinite(reference)
    assert value == pytest.approx(reference, rel=1e-9)
    lx, lxx = wrapper.terminal_derivatives(x)
    assert np.all(np.isfinite(lx))
    assert np.all(np.isfinite(lxx))


def test_ablation_assembly_validates_inputs() -> None:
    """装配 API 对非法消融模式/缺 tube/击球项混入 extras 快速失败。"""
    _ABLATION_MODES, assemble = _tennis_objectives()
    case = _synth6_case()
    env = case.env
    hit = _tube_hit_term(case)
    tube = _multi_candidate_tube(case)
    cfg = TubeConfig(use_softmin_terminal=True, softmin_beta=_SOFTMIN_BETA)
    with pytest.raises(ValueError):
        assemble(env, [], hit, (), tube, cfg, "bogus")
    for mode in ("tube_only", "softmin_only"):
        with pytest.raises(ValueError):
            assemble(env, [], hit, (), None, cfg, mode)
    with pytest.raises(ValueError):
        assemble(env, [], hit, (hit,), tube, cfg, "none")
    # none 模式允许 tube=None（不使用走廊/softmin）
    base = assemble(env, [], hit, (), None, cfg, "none")
    assert base.terminal_cost(case.x) == pytest.approx(
        _normal_hit_reference_value(case, hit), rel=1e-9
    )


# ---------- 5. FKContext n 维缓冲与缓存语义 ----------


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_fkcontext_n_dim_buffers_and_cache(case_name: str) -> None:
    """FKContext 缓冲随 env 维数（J_p (3,n)/J_n (3,2n)）；缓存按状态失效。"""
    case = _case(case_name)
    env = case.env
    n = case.n
    fk = FKContext(env)

    class _CountingEnv:
        """包裹 env 统计 set_arm_state 调用次数的替身。"""

        def __init__(self, inner: BoundRobotEnv) -> None:
            self._inner = inner
            self.set_calls = 0

        def __getattr__(self, name: str):  # 透传其余属性/方法
            return getattr(self._inner, name)

        @property
        def NQ(self) -> int:
            return self._inner.NQ

        @property
        def NX(self) -> int:
            return self._inner.NX

        def set_arm_state(self, x: np.ndarray) -> None:
            self.set_calls += 1
            self._inner.set_arm_state(x)

    counted = _CountingEnv(env)
    fk2 = FKContext(counted)

    x1 = case.x.copy()
    x2 = case.x.copy()
    x2[0] += 0.05  # 环境状态变化（不同 x）
    fk2.update(x1)
    calls_after_first = counted.set_calls
    fk2.update(x1)  # 相同 x → 跳过
    assert counted.set_calls == calls_after_first
    fk2.update(x2)  # 新 x → 刷新
    assert counted.set_calls == calls_after_first + 1

    # 缓冲形状与数值一致性
    env.set_arm_state(case.x)
    fk.update(case.x)
    assert fk.J_p.shape == (3, n)
    assert fk.J_r.shape == (3, n)
    assert fk.J_n.shape == (3, 2 * n)
    np.testing.assert_allclose(fk.J_n[:, n:], 0.0, atol=1e-12)
    np.testing.assert_allclose(fk.p_ee, env.get_ee_pos(), atol=1e-12)
    np.testing.assert_allclose(fk.v_ee, env.get_ee_vel(), atol=1e-10)
    # 法向雅可比前 n 列 = skew(-n) @ J_r（解析约定）
    skew = np.array(
        [
            [0.0, -fk.n_rack[2], fk.n_rack[1]],
            [fk.n_rack[2], 0.0, -fk.n_rack[0]],
            [-fk.n_rack[1], fk.n_rack[0], 0.0],
        ]
    )
    np.testing.assert_allclose(fk.J_n[:, :n], -skew @ fk.J_r, atol=1e-10)


class _VelocityProbeEnv:
    """包裹 env：统计 set_arm_state/get_ee_vel 调用次数，并可注入 get_ee_vel 异常。

    用于验证 ``FKContext.velocity_jacobian`` 的两条合同：
    - 同一状态重复调用命中缓存、不新增环境 forward；
    - 差分期间 ``get_ee_vel`` 抛异常时，环境状态也必须恢复到调用前状态。
    """

    def __init__(self, inner: BoundRobotEnv) -> None:
        """初始化探测替身。

        Args:
            inner: 被包裹的真实环境实例。
        """
        self._inner = inner
        self.set_calls = 0
        self.get_vel_calls = 0
        self.fail_vel_call: int | None = None

    def __getattr__(self, name: str):
        """透传其余属性/方法到真实环境（如 get_arm_state）。"""
        return getattr(self._inner, name)

    @property
    def NQ(self) -> int:
        """关节维度（透传）。"""
        return self._inner.NQ

    @property
    def NX(self) -> int:
        """状态维度（透传）。"""
        return self._inner.NX

    def set_arm_state(self, x: np.ndarray) -> None:
        """设置状态并计数。"""
        self.set_calls += 1
        self._inner.set_arm_state(x)

    def get_ee_vel(self) -> np.ndarray:
        """读取末端速度并计数；到达注入点（1 起）时抛 RuntimeError。"""
        self.get_vel_calls += 1
        if self.fail_vel_call is not None and self.get_vel_calls == self.fail_vel_call:
            raise RuntimeError("注入的 get_ee_vel 异常（测试用）")
        return self._inner.get_ee_vel()


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_fkcontext_velocity_jacobian_blocks(case_name: str) -> None:
    """velocity_jacobian 分块合同：qdot 块 == J_p，q 块 == 独立中心差分。

    合同（T3）：
    - shape (3, NX)；
    - qdot 块 ``J_v[:, n:]`` 逐位等于 ``env.get_ee_jacp()``（v_ee=J_p(q)·qdot
      的解析结构，atol=1e-12）；
    - q 块 ``J_v[:, :n]`` 与独立中心差分（env.set_arm_state + get_ee_vel）
      在三档步长 eps=1e-7/1e-6/2e-6 下均一致（先确认三档 FD 彼此稳定）；
    - 默认 epsilon 为 1e-6。
    """
    case = _case(case_name)
    env = case.env
    n = case.n
    x = case.x
    fk = FKContext(env)
    fk.update(x)
    j_v = fk.velocity_jacobian()
    assert j_v.shape == (3, env.NX)
    assert fk.velocity_epsilon == pytest.approx(1e-6, rel=0.0, abs=0.0)
    # qdot 块与位置雅可比逐位一致（解析结构，不是近似）
    env.set_arm_state(x)
    np.testing.assert_allclose(j_v[:, n:], env.get_ee_jacp(), atol=1e-12)
    # q 块与三档步长独立中心差分对照（先检查步长稳定性，再对照解析值）
    fds: dict[float, np.ndarray] = {}
    for eps in (1e-7, 1e-6, 2e-6):
        fds[eps] = _fd_velocity_jacobian_q(env, x, eps)
        np.testing.assert_allclose(
            j_v[:, :n],
            fds[eps],
            rtol=2e-3,
            atol=2e-5,
            err_msg=f"{case_name} q 块与 FD(eps={eps:g}) 不一致",
        )
    np.testing.assert_allclose(fds[1e-7], fds[1e-6], rtol=2e-3, atol=2e-5)
    np.testing.assert_allclose(fds[2e-6], fds[1e-6], rtol=2e-3, atol=2e-5)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_fkcontext_velocity_jacobian_cache_and_restore(case_name: str) -> None:
    """调用后 env 状态恢复；同 x 重复调用命中缓存（不新增 forward）。

    首次计算 = update 的 1 次 forward + q 方向中心差分的 2·NQ 次 forward；
    第二次同 x 调用必须零新增 forward（缓存命中）；``fk.update(x)`` 传入
    相同 x 不失效缓存；换新 x 后重算，并恢复新 x。
    """
    case = _case(case_name)
    n = case.n
    x = case.x.copy()
    probe = _VelocityProbeEnv(case.env)
    fk = FKContext(probe)

    fk.update(x)
    assert probe.set_calls == 1
    np.testing.assert_array_equal(probe.get_arm_state(), x)

    fk.velocity_jacobian()
    # 2·NQ 次差分 forward + 1 次 finally 恢复 forward
    assert probe.set_calls == 2 + 2 * n
    np.testing.assert_array_equal(probe.get_arm_state(), x)

    # 同 x 重复调用：缓存命中，不新增 set_arm_state/forward
    calls_before = probe.set_calls
    fk.velocity_jacobian()
    assert probe.set_calls == calls_before
    # 相同 x 的 update 也不失效缓存
    fk.update(x)
    assert probe.set_calls == calls_before
    fk.velocity_jacobian()
    assert probe.set_calls == calls_before

    # 新 x：update 刷新 FK，velocity_jacobian 重算 2·NQ 次并恢复新 x
    x2 = x.copy()
    x2[0] += 0.03
    fk.update(x2)
    assert probe.set_calls == calls_before + 1
    fk.velocity_jacobian()
    assert probe.set_calls == calls_before + 2 + 2 * n
    np.testing.assert_array_equal(probe.get_arm_state(), x2)


@pytest.mark.parametrize("case_name", _ALL_CASES)
def test_fkcontext_velocity_jacobian_exception_restores(case_name: str) -> None:
    """差分期间 get_ee_vel 抛异常时 env 状态也恢复到调用前 x（try/finally）。"""
    case = _case(case_name)
    n = case.n
    x = case.x.copy()
    probe = _VelocityProbeEnv(case.env)
    fk = FKContext(probe)
    fk.update(x)
    assert probe.get_vel_calls == 1  # update 读取一次 v_ee
    # 第 2 次 get_ee_vel（第一次 q 方向差分）抛错
    probe.fail_vel_call = 2
    with pytest.raises(RuntimeError, match="注入"):
        fk.velocity_jacobian()
    np.testing.assert_array_equal(probe.get_arm_state(), x)
    # 异常后速度雅可比缓存未被标记有效：修复后重算仍会执行完整差分
    probe.fail_vel_call = None
    calls_before = probe.set_calls
    fk.velocity_jacobian()
    assert probe.set_calls == calls_before + 2 * n + 1
    np.testing.assert_array_equal(probe.get_arm_state(), x)


def test_fkcontext_velocity_jacobian_epsilon_contract() -> None:
    """epsilon 合同：默认 1e-6、velocity_epsilon 属性覆盖、非法值早失败。"""
    case = _synth6_case()
    env = case.env
    n = case.n
    x = case.x.copy()

    # 未 update 先调用 → RuntimeError（消息指向 update）
    fk = FKContext(env)
    with pytest.raises(RuntimeError, match="update"):
        fk.velocity_jacobian()
    assert fk.velocity_epsilon == 1e-6

    # velocity_epsilon 属性覆盖与显式 epsilon 覆盖结果一致，且接近 FD@2e-6
    fk2 = FKContext(env)
    fk2.velocity_epsilon = 2e-6
    fk2.update(x)
    j_attr = fk2.velocity_jacobian()
    fk3 = FKContext(env)
    fk3.update(x)
    j_explicit = fk3.velocity_jacobian(epsilon=2e-6)
    np.testing.assert_allclose(j_attr, j_explicit, atol=0.0)
    np.testing.assert_allclose(
        j_attr[:, :n], _fd_velocity_jacobian_q(env, x, 2e-6), rtol=2e-3, atol=2e-5
    )

    # 非法 epsilon：无缓存时必须 ValueError（不静默回退默认步长）
    fk4 = FKContext(env)
    fk4.update(x)
    for bad_eps in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="epsilon"):
            fk4.velocity_jacobian(epsilon=bad_eps)
