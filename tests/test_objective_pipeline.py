"""目标工厂两阶段管线（T6）集成测试。

本文件只新增测试，不修改 ``src/``。覆盖：

1. 自定义两阶段工厂（``prepare`` 冻结 settings + ``__call__`` 每次构造独占
   局部二次目标）经真实 ``do_replan`` 统一工厂路径求解，RM65 六维位置/力矩
   两模式均可达；
2. 同一工厂在 R1D 七维规划环境（``ProfilePlanningEnv``）上经真实
   ``do_replan`` 求解（七维规划入口与 ``tests/test_multi_robot_mpc.py`` 同源；
   ``BoundRobotEnv`` 是裸模型、没有球场景，``find_hitting_point_physics``
   无法在其上取得球态，故不采用）；
3. far 阶段策略：``far_plan_policy="jt"`` 早退不构建目标/求解器，
   ``"optimize"`` 走真实求解；
4. 工厂 ``__call__`` 抛异常时异常向上传播，不回退默认目标。
"""

from __future__ import annotations

import dataclasses
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

from src.ilqt import replan_core
from src.ilqt.async_replanner import PlanRequest
from src.ilqt.objectives.core import PlanningObjective
from src.ilqt.objectives.factory import (
    FORMULA_VERSION,
    env_joint_names,
    objective_settings_from_config,
    objective_spec_from_mapping,
)
from src.ilqt.objectives.types import (
    ObjectiveBuildContext,
    ObjectiveInputs,
    ObjectiveSpec,
    TermDescriptor,
    freeze_data_mapping,
)
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.profile_planning_env import ProfilePlanningEnv
from src.ilqt.replan_core import do_replan
from src.ilqt.robot_limits import RobotLimits
from src.ilqt.solver import build_solver
from src.ilqt.tube_types import ReplanState
from src.real.config import RealRobotConfig
from src.real.runner_factory import (
    DT,
    INIT_Q,
    INIT_Q_LEFT,
    KD,
    KP,
    build_real_robot_mpc_config,
    build_robot_limits,
)
from src.robot.model_factory import load_robot_model
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.sim.sim_config import load_sim_task_config

REPO_ROOT = Path(__file__).resolve().parent.parent
_MODEL_PATH = REPO_ROOT / "src" / "robot" / "rm65_model.xml"
_CFG = RealRobotConfig()

# 局部二次目标中心：故意取非对称数组，保证两个目标的 evaluate/梯度确实不同
_C_DEFAULT = np.linspace(-0.25, 0.35, 6)
_C_ALT = np.array([0.40, -0.15, 0.20, 0.05, 0.30, -0.35])

# R1D 七维规划环境（左侧）配置，与 tests/test_multi_robot_mpc.py 同源
_R1D_PROFILE_YAML = REPO_ROOT / "configs" / "robots" / "r1d_left.yaml"
_R1D_SIM_RUNTIME_YAML = REPO_ROOT / "configs" / "robots" / "r1d_sim_runtime_left.yaml"
_R1D_TASK_YAML = REPO_ROOT / "configs" / "r1d_sim_left.yaml"


# ---------- 测试用局部二次代价（实现 LocalCost 协议，导数全部手算） ----------


class _QuadLocalCost:
    """局部二次代价 ``0.5 * W * ||q - c||^2``（``q = x[:nq]``）。

    其余状态/控制维零代价，terminal 项恒为 0。导数手算：
    ``l_x[:nq] = W * (q - c)``、``l_xx[:nq, :nq] = W * I``、其余全零。
    """

    def __init__(self, nq: int, weight: float, center: np.ndarray) -> None:
        self.nq = int(nq)
        self.weight = float(weight)
        self.center = np.asarray(center, dtype=np.float64).copy()

    def _q(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)[: self.nq]

    def running_cost(self, x: np.ndarray, u: np.ndarray, k: int) -> float:
        diff = self._q(x) - self.center
        return 0.5 * self.weight * float(diff @ diff)

    def running_derivatives(
        self, x: np.ndarray, u: np.ndarray, k: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        xi = np.asarray(x, dtype=np.float64)
        nx = int(xi.size)
        nu = int(np.asarray(u).size)
        lx = np.zeros(nx, dtype=np.float64)
        lx[: self.nq] = self.weight * (xi[: self.nq] - self.center)
        lu = np.zeros(nu, dtype=np.float64)
        lxx = np.zeros((nx, nx), dtype=np.float64)
        lxx[: self.nq, : self.nq] = self.weight * np.eye(self.nq)
        lux = np.zeros((nu, nx), dtype=np.float64)
        luu = np.zeros((nu, nu), dtype=np.float64)
        return lx, lu, lxx, lux, luu

    def terminal_cost(self, x: np.ndarray) -> float:
        return 0.0

    def terminal_derivatives(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        nx = int(np.asarray(x, dtype=np.float64).size)
        return np.zeros(nx, dtype=np.float64), np.zeros((nx, nx), dtype=np.float64)

    def breakdown(self, X: np.ndarray, U: np.ndarray) -> dict[str, float]:
        Xa = np.asarray(X, dtype=np.float64)
        Ua = np.asarray(U, dtype=np.float64)
        total = 0.0
        for k in range(Ua.shape[0]):
            total += self.running_cost(Xa[k], Ua[k], k)
        return {"test_quad": float(total)}

    def describe(self) -> tuple[TermDescriptor, ...]:
        return (
            TermDescriptor(
                id="test_quad",
                role="running",
                enabled=True,
                weight_values=(self.weight,),
                weight_shape=(self.nq,),
                units="1/rad2",
                gradient_method="analytic",
                hessian_method="analytic",
            ),
        )


# ---------- 测试用两阶段目标工厂（实现 ObjectiveFactory 协议） ----------


class CustomQuadraticFactory:
    """两阶段自定义工厂：``prepare`` 冻结 settings，``__call__`` 新建独占目标。

    ``prepare`` 不读取任何外部文件；``spec.params`` 只承载 JSON 安全的
    中心向量 ``c``（数组放在 ``ObjectiveInputs.settings`` 的冻结数据里）。
    """

    def __init__(self) -> None:
        self.prepare_calls = 0
        self.call_calls = 0

    def prepare(
        self,
        spec: ObjectiveSpec,
        *,
        dt: float,
        joint_names: tuple[str, ...],
        actuator_mode: str,
        settings: object,
        base_dir: Path,
    ) -> ObjectiveInputs:
        """冻结每回合不变量（权重 W、中心 c、机器人元数据）。"""
        self.prepare_calls += 1
        names = tuple(str(name) for name in joint_names)
        center = spec.params.get("c", tuple([0.0] * len(names)))
        center_array = np.asarray(center, dtype=np.float64)
        weight = float(np.asarray(settings.get("W", 2.0)))  # type: ignore[union-attr]
        frozen = freeze_data_mapping(
            {
                "W": np.array(weight, dtype=np.float64),
                "c": np.asarray(center_array, dtype=np.float64),
                "robot": {
                    "dt": float(dt),
                    "joint_names": names,
                    "actuator_mode": str(actuator_mode),
                },
            },
            name="CustomQuadraticFactory.settings",
        )
        return ObjectiveInputs(
            spec=spec,
            formula_version=FORMULA_VERSION,
            settings=frozen,
            sources=(),
        )

    def __call__(
        self,
        inputs: ObjectiveInputs,
        context: ObjectiveBuildContext,
        env: object,
    ) -> PlanningObjective:
        """每次调用返回独占的组合目标（局部项缓冲全部新建）。"""
        self.call_calls += 1
        robot = inputs.settings["robot"]
        nq = len(robot["joint_names"])  # type: ignore[arg-type]
        weight = float(np.asarray(inputs.settings["W"]))
        center = np.asarray(inputs.settings["c"], dtype=np.float64).copy()
        return PlanningObjective(local_cost=_QuadLocalCost(nq, weight, center))


class _ExplodingFactory(CustomQuadraticFactory):
    """``__call__`` 抛 RuntimeError 的工厂，用于验证异常向上传播。"""

    def __call__(
        self,
        inputs: ObjectiveInputs,
        context: ObjectiveBuildContext,
        env: object,
    ) -> PlanningObjective:
        raise RuntimeError("自定义目标工厂故意抛错：do_replan 不得回退默认目标")


# ---------- RM65 六维夹具（复用 tests/test_replan_core.py 配方） ----------


def _configure_env(env: PlanningEnv, mode: str) -> None:
    """按执行器模式配置环境并复位到 RM65 初始位姿。"""
    if mode == "position":
        env.configure_actuator_mode("position", kp=KP, kd=KD)
    elif mode == "torque":
        env.configure_actuator_mode("torque")
    else:  # pragma: no cover - 参数化只接受两种模式
        raise ValueError(f"未知执行器模式：{mode!r}")
    env.configure_feedforward(True)
    env.reset(INIT_Q)
    env.init_q_left = INIT_Q_LEFT.copy()
    env.data.qpos[env.NQ : env.NQ + env.LEFT_ARM_NQ] = env.init_q_left


def _build_env(mode: str = "position") -> PlanningEnv:
    """构建 RM65 规划环境（六维，指定执行器模式）。"""
    env = PlanningEnv(dt=DT)
    _configure_env(env, mode)
    return env


def _build_request(
    env: PlanningEnv,
    *,
    step: int = 0,
    is_first_plan: bool = True,
    k_hit_current: int = 0,
    u_prev: np.ndarray | None = None,
) -> PlanRequest:
    """构建可达球首次/滚动规划请求（与 tests/test_replan_core.py 同源）。"""
    ball_pos = np.array([0.0, -1.5, 1.8], dtype=np.float64)
    ball_vel = np.array([0.0, 2.0, 1.0], dtype=np.float64)
    d_hat = -ball_vel / float(np.linalg.norm(ball_vel))
    controls = (
        np.zeros((0, env.NU), dtype=np.float64) if u_prev is None else u_prev
    )
    return PlanRequest(
        x_current=env.get_arm_state().copy(),
        ball_pos=ball_pos,
        ball_vel=ball_vel,
        step=step,
        k_hit_current=k_hit_current,
        U_prev=controls,
        p_hit_current=ball_pos.copy(),
        v_hit_desired=1.8 * d_hat,
        n_des_current=d_hat.copy(),
        d_hat=d_hat.copy(),
        is_first_plan=is_first_plan,
    )


def _prepare_inputs(
    factory: CustomQuadraticFactory,
    env_plan: object,
    mode: str,
    center: np.ndarray,
) -> ObjectiveInputs:
    """prepare 一次，返回冻结的 ObjectiveInputs。"""
    return factory.prepare(
        ObjectiveSpec(id="tennis_hit", params={"c": [float(v) for v in center]}),
        dt=float(env_plan.dt),  # type: ignore[attr-defined]
        joint_names=env_joint_names(env_plan),
        actuator_mode=mode,
        settings={"W": 2.0},
        base_dir=REPO_ROOT,
    )


def _build_context(
    env_plan: PlanningEnv, *, mode: str = "position", horizon: int = 3
) -> ObjectiveBuildContext:
    """构造一次目标构建上下文（直接调用工厂对比目标值时使用）。"""
    nq = int(env_plan.NQ)
    nx = int(env_plan.NX)
    nu = int(env_plan.NU)
    return ObjectiveBuildContext(
        request_step=0,
        dt=float(env_plan.dt),
        horizon=horizon,
        horizon_full=horizon,
        nq=nq,
        nx=nx,
        nu=nu,
        joint_names=env_joint_names(env_plan),
        actuator_mode=mode,
        k_hit=horizon,
        x_current=np.zeros(nx, dtype=np.float64),
        p_hit=np.array([0.0, -1.0, 1.8], dtype=np.float64),
        # R1-A-P3：调度距离起点使用未偏移的击球点（生产 p_hit_new），
        # 与带随挥偏移的终端命中点 p_hit 分开；自定义工厂不依赖调度，
        # 这里用可辨识值保证构造合同合法。
        p_schedule=np.array([0.0, -1.05, 1.75], dtype=np.float64),
        v_hit=np.array([0.0, -2.0, -1.0], dtype=np.float64),
        n_des=np.array([0.0, 0.5, 0.8], dtype=np.float64),
        tube=None,
        ablation_mode="full",
        limits=freeze_data_mapping(
            {"max_tcp_speed": 1.8}, name="ObjectiveBuildContext.limits"
        ),
    )


# ---------- R1D 七维夹具（复用 tests/test_multi_robot_mpc.py 配方） ----------


@lru_cache(maxsize=1)
def _r1d_profile() -> object:
    """加载左侧 RobotProfile（进程内缓存）。"""
    return load_robot_profile(_R1D_PROFILE_YAML)


@lru_cache(maxsize=1)
def _r1d_parameters() -> object:
    """加载左侧仿真 runtime 参数（provisional，进程内缓存）。"""
    return load_runtime_parameters(_R1D_SIM_RUNTIME_YAML, _r1d_profile())


@lru_cache(maxsize=1)
def _r1d_task() -> object:
    """加载左侧 SimTaskConfig（进程内缓存）。"""
    return load_sim_task_config(_R1D_TASK_YAML, _r1d_profile())


def _build_r1d_env() -> ProfilePlanningEnv:
    """构建 R1D 左侧七维规划环境（裸模型 + 虚拟球）。"""
    return ProfilePlanningEnv(load_robot_model(_r1d_profile(), _r1d_parameters()))


def _build_r1d_limits(env: ProfilePlanningEnv) -> RobotLimits:
    """从环境同源参数构造七维 RobotLimits。"""
    params = env._parameters
    return RobotLimits(
        q_lower=np.array(params.q_lower, dtype=np.float64),
        q_upper=np.array(params.q_upper, dtype=np.float64),
        qdot_max=np.array(params.qdot_max, dtype=np.float64),
        qddot_max=np.array(params.qddot_max, dtype=np.float64),
        u_min=-np.array(params.torque_max, dtype=np.float64),
        u_max=np.array(params.torque_max, dtype=np.float64),
        max_tcp_speed=float(params.max_tcp_speed),
    )


def _build_r1d_config() -> object:
    """构建 R1D 测试用 MPCConfig（工作空间显式来自当前侧任务配置）。"""
    from src.ilqt.mpc_controller import MPCConfig

    task = _r1d_task()
    return MPCConfig(
        dt=0.005,
        total_horizon=200,
        fixed_horizon=16,
        replan_interval=10,
        max_iter_per_plan=2,
        first_plan_iters=2,
        near_plan_iters=2,
        near_threshold=80,
        far_threshold=50,
        R=1.0e-4,
        normal_weight=2.0e5,
        racket_speed=1.2,
        target_speed=1.2,
        shoulder_pos=np.array(task.workspace_center, dtype=np.float64),
        workspace_radius=float(task.workspace_radius),
        cost_config=dict(task.cost_config),
    )


def _build_r1d_request(env: ProfilePlanningEnv) -> PlanRequest:
    """构建 R1D 首次规划请求（球初态来自 task YAML）。"""
    task = _r1d_task()
    ball_pos = np.array(task.initial_ball_position, dtype=np.float64)
    return PlanRequest(
        x_current=env.get_arm_state().copy(),
        ball_pos=ball_pos,
        ball_vel=np.array(task.initial_ball_velocity, dtype=np.float64),
        step=0,
        k_hit_current=200,
        U_prev=np.zeros((0, env.NU), dtype=np.float64),
        p_hit_current=ball_pos.copy(),
        v_hit_desired=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        n_des_current=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        d_hat=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        is_first_plan=True,
    )


# ---------- 用例 1：RM65 六维（位置/力矩两模式） ----------


@pytest.mark.parametrize("mode", ["position", "torque"])
def test_custom_factory_drives_do_replan_rm65(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """自定义两阶段工厂经真实 do_replan 统一路径求解（六维两模式）。"""
    factory = CustomQuadraticFactory()
    env = _build_env(mode)
    env_plan = _build_env(mode)
    robot_limits = build_robot_limits(env, _CFG)
    config = build_real_robot_mpc_config(_CFG)
    if mode == "torque":
        config.is_position_mode = False
    solver = build_solver()

    inputs1 = _prepare_inputs(factory, env_plan, mode, _C_DEFAULT)
    inputs2 = _prepare_inputs(factory, env_plan, mode, _C_ALT)
    assert factory.prepare_calls == 2

    request = _build_request(env)

    # 捕获 do_replan 成本路径实际构建的 PlanningObjective（验证"真实路径"）
    captured: list[PlanningObjective] = []
    real_build_solver = replan_core.build_solver

    class _BuildSolverSpy:
        def __call__(self, **kwargs: object) -> object:
            objective = kwargs.get("objective")
            assert isinstance(objective, PlanningObjective)
            captured.append(objective)
            return real_build_solver(**kwargs)

    monkeypatch.setattr(replan_core, "build_solver", _BuildSolverSpy())

    result1 = do_replan(
        request,
        env_plan,
        ReplanState(),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs1,
    )
    assert result1.solver_ok is True
    assert result1.iters_plan > 0
    assert result1.objective_id == "tennis_hit"
    assert result1.formula_version == "2"
    assert result1.U_buffer.size > 0
    assert np.isfinite(result1.U_buffer).all()
    assert result1.U_mpc_full.size > 0
    assert np.isfinite(result1.U_mpc_full).all()
    assert np.allclose(env_plan.get_arm_state(), request.x_current, atol=1e-9)

    result2 = do_replan(
        request,
        env_plan,
        ReplanState(),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs2,
    )
    assert result2.solver_ok is True
    assert result2.iters_plan > 0
    assert result2.objective_id == "tennis_hit"
    assert result2.formula_version == "2"

    # 成本路径上确实构建了两个不同目标对象（每次 __call__ 独占）
    assert len(captured) == 2
    objective1, objective2 = captured
    assert objective1 is not objective2
    assert objective1.local_cost is not objective2.local_cost
    assert factory.call_calls == 2

    # 同一 X/U 上手算：目标值与导数随 params.c 变化
    context = _build_context(env_plan, mode=mode)
    direct1 = factory(inputs1, context, env_plan)
    direct2 = factory(inputs2, context, env_plan)
    horizon = 5
    nq = int(env_plan.NQ)
    nx = int(env_plan.NX)
    nu = int(env_plan.NU)
    X = np.linspace(-0.2, 0.4, (horizon + 1) * nx).reshape(horizon + 1, nx)
    U = np.linspace(-0.3, 0.3, horizon * nu).reshape(horizon, nu) * 0.01
    weight = 2.0

    value1 = direct1.evaluate(X, U)
    value2 = direct2.evaluate(X, U)
    expected1 = 0.5 * weight * float(np.sum((X[:horizon, :nq] - _C_DEFAULT) ** 2))
    assert value1 == pytest.approx(expected1, rel=1e-12, abs=1e-12)
    assert not np.isclose(value1, value2)

    lx1, lu1, lxx1, lux1, luu1 = direct1.local_cost.running_derivatives(
        X[0], U[0], 0
    )
    lx2, _, _, _, _ = direct2.local_cost.running_derivatives(X[0], U[0], 0)
    assert np.allclose(lx1[:nq], weight * (X[0, :nq] - _C_DEFAULT))
    assert np.allclose(lx1[nq:], 0.0)
    assert np.allclose(lu1, 0.0)
    assert np.allclose(lxx1[:nq, :nq], weight * np.eye(nq))
    assert np.allclose(lxx1[nq:, :], 0.0)
    assert np.allclose(lxx1[:, nq:], 0.0)
    assert np.allclose(lux1, 0.0)
    assert np.allclose(luu1, 0.0)
    assert not np.allclose(lx1, lx2)

    # describe()：spec 参数 c 不同，冻结输入走 do_replan 可观察结果不同
    described1 = inputs1.describe()
    described2 = inputs2.describe()
    assert described1 != described2
    assert "c" in described1["params"]
    json.dumps(described1)
    json.dumps(described2)
    assert np.max(np.abs(result1.U_buffer - result2.U_buffer)) > 1e-9


# ---------- 用例 2：R1D 七维真实 do_replan ----------


def test_custom_factory_drives_do_replan_r1d_seven_dof() -> None:
    """同一自定义工厂在 R1D 七维规划环境上经真实 do_replan 求解。"""
    factory = CustomQuadraticFactory()
    env = _build_r1d_env()
    assert int(env.NQ) == 7
    assert int(env.NU) == 7
    limits = _build_r1d_limits(env)
    config = _build_r1d_config()
    solver = build_solver(env=env, backend="python")

    names = env_joint_names(env)
    assert len(names) == 7
    inputs = factory.prepare(
        ObjectiveSpec(id="tennis_hit", params={"c": [0.0] * 7}),
        dt=float(env.dt),
        joint_names=names,
        actuator_mode="torque",
        settings={"W": 2.0},
        base_dir=REPO_ROOT,
    )
    request = _build_r1d_request(env)

    result = do_replan(
        request,
        env,
        ReplanState(is_first_plan=True),
        config,
        limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs,
    )
    # 至少一条真实 solver 执行证据：迭代数 > 0 且轨迹有限
    assert result.solver_ok is True
    assert result.iters_plan > 0
    assert result.k_hit_new > 0
    assert result.objective_id == "tennis_hit"
    assert result.formula_version == "2"
    assert result.U_mpc_full.shape[1] == 7
    assert result.U_mpc_full.size > 0
    assert np.isfinite(result.U_mpc_full).all()
    assert result.U_buffer.size > 0
    assert np.isfinite(result.U_buffer).all()
    assert factory.prepare_calls == 1
    assert factory.call_calls >= 1
    # 消费预测后恢复臂状态（不依赖 step 副作用）
    assert np.allclose(env.get_arm_state(), request.x_current, atol=1e-9)


# ---------- 用例 3：far 阶段策略 jt 早退 vs optimize 真实求解 ----------


def test_far_plan_policy_jt_skips_and_optimize_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """far 阶段：jt 早退不构建目标；optimize 走真实求解。"""
    factory = CustomQuadraticFactory()
    env = _build_env("position")
    env_plan = _build_env("position")
    robot_limits = build_robot_limits(env, _CFG)
    config = build_real_robot_mpc_config(_CFG)
    solver = build_solver()
    inputs = _prepare_inputs(factory, env_plan, "position", _C_DEFAULT)

    request = _build_request(env)
    first = do_replan(
        request,
        env_plan,
        ReplanState(),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs,
    )
    assert first.solver_ok is True
    assert first.k_hit_new > 5
    assert first.U_prev.shape[0] > 0
    assert first.iters_plan > 0

    # far 阈值压到 5，保证滚动重规划落在 far 阶段
    config.far_threshold = 5
    far_request = dataclasses.replace(
        request,
        is_first_plan=False,
        step=10,
        k_hit_current=int(first.k_hit_new),
        U_prev=first.U_prev.copy(),
    )

    # 监视成本路径是否构建目标/求解器
    builds: list[object] = []
    real_build_solver = replan_core.build_solver

    class _BuildSolverSpy:
        def __call__(self, **kwargs: object) -> object:
            builds.append(kwargs.get("objective"))
            return real_build_solver(**kwargs)

    monkeypatch.setattr(replan_core, "build_solver", _BuildSolverSpy())

    config.far_plan_policy = "jt"
    jt_result = do_replan(
        far_request,
        env_plan,
        ReplanState(is_first_plan=False),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs,
    )
    assert jt_result.solver_ok is True
    assert jt_result.iters_plan == 0
    assert jt_result.far_plan_policy == "jt"
    assert jt_result.k_hit_new > config.far_threshold
    assert jt_result.U_mpc_full.size > 0
    assert np.isfinite(jt_result.U_mpc_full).all()
    # JT 早退分支不应构建目标/求解器
    assert builds == []

    config.far_plan_policy = "optimize"
    optimise_result = do_replan(
        far_request,
        env_plan,
        ReplanState(is_first_plan=False),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs,
    )
    assert optimise_result.solver_ok is True
    assert optimise_result.iters_plan > 0
    assert optimise_result.far_plan_policy == "optimize"
    assert optimise_result.objective_id == "tennis_hit"
    assert optimise_result.formula_version == "2"
    assert optimise_result.U_mpc_full.size > 0
    assert np.isfinite(optimise_result.U_mpc_full).all()
    # optimize 分支确实构建并使用了自定义目标
    assert len(builds) == 1
    assert builds[0] is not None


# ---------- 用例 4：工厂异常向上传播，不回退默认目标 ----------


def test_factory_exception_propagates_without_fallback() -> None:
    """工厂 __call__ 抛 RuntimeError 时 do_replan 必须原样传播。"""
    factory = _ExplodingFactory()
    env = _build_env("position")
    env_plan = _build_env("position")
    robot_limits = build_robot_limits(env, _CFG)
    config = build_real_robot_mpc_config(_CFG)
    solver = build_solver()
    inputs = _prepare_inputs(factory, env_plan, "position", _C_DEFAULT)
    request = _build_request(env)

    with pytest.raises(RuntimeError, match="不得回退默认目标"):
        do_replan(
            request,
            env_plan,
            ReplanState(),
            config,
            robot_limits,
            solver,
            objective_factory=factory,
            objective_inputs=inputs,
        )

# ---------- 关节参考目标（T7）经真实生产工厂入口的专项用例 ----------


def _write_reference_yaml(
    path: Path,
    *,
    names: tuple[str, ...],
    dt: float,
    rows: int = 160,
    offset: float = 0.0,
) -> Path:
    """写一份 schema_version=1 的关节参考输入（JSON 是 YAML 子集）。"""
    k = np.arange(rows, dtype=np.float64)[:, None]
    cols = np.arange(len(names), dtype=np.float64)[None, :]
    q_ref = 0.02 * np.sin(0.05 * k + 0.15 * cols) + offset
    payload = {
        "schema_version": 1,
        "dt": float(dt),
        "joint_names": list(names),
        "q_ref": q_ref.tolist(),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _reference_spec(path: Path) -> ObjectiveSpec:
    """由输入文件构造 T7 目标规格（严格白名单参数）。"""
    return objective_spec_from_mapping(
        {
            "spec_version": 1,
            "id": "tennis_joint_reference",
            "params": {
                "reference_path": str(path),
                "reference_weight": 5.0,
                "terminal_reference_weight": 2.0,
            },
        }
    )


def _reference_inputs(
    factory: object,
    env_plan: PlanningEnv,
    mode: str,
    config: object,
    path: Path,
    tmp_path: Path,
) -> ObjectiveInputs:
    """走生产 settings 适配入口 prepare 一次参考目标输入。"""
    from src.sim.configuration.objectives import (
        resolve_mpc_config_motion_weights,
    )

    dt = float(env_plan.dt)
    motion_weights, _ = resolve_mpc_config_motion_weights(
        config, getattr(config, "cost_config", None), dt=dt
    )
    settings = objective_settings_from_config(
        config,
        motion_weights=motion_weights,
        tube_config=getattr(config, "tube_cfg", None),
    )
    return factory.prepare(
        _reference_spec(path),
        dt=dt,
        joint_names=env_joint_names(env_plan),
        actuator_mode=mode,
        settings=settings,
        base_dir=tmp_path,
    )


def test_reference_objective_builds_terms_and_drives_do_replan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """关节参考目标经生产工厂入口构建并真正参与 ``do_replan`` 求解。"""
    from src.ilqt.objectives.factory import DEFAULT_OBJECTIVE_FACTORY
    from src.ilqt.objectives.reference import (
        JointReferenceRunningTerm,
        JointReferenceTerminalTerm,
    )

    factory = DEFAULT_OBJECTIVE_FACTORY
    mode = "torque"
    env = _build_env(mode)
    env_plan = _build_env(mode)
    names = env_joint_names(env_plan)
    path1 = _write_reference_yaml(
        tmp_path / "ref_a.yaml", names=names, dt=float(env_plan.dt)
    )
    path2 = _write_reference_yaml(
        tmp_path / "ref_b.yaml", names=names, dt=float(env_plan.dt), offset=0.08
    )
    config = build_real_robot_mpc_config(_CFG)
    config.is_position_mode = False
    robot_limits = build_robot_limits(env, _CFG)
    solver = build_solver()

    inputs1 = _reference_inputs(
        factory, env_plan, mode, config, path1, tmp_path
    )
    inputs2 = _reference_inputs(
        factory, env_plan, mode, config, path2, tmp_path
    )
    assert [source.role for source in inputs1.sources] == ["joint_reference"]
    assert inputs1.sources[0].sha256 != inputs2.sources[0].sha256

    # 直接构建：参考运行项与参考终端项必须真实进入局部代价，且值随参考变化。
    context = dataclasses.replace(
        _build_context(env_plan, mode=mode, horizon=20), ablation_mode="none"
    )
    objective1 = factory(inputs1, context, env_plan)
    objective2 = factory(inputs2, context, env_plan)
    local1 = objective1.local_cost
    assert any(isinstance(term, JointReferenceRunningTerm) for term in local1.running_terms)
    assert any(
        isinstance(term, JointReferenceTerminalTerm) for term in local1.terminal_terms
    )
    X0 = np.zeros((21, env_plan.NX), dtype=np.float64)
    U0 = np.zeros((20, env_plan.NU), dtype=np.float64)
    value1 = objective1.evaluate(X0, U0)
    value2 = objective2.evaluate(X0, U0)
    assert abs(value1 - value2) > 1e-6

    # 真实 do_replan：捕获成本路径实际构建的目标，必须是参考目标而非默认网球目标。
    captured: list[PlanningObjective] = []
    real_build_solver = replan_core.build_solver

    class _BuildSolverSpy:
        def __call__(self, **kwargs: object) -> object:
            objective = kwargs.get("objective")
            assert isinstance(objective, PlanningObjective)
            captured.append(objective)
            return real_build_solver(**kwargs)

    monkeypatch.setattr(replan_core, "build_solver", _BuildSolverSpy())
    request = _build_request(env_plan)
    result = do_replan(
        request,
        env_plan,
        ReplanState(),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs1,
    )
    assert result.solver_ok is True
    assert result.iters_plan > 0
    assert result.objective_id == "tennis_joint_reference"
    assert result.formula_version == "2"
    assert np.isfinite(result.U_mpc_full).all()
    assert len(captured) == 1
    captured_local = captured[0].local_cost
    # Tube 消融生效时局部代价是包装器；参考项位于其基础组合代价中。
    captured_base = getattr(captured_local, "base_cost", captured_local)
    assert any(
        isinstance(term, JointReferenceRunningTerm)
        for term in captured_base.running_terms
    )
    assert any(
        isinstance(term, JointReferenceTerminalTerm)
        for term in captured_base.terminal_terms
    )
    assert any(
        "JointReference" in descriptor.id
        for descriptor in captured_local.describe()
    )


# ---------- 用例 5：T8 目标报告（真实成本/哈希/状态）经 do_replan 挂载 ----------


def test_do_replan_attaches_report_with_real_cost_and_hashes() -> None:
    """do_replan 成功路径必须挂载 ObjectiveReport：真实初末成本/后端/哈希/状态。"""
    import json

    from src.ilqt.objectives.reporting import objective_report_to_mapping

    factory = CustomQuadraticFactory()
    env = _build_env("position")
    env_plan = _build_env("position")
    robot_limits = build_robot_limits(env, _CFG)
    config = build_real_robot_mpc_config(_CFG)
    solver = build_solver()
    inputs = _prepare_inputs(factory, env_plan, "position", _C_DEFAULT)
    request = _build_request(env)

    result = do_replan(
        request,
        env_plan,
        ReplanState(),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs,
    )
    report = result.objective_report
    assert report is not None, "成功路径必须附目标报告"
    assert report.schema_version == 1
    assert report.spec_id == "tennis_hit"
    assert report.formula_version == FORMULA_VERSION
    assert report.parameter_identity_hash is not None
    assert report.instance_identity_hash is not None
    assert report.requested_backend == config.solver_backend
    assert report.actual_backend != "unknown"
    assert report.optimization_state in {"optimized", "not_run", "failed"}
    assert report.usable is True
    assert report.converged is not None
    assert report.initial_cost is not None and np.isfinite(report.initial_cost)
    assert report.final_cost is not None and np.isfinite(report.final_cost)
    # 强凸二次目标：真实优化后成本不得上升
    assert report.final_cost <= report.initial_cost + 1e-9
    assert report.final_cost_breakdown, "报告须含真实成本分项"
    assert report.control_origin in {"solver", "solver_postprocessed"}
    assert report.solver_control_hash is not None
    assert report.installed_source_hash is not None
    # 报告映射必须是 JSON-safe 的冻结快照（路径/数组不泄漏）
    mapping = objective_report_to_mapping(report)
    dumped = json.dumps(mapping, ensure_ascii=False, allow_nan=False)
    assert "tennis_hit" in dumped


def test_do_replan_far_jt_attaches_not_run_report() -> None:
    """far JT 早退报告：optimized 不得冒充，state=not_run 且 origin=jt。"""
    factory = CustomQuadraticFactory()
    env = _build_env("position")
    env_plan = _build_env("position")
    robot_limits = build_robot_limits(env, _CFG)
    config = build_real_robot_mpc_config(_CFG)
    solver = build_solver()
    inputs = _prepare_inputs(factory, env_plan, "position", _C_DEFAULT)
    request = _build_request(env)
    first = do_replan(
        request,
        env_plan,
        ReplanState(),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs,
    )
    config.far_threshold = 5
    config.far_plan_policy = "jt"
    far_request = dataclasses.replace(
        request,
        is_first_plan=False,
        step=10,
        k_hit_current=int(first.k_hit_new),
        U_prev=first.U_prev.copy(),
    )
    jt_result = do_replan(
        far_request,
        env_plan,
        ReplanState(is_first_plan=False),
        config,
        robot_limits,
        solver,
        objective_factory=factory,
        objective_inputs=inputs,
    )
    assert jt_result.iters_plan == 0
    report = jt_result.objective_report
    assert report is not None
    assert report.status == "not_run"
    assert report.reason == "far_jt"
    assert report.optimization_state == "not_run"
    assert report.control_origin == "jt"
    assert report.usable is None
    assert report.initial_cost is None and report.final_cost is None
    assert report.installed_source_hash == jt_result.installed_source_hash


def test_do_replan_failure_report_attached_to_exception() -> None:
    """目标工厂异常：异常对象携带 failed 报告（初始/构建前保持 unknown）。"""
    factory = _ExplodingFactory()
    env = _build_env("position")
    env_plan = _build_env("position")
    robot_limits = build_robot_limits(env, _CFG)
    config = build_real_robot_mpc_config(_CFG)
    solver = build_solver()
    inputs = _prepare_inputs(factory, env_plan, "position", _C_DEFAULT)
    request = _build_request(env)

    with pytest.raises(RuntimeError, match="不得回退默认目标") as excinfo:
        do_replan(
            request,
            env_plan,
            ReplanState(),
            config,
            robot_limits,
            solver,
            objective_factory=factory,
            objective_inputs=inputs,
        )
    report = getattr(excinfo.value, "objective_report", None)
    assert report is not None, "失败异常必须携带目标报告"
    assert report.status == "failed"
    assert report.optimization_state == "failed"
    assert "RuntimeError" in (report.reason or "")
    assert report.initial_cost is None and report.final_cost is None
    assert report.requested_backend == config.solver_backend
