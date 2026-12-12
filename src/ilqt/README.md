# src/ilqt/ — iLQR / MPC / Tube 规划计算层

> 本文件是 `src/ilqt/` 的模块级索引与机制入口。精确公式、参数与历史勘误见
> [MPC+iLQR 核心机制](../../docs/rm65_mpc_ilqr_core.md)；
> 现行 V12 管线架构见 [架构与算法详解](../../docs/architecture_and_algorithm.md)；
> 旧版脚本的端到端流程见 [MPC+iLQR Pipeline](../../docs/history/rm65_mpc_ilqr_pipeline.md)。
> 机器人描述与模型文件事实来源见 [src/robot/README.md](../robot/README.md) 与
> `src/robot/rm65_model.xml`。

## 何时读

- 修改 iLQR 求解器、代价项、MPC 重规划、Tube 走廊、安全滤波或规划环境时。
- 排查「规划结果不符合预期」类问题：先确认是求解器/代价（本目录）还是执行环境/配置（`src/sim/`）。
- 修改执行端目标交接、`ExecutionTarget` 或 `MPCStepResult.execution_target` 时。
- 给 R1D 等非 RM65 机器人接入规划层时：本目录已按环境维数与 `RobotEnv` Protocol 解耦，
  但部分策略（`fix_joint5`、后摆、关节 1 额外 R 退火）仍是 RM65 专属，见「限制」。

## 职责

| 模块 | 职责 |
|------|------|
| `solver.py` | iLQR 后向-前向迭代主循环（`ILQTSolver.solve` / `solve_few_iters`）+ `build_solver` 后端工厂 |
| `cost.py` | `CompositeCost` 聚合器、`FKContext`、旧代价显式适配（`build_legacy_objective`）、权重更新接口；生产目标装配已迁至 `objectives/` 目标工厂 |
| `objectives/` | 纯目标合同与两阶段目标工厂：`PlanningObjective` 计值/导数/prepare、`ControlDifferencePenalty`、`DiscreteAccelerationPenalty`、`ObjectiveSpec/Inputs/BuildContext`、`DefaultObjectiveFactory`（`types.py` / `core.py` / `penalties.py` / `factory.py`）、网球与参考目标装配（`tennis.py` / `reference.py`） |
| `cost_terms.py` | 独立代价项：`ControlEffortTerm` / `JointVelocityTerm` / `SmoothnessTerm`（旧口径）/ `QdotLimitTerm` / `TcpSoftTerm` / `TerminalHitTerm` / `JointLimitTerm` |
| `utils.py` | 增益计算、前向传递与线搜索、约束检查、`apply_control_beta` |
| `robot_limits.py` | 关节位置/速度/加速度/力矩约束与安全滤波（`RobotLimits`、`strict_braking_check`） |
| `replan_core.py` | 单次重规划 `do_replan`：击打点/权重调度/迭代策略/求解/结果封装 |
| `mpc_controller.py` | `MPCController` 可组合规划模块（策略注入）+ `MPCConfig` / `MPCStepResult`；已接纳计划经 `MPCStepResult.execution_target` / `execution_target_snapshot()` 发布单步执行目标（S1：只读 view、零数组复制） |
| `warm_start.py` | B1/T2 热启动来源 `WarmStartSource`：完整已安装控制序列 + 绝对 `request_step`/代际，`remaining(step, generation)` 只按绝对步取未来窗口（控制器唯一权威，杜绝旧 `U_prev` 尾部的相对时间漂移） |
| `episode_runner.py` | `EpisodeRunner` 通用回合管线（4 组件 + 5 hook 插入点）；每步把执行目标经 `prepare_execution_step` 交给执行端、首 Tube 经 `install_initial_hitting_tube` 交付（S2：执行端不持有控制器） |
| `run_control.py` | 协作式执行控制原语：绝对 monotonic deadline、取消令牌协议/实现与检查函数（runner、首飞推进、post_hit、recovery 共用；取消优先于超时；不持有执行状态）；`cooperative_stop_fact(...)` 统一判定（取消优先）与 `latch_cooperative_stop(..., phase=, logger=)` 统一写 `run_metrics` 终态事实 |
| `step_context.py` / `strategy_config.py` | `StepContext` hook 间上下文容器、`ExecutionTarget`（MPC→Runner→Sim 的单步执行目标只读快照，S1）/ 策略注入容器（None → 默认实现） |
| `async_replanner.py` | 异步重规划器（后台线程 iLQR、双缓冲控制序列；代际标记与迟到/跨代结果丢弃） |
| `mpc_helpers.py` | JT 初始控制、后摆 warm-start、`fix_joint5`、R 退火调度 |
| `jt_init.py` | 位置模式 JT 初始控制与后摆 warm-start 的分派/校验 |
| `robot_env_protocol.py` | `RobotEnv` Protocol（`@runtime_checkable`，RM65Env/PlanningEnv/BoundRobotEnv 共同接口） |
| `planning_env.py` | MPC 规划计算环境（MuJoCo 纯计算，无球/无左臂/无碰撞） |
| `profile_planning_env.py` | R1D 规划侧环境（`BoundRobotEnv` + `BallPredictor` 虚拟球） |
| `ball_predictor.py` | 解析抛物线球轨迹预测（纯数学，无 MuJoCo 依赖） |
| `tube_types.py` / `tube_builder.py` / `tube_cost.py` | Tube 数据结构 / 候选击球窗口与走廊构建 / 走廊 + softmin 终端代价包装 |
| `strategies/` | 5 个可插拔策略 Protocol：阶段调度、方向、随挥、击球点精修、重规划模式 |
| `components/` | 3 个可组合组件 Protocol + 仿真侧实现：感知、执行、安全 |
| `robot_parameters.py` | RM65 旧参数兼容适配器（把 `RobotRuntimeParameters` 转成 `RobotLimits`，阶段 2） |

`src/ilqt/__init__.py` 为空：`import src.ilqt` 不加载任何重模块，也不触发 MuJoCo 模型加载或仿真。

## 稳定入口

```python
# 求解器与后端选择（python / cpp / auto；三种后端语义见下文「依赖与不变量」）
from src.ilqt.solver import ILQTSolver, build_solver
# 代价
from src.ilqt.cost import CompositeCost
from src.ilqt.cost_terms import TerminalHitTerm
# 统一规划目标（纯计值/导数合同 + 控制差分项）；求解器适配见 T2
from src.ilqt.objectives import (
    ControlDifferencePenalty,
    LegacyRunningCostAdapter,
    PlanningObjective,
)
# 单次重规划与 MPC
from src.ilqt.replan_core import do_replan
from src.ilqt.mpc_controller import MPCController, MPCConfig, MPCStepResult
# 异步重规划结果契约（generation/outcome/前缀校验见下文「异步重规划结果契约」）
from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
# 回合管线
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.step_context import ExecutionTarget, StepContext
# 规划环境
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.profile_planning_env import ProfilePlanningEnv
# 安全与约束
from src.ilqt.robot_limits import RobotLimits, strict_braking_check
# Tube
from src.ilqt.tube_types import TubeConfig, HitWindow, HittingTube, BallTrajectoryTube
from src.ilqt.tube_builder import build_hitting_tube, search_hit_window
from src.ilqt.tube_cost import TubeHittingCostWrapper
# 统一规划目标合同（纯计值/导数）与网球任务显式组合
from src.ilqt.objectives import (
    ABLATION_MODES,
    ControlDifferencePenalty,
    LegacyRunningCostAdapter,
    PlanningObjective,
)
from src.ilqt.objectives.tennis import assemble_tennis_local_cost
# T6 两阶段目标工厂（每回合 prepare 一次 → 每次 __call__ 独占目标）
from src.ilqt.objectives.factory import (
    DEFAULT_OBJECTIVE_FACTORY,
    DefaultObjectiveFactory,
    ObjectiveBuildContext,
    build_objective,
    default_objective_spec,
    objective_settings_from_config,
)
# T7 关节参考目标（一次读取字节 + sha，窗口按绝对 request_step 切片）
from src.ilqt.objectives.reference import JointReference, load_joint_reference
# 球预测
from src.ilqt.ball_predictor import BallPredictor
```

关键签名（以源码为准）：

```python
build_solver(*, env: RobotEnv | None = None,
             backend: Literal["auto", "python", "cpp"] = "auto",
             config: dict | None = None,
             objective: PlanningObjective | None = None,
             horizon: int | None = None) -> Any

ILQTSolver(config: dict, use_analytical: bool = True,
           horizon_override: int | None = None,
           objective: PlanningObjective | None = None,
           horizon: int | None = None)
solve(env, cost_fn, x0, U_init=None, limits=None) -> (X, U, cost_history)
solve_few_iters(env, cost_fn, x0, U_init, max_iter=3,
                skip_linesearch=True, limits=None, use_fast_lin=False)
    # 统一目标路径（cost_fn 可为 PlanningObjective）第 4 个返回值为 usable（非 converged）
last_solve_diagnostics -> SolveDiagnostics  # 冻结诊断；legacy 路径与目标路径共用

FKContext.velocity_jacobian(epsilon: float | None = None) -> NDArray[(3, NX)]
    # ∂v_ee/∂x：qdot 块 = J_p，q 块由 v_ee 中心差分；返回只读视图

assemble_tennis_local_cost(env, running_terms, hit_term, extra_terminal_terms,
                           tube, tube_config, ablation_mode, *,
                           horizon: int | None = None) -> LocalCost
    # 四消融模式 none/tube_only/softmin_only/full；softmin 只替换击球终端，
    # 额外终端项保留；Q_du 由目标外层 ControlDifferencePenalty 承担，不在 running_terms 内

# 生产目标装配唯一入口（回合层 prepare 一次 → 每次规划 __call__ 一次）：
DefaultObjectiveFactory.prepare(spec, *, dt, joint_names, actuator_mode,
                                settings, base_dir) -> ObjectiveInputs
    # 每回合一次：规范化 spec/settings、冻结声明输入（参考轨迹一次读字节+sha）
DefaultObjectiveFactory.__call__(inputs, context, env) -> PlanningObjective
    # 每次规划一次：只消费冻结 Inputs 与本次 ObjectiveBuildContext，不重读文件；
    # 默认实现 build_objective：R 退火 / Qp/Qv sigmoid 调度 / 三阶段权重 / Tube 构建期固化

# 旧 CompositeCost 只保留显式 legacy 适配：
build_legacy_objective(cost_fn, *, horizon) -> PlanningObjective
    # 把旧 CompositeCost 拆成 JointVelocityTerm + 目标外层 ControlDifferencePenalty；
    # 含 Q_du 的旧代价不得直接送 legacy 求解入口

do_replan(request: PlanRequest, env_plan: "RobotEnv", state: ReplanState,
          config: "MPCConfig", robot_limits: "RobotLimits",
          solver: ILQTSolver) -> PlanResult

MPCController(env, config, robot_limits, strategies=None, *,
              planning_env_factory=None)
MPCController.start(ball_pos, ball_vel, arm_state) -> None
MPCController.step(ball_pos, ball_vel, arm_state, *, physical_step=None, ball_estimate=None)
    # 普通 run 的显式物理边界（B1/I3/S3）：None 时沿内部连续步推进；
    # 显式 int/np.integer 必须是下一个期望边界（bool/负/回退/重复在副作用前报错）
MPCController.stop() -> None
MPCController.execution_target_snapshot() -> ExecutionTarget | None
    # 纯查询：已接纳计划的当前执行窗口只读快照；未接纳返回 None；
    # p_hit/n_des 为 MPC 自有只读 np.ndarray view（与安装存储共享内存，零复制）

ExecutionTarget(k_hit: int, p_hit: np.ndarray, n_des: np.ndarray)  # frozen dataclass
    # 单步执行目标；p_hit/n_des 的坐标系、单位与法向约定见
    # src/ilqt/step_context.py 中 ExecutionTarget docstring（单一来源）；
    # k_hit 为返回边界的执行窗口（正常消费分支已递减，初始/随挥/恢复保留当前窗口）；
    # 不是有效性账本/相位标记

EpisodeRunner(mpc, perception, safety, executor, *, pre_plan_hooks=..., ...)
EpisodeRunner.run(
    max_steps=500, *,
    deadline_monotonic=None, cancellation=None,
    initial_ball_estimate=None, ball_state_at_offset=0.0,
    now_provider=None, simulation_dt=None,
)
    # simulation_dt（B1/S1）：普通 run 的显式执行环境步长（秒），用于把
    # n>0 的球读取时刻换算为发球后物理时刻；n=0 只需 ball_state_at_offset。
    # now_provider 优先；真机路径只传 now_provider，不伪装物理时钟。

PlanningEnv(model_path: Path | str | None = None, dt: float = 0.005)
BallPredictor(dt: float, g: float = 9.81)
```

## 调用链

现行 V12 生产链路（RM65 与 R1D 共用）：

```
scripts/rm65_mpc_v12.py
  → src/sim/episode/（准备/装配/执行/产物）
  → src/ilqt/episode_runner.EpisodeRunner.run
      → components/sim_perception.SimPerception / components/sim_component.SimComponent
      → src/ilqt/mpc_controller.MPCController.start/step
          → src/ilqt/replan_core.do_replan
              → solve_few_iters / build_solver
              → objectives.factory.DefaultObjectiveFactory.__call__（内部
                build_objective；回合层 prepare 一次后每次规划调用）
              → tube_cost.TubeHittingCostWrapper 仅测试/旧调用者
      → src/ilqt/components/predictive_safety.PredictiveSafetyFilter
      → src/ilqt/robot_limits.RobotLimits
```

旧 `scripts/rm65_mpc_ilqr_5_5.py` 直接使用 `ILQTSolver` + `PlanningEnv` 的基线链路仍保留，
但其中大量数值是历史脚本口径，不能当作现行 V12 默认值（见核心机制文档的「历史口径」说明）。

## 执行目标交付（B1/S1–S2：ExecutionTarget 与 prepared 目标）

B1 撤掉执行端对 `MPCController` 对象的依赖，把“本步用哪个击球窗口”变成显式只读数据交接。
职责边界如下：

- **规划层发布（S1）**：`_install_first_plan` / `_apply_plan_fields` 安装 `p_hit`/`n_des` 后
  立即 `setflags(write=False)`；`MPCStepResult.execution_target` 与公有
  `MPCController.execution_target_snapshot()` 发布 `ExecutionTarget(k_hit, p_hit, n_des)`，
  其中 `p_hit`/`n_des` 是 MPC 自有数组的**只读 view**（`np.shares_memory` 成立，无 copy）。
  未接纳任何计划时返回 `None`（复用既有 `_active_plan_id` 事实，不新增有效性账本）；
  替换计划/reset 只换新数组，旧快照保持旧值；`stop()` 不清已接纳计划，因此 stop 后仍可查。
- **执行端消费（S2）**：`SimComponent` 构造不再接收 `mpc`，实例上也没有
  `_mpc` / `bind_controller` / `prepare_execution_phase`；普通与 timed 路径都由
  `EpisodeRunner` 在安全滤波前调用
  `prepare_execution_step(target, *, phase=None, physical_step=None)` 交付本步目标。
  等待首计划/策略停止/规划失败走 `execute_unplanned(...)`；timed recovery 制动段
  显式 `prepare_execution_step(None, phase="recovery", physical_step=_step)` 后沿用
  原 `execute`（不走 `execute_unplanned`）。同一准备只在当前权威物理步有效：
  prepare 后物理步前进（一次 `execute`/`execute_unplanned`）再 `execute` 会被拒绝，
  必须按当前步重新 prepare；未准备/步号过期/无目标时显式 `RuntimeError`，
  不静默沿用上一步窗口。
- **相位与 None**：普通路径 `phase=None`；timed 的 `waiting`/`policy_stop`/`planner_failure`/
  `recovery` 由编排层显式交付 `None`（`active` 必须是已接纳目标），执行端不得回退猜测窗口。
- **活动计划时间消费（B1/I3/S3）**：`MPCController` 在真实安装点（`_accept_plan`，所有
  安装路径共用）设置 `_active_buffer_start_step`（已安装缓冲第 0 行对应边界）与
  `_active_hit_step`（安装边界 + 安装后剩余 `k_hit`）；`reset` 清空、拒收不更新、无
  recorder 也同样存在。行号由当前物理边界投影 `row = n - _active_buffer_start_step`
  （`_project_active_plan_at`），`_buffer_idx` 只是该投影的兼容诊断值，不得独立 `+= 1`。
  因此迟到安装（外部 `accept` 后再 step）与外部显式 `physical_step` 都不会把已过去的
  行重复消费或双扣龄。未激活随挥时本拍决策剩余量按 `max(0, _active_hit_step - n)`，
  产出普通活动控制后按 `max(0, _active_hit_step - (n+1))`；随挥激活后保留原冻结执行窗口。
- **缺拍与重规划边界（B1/I4/S4）**：普通 run 的周期触发条件为
  `n == 0 or n // replan_interval > prev_boundary // replan_interval`（`prev_boundary`
  为上一实际调用边界），一次跨越多个周期只按当前状态提交**一次**请求、不补发；
  busy 不积压；原缓冲耗尽/短前缀、首 async 门禁、随挥严格 `>` 与 timed 绝对
  cutoff/last_submit 顺序保持不变。普通仿真 Runner 只在明确 `simulation_dt` 且
  `now_provider is None` 时向 MPC 传当前物理边界 `submitted_physical_step`。
- **执行端观察边界（B1/S1–S3）**：接触观察器的**相位推进**与**已知事实读取**只经
  执行组件公开接口：`begin_execution_phase(*, timed_serving=False)`（普通主执行段或
  timed 的 `first_plan_flight→execution` 尝试）、`begin_post_hit_phase()`（击球后保持段）、
  `begin_recovery_phase() -> bool`（恢复/制动观察段，必要时复用普通 execution 入口），
  以及只读 `get_observation_facts()`（仅返回已知的 `sampling_complete` /
  `initial_forbidden_contact` 标量，未知键省略、已知 `False` 保留、每次新字典）。
  观察器仍由装配层挂接到执行环境、由执行组件内部维护；调用方（Runner/post_hit/
  recovery）不再寻址 `contact_observer` 或 `executor._env` 解释接触事实。
  `execution_stop_reason` 保持原优先级：观察器停止原因优先、其次执行层锁存
  （如 `x_wall_violation`）。`TimedExecutorComponent` 声明 timed 侧相位/事实能力，
  基本 `ExecutorComponent` 不强制；无观察器的旧执行环境上相位入口安全 no-op、
  事实查询返回空字典。
- **尾段单步唯一执行入口（B1/S2–S3）**：post_hit 保持段的物理推进、权威
  `physical_step` 递增、运动学刷新、X 墙锁存与六类 history 原子追加只经
  `SimComponent.execute_post_hit_step(u_cmd) -> PostHitStepResult`；编排层不再旁路
  `execution.step_full` / `get_ball_vel` / `get_ee_pos` / `check_x_wall_stop`，也不再
  反射调用 `_record_step_histories`，没有四列表回退分支。步后球速统一经
  `env.get_ball_vel()` **单轨**读取（不采用 `step_full` 第 3 项真值旁路），普通观测
  异常保留已执行帧、球速以 `NaN` 标记并写 `observation_error`；返回的 `tcp_pos` 是
  刷新后当步最新值（尾段 recorder 不再滞后一步），`observation_error` 非空时停止
  新增步；`step_full` 自身异常上抛且不增物理步，记录块异常锁存
  `record_error(source="post_hit")` 并回滚半帧。协作式取消/deadline 判定统一走
  `run_control`（取消优先于超时），尾段退出时经 `try...finally` 清除 `RecoveryWindow`。
- **首计划飞行退休（B2/S6）**：`first_plan_flight` 的 Python/CLI 参数、内部
  `first_plan_flight_value`、专属补飞分支、`SimComponent.advance_ball` 与
  `exp23_nofreeze` 当前注册均已退出。旧保存配置中缺省/`None`/严格 `False` 会被
  规范化移除，`True`/映射/其他结构显式拒绝；旧 Python/CLI 参数按正常参数错误失败。
  `first_plan_flight` 仅作为**证据相位名**保留，由执行组件 `begin_execution_phase(
  timed_serving=True)` 在 timed 路径声明，不是可执行模式。
- **首 Tube**：普通路径仍在构造时传 `initial_hitting_tube`；timed 路径先以 `None` 构造，
  首响应被接纳后经 `install_initial_hitting_tube(tube)` 一次性安装（ignored 不安装；
  首次显式 `None` 也计一次交付；重复安装或构造已提供非空 Tube 时覆盖会 `RuntimeError`），
  随后 `enable_timed_phase_contract()`。
- **保留的 copy（有真实隔离责任，不是新通道）**：`PlanResult` 控制序列到 MPC 的安装 copy、
  `MPCStepResult` 旧诊断字段 copy、`U_buffer` 行到 `u_cmd` 的 copy、异步请求 `submit` 的
  隔离 deepcopy、历史/热启动/refiner 预测环境的复制均不变；“零复制”只指新目标交接不复制
  ndarray 数据，**不代表整回合零分配**。本批未做性能测量，不得据此声称实时或加速。
- **冻结行为**：`_p_hit`/`n_des` 安装后只读，任何 MPC 内部原地写会 `ValueError`；
  旧消费者 `SimComponent`、`hit_point_refiner` 均只读。
- **同名 k_hit 语义不同**：`MPCStepResult.k_hit`/`phase` 仍是遥测/相位口径
  （随挥时 `k_hit=0` 只表示相位），`ExecutionTarget.k_hit` 是执行窗口（触发随挥那一步仍为
  触发前窗口，如 7）；该执行窗口在正常消费分支先递减再发布，初始/随挥/恢复等分支保留
  当前窗口，不是每步都递减的倒计时，也不等同于安全速度豁免预算；普通 done 当轮一次
  hold、timed done 不补步的次数语义保持；未接纳计划返回 `None`，不拿 0/99 伪装窗口。

验证入口：`tests/test_mpc_controller.py::TestExecutionTargetContract`（7→6、随挥 0/7、
只读共享、替换/reset、hook copy、stop 后快照）、
`tests/test_timing_r2_component_evidence.py::test_prepared_target_is_shared_without_controller`、
`tests/test_episode_runner.py::test_runner_prepares_before_filter_after_post_plan_hook`。

## 异步重规划结果契约（B4/S10；B-001/B-002/B-007/B-008）

`async_mode=True` 时，后台线程算出的结果必须经代际与前缀校验才能成为控制事实；
B4 把这条边界固化为下列可观测契约（由 `tests/test_async_plan_generation.py`
钉住；生产侧 `src/ilqt/async_replanner.py`，
消费侧 `src/ilqt/mpc_controller.py` 的 `_apply_async_result()`）：

- **代际标记**：`AsyncReplanner.start()` 每成功启动一代就把 `generation` 加一；
  `submit()` 在锁内把 `PlanRequest.generation` 写为当前代际，后台线程发布结果前
  再校验一次。`stop()` 等待线程退出（默认 join 5s），超时则保留线程引用并置
  `stop_timed_out=True`（记 error 日志）；此时 `start()` 显式抛
  `RuntimeError("上一代规划线程尚未退出，拒绝启动新代")`——不允许两代规划线程
  叠加，也不把「线程没退出」误报为已停止。
- **迟到/跨代结果丢弃**：发布前代际不符的结果直接丢弃并记
  `ASYNC_DISCARD generation=...`；`MPCController` 侧代际不符返回 `ignored`
  （`ASYNC_IGNORE ... reason=generation`），不写控制缓冲、不推进 `k_hit`。
- **1..N 非空有效前缀**：异步结果按 `elapsed = step - request_step` 平移后，只接受
  非空有效前缀（远段 JT 的 `U_mpc_full` horizon 可为 `2 × replan_interval`，
  `U_buffer` 仍取前 `replan_interval` 行）。下列情况一律拒绝
  并显式记录原因码，不静默接受：`request_step`/`physical_step` 缺失或非法
  （`request_step`），以及 `plan_timing.remaining_plan_window` 的统一判定
  `negative_elapsed` → `negative_elapsed`、源为空/耗尽 → `overrun`、
  `elapsed >= k_hit_new` → `k_hit`。接受长度取
  `replan_interval × {6,4,2,1}` 中可满足的最大档（不足一档取整段），真实长度记录在
  `MPCController.async_prefix_len`；长度不足 `2 × replan_interval` 时置内部「短前缀」
  标志，下一步的 `need_replan` 即被触发——**缓冲耗尽前就发起重规划**。应用成功时
  `k_hit = max(1, k_hit_new - elapsed)`，并记 `ASYNC_APPLY ... prefix=... short=...`。
- **规划终止可见**：`PlanResult.outcome ∈ {ok, degraded, unreachable, error}`。
  `degraded`（`solver_ok=False`）仍走既有 JT fallback，不终止；`error`
  （规划线程异常，`failure_reason="planner_exception"`）与 `unreachable`
  （球不可达，`failure_reason="ball_unreachable"`）通过 `info.plan_outcome` 暴露，`step()` 立即返回 `phase="done"` 的保持控制；
  **最终** `planning_failed` / `planner_error` 键由 `EpisodeRunner` 既有失败锁存与结果
  汇总输出（D4：键/文本/优先级不变），`SimComponent.get_metrics()` 只报自身物理指标、
  不再重复汇总规划失败；失败经 `execution_outcome`/`failure_reason` 进入产物，
  不被当成正常完成。
- **球输入溯源随结果与计划台账保留（R3-02）**：`PlanResult` 新增
  `ball_sample_id` / `ball_observed_at` / `ball_state_at` / `ball_source`
  四个溯源标量；`carry_ball_provenance(source, result)` 是唯一复制点，在
  `do_replan` 创建结果时、异步 worker 异常结果、`DelayedReplanMode` 异常结果
  三处从 `PlanRequest`/暂存请求复制同一份事实（只搬运不可变标量，不做数值
  换算、不镜像 p/v、不新增 `request_log`）。`MPCController._record_plan_attempt`
  与 `_accept_plan` 把同名字段写入既有 `ObjectiveEvidenceRecorder` 的
  attempt/accept 记录；缺省/真值路径保持 `None`（unknown），其他记录键语义不变。
- **refine 建议仅遥测**：`refiner` 输出的击球点/时刻只写入
  `MPCController.refine_suggestion` 属性与 `REFINE_SUGGEST` 日志；**不得**覆写
  `_p_hit/_k_hit/_v_ball_hit/_n_des` 等控制事实或控制缓冲。下一次
  `_build_replan_request` 的 `p_hit_current` / `k_hit_current` 仍取本次已求解结果；
  自动采纳 refine 建议不在本批范围；S1 起 `_p_hit`/`_n_des` 安装后置只读，refine 路径只读消费、不能写回。R4-02 起 refiner 在
  `clone_prediction_environment(env)` 的独立模型/MjData 副本上执行 IK 与
  轨迹预测，live 执行环境、模型动态数组、雅可比缓存与观测状态均只读；
  返回建议只含 `p_hit/k_hit`，不保留任何预测侧物理副作用。
- **力矩制动/保持的重力前馈与稳定隐式离散**：`execution_physics.gravity_feedforward`
  用独立 MjData 的 `mj_forward → qfrc_bias` 取臂关节广义重力 `g(q)`，作为连续时间
  阻尼制动（历史力矩阻尼系数 `-20*qdot`，单位 N·m·s/rad）与尾段保持阻尼（历史
  `-10*qdot`，原式 `100*(q_hold-q)-10*qdot` 的 `q_hold` 即当前关节角、P 项恒零）的
  模型前馈。真实模型下 `execution_physics.discrete_damping_control` 保持**同一阻尼
  系数 k、同一模型与 dt**，把原连续律按隐式 Euler 离散：
  `(M + dt*K) qdot_next = M qdot + dt*(f - b)`（`K=k*I`；`b` 为同一执行模型的
  带速度广义偏置；`b-f` 是显式预测项的偏置残差，默认 `f=g(q)` 时即科氏/离心项
  `C qdot`），再施加 `tau = f - K qdot_next` 并按 actuator gear/gain（`S`）映射为
  ctrl；其中 `f = S*g_ctrl` 是**关节空间力矩**（`g_ctrl` 才是注入策略的控制空间
  补偿；默认 `f = g(q)` 为内部模型重力）。显式离散阻尼在低惯量腕关节上会出现
  `I - k*dt*M^{-1}` 特征值 |λ|>1、扭矩饱和极限环与关节漂移。隐式格式的稳定性
  只针对**该阻尼子问题**：当前状态冻结质量阵、`K=k*I`、无显式耦合项进入、
  执行器未饱和、严格按上式隐式求解时，离散特征值 `m_i/(m_i+dt*k)`（`m_i>0` 为
  冻结质量阵特征值）在任意正 dt 下均位于单位圆内、形式稳定；质量阵/耦合进入
  离散动力学，dt→0 严格回到 `-k*qdot+f`（默认 `f=g(q)` 即原连续律 `-k*qdot+g`），
  且施加力矩只保留原重力项、不显式
  抵消科氏/离心项。全机器人闭环/执行路径仍含以偏置差形式进入显式预测项、
  施加力矩不抵消的科氏/离心项，以及关节非线性、控制/力矩饱和与执行器积分器，
  故该结论**不等于**全系统任意 dt 稳定；已验范围是 B1R2 的冻结模型、单位
  N·m·s/rad、`dt=0.005 s`、900 步主段预算与
  `tests/test_braking_discrete_stability.py` 的对应断言，未做任意 dt 的全系统实验。
  静止 `qdot=0` 且默认 `f=g(q)` 时退化为 `tau=f=g`（与重力前馈一致），默认静止
  保持行为不变；注入补偿不等于模型重力时上式一般非零，不声称静止保持。位置模式
  由执行器伺服自身抗重力，不重复补偿。该单一实现
  同时服务执行层安全滤波（紧急制动与有限恢复续段）、候选准入初值修复、策略停止
  制动与实际击打后保持段，不修改原阻尼系数/预算/阈值；未绑定真实模型的轻量替身
  仍走原显式公式。
- **击球时刻 guard 参考 request**：`replan_core` 的击球时刻候选保护（B-008）仅在
  `not request.is_first_plan` 时生效，参考值取 `request.k_hit_current`（>0 时），否则
  取本次 `k_hit_new`，钳到 `max(1, k_hit_ref - config.replan_interval)`；
  `config.replan_interval` 语义不变。

## 感知与噪声（规划层上游输入）

规划层消费的球状态来自感知/噪声模块，三者关系如下：

1. **真值层**：`src/sim/rm65_env.py` 的 MuJoCo 球状态。
2. **噪声注入**：`src/utils/noise.py` 的纯函数
   - `add_observation_noise(ball_pos, ball_vel, rng, pos_std=0.0, vel_std=0.0, pos_std_xyz=None, vel_std_xyz=None)`：
     标量 std 与 per-axis std 两种模式，per-axis 优先；Z 坐标下限 0.01 m 防止球落到地下；
     零均值高斯、独立同分布、seed 可复现、不修改输入数组。
   - `add_torque_noise(...)`、`randomize_init_q(...)`。
   - 未建模的二阶效应（位置/速度相关、距离相关 std、速度裁剪）经评估暂不修复。
   - `tests/test_noise.py` 当前收集 17 项（2026-11-21 实测），覆盖上述纯函数。
3. **估计层（显式时间 KF）**：`src/perception/ball_estimator.py` 的 6D 线性卡尔曼滤波
   （状态 `[px, py, pz, vx, vy, vz]`，匀速 + 重力过程模型，`H = I₆`，per-axis R 矩阵）。
   时间由调用方显式给出：`update(z_pos, z_vel, *, observed_at)` 接纳观测，首次完整估计
   固定参考原点 `origin_time`；离散过程噪声 `Q0` 按参考间隔 `dt` 只在
   `origin + k·dt` 格点上累积（区间 `(t0, t1]` 的 Q 为该格点集合的和，不规则间隔同样
   成立）。`estimate_at(state_at)` 只读投影，不推进后验、不改噪声格点；接纳与查询共用
   同一个传播函数。不存在墙钟差 `perf_counter()`、私有 `_last_update_time`、隐式查询
   更新或持久 `predict_only` 状态。
4. **观测门控**：`src/perception/ball_obs_gate.py::BallObservationGate` 负责一次加噪/接纳
   与纯查询：`observe(BallObservation)`（同一来源同一身份重复样本去重，不重复消耗噪声、
   不二次融合）与 `estimate_at(state_at) -> BallEstimate | None`；
   `src/perception/types.py` 定义冻结数据 `BallObservation`（`sample_id`/`observed_at`/
   `position`/可选 `velocity`/`velocity_source`）与 `BallEstimate`（`sample_id`/
   `observed_at`/`state_at`/`position`/`velocity`/`source`），由 `src.perception`
   同对象导出。
5. **消费层**：仿真侧 `src/ilqt/components/sim_perception.py::SimPerception` 实现
   `PerceptionComponent.observe(step, *, now)` 与 `get_ball_estimate(step, *, state_at)`
   （仿真传感器为"真值 + 观测噪声"的等效测量：每个物理边界采样位置与速度并标记
   `velocity_source="measured"`；真实 `BallPerceiver` 只有位置，速度由门控按实测 Δt
   差分并标记 `difference`；查询纯读）；V12 在
   `src/sim/episode/assembly.py` 按配置组装 `BallObservationGate`（噪声/`obs_use_kf`/RNG
   沿 `world.rng`），感知模式在 `prepare_episode_world` 后只 reset 一次并接纳首帧，目标、
   首请求与执行初态共用同一 `BallEstimate` 快照；真机侧 `src/real/ball_perceiver.py`
   必须由调用方显式声明 `device_time_offset` 与 `position_frame`（模拟/在线入口分别声明），
   未知时间或坐标映射时不初始化估计器、不送规划（`estimate_at` 返回 None 并带原因），
   `PerceptionComponent` 可声明只读属性 `estimates_from_observations`（缺省 True，
  真值提供者 `SimPerception` 返回 False），供 `EpisodeRunner.run` 按实际读取到的
  非 None 快照判定估计模式；判定不再探测控制器方法签名，`MPCController.start/step`
  的现行关键字合同（`ball_estimate=`）由调用方直接传递。
  `run(..., initial_ball_estimate=..., ball_state_at_offset=...)`
  以显式时域接入首快照，请求/首估计的四溯源标量与 timed 就绪事实见
  [src/sim/episode/README.md 球输入与时序合同](../sim/episode/README.md#球输入与时序合同s1s4)。
  `RM65Env` 不再内置估计器/预处理器：
   `estimator_config`/`estimator`/`preprocessor` 注入与 `observe()` 已退出，
   `get_ball_state()` 为纯真值（历史 `dt` 时序陷阱由显式时刻合同消灭，不再有调用方
   强制写 `_last_update_time`；旧 exp8 结论仍以带日期报告为准）。
6. **读取时刻与首读一次（R3 修订）**：`EpisodeRunner.run(..., now_provider=...)`
   可传入"本次球读取的真实当前时刻"提供者；真实入口绑定一次 `time.monotonic`，
   使首快照与随后每个物理边界的 `observe`/查询都使用同一真实时钟读数，仿真/真值
   缺省仍按发球基准 + 物理步号的时域换算（provider 返回非有限时刻时显式拒绝查询）。
   普通回合首个物理边界只 `observe`/查询一次：同一读取结果既用于估计能力判定，
   也直接作为初始球状态/首快照，探测失败不再二次采样。`W=None` 未发球终态的
   `timing_initial_estimate.unavailable_reason`：位置-only 预热/无后验
   （`velocity_warming_up`/`no_observation`/无原因）仍归
   `initial_estimate_requires_serving`，传感器未运行、时间映射未知等真实原因沿
   适配边界原样透传，不伪装成可由发球解决。

**感知数据流**：仿真真值 → 观测采样与噪声（`BallObservationGate`）→ 显式时间 KF
（`BallEstimator`）→ `BallEstimate` → 规划消费（`MPCController` 的球状态输入与
`PlanRequest` 的 `ball_sample_id`/`ball_observed_at`/`ball_state_at`/`ball_source` 溯源）。
感知链路测试：`tests/test_ball_estimator.py`、`tests/test_ball_obs_gate.py`、
`tests/test_estimator_pipeline.py`、`tests/test_sim_components.py`、
`tests/test_ball_sensor.py`、`tests/test_perception_timed_start.py`。

## 球轨迹预测与击打点

- `src/ilqt/ball_predictor.py`：解析抛物线预测（忽略空气阻力），`predict(n_steps)` 用
  `p = p0 + v·t + ½g·t²`、`v = v0 + g·t` 逐步推进，并处理与地面的弹跳（恢复系数来自
  `src/robot/constants.py`）；纯数学、无 MuJoCo 依赖，R1D 规划环境用它维护虚拟球。
- 击打点搜索在 `src/tennis/hitting.py`：`find_hitting_point` 在剩余 horizon 内遍历候选，
  以工作空间半径、球高 > 0.3 m、纵向窗口 `-0.60 < dz < 0.55` 等条件过滤并评分；
  Tube 侧的候选窗口由 `src/ilqt/tube_builder.py::search_hit_window` /
  `build_hitting_tube` 生成。
- `--serve-box` 发球随机范围：X 全长 8.0 m、Y 全长 0.2 m、Z 全长 0.3 m（Y 方向距离 8.0 m，
  见 `scripts/rm65_mpc_v12.py` 的 `--serve-*` 参数），即历史文档所述「8 m×0.2 m×0.3 m」。
- 预测结果网格：`predict_from(p0, v0, n_steps)` 保留原签名，结果时刻为调用方给定的
  `state_at + (1..N)·prediction_dt`（预测模型本身无墙钟，基准时刻由调用方给出）。
- 击打步约定（S3）：`find_hitting_point_physics` 返回 1-based 局部步 `k_hit`；感知模式下
  目标以 `BallEstimate.position/velocity` 为局部原点、期限为 `total_horizon − origin_step`，
  候选窗口 `search_hit_window(..., current_step=0)` 仍在局部坐标内，绝对步只在
  `EpisodeTargetPreparation.k_hit_absolute = origin_step + k_hit_total` 换算一次；
  真值路径保持原全期限与 `origin_step=0`，逐位不变。

## PlanningEnv（真机规划计算环境）

`src/ilqt/planning_env.py::PlanningEnv` 是 MPC 的 MuJoCo 纯计算环境，不接触真机硬件：

- 与 `RM65Env` 的区别：无球物理、无左臂 PD、无估计器/预处理、初始化即禁用全部 MuJoCo 碰撞
  （碰撞由控制器固件负责）。
- 维度：`NQ=6 / NX=12 / NU=6`；`BALL_QPOS_START=6`、`BALL_QVEL_START=6` 仅为兼容常量，无实际球。
- 实现 `RobotEnv` Protocol 的核心能力：FK、Jacobian、`step_from_state`、`solve_ik`，
  另有 `get_ee_pos/get_ee_vel/get_ee_angular_vel/get_ee_jacp/get_ee_jacr/get_ee_normal`。
- 支持力矩/位置两种模式：`configure_actuator_mode("torque")` 恢复原始执行器参数并清
  `qfrc_applied`；`configure_actuator_mode("position", kp, kd)` 切换为 MuJoCo `mjBIAS_AFFINE`
  PD 执行器（`biasprm = [0, -kp, -kd]`）且默认启用前馈。真机部署里由
  `src/sim/v12_robot_adapter.py` / `src/real/` 侧按配置选择模式。
- `tests/test_planning_env.py` 与 `tests/test_planning_env_ball.py` 当前合计收集 12 项
  （2026-11-21 实测）。

## 依赖与不变量

- 依赖方向：`scripts/` → `src.ilqt` / `src.sim`；`src.ilqt` 内部 → `src.dynamics` →
  `src.robot`；`src/` 不得 import `scripts/`。
- **横向依赖如实说明**：`src/ilqt` 并非纯单向——`async_replanner.py` 顶层 import
  `src.sim.rm65_env`，`profile_planning_env.py` 依赖 `src.sim.bound_robot_env`，
  `components/sim_component.py` 依赖 `src.sim.replay`，`components/predictive_safety.py`
  与 `tube_builder.py` 依赖 `src.tennis`。这些是目前真实存在的耦合，尚未清理。
- `src/ilqt/__init__.py` 为空：import 期不加载模型、不启动仿真、不写文件。
- 求解器/代价/环境按 `env.NX/NQ/NU` 取维度，不在模块内硬编码 6/12；解析线性化仍依赖
  RM65 前缀布局假设，非前缀环境（R1D）由 `build_solver` 强制走有限差分路径。
- 统一目标合同：`src/ilqt/objectives/` 提供 `PlanningObjective`（纯计值/导数，不依赖环境与
  求解器）、`ControlDifferencePenalty`（整条控制序列差分 ½Σ(u_k-u_{k-1})ᵀW_k(u_k-u_{k-1})）、
  转移惩罚协议与 `SolverReadyProblem`。`prepare` 在启用控制记忆时把 `z=[x,p]` 增广，并输出
  离散增广动力学 `Abar=[[A,0],[0,0]]`、`Bbar=[[B],[I]]`、`p0=0`、`p(k+1)=u_k`；不启用时
  维度保持不变。能力声明 `requirements(horizon)` 给出 `needs_control_augmentation`、
  `needs_full_fd`、`supports_cpp` 与 `curvature_contract`（自定义目标默认 `general_symmetric`）。
- `src/ilqt/solver.py`（Python）与 `src/cpp/solver_cpp.py`（C++ 同类实现）是同一接口的两套
  实现，由 `build_solver` 按 `backend` 选择：绑定 `objective` 时必须显式给出 `horizon`，
  否则 `ValueError`。目标路径只有同时满足「无控制增广、无转移/full FD、声明
  `psd_local_model`」的局部目标才可进入原 C++ 内核；`general_symmetric` 目标 `auto` 整次
  走 Python，显式 `backend="cpp"` 在内核前拒绝。C++ 包装每轮先线性化，再对阶段联合 Hessian
  `[[lxx,luxᵀ],[lux,luu]]` 与终端 Hessian 做 PSD 认证（容差 `1e-12·max(1,‖H‖₂)`）；舍入级
  负特征值投影到零并记录修正范数，显著负曲率在内核前拒绝。Python 后向对每步
  `Q_uu+mu·I` 做 Cholesky，失败时同迭代增 `mu` 并重做整趟后向（`mu∈[mu_min,mu_max]`），
  计值与下降判断始终使用原目标。
- 求解状态：`solve_few_iters` 第 4 个返回值与 `last_solve_diagnostics.usable` 表示「存在有效
  候选轨迹」（动力学一致、成本有限、命令在范围内、通过本次启用的前向有效性检查），**不等价
  于 `converged`**。`converged` 仅表示数值驻点/停止条件：整条控制序列约化梯度的盒内投影
  `‖V-clip(V-eta·gV,0,1)‖∞/eta` 小于容差（按命令盒宽归一化，不除以总成本；固定分量不参与）。
  快速/解析近似模型上的小梯度记为 `model_stationary`，不宣称完整目标收敛。下降基线只取
  有效轨迹：不可行初值不用于拒绝有效候选；无有效基线时首个有效候选建立基线并记
  `acceptance_reason="feasibility_initialization"`，此后要求严格下降。`limits=None` 只代表
  命令盒与求解器内部检查，不等于完整安全验收。
- **候选执行安全准入（B2-continuation / I1）**：`do_replan` 从 B2 起接受
  keyword-only `candidate_validator=(X,U)->str`，`build_solver` 把它透传给
  `ILQTSolver`/`CppILQTSolver`；求解器对名义轨迹、每个 alpha 候选与最终返回都调用
  同一回调，拒绝的候选不评估成本、不建立下降基线。生产 `assemble_episode` 注入
  `src.sim.episode.execution_safety.ExecutionSafetyFacts.validate_trajectory`，使规划
  接受的前缀在真实执行约束（含 X 墙/保护对/TCP）下复核；未注入
  `candidate_validator=None` 表示调用方不要求执行层准入（不做任何执行约束复核），
  不是“回退到保守检查”；直接 API 调用方必须自行声明该能力边界。回调不得修改 live 执行器或规划环境状态。
- **可行初值修复（B3 / C）**：`do_replan`/`build_solver` 另接受 keyword-only
  `candidate_initializer=(x0,U)->U|None`；当名义初值被执行安全准入拒绝时，
  求解器调用它生成可行初始猜测（生产为 `ExecutionSafetyFacts.repair_initial_sequence`：
  对失败步用原制动律重验），再重新 rollout/计值，仍受原优化预算与完整硬约束约束。
  该入口只修初值，不改变目标、权重、阈值或预算，也不把执行滤波后的 U 冒充候选。
- 边界差分：`linearize_dynamics` 在环境暴露 `control_range` 时按可行 stencil 选步长——内点
  用中心差分；距边界不足 `eps` 时用二阶内向单侧差分并限制 h，使两个采样点都在盒内；
  `lo==hi` 的固定控制分量 `B=0` 且不采样。位置 PD 执行器内部饱和切换点不承诺唯一导数，
  只测两侧定义与有限性；外层边界感知不消除内部非光滑。
- `src/ilqt/objectives/tennis.py::assemble_tennis_local_cost` 是 Tube/Softmin 的唯一生产装配
  入口（目标工厂 `build_objective` 调用；`replan_core` 经目标工厂间接使用）：击球终端
  显式声明为 `hit_term`（不再用 `hasattr(p_hit)` 猜角色），额外终端项四消融模式全部保留；
  softmin 仅替换候选化击球终端，
  不重复计击球项；β/候选权重/候选点非有限在构造期显式失败。
  本目录没有复制实现式的兼容 facade；`robot_parameters.py` 是 RM65 旧参数适配器。

## 限制

- 规划耗时属**离线仿真**量级，不得称实时；V12 固定案例的规划墙钟见
  [R1D×V12 使用文档](../../docs/r1d_v12_usage.md) 与带日期的实验报告。
- Tube 只在存在候选窗口且 `ablation_mode` 启用时参与代价（`horizon_full > 5` 且
  `search_hit_window` 成功）；走廊/softmin 由 `assemble_tennis_local_cost` 按消融模式显式
  组合（`none` / `tube_only` / `softmin_only` / `full`）。`TubeConfig` 的
  `Q_v_tube` / `Q_n_tube` 字段仍保留，但走廊只使用位置 hinge（见 `src/ilqt/tube_cost.py`）。
- 生产贯通：`do_replan` 统一经 `DefaultObjectiveFactory` 构建 `PlanningObjective`
  （无 Inputs 的直接调用只支持无外部输入的默认 `tennis_hit` 目标；参考目标等自定义
  目标必须由回合层 `prepare` 后传入 `objective_factory`/`objective_inputs`），每次规划按
  `requirements` 重新选择后端；规划期不再调用 `set_R_schedule`/`set_smoothness_scale`
  等运行时改评分接口。旧 `CompositeCost` 入口只保留显式适配：含 Q_du 时必须先
  `build_legacy_objective`，求解器不会静默丢弃控制差分项。`set_q_des_traj` /
  `set_midpoint_target` 已退役：任何调用都显式 `ValueError`；关节参考改用
  `cost.objective=tennis_joint_reference` 的 `reference_path`（绝对时序 N+1 文件）。
- 目标生命周期（T6）：`prepare` 每回合恰一次（锁定 dt/joint_names/actuator_mode 与全部静态
  评分参数），`__call__` 每次规划返回独占目标；`MPCController`/`AsyncReplanner` 创建时冻结
  配置与限位快照，异步 `submit` 深拷贝动态请求；`far_plan_policy`（默认 `jt` 捷径，`optimize`
  才真实求解）与 `solver_step_policy`（默认 `line_search`，`fixed` 时仍按真实成本计值）由通用
  规划层处理，并写入 `PlanResult` 与 `MPCStepResult.info`。
- 关节参考目标（T7）：`load_joint_reference` 在 `prepare` 期一次读取 bytes+sha256 并冻结进
  `ObjectiveInputs.sources`；`window(start_step, horizon, dt, joint_names)` 按绝对回合步切片、
  不插值/不补帧；同回合源文件变化不影响已冻结快照，新回合重新读取。回合结果把加载时快照
  转为中性 `ArtifactInputSnapshot`（role/sha256/raw_bytes/相对路径，不含源路径）交 artifacts
  写盘，源文件删除后仍可从产物重建。
- 异步重规划（`async_replanner.py`）：V12 默认 `async_mode=False`（同步）。R1D 的异步是
  显式支持路径，条件是同时 `async_mode=True` 且注入独立的 `planning_env_factory`
  （`MPCController.__init__`（`src/ilqt/mpc_controller.py`）；绑定环境开异步却未注入工厂
  会显式 `ValueError`，不静默改同步；装配侧 `assemble_episode`
  （`src/sim/episode/assembly.py`）注入 bundle 工厂）。RM65 等声明
  `build_planning_env` 能力的非绑定环境在无工厂时走同一能力入口派生规划专用模型
  （`RM65Env.build_planning_env`，规划 contact-mode、球—臂 pair 删除），不再回退执行模型；
  没有该能力的其它环境类保持既有构造签名。
  `tests/test_r1d_async_replanner.py` 与
  `tests/test_planning_contact_contract.py` 覆盖这些路径；结果契约（代际标记、1..N 有效前缀、
  终止可见性、refine 仅遥测）见「异步重规划结果契约（B4/S10）」。
- 软 deadline 与失败生命周期在回合层（`EpisodeRunner.run(deadline_monotonic=...)`），
  不在规划线程内硬停求解器；协作检查点由 `run_control` 原语统一判定。见
  [src/sim/episode/README.md §B4](../sim/episode/README.md#b4-失败生命周期与软-deadlines11c-002e-101)。
- RM65 专属策略：`fix_joint5`、后摆 warm-start、关节 1 额外 R 退火；在绑定/R1D 环境上会被
  显式拒绝或走均匀退火。
- 姿态/力矩相关量以 `src/robot/rm65_model.xml` 与运行参数 YAML 为准；未知硬件值保持 null，
  仿真 provisional 值不得转述为真机权威。

## 验证入口

除非特别说明，下列测试只做静态收集/离线运行，不触发真机、DDS 或批量仿真：

- 求解器/MPC/重规划：`tests/test_mpc.py`、`tests/test_replan_core.py`、
  `tests/test_mpc_controller.py`、`tests/test_episode_runner.py`、
  `tests/test_solver_backend_selection.py`、`tests/test_task2_replan_config_elimination.py`。
- 执行目标交接（B1/S1–S2）：`tests/test_mpc_controller.py::TestExecutionTargetContract`、
  `tests/test_episode_runner.py`（hook 前捕获目标、prepare 先于 safety filter）、
  `tests/test_timing_r2_component_evidence.py`（prepared 目标共享只读、旧准备不可授权）。
- 热启动来源/绝对时间窗口：`tests/test_warm_start.py`。
- 异步规划生命周期：`tests/test_async_plan_generation.py`（代际/迟到丢弃/1..N 前缀/终止可见/
  refine 仅遥测/击球时刻 guard 参考 request）。
- 代价与 Tube：`tests/test_composite_cost.py`、`tests/test_cost_terms.py`、
  `tests/test_cost_protocol.py`、`tests/test_cost_regression.py`。
- 规划环境与策略：`tests/test_planning_env.py`、`tests/test_planning_env_ball.py`、
  `tests/test_mpc_helpers.py`、`tests/test_replan_mode.py`、`tests/test_actuator_modes.py`。
- 多机器人回归：`tests/test_multi_robot_cost.py`、`tests/test_multi_robot_linearize.py`、
  `tests/test_multi_robot_mpc.py`、`tests/test_multi_robot_safety.py`、
  `tests/test_r1d_async_replanner.py`、`tests/test_r1d_closed_loop.py`。
- 统一目标合同与生产装配：`tests/test_planning_objective.py`、
  `tests/test_production_terms.py`、`tests/test_transition_objective.py`、
  `tests/test_objective_factory.py`、`tests/test_joint_reference_objective.py`。
- 目标工厂两阶段管线（生产入口/生命周期/参考目标）：`tests/test_objective_pipeline.py`、
  `tests/test_async_submit_uses_episode_inputs.py`、`tests/test_configuration_objective_shell.py`。
- 求解状态与共享诊断：`tests/test_control_difference_solver.py`、
  `tests/test_solver_numerical_contract.py`、`tests/test_solver_diagnostics_coverage.py`、
  `tests/test_solver_cpp_diagnostics.py`、`tests/test_augmented_rollout_fd.py`。
- 回合目标接线与产物快照：`tests/test_episode_objective_wiring.py`、
  `tests/test_episode_artifacts.py`、`tests/test_artifact_generation_binding.py`、
  `tests/test_artifact_dependency_direction.py`。
- 感知/噪声：`tests/test_noise.py`、`tests/test_ball_estimator.py`、
  `tests/test_ball_obs_gate.py`、`tests/test_estimator_pipeline.py`、
  `tests/test_sim_components.py`、`tests/test_ball_sensor.py`、
  `tests/test_perception_timed_start.py`。

只读收集示例（先确认无 conftest 副作用）：本仓库 `tests/` 无 `conftest.py`，可在 conda
环境 `mujoco_tennis` 下执行
`python -m pytest --collect-only -q tests/test_planning_env.py tests/test_ball_estimator.py`。
