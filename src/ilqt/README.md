# src/ilqt/ — iLQR / MPC / Tube 规划计算层

> 本文件是 `src/ilqt/` 的模块级索引与机制入口。精确公式、参数与历史勘误见
> [MPC+iLQR 核心机制](../../docs/rm65_mpc_ilqr_core.md)；
> 现行 V12 管线架构见 [架构与算法详解](../../docs/architecture_and_algorithm.md)；
> 旧版脚本的端到端流程见 [MPC+iLQR Pipeline](../../docs/rm65_mpc_ilqr_pipeline.md)。
> 机器人描述与模型文件事实来源见 [src/robot/README.md](../robot/README.md) 与
> `src/robot/rm65_model.xml`。

## 何时读

- 修改 iLQR 求解器、代价项、MPC 重规划、Tube 走廊、安全滤波或规划环境时。
- 排查「规划结果不符合预期」类问题：先确认是求解器/代价（本目录）还是执行环境/配置（`src/sim/`）。
- 给 R1D 等非 RM65 机器人接入规划层时：本目录已按环境维数与 `RobotEnv` Protocol 解耦，
  但部分策略（`fix_joint5`、后摆、关节 1 额外 R 退火）仍是 RM65 专属，见「限制」。

## 职责

| 模块 | 职责 |
|------|------|
| `solver.py` | iLQR 后向-前向迭代主循环（`ILQTSolver.solve` / `solve_few_iters`）+ `build_solver` 后端工厂 |
| `cost.py` | `CompositeCost` 聚合器、`FKContext`、`build_production_cost` 生产代价工厂、权重更新接口 |
| `cost_terms.py` | 独立代价项：`ControlEffortTerm` / `SmoothnessTerm` / `QdotLimitTerm` / `TcpSoftTerm` / `TerminalHitTerm` / `JointLimitTerm` |
| `utils.py` | 增益计算、前向传递与线搜索、约束检查、`apply_control_beta` |
| `robot_limits.py` | 关节位置/速度/加速度/力矩约束与安全滤波（`RobotLimits`、`strict_braking_check`） |
| `replan_core.py` | 单次重规划 `do_replan`：击打点/权重调度/迭代策略/求解/结果封装 |
| `mpc_controller.py` | `MPCController` 可组合规划模块（策略注入）+ `MPCConfig` / `MPCStepResult` |
| `episode_runner.py` | `EpisodeRunner` 通用回合管线（4 组件 + 5 hook 插入点） |
| `run_control.py` | 协作式执行控制原语：绝对 monotonic deadline、取消令牌协议/实现与检查函数（runner、首飞推进、post_hit、recovery 共用；取消优先于超时；不持有执行状态） |
| `step_context.py` / `strategy_config.py` | hook 间上下文容器 / 策略注入容器（None → 默认实现） |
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
from src.ilqt.cost import CompositeCost, build_production_cost
from src.ilqt.cost_terms import TerminalHitTerm
# 单次重规划与 MPC
from src.ilqt.replan_core import do_replan
from src.ilqt.mpc_controller import MPCController, MPCConfig, MPCStepResult
# 异步重规划结果契约（generation/outcome/前缀校验见下文「异步重规划结果契约」）
from src.ilqt.async_replanner import AsyncReplanner, PlanRequest, PlanResult
# 回合管线
from src.ilqt.episode_runner import EpisodeRunner
from src.ilqt.step_context import StepContext
# 规划环境
from src.ilqt.planning_env import PlanningEnv
from src.ilqt.profile_planning_env import ProfilePlanningEnv
# 安全与约束
from src.ilqt.robot_limits import RobotLimits, strict_braking_check
# Tube
from src.ilqt.tube_types import TubeConfig, HitWindow, HittingTube, BallTrajectoryTube
from src.ilqt.tube_builder import build_hitting_tube, search_hit_window
from src.ilqt.tube_cost import TubeHittingCostWrapper
# 球预测
from src.ilqt.ball_predictor import BallPredictor
```

关键签名（以源码为准）：

```python
build_solver(*, env: RobotEnv | None = None,
             backend: Literal["auto", "python", "cpp"] = "auto",
             config: dict | None = None) -> Any

ILQTSolver(config: dict, use_analytical: bool = True,
           horizon_override: int | None = None)
solve_few_iters(env, cost_fn, x0, U_init, max_iter=3,
                skip_linesearch=True, limits=None, use_fast_lin=False)

build_production_cost(env, config, robot_limits, p_hit, v_hit, n_des,
                      Q_p_mat, Q_v_mat, *, cost_config: Mapping | None = None)

do_replan(request: PlanRequest, env_plan: "RobotEnv", state: ReplanState,
          config: "MPCConfig", robot_limits: "RobotLimits",
          solver: ILQTSolver) -> PlanResult

MPCController(env, config, robot_limits, strategies=None, *,
              planning_env_factory=None)
MPCController.start(ball_pos, ball_vel, arm_state) -> None
MPCController.step(ball_pos, ball_vel, arm_state) -> MPCStepResult
MPCController.stop() -> None

EpisodeRunner(mpc, perception, safety, executor, *, pre_plan_hooks=..., ...)
EpisodeRunner.run(max_steps=500, first_plan_flight=False)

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
              → cost.build_production_cost + cost_terms.*（含 tube_cost.TubeHittingCostWrapper）
      → src/ilqt/components/predictive_safety.PredictiveSafetyFilter
      → src/ilqt/robot_limits.RobotLimits
```

旧 `scripts/rm65_mpc_ilqr_5_5.py` 直接使用 `ILQTSolver` + `PlanningEnv` 的基线链路仍保留，
但其中大量数值是历史脚本口径，不能当作现行 V12 默认值（见核心机制文档的「历史口径」说明）。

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
  并显式记录原因码，不静默接受：`request_step` 缺失/为负（`request_step`）、
  `elapsed < 0`（`negative_elapsed`）、`elapsed >= len(U_mpc_full)`（`overrun`）、
  `elapsed >= k_hit_new`（`k_hit`）、平移后为空（`empty_prefix`）。接受长度取
  `replan_interval × {6,4,2,1}` 中可满足的最大档（不足一档取整段），真实长度记录在
  `MPCController.async_prefix_len`；长度不足 `2 × replan_interval` 时置内部「短前缀」
  标志，下一步的 `need_replan` 即被触发——**缓冲耗尽前就发起重规划**。应用成功时
  `k_hit = max(1, k_hit_new - elapsed)`，并记 `ASYNC_APPLY ... prefix=... short=...`。
- **规划终止可见**：`PlanResult.outcome ∈ {ok, degraded, unreachable, error}`。
  `degraded`（`solver_ok=False`）仍走既有 JT fallback，不终止；`error`
  （规划线程异常，`failure_reason="planner_exception"`）与 `unreachable`
  （球不可达，`failure_reason="ball_unreachable"`）被记为 `planning_failed` /
  `planning_error` / `ball_unreachable`，`step()` 立即返回 `phase="done"` 的保持控制
  （`info.plan_outcome` 带原因）；`SimComponent.get_metrics()` **仅**在失败时追加
  `planning_failed` / `planner_error` 键（正常路径键集逐字不变），失败经
  `execution_outcome`/`failure_reason` 进入产物，不被当成正常完成。
- **refine 建议仅遥测**：`refiner` 输出的击球点/时刻只写入
  `MPCController.refine_suggestion` 属性与 `REFINE_SUGGEST` 日志；**不得**覆写
  `_p_hit/_k_hit/_v_ball_hit/_n_des` 等控制事实或控制缓冲。下一次
  `_build_replan_request` 的 `p_hit_current` / `k_hit_current` 仍取本次已求解结果；
  自动采纳 refine 建议不在本批范围。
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
3. **滤波层**：`src/perception/ball_estimator.py` 的 6D 线性卡尔曼滤波
   （状态 `[px, py, pz, vx, vy, vz]`，匀速 + 重力过程模型，`H = I₆`，per-axis R 矩阵），
   与观测门控 `src/perception/ball_obs_gate.py` 配合。
4. **消费层**：V12 在 `src/sim/episode/assembly.py` 中按配置组装
   `BallObservationGate(freq, dt, noise_pos=..., noise_vel=..., kf=..., rng=...)`；
   `now` 默认 `obs_freq=0.0`、`obs_noise_pos=0.0`、`obs_noise_vel=0.0`、`obs_use_kf=False`，
   有噪声时观测频率自动取 `1/dt`。CLI 暴露 `--obs-freq`、`--obs-noise-pos`、
   `--obs-noise-vel`、`--obs-use-kf` 四个参数（`scripts/rm65_mpc_v12.py:232-235`），
   同时也可由 V12 任务配置覆盖。

`RM65Env` 的旧式零侵入入口仍然存在：`RM65Env(estimator_config={...})` 会把 dict 直接传给
`BallEstimator(self.dt, **estimator_config)`，键必须是 `pos_noise_std` / `vel_noise_std` /
`pos_noise_xyz` / `vel_noise_xyz` / `process_noise_*` 等；`{"enabled": True, "obs_pos_std": ...}`
**不是**该 API 的有效参数（历史文档中的示例有误），且 V12 管线不使用这条入口，而是使用上述
`BallObservationGate`。

**dt 时序陷阱（历史教训，已修正）**：`BallEstimator.update()` 默认用 `time.perf_counter()`
墙钟差作为预测 dt；exp8 期间发现仿真物理步长 5 ms 而墙钟约 20 ms 会引入约 66 mm 系统偏差。
当前规避方式按调用方区分：V12 仿真侧由 `BallObservationGate` 显式按固定 `dt` 调用；
真机 `src/real/ball_perceiver.py` 在每次 `update` 前强制
`_last_update_time = perf_counter() - dt_obs`。修复后 exp8 复测的偏差与结论必须引用带日期报告：
`docs/experiments/reports/2026-06-07_exp8_estimator_recovery.md`（v1）与
`docs/experiments/reports/2026-06-10_exp8_estimator_recovery_v2.md`（v2，10,000 runs：
off 模式 KF 与无 KF 逐位一致，low 噪声下 KF 相对恢复为 -4.6~-5.0 pp，Tube 无交互效应）。
旧 AGENTS 中「off+kf 52.2-52.6%、lo+kf +12~14pp」是 v1 数据，不能作为当前结论引用。

**三层感知架构**：仿真真值 → 噪声注入（`add_observation_noise` / `BallObservationGate`）
→ 感知滤波（`BallEstimator`）→ 规划消费（`MPCController` 的球状态输入）。
感知链路测试：`tests/test_ball_estimator.py`、`tests/test_estimator_pipeline.py`
（2026-11-21 `--collect-only` 各 22 项；旧 AGENTS 的「16 + 7」已过时）。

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
- `src/ilqt/solver.py`（Python）与 `src/cpp/solver_cpp.py`（C++ 同类实现）是同一接口的两套
  实现，由 `build_solver` 按 `backend` 选择（`solver.py:495-545`）：`python` 在兼容环境用
  解析线性化、非兼容环境强制 Python 有限差分；`cpp` 在环境不兼容、C++ 入口不可导入或扩展
  不可用时一律显式 `ValueError`，不静默回退；`auto` 在非兼容环境强制 Python 有限差分
  （不做导入尝试），兼容环境仅在 C++ 入口导入失败时回退 Python 类。
  本目录没有复制实现式的兼容 facade；`robot_parameters.py` 是 RM65 旧参数适配器。

## 限制

- 规划耗时属**离线仿真**量级，不得称实时；V12 固定案例的规划墙钟见
  [R1D×V12 使用文档](../../docs/r1d_v12_usage.md) 与带日期的实验报告。
- Tube 只在存在候选窗口且 `ablation_mode` 启用时参与代价（`horizon_full > 5` 且
  `search_hit_window` 成功）；`TubeConfig` 的 `Q_v_tube` / `Q_n_tube` 字段仍保留，
  但当前 v8 走廊只使用位置 hinge（见 `src/ilqt/tube_cost.py`）。
- 异步重规划（`async_replanner.py`）：V12 默认 `async_mode=False`（同步）。R1D 的异步是
  显式支持路径，条件是同时 `async_mode=True` 且注入独立的 `planning_env_factory`
  （`MPCController.__init__`（`src/ilqt/mpc_controller.py`）；绑定环境开异步却未注入工厂
  会显式 `ValueError`，不静默改同步；装配侧 `assemble_episode`
  （`src/sim/episode/assembly.py`）注入 bundle 工厂），
  `tests/test_r1d_async_replanner.py` 覆盖该路径；结果契约（代际标记、1..N 有效前缀、
  终止可见性、refine 仅遥测）见「异步重规划结果契约（B4/S10）」。
- 软 deadline 与失败生命周期在回合层（`EpisodeRunner.run(deadline_monotonic=...)`），
  不在规划线程内硬停求解器；见 [src/sim/episode/README.md §B4](../sim/episode/README.md#b4-失败生命周期与软-deadlines11c-002e-101)。
- RM65 专属策略：`fix_joint5`、后摆 warm-start、关节 1 额外 R 退火；在绑定/R1D 环境上会被
  显式拒绝或走均匀退火。
- 姿态/力矩相关量以 `src/robot/rm65_model.xml` 与运行参数 YAML 为准；未知硬件值保持 null，
  仿真 provisional 值不得转述为真机权威。

## 验证入口

除非特别说明，下列测试只做静态收集/离线运行，不触发真机、DDS 或批量仿真：

- 求解器/MPC/重规划：`tests/test_mpc.py`、`tests/test_replan_core.py`、
  `tests/test_mpc_controller.py`、`tests/test_episode_runner.py`、
  `tests/test_solver_backend_selection.py`、`tests/test_task2_replan_config_elimination.py`。
- 异步规划生命周期：`tests/test_async_plan_generation.py`（代际/迟到丢弃/1..N 前缀/终止可见/
  refine 仅遥测/击球时刻 guard 参考 request）。
- 代价与 Tube：`tests/test_composite_cost.py`、`tests/test_cost_terms.py`、
  `tests/test_cost_protocol.py`、`tests/test_cost_regression.py`。
- 规划环境与策略：`tests/test_planning_env.py`、`tests/test_planning_env_ball.py`、
  `tests/test_mpc_helpers.py`、`tests/test_replan_mode.py`、`tests/test_actuator_modes.py`。
- 多机器人回归：`tests/test_multi_robot_cost.py`、`tests/test_multi_robot_linearize.py`、
  `tests/test_multi_robot_mpc.py`、`tests/test_multi_robot_safety.py`、
  `tests/test_r1d_async_replanner.py`、`tests/test_r1d_closed_loop.py`。
- 感知/噪声：`tests/test_noise.py`、`tests/test_ball_estimator.py`、
  `tests/test_estimator_pipeline.py`。

只读收集示例（先确认无 conftest 副作用）：本仓库 `tests/` 无 `conftest.py`，可在 conda
环境 `mujoco_tennis` 下执行
`python -m pytest --collect-only -q tests/test_planning_env.py tests/test_ball_estimator.py`。
