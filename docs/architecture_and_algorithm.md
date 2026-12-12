# RM65 / R1D 共享击球系统：当前架构与历史参考

> 本文分两部分：**第 1 部分（§0）是现行 V12 架构**（`EpisodeRunner` 管线 +
> `MPCController` 策略化 + 可组合组件）；**第 2 部分（§1–§12）是旧版
> `rm65_mpc_tube_constraint_realtime.py` 的历史参考**，仅用于理解演进而非现状。
> 文中的“realtime”均指历史脚本名/旧实现术语，**不代表当前实时能力**；现行离线
> 管线耗时量级见 [R1D×V12 使用说明](r1d_v12_usage.md) 与核心机制文档。
> 现行核心机制（代价/求解器/Tube/安全滤波/执行器模式）以
> [MPC+iLQR 核心机制](rm65_mpc_ilqr_core.md) 与
> [src/ilqt/README.md](../src/ilqt/README.md) 为准。
>
> 阅读前请先看 §13「历史描述勘误（未实现项）」：旧文档中「不确定性管道」与
> 「Tube 三项走廊代价」等说法**当前代码未实现**，不要在新的写作/文档中引用。

## 何时读

- 想了解 V12 仿真链路的整体分层、模块职责与单步数据流；
- 对比 V11 与旧版脚本的设计差异，或查找旧算法（远段 JT、近段 iLQR、旧安全三层）的出处；
- 排障时判断问题属于管线编排（本文件 §0）、规划算法（核心机制文档）还是执行/配置层。

---

# 第 1 部分：现行 V12 管线架构（§0）

## §0 V12 EpisodeRunner 管线架构（当前版本）

现行入口：`scripts/rm65_mpc_v12.py`（同时是 RM65 与 R1D 的仿真入口）。
RM65 与 R1D 共用控制流程，由 `src.sim.robot_adapters` 按机体装配；机体配置、限位与真机实现分别维护。R1D 入门见[适配介绍](r1d_adaptation_overview.md)，调参进展见[调参指南](r1d_tuning_guide.md)。仿真接入不代表真机验收。

四层结构：

```
脚本/配置层     scripts/rm65_mpc_v12.py
                → src/sim/configuration/（解析 default→v5→mpc→CLI/V12 字面量）
                → src/sim/episode/（preparation → assembly → execution → results）
编排层          src/ilqt/episode_runner.py::EpisodeRunner
                （4 组件 + 5 hook 插入点；仿真时间步不等于墙钟实时周期）
规划层          src/ilqt/mpc_controller.py::MPCController（策略注入）
                → src/ilqt/replan_core.py::do_replan → ILQTSolver
计算/执行层     PlanningEnv / RM65Env / ProfileSimEnv + SimComponent + 安全滤波
```

### 职责边界与治理方向

以下为 2026-12-06 确认的职责划分，服务于 R1D 右臂真机击球及 RM65 必要支持。
它是后续修改的归属依据，不是逐框建包的要求，也不表示仿真与真机生命周期已经统一。
全局约束以 [AGENTS.md](../AGENTS.md#架构职责与治理约束) 为准。

```mermaid
flowchart TD
    A[任务入口与配置装配] --> O[回合编排：观察、规划、安全、执行、停止]
    O --> P["规划：MPC / 目标 / 求解器<br/>拥有计划与热启动状态"]
    P --> W["专用预测计算工作区<br/>FK / 动力学 / 候选状态"]
    O --> S[规划准入与执行检查]
    O --> X[执行接口]
    X --> M[MuJoCo 执行环境]
    X --> H[真机驱动与硬件保护]
    M --> V[观测与状态估计]
    H --> V
    V --> O
    O -. 生命周期记录 .-> E[执行记录与评价]
    X -. 发布与执行事实 .-> E
    V -. 带时刻的反馈 .-> E
```

实线表示调用或观测传递，虚线表示记录关系；图不表示线程划分、逐周期调度或所有后端都具备同一种确认机制。
执行端持有物理世界或设备反馈，预测端持有可修改的计算副本，规划端持有计划。
日志、数学工具与模型配置随各自职责维护，原“兼容层”收窄为接口适配；流程由编排负责。

| 现有承接点 | 后续收拢方向与边界 |
|---|---|
| `src.sim.configuration`、`src.sim.robot_adapters`、`src.sim.episode` | 复用配置解析与装配，减少多入口重复拼装；保留机体差异 |
| `EpisodeRunner`、`MPCController` | 分清流程和计划所有权；真机生命周期按实际时钟与反馈设计，不能套用一次 execute 等于一个物理步的假设 |
| `PlanningEnv` 与执行环境 | 隔离预测候选和真实状态；派生物理量说明对应的观测时刻与坐标系，按实际消费者收拢 |
| 执行组件、感知适配与 `src.real` | 复用命令转换与状态映射；缓停、保持、紧急保护按已批准的停止方案推进，不在本文宣称已完成 |
| `src.sim.artifacts` 与现有评价模块 | 复用执行事实与现有记录，区分物理命中、完整安全成功和历史冻结兼容 |

先明确所有权、时间语义与退出责任，再按稳定职责调整包。完成一次替换，应说明减少了哪份重复知识或装配；避免仅增加接口而留下第二套实现。

### §0.1 模块职责矩阵

| 层 | 模块 | 职责 |
|----|------|------|
| 管线 | `src/ilqt/episode_runner.py` | 通用回合管线：感知→规划→安全→执行，hook 插入点 |
| 管线 | `src/ilqt/mpc_controller.py` | MPC 控制器：方向/阶段/重规划模式/随挥等策略注入，单步 `step()` |
| 重规划 | `src/ilqt/replan_core.py` | `do_replan`：击打点、权重调度、迭代策略、求解、结果封装 |
| 求解 | `src/ilqt/solver.py` + `src/cpp/solver_cpp.py` | iLQR 后向/前向；C++ 热路径（等价实现，`build_solver` 选择） |
| 代价 | `src/ilqt/cost.py` + `src/ilqt/cost_terms.py` | `CompositeCost` 聚合 + 终端/运行代价项 |
| 目标 | `src/ilqt/objectives/` | 纯目标合同与目标工厂：`PlanningObjective` 计值/导数/`prepare`、`DefaultObjectiveFactory`、网球/参考目标装配 |
| Tube | `src/ilqt/tube_cost.py` | 走廊代价包装 + softmin 终端聚合 |
| 环境 | `src/ilqt/planning_env.py` | MPC 纯计算环境（FK/Jacobian/step_from_state/solve_ik） |
| 限位 | `src/ilqt/robot_limits.py` | 四重约束与安全滤波 |
| 预测 | `src/ilqt/ball_predictor.py` | 解析抛物线球轨迹 |
| 策略 | `src/ilqt/strategies/` | 5 个 Protocol：阶段调度/方向/随挥/击球点精修/重规划模式 |
| 组件 | `src/ilqt/components/` | 感知/执行/安全 3 个 Protocol + 仿真实现 |
| 编排 | `src/sim/episode/` | 准备/装配/执行/产物（V12 共享管线） |
| 配置 | `src/sim/configuration/` | 类型/校验/选择/缺省/覆盖/解析 |
| 产物 | `src/sim/artifacts/` | v2 产物、快照、回放 |
| 真机 | `src/real/{rm65,r1d}` | 真机边界层机体子包（不含 MuJoCo 仿真）：RM-65B 位置控制/三层安全/轨迹重演；R1-A7-D 驱动/SDK 契约/只读诊断/分级验收（软件层完成、待实机验收） |

### §0.2 可插拔策略（5 个 Protocol）

| Protocol | 默认实现 | 作用 |
|---|---|---|
| `PhaseSchedule` | `DefaultPhaseSchedule` | far/mid/near 阶段划分 |
| `DirectionPolicy` | `ReflectDirection` | 由来球速度给击球方向 `d_hat`、`v_hit_desired` |
| `FollowThroughPolicy` | `PlannedFollowThrough` | 击球后随挥（位置模式 IK / 力矩模式 PD） |
| `HitPointRefiner` | `HybridRefiner` | 击球点精修与锁定（窗口/阈值可配） |
| `ReplanMode` | `SyncReplanMode` / `AsyncReplanMode` | 同步/异步重规划 |

策略通过 `StrategyConfig` 注入，`None` → 使用默认实现；`MPCController` 不感知具体策略。

### §0.3 单步数据流（5 ms）

```
SimPerception.observe(step, now=n·dt)      # 接纳一次观测（门控去重/加噪）
SimPerception.get_ball_estimate(step, state_at=n·dt)  # 纯读 BallEstimate（不推进后验）
SimComponent.get_arm_state()               # 关节状态
pre_plan_hooks                             # 注入扰动/诊断
MPCController.step(ball_pos, ball_vel, arm_state)  # 重规划 + 控制指令
post_plan_hooks
PredictiveSafetyFilter.filter(...)         # beta 递降安全滤波
SimComponent.execute(u)                    # MuJoCo step / 接触事件
on_executed_hooks                          # 记录/球速历史：execute 完整返回即调用
[执行侧停止 / 取消 / 超时判定]              # 命中即结束回合（记录不丢帧）
post_exec_hooks                            # 诊断/外部副作用：仅判定通过的步
```

结束条件：`mpc_done / max_steps / no_ball / unsafe`。失败回合同样落盘（v2 产物）。

### §0.4 相对旧版的关键差异

| 维度 | 旧版 `rm65_mpc_tube_constraint_realtime.py` | V12 |
|---|---|---|
| 主循环 | 单文件内联 2000+ 行 | `EpisodeRunner` + `MPCController` + `do_replan` 分层 |
| 代价复用 | 跨 replan 复用旧 cost，存在 stale cost bug | 每次重规划重建/更新 cost，target 显式 `update_target` |
| 可测试性 | 旧文档口径「332 单元测试」（历史，未复核） | 测试数按日期报告记录；组件/策略可单独测 |
| 配置 | 大量硬编码 + 命令行 | 解析层统一：default→v5→mpc→V12 字面量→serve-box 自动值→R1D overlay→`--task-overrides`→显式 CLI，带来源追踪 |
| 多机器人 | 无 | RM65/R1D 共用管线（环境维数与绑定差异隔离） |
| Tube | 仅评估/监控（旧文档说法） | 走廊 + softmin 终端**实际注入代价**（见 §6 勘误） |

> §0.4 的「332 单元测试」等数字属历史口径，引用测试基线请指向
> `docs/experiments/reports/` 中带日期的报告，不要写无日期的固定总数。

---

# 第 2 部分：旧版算法的历史参考（§1–§12）

> 以下内容描述旧版 `rm65_mpc_tube_constraint_realtime.py`（已归档到
> `scripts/archive/`）。它与现行 V12 的差别包括状态维度（旧版单臂 6 DOF）、
> 安全滤波层次、碰撞处理与 Tube 接法。**不要把本节数值当作现行默认值**；
> 现行链路的对应机制见 [MPC+iLQR 核心机制](rm65_mpc_ilqr_core.md) 与
> [旧版 Pipeline 文档](history/rm65_mpc_ilqr_pipeline.md)。

## §1 系统概览（历史）

- 单臂 6 DOF：状态 `x = [q(6), qdot(6)] ∈ R¹²`，控制 `u = τ(6)`；主循环 200 Hz
  （`dt = 5 ms`）。
- 目标：给定来球抛物线，规划右臂挥拍轨迹，使拍面在击球时刻到达击球点并具备期望速度/法向。
- 旧主循环分「远段 JT 接近 + 近段 iLQR 精修」两段，末端接安全滤波与仿真执行。

## §2 关键参数（历史）

| 参数 | 旧版值 |
|---|---|
| `dt` | 5 ms（200 Hz） |
| `replan_interval` | 旧 realtime 模式 10 / 离线 20 |
| `far_threshold` | 50 |
| `near_threshold` | `max(50, k_hit_total/3)`（旧版派生） |
| `horizon` | 120 |
| `first_plan_iters` | 30 |
| `max_iter_per_plan` | 10 |
| `mu_init/mu_min/mu_max` | 1e-2 / 1e-6 / 1e10 |
| `delta_0` | 1.6 |

## §3 初始化与主循环（历史）

1. 加载配置 → 构建 MuJoCo 环境 → 生成来球轨迹 → 搜索击球点；
2. 初始化控制序列（JT/后摆）→ 首次完整 iLQR；
3. 每步：读球态 → 更新击打点与 `k_hit` → 判断远/近段 → 重规划 → 安全滤波 → 执行 →
   碰撞/击打判定 → 记录。

## §4 击打点搜索（历史）

- 工作空间中心/半径（旧版 0.85 m）与高度窗口（0.3–1.5 m）内遍历候选；
- `refine_hit_point` 用裕度（约 3°）与方向约束修正候选，`HIT_SWAP`/`HIT_LOCK`
  （`k≤60`）控制跨 replan 的稳定性。

## §5 混合控制策略（历史）

- 远段：JT 控制 `u = gain·Jᵀ(p_target - p_ee) - kd·qdot`（不调用 iLQR）；
- 近段：iLQR 迭代（后向 Riccati + 前向线搜索/固定 alpha）；
- warm-start 三级：上一轮 U 重采样 / 后摆 IK 轨迹 / JT 初值。

## §6 代价与 Tube（历史，含勘误）

- 终端代价：位置/速度/法向（与现行 `TerminalHitTerm` 同构）；
- 运行代价：控制力矩、关节加速度、控制变化率、法向/平滑项（旧版口径）；
- R 退火：末段 `(1-decay)^10` 型关节 1 额外衰减（现行实现见核心机制 §2.3）；
- **旧文档称「Tube 在当前配置中仅用于评估和监控，不注入 iLQR 代价（已解耦）」**：
  该陈述已过时。现行 `src/ilqt/tube_cost.py::TubeHittingCostWrapper` 在
  `replan_core.do_replan` 中作为叠加代价注入（走廊位置 hinge + softmin 终端聚合）。
  历史版本的「三项走廊代价」只存在于 `scripts/archive/`（见 §13）。

## §7 碰撞与击打处理（历史）

- 旧版用解析窗口：`(k≤30 且 dist<0.35) 或 k≤10`，弹性系数 `e≈0.8`，
  `v_new = v_pre - (1+e)·v_rel,n·n`；
- 现行 V12 的命中判定由 MuJoCo 真实接触 + `ContactEvent`/`hit_detection` 完成；
  但**解析反弹响应仍在使用**：首次命中后 `SimComponent` 的接触恢复分支调用
  `compute_rebound_velocity(..., e=0.8)`（定义在 `src/sim/replay.py`）并
  `set_ball_vel`，所以不能写成“不再用解析反弹”。

## §8 异步重规划（历史）

- 旧版实验性后台线程重规划，未作为默认路径；
- 现行 `AsyncReplanner` 已模块化（`src/ilqt/async_replanner.py`），V12 默认
  `async_mode=False`；R1D 启用异步需 `async_mode=True` 且注入 `planning_env_factory`
  （`assemble_episode`（`src/sim/episode/assembly.py`）已注入 bundle 工厂，未注入时
  `MPCController.__init__` 显式 `ValueError`，见 `tests/test_r1d_async_replanner.py`）。

## §9 数据流（历史）

配置 → 场景/模型 → 来球轨迹 → 击打点 → 规划（JT/iLQR）→ 安全滤波 → 执行 →
接触/击打判定 → 日志/产物；与现行 §0.3 的差别主要在分层与配置来源。

## §10 设计决策（历史）

- 远段 JT + 近段 iLQR：用少量 iLQR 迭代换取末端精度；
- 安全滤波在控制层做 beta 缩放，避免改规划结果；
- 解析线性化优先、有限差分为兜底；
- 代价跨 replan 复用曾是性能优化，后因 stale cost 被废弃（V12 修复）。

## §11 旧文件依赖（历史）

旧主脚本依赖 `rm65_env`、`planning_env`、`solver`、`cost`、`robot_limits`、
`tube_*`、`tennis/*`；V6–V10/tube 变体均已归档到 `scripts/archive/`，
当前入口与依赖见 [scripts/README.md](../scripts/README.md)。

## §12 旧性能指标（历史，勿当现状）

旧文档记录 12 m/s 下 19/20=95% 命中、击球点误差约 60 mm、远段约 30 ms、
近段约 55 ms 等；这些来自旧脚本/旧配置，**不是现行 V12 指标**。
现行命中率、规划耗时与限制请引用：`docs/experiments/reports/` 的带日期报告、
[exp16 限位重跑报告](experiments/reports/2026-09-10_exp16_v12_limits_rerun.md)、
[R1D×V12 使用文档](r1d_v12_usage.md)。规划耗时属离线仿真量级，不得称实时。

---

## §13 历史描述勘误（未实现项）

本节是冻结根文档中「历史文档曾描述不确定性管道/三项代价但当前代码未实现」的落地位置，
写作与文档引用时以本节为准：

1. **不确定性管道 `σ(t) = σ₀ + σᵥ·t + σₐ·t²`：未实现。**
   - `src/ilqt` 中没有任何不确定性半径字段/传播计算；`BallTrajectoryTube`
     仅有 `positions/velocities/times` 三个字段（`src/ilqt/tube_types.py`），
     其类 docstring 的「带不确定性半径」是过时描述，没有对应实现。
   - 现有不确定性处理只体现在 softmin 终端聚合（容忍候选时刻选择）与鲁棒权重，
     不存在随预测时间增长的 σ(t) 管道。
2. **Tube 走廊「三项代价」（位置 + 速度 + 法向）：未实现。**
   - 现行 v8 只保留位置 hinge：
     `½·Q_p_tube·max(0, ‖P_⊥(p_ee - p_ball,ref)‖ - r_corridor)²`
     （`src/ilqt/tube_cost.py::_compute_tube_cost_at_k`；`p_ball,ref = p_ball[best_k]`
     为窗口共享参考点，`r_corridor = config.corridor_radius` 默认 0.12 m）；
     速度/法向由终端代价承担（源码 docstring 明示），走廊不惩罚它们。
   - `TubeConfig.Q_v_tube/Q_n_tube` 字段仍存在但无消费点（`tube_cost.py:88-89`
     仅赋值保存）；三项代价实现只存在于 `scripts/archive/` 的
     `rm65_mpc_v6/v7/v10`、`rm65_mpc_tube_constraint*` 等旧脚本。
3. **旧引用 `paper/discussion/2026-09-11 §9` 不可达。**
   - `paper/` 目录被 `.gitignore` 忽略，`paper/discussion/` 未纳入版本库；
     该链接在 worktree 中不存在，文档中改用本文件与核心机制文档的源码证据。
4. **其他历史不准确陈述（已在本文件相应位置修正）：**
   - 安全滤波「越界 PD 推回」的说法已过时：规划侧现行是 beta 递降 + 紧急制动
     （`src/ilqt/components/predictive_safety.py`）；RM65 仿真执行组件 `SimComponent`
     在 POST-step 只做执行层锁存——越界写 `execution_stop_reason="x_wall_violation"`、
     由 runner 下一步停止，**不做 PD 推回、也不补步**（一次 execute 只推进一个 `dt`，
     C-003/C-008）；仅 `x_wall_enabled` 且 `hard_x_body_ids` 非空时检查（`assemble_episode`
     按 `V12RobotBundle.x_wall` 注入），R1D 两参数缺省、不触发 X 墙。
   - 运行代价「控制力矩 + 关节加速度 + 控制变化率」方向正确但不完整：现行生产目标由
      `src/ilqt/objectives/factory.py::DefaultObjectiveFactory`（回合 `prepare` 冻结
      `ObjectiveInputs` → `build_objective` 构建 `PlanningObjective`）装配为
      `ControlEffort + JointVelocity + ControlDifferencePenalty + QdotLimit + TcpSoft +
      TerminalHit`，控制差分是目标外层统一项；旧 `CompositeCost` 只经
      `build_legacy_objective` 显式适配（含 Q_du 直接送 legacy 求解入口会显式报错）；
      平滑阶段权重在目标构建期按 `cost.motion_weights` 三阶段冻结值固化。
   - 线性化「mj_jac + mj_rne」：A/B 组装实际用 `mj_fullM` + `mj_rne` +
     `mj_forward`（`src/dynamics/linearize.py`），`mj_jac` 用于末端雅可比。
   - 「Tube 仅评估/监控、不注入代价」：现行已注入（见 §6 与第 1 部分 §0.4）。

---

## 相关文档

- [MPC+iLQR 核心机制](rm65_mpc_ilqr_core.md) — 代价/求解器/Tube/安全滤波/双模式参数与源码位置
- [src/ilqt/README.md](../src/ilqt/README.md) — 规划层模块索引、公开入口、依赖与限制
- [旧版 MPC+iLQR Pipeline](history/rm65_mpc_ilqr_pipeline.md) — 旧脚本端到端流程（历史）
- [R1D×V12 使用/复现/限制](r1d_v12_usage.md) — 多机器人链路与固定案例
- [源码索引](../src/README.md) / [脚本索引](../scripts/README.md) — 全仓入口
