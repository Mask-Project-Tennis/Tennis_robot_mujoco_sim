# 项目文档索引

## 模块结构与入口

- 模型、算法、仿真和真机模块的职责与依赖见[源码索引](../src/README.md)。
- 实验、统计、绘图和工具入口见[脚本索引](../scripts/README.md)。
- 按领域深入：[模型与资产](../src/robot/README.md)、[仿真栈](../src/sim/README.md)、[算法与管线](../src/ilqt/README.md)、[真机边界层](../src/real/README.md)（机体子包 [RM65](../src/real/rm65/README.md) / [R1D](../src/real/r1d/README.md)）。
- Unitree R1-A7-D 分级验收（工具已实现、仅离线/fake 验证；现场分项顺序/前置/判据，**待现场执行**）：[unitree_real_acceptance.md](unitree_real_acceptance.md)；工具约定 [scripts/tools/test_unitree_robot/README.md](../scripts/tools/test_unitree_robot/README.md)。
- 常用命令与核心算法脚本：[脚本索引 §常用命令](../scripts/README.md#常用命令)、[§核心算法脚本](../scripts/README.md#核心算法脚本)。
- Agent 文档分工、耦合判断与持续收敛标准：[Agent 可维护性治理](agent_maintainability_governance.md)。

## 目录结构

```
docs/
├── README.md                          ← 本文件
├── experiments/                       ← 实验设计与报告（独立索引）
│   ├── README.md
│   ├── design/                        ← 实验设计文档（"做什么"）
│   └── reports/                       ← 实验报告（"结果如何"）
├── architecture_and_algorithm.md      ← 系统架构与算法详解
├── agent_maintainability_governance.md ← Agent 可维护性治理（文档分工/耦合/检查/验收）
├── cpp_acceleration.md                ← C++ 加速模块构建指南
├── rm65_evaluate_usage.md             ← 评估脚本使用说明
├── rm65_mpc_ilqr_core.md              ← MPC+iLQR 核心机制
├── rm65_mpc_ilqr_pipeline.md          ← MPC+iLQR Pipeline
├── rm65_tennis_report.md              ← 项目技术总览
├── rm65_mpc_fast_group_report.md      ← 组会汇报材料
├── r1d_v12_usage.md                   ← R1D×V12 使用/复现/限制（T9）
├── r1d_v12_parallel_repair_plan.md    ← 复审修复与球场白线的 subagent 并行计划（已实施，见第 15 节）
└── unitree_real_acceptance.md         ← R1D 分级验收工具现场使用说明（待现场执行，不是已运行报告）
```

## 参考文档

| 文档 | 内容 | 适合谁读 |
|------|------|---------|
| `rm65_tennis_report.md` | 项目总览：MPC+iLQR+Tube 框架、硬件、方法 | 新人入门 |
| [architecture_and_algorithm.md](architecture_and_algorithm.md) | V12 EpisodeRunner 当前架构（§0）+ 历史架构存档与勘误（§1–§13） | 理解系统设计与历史口径 |
| `rm65_mpc_ilqr_pipeline.md` | Pipeline：从球感知到挥拍的完整数据流 | 理解代码流程 |
| [rm65_mpc_ilqr_core.md](rm65_mpc_ilqr_core.md) | 核心机制：三层框架、代价、Tube/softmin、正则化、安全滤波、双模式执行器、历史勘误（源码核对点） | 深入算法细节 |
| [cpp_acceleration.md](cpp_acceleration.md) | C++ 扩展：编译、pybind11 绑定、线性化加速 | 性能优化 |
| `rm65_evaluate_usage.md` | 评估脚本：反弹球模式、图表生成 | 运行评估 |
| `rm65_mpc_fast_group_report.md` | 快速版方法框架，面向组会汇报 | 组会准备 |
| `r1d_v12_usage.md` | R1D×V12：两模式固定案例、配置分层、v2 产物/回放、论文 smoke、留出集限制 | 复现 / 验收 / 维护 |
| [experiments/design/r1d_timing_simulation.md](experiments/design/r1d_timing_simulation.md) | R1D 右臂显式 timing 实验模式：延迟发球/虚拟可见/JT↔停止对照的语义、安全 None 语义、timing_report 与限制（`timing=None` 旧行为不变） | 实验复现 / 维护 |
| [experiments/design/r1d_timing_comparison.md](experiments/design/r1d_timing_comparison.md) | R1D JT/stop 耗尽策略配对对照 pilot 设计：科学条件矩阵、清单与工具边界、v5 身份冻结（统一证据模块单一入口 + tool/science 闭包）、执行/资源语义、提取合同、复用与新增责任、完整矩阵门禁；**工具 v5 软件/文档已随前序任务收口验收（2f75bc4，`human_acceptance_only`）；科学 pilot 报告已由用户确认验收（2026-12-05）；勘误与停止原因调查修订已由用户验收（2026-12-05，`human_acceptance_only`），后续默认设计方向为安全约束下缓停优先、力矩 PD 制动重设计/验证为 TODO（见报告 §18）；未合 main、未推送** | 实验设计与审查 |
| [unitree_real_acceptance.md](unitree_real_acceptance.md) | Unitree R1-A7-D 分级验收工具现场使用说明：SDK 能力矩阵、01–07 分项顺序、G3/G4 前置、参数冻结、失败判据、产物与汇总读取（**待现场执行，不是已运行报告**） | 现场操作员 / 维护者 |
| [r1d_v12_parallel_repair_plan.md](r1d_v12_parallel_repair_plan.md) | 2026-11-20 复审问题、A–E 文件独占分工、接口与依赖、球场白线验收；已实施并提交（第 15 节） | 协调者 / subagent 实施与复审 |
| [agent_maintainability_governance.md](agent_maintainability_governance.md) | Agent 可维护性治理：文档分工（单一事实来源）、按变更场景判断耦合、导入/依赖检查与合理例外、来源证据与访问核对、持续收敛与验收标准 | 维护者 / 规划重构 / 迁移历史资料 |
| [experiments/reports/2026-11-24-r1d-sim-integrity.md](experiments/reports/2026-11-24-r1d-sim-integrity.md) | R1D 仿真可信度整改总报告：47 条发现、切片 S0–S16、最终行为、验证与限制 | 验收 / 维护 |
| [r1d_v12_parallel_tuning.md](experiments/design/r1d_v12_parallel_tuning.md) | 多 worker 隔离、续跑与单写入者、9,940 回合预算、完整安全恢复指标；设计存档，未运行 | 调参实验 / 数据与算力规划 |
| `experiments/reports/2026-11-16-unitree-stage3.md` | Unitree R1-A7-D 单臂适配（阶段 3）工程验收：右臂固定案例、双侧渲染、与论文 RM-65B 的边界 | 工程验收 / 后续维护 |
| `experiments/reports/2026-11-18-r1d-v12-parity.md` | R1D×V12 parity（T7）：两模式真实 active、20 回合留出集、估计阻尼/非实时等限制 | 验收 / 论文边界 |
| `experiments/reports/2026-12-05-r1d-timing-comparison-pilot.md` | 上述 pilot 执行报告：旧 v1 工具数据，身份 `identity_verified=legacy_unprovable`（`legacy` 单列）；保留接触/安全/资源/停止语义/配对分歧原观测与限制；**以上结论限于旧报告期内**（2026-12-05 已有 v5 首个真实 pilot，见下行）；不宣称实时 | 实验评审 / 后续决策 |
| [experiments/reports/2026-12-05-r1d-jt-pilot-validation-v1.md](experiments/reports/2026-12-05-r1d-jt-pilot-validation-v1.md) | v5 工具首个真实 pilot（基点 `2f75bc4`）：运行/身份/资源与安全证据可证，不宣布总体赢家；旧 `legacy_unprovable` 单列；科学结论以报告为准；报告已由用户确认验收（2026-12-05，`human_acceptance_only`），勘误与停止原因调查修订已于 2026-12-05 获用户验收；后续默认设计方向为安全约束下缓停优先、力矩 PD 制动重设计/验证为 TODO（见报告 §18）；未合 main/未推送 | 实验评审 / 后续决策 |

- 实验数据与报告位置：[experiments/README.md §数据与报告位置](experiments/README.md#数据与报告位置)。
- R1D×V12 使用/复现/限制的快速导航：[r1d_v12_usage.md §0. 快速导航](r1d_v12_usage.md#0-快速导航)。
- C++ 加速的编译与使用：[cpp_acceleration.md §三、编译](cpp_acceleration.md#三编译)。

## 实验文档

实验设计与报告存放在 `experiments/` 子目录，详见 [experiments/README.md](experiments/README.md)。

- **设计文档**（`experiments/design/`）：实验前编写，含目的、假设、参数矩阵
- **实验报告**（`experiments/reports/`）：实验后生成，含结果统计与分析结论

### Unitree R1-A7-D 阶段报告

| 报告 | 内容 |
|------|------|
| `experiments/reports/2026-11-14-unitree-stage1.md` | 阶段 1 验收报告：多机器人描述加载层（RobotProfile/ModelBinding/入口隔离；含评审勘误后状态） |
| `experiments/reports/2026-11-16-unitree-stage2.md` | 阶段 2 验收报告：R1-A7-D 模型与运动学链（参数层/安全加载器/双侧场景/运动学/预览 CLI） |
| `experiments/reports/2026-11-16-unitree-stage3.md` | 阶段 3 验收报告：R1D 七维仿真管线与多机器人入口（含 baseline 数据报告与固定可达案例） |
| `experiments/reports/2026-11-16-r1d-sdk-control-contract.md` | R1D SDK 控制契约调研报告（G1 决策表：话题/IDL 布局/CRC/控制权生命周期证据链） |
| `experiments/reports/2026-11-17-unitree-stage4.md` | 阶段 4 报告：R1-A7-D 单臂驱动软件层（G0-G5 门槛状态、十二切片明细、回归/ruff 实测、阶段 5 交接；评审后状态=实现完成、验收评审已裁决并修复、待实机验收） |
| `experiments/reports/2026-11-17-stage4-review.md` | 阶段 4 团队评审裁决（5 只读 reviewer + Lead 复验：0 Critical / 10 Important / 36 Minor 与修复处置） |
| `experiments/reports/2026-11-18-stage4-acceptance-review.md` | 阶段 4 复审裁决（R1–R6：2 P1 + 4 P2 与修复轮处置、红线验证；§6 第二轮复验 2 Blocking 与处置） |
| `experiments/reports/2026-11-18-stage4-p1-fixes.md` | 阶段 4 三项 P1 修复实施报告（传输会话隔离 / 停止收尾合并异步故障 / 跟踪验收运动证据；红线、发布基准、1675+3 回归与终审） |
| `experiments/reports/2026-11-17-r1d-field-standby-protocol.md` | R1D 现场待命规程：4.9 只读核对 / 4.10 低速跟踪的 G3/G4 前置与现场步骤（不构成实机授权） |
