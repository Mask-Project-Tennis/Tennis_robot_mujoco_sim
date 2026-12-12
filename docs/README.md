# 项目文档索引

## 从哪里开始

项目以 MPC + iLQR + Tube 组织击球控制，当前共享 V12 仿真管线覆盖 RM65 与宇树 R1D。机体配置、模型和真机边界分别维护。

| 阅读目的 | 推荐入口 |
|---|---|
| 看当前系统怎样工作 | [RM65 / R1D 共享架构](architecture_and_algorithm.md) |
| 通俗了解宇树接入与当前能力 | [R1D 适配介绍](r1d_adaptation_overview.md) |
| 了解调参流程、P1–P4 结果和限制 | [R1D 调参指南](r1d_tuning_guide.md) |
| 运行 R1D 仿真、配置和回放 | [R1D 使用与复现](r1d_v12_usage.md) |
| 准备宇树现场验收 | [分级验收说明](unitree_real_acceptance.md)、[现场待命规程](experiments/reports/2026-11-17-r1d-field-standby-protocol.md) |
| 深入算法代价、求解器与安全滤波 | [MPC+iLQR 核心机制](rm65_mpc_ilqr_core.md) |
| 查实验设计与带日期结果 | [实验索引](experiments/README.md) |

近期目标是 R1D 右臂真机击球，RM65 保留必要支持。2026-11-28 调参结果属于冻结历史批次；后续时序 pilot 及缓停调查见下方实验与工程证据。R1D G3/G4/G5 仍待现场执行，离线仿真结果不代表实时或真机能力。

阶段 5 第一期（V12 `mode=="position"` 离线轨迹转换 `08_convert_v12_trajectory.py`、限速重演 `09_trajectory_replay.py`）软件层完成、仅经离线/fake 验证、未实机；第二期（力矩/阻抗模式回放）仍封锁，待规划层刹停可行域收口后开放。入口见[宇树验收工具](../scripts/tools/test_unitree_robot/README.md)与 [R1D 真机包](../src/real/r1d/README.md)。

## 模块与操作入口

- [源码索引](../src/README.md)：[模型与资产](../src/robot/README.md)、[仿真栈](../src/sim/README.md)、[算法与管线](../src/ilqt/README.md)、[真机边界层](../src/real/README.md)。
- [脚本索引](../scripts/README.md)：运行命令、实验与提取入口；[宇树验收工具](../scripts/tools/test_unitree_robot/README.md)。
- [C++ 加速构建](cpp_acceleration.md)、[RM65 评估使用](rm65_evaluate_usage.md)、[机器人建模指南](tennis_rbt_modeling_guide.md)。
- [Agent 可维护性治理](agent_maintainability_governance.md)：模块职责、依赖与单一事实来源。
- [物理击球验收原则](r1d_serve_acceptance.md)：区分几何接近、物理接触和完整安全成功。

## 文档分工

- 入门介绍讲清流程和边界；模块 README 维护职责、接口和不变量。
- 使用指南维护操作方法；实验 `design/` 保留方案，`reports/` 保存带日期证据。
- [历史架构材料](history/README.md)保留旧 RM65 总览、旧 Pipeline 和组会稿，不再作为当前入门入口。
- [2026-11-18 情况简报](history/r1d_situation_brief.md)是历史讨论，不代表当前限制或推荐方案。
- [并行修复施工单](history/r1d_v12_parallel_repair_plan.md)为历史材料（2026-11 已实施完毕，仅作追溯）；[调参施工计划](experiments/design/r1d_v12_tuning_construction_plan.md)保留原排期，最新结果从调参指南进入。
- `results/`、`.workflow/` 与 `docs/architecture/` 为本地运行或过程资料，不随仓库分发。正式使用入口不能依赖这些目录才能读懂。

## 实验与工程证据

完整列表见[实验索引](experiments/README.md)。调参设计、每阶段报告与已知失败条件汇总在[调参指南](r1d_tuning_guide.md)。

- [R1D 右臂显式 timing 实验模式](experiments/design/r1d_timing_simulation.md)：延迟发球/虚拟可见/JT↔停止对照的语义、安全 None 语义、timing_report 与限制（`timing=None` 旧行为不变）。

| 文档 | 内容 | 用途 |
|---|---|---|
| [experiments/design/r1d_timing_comparison.md](experiments/design/r1d_timing_comparison.md) | R1D JT/stop 耗尽策略配对对照 pilot 设计：科学条件矩阵、清单与工具边界、v5 身份冻结（统一证据模块单一入口 + tool/science 闭包）、执行/资源语义、提取合同、复用与新增责任、完整矩阵门禁；**工具 v5 软件/文档已随前序任务收口验收（2f75bc4，`human_acceptance_only`）；科学 pilot 报告已由用户确认验收（2026-12-05）；勘误与停止原因调查修订已由用户验收（2026-12-05，`human_acceptance_only`），后续默认设计方向为安全约束下缓停优先、力矩 PD 制动重设计/验证为 TODO（见报告 §18）；已纳入本地 main（`2f75bc4` / `998b2d0` / `d6d0df8`；2026-12-06 核对），本次未核对远端状态** | 实验设计与审查 |
| `experiments/reports/2026-12-05-r1d-timing-comparison-pilot.md` | 上述 pilot 执行报告：旧 v1 工具数据，身份 `identity_verified=legacy_unprovable`（`legacy` 单列）；保留接触/安全/资源/停止语义/配对分歧原观测与限制；**以上结论限于旧报告期内**（2026-12-05 已有 v5 首个真实 pilot，见下行）；不宣称实时 | 实验评审 / 后续决策 |
| [experiments/reports/2026-12-05-r1d-jt-pilot-validation-v1.md](experiments/reports/2026-12-05-r1d-jt-pilot-validation-v1.md) | v5 工具首个真实 pilot（基点 `2f75bc4`）：运行/身份/资源与安全证据可证，不宣布总体赢家；旧 `legacy_unprovable` 单列；科学结论以报告为准；报告已由用户确认验收（2026-12-05，`human_acceptance_only`），勘误与停止原因调查修订已于 2026-12-05 获用户验收；后续默认设计方向为安全约束下缓停优先、力矩 PD 制动重设计/验证为 TODO（见报告 §18）；已纳入本地 main（`998b2d0` / `d6d0df8`；2026-12-06 核对），本次未核对远端状态 | 实验评审 / 后续决策 |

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
