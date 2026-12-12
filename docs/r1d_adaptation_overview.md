# 宇树 R1D 适配介绍

更新：2026-12-12。适用机体为 Unitree R1-A7-D，项目简称 R1D，不代表所有宇树机器人。

## 1. 当前做到哪一步

R1D 已接入共享 V12 离线仿真管线，并完成一轮 P1–P4 调参。真机驱动与分级验收工具已实现、经过离线/fake 验证；G3 实机只读、G4 运动前冻结、G5 实机验收仍待现场执行。**现在不能把仿真结果当成真机驱动已验收。**

阶段 5 第一期（V12 `mode=="position"` 离线轨迹转换 `08_convert_v12_trajectory.py` 与限速重演 `09_trajectory_replay.py`）软件层完成、仅经离线/fake 验证、未实机；第二期（力矩/阻抗模式回放）仍封锁，待规划层刹停可行域收口后开放。分项、退出码与红线见[宇树验收工具](../scripts/tools/test_unitree_robot/README.md)和 [R1D 真机包](../src/real/r1d/README.md)。

入口：[调参结果](r1d_tuning_guide.md)、[详细使用说明](r1d_v12_usage.md)、[现场验收说明](unitree_real_acceptance.md)。

## 2. 怎样复用原来的算法

可以把共享管线理解为“同一套决策流程，配上各自的机体说明和执行接口”。MPC 定期重新规划，iLQR 求解动作，Tube 层参与候选击球窗口与走廊代价；机体适配负责告诉它关节、模型、限位和球拍在哪里。

```text
scripts/rm65_mpc_v12.py
  → src.sim.configuration：解析配置
  → src.sim.robot_adapters：按机体装配执行与规划环境
  → src.sim.episode：准备、装配、执行、汇总
  → EpisodeRunner + MPCController：共享控制流程
  → src.sim.artifacts：记录结果与回放证据
```

旧 `v12_config`、`v12_robot_adapter`、`v12_episode`、`episode_artifacts` 模块仍是兼容入口，实际实现已迁入深子包。完整职责见[共享架构](architecture_and_algorithm.md)和[适配包说明](../src/sim/robot_adapters/README.md)。

## 3. RM65 与 R1D 的差异

| 项目 | RM65 | R1D |
|---|---|---|
| 机体模型 | 12 自由度双臂，右臂装拍、左臂保持零位 | 单侧主动臂 7 自由度；当前 V12 路径右臂主动、左臂静态渲染 |
| 机体描述 | `configs/robots/rm65.yaml` | `configs/robots/r1d_right.yaml`；左侧另有独立描述 |
| 仿真装配 | RM65 适配模块 | R1D 适配模块与独立 runtime/task/racket |
| 安全边界 | 按启用配置执行 X 墙等限制 | 不直接套用 RM65 X 墙；使用关节/速度限制及命名禁止接触对 |
| 真机实现 | `src.real.rm65` | `src.real.r1d`，仍待现场验收 |

R1D V12 执行环境含自由球，因此 `nq=14`、`nv=13`、`nu=7`；规划环境只含主动臂，为 `nq=nv=7`。这与单侧模型模板的七维状态不是同一个计数范围。

旧 stage3 `r1d_runner` 单臂入口已按计划退休（B2/S6）；右臂固定案例改由 V12 原生固定案例入口
（`--task-config configs/r1d_v12_fixed_right.yaml`，见[使用指南](r1d_v12_usage.md) §5.1）承接，
冻结数值与容差逐项保留。2026-12-02 起左臂击球兼容验收已退出范围，仅保留左侧模型、映射、
硬件与通用安全支持；右臂结果不能外推到左臂。详见[模型说明](../src/robot/README.md)和
[使用指南](r1d_v12_usage.md)。

## 4. 配置为什么分层

- **机体描述**说明关节名、顺序和模型；
- **仿真运行参数**说明初始姿态、增益、限位和建模估计值；
- **任务配置**说明来球、目标和控制参数；
- **真机配置与协议**说明通信、槽位、校准与现场确认项。

仿真中的 estimated/provisional 值不能直接填进真机配置。未知硬件项保留 `null`。球拍和模型资产也有独立来源记录，不能用视觉外观替代物理碰撞和质量定义。

## 5. 离真机运动还差什么

| 门槛 | 通俗解释 | 当前状态 |
|---|---|---|
| G3 实机只读 | 按现场规程核对真实设备反馈与映射 | 待现场执行 |
| G4 运动前冻结 | 确认限位、校准、增益、保持策略、失联与控制权恢复等 | 未完成冻结 |
| G5 实机验收 | 按分项用例验证运动、跟踪及停止证据 | 待现场执行 |

G3 实机只读通过前遵守不连接硬件、不上电、不外发 DDS 的项目红线；现场 G3 流程以[待命规程](experiments/reports/2026-11-17-r1d-field-standby-protocol.md)为准。G4 全部确认项冻结前禁止 tracking 运动。阶段 3 的 `simulation_only=true` NPZ 未经阶段 5 转换校验，不得直接送真机。

分级验收工具“已实现”只表示软件准备情况，不能代替现场证据。接口与产物说明见 [R1D 真机包](../src/real/r1d/README.md)，具体操作按[验收说明](unitree_real_acceptance.md)执行。

## 6. 按目的继续阅读

- 想看 2026-11-28 冻结调参结果：[调参指南](r1d_tuning_guide.md)。
- 想运行仿真、检查配置或回放：[使用与复现指南](r1d_v12_usage.md)。
- 想理解完整安全成功与物理命中的区别：[击球验收口径](r1d_serve_acceptance.md)。
- 想查历史证据：[实验索引](experiments/README.md)；早期讨论见[历史情况简报](history/r1d_situation_brief.md)。
