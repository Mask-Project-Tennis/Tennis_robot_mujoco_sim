# 历史架构与介绍材料

这些文档保留演进背景，不是当前运行指南。历史材料归档日期：2026-11-28；2026-12-12 追加归档已实施完毕的并行修复施工单。不据此声称旧实验已复测。

| 文档 | 保留用途 |
|---|---|
| [RM65 旧技术总览](rm65_tennis_report.md) | 早期算法与项目介绍；维度、脚本与结果须按历史阅读 |
| [旧基线 Pipeline](rm65_mpc_ilqr_pipeline.md) | 理解旧基线脚本的数据流 |
| [旧组会材料](rm65_mpc_fast_group_report.md) | 历史汇报背景 |
| [R1D 资产保真讨论](r1d_situation_brief.md) | 2026-11-18 讨论，2026-12-06 移入历史目录；旧建议不作为现行决策 |
| [R1D × V12 并行修复施工单](r1d_v12_parallel_repair_plan.md) | 历史施工单，2026-11 已实施完毕，仅作实现追溯；不作为当前计划或授权依据 |

当前阅读入口：[文档首页](../README.md)、[共享架构](../architecture_and_algorithm.md)、[算法机制](../rm65_mpc_ilqr_core.md)。

## AGENTS 旧验收记录

2026-12-06 清理根文档中的逐日期记录，避免与正式报告重复维护。原文与勘误可从整理前提交恢复：

```bash
git show d6d0df8bf68ea442a5234c867365ffff3c107b6e:AGENTS.md
```

- 2026-11-18 的右臂 step 89 / 拍速 0.574 m/s 是未核实转述；2026-11-16 stage3 报告记录的是左臂 contact step 90，不能互换出处。见[原阶段报告](../experiments/reports/2026-11-16-unitree-stage3.md)。
- V12 parity 与 K-001 物理修复勘误见[parity 报告](../experiments/reports/2026-11-18-r1d-v12-parity.md)；2026-11-25 固定案例的历史数据与平台限制见[使用指南](../r1d_v12_usage.md)。这些历史记录不恢复左臂击球兼容要求，也不代表当前复测。
- 更早脚本及实验入口见[脚本归档](../../scripts/archive/README.md)。
