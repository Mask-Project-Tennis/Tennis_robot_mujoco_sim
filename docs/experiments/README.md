# 实验设计索引

> 本文档只记录实验索引与设计意图。可执行参数与结果 CSV 在 `experiment_data/expN_<name>/`
>（该目录被 `.gitignore` 忽略，仅部分批次入库；当前事实见下方「数据与报告位置」）。

> 2026-11-28 导航更新：本轮 P0–P4 已完成，P2–P4 经联合审查、修复、自动验收并合入及推送 main；最新说明见[R1D 调参指南](../r1d_tuning_guide.md)。下方未更新的历史批次状态只描述其记录时点。过程目录不随仓库分发，不作为运行依赖。

## 目录结构

```
docs/experiments/
├── README.md                ← 本文件（索引）
├── design/                  ← 实验设计文档（"做什么"：目的/假设/参数）
│   ├── _template.md
│   ├── exp1_algorithm_capability.md
│   └── ...
└── reports/                 ← 实验报告（"结果如何"：分析/结论/统计）
    ├── 2026-06-02_exp2_strict_joint.md
    └── ...
```

## 数据与报告位置

- 设计文档：`docs/experiments/design/expN_<name>.md`（“做什么”：目的/假设/参数矩阵）。
- 带日期报告：`docs/experiments/reports/YYYY-MM-DD_<topic>.md`（“结果如何”：统计/分析/结论）。
  **历史测试数量与实验数字只以这些带日期报告为准**，本索引不复述为当前事实。
- 可执行参数与结果 CSV：`experiment_data/expN_<name>/`（`config.yaml` + `results.csv` + `raw/`）。
  该目录被 `.gitignore` 忽略，仅部分批次入库；仓库当前编号已到 `exp27`，早期 exp1–exp12
  数据多以带日期报告留档，新检出仓库不保证有对应 CSV。
- 运行产物（`results/`、`experiment_data/` 下新批次）不纳入版本控制，复现时按报告中的
  命令/配置重建，不要把未跟踪目录当作长期证据源。

## 实验矩阵

| 编号 | 名称 | 设计 | 报告 | 状态 |
|------|------|------|------|------|
| exp1 | 算法能力上限 | [design](design/exp1_algorithm_capability.md) | [2026-06-03](reports/2026-06-03_exp1_algorithm_capability.md) | ✅ |
| exp2 | 严格关节约束 | [design](design/exp2_strict_joint.md) | [2026-06-04](reports/2026-06-04_exp2_v3_strict_joint.md) | ✅ |
| exp3 | TCP+关节双约束 | [design](design/exp3_tcp_joint_dual.md) | — | ✅ |
| exp4 | Tube 鲁棒性 | [design](design/exp4_tube_robustness.md) | — | ✅ |
| exp5 | 实时性能 | [design](design/exp5_realtime_performance.md) | — | ✅ |
| exp6 | 消融实验 | [design](design/exp6_ablation.md) | — | ✅ |
| exp7 | 噪声×Tube 消融 | [design](design/exp7_noise_tube_ablation.md) | [2026-06-09](reports/2026-06-09_exp7_noise_tube_ablation_v4.md) | ✅ |
| exp8 | KF 恢复实验 | [design](design/exp8_estimator_recovery.md) | [2026-06-10](reports/2026-06-10_exp8_estimator_recovery_v2.md) | ✅ |
| exp9 | 观测频率鲁棒性 | [design](design/exp9_obs_freq_robustness.md) | [2026-06-10](reports/2026-06-10_exp9_obs_freq_robustness.md) | ✅ |
| exp10 | PD 增益扫描 | [design](design/exp10_pd_scan.md) | [2026-06-13](reports/2026-06-13_exp10_pd_finetune.md) | ✅ |
| exp11 | 回归测试 | [design](design/exp11_regression.md) | [2026-06-13](reports/2026-06-13_exp11_regression.md) | ✅ |
| exp12 | 前馈补偿评估 | [design](design/exp12_feedforward.md) | [2026-06-14](reports/2026-06-14_exp12_feedforward.md) | ✅ |
| exp13 | V12 架构对比验证 | [design](design/exp13_v12_architecture_validation.md) | [2026-09-10](reports/2026-09-10_exp13_v12_arch_rerun.md) | ✅ |
| exp14 | V12 位置模式 PD 扫描 | [design](design/exp14_v12_pd_scan.md) | [2026-09-10](reports/2026-09-10_exp14_v12_pd_scan_rerun.md) | ✅ |
| exp15 | V12 多球速鲁棒性 | [design](design/exp15_v12_speed_sweep.md) | [2026-09-10](reports/2026-09-10_exp15_v12_speed_sweep_rerun.md) | ✅ |
| exp16 | 真机限位对比 | [design](design/exp16_limits_comparison.md) | [2026-09-10](reports/2026-09-10_exp16_v12_limits_rerun.md) | ✅ |
| exp17a | V12 噪声鲁棒性扫描 | — | [2026-09-10](reports/2026-09-10_exp17a_noise_sweep.md) | ✅ |
| exp17b | V12 时间×空间扰动网格 | — | [2026-09-10](reports/2026-09-10_exp17b_perturb_grid.md) | ✅ |
| exp17c | V12 观测频率退化 | — | [2026-09-10](reports/2026-09-10_exp17c_obs_freq_degradation.md) | ✅ |
| exp17d | 四档机制消融（标称） | — | [2026-09-11](reports/2026-09-11_exp17d_mechanism_ablation.md) | ✅ |
| exp17e | 扰动网格 @7 m/s 复证 | — | [2026-09-11](reports/2026-09-11_exp17e_perturb7.md) | ✅ |
| exp17f | 扰动网格机制归因 | — | [2026-09-11](reports/2026-09-11_exp17f_mechanism_perturb.md) | ✅ |
| exp17g | 空间扰动统计功效（s=0.2 角点） | — | [2026-09-11](reports/2026-09-11_exp17g_spatial_power.md) | ✅ |
| exp17h | 极端条件补强（s 扫描 + 12 m/s 角点） | [design](design/exp17h_extreme.md) | [2026-09-12](reports/2026-09-12_exp17h_extreme.md) | ✅ |
| exp17i | 限速×机制消融配对（Q5 主张证伪） | [design](design/exp17i_limits_ablation.md) | [2026-09-12](reports/2026-09-12_exp17i_limits_ablation.md) | ✅ |
| exp18 | 图资产（计时 + NPZ） | — | [2026-09-11](reports/2026-09-11_exp18_fig_assets.md) | ✅ |

### exp8 噪声×KF（测试入口）

噪声注入与 6D 卡尔曼滤波的回归入口在单元/端到端测试，而非 CSV：

- 报告：[2026-06-10 exp8 KF 恢复](reports/2026-06-10_exp8_estimator_recovery_v2.md)
  （10,000 runs 的恢复率、性能税与限制以该带日期报告为准）；
- `tests/test_ball_estimator.py`：BallEstimator 单元+集成测试；
- `tests/test_estimator_pipeline.py`：噪声→KF→规划端到端 pipeline 测试。

> 历史口径（2026-06 报告期）记为 16 + 7 个测试；2026-11-21 实际
> `pytest --collect-only` 为 44 个测试（新增 per-axis R、dt 时序等回归）。
> 引用测试数量时请带日期，或只给文件路径。

## 工程阶段报告（R1-A7-D）

| 阶段 | 报告 | 状态 |
|------|------|------|
| 阶段 0 历史基线 | [2026-11-14](reports/2026-11-14-unitree-baseline.md) | 迁入历史报告；提交及配置哈希已核对，运行结果未逐项复核 |
| 阶段 1 描述加载层 | [2026-11-14](reports/2026-11-14-unitree-stage1.md) | ✅ |
| 阶段 2 模型与运动学 | [2026-11-16](reports/2026-11-16-unitree-stage2.md) | ✅ |
| 阶段 3 七维仿真闭环 | [2026-11-16](reports/2026-11-16-unitree-stage3.md) | ✅ |
| 阶段 4 单臂驱动（软件层） | [2026-11-17](reports/2026-11-17-unitree-stage4.md) | ✅ 软件层；G3–G5 待实机 |
| 阶段 4 三项 P1 修复 | [2026-11-18](reports/2026-11-18-stage4-p1-fixes.md) | ✅ 待合并；G3–G5 未启动 |

### R1D timing 仿真设计模式

- [r1d_timing_simulation.md](design/r1d_timing_simulation.md)：R1D 右臂显式 timing 实验模式
  设计（延迟发球 / 虚拟可见 / JT↔停止对照）的语义、时间轴、安全 None 语义、`timing_report`
  与复现入口；`timing=None` 旧路径与旧产物不变。
- [r1d_timing_comparison.md](design/r1d_timing_comparison.md)：JT/stop 耗尽策略配对对照
  pilot（8 case/4 pair）的**唯一事实来源**：科学条件矩阵、清单与工具边界、身份冻结
  （统一证据模块单一入口 + tool/science 闭包 + dirty 拒绝）、执行/资源语义、提取合同
  （136/20/36 列、attempt-0、三态、all_jt 与 exhausted_jt 分列）、复用与新增责任、全矩阵门禁。
  工具 v5 的实现/文档已随前序任务收口验收（2f75bc4，`human_acceptance_only`；未合 main、未推送）；
  不改变默认策略；本次科学 pilot 报告已由用户确认验收（2026-12-05，`human_acceptance_only`；见下行）。
- [2026-12-05-r1d-timing-comparison-pilot.md](reports/2026-12-05-r1d-timing-comparison-pilot.md)：
  上述 pilot 执行报告（8 case/4 pair）。**报告的 8 个 run 全部由 f6dd4da 之前的旧 v1 工具链
  产生**，科学结论为 **0/8 `safe_complete_success`**；按当前合同身份**无法证明**
  （`identity_verified=legacy_unprovable`），只能作历史运行证据。**截至该旧报告期（B1 之前）当前
  工具没有完成任何新的真实科学验证**（历史声明；B1 已产生 v5 首个真实 8 case 数据，见下行），
  合同测试/探针只证工具行为。
  报告保留原 8 case 结果、限制与证据路径/复现命令。
- [2026-12-05-r1d-jt-pilot-validation-v1.md](reports/2026-12-05-r1d-jt-pilot-validation-v1.md)：
  v5 工具**首个真实 pilot**（8 case/4 pair 串行，基点 `2f75bc4`）。执行/身份/后端/资源完整性全部可证
  （8/8 completed、`identity_consistent=true`、0 重试 0 跳过）；科学结果 **0/8 `safe_complete_success`**
  （torque 4/4 settle 未通过、position 4/4 passive 面速度不足），安全零失败；4/4 pair 可观测
  JT 接管 57/137/166/136 步 vs stop 0 步，但**不宣布总体赢家**。旧 0/8 `legacy_unprovable` 单列、
  不混合、不算改善率；本报告已由用户确认验收（2026-12-05，`human_acceptance_only`）；勘误与停止原因调查修订已于 2026-12-05 获用户验收（`human_acceptance_only`）；后续默认设计方向为安全约束下缓停优先、力矩 PD 制动重设计/验证为 TODO（见报告 §18）；未合 main、未推送（工具 v5 软件/文档已随前序任务收口验收）。

### 工程扩展（非论文实验）

| 编号 | 名称 | 设计 | 报告 | 状态 |
|------|------|------|------|------|
| ext-rm65-joint-tracking（历史 exp17） | RM65 单关节跟踪带宽工具 | [历史设计与结果](design/exp17_joint_bandwidth.md) | — | J1/J2a/J2b 已合入本地 main（未推送）；未真机验收（2026-11-22 本地修复批次修 STEP 边界舍入口径、指标语义单一来源、汇总图来源标注、取消/中断收尾；原列的三项债务 产物隔离 JT-03 / 保存开关 JT-04 / 实验配置 JT-06 已修复——2026-11-24 合并预检 MC-18 复核，2026-11-25 更正本行状态） |
| ext-r1d-v12-tuning | R1D×V12 多 worker 调参与完整安全恢复 | [设计](design/r1d_v12_parallel_tuning.md)；[施工记录](design/r1d_v12_tuning_construction_plan.md) | [结果总览](../r1d_tuning_guide.md) | P0–P4 已完成，累计 9940 回合；仅 Linux 离线仿真，非真机/实时验收 |
| ext-r1d-v12-tuning-q0 | R1D×V12 调参 Q0 验证（新执行：100 任务 + freeze） | [设计](design/r1d_v12_parallel_tuning.md) | [2026-11-26](reports/2026-11-26-r1d-tuning-q0-validation.md) | 已完成并纳入本轮 main 交付；阶段详细计数与历史执行状态见报告；截至 2026-11-28 后续 P2–P4 也已完成，未做 Windows/真机/实时验证 |
| ext-r1d-v12-tuning-q1 | R1D×V12 调参 Q1 P1 正式执行（48 候选 × 40 案例 × 2 模式 = 3840 任务） | [设计](design/r1d_v12_parallel_tuning.md) | [2026-11-27](reports/2026-11-27-r1d-tuning-p1-execution.md) | 已完成并纳入本轮 main 交付；阶段详细计数与历史执行状态见报告；截至 2026-11-28 后续 P2–P4 也已完成，未做 Windows/真机/实时验证 |
| ext-r1d-v12-tuning-q2 | R1D×V12 调参 Q2 P1 复核与选参（3840 任务逐任务证据链复核 + 96 候选决策） | [设计](design/r1d_v12_parallel_tuning.md) | [2026-11-27](reports/2026-11-27-r1d-tuning-p1-review.md) | 已完成并纳入本轮 main 交付；阶段详细计数与历史执行状态见报告；截至 2026-11-28 后续 P2–P4 也已完成，未做 Windows/真机/实时验证 |
| ext-r1d-v12-tuning-p2 | R1D×V12 调参 P2 验证与晋级决策（每模式 4 候选 + 基线 × 200 新案例 = 2000 任务） | [设计](design/r1d_v12_parallel_tuning.md) | [2026-11-27](reports/2026-11-27-r1d-tuning-p2.md) | 2026-11-28：完成联合审查、修复及自动验收，已合入并推送 main（`75c4265`）；结果与限制见报告，非真机验收 |
| ext-r1d-v12-tuning-p3 | R1D×V12 调参 P3 物理失配压力验证（2 模式 ×（P2 晋级候选+基线）× 10 条件 × 50 新案例 = 2000 任务） | [设计](design/r1d_v12_parallel_tuning.md) | [2026-11-28](reports/2026-11-28-r1d-tuning-p3.md) | 2026-11-28：完成联合审查、修复及自动验收，已合入并推送 main（`b1d4c54`）；结果与限制见报告，非真机验收 |
| ext-r1d-v12-tuning-p4 | R1D×V12 调参 P4 锁参盲测与最终统计（2 模式 ×（P3 晋级候选+基线）× 500 新案例 = 2000 任务，nominal） | [设计](design/r1d_v12_parallel_tuning.md) | [2026-11-28](reports/2026-11-28-r1d-tuning-p4.md) | 2026-11-28：完成联合审查、修复及自动验收，已合入并推送 main（`85914aa`）；结果与限制见报告，非真机验收 |
| ext-r1d-v12 | R1D×V12 parity（T0–T9） | [设计/验收矩阵](design/r1d_v12_parity_matrix.md)；[使用与限制](../r1d_v12_usage.md) | [2026-11-18](reports/2026-11-18-r1d-v12-parity.md) | ✅ 固定案例两模式 active；留出集泛化限制如实报告；论文仍 RM-65B |
| ext-r1d-sim-integrity | R1D 仿真可信度整改（S0–S16，47 条发现） | — | [2026-11-24](reports/2026-11-24-r1d-sim-integrity.md) | ✅ 离线集成验证；三轮工程审查及定点验证完成（Codex 第三轮五项定点验收全部通过）；待用户验收；**本地已合入 main、未推送**、未真机验收（2026-11-25 B2 合并预检勘误 MC-05：原“未合并”状态已过期） |
| ext-merge-precheck-final | 2026-11-24 合并预检遗留收口（WP1–WP6，B1/B2 切片） | — | [2026-11-25](reports/2026-11-25-merge-precheck-final.md) | 2026-11-26 复核：Linux 软件范围完成（全量 5501 passed/9 skipped（collect 5509）；T0 四 NPZ 哈希不变；ruff/mypy 相对基点 0 新增）；已形成相对固定基点的单个候选提交，未合 main、未推送（审查/合并记录见任务工作流，不随仓库分发）；原生 Windows `user-deferred / pending-native`，待用户自测；未真机验收 |
| ext-objective-refactor | 目标/代价/求解器合同整改（T0–T9）与同输入四案例 A/B | 长期公式/接口见[核心文档](../rm65_mpc_ilqr_core.md)；基线探针见 `docs/architecture/objective-refactor/baseline.md`（本地不入库） | [2026-12-01](reports/2026-12-01-objective-refactor-validation.md)；[证据索引](evidence/objective-refactor-v1/README.md) | 实现 T0–T9、R1 集中审查 28 项与 R2 集中审查 8 项的实施返修已完成于本地分支 `fix/objective-refactor-v1`（实施回执见报告附录 A/B，独立审查裁决以任务记录为准）；最终受测代码 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a`/tree `ca35069ff989488128b35b79b64911efc81747aa`（R3 最终；R2 历史核验 `5153555`、R2 被审 `77a1e60`、R1 最终与 A/B/stage3 历史身份 `be0437b`、任务基点 `8f94562`、旧算法基点 `85914aa`；R3 reference 重跑登记见证据索引 §4；未合 main、未推送）；四案例输入哈希旧/新一致，目标段 schema_version=1；A 类专项结果与最终全量/静态结果见报告 §2/§2.6（最终全量 `6 failed / 6526 passed / 9 skipped / 762.42s / EXIT=1`、ruff `1969→1920 new-only=0/removed=49`、mypy `224→195 new-only=0/removed=29`；旧回执 removed=8 为去重类型数，已被精确比较纠正）；B 类旧冻结值差异 6 条逐 ID 记录（硬安全独立核验通过、3 次确定性成立），RM65 position passive 与 R1D torque 命中后 safety_filter_stop 作为效果/完成度风险保留，不调参/不改冻结断言/不重冻结；C++ 目标模式前向发散根因定位为包装层非连续切片（6875752 引入，07c1b84 修复并有回归测试），Python/C++ 共享可行基线/驻点状态机；ruff/mypy 以 8f94562 为基线 new-only=0；证据索引含完整 SHA256/稳定位置/可用性，最终验证日志稳定路径与完整哈希见报告 §2.6/§9；仅离线单次仿真，未做 Windows/真机/实时验证 |
| ext-objective-behavior-repair | 目标行为修复（objective-behavior-repair-v1，B1–R6 集中审查、D1/D2 因果收口与最终证据） | 数学/安全合同见 [核心文档](../rm65_mpc_ilqr_core.md) 与各模块 README；历史批次回执在任务记录根 | [2026-12-01](reports/2026-12-01-objective-behavior-repair.md) | 当前交付报告按三轴自洽重写：数学/接口（统一目标计值/导数、Qdu 增广、usable/converged、终端 J_vq、可行边界 FD、热启动绝对步、RM65 规划 pair 与 legacy sync/async 入口）、物理命中与完整安全（RM65 active、R1D V12 270+20/318+20、stage3 左右 222/101 步，禁止接触 0）、原精确冻结（六 nodeid 仍红，未重冻结/skip/改期望）。全量受测 `aaee090`/tree `017af40`：`6 failed / 6684 passed / 8 skipped / 1051.97s / EXIT=1`；静态多重集 ruff 1920→1894、mypy 195→191，新增 0；562 矩阵 pass168/fail6/not-reached388；C++ 门禁两处错误 skip 改明确 fail 后四 cpp 路径真实执行；stage3 left max_qdot_ratio 0.1005→0.9425（距腕限约 5.75%）醒目保留为余量风险；GLM v5 独立因果已采纳，RM65 include 变体与旧直连 E08 脚本能力边界如实记录；未合 main、未推送、未建 PR，候选先交审查 |
| ext-r1d-timing-comparison | R1D JT/延迟对照 pilot（8 case/4 pair） | [设计](design/r1d_timing_comparison.md) | [旧 pilot 2026-12-05](reports/2026-12-05-r1d-timing-comparison-pilot.md)；[v5 pilot 验证 2026-12-05](reports/2026-12-05-r1d-jt-pilot-validation-v1.md) | 工具 v5 软件/文档已随前序任务收口验收（2f75bc4，`human_acceptance_only`）；科学 pilot 报告已由用户确认验收（2026-12-05，`human_acceptance_only`），勘误/停止原因调查修订已于 2026-12-05 获用户验收（`human_acceptance_only`）；后续默认设计方向为安全约束下缓停优先、力矩 PD 制动重设计/验证为 TODO（见报告 §18）；已纳入本地 main（`2f75bc4` / `998b2d0` / `d6d0df8`；2026-12-06 核对），本次未核对远端状态；旧 pilot 8 个 run 为 **f6dd4da 之前旧 v1 工具**数据（`legacy_unprovable`，科学结论 **0/8 `safe_complete_success`**）；2026-12-05 B1 已产生 **v5 首个真实 8 case** 数据（8/8 completed、身份/后端/资源完整性可证，科学结果 **0/8 `safe_complete_success`**、安全零失败）；未运行 208+6 完整矩阵；未做 Windows/真机/实时验证 |
| ext-ball-observation-contract | 球观测合同 v1（显式时间 KF、感知数据类型与仿真/真机两模式消费者、目标/首请求同快照、timed 一次性首响应工厂） | 数学/接口合同见 [src/ilqt/README.md §感知与噪声](../../src/ilqt/README.md#感知与噪声规划层上游输入)、[src/sim/episode/README.md §球输入与时序合同](../../src/sim/episode/README.md) | [2026-12-07](reports/2026-12-07-ball-observation-contract-v1.md) | 集中审查第 1 轮（R1-01…R1-14）返修完成、待第 2 轮 review（未合并、未推送）；真实红绿：S1 22 failed→32 passed、S2 感知 72 passed、real 125 passed、S3 67 passed、S4 157 passed、S5 证据 5 passed（120.24s，4+1 回合）、R1-fix 定向回归 212+378 passed、受测提交 `b3d9de5`（父 `6277223`）；S5 真值回归返修后仍 14 passed / 5 failed（固定基点隔离树复核同败，基线既有）；静态 new-only=0（ruff 1870 vs 基线 1887；mypy 184 vs 基线 185）；R1-fix 逐问题修复位置与证据见报告 §13；仅离线仿真，未接真实传感器/SDK/DDS，未做 Windows/实时验证 | 全量回归与复现命令见报告 §7/§10/§13；仅离线仿真，未接真实传感器/SDK/DDS，未做 Windows/实时验证 |

## 文档类型说明

- **设计文档**（`design/expN_*.md`）：实验前编写，包含目的、假设、参数矩阵、脚本路径、对照分析
- **实验报告**（`reports/YYYY-MM-DD_expN_*.md`）：实验后生成，包含结果统计、Agent 数据观察、人工分析决策
- **可执行配置**（`experiment_data/expN/config.yaml`）：实际运行参数
- **结果数据**（`experiment_data/expN/results.csv`）：CSV 汇总表

## 与 Skill 的关系

- **Skill**（`skills/experiment_design.md`）：描述"如何做实验"（流程、模板、规范）
- **设计文档**（`docs/experiments/design/`）：描述"做什么实验"（设计、参数、假设）
- **实验报告**（`docs/experiments/reports/`）：描述"实验结果如何"（分析、结论）
- **数据目录**（`experiment_data/`）：存放"实验结果"（CSV、日志、NPZ）
