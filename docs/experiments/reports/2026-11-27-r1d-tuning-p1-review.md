# R1D×V12 调参 P1 复核与选参报告（Q2，3840 任务全量重评分，2026-11-27 新核验）

- **任务**：`tuning-p1-review`（队列 Q2，plan revision 2，首个实现派发）；仅结论、不启动 P2–P4。
- **科学版本**：commit `b9b00bd4e9e1ea75123c545f626ae0e6dc33ac60`，tree `ac3808f38c970ceeb39ddc28aa8b502c07370ac1`，
  code identity `e2d1382ce6957ab93367b83f3e55d1b5f9df4ee884f826a45130506cd6b885c8`；固定 detached，工作区 clean。
- **执行后端**：全部 3840 个 attempt 的 `v12_episode.json` 实际 `backend.effective="python-fd"`（C++ `.so` 未被使用，见 §3.1）。
- **campaign**：`r1d-t7-fb636f7d560c`（P1 阶段，run `20261126T181450Z-dce385f93fb4`），计划 3840 任务；冻结 `freeze.json` sha `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3`。
- **报告 base**：committed main `598eb0740409ca1d04d366fef40ae8f9d0b222a9`（tree `0d7375d039163c6cb3ebcdd7ad397a25c99d777b`，Q1 已接受），本报告在独立中性分支 `tuning-p1-review-report` 的单个未发布候选提交中交付；该候选已通过唯一一次只读 GLM-5.4/high 前置审查并按证据修订（§6.9）。
- **结果轴**：完整安全成功（`safe_complete_success`）947/3840；`status=ok` 1373/3840（ok 不等于成功，二者不可混用）。
- **选参**：每模式 4 个非基线候选（torque 4、position 4），无禁止接触/数值发散硬否决；决策写入 `decisions/P1.json`（v2）。
- **决策**：sha256 `cab44d722c577c6930a73c4a40e6f5d7c903561c10246120d0aeb0ab0edc4ee0`，payload sha256 `36330d00cb6bc8005cb7abd48ec1d10cf59e9971a05bedd582193612bc362fd9`。
- **范围**：仅 Linux x86_64 + Python FD 的离线仿真；未做真机/Windows/实时验证；本报告不含统计确认结论（P1 不要求）。

## 1. 结论摘要

1. **执行事实独立复核通过**：S0 阶段身份 57/57、S1 逐任务完整复核 18/18、S1b 快照清单绑定 5/5、S2 候选分析 14/14、S3 决策校验全部通过（§6）。3840 个 P1 attempt 全部 only-`attempt-0001`、全部 `validated`、终态仅 ok/failed、无 timeout/interrupted/invalid/unknown 升级；两模式合计 ok 1373 / failed 2467 / 完整安全成功 947，与 Q1 执行事实逐项一致。
2. **逐任务证据链全量重算**：对 3840 个 attempt 用冻结版本 API 全量重评分，重评分结果与存储 `evaluation.json` 逐位相等；completion 声明的 8 项产物逐项 path/size/sha256 校验；`artifact_commit.json` 的 32 个文件逐项独立校验（122,880 文件 / 52.545 GiB），并与 `snapshot/manifest.json` 的 5+23+22 项逐项绑定（§6.2–§6.3）。
3. **96 候选表**：2 模式×48 候选（含基线）各 40 个计划案例，所有排名率分母=40；无 unknown，无禁止接触，无数值发散。硬否决从未触发（§5.1–§5.3）。
4. **选参结论**（固定四键排序，§5.4）：torque 4 个候选完整安全成功率 35%–45%（14–18/40）；position 4 个候选 90%–97.5%（36–39/40）；两者均无并列越界（边界后无同分候选）。
5. **决策与报告一致**：`decisions/P1.json` 由冻结入口 `summarize_campaign(catalog, phase='P1')` 写入，`validate_phase_decision(require_source_verification=True)` 通过；本报告选择的 8 个 candidate_id、排序、分母与决策逐项一致。
6. **科学性边界**：P1 只提供名义条件下固定网格的选参依据；不要求也不声称“点估计高于基线”的统计确认（该门槛属 P2），不宣称实时/真机/Windows，不把建议当实验结果。

## 2. 范围与不可声称

- **阶段定位**：本文是 P1（粗搜）的复核与选参报告。P1 的决策规则是每模式至多 4 个非基线候选进入 P2；P1 明确**不要求**统计证明，也不把“点估计超过基线”当作晋级条件（该条件属 P2 门槛，见设计 §4/§5）。
- **不可做的推断**：40 个共用案例 × 96 候选在同一 case 上相关、固定网格非随机抽样；因此不做池化二项 CI、不用多重搜索 p 值作确认结论，也不声称候选在更大分布上优于基线。Q1 早期派生 summary 中的池化二项区间字段属于已知不正确口径，本报告未复用。冻结入口本次仍输出 `success_rate_ci95` 字段（例如 summary_overall 中 pooled 3840 口径），但**本报告不引用、不据此下任何统计结论**。
- **仅名义条件**：P1 全部任务 `physics_condition_id=nominal`；未覆盖噪声、速度/物理失配（P3）与锁参盲测（P4），这些数据集在本任务中未生成、未读取。
- **离线量级**：所有墙钟为离线仿真时间（Python FD），不是实时性能；不得外推为实时/真机指标。
- **未验收项**：未连接硬件/SDK/DDS；原生 Windows 由用户后验；本报告不构成实机或 Windows 验收。
- **原始数据**：campaign 原始数据（P0+P1 纯文件字节 58,550,980,077 B≈54.530 GiB；仅 P1 57,066,520,216 B≈53.147 GiB；`du -sb` 含目录 apparent size 58,728,926,701 B≈54.696 GiB）保留在本地 `experiment_data/`（不入库）；本报告只嵌入可复核的 96 行候选表与证据哈希。

## 3. 代码环境与运行参数

### 3.1 科学身份与执行环境

| 项 | 值 |
|---|---|
| 科学 runtime | `/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-tuning-campaign`（detached，clean） |
| 科学 commit / tree | `b9b00bd4e9e1ea75123c545f626ae0e6dc33ac60` / `ac3808f38c970ceeb39ddc28aa8b502c07370ac1` |
| code identity | `e2d1382ce6957ab93367b83f3e55d1b5f9df4ee884f826a45130506cd6b885c8` |
| C++ 扩展 sha256 | `72287663fcf59b71c1bbe8ef56bc09d92a12ea1019daf26e2bbda6a71cf4be04`（构建存在但 P1 未使用） |
| 实际执行后端 | `python-fd`（3840/3840，逐 attempt 从 `v12_episode.json` 读取并校验） |
| Python | 3.11.16（`/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python`） |
| NumPy / MuJoCo | 2.4.6 / 3.9.0；Linux x86_64，`LD_LIBRARY_PATH` 前置 MuJoCo 包目录；OMP/OPENBLAS/MKL/NUMEXPR 线程=1 |
| 评分合同版本 | `legacy_v1`（3840/3840 唯一） |

### 3.2 报告 Git 与提交

- 报告 base：`598eb0740409ca1d04d366fef40ae8f9d0b222a9`（tree `0d7375d039163c6cb3ebcdd7ad397a25c99d777b`，Q1 已接受）。
- 报告分支：`tuning-p1-review-report`，独立工作树 `.worktrees/tuning-p1-review-report`；相对 base 仅 1 个候选提交，作者/提交者均为已核实用户身份 `Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`（提交对象在审查记录中核对）。首版候选形成于 2026-11-27 07:17 +0800；经唯一一次只读 GLM-5.4/high 前置审查后，按证据修订并以 amend 保持同一未发布候选提交（当前对象 SHA/tree 见提交记录与 `.workflow/tuning-p1-review/glm-review/`，§6.9）。Codex 第 1 轮集中审查提出 2 项 P2 与 1 项 P3，第 2 轮集中审查提出 1 项 P2（重验入口依赖临时报告工作树）与 1 项 P3（文档命令块不可解析），均已按证据在同一提交内集中修订（§6.9/§7）；截至本修订，第 3 轮完整复核仍未进行。
- 本任务未合并 main、未 push、未清理任何既有分支/worktree；用户主树 12 项 dirty 与 index/stash/hold 均保持只读（§6.6）。

### 3.3 运行参数与耗时

| 项 | 值 |
|---|---|
| run id | `20261126T181450Z-dce385f93fb4` |
| 开始 / 结束（UTC） | `2026-11-26T18:14:50.870853+00:00` / `2026-11-26T22:00:26.562600+00:00` |
| 运行墙钟 | 13535.7 s（≈3.76 h） |
| 计划任务 / 实际任务 | 3840 / 3840 |
| workers / timeout | 8 / 900 s |
| 单回合墙钟合计（`completion.metrics.run_metrics.wall_time_s`） | 101943.3 s（均值 26.55 s，中位 20.97 s） |
| 单回合墙钟合计（`process.json` 的 `wall_time_s`） | 108161.2 s（均值 28.17 s，中位 23.01 s） |
| 深核验字节（P1 32 文件/attempt，`artifact_commit` 清单） | 56,419,970,704 B（52.545 GiB） |
| completion 声明 8 项产物（仅 P1 / P0+P1） | 1,341,210,793 B（1.249 GiB）/ 1,374,098,360 B（1.280 GiB） |
| raw 纯文件字节（P0+P1 / 仅 P1） | 58,550,980,077 B（54.530 GiB）/ 57,066,520,216 B（53.147 GiB） |
| raw `du -sb`（含 43,341 个目录（含 raw 根）的 st_size 合计 177,946,624 B） | 58,728,926,701 B（54.696 GiB）；`du -sk` 分配量 57,732,252 KiB（55.058 GiB） |
| raw 内 9 类未声明文件（P0+P1 / 仅 P1） | 161,563,297 B（154.1 MiB）/ 157,080,303 B（149.8 MiB）；逐类见 §6.3 |
| 资源 | workers=8；未发生 timeout/中断；本机 24 核 / 62 GiB RAM |

墙钟口径：上表 `completion` 行取 `completion.json.metrics.run_metrics.wall_time_s`（与 `results.csv.wall_time_s` 最大差 5e-7），不是 `completion.json` 顶层 `wall_time_s`（103992.1 s）；`process` 行取 `process.json` 的 `wall_time_s`。深核验字节是 S1b 对 `artifact_commit` 32 条目重算的文件总量，不是 P1 全部落盘字节。

### 3.4 科学协议

`protocol.json`（13 键，以文件 sha256 覆盖全量）冻结关键字段（非全量，此处列出 10 键）：`contact_deadline_step=400`、`contact_min_face_speed_m_s=0.3`、`min_post_contact_steps=100`、`settle_window_steps=20`、`qdot_limit_rad_s=0.5`、`qdot_ratio_limit=0.1`、`tcp_limit_m_s=0.1`、`total_steps=500`、`timeout_s=900.0`、`protocol_version=v1`；其余 3 键为 `k_hit_remaining=99`、`legacy_post_hit_hold_steps=20`、`recovery_hold=true`。任务文件 `tasks/P1.jsonl` sha256 `7b8867e05e3ad6060fe35ff7d11264816bb250d37523376e57da797b0c646d60`；`results.csv` sha256 `2cbde81ab2475a95507da90235978a0bc44ee816aec0cf1b9f1246d607f86e42`。

## 4. 实验身份与计划

- **候选集**：2 模式各 48 个配置（1 基线 + 47 非基线），共 96 个；`reports/candidate_manifest.json` `candidates_sha256=bddb13f6769c5d4afb8fb8726c3cb3e619cd8a09aaa65f2fef026d119144c01b`，generator `r1d_tuning_candidate_v1`。
- **基线**：torque `torque-00a3d03eb5c9edf4`；position `position-9a687629c45c650b`（均来自本 P1 同版本、同 case 集）。
- **案例集**：两模式共用 40 个 P1 case（seed 11000–11039，名义分布）；同一 case 被 96 个候选消费，候选增益不参与来球生成。
- **任务**：3840 个不可变任务（96 候选 × 40 case），每任务恰一个 `attempt-0001`；无重试、无追加 attempt。
- **阶段闭合**：两模式各 planned=1920 / terminal=1920；`phase_closed=true`（保守快速通读 + 冻结 API 全量复核双重确认）。
- **冻结门禁**：`reports/freeze.json` 7 项检查 `candidate_wiring`=True、`evidence_integrity`=True、`p0_complete`=True、`parallel_equivalence`=True、`physics_consistency`=True、`regression`=True、`resume_integrity`=True；freeze sha256 `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3`；P0 tasks/summary 摘要由 gate 重算通过。
- **P0 定位**：P0（100 任务，seed 10000–10049）仅作诊断/吞吐参考，不参与 Q2 候选选择，也不与 P1 同案例集混比（§5.5）。

## 5. 正式结果

### 5.1 分模式计数（分母=计划任务数）

| 指标 | torque | position | 合计 |
|---|---|---|---|
| 计划任务 | 1920 | 1920 | 3840 |
| status=ok | 260 | 1113 | 1373 |
| status=failed | 1660 | 807 | 2467 |
| 完整安全成功 | 130 | 817 | 947 |
| 合格接触 | 825 | 821 | 1646 |
| 触后安全停止 | 695 | 4 | 699 |
| settle_ok | 260 | 1207 | 1467 |
| 禁止接触 | 0 | 0 | 0 |
| 数值发散 | 0 | 0 | 0 |
| unknown | 0 | 0 | 0 |

- 完整安全成功率：torque 6.77%（130/1920），position 42.55%（817/1920），合计 24.66%（947/3840）。
- `status=ok` 但非完整安全成功：426 条，其中 `no_qualified_contact:no_physical_contact` 232 条、`no_qualified_contact:face_speed_too_low` 194 条，**触后安全停止 0 条**；全部 699 条触后安全停止均为 `status=failed`（见 §5.2 交叉表与 §5.2.1 代表证据）。该差值来自 ok 轴与成功轴不同，不能把 `status=ok` 计为成功。

### 5.2 失败分类

| failure_reason | torque | position | 合计 |
|---|---|---|---|
| (空)=完整安全成功，无 failure_reason | 130 | 817 | 947 |
| no_qualified_contact:face_speed_too_low | 349 | 64 | 413 |
| no_qualified_contact:no_physical_contact | 746 | 1035 | 1781 |
| safety_filter_stop_after_contact | 695 | 4 | 699 |

- 触后停止条件率（诊断，分母=合格接触数）：torque 84.24%（695/825），position 0.49%（4/821）。该条件率仅作诊断，选参排序仍使用计划分母 40（§5.4）。

按 `status × failure_reason` 交叉（本次从 3840 条原始 attempt 的 `evaluation.json`/`completion.json` 重算，独立于 results.csv）：

| status | failure_reason | torque | position | 合计 |
|---|---|---|---|---|
| failed | no_qualified_contact:face_speed_too_low | 219 | 0 | 219 |
| failed | no_qualified_contact:no_physical_contact | 746 | 803 | 1549 |
| failed | safety_filter_stop_after_contact | 695 | 4 | 699 |
| ok | 空=完整安全成功 | 130 | 817 | 947 |
| ok | no_qualified_contact:face_speed_too_low | 130 | 64 | 194 |
| ok | no_qualified_contact:no_physical_contact | 0 | 232 | 232 |

#### 5.2.1 失败类代表证据（每类非零失败一条；3840 条全量可复核）

代表样本按同 `(status, failure_reason)` 桶内 `task_id` 字典序最小确定；关键判定字段取自 `evaluation.json`，`evaluation_sha256` 由本次修订从原始文件重算。`unknown` 类计数为 0，故无代表样本。

- **`no_qualified_contact:no_physical_contact`（failed，合计 1549 条）**：task `0008f6ca33ad2896033195352e3b90da93ad1cbc48352989ed8f541e2236ab29`，case `case-b4f95a2bfeab0395`，attempt `raw/0008f6ca33ad2896033195352e3b90da93ad1cbc48352989ed8f541e2236ab29/attempt-0001`；关键字段 `status=failed`、`contact_success=false`、`hit_type=miss`、`contact_step=-1`、`face_speed_m_s=0.0`、`post_contact_steps=0`、`stop_after_contact=false`、`settle_ok=false`；`raw/0008f6ca33ad2896033195352e3b90da93ad1cbc48352989ed8f541e2236ab29/attempt-0001/evaluation.json` sha256 `677b8456184717eede188a7b221d426115cc97bbda93399cee4ded0523cf67b6`。
- **`no_qualified_contact:face_speed_too_low`（failed，合计 219 条）**：task `077ac3ba8baba1110c20c80d23e51e71743f5d0b1800f37bd5329f2169335758`，case `case-9942c441a4fe240c`，attempt `raw/077ac3ba8baba1110c20c80d23e51e71743f5d0b1800f37bd5329f2169335758/attempt-0001`；关键字段 `status=failed`、`contact_success=false`、`hit_type=passive`、`contact_step=239`、`face_speed_m_s=0.13293311721900428`、`post_contact_steps=61`、`stop_after_contact=false`、`settle_ok=false`；`raw/077ac3ba8baba1110c20c80d23e51e71743f5d0b1800f37bd5329f2169335758/attempt-0001/evaluation.json` sha256 `21822b530120cd065ca4ce9aeec29c06d68f283f2ad5caa690af663434e43b8f`。
- **`safety_filter_stop_after_contact`（failed，合计 699 条）**：task `012c5f589104da6effb95c1d515892f12043633526cb88463f00a121aac50b4e`，case `case-9942c441a4fe240c`，attempt `raw/012c5f589104da6effb95c1d515892f12043633526cb88463f00a121aac50b4e/attempt-0001`；关键字段 `status=failed`、`contact_success=true`、`hit_type=active`、`contact_step=245`、`face_speed_m_s=0.7103415999207435`、`post_contact_steps=8`、`stop_after_contact=true`、`settle_ok=false`；`raw/012c5f589104da6effb95c1d515892f12043633526cb88463f00a121aac50b4e/attempt-0001/evaluation.json` sha256 `0ee20e4dc96ab331e13add69b4bc3c4cbfc21cd76cf8392fcbaaa905c1b6f819`。
- **`no_qualified_contact:no_physical_contact`（ok 行，§5.1 的 232 条之一，合计 232 条）**：task `02760ca3dc6e5c19a19be660e2f475c443ad22535b98a0fedd6dd93692ea6dfd`，case `case-09cd514d1f056300`，attempt `raw/02760ca3dc6e5c19a19be660e2f475c443ad22535b98a0fedd6dd93692ea6dfd/attempt-0001`；关键字段 `status=ok`、`contact_success=false`、`hit_type=miss`、`contact_step=-1`、`face_speed_m_s=0.0`、`post_contact_steps=0`、`stop_after_contact=false`、`settle_ok=true`；`raw/02760ca3dc6e5c19a19be660e2f475c443ad22535b98a0fedd6dd93692ea6dfd/attempt-0001/evaluation.json` sha256 `aff1949f8c68e9db3fb2ce8081a858e5726c755976060f90ba8925f8f826d9b3`。
- **`no_qualified_contact:face_speed_too_low`（ok 行，§5.1 的 194 条之一，合计 194 条）**：task `000c55a76a3b3bb6cdd4c68c13062e12d68d08fc9e1115bf33a61b1a03ea633f`，case `case-d83bb0589e619cf2`，attempt `raw/000c55a76a3b3bb6cdd4c68c13062e12d68d08fc9e1115bf33a61b1a03ea633f/attempt-0001`；关键字段 `status=ok`、`contact_success=false`、`hit_type=passive`、`contact_step=246`、`face_speed_m_s=0.21050665387550607`、`post_contact_steps=253`、`stop_after_contact=false`、`settle_ok=true`；`raw/000c55a76a3b3bb6cdd4c68c13062e12d68d08fc9e1115bf33a61b1a03ea633f/attempt-0001/evaluation.json` sha256 `e38f8946af20aa9c7d1045c1ef828bb0bceb21a3971cb378c4844d22c4643609`。

### 5.3 逐候选表（96 行，分母=每候选 40 计划案例）

图例：★=入选 P2 的 4 个非基线候选；B=基线；`—`=未入选非基线候选；排序为模式内固定四键全序（含基线）。

#### torque（48 候选）

| 排序 | candidate_id | 基线 | success/40 | 完整安全成功率 | forbidden/40 | 触后停止/40 | 触后停止率(计划分母) | 合格接触后停止率 | contact/40 | unknown | settle_ok | 中位墙钟 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | torque-ddf3a932d1cfe3d2 | ★ | 18/40 | 45.00% | 0/40 | 1/40 | 2.50% | 5.26%（1/19） | 19/40 | 0 | 18 | 33.73 |
| 2 | torque-ef7a94217867e364 | ★ | 18/40 | 45.00% | 0/40 | 1/40 | 2.50% | 5.26%（1/19） | 19/40 | 0 | 18 | 33.79 |
| 3 | torque-ff8d4e9bcdf8c0df | ★ | 14/40 | 35.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/14） | 14/40 | 0 | 19 | 33.41 |
| 4 | torque-c60d3864f7a21878 | ★ | 14/40 | 35.00% | 0/40 | 4/40 | 10.00% | 22.22%（4/18） | 18/40 | 0 | 14 | 34.29 |
| 5 | torque-f6d9a3afcd00fa3b | — | 10/40 | 25.00% | 0/40 | 5/40 | 12.50% | 33.33%（5/15） | 15/40 | 0 | 10 | 33.67 |
| 6 | torque-a6d19bc18181e71e | — | 9/40 | 22.50% | 0/40 | 9/40 | 22.50% | 50.00%（9/18） | 18/40 | 0 | 9 | 33.43 |
| 7 | torque-91e3bfcdc9ada23d | — | 7/40 | 17.50% | 0/40 | 11/40 | 27.50% | 61.11%（11/18） | 18/40 | 0 | 7 | 33.36 |
| 8 | torque-ea2e2749482022ef | — | 4/40 | 10.00% | 0/40 | 1/40 | 2.50% | 20.00%（1/5） | 5/40 | 0 | 4 | 34.09 |
| 9 | torque-50b06405d78d7769 | — | 4/40 | 10.00% | 0/40 | 4/40 | 10.00% | 50.00%（4/8） | 8/40 | 0 | 34 | 33.67 |
| 10 | torque-22f52ffb88be812d | — | 4/40 | 10.00% | 0/40 | 36/40 | 90.00% | 90.00%（36/40） | 40/40 | 0 | 4 | 33.81 |
| 11 | torque-9e7d923f4816842b | — | 4/40 | 10.00% | 0/40 | 36/40 | 90.00% | 90.00%（36/40） | 40/40 | 0 | 4 | 33.83 |
| 12 | torque-6ac025565e7fa526 | — | 3/40 | 7.50% | 0/40 | 7/40 | 17.50% | 70.00%（7/10） | 10/40 | 0 | 3 | 34.05 |
| 13 | torque-c94564ecefa282f2 | — | 3/40 | 7.50% | 0/40 | 7/40 | 17.50% | 70.00%（7/10） | 10/40 | 0 | 3 | 33.80 |
| 14 | torque-2103f87486d05f34 | — | 3/40 | 7.50% | 0/40 | 16/40 | 40.00% | 84.21%（16/19） | 19/40 | 0 | 3 | 33.67 |
| 15 | torque-93521ae3b9e41d36 | — | 3/40 | 7.50% | 0/40 | 16/40 | 40.00% | 84.21%（16/19） | 19/40 | 0 | 3 | 33.36 |
| 16 | torque-fe45d001cb728629 | — | 3/40 | 7.50% | 0/40 | 16/40 | 40.00% | 84.21%（16/19） | 19/40 | 0 | 3 | 33.92 |
| 17 | torque-44155679d6ef1632 | — | 2/40 | 5.00% | 0/40 | 6/40 | 15.00% | 75.00%（6/8） | 8/40 | 0 | 2 | 33.92 |
| 18 | torque-5e1b5a8794ab8573 | — | 2/40 | 5.00% | 0/40 | 8/40 | 20.00% | 80.00%（8/10） | 10/40 | 0 | 2 | 33.86 |
| 19 | torque-a8dcc59e204a7b12 | — | 1/40 | 2.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/1） | 1/40 | 0 | 19 | 33.73 |
| 20 | torque-d3d28989a9c46bd8 | — | 1/40 | 2.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/1） | 1/40 | 0 | 18 | 33.62 |
| 21 | torque-c23074651554810f | — | 1/40 | 2.50% | 0/40 | 4/40 | 10.00% | 80.00%（4/5） | 5/40 | 0 | 1 | 33.77 |
| 22 | torque-13474b13dae3c20f | — | 1/40 | 2.50% | 0/40 | 5/40 | 12.50% | 83.33%（5/6） | 6/40 | 0 | 1 | 34.03 |
| 23 | torque-0614bdec4118b94d | — | 1/40 | 2.50% | 0/40 | 7/40 | 17.50% | 87.50%（7/8） | 8/40 | 0 | 1 | 34.24 |
| 24 | torque-19f8c3b66f255976 | — | 0/40 | 0.00% | 0/40 | 0/40 | 0.00% | null（分母 0） | 0/40 | 0 | 19 | 33.85 |
| 25 | torque-41163a751da6ff34 | — | 0/40 | 0.00% | 0/40 | 0/40 | 0.00% | null（分母 0） | 0/40 | 0 | 15 | 33.50 |
| 26 | torque-a20e468fb6be10c0 | — | 0/40 | 0.00% | 0/40 | 3/40 | 7.50% | 100.00%（3/3） | 3/40 | 0 | 17 | 33.82 |
| 27 | torque-8ec9d6ed88dc5539 | — | 0/40 | 0.00% | 0/40 | 5/40 | 12.50% | 100.00%（5/5） | 5/40 | 0 | 0 | 33.99 |
| 28 | torque-28d0ec34efe8238f | — | 0/40 | 0.00% | 0/40 | 6/40 | 15.00% | 100.00%（6/6） | 6/40 | 0 | 0 | 34.01 |
| 29 | torque-f9e75017fd953f11 | — | 0/40 | 0.00% | 0/40 | 6/40 | 15.00% | 100.00%（6/6） | 6/40 | 0 | 1 | 33.65 |
| 30 | torque-076753945a19e190 | — | 0/40 | 0.00% | 0/40 | 7/40 | 17.50% | 100.00%（7/7） | 7/40 | 0 | 1 | 33.69 |
| 31 | torque-aa0d77f7da181d56 | — | 0/40 | 0.00% | 0/40 | 7/40 | 17.50% | 100.00%（7/7） | 7/40 | 0 | 0 | 33.83 |
| 32 | torque-dc96f3937317eb0e | — | 0/40 | 0.00% | 0/40 | 7/40 | 17.50% | 100.00%（7/7） | 7/40 | 0 | 7 | 33.47 |
| 33 | torque-40f596446e6570b9 | — | 0/40 | 0.00% | 0/40 | 8/40 | 20.00% | 100.00%（8/8） | 8/40 | 0 | 0 | 33.86 |
| 34 | torque-be86afb9746af930 | — | 0/40 | 0.00% | 0/40 | 9/40 | 22.50% | 100.00%（9/9） | 9/40 | 0 | 0 | 33.44 |
| 35 | torque-94b1b8519db87beb | — | 0/40 | 0.00% | 0/40 | 10/40 | 25.00% | 100.00%（10/10） | 10/40 | 0 | 0 | 33.91 |
| 36 | torque-219ebfb0669a3a45 | — | 0/40 | 0.00% | 0/40 | 15/40 | 37.50% | 100.00%（15/15） | 15/40 | 0 | 0 | 33.27 |
| 37 | torque-25d931f27a1c232e | — | 0/40 | 0.00% | 0/40 | 19/40 | 47.50% | 100.00%（19/19） | 19/40 | 0 | 0 | 33.76 |
| 38 | torque-0b896aa03b0f94a8 | — | 0/40 | 0.00% | 0/40 | 33/40 | 82.50% | 100.00%（33/33） | 33/40 | 0 | 0 | 34.24 |
| 39 | torque-3fff033a0d47a1eb | — | 0/40 | 0.00% | 0/40 | 33/40 | 82.50% | 100.00%（33/33） | 33/40 | 0 | 0 | 34.01 |
| 40 | torque-e36a07c988fdb0b1 | — | 0/40 | 0.00% | 0/40 | 33/40 | 82.50% | 100.00%（33/33） | 33/40 | 0 | 0 | 33.64 |
| 41 | torque-0bf7b9b657af2a97 | — | 0/40 | 0.00% | 0/40 | 34/40 | 85.00% | 100.00%（34/34） | 34/40 | 0 | 0 | 34.04 |
| 42 | torque-3412e2d3186b24a2 | — | 0/40 | 0.00% | 0/40 | 34/40 | 85.00% | 100.00%（34/34） | 34/40 | 0 | 0 | 33.83 |
| 43 | torque-372ac320312d00fd | — | 0/40 | 0.00% | 0/40 | 35/40 | 87.50% | 100.00%（35/35） | 35/40 | 0 | 0 | 34.25 |
| 44 | torque-96adf979ad4c32d6 | — | 0/40 | 0.00% | 0/40 | 35/40 | 87.50% | 100.00%（35/35） | 35/40 | 0 | 0 | 33.74 |
| 45 | torque-2d1a1117f7148d4f | — | 0/40 | 0.00% | 0/40 | 36/40 | 90.00% | 100.00%（36/36） | 36/40 | 0 | 0 | 34.07 |
| 46 | torque-00a3d03eb5c9edf4 | B | 0/40 | 0.00% | 0/40 | 40/40 | 100.00% | 100.00%（40/40） | 40/40 | 0 | 0 | 34.33 |
| 47 | torque-07b28d37953bd4be | — | 0/40 | 0.00% | 0/40 | 40/40 | 100.00% | 100.00%（40/40） | 40/40 | 0 | 0 | 33.91 |
| 48 | torque-7ca6d1e4bbcf5122 | — | 0/40 | 0.00% | 0/40 | 40/40 | 100.00% | 100.00%（40/40） | 40/40 | 0 | 0 | 34.17 |

#### position（48 候选）

| 排序 | candidate_id | 基线 | success/40 | 完整安全成功率 | forbidden/40 | 触后停止/40 | 触后停止率(计划分母) | 合格接触后停止率 | contact/40 | unknown | settle_ok | 中位墙钟 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | position-dc1751e0c1e37b6a | ★ | 39/40 | 97.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/39） | 39/40 | 0 | 39 | 19.59 |
| 2 | position-7160dcfbeaaeb0c7 | ★ | 37/40 | 92.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/37） | 37/40 | 0 | 38 | 19.42 |
| 3 | position-149c25d87cf6c27c | ★ | 36/40 | 90.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/36） | 36/40 | 0 | 39 | 19.23 |
| 4 | position-a6535fcc274fb378 | ★ | 36/40 | 90.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/36） | 36/40 | 0 | 36 | 19.61 |
| 5 | position-9aef57cc0131d3f8 | — | 28/40 | 70.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/28） | 28/40 | 0 | 28 | 19.46 |
| 6 | position-a9312aad1cbeaada | — | 28/40 | 70.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/28） | 28/40 | 0 | 33 | 19.43 |
| 7 | position-fa8a28653eaad1c5 | — | 25/40 | 62.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/25） | 25/40 | 0 | 25 | 19.12 |
| 8 | position-02663dd149cdb493 | — | 24/40 | 60.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/24） | 24/40 | 0 | 24 | 19.01 |
| 9 | position-6f18a1c793c4d2c8 | — | 24/40 | 60.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/24） | 24/40 | 0 | 32 | 19.27 |
| 10 | position-1089509685676863 | — | 23/40 | 57.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/23） | 23/40 | 0 | 24 | 18.96 |
| 11 | position-17570808c6ef30ca | — | 23/40 | 57.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/23） | 23/40 | 0 | 33 | 19.13 |
| 12 | position-3a56575c2d26124f | — | 23/40 | 57.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/23） | 23/40 | 0 | 24 | 18.95 |
| 13 | position-4d429d66aea4d2c0 | — | 23/40 | 57.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/23） | 23/40 | 0 | 23 | 19.06 |
| 14 | position-e76c36500931ed7a | — | 22/40 | 55.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/22） | 22/40 | 0 | 24 | 19.04 |
| 15 | position-2dfd2e8626cbb1e5 | — | 21/40 | 52.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/21） | 21/40 | 0 | 23 | 18.91 |
| 16 | position-4a0aed8393802acc | — | 21/40 | 52.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/21） | 21/40 | 0 | 31 | 19.07 |
| 17 | position-c1758d3dd59912c4 | — | 21/40 | 52.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/21） | 21/40 | 0 | 24 | 19.01 |
| 18 | position-8810413b6181cfd2 | — | 20/40 | 50.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/20） | 20/40 | 0 | 20 | 18.91 |
| 19 | position-cf5485853c1fce3d | — | 20/40 | 50.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/20） | 20/40 | 0 | 34 | 18.90 |
| 20 | position-05214810d8a41b2c | — | 19/40 | 47.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/19） | 19/40 | 0 | 21 | 18.78 |
| 21 | position-81a2e508d571c419 | — | 19/40 | 47.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/19） | 19/40 | 0 | 19 | 18.84 |
| 22 | position-b15541f930acc0be | — | 19/40 | 47.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/19） | 19/40 | 0 | 31 | 18.98 |
| 23 | position-f60198f283b0b492 | — | 19/40 | 47.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/19） | 19/40 | 0 | 25 | 19.17 |
| 24 | position-b88bded41a227bc1 | — | 19/40 | 47.50% | 0/40 | 1/40 | 2.50% | 5.00%（1/20） | 20/40 | 0 | 19 | 19.45 |
| 25 | position-5fb549d6adc9d0b8 | — | 18/40 | 45.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/18） | 18/40 | 0 | 20 | 19.12 |
| 26 | position-9a687629c45c650b | B | 18/40 | 45.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/18） | 18/40 | 0 | 19 | 18.81 |
| 27 | position-c23fd345008e93c0 | — | 18/40 | 45.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/18） | 18/40 | 0 | 20 | 19.27 |
| 28 | position-60f9a65ee0466068 | — | 17/40 | 42.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/17） | 17/40 | 0 | 17 | 19.12 |
| 29 | position-22b0f4767ae663c0 | — | 16/40 | 40.00% | 0/40 | 1/40 | 2.50% | 5.88%（1/17） | 17/40 | 0 | 16 | 19.28 |
| 30 | position-04c25c3a3de95859 | — | 14/40 | 35.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/14） | 14/40 | 0 | 25 | 19.26 |
| 31 | position-89ac2664a317850f | — | 14/40 | 35.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/14） | 14/40 | 0 | 30 | 19.48 |
| 32 | position-860ae565464306ec | — | 13/40 | 32.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/13） | 13/40 | 0 | 13 | 19.01 |
| 33 | position-35571c012db6c6f5 | — | 10/40 | 25.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/10） | 10/40 | 0 | 33 | 19.38 |
| 34 | position-466cde6a0c6a9484 | — | 10/40 | 25.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/10） | 10/40 | 0 | 24 | 19.22 |
| 35 | position-81d86394052ecc55 | — | 10/40 | 25.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/10） | 10/40 | 0 | 23 | 19.17 |
| 36 | position-6445cd96a4d786ad | — | 9/40 | 22.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/9） | 9/40 | 0 | 27 | 19.38 |
| 37 | position-cd824be88621924e | — | 9/40 | 22.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/9） | 9/40 | 0 | 24 | 19.19 |
| 38 | position-c1f9229a8b9eda82 | — | 7/40 | 17.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/7） | 7/40 | 0 | 25 | 19.09 |
| 39 | position-cff63e1e4dfe6d13 | — | 7/40 | 17.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/7） | 7/40 | 0 | 25 | 18.97 |
| 40 | position-eeb636222161097b | — | 7/40 | 17.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/7） | 7/40 | 0 | 27 | 19.23 |
| 41 | position-beb372d5d2250d1e | — | 7/40 | 17.50% | 0/40 | 2/40 | 5.00% | 22.22%（2/9） | 9/40 | 0 | 7 | 18.76 |
| 42 | position-69fddd27abb17352 | — | 6/40 | 15.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/6） | 6/40 | 0 | 20 | 18.92 |
| 43 | position-4df8802313adf030 | — | 5/40 | 12.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/5） | 5/40 | 0 | 36 | 19.41 |
| 44 | position-a838511c1ec92170 | — | 5/40 | 12.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/5） | 5/40 | 0 | 23 | 18.87 |
| 45 | position-751f3710e1146589 | — | 3/40 | 7.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/3） | 3/40 | 0 | 26 | 19.05 |
| 46 | position-4800d2cc8d8e7fad | — | 2/40 | 5.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/2） | 2/40 | 0 | 14 | 18.92 |
| 47 | position-c2453c10ac915959 | — | 2/40 | 5.00% | 0/40 | 0/40 | 0.00% | 0.00%（0/2） | 2/40 | 0 | 20 | 19.29 |
| 48 | position-9aa152010a0119c8 | — | 1/40 | 2.50% | 0/40 | 0/40 | 0.00% | 0.00%（0/1） | 1/40 | 0 | 24 | 19.19 |

- 表内 `中位墙钟 s` 取每个 attempt 的 `completion.json.metrics.run_metrics.wall_time_s` 中位数（与 `results.csv.wall_time_s` 一致），不取 `completion.json` 顶层 `wall_time_s`。

### 5.4 选参与排序

固定规则（已批准，冻结实现）：完整安全成功率降序 → 禁止接触率升序 → 触后停止率升序 → candidate_id 字典序；硬否决=禁止接触>0 或数值发散>0；每模式至多 4 个非基线候选。所有率的分母=该候选 40 个计划案例。

| 模式 | 入选 candidate_id | success/40 | forbidden/40 | 触后停止/40 | 触后停止率(计划) | 合格接触后停止率 | 中位墙钟 s |
|---|---|---|---|---|---|---|---|
| torque | torque-ddf3a932d1cfe3d2 | 18/40 | 0/40 | 1/40 | 2.50% | 5.26%（1/19） | 33.73 |
| torque | torque-ef7a94217867e364 | 18/40 | 0/40 | 1/40 | 2.50% | 5.26%（1/19） | 33.79 |
| torque | torque-ff8d4e9bcdf8c0df | 14/40 | 0/40 | 0/40 | 0.00% | 0.00%（0/14） | 33.41 |
| torque | torque-c60d3864f7a21878 | 14/40 | 0/40 | 4/40 | 10.00% | 22.22%（4/18） | 34.29 |
| position | position-dc1751e0c1e37b6a | 39/40 | 0/40 | 0/40 | 0.00% | 0.00%（0/39） | 19.59 |
| position | position-7160dcfbeaaeb0c7 | 37/40 | 0/40 | 0/40 | 0.00% | 0.00%（0/37） | 19.42 |
| position | position-149c25d87cf6c27c | 36/40 | 0/40 | 0/40 | 0.00% | 0.00%（0/36） | 19.23 |
| position | position-a6535fcc274fb378 | 36/40 | 0/40 | 0/40 | 0.00% | 0.00%（0/36） | 19.61 |

**并列与边界**：

- torque：边界成功率 35%（14/40），边界后无同分候选；组内 18/40 两候选按触后停止率（1 vs 1）无法区分后按 candidate_id 定序；14/40 两候选由触后停止率（0 vs 4）决出先后。
- position：边界成功率 90%（36/40），边界后无同分候选；组内 36/40 两候选触后停止率同为 0，按 candidate_id 定序。
- 硬否决：两模式 96 候选均 forbidden=0、numerical_failure=0，未触发任何硬否决（§5.1）。

**入选候选参数**（来自冻结 candidate 清单；torque 使用 `follow_*` 随挥参数与冻结 runtime 增益，position 使用显式 kp/kd。完整参数见 `candidates/<id>.json`）：

#### torque 入选候选（4 个）

| candidate_id | ordinal | follow_enabled | Q_du | R | follow_kp | follow_kd | follow_through_steps | follow_through_length | follow_trigger | racket_speed | target_speed | normal_weight |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| torque-c60d3864f7a21878 | 11 | True | 0.001 | 0.0002 | 200.0 | 20.0 | 80 | 0.08 | planned | 2.0 | 2.0 | 500000.0 |
| torque-ddf3a932d1cfe3d2 | 22 | True | 0.002 | 0.0001 | 300.0 | 20.0 | 80 | 0.04 | planned | 1.5 | 1.5 | 50000.0 |
| torque-ef7a94217867e364 | 17 | True | 0.004 | 0.0001 | 100.0 | 20.0 | 80 | 0.08 | planned | 2.5 | 2.5 | 50000.0 |
| torque-ff8d4e9bcdf8c0df | 36 | True | 0.004 | 0.0004 | 100.0 | 20.0 | 80 | 0.04 | planned | 2.0 | 2.0 | 50000.0 |

#### position 入选候选（4 个）

| candidate_id | ordinal | kp | kd | Q_du | R | racket_speed | target_speed | normal_weight |
|---|---|---|---|---|---|---|---|---|
| position-149c25d87cf6c27c | 35 | [300.0, 300.0, 187.5, 90.0, 30.0, 20.0, 20.0] | [10.392304845413264, 10.392304845413264, 6.928203230275509, 4.330127018922193, 5.0, 3.0, 3.0] | 0.002 | 5e-05 | 1.25 | 1.25 | 0.0 |
| position-7160dcfbeaaeb0c7 | 39 | [500.0, 500.0, 312.5, 150.0, 30.0, 20.0, 20.0] | [20.12461179749811, 20.12461179749811, 13.416407864998739, 8.385254915624213, 5.0, 3.0, 3.0] | 0.004 | 0.0001 | 1.25 | 1.25 | 5000.0 |
| position-a6535fcc274fb378 | 24 | [500.0, 500.0, 312.5, 150.0, 30.0, 20.0, 20.0] | [13.416407864998739, 13.416407864998739, 8.94427190999916, 5.5901699437494745, 3.75, 2.25, 2.25] | 0.008 | 0.0002 | 1.25 | 1.25 | 5000.0 |
| position-dc1751e0c1e37b6a | 41 | [300.0, 300.0, 187.5, 90.0, 30.0, 20.0, 20.0] | [10.392304845413264, 10.392304845413264, 6.928203230275509, 4.330127018922193, 5.0, 3.0, 3.0] | 0.008 | 0.0001 | 1.5 | 1.5 | 5000.0 |

**决策一致性**：`decisions/P1.json` 的 `selected` = `{"position": ["position-dc1751e0c1e37b6a", "position-7160dcfbeaaeb0c7", "position-149c25d87cf6c27c", "position-a6535fcc274fb378"], "torque": ["torque-ddf3a932d1cfe3d2", "torque-ef7a94217867e364", "torque-ff8d4e9bcdf8c0df", "torque-c60d3864f7a21878"]}`，与上表完全一致；决策由冻结入口写入并经 `validate_phase_decision(require_source_verification=True)` 用任务对象+全部规范行重算摘要校验，`source_tasks_sha256=7b8867e05e3ad6060fe35ff7d11264816bb250d37523376e57da797b0c646d60`，`source_evidence_sha256=877f9b91f2920921c40c071e76c4f84f3a0e9bda64fd9b13847f87de7f7a5b24`，payload sha256 `36330d00cb6bc8005cb7abd48ec1d10cf59e9971a05bedd582193612bc362fd9`。

### 5.5 基线对照（描述性）

| 模式 | 基线 candidate_id | success/40 | contact/40 | 触后停止/40 | ok/failed | 中位墙钟 s |
|---|---|---|---|---|---|---|
| torque | torque-00a3d03eb5c9edf4 | 0/40 | 40/40 | 40/40 | 0/40 | 34.33 |
| position | position-9a687629c45c650b | 18/40 | 18/40 | 0/40 | 19/21 | 18.81 |

- torque 基线 40/40 合格接触但 40/40 触后安全停止，完整安全成功 0/40；入选候选 14–18/40，触后停止 0–4/40。这是同一 P1 版本、同一 40 case 上的描述性差异，未做显著性检验，不作为“优于基线”的统计结论。
- position 基线 18/40 成功；入选候选 36–39/40，触后停止均为 0/40。

**观察归因边界**：本任务未修改冻结科学代码、未注入物理/工程修复；上表差异全部来自候选**算法参数**（torque：`Q_du/R/normal_weight/racket_speed/target_speed/follow_kp/follow_kd/follow_through_*`；position：`kp/kd/Q_du/R/normal_weight/racket_speed/target_speed`）。torque 的触后安全停止从基线 40/40 降到入选候选 0–4/40，是同一评价协议下同一动作参数组的观察结果，不归因于任何物理模型或执行器修复；因此不存在“同一贡献被重复计算”的情况。本报告不对机制作因果断言，也不把参数观察升级为工程修复结论。

### 5.6 与 P0 的关系（仅诊断参考）

| 参考项 | P0（100 任务，seed 10000–10049） | P1（3840 任务，seed 11000–11039） |
|---|---|---|
| torque 基线完整安全成功 | 0/50 | 0/40 |
| torque 基线合格接触 / 触后停止 | 50/50 / 50/50 | 40/40 / 40/40 |
| position 基线完整安全成功 | 27/50 | 18/40 |

P0 与 P1 使用**不同**案例集与不同计划规模，且 P0 只用于诊断/吞吐；上表仅说明同版本基线在两批来球上的表现差异，不能用于候选选择、也不能作为“P1 优于 P0”的证据。

## 6. 工程门禁与独立证据

### 6.1 S0 阶段身份（真实命令，新执行证据）

- 证据根：`/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/tuning-p1-review/new-execution-2026-11-27`；S0 脚本 `scripts/s0_stage_identity.py`（57 项检查，运行 3.039s，全部 PASS）。
- 覆盖：main HEAD/tree/作者+提交者、index 空、12 项用户 dirty 逐行与 sha/mode/mtime 基线一致、stash/hold 保留、冻结记录 7 门禁、`validate_freeze(verify_current=True)` 真实通过、runtime HEAD/tree/clean、3840 任务唯一性/计划分母/同 case 输入/attempt-0001/全终态闭合、backends=python-fd 抽样、completion 8 项声明键齐备、保守闭包 `phase_closed=true`。
- Q1 放行文件 `.workflow/tuning-p1-search/integration/codex-verification.json` sha256 `5ef1a6c592fcc6de37efb1b3f451ef6e7b10517b43770704e89e24ee0520f2cf`，19/19 checks 为 true（本任务只读引用，不重写）。

### 6.2 S1 逐任务完整复核（3840/3840，含 failed）

- 12 个分片并行（每片 320 任务），逐任务调用冻结 `verify_attempt_evidence(task, completion_path, evaluation_contract_version=<completion 记录值>)`；异常按任务隔离记录、任何异常都会使检查失败。
- 每任务读取并校验：`attempt_resolution.json` 绑定、`input_validation.json` 身份、completion 8 项声明产物的 path/size/sha256、存储 `evaluation.json` 与冻结评分函数的**全量重评分**逐位相等（dict 相等，不允许近似）、诊断字段完整性；评分合同版本全部 `legacy_v1`。
- 结果：3840 个唯一任务、12 分片、0 个 API 异常、0 个深核验 issue、0 个非 python-fd、S1 检查 18/18 PASS；`results.csv`（runner 结果行）与独立复核行在 19 个可比列 + wall_time（容差 1e-5）上 **0 差异**（76,800 个单元格；columns_not_compared=`recovered,error`），P1 行数 3840、无缺失。`recovered`/`error` 列在独立行无对应字段，已显式声明不比较而非假装比较过。

### 6.3 S1b 大产物 commit 清单与快照清单绑定（3840/3840）

- `artifact_commit.json` 的 32 个条目逐项校验：路径不逃逸 attempt、存在、size 匹配、sha256 独立重算匹配（122,880 文件 / 52.545 GiB）。
- `snapshot/manifest.json`（completion 声明产物）与 commit 清单逐项绑定：manifest.files 5×3840、dependencies 23×3840、assets 22×3840 全部 sha256/size 一致（S1b 5/5 PASS，0 issue）；commit 内 snapshot_manifest 摘要 == completion 声明摘要；commit snapshot_file 集合 == manifest files∪dependencies.snapshot_path 集合。
- 覆盖边界（如实）：completion 声明产物之外，每个 attempt 另有 9 类文件（35,460 个；P0+P1 合计 161,563,297 B=154.1 MiB，仅 P1 157,080,303 B=149.8 MiB）。以真实 attempt 内相对路径逐类核对其存储哈希锚点（3840/3840，0 不一致；脚本 `glm-review/remediation/verify_hash_anchors.py`，结果 `hash-anchors.json`）：

| 文件（attempt 内真实相对路径） | 字节（P0+P1 / 仅 P1） | 存储哈希锚点 | 本报告覆盖 |
|---|---|---|---|
| `completion.json` | 12,243,309 / 11,932,704 | `attempt_resolution.completion_sha256` | sha256 已绑定校验（3840/3840） |
| `attempt_resolution.json` | 2,169,276 / 2,114,188 | `results.csv.resolution_sha256` | sha256 已绑定校验（3840/3840） |
| `input_validation.json` | 2,749,920 / 2,680,320 | `attempt_resolution.input_validation_sha256` 与 `results.csv.input_validation_sha256` | sha256 已绑定校验（3840/3840） |
| `v12_episode/snapshot/resolved_config.json` | 54,701,380 / 53,314,880 | `artifact_commit` 的 `snapshot_config` 条目 sha256 | S1b 对 32 条目逐项重算匹配 |
| `v12_episode/snapshot/scene.json` | 4,759,078 / 4,638,336 | `artifact_commit` 的 `snapshot_scene` 条目 sha256 | S1b 对 32 条目逐项重算匹配 |
| `v12_episode/artifact_commit.json` | 28,322,001 / 27,603,185 | 无自身存储摘要；结构锚点：其 `snapshot/manifest.json` 条目 sha256 == completion 声明摘要、generation_id 与 manifest 相等（各 3840/3840） | 32 条目逐项 sha 已校验；文件自身摘要未覆盖 |
| `process.json` | 1,086,903 / 1,059,633 | 无 | 仅存在性/大小（S1 读取），不声称哈希覆盖 |
| `stdout.log` | 0 / 0 | 无 | 同上 |
| `stderr.log` | 55,531,430 / 53,737,057 | 无 | 同上 |

- 澄清：`artifact_commit.json` 本身**不在**其 32 条目内（`kind=artifact_json` 指向 `v12_episode.json`；`snapshot_config`/`snapshot_scene` 分别指向嵌套的 `snapshot/resolved_config.json`/`snapshot/scene.json`；attempt 内不存在根级 `resolved_config.json`/`scene.json`，3840/3840 扫描确认无自引用条目），因此不存在“自引用摘要”，也没有存储其自身的文件摘要：其完整性由 `snapshot_manifest` 结构绑定 + 其余 31 条目与文件哈希共同约束。未声明 9 类中，5 类有存储摘要锚点、1 类仅结构锚定、3 类无哈希锚点。

### 6.4 S2 候选分析（独立重算）

- 从 S1 独立复核行重算 96 候选表与四键排序（不复制 test summary / 不让 extractor 代算），14/14 检查 PASS；与另一个独立只读子团队从 raw 小 JSON 重算的 96 行表逐候选计数 **0 差异**，入选集合一致（team/s2-recompute）。
- 每模式 48 候选、每候选 40 计划案例；unknown=0；基线各 1 个；硬否决 0 个；触后停止条件率零分母显式 null+reason。
- 未使用任何池化二项 CI 或多重比较 p 值。

### 6.5 S3 决策写入与独立校验

- 唯一一次真实**写入**调用（S3 校验脚本内）：`summarize_campaign(<campaign>/catalog.json, phase='P1')`，该入口在阶段闭合时写 `decisions/P1.json`（v2）。S3 脚本在写前保存 `s3-pre-state.json`（决策不存在、decisions 空、reports/P1 不存在）。
- 写后：`validate_phase_decision(..., require_source_verification=True)` 通过（用任务对象+全部规范行重算任务摘要与证据摘要），决策 sha256 `cab44d722c577c6930a73c4a40e6f5d7c903561c10246120d0aeb0ab0edc4ee0`；`selected` 与 S2 独立排序逐项一致；`source_tasks_sha256` 与 `tasks/P1.jsonl` 文件摘要一致；planned=terminal=3840。
- 运行中曾因调用 `validate_freeze` 时未传 campaign 对象而中断（首轮已写出决策）；随后以幂等方式重跑：决策文件未被覆盖（重跑前后 sha256 相同，首轮 `generated_utc` 保留），仅补齐写后冻结校验。该失败与修复保留在 s3 证据中（不覆盖、不伪造）。
- 写后 `validate_freeze(verify_current=True)` 通过（7 门禁全 passed，freeze sha256 不变）。
- 覆盖边界：决策的 `source_evidence_sha256` 由冻结加载器的规范行摘要函数生成，S3 以 `validate_phase_decision(require_source_verification=True)` 用任务对象+全部规范行重算通过。GLM 只读审查自述未独立复算该摘要；Codex 第 1 轮 root 独立核验已用冻结 API 独立重算 `877f9b91…` 一致（`codex-review-1/root-verification.json` 的 `independent_source_digest`），本次修订的只读重验入口（§7.2）亦再次独立复算通过。

### 6.6 不可变性与用户保护态

- campaign 非 raw 文件在 S3 前后逐文件 sha256/size 对比 **0 变化**（允许新增仅 `decisions/P1.json` 与 `reports/P1/`）；raw 父目录数 3940、抽样 attempt mtime 与文件集合不变；P1/P0 任务、结果、原始 evidence 均未被修改或重建。
- main 主树：HEAD 仍为报告 base，index 空，12 项用户 dirty 与 `codex-before.json` 逐行及 sha/mode/mtime 一致；stash `96e18314…`、旧 hold `27d41f57…` 保留；其他任务 worktree/分支/证据未动；Q0 workflow 未移动。
- 报告树相对 base 的改动仅：本报告 + `docs/experiments/README.md` 最小索引行（不吸收主树用户 README 改动）。

### 6.7 证据文件与哈希

| 证据文件 | 字节 | sha256 |
|---|---|---|
| S0 阶段身份 | 10099 | `a14c2cf5bc4dd0f7cda289eed187170e5c219e659e016ad5bc08a4f7cdf04cb7` |
| S1 逐任务复核汇总 | 6882 | `d1b1f9f637a3e9d29f1e9cf46e9089c2ebf0fa1bcd45c02ddea464f8e39984a0` |
| S1 规范行 CSV | 1967982 | `7ddb20dd0d31ed1ae735165015ae5c4c011c0fb78e025af8b128885c422eaa78` |
| S1b 快照清单绑定 | 757 | `8a623eac5b0332696fb83d2971b52a4abe18b4084ff0002d83016abd37f55c9c` |
| S2 候选分析 | 42597 | `1403eac58ab0e1f82af5eb57f3844af475f7d155572d86cc5b97efce1e8d9d07` |
| S2 候选表 CSV | 27458 | `982f82f04b2d3911e568fe1d538397e6434206fc14289571ee0bc978dbafe917` |
| S3 决策校验 | 48518 | `1b32d891522b0572e2b843784600dfcfbce6cd1deac3a549ff79897544ae3454` |
| S3 决策文件副本 | 767 | `cab44d722c577c6930a73c4a40e6f5d7c903561c10246120d0aeb0ab0edc4ee0` |
| S3 summarize 返回 | 1017991 | `0576d1b135b2d517752f22475bf5d8d4e078c31fdbf8540382b0daffaaf72d61` |
| S0 脚本 | 40763 | `41b4c070ea283858171991bb334c4023c537e55df266ca944a4748a7b9023386` |
| S1 分片脚本 | 13447 | `056e4b249f86215f176338185f375b098f5ec6f8e17ffb3ad2ed5418e82f766a` |
| S1 汇总脚本 | 19745 | `d61882bd58b853ef805923d85590f2e59f85075ff1037afe48fb282cc998b3f5` |
| S1b 脚本 | 6771 | `ceac8ad537d9e4559af1cb93d34a2fa1f5d49bd7f32f7de31f1e710ed58deb3d` |
| S2 脚本 | 24657 | `418d3741fdf725698e29ff1793aa4189968d6349ff2203f9874a477c4abb86b6` |
| S3 脚本 | 20329 | `fc3831868b88dfd6e3bd97c573e6711a3025cd2551a87d583b96b81d2200dca3` |
| 环境包装脚本 | 1104 | `baf80f347eef125ad8885060dcc1bc1dbdd455d192ee163089b714801abcac63` |
| 实际命令记录 | 8736 | `7474b44f60c811183792bdecee2d327301d255469c8ed8f42e44b8389e79b8fd` |
| 报告生成脚本 | 42115 | `81de3bdd6b2a7bb795dcc84ae9e9f33146326047d043265ace96a5eedc086a79` |
| campaign reports/P1/candidate-table.csv | 27458 | `982f82f04b2d3911e568fe1d538397e6434206fc14289571ee0bc978dbafe917` |
| campaign reports/P1/failure-analysis.md | 1305 | `ac433c9a9375d28c08d95cf2ea7d12f768b8256b37718453fbb21edb70c28504` |
| campaign reports/P1/verification-summary.json | 4484 | `f50492c2bf0e7dc68fbe33abfe45f0f24dc42744ac0bf66904ac40018eaa6da2` |
| campaign reports/P1/README.md | 689 | `13c6f84b0f2ce3b87abd70cb63bf2215c1a16886f839b485cfe014dd789b2340` |

### 6.8 关键冻结/输入哈希（与任务前提值核对一致）

| 文件 | 字节 | sha256 |
|---|---|---|
| campaign tasks/P1.jsonl | 17645248 | `7b8867e05e3ad6060fe35ff7d11264816bb250d37523376e57da797b0c646d60` |
| campaign results.csv | 2577318 | `2cbde81ab2475a95507da90235978a0bc44ee816aec0cf1b9f1246d607f86e42` |
| campaign journal.jsonl | 4480030 | `16727ae648fc88cfb5f759ff56b840e46dbc0de46667179ee1cb174e140824f1` |
| campaign catalog.json | 392 | `7230908e991a86ad5bd861594c4d27283c20f8dd4257d53a51562cff3e9c6fef` |
| campaign manifest.json | 4900 | `2c8a06b567e420b99511267f1b8578b6c435cedf24f1188891768ead7bbe3b84` |
| campaign reports/freeze.json | 25129 | `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3` |
| campaign reports/candidate_manifest.json | 15728 | `e9605a4507eaac49cdbc52675749cfc1c6959ccf0de34f78bf15ed164c97483b` |
| campaign reports/input_manifest.json | 6223 | `e8e6db3093c77ad65835993ed0d56194c7bb6da3478fee5898e21a371a5de8f3` |
| campaign reports/P0_summary.json | 28244 | `06efe2ff6d2687b9cc509698f3c90dd9151e568c15a820a23bb7739ea2b4ab62` |
| campaign decisions/P1.json | 767 | `cab44d722c577c6930a73c4a40e6f5d7c903561c10246120d0aeb0ab0edc4ee0` |
| campaign run record | 4328 | `33809e3465b019406fb55ee2a0206aaf07cb308140a726571310e1ac1d806041` |
| Q1 acceptance codex-verification.json | 4604 | `5ef1a6c592fcc6de37efb1b3f451ef6e7b10517b43770704e89e24ee0520f2cf` |
| protected-state baseline codex-before.json | 8557 | `55b5b19e016b92c8485b8065efed634080f8440779d90c0d02b412e61d72b3e8` |
| 旧 hold 文件 | 605 | `27d41f578ae2d62e81d2351081a1f844af40817a52e6e4dabaf9a7e8af20859d` |

### 6.9 GLM 前置审查与当前候选状态

- 候选形成：2026-11-27 07:17 +0800（首版候选提交 `5aeaddee8b2ad2bf5487e4a9e4781f1da7d32f89`，tree `6543591b03ca6f9be386b83ec310a3d348dbdd7d`，父=报告 base）。
- 前置审查：唯一一次只读 GLM-5.4/high 审查（`zai-coding-cn/glm-5.4` high；run `hrun-mwy6cw4r-db9629`，session `e91546a1-6b68-4aef-8372-00d3b3ee2192`）已完成，结论 0 Blocker / 0 Major / 0 Minor / 3 Low / 4 Info，建议 accept；审查报告与结果原字节保留在 `.workflow/tuning-p1-review/glm-review/{report.md,result.json}`。
- 处置：3 项 Low 均按可复核证据修订（§3.3/§3.4/§5.3 口径、§6.3 逐类哈希锚点、§8 快照资产标签）；其中 GLM 对 `artifact_commit.json` 在 32 条目内的机制描述经全量路径核对不成立，已在 §6.3 以实证澄清。4 项 Info：GLM-004/005 口径已就地澄清，GLM-006 为审查覆盖边界（`source_evidence_sha256` 由冻结加载器生成并经 S3 重算），GLM-007 不删除任何原证据。逐项裁决见 `.workflow/tuning-p1-review/glm-review/dispositions.md`，证据与验证在 `glm-review/remediation/`。
- Codex 第 1 轮集中审查（固定 base→候选 `94c326f1e8a883645fe6cf54d78019963bda2835`）已完成：两轴共 2 项 P2（STD-001/SPEC-001 为同一事实缺陷、SPEC-002 复现入口会改写证据）与 1 项 P3（SPEC-003 代表证据遗漏）；root 独立核验 22 项全过（`codex-review-1/root-verification.json`）。
- 本次修订按证据集中处理上述三项问题：§5.1/§5.2 交叉表与代表证据、§7 历史记录与只读重验入口、§6.9/§3.2 候选阶段审查口径；并以 amend 合并进同一未发布候选提交（相对 base 仍为 1 个提交；对象 SHA/tree 以提交记录与 `.workflow` 证据为准）。
- Codex 第 2 轮集中审查（固定 base→本轮修订前候选 `4469477eb1c8670e4ae5b46225798e9f72f8bed6`）已完成：两轴共 1 项 P2（STD-202/SPEC-201：重验入口硬编码临时报告工作树，清理后失效）与 1 项 P3（STD-201/SPEC-202：§7.2 命令占位符不是合法 shell）；首轮 SPEC-001/STD-001 与 SPEC-003 已关闭。root 独立核验数据与原修复 10 项全过（`codex-review-2/root-verification.json`），并以只读模拟复现了清理依赖与 shell 语法问题（`codex-review-2/reproduction-findings.json`）。
- 本次修订（第 2 轮问题）仅改正式报告并新增重验辅助：§7.2 改用不依赖报告工作树的修订版入口，并给出可直接执行、每次写入新目录的命令；旧入口与其 23/23 输出作为原始历史证据保留不变；审查状态更新至本轮（§3.2/§6.9）。仍以 amend 合并进同一未发布候选提交（相对 base 仍为 1 个提交）。
- 当前状态：截至本修订，Codex 第 3 轮完整复核尚未进行；main 未合并、未 push、未清理；本报告不构成最终验收。

## 7. 复现与下一阶段

### 7.1 历史执行记录（一次性施工脚本；不可在当前状态直接重跑）

以下命令是 2026-11-27 首次施工时的**历史执行记录**，用于说明真实执行路径与当时的检查数；它们
**不是**当前可重跑的证据复验命令，请勿照抄执行。

```bash
# 历史记录：首次施工时的 S0–S3 执行（当时执行前态满足脚本断言）
cd /data/fxy/research/Tennis_robot_mujoco_sim
EV=.workflow/tuning-p1-review/new-execution-2026-11-27
PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python
bash $EV/scripts/with_env.sh $PY $PWD/$EV/scripts/s0_stage_identity.py    # 历史：S0 57 checks
seq 0 11 | xargs -P 6 -I{} bash $EV/scripts/with_env.sh $PY $PWD/$EV/scripts/s1_verify_shard.py --shard {} --shards 12  # 历史：S1 12 分片
bash $EV/scripts/with_env.sh $PY $PWD/$EV/scripts/s1_join.py              # 历史：S1 汇总 18 checks
bash $EV/scripts/with_env.sh $PY $PWD/$EV/scripts/s1b_manifest_binding.py # 历史：S1b 快照清单绑定
bash $EV/scripts/with_env.sh $PY $PWD/$EV/scripts/s2_analysis.py          # 历史：S2 96 候选表/排序
bash $EV/scripts/with_env.sh $PY $PWD/$EV/scripts/s3_decision.py          # 历史：S3 写决策 + 独立校验
```

不可在当前状态重跑的原因：

- `EV/scripts/s0_stage_identity.py`（第 210–212、359–360 行）要求报告分支/worktree、`decisions/P1.json`、`reports/P1/` 尚不存在（首次执行前态断言），且第 685–714 行会覆盖原 S0 输出文件；现态运行会失败并可能改写历史证据。
- `EV/scripts/s3_decision.py`（第 197–198 行）记录写前状态并调用 `summarize_campaign`（会写 `decisions/P1.json` 与带时间戳的 `reports/P1/` 过程文件）；对已存在决策虽幂等，但过程记录会被重写。
- `EV/report/build_report.py`、`EV/report/apply_report.py` 固定的是 GLM 返修前首版报告的内容与哈希，不能代表当前报告。

### 7.2 只读重验入口（Codex 第 2 轮修订版；不依赖报告工作树）

Codex 第 1 轮修订引入的重验入口（`codex-review-1/remediation/verify_readonly_2026-11-27.py`）
与其执行输出 `reverify-20261126T234845Z`（23/23 PASS）作为**原始历史证据**原字节保留；但它
硬编码临时报告工作树并在快照阶段 `stat()` 报告与 README，且当时文档命令行的占位写法不是合法
shell（Codex 第 2 轮 SPEC-201/STD-202）。报告工作树按计划在验收后清理，因此旧入口不能作为
清理后的复验方式。本修订版入口只读取**永久保留**的冻结科学 runtime、campaign 与历史 workflow
证据，不访问任何报告工作树；输出目录必须尚不存在（重复运行请使用新的目录名）。

```bash
OUT="/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/tuning-p1-review/codex-review-2/remediation/reverify-$(date -u +%Y%m%dT%H%M%SZ)-$$"
test ! -e "$OUT"
cd /data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-tuning-campaign
LD_LIBRARY_PATH="/home/fxy/.local/miniforge3/envs/mujoco_tennis/lib/python3.11/site-packages/mujoco${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -B \
  /data/fxy/research/Tennis_robot_mujoco_sim/.workflow/tuning-p1-review/codex-review-2/remediation/verify_readonly_v2_2026-11-27.py \
  --output-dir "$OUT"
```

该入口调用冻结 API：`load_campaign`、`validate_freeze(verify_current=True)`、`read_tasks`、
`collect_phase_canonical_rows`（3840 条逐任务：8 项声明产物 sha256/size 校验 + 完整重评分）、
`phase_completion_status`、`validate_phase_decision(require_source_verification=True)`；
不调用 `summarize_campaign`、不写决策、不跑仿真、不读取报告工作树。

本次实际执行（正常态两次，每次新目录）：`reverify-20261127T000406Z-5`（17.54 s）与
`reverify-20261127T000424Z-23`（17.61 s），均 **24/24 检查 PASS**；freeze `38734648…`、
3840 条规范行 validated/terminal/diagnostic known 全部通过、决策 `cab44d72…`/payload
`36330d00…`/source tasks `7b8867e0…`/source evidence `877f9b91…` 与 8 个入选 ID 全部一致；
运行前后 campaign 非 raw 文件、raw 目录计数与历史证据共 236 个快照项的
sha256/size/mtime_ns **0 变化**（`readonly_changed=[]`）。输出：
`codex-review-2/remediation/reverify-20261127T000406Z-5/reverify-summary.json`。

报告工作树缺席验证：在私有 mount namespace 中用 tmpfs 覆盖报告工作树（真实文件不移动、
不改写），旧入口以 `FileNotFoundError` 失败（复现 SPEC-201/STD-202），修订版入口仍
**24/24 PASS**（`reverify-20261127T000521Z-9`，19.58 s，`readonly_changed=[]`）；退出后
报告文件 sha256 不变。另有全量 `strace` 文件访问统计（1,226,124 行）显示报告树路径出现 0 次。
此外，上述命令块本身已从本报告 §7.2 原样提取（`codex-review-2/remediation/report-command-block.sh`），`bash -n` 通过并实际执行两次：`reverify-20261127T000700Z-3`（18.67 s）与 `reverify-20261127T000726Z-3`（17.50 s），均 24/24 PASS、`readonly_changed=[]`，两次各自写入新目录、未覆盖既有输出。

上述执行输出、模拟日志与统计：`codex-review-2/remediation/`。

说明：修订版脚本位于本地 `.workflow`（不入库），依赖本地 campaign 与冻结 runtime 路径；
本报告不声称该脚本随仓库可读，也未把未入库目录计入仓库证据。

### 7.3 下一阶段（P2）规模、成本与限制（建议，不是实验结果）

按已批准设计（`docs/experiments/design/r1d_v12_parallel_tuning.md` §4）：P2 = 每模式（4 候选 + 基线）×200 个新案例，两模式合计 **2000 回合**；新 case seed 20000–20199，P2 晋级门槛要求候选完整安全成功率**点估计严格高于基线**，否则该模式停止。

- 成本估算（基于本次 P1 实测吞吐，仅估算）：P1 3840 回合 / 3.76 h（8 workers）≈ 1021 回合/h；P2 2000 回合约 2.0 h 运行墙钟，另加全量证据复核/决策开销（本次 P1 的复核+决策约数分钟到十几分钟量级，视重评分与磁盘 IO 而定）。
- 限制：P2 仍需在冻结科学版本上执行；P2 的新 case 与 P4 锁参盲测 case 在候选锁定前不得读取；P1 的排序不构成统计确认，不得把本报告的 4 个入选候选直接表述为“优于基线”。

## 8. 限制与未覆盖

- 仅名义物理条件；噪声/速度/执行侧物理失配未覆盖（P3）。
- 40 个共用案例在 96 候选间相关、固定网格非随机；本报告只做描述性计数与计划分母排序，不做推断统计。
- 全部为 Python FD 离线仿真；C++ 扩展虽已构建（sha256 见 §3.1）但 P1 未使用，墙钟不代表 C++ 或实时性能。
- 未做真机/Windows/DDS/SDK 验证；未声称任何实机能力。
- 原始 attempt 数据保留在本地实验目录，不随报告仓库分发：P0+P1 纯文件字节 54.530 GiB（仅 P1 53.147 GiB；`du -sb` 含目录 54.696 GiB）；其中快照内部文件（27 文件/attempt）P0+P1 合计 57,015,318,420 B=53.100 GiB（仅 P1 55,568,229,120 B=51.756 GiB），与 §3.3 的 P1 `artifact_commit` 重算总量 52.545 GiB 口径不同（后者含 5 个非快照文件），不得把 raw 总量笼统称“快照资产”。报告内 96 行候选表与哈希可复核，但复跑需要本地 campaign 目录。

## 9. 过程记录与关键文件

- 新执行证据根：`/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/tuning-p1-review/new-execution-2026-11-27`（S0/S1/S1b/S2/S3 脚本、分片日志、汇总 JSON/Markdown、决策副本）。
- campaign 正式产物（本地实验数据，不入库）：`reports/P1/candidate-table.csv`、`reports/P1/failure-analysis.md`、`reports/P1/verification-summary.json`、`reports/P1/README.md`、`decisions/P1.json`。
- 前置审查与修订记录：`.workflow/tuning-p1-review/glm-review/`（`report.md`、`result.json`、`dispositions.md`、`remediation/`；只读审查结论与逐项处置，原字节保留）。
- Codex 第 1 轮审查与返修：`.workflow/tuning-p1-review/codex-review-1/`（`spec.md`、`standards.md`、`root-verification.json`、`dispositions.md`、`remediation/`；两轴审查原文只读保留，本次修订证据与只读重验输出在 `remediation/`）。
- Codex 第 2 轮审查与返修：`.workflow/tuning-p1-review/codex-review-2/`（`spec.md`、`standards.md`、`root-verification.json`、`reproduction-findings.json`、`dispositions.md`、`remediation/`；修订版只读重验入口、执行输出、报告树缺席模拟与提交校验证据）。
- 本报告：`docs/experiments/reports/2026-11-27-r1d-tuning-p1-review.md`；索引：`docs/experiments/README.md` 最小更新。

