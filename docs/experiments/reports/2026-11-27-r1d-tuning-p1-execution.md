# R1D×V12 调参 P1 执行报告（tuning-p1-search · 2026-11-27 新执行）

- 日期：2026-11-27（Asia/Shanghai；本报告只采用本次新执行 2026-11-27 的 Linux 运行证据）
- 任务：`tuning-p1-search` / Q1（plan revision 2 新执行，切片 S0→S1（S2 只读监督）→S3→正式报告）
- 实验代码（与本报告 base 分离，见 §3）：commit `b9b00bd4e9e1ea75123c545f626ae0e6dc33ac60`，
  tree `ac3808f38c970ceeb39ddc28aa8b502c07370ac1`，`dirty=false`，
  code identity digest `e2d1382ce6957ab93367b83f3e55d1b5f9df4ee884f826a45130506cd6b885c8`
- 报告 base：`b3705e662af0bd52efe05f53dcd1fca5b948711a`（已合本地 main、未推送远端；tree
  `51a33b0d610e2510d1e52d4bbf4aa67809f82260`；报告分支 `tuning-p1-search-report` 仅新增本报告并对
  实验索引作最小更新（新增 1 行、修正 2 行），父提交 = base）
- 运行工作树：`.worktrees/r1d-tuning-campaign`（detached 于实验代码 F；运行前后 HEAD/tree/clean 不变）
- 实验 campaign：`r1d-t7-fb636f7d560c`（Q0 新建，与旧事故执行 `r1d-t7-cbcfdb12299e` 不同；旧
  campaign 与旧暂停证据只读保留，未恢复、未续跑）
- 作者/提交者：`Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`
- 状态：**Q1 P1 执行完成：3840/3840 计划任务取得合法终态（ok 1373 / failed 2467），
  unknown/timeout/error/invalid 均为 0。** 截至本候选提交（2026-11-27）：报告分支未合 main、未推送
  远端、未启动 Q2/P2–P4、未接 SDK/硬件/DDS、未做 Windows/真机/实时验证。本报告是候选提交时点的
  报告；GLM-5.4/high 独立前置审查已完成 1 次并已处置（不重复调用，记录见任务工作流），Codex 第 1 轮
  集中审查已开展、其报告准确性问题由本轮返修处置。动态审查/验收状态以任务工作流
  `.workflow/tuning-p1-search/{state.yaml,review.md}` 为唯一事实来源（本地过程记录，不随本报告分发）。
  本地过程记录（脚本/日志/evidence）与原始数据不随本报告分发，见 §8 与 §9。

## 1. 结论摘要

Q1 的 S0–S3 全部完成，P1 正式批次（3840 任务）全部跑完并取得可复核终态：

| 切片 | 结论 | 关键计数 |
|---|---|---|
| S0 集成/前置 + 物化 | PASS | 首次运行完成 P1 物化 3840 任务（检查输出未保留，以 `.firstrun` 快照留证）；第二次运行验证幂等复跑（`reused=true`、58/58 检查）；freeze 真实接口 `validate_freeze(verify_current=True)` 通过；无活动协调器 |
| S1 唯一运行者（dry-run） | PASS | exit 0；attempted 0；门禁与清单校验通过（run_id `20261126T181349Z-a23a7e65f9e0`） |
| S1 唯一运行者（正式） | PASS | exit 0；wall 13539 s；attempted 3840 / validated 3840；run record 恰 1 条；无重试 |
| S2 只读监督 | PASS | 启动核验 7 路单 owner 证据；结束核验无第二协调器、无第二 run record、无 OOM、锁已释放 |
| S3 独立清点 | PASS | 50 项检查；3840/3840 terminal、phase_closed=true；invalid/unknown/missing/duplicate **全 0**；19,200 次证据哈希复核 0 失配 |
| 正式报告（本文件） | 候选 | 仅新增本报告并对索引新增 1 行、修正 2 行；截至本候选提交未合 main、未推送；后续审查状态见任务工作流记录 |

正式结果（分母 **3840**，未删除、未择优重跑、未改候选/阈值/种子/早停规则）：

| 指标 | torque | position | 合计 |
|---|---:|---:|---:|
| 计划任务 | 1920 | 1920 | **3840** |
| `status=ok` | 260 | 1113 | **1373** |
| `status=failed` | 1660 | 807 | **2467** |
| `safe_complete_success=1`（成功） | 130 | 817 | **947** |
| ok-not-success（合法完成但未达成功判据） | 130 | 296 | **426** |
| success rate（成功/计划，描述性比例） | 130/1920 = 0.0677 | 817/1920 = 0.4255 | 947/3840 = 0.2466 |
| unknown / timeout / error / invalid | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | **0 / 0 / 0 / 0** |

> 注：上表比例仅作描述性汇总。P1 的 40 个共同 case 在 48 个候选×2 个模式间复用（每个 case 对应
> 96 个任务），任务之间不独立；固定搜索网格只覆盖预定的 48×40 组合，不构成对候选分布/条件的随机
> 抽样，不能据此给出置信区间或量化泛化精度。候选比较与正式统计属 Q2。

- 失败分类（`failure_reason` 原值，按任务计）：空 947、`no_qualified_contact:no_physical_contact`
  1781、`no_qualified_contact:face_speed_too_low` 413、`safety_filter_stop_after_contact` 699，合计
  3840（分模式各 1920 自洽）。全部为既有评分合同下的合法科学失败/合法未成功，无基础设施失败。
- 首次有效 attempt 与重试：3840 个任务**各只有 1 个 `attempt-0001` 并产生合法终态**；
  `attempt-0002` 及以上 **0** 个；`skipped_resumed=0`、`cancelled=0`。无早停、无删样本、无择优重跑。
- 资源与墙钟：正式运行 wall **13539 s（3 h 45 min 39 s）**，workers=8，timeout=900 s；
  单回合 wall 合计 101,943.3 s，8 worker 时间利用率 **94.12%**；runner cgroup `memory.peak`
  最大 35,558,871,040 B（33.12 GiB），进程数 13–21，OOM/oom_kill **0**。
- P0 不可变与 freeze：P0 4 个冻结摘要 + `reports/freeze.json`（`38734648…`）字节未变；freeze
  19 个证据引用条目/17 个唯一路径全部原地存在且哈希一致；runtime 身份与 `.so` 哈希未变（§6.4）。

未解决/未覆盖：P1 只有单批次、仅 nominal 物理条件、无重复运行；40 个共同 case 被 48 候选×2 模式
复用（每 case 96 个任务），任务不独立，本报告只给描述性比例、不给置信区间或泛化精度推断；P1 全部
任务使用 Python FD 后端，C++ 与 Python 路径未在 P1 内做等价对照；8 worker 并发正确性仍未由本项目
验证（`concurrency_verified=false`）；runner 不写 P1 阶段 summary 文件（本报告用 run record + 结果行
重建）；无 Windows/真机/实时结论。

## 2. 范围与不可声称

本报告只回答“**P1 这 3840 个既定任务是否被完整、可复核地执行，结果如何分布**”。明确不构成：

1. **不选参、不排名、不晋级**。候选选择、全部重评分与固定排名属于 Q2；本任务未生成任何晋级
   decision（run record `phase_decision_sha256=null`），未读取 P2/P4 案例，未比较候选优劣。
2. **不宣称提升、不宣称优于 P0 或任何基线**。P0 只含 baseline 候选 100 任务，P1 是 48 候选×40 案例
   的搜索批次；两者任务集合、分母与用途不同，本报告只陈述分布事实。
3. **不宣称并发正确性**。`workers=8` 的并发未由本项目验证（runner 摘要
   `concurrency_verified=false`），8 个 worker 的正确性只由“3840 个独立子进程全部 exit 0 + 证据哈希
   复核”间接支持，未做 W=1 vs W=8 的 P1 全量对照。
4. **不宣称实时/真机能力**。全部为离线 MuJoCo 仿真；未接 SDK、硬件、DDS，未做 Windows 验证，
   仿真耗时不得称实时。
5. 不修改科学代码、阈值、种子、评分合同或冻结快照；不重写 P0 任务/attempt/阶段 summary。

## 3. 代码、环境与运行参数

### 3.1 代码身份（科学 runtime，与报告 base 分离）

| 项 | 值 |
|---|---|
| 运行工作树 | `.worktrees/r1d-tuning-campaign` |
| HEAD（detached） | `b9b00bd4e9e1ea75123c545f626ae0e6dc33ac60` |
| tree | `ac3808f38c970ceeb39ddc28aa8b502c07370ac1` |
| `git status --porcelain` | 0 行（clean；运行前后一致） |
| code identity digest | `e2d1382ce6957ab93367b83f3e55d1b5f9df4ee884f826a45130506cd6b885c8` |
| C++ 扩展（仅构建/哈希事实；P1 实际未使用，见 §3.2、§8.8） | `src/cpp/iLQR_Core*.so` 与 `build/lib.*/src/cpp/…so` 双份 sha256 均 `72287663fcf59b71c1bbe8ef56bc09d92a12ea1019daf26e2bbda6a71cf4be04`（344,328 B） |
| 报告 base（main） | `b3705e662af0bd52efe05f53dcd1fca5b948711a` / tree `51a33b0d610e2510d1e52d4bbf4aa67809f82260` |

报告树从 base 新建中性分支，不吸收主树 12 项用户未提交改动（9 tracked + 3 untracked，创建报告树时
主树 `git status --porcelain` 与其一致；主树与 index/stash 未被本任务改动）。

### 3.2 环境

| 项 | 值 |
|---|---|
| Python | 3.11.16（`/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python`） |
| NumPy / MuJoCo | 2.4.6 / 3.9.0 |
| 平台 | Linux 6.8.0-138-generic x86_64，glibc 2.35 |
| CPU / 内存 | i9-12900K，16 物理核 / 24 逻辑核；MemTotal 67,127,123,968 B（62.52 GiB） |
| 线程变量 | `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMEXPR_NUM_THREADS=1` |
| 渲染/GL | `MPLBACKEND=Agg`、`MUJOCO_GL=egl` |
| 动态库 | `LD_LIBRARY_PATH` 前置 `mujoco` 包目录（命令见 §7.1） |
| 运行开关 | viewer / async / `first_plan_flight` 全关闭；评价 500 步、触后 100 步、末段 20 步 |
| 求解后端（P1 实测） | Python FD（`v12_episode.json` 的 `backend.effective=python-fd`；3840 个 P1 `stderr.log` 均记录 `backend=python`）；C++ 扩展虽已构建，但七维 R1D 不能进入旧的六维 C++ 内核（见 §3.1、§8.8） |

### 3.3 workers=8 决策与实际资源

冻结参数为 `workers=8`、`timeout_s=900`，本任务未改动。依据（Q0 S4 实测）单 episode 峰值 RSS
≤0.75 GiB；按 1 GiB/worker 上界，worker 数受 16 物理核与当时可用内存预算约束（Q0 S4 给出的内存上界为 27），
8 远低于上界且与 16 物理核匹配。本次实测：

- runner cgroup（`dsh-subprocess-929130-5140d2ebd294.scope`）`memory.peak` 最大
  **35,558,871,040 B（33.12 GiB）**，`process_count` 13–21（8 worker + 主进程/子进程）；全程
  `memory.events` 的 oom/oom_kill 快照为 0，运行结束仍为 0。
- 该 peak 主要来自写入 raw 产物产生的 **page cache**（cgroup `memory.stat`：运行中 2 h 采样
  `anon≈6.17 GiB`、`file≈19.4 GiB`，文件缓存可回收）；MemAvailable 全程 32.57–38.93 GiB，未出现
  内存压力告警。
- loadavg（1 m）4.38–10.11（16 物理核），单回合 wall 见 §5.5，无超时任务（`timed_out=0`）。

### 3.4 科学协议（未改）

- 协议版本 v1，`evaluation_protocol_hash=1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a`；
  `total_steps=500`、`min_post_contact_steps=100`、`contact_deadline_step=400`、`settle_window_steps=20`、
  `qdot_limit_rad_s=0.5`、`qdot_ratio_limit=0.1`、`tcp_limit_m_s=0.1`、`k_hit_remaining=99`、
  `timeout_s=900`、`contact_min_face_speed_m_s=0.3`、`recovery_hold=true`、`legacy_post_hit_hold_steps=20`。
- 候选生成器：seed `20261120`、每模式 48 个候选（baseline 在内）；case 生成器 `max_retries=500`；
  `noise_protocol=none`。
- 物理条件：配置共 10 个条件，P1 阶段按既有设计**只用 `nominal`**（其余条件属 P3）。
- 评分依赖唯一归属 `scripts/exp/tuning_evidence/scoring_contract.py`；`success` 只认
  `safe_complete_success=1`（见 §5.2）。

## 4. 实验身份与计划

### 4.1 身份

| 项 | 值 |
|---|---|
| `campaign_id` | `r1d-t7-fb636f7d560c`（旧事故 campaign `r1d-t7-cbcfdb12299e` 只读，未恢复） |
| campaign root | `runtime/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c` |
| 运行配置（runtime） | `runtime/configs/experiments/r1d_v12_tuning.yaml`，4,487 B，sha256 `440fa70269bbcffc1291071023c26c56e518c3cd506a142ff708ae11064c3bbf` |
| campaign 物化配置副本 | campaign 根 `config.yaml`，4,528 B，sha256 `3463024b9560bc168a50576ff00165e1d39d83c891d3c9533bb40ee05a82f50d`（物化时写入，与运行配置非逐字节相同） |
| 设计 hash | `59dc2dfcb1cf65f5c15b238d9cf77bc8453934e02491be2bbd33f5748f9989bf` |
| 固定输入清单 | `reports/input_manifest.json` sha256 `e8e6db3093c77ad65835993ed0d56194c7bb6da3478fee5898e21a371a5de8f3`；manifest hash `f9c6b3ba1da6a9e152b94a0552665f0b68a6a0b99d576e0f936148a4017b1554`（8 个 repo 文件 + 2 个 campaign 文件 + 23 个模型依赖闭包项 = 33 文件口径） |
| 候选清单 | `reports/candidate_manifest.json` sha256 `e9605a4507eaac49cdbc52675749cfc1c6959ccf0de34f78bf15ed164c97483b`；manifest hash `ad63775b59d882b484d8553e7b40a382421ecb580a26c94c831e1786bec2df74` |
| P1 物化内容摘要 | `content_sha256=7081850b166c4b8169fe7d805e97f09d45c5bcc448cc3487b1673299246ae025`（首次物化于 2026-11-26T18:12:58–59Z 完成；第二次 S0 运行 `reused=true`，内容摘要一致） |
| P1 任务文件 | `tasks/P1.jsonl`，17,645,248 B，sha256 `7b8867e05e3ad6060fe35ff7d11264816bb250d37523376e57da797b0c646d60` |
| 物理模型 hash | `7ee755864bbfc90cadaf0f0f3c05e2451fa81e12c77a9e558285a3b545bad9eb` |
| freeze | `reports/freeze.json` sha256 `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3`，record `cbb485d957be8aad7bb9ccf09d45735c15cb07b34d5055c3490951bcc228e329`，`status=passed`，7 门禁全通过，`run_parameters={workers:8, timeout_s:900}`，`created_utc=2026-11-26T13:53:49.117848+00:00` |
| P0（冻结、只读） | `tasks/P0.jsonl` sha256 `21886fb494a9e9c84ae229284b35da640e376ee2fba8b2597c84bf2e609253fa`；`reports/P0_summary.json` sha256 `06efe2ff6d2687b9cc509698f3c90dd9151e568c15a820a23bb7739ea2b4ab62`；`reports/p0_snapshot/catalog.P0.json` sha256 `5d5edea26467bc5aeecabe0c524f225c12fba8b45d87e62e6d36313be9bda0bc`；`reports/p0_snapshot/results.P0.csv` sha256 `1ce0e3f4ad2c402f78e86306ffb11e15adb1388b77262d6869c7b8283ba6cdd0` |

### 4.2 P1 计划构成（3840）

- 2 模式（`torque` / `position`）× 每模式 48 候选 × 每候选 40 个共同 case = **3840**（每模式 1920）。
- case seed 区间 `[11000, 11039]`（40 个 seed）；`physics_condition_id` 全为 `nominal`；
  任务 schema 全为 `r1d_tuning_task_v2`；`evaluation_protocol_hash`、`code_identity_hash`、
  `physics_model_hash` 全批次单一值。
- 每模式 48 候选（含 baseline `position-9a687629c45c650b` / `torque-00a3d03eb5c9edf4`）、40 个
  case；每候选恰 40 任务、每 case 恰 96 任务（两模式合计）。
- 两模式 **case 集合相同**，同一 case 的 `ball_initial_state` 两模式逐位相同
  （`shared_case_input_mismatch=[]`），即“两个模式科学输入相同”。
- 任务由既有接口物化，不手写任务行；物化前后 P0 不可变文件、P0 raw、P0 summary 与冻结快照的摘要
  逐项一致。P1 物化只新增 40 个 P1 case 文件与 P1 任务/清单文件——该事实由**首次运行**快照
  `s0-pre/post-materialize-snapshot.firstrun.json` 证明（fixed 文件 167→207、新增恰 40 个
  `cases/case-*.json`、`p0_raw` 4400 文件摘要 `afbda47d…` 不变）；第二次运行只是幂等复跑（`added_count=0`）。

### 4.3 运行与监督步骤（实际执行，失败即停）

1. **S0**：`s0_verify_materialize.py` —— Q0 accepted 核对 → runtime 身份/clean/.so → 主树 12 项 dirty
   基线 → campaign preflight → `validate_freeze(verify_current=True)` → 真实 `flock` 无活动协调器 →
   资源预算 → P0 终态复算 → 物化前后不可变快照 → `materialize_campaign(campaign,'P1')` →
   `read_tasks`/`build_cases`/`validate_phase_start(P1, workers=8, timeout_s=900)` 结构断言 →
   freeze 引用存在性。**脚本实际运行两次**：首次完成 P1 物化（18:12:58–59Z；其检查输出未保留，
   快照存为 `evidence/s0-*.firstrun.json`）；修正脚本后第二次运行验证幂等复跑（`reused=true`、
   `added_count=0`），**58/58 PASS**（`evidence/s0-verify.json` `8a439549…`）。
2. **S1 dry-run**：先 `--dry-run`（exit 0，2.85 s，attempted 0，门禁通过），通过后才启动正式 run；
   正式 run 以 `--resume` 启动，命令与退出码见 §7。
3. **S2（可与 S1 并行，只读）**：60 s 采样监视（`logs/s2-monitor.jsonl` 226 样本）+ 启动核验
   （7 路单 owner 证据）+ 结束核验（无第二协调器/无第二 run record/无 OOM/锁已释放）；S2 未写任何
   任务/attempt/结果，未重评分、未选参。
4. **S3（独立清点）**：运行结束后重读全部 3840 计划任务与首次合法终态解析、attempt/结束记录，
   独立复核计数/覆盖/唯一性/证据哈希/P0 不变/freeze 不变/资源墙钟；50 项检查 PASS。
5. **报告**：本文件 + `docs/experiments/README.md` 索引最小更新（新增 1 行、修正 2 行）；报告树内
   恰好一个本地提交，不合 main、不推送。

## 5. P1 正式结果（分母 3840，无剔除）

- run_id：`20261126T181450Z-dce385f93fb4`；launcher started 2026-11-26T18:14:47Z，run record
  started `2026-11-26T18:14:50.870853+00:00` / finished `2026-11-26T22:00:26.562600+00:00`；
  exit code **0**；wall **13539 s**；workers 8、timeout 900、`--resume`（本次实际新跑 3840，
  `skipped_resumed=0`）。
- 结果行：`results.csv` 3940 行 = P0 100 + P1 3840；P1 3840 行 task_id 唯一、无缺失/多余；
  `journal.jsonl` 3940 行、P1 task_id 唯一；`manifests/P1/runs/` 恰 1 条 run record。

### 5.1 分模式计数（S3 独立清点，与 S1 摘要/结果行一致）

| 模式 | 计划 | ok | failed | 成功（safe) | ok-not-success | 首次 attempt 合法终态 |
|---|---:|---:|---:|---:|---:|---:|
| torque | 1920 | 260 | 1660 | 130 | 130 | 1920 |
| position | 1920 | 1113 | 807 | 817 | 296 | 1920 |
| **合计** | **3840** | **1373** | **2467** | **947** | **426** | **3840** |

### 5.2 计数口径（以源码为准）

`run_r1d_tuning.py` 中 `succeeded` 只累计 `safe_complete_success=1` 的任务；
`failed` 取 `status=failed` 轴；`status=ok` 但 `safe_complete_success=0` 既不计 succeeded 也不计
failed（P0 报告称 ok-not-safe，本报告称 ok-not-success）。因此 **ok 1373 + failed 2467 = 3840** 为
完整分母；**成功 947** 与 **ok-not-success 426** 是 ok 的细分（130+817=947，130+296=426）。
本报告不用 `succeeded` 作“ok”代称，避免把 947 误读成 3840 中 ok 数。

### 5.3 失败/未成功原因（`failure_reason` 原值，按任务计）

| 原因 | torque | position | 合计 |
|---|---:|---:|---:|
| `no_qualified_contact:no_physical_contact` | 746（failed）+ 0（ok） | 803（failed）+ 232（ok） | 1781 |
| `no_qualified_contact:face_speed_too_low` | 219（failed）+ 130（ok） | 0（failed）+ 64（ok） | 413 |
| `safety_filter_stop_after_contact` | 695（failed） | 4（failed） | 699 |
| 空（成功） | 130 | 817 | 947 |
| **合计** | **1920** | **1920** | **3840** |

> 说明：上表为按 `failure_reason` 原值的全量分布；ok 行中可以带未达标原因（如
> `face_speed_too_low`、`no_physical_contact`），它们是对“合法完成但未达成功判据”的细分，
> 不改变分母。逐任务明细见 `evidence/p1-results-summary.json` 与 S3 明细。

分模式失败原因（仅 `status=failed` 行）：

| 模式 | failed 行 | `safety_filter_stop_after_contact` | `no_physical_contact` | `face_speed_too_low` |
|---|---:|---:|---:|---:|
| torque | 1660 | 695 | 746 | 219 |
| position | 807 | 4 | 803 | 0 |
| 合计 | 2467 | 699 | 1549 | 219 |

### 5.4 覆盖率、首次有效 attempt 与重试事实

- 计划 3840 / 终态 3840（`phase_completion_status.phase_closed=true`）；`missing`、`invalid`、
  `unknown`、`interrupted`、`unexpected`、`duplicate`、`legacy`、`unverified` **全为 0**。
- 3840 个任务**全部只有 `attempt-0001`**；`attempt-0002` 及以上 **0**；attempt 目录 3840、
  `completion.json` 3840、attempt_resolution 3840；`recovered=0`、`validation_status=validated` 全量。
- 证据完整性：每个 terminal attempt 的 5 个小证据文件共 **19,200 次哈希复核，缺失 0、哈希不一致 0**；
  canonical 行与 `results.csv` 逐字段不一致 0。未对 raw 大产物逐文件哈希（见 §8）。
- 运行中没有人工中断/重试/补跑；S2 只读监督，S3 只读清点；不存在同一 campaign 的第二运行器
  （coordinator.lock 运行期不可获取、结束后可获取；run record 恰 1 条）。

### 5.5 墙钟与资源（实测）

| 指标 | 值 |
|---|---|
| 正式 wall clock | 13539 s（3 h 45 min 39 s），exit 0 |
| 单回合 wall 合计 / 平均利用率 | 101,943.315 s；`sum/8/wall=94.12%` |
| torque 单回合 wall | mean 33.999 s / median 33.810 / p95 37.802 / max 42.445 / min 14.426 |
| position 单回合 wall | mean 19.096 s / median 19.122 / p95 20.567 / max 23.005 / min 16.777 |
| 平均吞吐 | ≈17.02 任务/min（3840/13539 s×60） |
| runner cgroup `memory.peak` | 35,558,871,040 B（33.12 GiB） |
| runner 进程数 / OOM | 13–21 / oom、oom_kill 全 0 |
| loadavg（1 m） | 4.38–10.11 |
| MemAvailable | 32.57–38.93 GiB（MemTotal 62.52 GiB） |
| campaign 体积 / raw | 58,754,532,302 B（58.75 GB，`du -sb` 含目录 inode 口径）；raw 文件字节 58,550,980,077 B（54.53 GiB，S3 证据 st_size 口径；3940 个 task 目录、173,360 文件）；raw 的 `du -sb`（含 43,341 个目录）为 58,728,926,701 B（54.70 GiB） |
| 结束时磁盘 | 632,109,854,720 B 可用（/data 67% used） |

> 上述墙钟均为 **Python FD 求解** 的实际耗时（`backend.effective=python-fd`，见 §3.2），不是 C++ 内核
> 耗时；复现时不应假设 C++ 加速参与本批次。8 worker × 平均 26.55 s/回合（全批次 mean）与 13539 s
> 总墙钟自洽；未出现 timeout（900 s）任务。

### 5.6 与 P0 的关系（只陈述事实，不做优劣判断）

P0 是基线候选的 100 任务冻结批次（ok 28 / failed 72、成功 27），其 4 个不可变摘要与 freeze 在本任务
开始/结束两次重算一致；P1 没有覆盖 P0 的任务、attempt 或阶段 summary。P1 的 48 个候选与 P0 的单
baseline 不是同一比较域，本报告不做跨批次差值、不比较候选排名、不推断提升。

## 6. 工程门禁与独立证据

### 6.1 S0（首次物化 + 第二次幂等复跑 58/58 检查）

关键断言：Q0 accepted（`.workflow/tuning-freeze-validation/integration/codex-verification.json`
`all_passed=true`、`main_after=b3705e6…`）；runtime HEAD/tree/clean/identity/.so 与 §3.1 一致；
freeze 真实接口通过且 4 个冻结引用与 P0 摘要一致；无活动协调器（真实 `flock(LOCK_EX|LOCK_NB)`
可获取，旧 lock 文件保留未删）；资源预算（16 物理核、70% 内存预算、磁盘）满足 workers=8；
P0 终态复算 100/100（ok 28/failed 72、无 unknown/invalid/interrupted）。
**S0 实际运行两次**：首次运行完成 P1 物化（`manifests/P1.materialized.json` 与 `tasks/P1.jsonl` 写于
2026-11-26T18:12:58–59Z；其检查输出未保留，运行前/后快照以 `.firstrun.json` 留证：fixed 文件
167→207、新增恰 40 个 `cases/case-*.json`、`p0_raw` 4400 文件摘要 `afbda47d…` 不变）；修正脚本后
第二次运行验证幂等复跑（`reused=true`、`added_count=0`、fixed 207→207；任务结构/seed/case/两模式
输入一致性断言全过；`validate_phase_start(P1)` ok），58 项检查全 PASS。**即「58/58 PASS」证明的是
幂等复跑，不是物化当次检查；物化当次的不可变性由 `.firstrun.json` 快照证明。**
证据：`evidence/s0-verify.json`（30,453 B，sha256 `8a439549…`）、`evidence/s0-materialize.json`（6,092 B，`2dbb5e00…`）、
`evidence/s0-pre-materialize-snapshot.firstrun.json`（1,254,093 B，`c18fdc96…`）、
`evidence/s0-post-materialize-snapshot.firstrun.json`（1,261,053 B，`becc248d…`）、
`evidence/s0-pre/post-materialize-snapshot.json`（均 1,261,053 B，`aa93a639…`，第二次运行 pre=post）。

### 6.2 S2 只读监督

启动核验（`evidence/s2-start.json` sha256 `ffc1ad09…`，`reports/s2-start.md` sha256 `2ca5e427…`）：
7 路单 owner 证据——`coordinator.lock` flock `EAGAIN`（inode 109454340）、源码 `run_r1d_tuning.py:199-223`
非阻塞锁失败即抛 `CoordinatorLockError`、仅 1 个 campaign root lock、`manifests/P1/runs` 结束前 0 条、
attempt 全 `attempt-0001`、journal task_id 唯一、in_flight=8==workers、cgroup 唯一 runner 树。
结束核验（`evidence/s2-end.json` sha256 `a97e05e9…`，`reports/s2-end.md` sha256 `ba83a096…`）：
无第二协调器（lock 可获取）、run record 恰 1 条且与 `s1-run.json` 一致、无重试、无 OOM 迹象、
锁已释放、campaign 内无文件在运行结束后被改写。
- 过程发现（如实记录）：首次启动尝试因脚本引号错误 exit 127，留下 12 s 前的陈旧 `evidence/s1-run.json`；
  正式运行结束时该文件被覆盖为 `started_utc=2026-11-26T18:14:47Z / exit_code=0 /
  log_summary 非空 / run_records_total=1`（sha256 `5fd384d2…`），风险已解除（S2 独立确认）。
- 已知缺陷（不影响结论）：monitor 早期版本 `MemAvailable` 字段解析为 0；本份 monitor 数据实为
  226/226 样本均 >0（最低 32.57 GiB），报告引用实时 `/proc/meminfo` 复核值。

### 6.3 S3 独立清点（50 项检查全通过）

覆盖全部 3840（不只成功子集）：计划/唯一性/每候选每 case 计数/seed/条件/两模式 case 一致性；
`collect_phase_canonical_rows` + `phase_completion_status` 全量终态解析（八类异常全 0）；attempt
分布（无重试）；19,200 次证据哈希复核；run record/manifest/catalog/results/journal 交叉核对；
P0 4 摘要 + freeze 全部引用证据（S3 记录 23 个 path+sha 对照，覆盖 freeze 内 19 个引用条目/17 个唯一路径）全部一致；runtime 身份与 `.so` 重算一致；
资源/墙钟与磁盘。证据：`evidence/s3-inventory.json`（48,154 B，sha256 `c8c27aa9…`）、
`evidence/s3-inventory-detail.json`（27,106 B，sha256 `ebc6363b…`）、`reports/s3-inventory.md`
（10,712 B，sha256 `fd98e365…`）。

### 6.4 P0 不可变与 freeze 未变（开始/结束两次重算）

- `tasks/P0.jsonl` `21886fb4…`、`reports/P0_summary.json` `06efe2ff…`、
  `reports/p0_snapshot/catalog.P0.json` `5d5edea2…`、`reports/p0_snapshot/results.P0.csv`
  `1ce0e3f4…`、`reports/freeze.json` `38734648…` —— 全部与冻结记录一致，字节未变。
- freeze 状态 `passed`，7 门禁全 true；19 个证据引用条目、17 个唯一本地路径（4 个 campaign 内唯一
  路径 + 13 个 `.workflow/tuning-freeze-validation/new-execution-2026-11-26/evidence/` 下唯一路径）
  全部原地存在且 sha256 一致；未重 freeze、未改原 check、未移动/删除任何冻结路径。
- runtime HEAD/tree/clean、code identity digest、`.so` 哈希在运行结束后重算一致；`coordinator.lock`
  文件保留（未删），仅 flock 释放。

## 7. 复现与继续

### 7.1 环境与真实命令（本次实际执行）

```bash
export RUNTIME=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-tuning-campaign
export PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python
cd "$RUNTIME"
export PYTHONPATH="$RUNTIME"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg MUJOCO_GL=egl
export LD_LIBRARY_PATH="$("$PY" -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))'):${LD_LIBRARY_PATH:-}"

# 1) 只校验清单/门禁，不跑仿真（S1 前置，本次 exit 0，2.85 s）
"$PY" scripts/exp/run_r1d_tuning.py --config configs/experiments/r1d_v12_tuning.yaml \
  --phase P1 --workers 8 --dry-run

# 2) 正式运行（本次实际命令；exit 0，wall 13539 s）
"$PY" scripts/exp/run_r1d_tuning.py --config configs/experiments/r1d_v12_tuning.yaml \
  --phase P1 --workers 8 --resume
```

- 必须运行 runtime 树内的 `scripts/exp/run_r1d_tuning.py`（身份由源码 `PROJECT_ROOT =
  Path(__file__).resolve().parents[2]`（第 91 行）决定，即脚本所在树，不由 cwd 决定），并以 runtime 为
  cwd 使 `--config` 相对路径与 `PYTHONPATH` 指向该树；主树有 12 项用户未提交改动，不应由主树运行本批次。
- 该命令为单协调器；**同一 campaign root 不可并发第二个运行器**（非阻塞 flock 会抛
  `CoordinatorLockError`）。
- 连续自动步骤应 `set -euo pipefail` 并检查真实退出码、run record 数、日志 summary 行；本次
  launcher 的 `evidence/s1-run.json` 记录了 exit_code/wall/run record/log sha。

### 7.2 隔离重现（不要覆盖原 campaign）

P1 已全部终态，`--resume` 在本 root 上会 0 attempted（不会重跑）；若要真正重演/对照，必须在**独立
campaign root** 或复制出的 scratch 树上进行（`--campaign-root <scratch>` + 独立 config/root），
不得在原 campaign root 上 `rm`/覆盖/追加人工结果。原始 P1 数据只读保留在
`runtime/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c`。

### 7.3 只读复核（S3 使用的接口，可重跑）

```bash
cd "$RUNTIME" && export PYTHONPATH="$RUNTIME"
"$PY" - <<'PY'
from pathlib import Path
from scripts.exp.r1d_tuning_schema import load_campaign, read_tasks, sha256_file
from scripts.exp.tuning_evidence.phase import collect_phase_canonical_rows
from scripts.exp.tuning_gates.closure import phase_completion_status
root = Path("experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c")
tasks = read_tasks(root / "tasks/P1.jsonl")
rows = collect_phase_canonical_rows(root / "tasks/P1.jsonl", tasks, campaign_root=root)
print(len(tasks), sha256_file(root / "tasks/P1.jsonl"))
print({k: phase_completion_status(tasks, rows)[k] for k in
       ("phase","planned_tasks","terminal_tasks","status_counts","per_mode","phase_closed")})
PY
```

### 7.4 冻结路径依赖（不要移动/删除）

freeze 的 17 个唯一证据路径分别位于 `.workflow/tuning-freeze-validation/new-execution-2026-11-26/evidence/`
（13 个）与 campaign 内（4 个）；参考 Q0 报告 §7.2/§8.5。它们是冻结证据，不是可清理的临时文件。

## 8. 限制与未覆盖

1. **单批次且任务不独立**：P1 只运行一次，无重复实验/重复种子，不能估计运行间方差；40 个共同
   case 在 48 候选×2 模式间复用（每 case 96 个任务），固定搜索网格不是随机抽样，不满足独立重复
   假设，因此本报告只给描述性比例，不给置信区间、也不量化泛化精度（候选比较/正式统计属 Q2）。
2. **仅 nominal**：P1 按设计只跑 `nominal` 物理条件，不覆盖阻尼/armature/球拍质量/弹性/组合难度
   （属 P3）。
3. **无选择/无排名**：本任务不做 Q2 的全量重评分与固定排名，未生成晋级 decision；报告中的分模式
   计数不能当作候选优劣结论。
4. **并发正确性未验证**：8 worker 并行未经本项目并发正确性验证（`concurrency_verified=false`），
   只有“全部子进程 exit 0 + 证据哈希一致”的间接支持；P1 未做 W=1 全量对照。
5. **P1 阶段 summary 文件缺失**：runner 不写 `reports/P1_summary.json`（run record 无 `summary` 键、
   `phase_decision_sha256=null`）；本报告与 S3 用 run record + `results.csv`/`journal.jsonl`/canonical
   行重建计数。
6. **证据哈希范围**：只对 attempt 的小证据文件（19,200 次）与关键清单/结果文件做哈希；raw 大产物
   （文件字节 58,550,980,077 B = 54.53 GiB，st_size 口径）只计数与目录核对，未逐文件哈希。
7. **资源数字为 cgroup 观测**：`memory.peak` 含写 raw 产生的 page cache（可回收），不代表常驻 anon；
   运行结束 cgroup 被删除，最终 `memory.stat` 不可后读（仅运行中采样与末样本）。
8. **平台与求解后端**：仅 Linux x86_64 + Python FD 路径；本树 C++ 扩展虽已真实构建并核哈希
   （§3.1），但七维 R1D 不能使用旧的六维 C++ 内核，P1 全部 3840 个任务的实际后端为 `python-fd`
   （§3.2）。Windows/其他平台未验证，不得外推。
9. **未接真机/实时**：无 SDK、无硬件、无 DDS；离线仿真耗时不得称实时；R1D 阶段 4 红线不变。
10. **主树用户改动只读**：主树 12 项用户未提交改动未被吸收/清理；报告树与主树独立。
11. **旧 campaign/旧暂停证据**：`r1d-t7-cbcfdb12299e` 等旧对照只读保留，未恢复、未续跑；本任务是
    新执行，不是旧实验的 resume。
12. **报告时点与审查状态**：本报告是候选提交时点的报告；GLM-5.4/high 前置审查已完成 1 次并已处置
    （不重复调用），Codex 审查轮次与最终验收状态以任务工作流 `.workflow/tuning-p1-search/`
    （`review.md`/`state.yaml`）为唯一事实来源；本任务不追加审查调用。

## 9. 过程记录与关键文件

过程记录（不随报告分发）位于仓库 `.workflow/tuning-p1-search/new-execution-2026-11-27/`；原始数据在
campaign root。主要证据与哈希：

| 文件 | 字节 | sha256 |
|---|---:|---|
| `evidence/pre-run-env.json` | 1,404 | `54c264c1c9fcc8d31fb4e659945f554b0e1373b4086e44085dbb38d562a17682` |
| `evidence/p1-plan-summary.json` | 12,427 | `1d2dceb73cb979dea6f22d35c9084ae95b66412ece40974aca513b5997f23ecc` |
| `evidence/s0-verify.json` | 30,453 | `8a439549872e5f51073ef6f86c6a3ddea0877cf94d1a378e8f9fafb54e42ee9d` |
| `evidence/s0-materialize.json` | 6,092 | `2dbb5e005ee4f4d4f95fc126201d3a84e2a26cb20509075776b3da14831bc8e2` |
| `evidence/s0-pre-materialize-snapshot.firstrun.json` | 1,254,093 | `c18fdc96e768ed60dae41c907c76a28947b573a0d04d276b27d0280fcc9c0926` |
| `evidence/s0-post-materialize-snapshot.firstrun.json` | 1,261,053 | `becc248dd564958f4d7badfef12dd5541bf5fd2e87069f36d2784c9032b89d73` |
| `evidence/s0-pre-materialize-snapshot.json` | 1,261,053 | `aa93a639daa611ced7941df7880c3efc93947be68787243433becd776f2041fe` |
| `evidence/s0-post-materialize-snapshot.json` | 1,261,053 | `aa93a639daa611ced7941df7880c3efc93947be68787243433becd776f2041fe` |
| `evidence/s1-run.json` | 6,993 | `5fd384d2118774af5a29ece9c3d4e7515a9337f6d9cd351d6adb577ee5e91914` |
| `evidence/s2-start.json` | 19,698 | `ffc1ad091134ee19399f194b622e4021e5709cf9daf9abfe33b8caa90ce9eabc` |
| `evidence/s2-end.json` | 20,431 | `a97e05e9495d7258bd5569ec53a32948f0e55a913f8cc5161395b1dd8909e208` |
| `evidence/s2-monitor-summary.json` | 2,508 | `e567f826e07fae98b6c0eb0808aa2f45df7e65600a815241d5198779697111d3` |
| `evidence/s3-inventory.json` | 48,154 | `c8c27aa9664586eac4f73a16964114986190daef675690f1185c2dd576b72fc5` |
| `evidence/s3-inventory-detail.json` | 27,106 | `ebc6363bc23b990e2de8667936ff55d81d3f677c802dc8109efa3130e29b7951` |
| `evidence/p1-results-summary.json` | 3,960 | `1aee8b8dd34bb26611cc80b1abfd2880e43b4328bd95e6e8769911725cad6d6b` |
| `logs/s1-dry-run.log` | 1,495 | `5b37800c37949df6bb3240065a59ae27bd315cf91a36589b6e90e504e86ccae4` |
| `logs/s1-formal.log` | 597 | `b176ea4649cfe1aec2e576a4b8d7697c08cb833aea084944f5328935e7ff7659` |
| `logs/s2-monitor.jsonl` | 283,646 | `633802f4066a4fa2ffde633e1854b9c55360e70647a1af73b8a6ab1e578154a3` |
| `reports/s2-start.md` | 8,659 | `2ca5e4272b1748f864e3797a73ed419c552d5a8e2f76df4e81db5d2974afa13c` |
| `reports/s2-end.md` | 7,898 | `ba83a0964a6690a6e77dc9a1f4fe1b5a1113334c72f456a8452fa9c7c79967f4` |
| `reports/s3-inventory.md` | 10,712 | `fd98e365bb727e680f6c72e764e5bcdbb1bcf9070b0579855b3df9e8b9e246a1` |
| `scripts/s0_verify_materialize.py` | 26,958 | `4fe1b16c55394d9f82360be0e45b9f6db2126d1aab41386ed90798a8e4477236` |
| `scripts/s1_run_p1.sh` | 3,699 | `26c09207df7684fd6dc88df77fbace8e305a364931784d5ec37faa0d71dfb558` |
| `scripts/s2_monitor.py` | 9,216 | `10c59723483d9486125c4e4f5dace20efe108f0f34007ffbcfcfea9e205f9541` |
| `tmp/s1-start.json` | 700 | `20cad7acc8ef21fb1487d0c67f657ba71ae5e1992ec5902fce9e8141983c8257` |
| `campaign tasks/P1.jsonl` | 17,645,248 | `7b8867e05e3ad6060fe35ff7d11264816bb250d37523376e57da797b0c646d60` |
| `campaign results.csv` | 2,577,318 | `2cbde81ab2475a95507da90235978a0bc44ee816aec0cf1b9f1246d607f86e42` |
| `campaign journal.jsonl` | 4,480,030 | `16727ae648fc88cfb5f759ff56b840e46dbc0de46667179ee1cb174e140824f1` |
| `campaign manifest.json` | 4,900 | `2c8a06b567e420b99511267f1b8578b6c435cedf24f1188891768ead7bbe3b84` |
| `campaign catalog.json` | 392 | `7230908e991a86ad5bd861594c4d27283c20f8dd4257d53a51562cff3e9c6fef` |
| `campaign manifests/P1/runs/20261126T181450Z-dce385f93fb4.json` | 4,328 | `33809e3465b019406fb55ee2a0206aaf07cb308140a726571310e1ac1d806041` |
| `campaign reports/freeze.json` | 25,129 | `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3` |
| `campaign coordinator.lock` | 274 | `cf0d12a147a0d0bcffa8c3a9a20f9fd739c57db0fa6ef640ce58e8676f68fb1a` |

注：`reports/s2-start.md`/`s2-end.md`/`s3-inventory.md` 为过程报告，随 `.workflow` 本地保留；
campaign 侧路径相对于
`runtime/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c`。本报告未把原始数据纳入版本控制
（`experiment_data/` 被 `.gitignore` 忽略），也未复制 raw 产物（文件字节 54.53 GiB，st_size 口径）。
