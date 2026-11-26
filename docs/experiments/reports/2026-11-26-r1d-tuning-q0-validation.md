# R1D×V12 调参 Q0 验证报告（tuning-freeze-validation · 2026-11-26 新执行）

- 日期：2026-11-26（Asia/Shanghai；本报告只采用本次新执行 2026-11-26 的 Linux 运行证据）
- 任务：`tuning-freeze-validation` / Q0（plan revision 2 新执行，切片 S0–S5）
- 实验代码（与本报告 base 分离，见 §3）：commit `b9b00bd4e9e1ea75123c545f626ae0e6dc33ac60`，
  tree `ac3808f38c970ceeb39ddc28aa8b502c07370ac1`，`dirty=false`，
  code identity digest `e2d1382ce6957ab93367b83f3e55d1b5f9df4ee884f826a45130506cd6b885c8`
- 报告 base：`b9b00bd4e9e1ea75123c545f626ae0e6dc33ac60`（main；报告分支 `tuning-freeze-validation-report`
  仅新增本报告与索引一行，父提交 = base）
- 运行工作树：`.worktrees/r1d-tuning-campaign`（detached 于实验代码 F，运行前后 HEAD/tree/clean 不变）
- 实验 campaign：`r1d-t7-fb636f7d560c`（新生成，与旧事故执行 `r1d-t7-cbcfdb12299e` 不同）
- 作者/提交者：`Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`
- 状态：**Q0 完成；freeze 已用真实接口写出并通过 `validate_freeze(verify_current=True)`；未合 main、
  未推送远端、未做 Windows/硬件验证、未启动 P1。** 本地过程记录（脚本/日志/evidence/freeze/campaign）
  不随本报告分发，见 §8 与 §9。

## 1. 结论摘要

Q0 的 S0–S5 全部完成，工程门禁与 100 条 P0 正式任务均取得可复核证据：

| 切片 | 结论 | 关键计数 |
|---|---|---|
| S0 基线/冻结输入 | PASS | HEAD/tree/clean 一致；identity digest 一致；preflight ok；P0 计划 100 任务；无旧协调器锁 |
| S1 候选/物理接线 + 回归 | PASS | wiring 19/19、physics 5/5；回归 **946 passed / 0 failed / 0 skipped**（32 文件，两段串行） |
| S2 旧 P0 输入对照 | PASS | 50/50 case 科学输入逐位一致；100 任务 21 字段中 13 相等、8 个差异全部可归因；未解释差异 **0** |
| S3 正式 P0（100 任务） | PASS | planned 100 / terminal 100；ok 28 / failed 72；validation validated 100；unknown/invalid/interrupted/missing **0** |
| S4 并行等价 + resume | PASS | W=1 vs W=8：4/4 任务数组/事件/评分逐项一致；W=8 vs 正式同案例 4/4 一致；resume 新 attempt 0、旧 attempt 字节变化 0 |
| S5 独立复核 + freeze | PASS | 100/100 attempt 重评分一致；800/800 必需文件、500/500 产物摘要；P0_summary 重算 diff 0；freeze 7 门禁全 passed |

正式结果（分母 100，未删除、未择优重跑、未改候选/阈值）：

- **torque**：50/50 任务 `status=failed`，`failure_reason=safety_filter_stop_after_contact`
  （触球后安全停，属合法科学失败）；`success=0`、`safe_complete_success=0`、`unavailable_reason=all_miss`。
  按 `run_metrics.stop_reason` 细分：49 个为触球后主阶段安全停（`stop_reason=unsafe`、`mpc_done=false`，
  触球后 2–12 步停）；1 个任务（`5d18ee12…`，case `case-bfe293f0be045add`）跑满 270 步计划 horizon
  （`stop_reason=max_steps`、`unsafe_stop=false`）后，恢复阶段立即因 `q upper bound violated, joint=5`
  失败（`recovery.failed=true`、`v12_episode.emergency_stop_count=1`）。两类都按既有 scoring 合同归为
  合法失败，分类计数与分母不变；逐任务依据见 §5 与返修核验记录。
- **position**：50 任务中 `status=ok` 28、`failed` 22；`success=27`、`safe_complete_success=27`，
  success rate 0.54（95% CI [0.4040, 0.6703]）；22 个失败均为
  `no_qualified_contact:no_physical_contact`；另 1 个 `status=ok` 但未达安全完成
  （`no_qualified_contact:face_speed_too_low`，`safe_complete_success=false`），**不计入 safe**。
- 无 `timeout`/`error`/`interrupted`/`unknown`/numerical failure（逐项为 0）。不设命中率下限。

freeze（真实接口，路径与摘要见 §7）：`reports/freeze.json`
sha256 `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3`，
`record_sha256` `cbb485d957be8aad7bb9ccf09d45735c15cb07b34d5055c3490951bcc228e329`，
`status=passed`；7 项检查各自带真实证据文件与 sha256；`run_parameters={workers: 8, timeout_s: 900.0}`。
本 freeze 是 **SP01 修订版**：原 freeze（`bdb1945f…`/`17abf840…`）的 `p0_complete` 绑定正常后续阶段会
改写的根 `catalog.json`/`results.csv`，P1 正常追加后会使 `validate_freeze` 失败；修订仅把这两项改为
P0 不可变快照（`reports/p0_snapshot/…`，与源文件逐字节相同），其余身份/清单/摘要/参数/检查不变，
原 freeze 字节永久保留（§7.2）。

未解决项：无阻塞项；限制与未覆盖范围见 §9。

## 2. 范围与不可声称

### 2.1 本轮范围

- S0：基线、机器/环境、旧协调器锁、freeze-inputs 草稿。
- S1：当前代码的候选解析/执行器/随挥/物理覆盖接线探针 + E 计划相关 pytest 去重集合回归。
- S2：当前 P0（F）与旧 P0 输入的静态对照（科学输入/case 身份/身份契约/物理哈希分解/旧结果内部一致性）。
- S3：真实 `load_campaign` / `assert_preflight` / `materialize_campaign` 物化新 P0，100 个正式任务
  （50 case × 2 mode），调度器唯一协调器，dry-run 后 `--resume` 正式运行，finalize 汇总。
- S4：前两个 P0 case × 两模式 4 任务，W=1 与 W=8 独立 diagnostic 目录；数组/事件/评分逐项对照；
  另有 W=8 的 resume 完整性（前后哈希快照）对照。诊断不进 100 分母。
- S5：独立内部复核者对 100 份 ok/failed 原始证据只读复核 + 独立重评分 + 汇总/分母/unknown 核对；
  再由集成者用真实 `write_freeze`/`validate_freeze` 写并校验 freeze。

### 2.2 不可声称

- 未合 main、未推送远端；`freeze.json` 与 raw campaign 位于被 `.gitignore` 忽略的
  `experiment_data/`，不随本报告分发；本报告只提供身份/哈希/命令以便审计与复现。
- 未在原生 Windows/native、真机、Unitree SDK、硬件或实时条件下验证；数值为 Linux x86_64
  + Python FD 仿真离线量级，**不得称实时**。
- 未启动 P1（候选筛选）及后续 Q1/Q2；本报告不选择候选、不改变阈值、不把 P0 当调参结论。
- 旧执行（2026-11-22，代码 `8555e32`，campaign `r1d-t7-cbcfdb12299e`）的结果/证据只是历史事故记录，
  本报告不把它们当作本次执行的完成证据；S2 对照用的是旧 P0 输入源
  `.../Tennis_robot_mujoco_sim_worktrees/tuning-integration`（HEAD `c96a87d`，只读，campaign
  `r1d-t7-0f7f27ce3dd4`），仅作输入/身份对照，并明确标注为旧代码/旧约束。
- 本报告不宣称跨运行可重复性（正式 P0 只运行一次；确定性由 S4 等价性/合同与单次内部一致性支撑）。

## 3. 代码、环境与运行参数

### 3.1 代码身份

| 项目 | 值 |
|---|---|
| 实验代码 commit | `b9b00bd4e9e1ea75123c545f626ae0e6dc33ac60`（main；前置依赖 `unitree-real-readiness-v1` 已自动验收并合入本地 main） |
| 实验代码 tree | `ac3808f38c970ceeb39ddc28aa8b502c07370ac1` |
| dirty | `false`（tracked diff sha256 = 空串 sha256；untracked manifest 空） |
| code identity digest | `e2d1382ce6957ab93367b83f3e55d1b5f9df4ee884f826a45130506cd6b885c8` |
| 运行工作树 | `.worktrees/r1d-tuning-campaign`（detached；运行前后 HEAD/tree 不变、clean） |
| C++ 扩展 | 在本工作树真实构建：`src/cpp/iLQR_Core.cpython-311-x86_64-linux-gnu.so` sha256 `72287663fcf59b71c1bbe8ef56bc09d92a12ea1019daf26e2bbda6a71cf4be04`；`build_ext --inplace`，未与其他工作树共享 |
| 报告 base | 同 commit `b9b00bd`（报告分支只有一个新增提交，父=base） |

主工作树（仓库根）保留 **12 项用户未提交改动：9 个 tracked 修改 + 3 个未跟踪（合计 12；
`git status` 12 行、`git diff --stat` 9 文件）**，本次**未被读入**冻结输入；运行工作树与主工作树
工作目录互不影响。该计数与前置依赖验收记录一致（`codex-verification.json` 的 12 项用户文件 checks
全 true；`codex-before.json` 记录同一 12 项），未新增历史事实。

### 3.2 环境

| 项目 | 值 |
|---|---|
| Python | 3.11.16（`/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python`） |
| NumPy / MuJoCo | 2.4.6 / 3.9.0 |
| 平台 | Linux 6.8.0-138-generic x86_64 glibc2.35 |
| CPU | 12th Gen Intel i9-12900K：16 物理核 / 24 逻辑核，1 NUMA 节点 |
| 内存（S0 时） | MemTotal 62.52 GB，MemAvailable 41.73 GB |
| 线程 | `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1` |
| 渲染/后端 | `MPLBACKEND=Agg`、`MUJOCO_GL=egl`；`LD_LIBRARY_PATH` 指向当前解释器的 mujoco 包目录 |
| 可视/异步 | `viewer=false`、`async_replanner=false`、`first_plan_flight=false`（worker 调用与 100/100 `resolved_config` 实测；S0 evidence 的 async 字段措辞勘误见 §9.9） |
| pytest 历史基线 | `EPISODE_ASSESSMENT_LEGACY_BASE=.worktrees/r1d-sim-integrity-history`（HEAD `e8416ef`，只读） |

### 3.3 workers 决策（先证据后批准）

- 物理核 16，非仅逻辑核 24；S0 时 MemAvailable 41.73 GB，70% 预算 = 29.21 GB（28,800 MiB 量级），
  按 1 GiB/worker 的内存上界得内存允许上限 27；配置默认 workers=4，计划建议 8。
- **本次批准 workers=8，timeout=900 s**；S4 实测单 episode 峰值 RSS ≤ 0.75 GiB，
  W=8 诊断进程树峰值 2.98 GiB、正式 100 任务运行进程树峰值 5.96 GiB，均远低于 29.21 GB 预算
  （证据：`s4-w1-run.json`、`s4-w8-run.json`、`s3-run.json` 的 `memory_budget` 字段）。
- 该批准是"在内存/物理核证据下的 8 worker"，不是对"多进程并发正确性"的凭空宣称；
  并发正确性由 S4 的 W=1/W=8 等价性与 resume 检查提供实测证据。

### 3.4 科学协议（未修改）

`evaluation_protocol_hash = 1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a`；
字段：total_steps 500、contact_deadline_step 400、min_post_contact_steps 100、
legacy_post_hit_hold_steps 20、settle_window_steps 20、contact_min_face_speed_m_s 0.3、
qdot_limit_rad_s 0.5、qdot_ratio_limit 0.1、tcp_limit_m_s 0.1、recovery_hold true、timeout_s 900.0。
P0 的 50 个 case（seed 10000–10049）、1 个 baseline 候选/模式、10 个 physical condition 与
design hash `59dc2dfcb1cf65f5c15b238d9cf77bc8453934e02491be2bbd33f5748f9989bf` 均按既有配置，
**未改阈值/协议/候选生成器**。

## 4. 实验身份与计划

| 项目 | 值 |
|---|---|
| campaign_id | `r1d-t7-fb636f7d560c`（由配置内容派生；与旧 `r1d-t7-cbcfdb12299e` 不同） |
| campaign 配置 | `configs/experiments/r1d_v12_tuning.yaml` sha256 `440fa70269bbcffc1291071023c26c56e518c3cd506a142ff708ae11064c3bbf` |
| materialization content_sha256 | `b934966c6eb4e1e6a7951126d02418a2b03c6a6a4f90bb1d0aef3e6b793daf28`（`reused=false`） |
| tasks | `tasks/P0.jsonl` sha256 `21886fb494a9e9c84ae229284b35da640e376ee2fba8b2597c84bf2e609253fa`；100 任务，schema `r1d_tuning_task_v2` |
| 计划构成 | 50 case × 2 mode；每模式 48 个候选、仅 baseline 候选（torque `torque-00a3d03eb5c9edf4`，position `position-9a687629c45c650b`）；100/100 `physics_condition=nominal`；seed 10000–10049 |
| 物理输入 | `physics_model_hash=7ee755864bbfc90cadaf0f0f3c05e2451fa81e12c77a9e558285a3b545bad9eb`；10 个 condition 文件（P0 仅 nominal） |
| 候选清单 | `reports/candidate_manifest.json` sha256 `e9605a4507eaac49cdbc52675749cfc1c6959ccf0de34f78bf15ed164c97483b`，manifest hash `ad63775b59d882b484d8553e7b40a382421ecb580a26c94c831e1786bec2df74` |
| 输入/模型依赖 | `reports/input_manifest.json` sha256 `e8e6db3093c77ad65835993ed0d56194c7bb6da3478fee5898e21a371a5de8f3`，manifest hash `f9c6b3ba1da6a9e152b94a0552665f0b68a6a0b99d576e0f936148a4017b1554`（33 文件：repo 8 + 模型 include/mesh/texture 闭包 23 + campaign protocol/config 2，S5 逐文件 sha/size 核对） |

运行（唯一协调器：调度器 `scripts/exp/run_r1d_tuning.py`；仅一个 campaign runner）：

1. S3 物化：真实 `materialize_campaign(campaign, 'P0')`（非手写任务）；证据 `s3-materialize.json`。
2. dry-run：`run_r1d_tuning.py --config configs/experiments/r1d_v12_tuning.yaml --phase P0 --workers 8 --dry-run`
   → exit 0，`attempted=0`，run_id `20261126T122213Z-daa205e7092e`；stderr 明确 "workers=8 并发未经本项目
   并发正确性验证"（预期告警；S4 专门实测等价性）。
3. 正式运行：同一命令改 `--resume`，run_id **`20261126T123900Z-60c49eba1e6f`**，
   started 2026-11-26T12:39:00Z / finished 12:44:47Z，workers 8，timeout 900 s，
   调度器 wall 346.87 s（外部采样墙钟 348.10 s，exit 0），run record sha256
   `4b43d6c6e0b6e8e578eea245c6459d2666c134a0a189462c8551cbf06b307582`。
4. finalize：真实 `summarize_campaign(catalog, phase='P0')` + 汇总写出
   `reports/P0_summary.json`（sha256 `06efe2ff…`）与 `stats/`（`stats/results.csv` sha256 `4e27dff0…`）。

## 5. P0 正式结果（全部 100 条，分母无剔除）

来源：campaign `results.csv`（sha256 `1ce0e3f4ad2c402f78e86306ffb11e15adb1388b77262d6869c7b8283ba6cdd0`）、
`journal.jsonl`（`23f2eb82…`）、`catalog.json`（`5d5edea2…`）、`manifest.json`（`e5694f48…`）、
`reports/P0_summary.json`（`06efe2ff…`）。每任务恰好一个 `attempt-0001` 目录。

| 指标 | torque | position | 合计 |
|---|---|---|---|
| planned / terminal | 50 / 50 | 50 / 50 | 100 / 100 |
| status ok | 0 | 28 | 28 |
| status failed | 50 | 22 | 72 |
| validation validated | 50 | 50 | 100 |
| success（严格命中且安全完成） | 0 | 27 | 27 |
| safe_complete_success | 0 | 27 | 27 |
| contact_success | 50 | 27 | — |
| post_contact_safety_stop | 50 | 0 | — |
| forbidden_contact | 0 | 0 | 0 |
| error / timeout / interrupted / unknown | 0 | 0 | 0 |
| numerical_failure / unknown | 0 | 0 | 0 |

失败原因（全部为合法科学失败，不删不改）：

| 原因 | 数量 | 说明 |
|---|---|---|
| `safety_filter_stop_after_contact`（主阶段 unsafe 停） | 49（torque） | 触球后主阶段安全停（`stop_reason=unsafe`、`mpc_done=false`、触球后 2–12 步）；`unavailable_reason=all_miss`，success=0 |
| `safety_filter_stop_after_contact`（horizon 跑满后恢复失败） | 1（torque） | task `5d18ee12…`：`stop_reason=max_steps`、`unsafe_stop=false`，恢复阶段 `q upper bound violated, joint=5`（`recovery.failed=true`、`emergency_stop_count=1`）；仍属合法科学失败 |
| `no_qualified_contact:no_physical_contact` | 22（position） | 未产生合格物理接触 |
| `no_qualified_contact:face_speed_too_low` | 1（position） | `status=ok` 但 `hit_type=passive`、拍面速度 0.20894 m/s < 0.3，`safe_complete_success=false`，**不计入 safe** |

- position success rate 0.54，95% CI [0.40398634328388083, 0.6703056539821737]（Wilson 区间，z=1.96）；
  该区间仅描述本次 50 个固定 case 的观测，不设下限、不外推。
- 该 ok-but-not-safe 任务 id：`3a5d19f2751555447b374190551b0911fd8cfd87433c15f84252b31d26312331`。
- 与旧执行（2026-11-22，旧代码/旧 campaign）的 28/72/27 计数相同只是历史对照；本次数值由新代码
  `b9b00bd` + 新 campaign `r1d-t7-fb636f7d560c` 重新独立运行得到，不是旧结果转抄。
- torque 两个失败子类的原始依据为各任务 `raw/<task_id>/attempt-0001/evaluation.json`（50/50 可复核）：
  horizon 跑满任务的 evaluation sha256 `6a677e1c…`，contact step 258（active，face 1.77365599060553 m/s）、
  `post_contact_steps=11`、`total_steps=500`、`evaluated_steps=270`；`run_metrics`/`safety`/`recovery`
  字段与 `v12_episode.emergency_stop_count` 见返修核验记录 `failure-mechanism.json`（本地过程记录，
  不随仓库分发）。分类由既有 `src/sim/episode/assessment/scoring.py` 完成，未改评分/阈值/分母。

## 6. 工程门禁与对照（S1/S2/S4）

### 6.1 S1：候选/物理接线（PASS）与回归（PASS）

探针只读（不跑完整回合、不 materialize、不写 `experiment_data/`），运行前后 HEAD/tree/clean 与 `.so`
摘要一致；证据：`s1-candidate-wiring.json`（sha256 `dda155aa…`，19/19）、
`s1-physics-consistency.json`（`22b8fcc3…`，5/5）、`s1-report.md`（`0b1803df…`）。

已核实的接线事实（当前代码，实际解析而非 fixture）：

- 候选 payload/`resolve_candidate` 通过真实校验；position 的 kp/kd 在**三个环境**
  （执行 `ProfileSimEnv`、规划 `ProfilePlanningEnv`、`planning_env_factory`）的
  `actuator_gainprm`/`actuator_biasprm` 与 `env._kp/_kd` 全部一致
  （position-0 kp `[400,400,250,120,60,40,40]`/kd `[12,12,8,5,2.5,1.5,1.5]`；
  position-1 为对应缩放组，数值见 evidence）；torque 候选 kp/kd 为 `None`，
  增益保持 `gainprm[:,0]=1`、`biasprm=0`（与旧行为一致）。
- 随挥：position `follow_through_steps=60`、`length=0`、`v_terminal=0.3`、`trigger=planned`、
  `follow_through_start=250`（真实触发 step=250、k_hit=1），`is_done` 在 60 步时 False、61 步 True；
  torque `no_follow_through=true` 时随挥步数/长度/终速均为 0。
- 物理覆盖：10 个 physical condition 的执行侧覆盖真实生效（damping/armature/racket mass+inertia/restitution），
  规划侧保持 nominal 隔离且 nominal 无变化（planning sha `6bc74eb2…`）；执行侧覆盖与规划隔离均逐条实测；
  8 个非法组合全部被真实拒绝（异常类型与旧 S1 一致）。
- 可达性事实不变（position near 83 > far 50 使 mid 窗口不可达；torque far 300 > |k_hit| 251；
  torque 随挥为零），属当前代码事实而非失败。

回归（E 计划相关去重集合 32 文件；串行两段，先 part1 后 part2，均独占运行）：

| 段 | 文件数 | 结果 | 耗时 | 证据 |
|---|---|---|---|---|
| part1 | 31 | 929 passed / 0 failed / 0 skipped / 0 error | 约 472 s | `regression-part1.log`（`88c2e1eb…`）、`regression-part1-junit.xml`（`95621b94…`） |
| part2（equivalence 独占） | 1 | 17 passed | 0.59 s | `regression-part2-exclusive.log`（`acf52c6b…`）、`regression-part2-junit.xml`（`297a934c…`） |
| 合计 | 32 | **946 passed / 0 failed / 0 skipped** | — | `regression-final-summary.json`（`57ba36ba…`）、`regression-final-report.md`（`cc2f5ed4…`） |

两段实际命令见 §8 第 3 步。31 文件**精确清单**以真实 JSON 为准：
`evidence/s1-regression.json` 的 `file_sets.part1_declared`（31 项）与 `part2_declared`（1 项），
另有 `regression-final-summary.json` 的 `test_files`（32 项）可交叉核对；两段 junit 的实际观测集合
与清单一致。`s1-regression-2026-11-26.py` 是**日志/XML 汇总器**（读取两段 junit 与日志，生成
summary/report），自身不执行 pytest、也不是两段执行封装；`regression-final-report.md` 是汇总结果，
不含 31 文件清单。测试集按当前 `b9b00bd` 内容选取（旧 32 文件清单只作导航）。

测试集合按当前 `b9b00bd` 内容重新选取（旧清单只作导航）；旧执行 855 passed 的差异来自 F 内测试重写
（如 equivalence 用 H2 纯评分 oracle），非本次放宽。修复包对合法行为的影响见 S2。

### 6.2 S2：与旧 P0 的输入对照（PASS）

证据：`s2-legacy-diff.json`（sha256 `99a5fe96…`，`passed=true`）、`s2-report.md`（`e1fb60fd…`）。

- 旧 P0 结构完整：100 任务 = 50 case × 2 mode、seed 10000–10049、100/100 nominal、baseline 候选；
  旧 campaign `r1d-t7-0f7f27ce3dd4`（运行 commit `e98c4c7`，只读源树 HEAD `c96a87d`，clean，
  9 个关键文件 sha 与对照前记录一致）。
- 科学输入：50/50 case 的 `p0/v0/p_hit`（float.hex 逐位）与 `case_id`/generator 全部一致；
  100 任务 21 个字段中 13 个 100/100 相等（含 phase/mode/candidate/case/physics_condition/
  evaluation_protocol(_hash)/task_overrides/effective_config/ball_initial_state/inputs/output_template），
  8 个差异字段全部可归因：`schema_version`/`identity`/`task_payload_sha256`（任务身份 v2 契约）、
  `campaign_id`（单源化契约）、`code_identity_hash`（新代码 F）、`physics_model_hash`
  （路径前缀 + 三配置单源化重述，数值语义与旧硬编码相同）、`argv`（仅嵌入 task_id）、`task_id`
  （旧 v1 与旧式标签可复现，新 v2 payload/task_id 复算 0 mismatch）。**未解释差异 = 0，科学输入变化 = 0。**
- 旧结果只做内部一致性/历史参照（旧 manifest ok28/failed72、summary safe 27、journal 与 results.csv
  100 行一致），不得当作本次结果；旧/新物理输入分解与提交归因见 evidence 与 `s2-report.md`。
  合法行为改变（E1–E3 及 E3 之后提交）按实际提交解释，不要求修复前后结果逐位相同。

### 6.3 S4：并行等价与 resume（PASS）

诊断目录：`experiment_data/r1d_v12_tuning/diagnostics/q0-diag-w1`、
`.../q0-diag-w8`（真实 campaign 变体，P0 seed 范围 10000–10001，各 4 任务 = 前 2 case × 2 mode；
证据 `s4-diagnostic-materialize.json` sha256 `ee9763b0…`）。与正式 P0 的同 4 个 (mode, case) 相比
（W=1/W=8 各 4 任务、共 8 个诊断任务）：**物理/科学输入与 `task_payload_sha256` 全部相同（8/8）**；
差异仅为 `argv`（诊断输出路径）与 campaign 身份派生字段 `campaign_id`/`task_id`/`identity.campaign_id`
（诊断 campaign 身份），不影响任务科学内容与评分（逐任务差异清单见返修核验记录 `diag-identity-diff.json`）；
诊断不进 100 分母。

| 运行 | run_id | exit | 墙钟 | workers | 单 episode 峰值 RSS | 进程树峰值 RSS |
|---|---|---|---|---|---|---|
| W=1 诊断 | `20261126T123630Z-05bf5fbdbc1f` | 0 | 104.02 s | 1 | 737,263,616 B | 748,863,488 B |
| W=8 诊断 | `20261126T123816Z-bceea9d2a1bd` | 0 | 34.53 s | 8 | 745,639,936 B | 2,983,469,056 B |
| 正式 P0 | `20261126T123900Z-60c49eba1e6f` | 0 | 348.10 s | 8 | 749,436,928 B | 5,963,862,016 B |

等价性（`s4-parallel-equivalence.json` sha256 `1ba61c5e…`，`all_passed=true`，4/4 任务）：

- W=1 vs W=8：`X/U/ball_pos/ball_vel/tcp_speed/tau` 的 dtype/shape/元素/sha 全部一致（共 15 组数组，
  与根独立核验 `independent-s4-verification.json` 一致）；`q_limits`、`contact_events`、`recovery`、
  `run_metrics`、completion 的 metrics/status/failure_reason、`physics_snapshot` 一致；
  `evaluation.json` 除 `metrics.wall_time_s` 外逐字段相等。**`wall_time_s` 是预期排除项**：W=1/W=8/正式
  三次运行的墙钟必然不同（4 组具体数值见返修核验记录 `standards-remediation-checks.json` 与根独立核验
  `independent-s4-verification.json` 的 `evaluation_diff_paths`），比较脚本按 volatile 字段屏蔽后等于；
  这是墙钟量，不是科学数组/评分差异。
- W=8 诊断 vs 正式 P0 同 (mode, case)：4/4 `passed=true`，数组/事件/评分一致。
- 除上述墙钟字段外，唯一"不相等"项是 `input_validation.json` 的 **sha**（其内容含 attempt 身份/
  `argv` 输出路径；屏蔽身份后 JSON 相等，属预期，见 evidence 字段 `input_validation_sha_equal=false` 与
  `json_equal=true`），不影响评分/物理等价。根独立核验另确认：4 组 `evaluation.json` 的差异路径均只有
  `.metrics.wall_time_s`，其余字段全等；W=8 resume 前 176 个文件摘要不变、attempt 集合不变。

resume 完整性（`s4-resume-integrity.json` sha256 `6ed66417…`，`passed=true`；前快照
`s4-w8-before-resume.json` sha256 `029f8a0b…`）：

- 对已完成 4 任务的 W=8 目录再次 `--resume`：exit 0，wall 1.18 s，`peak_episode=0`（4 个全部 skipped）；
- `new_attempt_dirs=[]`、`missing_attempt_dirs=[]`、`changed_attempt_files=[]`、旧 run record 变化/缺失为空；
  新增 1 条 run record（`20261126T123854Z-67694ecf0355.json`，counts `{skipped:4}`），
  `results.csv` 仍 4 行且 task/attempt 不变；旧 attempt 摘要/原始证据字节前后哈希不变。
- 说明：`input_validation_sha_equal` 的差异与 JSON 相等已如实记录在 evidence 中，未用"降 worker"掩盖。

## 7. S5 独立复核与 freeze

### 7.1 独立复核（PASS）

复核者 `verifier-s5` 只读执行，未运行 episode/pytest、未写 campaign、未改 tracked 文件、无 git 写操作。
证据：`s5-evidence-review.json`（sha256 `82842545…`，21 项 checks 全 PASS，`unresolved=[]`）、
`s5-review-report.md`（`e68b1d2f…`，副本 `reports/s5-review-report.md`，同 sha）、
前后快照 `s5-pre-review-snapshot.json`/`s5-post-review-snapshot.json`。

- 100/100 attempt 通过 `verify_attempt_evidence` + `read_evaluation_evidence`；独立重评分与存储
  `evaluation.json` 逐键一致（0 mismatch）；`failed_attempts=0`。
- 必需文件 800/800（8 文件 × 100）；`completion.artifacts` 5 必需键 500/500 sha+size 一致
  （另 3 个 v2 产物键共 800/800 也一致）。
- canonical rows 100；`phase_completion_status` `phase_closed=true`、per-mode 各 50/50 closed；
  `P0_summary` 独立重算 diff=0（仅忽略 3 个易变字段）；results.csv/journal/manifest/catalog 集合一致；
  candidate 48+48、fixed input manifest 33 文件逐文件一致、100/100 `input_manifest_hash` 重算匹配。
- 失败分类：72 全为合法科学失败（torque 50 safety stop；position 22 no physical contact），
  numerical/infra/unknown 0；28 ok = 27 safe + 1 ok-not-safe（§5 已单列）。
- 复核前后 campaign 4569 文件：add/remove/sha/size/mtime 变化均 0；worktree HEAD/tree/clean 不变。
- 复核脚本适配（如实记录，未削弱检查）：原 `scripts/s5_verify.py` 有 2 处与新 runtime 不兼容
  （`_task_identity` 已迁至 `scripts/exp/tuning_evidence/identity.py`；独立重评分需显式
  `evaluation_contract_version`，缺省推断 v3 而本 campaign 的 v2 任务绑定 `legacy_v1`）。
  复核者建立 `scripts/s5_verify_2026-11-26.py`，由当前代码 `_task_contract_version(task)` 独立推导
  并与 completion 记录互校（100/100 一致）后全部通过；首轮 mismatch 属复核脚本适配缺陷，
  非 campaign 证据缺陷（首轮 `verify_attempt_evidence` 已 100/100 通过）。
  其 formal_log 文本启发式与本次 2 行正式日志格式不兼容，仅信息项、不参与 verdict；
  正式运行事实由 manifest/run record/results 交叉核对（run_id/workers=8/timeout=900/planned=100
  /ok28/failed72/unknown=0 全一致）。

### 7.2 freeze（真实接口，passed）

由集成者以真实 `build_fixed_input_manifest` / `build_candidate_manifest` / `write_freeze` /
`validate_freeze(verify_current=True)` 写出并立即校验：

| 项目 | 值 |
|---|---|
| 路径 | `<campaign>/reports/freeze.json`（本地 `experiment_data`，不随仓库分发） |
| freeze 文件 sha256 | `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3`（SP01 修订版） |
| `record_sha256`（canonical，排除自身） | `cbb485d957be8aad7bb9ccf09d45735c15cb07b34d5055c3490951bcc228e329` |
| 修订关系 | supersedes 原 freeze `bdb1945f…`（record `17abf840…`）；原字节保留在 `<repo>/.workflow/tuning-freeze-validation/history/freeze-pre-c2-sp01.json` 与返修目录 `codex-review-2/remediation/freeze-original.json`；变更仅 p0_complete 两处证据路径（改指向 P0 不可变快照）与派生 `created_utc`/`record_sha256` |
| status | `passed`（validate 返回同 freeze_sha256/record_sha256/code_identity_hash） |
| code / campaign | `b9b00bd…` / `r1d-t7-fb636f7d560c` |
| run_parameters | workers 8，timeout_s 900.0 |
| manifests | input `e8e6db30…`、candidate `e9605a45…`、P0 tasks `21886fb4…`、P0 summary `06efe2ff…` |

7 项检查（每项带真实证据路径+sha256；完整列表在 freeze.json 内）：

| check | 结果 | 证据（路径相对 evidence 根；sha256 见 freeze.json 与 §8 表） |
|---|---|---|
| regression | passed | `regression-final-summary.json` `57ba36ba…`、`regression-final-report.md` `cc2f5ed4…`、`regression-part1.log` `88c2e1eb…`、`regression-part2-exclusive.log` `acf52c6b…` |
| candidate_wiring | passed | `s1-candidate-wiring.json` `dda155aa…`、`s1-report.md` `0b1803df…` |
| physics_consistency | passed | `s1-physics-consistency.json` `22b8fcc3…`、`s1-report.md` |
| p0_complete | passed | `reports/P0_summary.json` `06efe2ff…`、`tasks/P0.jsonl` `21886fb4…`、`reports/p0_snapshot/catalog.P0.json` `5d5edea2…`（P0 不可变快照，逐字节复制自根 `catalog.json`）、`reports/p0_snapshot/results.P0.csv` `1ce0e3f4…`（P0 不可变快照，逐字节复制自根 `results.csv`） |
| evidence_integrity | passed | `s5-evidence-review.json` `82842545…`、`s5-review-report.md` `e68b1d2f…`、`P0_summary.json` |
| parallel_equivalence | passed | `s4-parallel-equivalence.json` `1ba61c5e…`、`s4-diagnostic-materialize.json` `ee9763b0…` |
| resume_integrity | passed | `s4-resume-integrity.json` `6ed66417…`、`s4-w8-before-resume.json` `029f8a0b…` |

freeze 后再次独立 `validate_freeze(verify_current=True)`（新进程）passed：
`s5-freeze-revalidate.json`（sha256 `9f139bf0…`）。freeze 只新增 3 个预期文件
（`reports/freeze.json`、`reports/input_manifest.json`、`reports/candidate_manifest.json`），
未删/未改任何既有证据（`s5-post-freeze-delta.json` sha256 `03e0430e…`，campaign 4569→4572，
removed/changed=0）。CLI exit 0 只作为运行成功信号，完整性由上述独立重算/复核证据承担。

**C2 修订（Q0-C2-SP01）**：原 freeze 的 `p0_complete` 直接引用正常后续阶段会改写的根
`catalog.json`/`results.csv`，P1 正常追加结果并重写 catalog 后 `validate_freeze` 会因证据摘要不符失败。
本次以原字节新增 P0 专属不可变快照 `reports/p0_snapshot/catalog.P0.json`（`5d5edea2…`）与
`reports/p0_snapshot/results.P0.csv`（`1ce0e3f4…`，均与源文件逐字节相同），仅把 `p0_complete` 两项
路径改指向快照；其余 code/campaign 身份、manifests/摘要、`run_parameters`、extras 与另外 6 项 check
全部不变。修订经真实 `write_freeze` 写入 `<campaign>/reports/freeze.c2-stage.json`（同 sha
`38734648…`/record `cbb485d9…`）并 `validate_freeze(verify_current=True)` 通过后，原子发布为
`reports/freeze.json`（`os.replace`）。修订前后根 `catalog.json`/`results.csv`/`tasks/P0.jsonl`/
`P0_summary.json`/raw 的字节与 mtime 均未改变（见 `remediation/freeze-publish.json` 的 minimal diff）。
隔离 scratch 中以真实 API 复核三种边界，全部按预期：①修订 freeze 通过；②模拟后续阶段正常追加结果并
重写根 catalog/manifest 后仍通过；③篡改被引用的 P0 快照被 `FreezeError` 拒绝。证据均在
`<repo>/.workflow/tuning-freeze-validation/codex-review-2/remediation/`（`freeze-publish.json`、
`freeze-scratch-verification.json`、`freeze-revision-stage.json`），不随仓库分发。

冻结证据的路径依赖（P1/Q1/Q2 使用前提）：修订 freeze 的 checks 引用 **17 个本地绝对路径**
（13 个在 `<repo>/.workflow/tuning-freeze-validation/new-execution-2026-11-26/evidence/`，
4 个在本次 campaign 内：`reports/P0_summary.json`、`tasks/P0.jsonl`、
`reports/p0_snapshot/catalog.P0.json`、`reports/p0_snapshot/results.P0.csv`）。
`validate_freeze(verify_current=True)` 会逐文件重算 sha256 并要求路径存在
（实现 `scripts/exp/tuning_gates/identity.py` 的 `_validate_checks`/`_resolve_evidence_path`）；
因此 **P1/Q1/Q2 及未来使用该 freeze 的门禁依赖上述过程目录与 P0 快照原地保留、内容不变**，
移动/改写任一文件会使校验失败。本次不重构可移植性；freeze 仅为 SP01 做上述最小修订
（未改动任何 100 条 raw / 任务身份 / 评分 / 候选 / 协议 / 固定输入 / P0 summary），
返修前 17/17 证据重算匹配（`hashes-before.json`）。

## 8. 复现（显式隔离；不触碰原 campaign、diagnostics、freeze 与冻结证据）

本节给出**与真实脚本一致**的隔离复现方式，并区分“从零完整复现”（会重跑 100 episode 与 946 pytest，
本任务未执行）与“本次追加修复实际执行的 scratch 演练”（不重跑 episode/pytest，见 §8.4）。
过程脚本是当时一次性运行脚本，**不是可原地执行的工具**：多数把输出/配置写死为绝对常量，只有部分脚本有 CLI；
必须复制到自建 `<SCRATCH>` 并按 §8.2 改常量。2026-11-27 追加修复的新增入口/辅助位于
`<WORKFLOW>/additional-repair-2026-11-27/scripts/`（本地过程资料，不随仓库分发），并复制进 `<SCRATCH>/scripts/`。

**RUNTIME 与导入路径约定（本批新增）**：`RUNTIME=<repo>/.worktrees/r1d-tuning-campaign`。所有直接入口
（`c2_freeze.py`、`verify_freeze_boundaries.py`、`s5_verify_2026-11-26.py` 等）必须
`cd $RUNTIME && export PYTHONPATH=$RUNTIME` 后运行——顶层 `scripts` 包从代码树导入；冻结命令的
`--repo` 必须是 `$RUNTIME`，**不能**传带 12 项用户未提交改动的主树 `<repo>`（`c2_freeze` 会检查
git clean 与 code identity，主树不干净必然失败）。`$SCRATCH/scripts/` 内适配副本的固定常量已指向 scratch，
但导入路径仍由 cwd/PYTHONPATH 决定，二者不能互相替代；演练中 `audit_runner.py` 注入的 sys.path
不作为直接命令可用的证据（本批已按无注入方式实测）。

**确定性 ID 与隔离原理**：campaign ID 由配置内容确定性生成（同一配置两次 `load_campaign` 都得到
`r1d-t7-fb636f7d560c`；`compute_campaign_id` 与 `campaign_root = 代码树 / paths.root / campaign_id`）。
**隔离只能靠把 `paths.root` 改成 `<SCRATCH>` 下绝对路径**；同一科学配置在 scratch 下仍是同一 ID，
但全部候选/任务/raw/结果/manifest/freeze 都写入 scratch。**不得**为得到不同 ID 去改候选、阈值或科学参数。

### 8.1 过程脚本的真实接口（逐脚本核实）

`<WORKFLOW>` = `<repo>/.workflow/tuning-freeze-validation`，`<NEW>` = `<WORKFLOW>/new-execution-2026-11-26`；
原脚本在 `<NEW>/scripts/` 保持原字节不变，演练只用复制到 `<SCRATCH>/scripts/` 的适配副本。

| 脚本 | 真实 CLI | 固定常量（原值摘要） | 输入 | 输出 |
|---|---|---|---|---|
| `q0_s0_base_check.py` | 无 | `REPO`、`WORKTREE=<repo>/.worktrees/r1d-tuning-campaign`、`WORKFLOW`、`EVIDENCE=<NEW>/evidence`、`CONFIG=Path('configs/experiments/r1d_v12_tuning.yaml')`（相对，cwd=WORKTREE） | runtime git/环境/资源 | `<NEW>/evidence/s0-base-check.json`、`s0-freeze-inputs.json` |
| `q0_s4_prepare.py` | 无 | `WORKTREE`、`WORKFLOW`、`EVIDENCE`、`CONFIG=WORKTREE/...yaml`、`DIAG_SEEDS=(10000,10001)`、`DIAG_BASE=WORKTREE/experiment_data/r1d_v12_tuning/diagnostics` | runtime 配置/代码 | 诊断配置 + `s4-diagnostic-materialize.json` |
| `q0_s4_compare.py` | `snapshot --root --out`；`compare --w1-root --w8-root --official-root --out`；`resume --root --before --exit-code --out` | `WORKTREE`、`WORKFLOW`、`EVIDENCE`（`--out` 给定时输出由参数决定） | 诊断/正式 attempts、tasks | 指定 `--out` JSON |
| `s1-probe-2026-11-26.py` | 无（读环境变量 `S1_RUNTIME_ROOT`、`S1_WORKFLOW_DIR`） | `ROOT`、`WF`、`TMP=WF/tmp`、`EVIDENCE=WF/evidence` | runtime 代码/配置、`EVIDENCE/s0-freeze-inputs.json` | `s1-candidate-wiring.json`、`s1-physics-consistency.json` |
| `run_s1_regression_logged.py`（本批新增） | `--runtime --summarizer --evidence --python [--legacy-base] [--only] [--summary-out]` | 无固定输出常量 | 汇总器声明的 31+1 文件清单、runtime | 两段 `regression-part{1,2}-*.log`/`.xml`；日志结尾真实 `PARTx_EXIT=<rc> WALL_S=<int>`；非零退出码原样返回 |
| `s1-regression-2026-11-26.py` | 无 | `WF`、`EVIDENCE=WF/evidence`、`REPORTS=WF/reports`、`OLD_DIR=<WORKFLOW>`（只读）、`LEGACY_BASE=<repo>/.worktrees/r1d-sim-integrity-history`（只读，HEAD `e8416ef`）、`PART1/2_JUNIT`、`PART1/2_LOG` | 两段 junit/日志（**只读日志**；从日志尾部解析 `PARTx_EXIT`/`WALL_S`，不读环境变量） | `s1-regression.json`、`regression-final-summary.json`、`regression-final-report.md`；**不执行 pytest** |
| `make_s1_report.py`（本批新增） | `--evidence-dir/--evidence [--out] [--refusal-out]` | 无固定输出常量 | `s1-candidate-wiring.json`、`s1-physics-consistency.json`、`regression-final-summary.json`、两段日志/JUnit | `s1-report.md`、`s1-report-source.json`；缺证据/未通过/退出码非 0 → 退出码 2 并写拒绝 JSON |
| `q0_s3_finalize.py` | `--campaign-root` | `WORKTREE`、`WORKFLOW`、`EVIDENCE`、`CONFIG`；`--campaign-root` 只比对根，不改这些常量 | campaign `catalog.json`/`tasks`/raw/runs | campaign `stats/`、`reports/P0_summary.json`；`EVIDENCE/s3-finalize.json` |
| `s2-compare-p0.py` | 无 | `REPO`、`WT`、`OLD_CAMPAIGN=r1d-t7-0f7f27ce3dd4`（旧源树只读）、`OUT=<NEW>/tmp/s2-raw-compare.json` | 新旧 P0 tasks | `OUT` |
| `s2-hash-results.py` | 无 | `REPO`、`WT`、`OLD_WT=<repo>/../Tennis_robot_mujoco_sim_worktrees/tuning-integration`、`OLD_CAMPAIGN`、`OUT=<NEW>/tmp/s2-physics-hash-and-old-results.json` | 旧 campaign 关键文件 | `OUT` |
| `s2-extras.py` | 无 | `REPO`、`WT`、`OLD_WT`、`OLD_CAMPAIGN`、`OUT=<NEW>/tmp/s2-extras.json` | 旧/新配置 | `OUT` |
| `s2-write-evidence.py` | 无 | `HERE=scripts/`、`NEW_EXEC=HERE.parent`、`REPO`、`WT`、`OLD_WT`、`OLD_CAMPAIGN`、`REPORTS=NEW_EXEC/reports`、`TMP`、`EVID` | 上一步 tmp 结果、runtime git | `EVID/s2-legacy-diff.json`、`s2-report.md` |
| `s5_snapshot.py` | `--out` | `WORKTREE`、`CAMPAIGN_ROOT=runtime/.../r1d-t7-fb636f7d560c`（`--out` 不改采样根） | campaign 文件树 | 指定 `--out` 快照 |
| `s5_verify_2026-11-26.py` | 无 | `WORKTREE`、`CAMPAIGN_ROOT`、`CONFIG_PATH=runtime/...yaml`、`OUT_DIR=<NEW>/tmp/s5`、`S3F_DIR=<NEW>/evidence`；另有一处**字面量** formal log 路径 | campaign 全量、`s3-finalize.json`、旧 campaign | `tmp/s5/{s5_verify_result,p0_summary_recomputed,fixed_input_manifest_recomputed,attempt_rows}.json` |
| `s5_extra_checks_2026-11-26.py` | 无 | `WORKTREE`、`CAMPAIGN_ROOT`、`NEW_ROOT`、`OUT_DIR=NEW_ROOT/tmp/s5` | campaign、gate API | `tmp/s5/extra_checks.json` |
| `s5_finalize_review_2026-11-26.py` | 无 | `NEW_ROOT`、`TMP`、`EVID`、`REPORTS`、`SCRIPTS`、`WORKTREE`、`CAMPAIGN_ROOT` | `tmp/s5/s5_verify_result.json`、`tmp/s5/extra_checks.json`、`EVID/s5-{pre,post}-review-snapshot.json` | `EVID/s5-evidence-review.json`、`s5-review-report.md`、`REPORTS/s5-review-report.md` |
| `run_with_rss.py` | `--config --phase --workers --log --summary [--resume] [--label] [--interval]` | `RUNTIME` | 配置、runner | runner 日志、采样 `--summary` |
| `c2_freeze.py`（本批沿用并文档化） | `--config --campaign-root --evidence --repo --workers` | 无固定输出常量（全部入参；`--repo` 必须是 `$RUNTIME`） | 配置、campaign、7 项门禁 evidence JSON（含 `s1-report.md`） | 不可变 P0 快照、`reports/{freeze,input_manifest,candidate_manifest}.json`、`c2-freeze-summary.json` |
| `verify_freeze_boundaries.py`（本批沿用） | `--config --campaign-root --evidence --repo --out`（**无 `--workers`**；多传即 argparse 拒绝） | 无 | 重建后的 freeze | A–E 边界 JSON |

**要点**：`q0_s3_finalize.py`/`q0_s5_freeze.py` 的 `EVIDENCE`/`CONFIG` 不会被 `--campaign-root` 覆盖；
`s5_snapshot.py` 的采样根、`s5_verify_2026-11-26.py` 的 `CONFIG_PATH`/`S3F_DIR`/字面量日志路径均为固定常量。
`q0_s5_freeze.py` 仍绑定**可变根** `catalog.json`/`results.csv`，已从复现链移除；复现冻结改用
`c2_freeze.py`：从 campaign 生成不可变 P0 快照（字节复制，sha 与权威快照一致）并以真实
`write_freeze`/`validate_freeze(verify_current=True)` 构建/校验。**权威 freeze 本身未被本轮修改**。
`c2_freeze.py` 与 `verify_freeze_boundaries.py` 是**两个不同入口**：前者接受 `--workers`，后者不接受；
命令不得按名字相似互抄参数（本批已按真实 argparse 实测）。

### 8.2 scratch 建立（自动化）

`<WORKFLOW>` = `<repo>/.workflow/tuning-freeze-validation`，`<NEW>` = `<WORKFLOW>/new-execution-2026-11-26`；
追加修复脚本在 `<WORKFLOW>/additional-repair-2026-11-27/scripts/`（本地过程资料，不随仓库分发）。

```bash
PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python
RUNTIME=<repo>/.worktrees/r1d-tuning-campaign
AR=<repo>/.workflow/tuning-freeze-validation/additional-repair-2026-11-27
SCRATCH=$AR/scratch/repro-ar1
$PY $AR/scripts/prepare_repro_scratch.py --scratch $SCRATCH --repo <repo> --runtime $RUNTIME
# 把本批新增入口/辅助复制进 scratch；报告命令统一用 $SCRATCH/scripts/
cp $AR/scripts/c2_freeze.py $AR/scripts/verify_freeze_boundaries.py \
   $AR/scripts/run_s1_regression_logged.py $AR/scripts/make_s1_report.py $SCRATCH/scripts/
```

`prepare_repro_scratch.py` 从 runtime 配置派生 `<SCRATCH>/repro-config.yaml`（**仅** `paths.root` 改为 scratch
绝对路径，其余逐字不变）、派生 4 个诊断配置（`q0-diag-w1|w8`、`phase_seed_ranges.P0=[10000,10001]`）、
把 `<NEW>/scripts/` 的 22 个脚本复制到 `<SCRATCH>/scripts/` 并对 14 个脚本做顶层常量替换（每个变量断言
恰好一次；`s5_verify` 的字面量日志路径也替换），写出 `<SCRATCH>/repro-scratch.json`（原/适配 sha256、
替换清单、未适配脚本及原因）。本批新增的 `run_s1_regression_logged.py`（按汇总器声明清单执行 31+1 两段
pytest、分别重定向 stdout/stderr、向日志尾部写真实 `PARTx_EXIT`/`WALL_S`、以真实退出码门控）与
`make_s1_report.py`（从 scratch 真实 probe/回归证据生成 `s1-report.md`，缺证据或未通过即退出码 2 拒绝）
不依赖固定常量，通过参数指定路径。手工方式等价：复制脚本后按 §8.1 改常量，`paths.root` 用绝对 scratch
路径，其余配置字段不得变。

### 8.3 从零完整复现链（会重跑 100 episode、946 pytest 与 S4 诊断；本任务**未执行**）

工作目录与导入路径（§8 开头约定）：`cd $RUNTIME && export PYTHONPATH=$RUNTIME`；环境同 §3.2。

**非 0 即止（失败码传播）**：下面整段是**同一个 Bash 进程**中的命令链，首行 `set -euo pipefail` 保证S1 helper、汇总器、`make_s1_report.py`、S3/Q0 运行等任一步返回非 0 时**立即终止**，后续 S3 与后续步骤不会执行；`$PY`/`$RUNTIME`/`$SCRATCH` 必须是同一 shell 中已定义变量（见 §8.2），未定义会直接中止。若只能逐条复制执行，必须每条后检查 `$?` 非 0 即停止（等价语义），不要跳过该检查继续后续步骤。命令依次为：

```bash
set -euo pipefail                       # 任一步非 0 立即终止；整段须在同一 Bash 进程中执行
: "${PY:?请先执行 §8.2 并在同一 shell 中设置 PY}"
: "${RUNTIME:?请先执行 §8.2 并在同一 shell 中设置 RUNTIME}"
: "${SCRATCH:?请先执行 §8.2 并在同一 shell 中设置 SCRATCH}"
cd $RUNTIME
git rev-parse HEAD HEAD^{tree}          # b9b00bd… / ac3808f…
git status --porcelain                  # 期望空
$PY setup.py build_ext --inplace        # C++ 必须在本树真实构建，不共享 .so
export PYTHONPATH=$RUNTIME

$PY $SCRATCH/scripts/q0_s0_base_check.py
S1_RUNTIME_ROOT=$RUNTIME S1_WORKFLOW_DIR=$SCRATCH $PY $SCRATCH/scripts/s1-probe-2026-11-26.py

# S1 回归：两段串行、各自独占；31+1 清单由汇总器声明（TEST_FILES 去掉等价性文件）在 helper 内解析；
# helper 真实执行 pytest，写两段日志并在日志尾部写真实 PARTx_EXIT/WALL_S；任一段非 0 即以该退出码失败。
$PY $SCRATCH/scripts/run_s1_regression_logged.py \
    --runtime $RUNTIME --summarizer $SCRATCH/scripts/s1-regression-2026-11-26.py \
    --evidence $SCRATCH/evidence --python $PY
$PY $SCRATCH/scripts/s1-regression-2026-11-26.py     # 只读日志/XML 汇总，不执行 pytest
$PY $SCRATCH/scripts/make_s1_report.py --evidence $SCRATCH/evidence

$PY $SCRATCH/scripts/q0_s3_materialize.py
$PY scripts/exp/run_r1d_tuning.py --config $SCRATCH/repro-config.yaml --phase P0 --workers 8 --dry-run
$PY $SCRATCH/scripts/run_with_rss.py --config $SCRATCH/repro-config.yaml --phase P0 --workers 8 \
    --resume --summary $SCRATCH/evidence/s3-run.json --log $SCRATCH/logs/s3-formal.log
$PY $SCRATCH/scripts/q0_s3_finalize.py --campaign-root $SCRATCH/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c

$PY $SCRATCH/scripts/q0_s4_prepare.py
DIAG=$SCRATCH/experiment_data/r1d_v12_tuning/diagnostics
$PY $SCRATCH/scripts/run_with_rss.py --config $DIAG/q0-diag-w1/config.yaml --phase P0 --workers 1 \
    --summary $SCRATCH/evidence/s4-w1-run.json --log $SCRATCH/logs/s4-w1.log
$PY $SCRATCH/scripts/run_with_rss.py --config $DIAG/q0-diag-w8/config.yaml --phase P0 --workers 8 \
    --summary $SCRATCH/evidence/s4-w8-run.json --log $SCRATCH/logs/s4-w8.log
$PY $SCRATCH/scripts/q0_s4_compare.py snapshot --root $DIAG/q0-diag-w8 \
    --out $SCRATCH/evidence/s4-w8-before-resume.json
$PY $SCRATCH/scripts/run_with_rss.py --config $DIAG/q0-diag-w8/config.yaml --phase P0 --workers 8 \
    --resume --summary $SCRATCH/evidence/s4-w8-resume-run.json --log $SCRATCH/logs/s4-w8-resume.log
$PY $SCRATCH/scripts/q0_s4_compare.py resume --root $DIAG/q0-diag-w8 \
    --before $SCRATCH/evidence/s4-w8-before-resume.json --exit-code 0 \
    --out $SCRATCH/evidence/s4-resume-integrity.json
$PY $SCRATCH/scripts/q0_s4_compare.py compare --w1-root $DIAG/q0-diag-w1 --w8-root $DIAG/q0-diag-w8 \
    --official-root $SCRATCH/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c \
    --out $SCRATCH/evidence/s4-parallel-equivalence.json

$PY $SCRATCH/scripts/s2-compare-p0.py
$PY $SCRATCH/scripts/s2-hash-results.py
$PY $SCRATCH/scripts/s2-extras.py
$PY $SCRATCH/scripts/s2-write-evidence.py

$PY $SCRATCH/scripts/s5_snapshot.py --out $SCRATCH/evidence/s5-pre-review-snapshot.json
$PY $SCRATCH/scripts/s5_verify_2026-11-26.py
$PY $SCRATCH/scripts/s5_extra_checks_2026-11-26.py
$PY $SCRATCH/scripts/s5_snapshot.py --out $SCRATCH/evidence/s5-post-review-snapshot.json
$PY $SCRATCH/scripts/s5_finalize_review_2026-11-26.py

$PY $SCRATCH/scripts/c2_freeze.py --config $SCRATCH/repro-config.yaml \
    --campaign-root $SCRATCH/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c \
    --evidence $SCRATCH/evidence --repo $RUNTIME --workers 8
$PY $SCRATCH/scripts/verify_freeze_boundaries.py \
    --campaign-root $SCRATCH/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c \
    --config $SCRATCH/repro-config.yaml --evidence $SCRATCH/evidence --repo $RUNTIME \
    --out $SCRATCH/evidence/c2-freeze-boundaries.json
```

helper 内部的 31 文件 part1 精确参数为（逐字；part2 为
`tests/test_episode_assessment_equivalence.py` 单文件；两段都用 `-m pytest -p no:cacheprovider -q`，
`--junitxml=$SCRATCH/evidence/regression-part{1,2}-junit.xml`，cwd=`$RUNTIME`，
`EPISODE_ASSESSMENT_LEGACY_BASE=<repo>/.worktrees/r1d-sim-integrity-history`）：

```text
tests/test_episode_runner.py tests/test_v12_episode_termination.py tests/test_episode_decomposition.py
tests/test_mpc_controller.py tests/test_follow_through.py tests/test_r1d_tuning_evaluation.py
tests/test_create_runner.py tests/test_real_runner.py tests/test_v12_runtime_restore.py
tests/test_v12_runtime_overrides.py tests/test_r1d_tuning_schema.py tests/test_r1d_tuning_scheduler.py
tests/test_r1d_tuning_results.py tests/test_r1d_tuning_evaluation_boundaries.py
tests/test_r1d_tuning_worker_numerical.py tests/test_mujoco_model_state.py tests/test_r1d_tuning_physics.py
tests/test_r1d_v12_damping.py tests/test_v12_robot_adapter.py tests/test_profile_sim_bounce.py
tests/test_bound_robot_env.py tests/test_episode_assessment_records.py tests/test_episode_assessment_evidence.py
tests/test_episode_assessment_scoring.py tests/test_episode_assessment_compat.py
tests/test_r1d_tuning_task_identity.py tests/test_r1d_tuning_evidence.py tests/test_r1d_tuning_gates.py
tests/test_r1d_tuning_evidence_pipeline.py tests/test_sim_components.py
tests/test_episode_assessment_baseline_contract.py
```

（31 文件清单的机器可读来源：`<NEW>/evidence/s1-regression.json` 的
`file_sets.part1_declared`/`part2_declared`、`regression-final-summary.json` 的 `test_files`，
以及 `s1-regression-2026-11-26.py` 的 `TEST_FILES`/`PART2_EXCLUSIVE`；本批 helper 在运行时 AST 读取该
声明；本批不再使用任何文件数量占位符。）

S4 结果写入 `<SCRATCH>/evidence/`，与 S5 freezer 消费目录一致；S5 链固定顺序为
`pre 快照 → verify → extra → post 快照 → finalize`（`s5_finalize_review` 以 verify/extra 结果与前后快照生成
`s5-evidence-review.json`/`s5-review-report.md`，是 S5 freezer 的真正输入）。`s1-regression-2026-11-26.py`
只是 junit/日志汇总器，不执行 pytest；`c2_freeze.py` 生成不可变 P0 快照再调真实 `write_freeze`/
`validate_freeze(verify_current=True)`。

### 8.4 本次追加修复实际执行的 scratch 演练（未重跑 episode/pytest）

#### 8.4.1 受控 pytest 替身：命令/日志/退出码门控（命令边界测试，**不是 pytest 通过**）

用一个受控替身模块（`<AR>/pytest_standin/pytest.py`）冒充 `python -m pytest`，只记录 argv/cwd、打印到
stdout/stderr、按环境变量返回退出码并写最小 JUnit；用于验证本批 helper 的参数精确性、日志重定向、
真实退出码传播与拒绝继续，不产生任何科学测试证据：

```bash
cd $RUNTIME
STANDIN_RECORD=$AR/logs/standin-pytest-part1-record.json STANDIN_EXIT=0 STANDIN_SLEEP=1 \
PYTHONPATH=$AR/pytest_standin:$RUNTIME $PY $SCRATCH/scripts/run_s1_regression_logged.py \
    --runtime $RUNTIME --summarizer $SCRATCH/scripts/s1-regression-2026-11-26.py \
    --evidence $SCRATCH/evidence --python $PY --only part1
# 拒绝场景：STANDIN_EXIT=7（part1）/9（part2），日志尾部应出现 PART1_EXIT=7 WALL_S=1 / PART2_EXIT=9 WALL_S=1
```

实测（`<AR>/evidence/pytest-boundary-checks.json`，sha256
`4707472e7fde77daac2a6bde57196ca905cf400edfe4dcfa90a194e0b05ae2b0`，16/16 检查 true）：
part1 实收 31 个文件、part2 实收 1 个；junitxml 路径逐字正确；stdout+stderr 均写入对应日志；
成功场景日志尾部为 `PARTx_EXIT=0 WALL_S=1`；拒绝场景 helper 退出码为真实 7/9（不是固定 1），
日志尾部为 `PART1_EXIT=7`/`PART2_EXIT=9`；把这些替身日志/XML 交给仅改 `WF` 常量的汇总器副本，
其 verdict=FAIL 且 `parts.part1.exit_code=7`、`parts.part2.exit_code=9`（退出码来自**日志解析**，
不读环境变量），驱动据此拒绝继续。

#### 8.4.2 本轮 scratch 演练（20 步全部真实执行，未重跑 episode/pytest）

```bash
cd $RUNTIME && PYTHONPATH=$RUNTIME $PY $AR/scripts/driver_additional_repair.py
```

证据 `<AR>/rehearsal-verification.json`，sha256
`11a1dff2c3eba99ca90858af4cc23e65cda543fe6c393f07d6db27cbdab76345`；`checks` 全 true（item1–4、
chain_all_steps_zero、freeze_and_boundaries、invariants），20 步全部 exit 0：

| 步骤（按实际执行顺序） | 秒 | 步骤 | 秒 |
|---|---|---|---|
| prepare-scratch | 0.06 | s2b-hash-results | 0.17 |
| s1-s0-base-check | 5.18 | s2c-extras | 2.27 |
| s1a-probe | 9.39 | s2d-write-evidence | 0.27 |
| s1b-regression-summarizer | 0.03 | s5a-snapshot-pre | 1.02 |
| s1c-make-s1-report | 0.03 | s5b-verify | 4.08 |
| s3-finalize | 0.82 | s5c-extra | 0.57 |
| s4a-prepare | 10.79 | s5d-snapshot-post | 1.07 |
| s4b-snapshot | 0.16 | s5e-finalize-review | 0.07 |
| s4c-compare | 0.27 | s5f-c2-freeze | 3.53 |
| s2a-compare-p0 | 4.43 | s5g-freeze-boundaries | 4.83 |

关键实测：

- **参数/导入/代码根（第 2、3 项）**：`<AR>/evidence/param-import-checks.json`，sha256
  `1837398c476e39533903ef612cedfec41968960faaa8c078077cb71192c84595`，4/4 true——
  `c2_freeze.py --help` 在无 `PYTHONPATH` 时退出非 0 且 `ModuleNotFoundError: No module named 'scripts'`；
  有 `PYTHONPATH=$RUNTIME` 时 exit 0；`verify_freeze_boundaries.py --help` exit 0；给后者传 `--workers 8`
  被 argparse 拒绝（exit 2，`unrecognized arguments: --workers 8`）。两条冻结命令实际用
  `--repo $RUNTIME` 运行成功。
- **S1 报告生成（第 4 项）**：`$SCRATCH/evidence/s1-report.md`（sha256
  `14089676b5f4a776d000955e4422dd1c32f64df1a76d031ffeb5ebedc0f5e90d`）由 `make_s1_report.py` 从
  scratch 真实 probe（`s1-candidate-wiring.json`/`s1-physics-consistency.json`，本次重跑）+
  scratch 重新解析的回归汇总（日志/JUnit 为原证据只读副本，见下）生成；`s1-report-source.json`
  （sha256 `42f817f4e80642aa6ca15b80b75ac4b83a883af9622b7a477807dc6f9dbd2ccc`）记录逐条来源。
  拒绝场景：缺文件、wiring verdict=FAIL 均 exit 2 且写 `s1-report-refusal.json`；`c2_freeze` 因该证据
  存在才能通过（缺 `s1-report.md` 时其自身拒绝）。
- **scratch 重建 freeze**：sha256 `750d7eda3571513c6fee3dd900d3db2d232cedf232f5509347aa48db4ba7f81e`，
  record `8c14a2e2dbb8f5e4af8ecd6d5850ad4429e28d7e85d1676e33934a13ef047215`，7 checks 全 passed，
  `code_commit=b9b00bd…`，`run_parameters={workers:8,timeout_s:900.0}`；边界 A–E 全通过
  （`<AR>/scratch/repro-ar1/evidence/c2-freeze-boundaries.json`，sha256
  `3ca58128959982c592db5a91a1b18ca14ce804010a9b837df73b89b29859c404`）。
  **权威 freeze 未被修改**：仍为 `38734648…` / record `cbb485d9…`。
- **输入 staging**：`<AR>/staged-inputs.json`（sha256
  `fa1cc0517389a679aca831afa6a5db3212ce0784d4191faf331022da6ccff937`）记录 5165 个字节副本
  （正式 campaign 4574 文件去掉将被重建的 freeze/manifests/p0_snapshot；两份诊断 episode；两份 JUnit、
  两份回归日志、S4 resume 证据对、`logs/s3-formal.log`——后三组明确标注为“既有机器证据的只读副本”、
  非本次重跑）。
- **S0 残留锁**：S0 适配副本 `gate_expected_ok.no_lock=false`（正式 campaign 与两个诊断目录各有
  历史 `coordinator.lock`，§9.12），因此演练不把该 gate 当作通过条件；改为对三个锁文件各自
  `flock(LOCK_EX|LOCK_NB)` 实测可获取 → 无活动协调器；锁未删除、未启动 P1。
- **不变量（前后全量 sha256 对比）**：正式 campaign（4574 文件 / 1,485,442,917 B）不变；权威 freeze
  不变；原 evidence/logs 目录不变；runtime `b9b00bd…`/`ac3808f…` clean detached；报告 HEAD 不变；
  主树 12 项用户改动不变（`user-protection-preflight.json` all_passed=true）。

**历史区分**：Codex 第 3 轮时的 19 步演练（`codex-review-3/remediation/repro-chain-verification.json`，
sha256 `794a36af…`，含 `audit_runner` 注入 sys.path）属于**历史证据**，本批不把它当作新从零实验；
本批 20 步演练为 `additional-repair-2026-11-27/` 下的新证据，且直接命令不再依赖 sys.path 注入。

**明确未执行**：100 个正式 P0 episode、946 个 pytest（仅替身做命令边界测试；汇总数字来自原日志/XML
只读副本并在 scratch 重新解析）、S4 诊断 episode、`runner --resume`（task identity 绑定输出路径）、
P1、GLM。其输入是原运行证据的只读字节副本，**不是**新运行证据；本演练证明脚本入口/参数/导入/
读写隔离与冻结边界，不产生新的科学结论。

### 8.5 冻结证据的路径依赖（P1/Q1/Q2 使用前提，未变化）

freeze checks 引用 17 个本地绝对路径（13 个在 `<WORKFLOW>/new-execution-2026-11-26/evidence/`，4 个在
campaign 内：`reports/P0_summary.json`、`tasks/P0.jsonl`、`reports/p0_snapshot/catalog.P0.json`、
`reports/p0_snapshot/results.P0.csv`）；`validate_freeze(verify_current=True)` 逐文件重算 sha256 且要求路径存在
（`scripts/exp/tuning_gates/identity.py` 的 `_validate_checks`/`_resolve_evidence_path`）。P1/Q1/Q2 及未来使用
**必须原地保留该过程目录与 campaign、内容不变**；本轮不重构可移植性、不重 freeze、不修改已哈希证据。

### 8.6 注意

- 归档脚本不是原地工具；原始执行的固定路径命令只记录在历史日志中，不能原样重跑（会命中原 campaign/evidence）。
- 旧证据（旧 campaign、旧源树 `<repo>/../Tennis_robot_mujoco_sim_worktrees/tuning-integration` HEAD `c96a87d`、
  旧 workflow 记录）只读，仅作输入/差异对照。
- `s1-report.md` 是本次 scratch 演练生成的文件（不是把原正式报告复制过来）；其回归数字来自原
  junit/日志的只读字节副本在 scratch 中重新解析，已明确标注“未重跑 pytest”。缺证据/未通过时
  `make_s1_report.py` 退出码 2 拒绝生成（本批已实测两种拒绝场景）。
- `s5_verify_2026-11-26.py` 是本次适配版本（§7.1），不是仓库内脚本；`EPISODE_ASSESSMENT_LEGACY_BASE`
  必须指向只读历史基线（HEAD `e8416ef`），未设置时 fail 而不是 skip。
- `run_with_rss.py` 是过程采样器；最终运行事实以 scheduler 的 run record 与 `results.csv` 为准。
- 直接入口必须 `cd $RUNTIME && export PYTHONPATH=$RUNTIME`，且 `--repo $RUNTIME`；`--repo <repo>`（主树）
  会因 12 项用户改动导致 git clean/code identity 检查失败——这是本批第 2 项修复的核心。
- `c2_freeze.py` 与 `verify_freeze_boundaries.py` 参数不同：前者有 `--workers`，后者没有；传错会被
  argparse 拒绝（本批已实测）。

## 9. 限制与未覆盖

1. **未验证平台/真机**：未在原生 Windows/native 运行；未接真机、Unitree SDK 或硬件；
   未做实时性验证（仿真耗时为离线量级）。
2. **单次正式运行**：正式 P0 只跑一次；本报告不宣称跨运行可重复性，确定性/并发正确性由合同测试、
   S4 的 W=1/W=8 等价性、resume 哈希不变与单次内部一致性复核共同支撑。
3. **S2 只做静态/输入对照**：E1–E3 及后续提交的行为差异只按提交/合同解释，未逐条行为重放；
   完整 P0 行为等价以 S3 实测覆盖（本次 100/100 合法终态，但未做旧/新逐 episode 数值对齐，
   因 E2d 等契约/字段口径已变化，逐位相同不是要求）。
4. **P0 不是盲测**：P0 只用 baseline 候选、nominal 条件、固定 50 case；诊断复用同一 campaign 结构，
   S4 不是独立新盲测集；不能据此估计泛化或调参收益。
5. **raw 证据不分发**：campaign（4572 文件、约 1.49 GB 量级）、freeze、过程脚本/日志在本地
   `.workflow/` 与 gitignored `experiment_data/`；报告给出身份/哈希/命令以便审计，不把绝对路径
   冒充为随仓库分发的证据。
6. **复核脚本适配**：S5 复核所需 `s5_verify` 因实现迁移/合同版本推断做了适配（§7.1），
   已在 evidence 与复核报告中如实记录；freeze 的 `checks` 记录的是最终通过结果与其证据摘要。
7. **freeze 的输入 manifest 在 P0 运行时并未预先持久化**：S5 在复核时按当前代码重算并与磁盘逐文件
   核对（33 文件），freeze 时再由 `build_fixed_input_manifest` 写出 `reports/input_manifest.json`；
   该 manifest hash 用于后续 Q1/Q2 一致性核验，不是"运行前已冻结文件"。
8. **旧结果不作当前证据**：旧执行 28/72/27 与本次数值相同与确定性预期一致，但**未逐 episode 对齐、
   不作证据**；旧 campaign 只读、未修改（S2 记录 9 个关键文件 sha 不变）。
9. **async 记录用词勘误（S0 evidence，不修改原件）**：S0 evidence 字段 "不构造 AsyncReplanner" 不准确——
   该对象由 `MPCController.__init__` 构造，`async_mode=false` 时 `MPCController.start` 不启动；产物证据
   独立支撑正文：100/100 `resolved_config.mpc_config.async_mode=false`、`first_plan_flight=false`、无
   "AsyncReplanner 已启动"；100 条 "已停止" 是 `AsyncReplanner.stop` 的幂等日志。
   S0 原证据文件不改（freeze 引用其 sha256），勘误仅在本报告与返修核验记录中说明。
10. **线程运行环境未逐进程持久化**：4 个线程环境变量=1 由 S0 环境记录声明并由驱动进程继承，但
    run record/completion/evidence 未逐 worker 记录线程环境；W=1/W=8 逐位一致是对并发协议与确定性合同的
    实测支持，不能单独当作线程环境的证据。
11. **C++ 运行期加载未逐 worker 持久化**：C++ 扩展只在本工作树构建、`.so` sha256 记录在案；运行产物没有
    逐 worker 记录实际加载的 C++ 路径清单，本报告不宣称运行期确实走 C++ 路径；行为等价性由项目既有测试
    与 S4 等价性合同覆盖。
12. **残留 coordinator.lock 仅锁文件、无活动协调器**：正式 campaign 与两个诊断目录各留一个
    `coordinator.lock`（campaign pid 41、hostname lasm-workstation、acquired 2026-11-26T12:38:59Z；
    诊断 pid 31/33）。按现有实现 `scripts/exp/run_r1d_tuning.py` 的 `CoordinatorLock`：退出时释放 flock、
    保留文件供审计；本次以独立 flock 实测三个文件均可获取锁 → 无活动协调器（宿主无 pid 41，符合容器
    PID 命名空间解释）。`scripts/exp/tuning_gates/start.py` 不读取该文件，P1 门禁不依赖它；未删除锁、
    未为验证启动 P1。

13. **复现链演练范围（历史）**：Codex 第 3 轮时实际执行了隔离演练（19 步，S0/S1 汇总/S3 finalize/S4 compare/S2/S5/冻结重建/边界），但**未重跑** 100 个正式 episode、946 个 pytest、诊断 episode 与 `runner --resume`——这些步骤的输入为原运行证据只读字节副本。该演练使用 `audit_runner.py` 注入 sys.path，不能直接证明独立命令可用；其证据保留为历史（`codex-review-3/remediation/repro-chain-verification.json`），本批追加修复已被 §8.4 的 20 步演练取代。

14. **本批追加修复（2026-11-27）的复现验证边界**：四项修复只针对复现命令/输入生成（Codex round-3 定向核验的 SP01/ST01 残留），**未改科学代码/参数/阈值/评分/候选/输入/raw/summary/freeze**。验证范围：①受控 pytest 替身做命令边界测试（精确 31+1 参数、stdout/stderr 落盘、真实退出码与 `PARTx_EXIT`/`WALL_S` 日志标记、拒绝继续），明确**不是 pytest 通过**；②直接入口在 `cwd=$RUNTIME`、`PYTHONPATH=$RUNTIME`、`--repo $RUNTIME` 下实测 `c2_freeze`/`verify_freeze_boundaries` 的参数与导入；③`make_s1_report.py` 从 scratch 证据生成并实测缺证据/失败拒绝；④20 步 scratch 演练全部 exit 0、前后不变量全 true。仍未重跑 100 episode、946 pytest、S4 诊断 episode 与 `runner --resume`；这些步骤的输入是既有证据的只读字节副本，不构成新运行证据。证据目录 `<repo>/.workflow/tuning-freeze-validation/additional-repair-2026-11-27/`。


## 10. 过程记录与关键文件

- 过程记录目录（仓库内已被 gitignore 的 `.workflow/`，不随仓库分发）：`<repo>/.workflow/tuning-freeze-validation/new-execution-2026-11-26/`
  - `reports/`：S1/S2/S5 切片报告与复核报告
  - `scripts/`：S0–S5 过程脚本（S0 基线、物化、finalize、S4 对照、freeze、S5 复核、RSS 采样等）
  - `logs/`：各步骤日志（含 s3-formal.log、s1/s2/s4/s5 日志）
  - `evidence/`：机器可读证据（S0–S5 摘要与逐项检查）
  - `tmp/`：探针中间产物与复核重算中间数据
- 第三轮（Codex round 3）返修记录（同前，只改报告/过程文档）：`<repo>/.workflow/tuning-freeze-validation/codex-review-3/remediation/`（`dispositions.md`、`repro-reproduction.md`、`verification.md`、`remediation-report.md`、`repro-chain-verification.json`、`c2-freeze-boundaries.json`、`prepare_repro_scratch.py`、`audit_runner.py`、`run_repro_chain.py`、`c2_freeze.py`、`verify_freeze_boundaries.py`；scratch 演练目录 `scratch/repro/` 本地保留）
- 返修核验记录（本次只改报告/过程文档，不改变任何科学结果、冻结证据或候选/阈值）：
  `<repo>/.workflow/tuning-freeze-validation/glm-review/`（`dispositions.md`；`remediation-evidence/`：
  返修前哈希快照、失败机制细分、诊断身份差异、主树状态证据）
- 追加修复记录（2026-11-27，Codex 第 3 轮定向核验后的 4 项有限修复；只改报告/过程文档与复现输入生成）：
  `<repo>/.workflow/tuning-freeze-validation/additional-repair-2026-11-27/`
  （`scripts/`：prepare/helper/替身/驱动/报告生成/冻结入口；`evidence/`：param-import-checks、
  pytest-boundary-checks 等；`logs/`：20 步与替身日志；`scratch/repro-ar1/`：本次全新 scratch；
  `rehearsal-verification.json`；处置/复现/验证/返修报告）。
- 验证/证据摘要（本批）：
  - `additional-repair-2026-11-27/rehearsal-verification.json` sha256 `11a1dff2…`（20 步全 0、checks 全 true）
  - `additional-repair-2026-11-27/evidence/param-import-checks.json` sha256 `1837398c…`（4/4 true）
  - `additional-repair-2026-11-27/evidence/pytest-boundary-checks.json` sha256 `4707472e…`（16/16 true，替身/边界）
  - `additional-repair-2026-11-27/staged-inputs.json` sha256 `fa1cc051…`（5165 只读字节副本）
  - scratch `s1-report.md` sha256 `14089676…`；scratch 重建 freeze `750d7eda…` / record `8c14a2e2…`；
    scratch 边界 `3ca58128…`（权威 freeze 仍 `38734648…` / `cbb485d9…`，未改）

- 正式运行数据（不随仓库分发）：`<repo>/.worktrees/r1d-tuning-campaign/experiment_data/r1d_v12_tuning/r1d-t7-fb636f7d560c/`
  （`tasks/`、`raw/`、`results.csv`、`journal.jsonl`、`catalog.json`、`manifest.json`、
  `reports/P0_summary.json`、`reports/freeze.json`、`reports/input_manifest.json`、
  `reports/candidate_manifest.json`、`reports/p0_snapshot/catalog.P0.json`、
  `reports/p0_snapshot/results.P0.csv`、`stats/`）
- 第二轮（Codex round 2）返修记录：`<repo>/.workflow/tuning-freeze-validation/codex-review-2/remediation/`
  （逐项处置、freeze 修订前后字节副本 `freeze-original.json`、`freeze-revision-stage.json`、
  `freeze-scratch-verification.json`、`freeze-publish.json`、隔离复现路径核验 `repro-isolation.json`、
  standards 核验 `standards-remediation-checks.json`）；旧 freeze 永久副本另见
  `<repo>/.workflow/tuning-freeze-validation/history/freeze-pre-c2-sp01.json`（sha256 `bdb1945f…`）。
- 关键证据 sha256（本次执行，均为本地文件）：

| 文件 | sha256 |
|---|---|
| `evidence/s0-base-check.json` | `26aea8c1711740f1cec173c0f935b2addacbbd43ec95f13e38a24b56fea0c337` |
| `evidence/s0-freeze-inputs.json` | `8d99355c1f6607273d47d0f1418142f82da2ecfafb9273a6a2186d0beea0847a` |
| `evidence/s1-candidate-wiring.json` | `dda155aac72f750df6f32cebee92344755bdaf934c3469c3fde88e0c6a01b1f1` |
| `evidence/s1-physics-consistency.json` | `22b8fcc308a554d3658440a485b64c028defccef9de702b6cb56c3c6ab28109e` |
| `evidence/regression-final-summary.json` | `57ba36ba875f05f723b72f1487730b220da9393b5f4499277d6115c7cfe1148f` |
| `evidence/s2-legacy-diff.json` | `99a5fe964f8f3b85fd754353109a218fbfd17833ea4d6eac45ec48dea0568395` |
| `evidence/s3-materialize.json` | `865ebeb16b21e26fb4fe451814d6a02d327b18829c3dc66ebe6e887aa320cc88` |
| `evidence/s3-finalize.json` | `54f7549925d028dea4c07d04e5656ea6c5c6218f926bbb227f8a191a4192f37a` |
| `evidence/s4-diagnostic-materialize.json` | `ee9763b08f2e168c5bb7ef9d88dabeb97e5568d640c2a4663e6e53975ce45bb6` |
| `evidence/s4-parallel-equivalence.json` | `1ba61c5e83b6381277360a076a70df5f4fd76904b689d0b6e34d914b08aa9479` |
| `evidence/s4-resume-integrity.json` | `6ed664170a8f04227aff21008b4c0ba67b4534fb41a9a7eaca9ebabdb3433608` |
| `evidence/s5-evidence-review.json` | `82842545477599296c345c338d85f93b0db2d2fa61b9c9c64a98c892fc77e4b9` |
| `evidence/s5-review-report.md` | `e68b1d2f12c27ec99a36606a237511ee5b95e8b8dc904354661ce2c0049c911e` |
| `experiment_data/…/reports/freeze.json`（SP01 修订版） | `38734648f2dd74d5df0c0a5a89fa177a2fa82e7d884272f4391012fc736acdf3` |
| `experiment_data/…/reports/p0_snapshot/catalog.P0.json` | `5d5edea26467bc5aeecabe0c524f225c12fba8b45d87e62e6d36313be9bda0bc` |
| `experiment_data/…/reports/p0_snapshot/results.P0.csv` | `1ce0e3f4ad2c402f78e86306ffb11e15adb1388b77262d6869c7b8283ba6cdd0` |
| 历史原件 `history/freeze-pre-c2-sp01.json`（旧 freeze，仅保留） | `bdb1945f8f645a1f196ae2a9a89cc5c5125e68fb23a111f451e0df2610a099b4` |
| `experiment_data/…/reports/P0_summary.json` | `06efe2ff6d2687b9cc509698f3c90dd9151e568c15a820a23bb7739ea2b4ab62` |
| `experiment_data/…/tasks/P0.jsonl` | `21886fb494a9e9c84ae229284b35da640e376ee2fba8b2597c84bf2e609253fa` |
| `experiment_data/…/results.csv` | `1ce0e3f4ad2c402f78e86306ffb11e15adb1388b77262d6869c7b8283ba6cdd0` |
| `codex-review-3/remediation/repro-chain-verification.json` | `794a36afe727e1564e52d376854b7abf04c19bf7abef9348f3637f481a79d260` |
| `codex-review-3/remediation/c2-freeze-boundaries.json` | `31658279c64040b73200e583ba6256bd0277bcadc040f459b27cee260922c9cf` |

（完整的 evidence/log 哈希清单见过程记录目录；freeze.json 内含 7 项检查的逐文件路径与 sha256。）
