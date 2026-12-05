# R1D JT/延迟对照 pilot 报告（2026-12-05 执行）

> **数据边界（先读）**：本报告引用的 8 个 pilot run 全部由 **f6dd4da 之前的旧 v1 工具链**
> 产生（未提交工作树、工具身份不可证明），**不是当前工具（v5）的真实运行证据**。
> 旧 v1 pilot 的科学结论为 **0/8 `safe_complete_success`**；按当前合同，其身份
> **无法证明**（`identity_verified=legacy_unprovable`、`identity_consistent=null`）。
> **当前工具没有完成任何新的真实科学验证**：合同测试/探针只证明工具行为，不能借本报告
> 宣称工具已验收；本报告不构成新的科学结论。

- 日期：2026-12-05（pilot 执行 `2026-12-05T03:34:04Z`–`03:40:08Z`）
- 任务：`r1d-jt-delay-comparison-v1` / B2 报告批次（E3）；pilot 本体与工具为 B1 交付
- 计划：`.workflow/r1d-jt-delay-comparison-v1/plan.md` revision 3，sha256
  `02b88d0529d7a2573f93c3b28604457ffe60425cd6fa676c7b43be73dcb23d7b`（用户已授权执行）
- 固定基点：`2ff34b4a1194ea1fc707ddf59062da2cba398c8d`（tree `b43b76e3…`，与已验收收口
  `6c3fbcb` 生产内容一致）
- 交付分支/工作树：`exp/r1d-jt-delay-comparison-v1` @
  `.worktrees/r1d-jt-delay-comparison-v1`；B1 工具临时提交 `5a5dccd`（未推送、未合 main）
- 受测科学代码：`run.json#repo_commit = 2ff34b4a…`（pilot 在 B1 未提交工作树执行，
  3 个新脚本在 `2ff34b4a` 中不存在；工具身份仅由 `tool_version=r1d_timing_comparison_v1`、
  manifest/expansion sha256 冻结，见 §2）
- 冻结清单：`configs/experiments/r1d_timing_comparison.yaml`，sha256
  `f561f865e99bdc0d66d09f62f9dfa6dadb7175c240f2e30223c1fdb154234595`
- 展开身份：`expansion_sha256 = 13ea2ec7a41044e1f15f8aa51c9f35e8e8e48b81098e757d75ac0129634b964b`；
  协议 `protocol_sha256 = 1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a`
- 环境：Linux x86_64 / Python 3.11（conda `mujoco_tennis`）/ 离线 MuJoCo / **Python FD**
  （`effective=python-fd`，`finite_difference=true`）；任务树内已构建 C++ 扩展（回归环境，
  不改变 R1D 后端）
- 状态：**候选报告（B2 基线）**；工具/合同为 v5（当前规则与历史范围见
  [设计文档](../design/r1d_timing_comparison.md)）；**未验收、未合 main、未推送**；
  未做 Windows/真机/DDS/实时验证。原始 attempt、stdout/stderr、`.workflow` 证据
  **不随仓库分发**
- 数据与证据：工作树 `results/r1d_timing_comparison_v1/`（git-ignored，本地生成）+
  `.workflow/r1d-jt-delay-comparison-v1/evidence/`（任务记录，不入库）；逐条证据见 §13


## 0. 结论摘要

> 本节全部数字来自旧 v1 pilot 的 8 个 run；当前 v5 工具没有重跑。

- **数据身份与边界**：8/8 case 各 1 个 primary attempt（`attempt-0000`），全部 `completed`、
  `exit_code=0`；0 timeout / 0 error / 0 interrupted / 0 missing；无删行、无重试替换；
  总墙钟约 **364.0 s**（8 case 合计 completion wall 362.50 s），每 case 900 s 软预算余量
  ≥ 827 s，`deadline_exceeded` 全 false。按当前合同原工具身份不可证明：
  `identity_verified=legacy_unprovable`、`identity_consistent=null`、overall success 与
  `jt_effect_observable` 为 unknown、`pair_identity_match=legacy_unprovable`；只能作为
  “历史运行证据不足”引用，不得升级为已验收。
- **首计划接纳与两策略耗尽**：8/8 首计划接纳；4 个 jt 臂计划耗尽后沿用 `buffer_fallback`
  回退段（57 / 137 / 166 / 136 步），4 个 stop 臂进入 `policy_stop` 锁存段
  （300 / 380 / 440 / 380 步）并以 `plan_exhausted` 终止；4 对均形成**可观测策略分歧**
  （同 onset step）。**两策略均耗尽，不能写成“仅 JT 耗尽”**。`all_jt` 与 `exhausted_jt`
  在此数值相等，只因 `control_source=="jt"` 计数为 0；两种口径仍分列，不能把 `T.jt`
  改称“耗尽步数”。
- **物理接触**：仅 `torque-burst-jt` 为 `qualified`（active，contact step 253，拍面速度
  0.4477 m/s，接触后 246 步）；其余 7 个 `not_qualified`（3 个 miss、4 个 passive
  face_speed_too_low）；`unknown` 为 0。**不能据此计算命中率或宣布策略胜负**。
- **完整安全**：8/8 `safety_pass=true`，禁止接触 0、紧急停止 0、safety_stop 0、
  `incomplete_reasons=[]`；但原评价 `evaluation.safe_complete_success=0/8`，`settle.ok`
  torque 4/4 为 false（全程 max qdot/tcp 超限）、position 4/4 为 true（20 步窗口口径）。
  **安全通过 ≠ 任务成功**；`overall_case_success=0/8` 只是完整性筛选列。
- **资源截断**：本批未触发任何软/硬超时；最大 completion wall 72.74 s（900 s 的 8.1%）。
  未验证“严格 900 s 杀净”，不能据此宣称时限保护已验收。
- **全矩阵建议（未运行）**：pilot 证明工具链可用、配对可追溯、分歧可观察，但 4 对样本
  且任务成功率为 0，**不足以支持“JT 更优”的胜负假说**，也不足以支持直接扩大 208+6；
  扩大矩阵需要新的科学决策（见 §10）。本任务未运行、未改后继状态。
- **工具合同状态**：合同测试与探针（命令见 §3/§12）只证明合同行为成立，不构成科学结论；
  当前 v5 工具尚未在真实回合运行，**未验收**（见 §11.4）。

## 1. 目的、范围与不可声称

本 pilot 回答三个工程问题（见[设计文档](../design/r1d_timing_comparison.md)）：

1. 现有时序设施能否完成**公平、可追溯、可恢复**的 JT/停止配对比较；
2. 4 对样本中是否真实出现“首计划接纳 → 缓冲耗尽 → JT 回退 vs 停止锁存”的策略分歧；
3. 观察窗内的物理接触、完整安全、资源截断与未完成项如何分布，是否足以支撑（或反对）
   扩大完整矩阵。

**不可声称**：不以 4 对样本下总体赢家/命中率/统计显著性结论；不宣称真机、实时、跨平台
能力；不把 `not_qualified` 一律写成“未接触”；不把 `safety_pass` 写成任务成功；不把
`completed` 写成评价成功；不把“新增实验功能”写成代码净减或技术债减少。用户方向偏好 JT
只是研究优先级，**不是预设赢家**。

范围：R1D 右臂、离线仿真、seed 42、W=`prepare_wait_s`=0、两模式（torque/position）×
两策略（jt/stop）× 两延迟（burst/overrun）；不改任何默认策略、权重、周期、求解预算、
物理或安全阈值；`src/` 默认值未改；`timing=None` 旧路径未触碰。

## 2. 实验设计与冻结身份

### 2.1 pilot 矩阵（固定顺序，8 case / 4 pair）

| pair | 模式 | 延迟 | jt case | stop case | 延迟序列 Di |
|---|---|---|---|---|---|
| torque-burst | torque | burst | `torque-burst-jt` | `torque-burst-stop` | `[0.05, 0.05, 0.4]` s |
| torque-overrun | torque | overrun | `torque-overrun-jt` | `torque-overrun-stop` | `[2.7]` s |
| position-burst | position | burst | `position-burst-jt` | `position-burst-stop` | `[0.05, 0.05, 0.4]` s |
| position-overrun | position | overrun | `position-overrun-jt` | `position-overrun-stop` | `[2.7]` s |

固定条件：seed 42、`replicate_id=R0`、`phase/subset=pilot`、W=0、D0=`2R`=0.2 s、
`dt=0.005`、`replan_interval=20`（R=0.1 s）、`total_horizon=270`（H=1.35 s）、观察窗
`total_steps=500`（2.5 s 仿真）、协议 `configs/experiments/r1d_v12_tuning.yaml:evaluation_protocol`
原值（`timeout_s=900`，`contact_min_face_speed_m_s=0.3` 等 13 字段）。

### 2.2 两种模式的实际 resolved 配置（`config_summary`）

| 字段 | torque | position |
|---|---|---|
| `actuator_mode` / `candidate_mode` | torque | position |
| `dt` / `replan_interval` | 0.005 / 20 | 0.005 / 20 |
| `total_horizon` / `fixed_horizon` | 270 / 260 | 270 / 260 |
| `far_threshold` | 300 | 50 |
| `racket_speed` / `target_speed` | 3.0 / 3.0 | 1.5 / 1.5 |
| `normal_weight` | 0 | 0 |
| `no_follow_through` / `follow_through_steps` | true / 0 | false / 60 |
| `kp` / `kd` | null / null | `[400,400,250,120,60,40,40]` / `[12,12,8,5,2.5,1.5,1.5]` |
| `robot_id` | unitree_r1d | unitree_r1d |
| `solver_backend`（resolved） | auto | auto |

来源：`results/r1d_timing_comparison_v1/expansion.json` 各 case `config_summary`；配置解析
复用 `src.sim.configuration.resolve_v12_config`，未修改配置原值。

### 2.3 后端三层与输入身份

- 三层后端事实（全部 8 case 一致，逐 attempt 核验）：
  resolved `solver_backend="auto"`（配置层）→ R1D 适配器请求 `requested="python"`（
  `V12RobotBundle.backend`）→ 实际执行 `effective="python-fd"` 且
  `finite_difference=true`（payload `backend`）。**不得把 `auto` 当作实际执行后端。**
- `scientific_condition` 输入四角色（每 case 相同，来自 `expansion.json`）：

| 角色 | 路径（仓库相对） | sha256 |
|---|---|---|
| robot_profile | `configs/robots/r1d_right.yaml` | `b72796f0cac0f0e3339538486f1eafb84b35bbbf23bda22c21e38e29b1626c42` |
| runtime | `configs/robots/r1d_v12_runtime_right.yaml` | `e15fc79cdc84b32493e0559a0f2f69acb279953db3d1431071d5ebaf02718f89` |
| racket | `configs/rackets/blade100_v9_reference.yaml` | `ca90186dbf7579bd640e4d8407e114ba563f9d135887593c8ab05665ce7a4554` |
| task | `configs/r1d_v12.yaml` | `b33a5d868680bc389f484ff58509febb57c0b2ca903d08cf47c1471f36fa1e26` |

- 运行时 payload 另有 `model`/`assets`/`scene_snapshot`/`effective_physics` 哈希；逐 attempt
  `payload.input_sha256` 四角色与 case `input_files` 全部一致（`input_sha256_match` 无失败）。
- case 身份（**v1 工具体，历史记录**）：`identity_sha256 =
  sha256(canonical_json(scientific_condition))`；条件内路径仓库相对、无绝对前缀/时间戳/
  attempt 路径；B1 的 v1 提取器自检 8 个 case 在展开与运行时重算一致。**按当前合同回溯，
  这不再构成“身份已验证”**：原 pilot 工具未提交、线程环境无记录，只读重提给出
  `identity_verified=legacy_unprovable`、`identity_consistent=null`，pair 的
  `pair_identity_match=legacy_unprovable`；只能在“历史运行证据不足”口径下引用。
- 当前合同（condition/case/expansion/completion schema `*_v2`；后续真实运行适用）：身份由单一 `scientific_condition` 派生 case/pair，含
  tool_code 字节闭包、science_code git 树/闭包/dirty 标记、完整 resolved_config
  （`ball_physics` 非空）与四类输入字节 sha；原 pilot 的 v1 condition 不含这些字段，
  故不可回溯证明，也不得把当前合同字段回填到原 identity。
- 工具版本与清单哈希见报告头；`tool_identity` 与受测科学代码分开记录，避免把工具提交
  `5a5dccd` 误写成受测科学代码 commit（pilot 运行时该提交尚未存在）。

### 2.4 运行 provenance（如实记录）

`run.json#repo_commit=2ff34b4a…`；B1 工具临时提交 `5a5dccd`（分析 HEAD，未推送、未合
main）。经 `git cat-file` 核验，3 个新脚本/清单在 `2ff34b4a` 中不存在，确认 pilot 是
**在未提交工作树上、以父提交为 HEAD 运行**；`run.json` 记录的是当时 HEAD。**v1 工具身份
只由 `tool_version`、manifest/expansion/协议 sha256 冻结，没有 tool_code 字节闭包**；
按当前合同无法证明当时工具字节与所述版本一致，故只读重提给出
`identity_verified=legacy_unprovable`。原父进程线程环境亦无记录（旧工具强制线程=1），
只能记 unknown。以上均属“历史运行证据不足”：不篡改原 `run.json`/identity、不补造
运行时 hash，也不把当前合同字段回填到原记录。

## 3. 工具正确性证据

### 3.1 合同与静态检查（当前口径）

- 合同测试 `tests/test_r1d_timing_comparison.py`；运行
  `python -m pytest tests/test_r1d_timing_comparison.py -q`，具体数量以命令输出为准。
  覆盖 8case/4pair 展开、身份闭包与执行门禁、剩余预算折算、失败/缺失入分母、重试不替换
  首次失败、JT 归因、unknown 字段、plan-only 不加载 MuJoCo、父线程环境继承、软超时保留
  payload、pairs 三态；并以“真实 `coordinator.run_cases`→真实 `episode_process` 子进程→
  fake worker→提取器”贯通（不跑真实回合）。**测试通过只证明合同行为成立，不构成科学
  结论，也不宣称当前合同已有真实数据**；B1 时期的“19 passed”只对应 v1 工具体，已被取代。
- `ruff check` 与 `python -m py_compile` 通过；任务树内 `python setup.py build_ext --inplace`
  成功（回归环境前置，不改变 R1D 后端；本报告未重跑）。
- `--plan-only`：输出 `{"ok": true, "status": "plan_only", "case_count": 8, "pair_count": 4}`，
  只写 `expansion.json`，不写 `run.json`/`cases/`；测试断言未 import MuJoCo、未运行模型。
  plan-only 的 `resolved_config["ball_physics"]` 为完整非空映射；机制见
  [设计文档 §工具结构与交付边界](../design/r1d_timing_comparison.md#工具结构与交付边界)。


### 3.2 B1 旧提取器自检（历史记录，v1）

> v1 提取器的自洽结果只说明当时工具内部一致，**按当前合同不能证明工具/科学身份**；旧
> `analysis/` 目录保留未覆盖，只读重提见 §3.3。

`python -m scripts.extract.extract_r1d_timing_comparison --root results/r1d_timing_comparison_v1
--output-dir results/r1d_timing_comparison_v1/analysis`（B1 执行，exit 0）：

| 检查 | 结果 |
|---|---|
| expected/observed/complete attempt | 8 / 8 / 8（每 case 仅 1 个 primary `attempt-0000`） |
| executed/expected case、pair | 8/8 case、4/4 pair（`pairs_with_incomplete_side=[]`） |
| `identity_consistent` / `backend_consistent` | true / true |
| `invalid_attempt_count` / timeout / error / interrupted / missing_completion | 0 / 0 / 0 / 0 / 0 |
| `unexecuted_case_ids` / `missing_case_ids` / `failed_case_ids` / `anomalies` | 均 `[]` / `[]` / `[]` / `[]` |
| `unknown_contact_outcome_count` | 0 |
| `missing_fields` 非空行（attempts/cases/pairs） | 均 `[]` |
| CSV 形状（v1 历史） | attempts 53 列×8 行、cases 17 列×8 行、pairs 4 行 |
| CSV 与独立 JSON 归一化一致性 | 8/8 一致（bool 1/0、float 十进制 repr、stop 臂 `jt_attribution=none` 仅表示层差异） |
| `overall_case_success` | 0/8（完整性筛选列，不替代原评分） |

- 主分析固定 `attempt-0`（当前口径；v1 当时写作“首次完成 attempt”）：8 个 case 均只有
  `attempt-0000`，无重试、无 best-of、无替换；失败/缺失/截断均留分母（本批无此类行）。
- 提取器只读 payload/completion/process/case 产物，未重新计算评分/安全；列名与 JSON 路径
  映射逐项核对见 `.workflow/.../evidence/B2/facts.json`（本报告 §4–§8 的数字均引自该证据）。

### 3.3 只读重提结果（历史，独立目录）

`python -m scripts.extract.extract_r1d_timing_comparison --root results/r1d_timing_comparison_v1
--output-dir results/r1d_timing_comparison_v1/analysis_r1fix`（只读提取，exit 0）。
旧 `analysis/` 未覆盖、原 8 回合未重跑；314 个原始文件 sha256 复验一致（§13）。

| 项 | 重提结果 | 说明 |
|---|---|---|
| 提取输出 | attempts 136 列×8、cases 20 列×8、pairs 36 列×4 | 旧 `analysis/` 为 v1 53/17/4 |
| `root_legacy` / `tool_version` | `true` / `r1d_timing_comparison_v2` | expansion/run 仍是 v1 schema；`tool_version` 为当时历史值 |
| `invalid_attempt_count` | 0 | 无摘要/身份/结构无效行 |
| `identity_verified`（case） | `legacy_unprovable`×8 | 原 pilot 工具未提交、无 code 闭包 |
| `identity_consistent` | `null`（非 true/false） | v1 legacy 不推断 |
| `overall_attempt_success` / `overall_case_success` | unknown / unknown | legacy 不可证明，不当 0 或 1 |
| `pair_complete` / `pair_structure_match` | 4/4 / 1 | 结构对齐成立 |
| `pair_identity_match` | `legacy_unprovable` | legacy 不可证明 |
| `pair_analysis_eligible` / `jt_effect_observable` | unknown / unknown | 依赖未证明身份 |
| `resource_complete` / `identity_unknown_attempt_ids` | unknown（8 行）/ 8 | 父进程资源记录缺失 |

结论：当前合同可只读重提旧数据并区分“可观察事实”与“不可证明身份”，但**不能把 legacy
attempt 升级为已验收**；本 pilot 的量化结果仍按 §4–§8 的原始观测引用。


## 4. 物理接触结果

| case | `contact_outcome` | hit_type | contact step | face speed (m/s) | post steps | 原评价 `failure_reason` |
|---|---|---|---|---|---|---|
| torque-burst-jt | **qualified** | active | 253 | 0.4477 | 246 | `settle_failed` |
| torque-burst-stop | not_qualified | miss | — | — | 0 | `no_qualified_contact:no_physical_contact` |
| torque-overrun-jt | not_qualified | miss | — | — | 0 | `no_qualified_contact:no_physical_contact` |
| torque-overrun-stop | not_qualified | miss | — | — | 0 | `no_qualified_contact:no_physical_contact` |
| position-burst-jt | not_qualified | passive | 256 | 0.0599 | 243 | `no_qualified_contact:face_speed_too_low` |
| position-burst-stop | not_qualified | passive | 256 | 0.0083 | 243 | `no_qualified_contact:face_speed_too_low` |
| position-overrun-jt | not_qualified | passive | 256 | 0.0321 | 243 | `no_qualified_contact:face_speed_too_low` |
| position-overrun-stop | not_qualified | passive | 257 | 0.0232 | 242 | `no_qualified_contact:face_speed_too_low` |

- 8 case 全部 `served=true`（发球/观察链路真实发生），`contact_outcome` 无 unknown。
- **`not_qualified` ≠ 未接触**：4 个 position 臂 `payload.hit.physical_hit=true`、
  `hit_type=passive`（拍面接触但速度远低于 0.3 m/s 阈值）；3 个 torque 臂为
  `physical_hit=false`（miss，规划距离 0.32–0.44 m）。
- 唯一 qualified 的 `torque-burst-jt` 仍在完整评价中 `settle_failed`（见 §5），不能把
  接触成功写成任务成功或命中率。
- 接触结果与策略臂的对应只是**描述性计数**（jt 臂 1 qualified、stop 臂 0 qualified），
  4 对样本不构成总体胜负或统计结论。

## 5. 完整安全结果

| case | `safety_pass` | 禁止接触步 | 紧急停止 | safety_stop | `settle.ok` | max qdot (rad/s) | max tcp (m/s) | min joint margin (rad) |
|---|---|---|---|---|---|---|---|---|
| torque-burst-jt | true | 0 | 0 | 0 | false | 3.933 | 1.395 | 0.07480 |
| torque-burst-stop | true | 0 | 0 | 0 | false | 3.933 | 1.395 | 0.02050 |
| torque-overrun-jt | true | 0 | 0 | 0 | false | 3.692 | 1.391 | 0.07480 |
| torque-overrun-stop | true | 0 | 0 | 0 | false | 3.691 | 1.391 | 0.00051 |
| position-burst-jt | true | 0 | 0 | 0 | true | 1.975 | 0.747 | 0.05872 |
| position-burst-stop | true | 0 | 0 | 0 | true | 0.520 | 0.299 | 0.07134 |
| position-overrun-jt | true | 0 | 0 | 0 | true | 1.957 | 0.746 | 0.05981 |
| position-overrun-stop | true | 0 | 0 | 0 | true | 0.084 | 0.079 | 0.07467 |

- 安全证据（`evaluation.safety_evidence`）：8/8 `applicability=applicable`、
  `sampling_complete=true`、`executed_physical_steps=500`、`observed_forbidden_contact_steps=0`、
  `emergency_stop_count=0`、`safety_stop_count=0`、`incomplete_reasons=[]`、
  `observation_error=null`；`evaluation.safety` 无 unsafe_stop / numerical_failure /
  recovery_failed / forbidden_contact。
- 原评价 `safe_complete_success=0/8`：torque 4 case 因 `settle.ok=false`（末段 20 步窗口内
  qdot/tcp 超限），position 4 case 因 `face_speed_too_low`（接触不 qualified）而整体不成功。
- **两套规则不可互换**：`safety_pass`（全程安全证据）与 `settle.ok`（末段窗口停稳）以及
  `overall_case_success`（完整性+原评分筛选）是三个独立事实；本批 `safety_pass` 全 true
  但任务成功 0/8。
- 口径提示：`metrics.max_qdot/max_tcp` 是全程最大值，`settle` 用 `window_steps=20` 的窗口
  判定；例如 `position-burst-stop` 全程 max tcp 0.2987 > `tcp_limit_m_s=0.1` 但窗口内
  `tcp_ok=true`（同理 position jt 臂全程 max qdot≈1.96 > 0.5）。报告同时保留两者，不合并。
- `torque-overrun-stop` 最小关节裕度仅 0.00051 rad（约 0.029°），虽未触发禁止接触/安全
  停止，仍作为余量风险如实列出，不视为安全结论之外的保证。

## 6. 资源截断与耗时

| case | completion wall (s) | process wall (s) | `timing_report.wall_time_s` (s) | 首计划准备 (s) | 软预算 (s) | `deadline_exceeded` |
|---|---|---|---|---|---|---|
| torque-burst-jt | 72.13 | 72.31 | 71.58 | 10.399 | 899.815 | false |
| torque-burst-stop | 72.74 | 72.91 | 72.21 | 10.657 | 899.834 | false |
| torque-overrun-jt | 57.93 | 58.12 | 57.60 | 10.352 | 899.830 | false |
| torque-overrun-stop | 54.46 | 54.65 | 54.14 | 10.689 | 899.834 | false |
| position-burst-jt | 25.88 | 26.07 | 22.83 | 4.938 | 899.815 | false |
| position-burst-stop | 26.22 | 26.44 | 25.92 | 4.816 | 899.816 | false |
| position-overrun-jt | 26.70 | 26.87 | 23.54 | 5.026 | 899.833 | false |
| position-overrun-stop | 26.44 | 26.61 | 26.14 | 5.187 | 899.832 | false |

- pilot 墙钟 `started_utc=03:34:04Z` → `finished_utc=03:40:08Z`，约 **364.0 s**；
  8 case completion wall 合计 362.50 s，process wall 合计 363.98 s。
- `deadline.soft_budget_s` 为 899.815–899.834 s（从 900 s 预算中扣除预检/准备开销后折算），
  余量 ≥ 827 s；`deadline_exceeded` 全 false，无 timeout/interrupted，进程全部
  `state=finished`、`exit_code=0`、`error=null`、无 `cleanup_error`。
- 最大 completion wall 72.74 s，仅 900 s 预算的 **8.1%**；本批**未接近**预算，不能据此
  宣称 900 s 时限保护已验收，也不能宣称“严格 900 s 杀净”。
- 墙钟口径分列：`episode/process wall` 是完整回合端到端（含前置准备/启动/清理）；
  `timing_report.wall_time_s` 与 `main_phase_wall_s` 是主段计时（含 planning），**不是**
  完整回合耗时；`payload.phase_timings` 只有 `total_s`/`mpc_s`，无 serve/prep 拆分；
  首计划准备时间在 `timing_report.release.preparation_wall_s`。
- 离线仿真耗时，**不得称实时**。

## 7. 首计划接纳、缓冲耗尽与 all_jt/exhausted_jt

### 7.1 首计划接纳（8/8）

全部 8 case：`served=true`、`release.outcome="applied"`、`release.runtime_s=0.2`、
`release.physical_step=40`；首个请求（request 0，`is_first_plan=true`）
decision/apply_decision/status 均为 `applied`、`plan_id=1`；首个 `accepted_plan` 控制
在 physical_step=40、plan_id=1。首计划准备墙钟：torque 10.35–10.69 s、position
4.82–5.19 s。判定口径：`served` + `release.outcome=applied` + 首请求 applied 且 plan_id
非空 + 首个 accepted_plan 控制 plan_id 一致；只 release applied 但未实际服务的路径不算。

### 7.2 请求账与控制来源

| case | 请求数 | 已接纳计划 | 显式拒绝 | 忽略(ignored) | 控制来源分布（startup_hold/accepted_plan/buffer_fallback/policy_stop/follow_through/recovery_hold/hold） |
|---|---|---|---|---|---|
| torque-burst-jt | 7 | 6 | 0 | 1 | 40/160/57/230/0/0/13 |
| torque-burst-stop | 7 | 6 | 0 | 1 | 40/160/0/300/0/0/0 |
| torque-overrun-jt | 2 | 1 | 0 | 1 | 40/80/137/230/0/0/13 |
| torque-overrun-stop | 2 | 1 | 0 | 1 | 40/80/0/380/0/0/0 |
| position-burst-jt | 7 | 5 | 2（`timed_expired_prefix`） | 2 | 40/50/166/0/61/183/0 |
| position-burst-stop | 3 | 2 | 0 | 1 | 40/20/0/440/0/0/0 |
| position-overrun-jt | 2 | 1 | 0 | 1 | 40/80/136/0/61/183/0 |
| position-overrun-stop | 2 | 1 | 0 | 1 | 40/80/0/380/0/0/0 |

- `request_facts.rejected_total` 只统计显式拒绝（`timed_expired_prefix` 2 次，均在
  position-burst-jt）；`ignored` 列表共 9 次（其中 2 次即上述被显式拒绝的请求，7 次为
  `run_ended_before_visible`），**两个计数存在交集**，不能相加也不能互相替代。首请求
  `identity_sha256=null`（现有实现如此），但 decision/plan_id 链完整，首计划接纳判定不使用
  该哈希。
- `control_source=="jt"` 在全部 case 计数为 0：timed 路径的实际 JT 回退来源为
  `buffer_fallback`；`startup_hold` 40 步为初始等待（两臂同），不是耗尽。

### 7.3 all_jt 与 exhausted_jt（两口径分列）

| case | all_jt steps / longest / 秒 | exhausted_jt steps / 段数 / 最长段 / 秒 | 首/末 buffer_fallback step | 归因 |
|---|---|---|---|---|
| torque-burst-jt | 57 / 57 / 0.285 | 57 / 1 / 57 / 0.285 | 200 / 256 | attributed（plan_id=1） |
| torque-burst-stop | 0 / 0 / 0 | 0 / 0 / 0 | — | none |
| torque-overrun-jt | 137 / 137 / 0.685 | 137 / 1 / 137 / 0.685 | 120 / 256 | attributed（plan_id=1） |
| torque-overrun-stop | 0 / 0 / 0 | 0 / 0 / 0 | — | none |
| position-burst-jt | 166 / 90 / 0.830 | 166 / 4 / 90 / 0.830 | 60 / 255 | attributed（plan_id=1） |
| position-burst-stop | 0 / 0 / 0 | 0 / 0 / 0 | — | none |
| position-overrun-jt | 136 / 136 / 0.680 | 136 / 1 / 136 / 0.680 | 120 / 255 | attributed（plan_id=1） |
| position-overrun-stop | 0 / 0 / 0 | 0 / 0 / 0 | — | none |

- **all_jt** = 原样 `timing_report.jt`（`jt`+`buffer_fallback` 来源累计/最长连续段）；
  **exhausted_jt** = `controls` 中 `control_source=="buffer_fallback"` 且 `plan_id` 属于
  已接纳 plan 集合的执行段（秒=步×dt，段按 physical_step 相邻）。本 pilot 两者数值相等，
  因为不存在 `control_source=="jt"` 的控制；**相等不等于概念等价**，不得把 `T.jt`
  改称“耗尽步数”。不可归因计数为 0；stop 臂 `jt_attribution=none`，不比 0 判“耗尽”。

### 7.4 配对可观测分歧（4/4）

| pair | jt 臂 onset / bf / 停止 | stop 臂 onset / policy_stop / 停止 | 同 onset | 可观测分歧 |
|---|---|---|---|---|
| torque-burst | step 200 / 57 / `main_cutoff` | step 200 / 300 / `plan_exhausted` | true | true |
| torque-overrun | step 120 / 137 / `main_cutoff` | step 120 / 380 / `plan_exhausted` | true | true |
| position-burst | step 60 / 166 / `mpc_done` | step 60 / 440 / `plan_exhausted` | true | true |
| position-overrun | step 120 / 136 / `mpc_done` | step 120 / 380 / `plan_exhausted` | true | true |

- 4 对两侧均“首计划接纳 + completed”，分歧从同一物理步开始；这证明 pilot **能够**制造
  并观测到策略执行分歧（工具与设计有效性），但**不构成“JT 更优”证据**（任务成功 0/8、
  仅 4 对、单 seed）。
- W=0/D0=2R 只制造初始等待（0.2 s/40 步），不保证产生耗尽或区分策略；本批实际耗尽由
  延迟序列触发（onset step 200/120/60/120），非 D0 本身。

## 8. 停止/完成语义（四类事实分开）

| case | planning_terminal.reason | execution_stop_reason | observation_complete | mpc_done | `settle.ok` | timed_stop.reason | follow_through |
|---|---|---|---|---|---|---|---|
| torque-burst-jt | `main_cutoff` | null | true | false | false | `main_cutoff` | 配置 0，未触发 |
| torque-burst-stop | `plan_exhausted` | null | true | false | false | `plan_exhausted` | 配置 0，未触发 |
| torque-overrun-jt | `main_cutoff` | null | true | false | false | `main_cutoff` | 配置 0，未触发 |
| torque-overrun-stop | `plan_exhausted` | null | true | false | false | `plan_exhausted` | 配置 0，未触发 |
| position-burst-jt | `mpc_done` | null | true | true | true | `mpc_done` | 配置 60，触发 61 控制（step 256） |
| position-burst-stop | `plan_exhausted` | null | true | false | true | `plan_exhausted` | 配置 60，未触发 |
| position-overrun-jt | `mpc_done` | null | true | true | true | `mpc_done` | 配置 60，触发 61 控制（step 256） |
| position-overrun-stop | `plan_exhausted` | null | true | false | true | `plan_exhausted` | 配置 60，未触发 |

- **规划停止**（`planning_terminal.reason`）来自恢复前 `planning_stop_reason`，
  `source="pre_recovery_stop_reason"`，是派生字段而非独立终态事件；position jt 臂
  `mpc_done` 后仍有 `recovery_hold` 183 步与 `follow_through` 61 控制（两个 position jt 臂）。
- **执行停止**（`stop.execution_stop_reason`）8/8 为 null：本批停止均来自规划路径，
  不是执行层安全/越界锁存；`stop.reason` 与 `timed_stop.reason` 同值但不替代彼此。
- **观察完成**（`stop.observation_complete`）8/8 true：500 物理步观察预算走完，**不证明**
  命中/停稳/任务成功；`sampling_complete` 同样 8/8 true。
- **停稳**（`evaluation.settle.ok`）：torque 4/4 false、position 4/4 true（末段 20 步
  窗口口径，见 §5）；`follow_through` 只有 position 臂配置 60 步：两个 position jt 臂均
  触发（61 控制，trigger step 256），两个 position stop 臂因 `plan_exhausted` 在触发前
  停止（reason=`not_triggered_before_stop:plan_exhausted`）；torque 臂配置 0。
- `recovery`：仅 position jt 臂触发（183 步，0 violation，未失败，属于恢复保持段），
  其余未触发；未出现恢复失败或安全停止。

## 9. 复用与新增责任（不复制控制/评分/进程/存储）

| 复用（事实来源） | 用途 | 未复制/未新增 |
|---|---|---|
| `src.sim.configuration.resolve_v12_config` + `scripts.exp.r1d_tuning_candidates.resolve_mode_config` 的选项映射 | 两模式纯配置解析（Namespace + explicit_options） | 未新增第二套配置解析 |
| `src.sim.episode.evaluation_protocol.parse_protocol_strict` / `EvaluationProtocol` | 协议解析、严格校验、sha256 | 未新增评分器；不在工具内重算评价 |
| `src.ilqt.plan_timing.TimingExperimentSpec` | W/D0/Di/policy 合同与校验 | 未新增控制状态机/调度框架 |
| `src.sim.v12_episode.run_v12_episode(config, evaluation_protocol=…, timing=…)` | 唯一回合入口（控制/评分/安全全部既有实现） | 未新增控制器或第二入口 |
| `src.sim.artifacts.snapshot.write_episode_artifacts_with_projection` | 既有 v2 产物落盘（payload/NPZ/snapshot） | 未新增产物格式/存储框架 |
| `scripts.exp.episode_process.run_episode_subprocess` / `ProcessRegistry` | 子进程树、超时、取消、清理、`process.json` | 未实现信号/进程树清理；**当前实现不再调用 `episode_environment`**（线程环境原样继承父进程并记录） |
| `scripts/exp/r1d_timing_contract.py`（共享纯函数模块） | 三脚本共享的纯身份派生与校验（tool/science 闭包、canonical JSON、schema 常量） | 不是新框架、不加载仿真、不写文件 |
| `src/sim/sim_config.py` 最小惰性导入修正（5 行） | plan-only/纯配置解析不再因导入模块加载 MuJoCo | 仅把 `load_robot_model` 导入移入 `validate_simulation_inputs`，不改任何默认值 |
| `scripts.exp.r1d_tuning_schema.atomic_write_json` 等原子写 | attempt 内 JSON/completion 原子写 | 未新增原子写实现 |
| `scripts.extract.paired_analysis` 的配对表行形态（仅语义参考） | pairs 表描述性计数 | 未引入 bootstrap/显著性平台 |

新增责任仅限：清单校验与展开、case/pair 身份冻结与恢复门禁、单回合 worker 的剩余预算
折算与 completion、只读提取映射/配对/完整性、CLI 与文档。新增工具代码/测试/文件与复用
边界见 [设计文档 §复用与新增责任](../design/r1d_timing_comparison.md#复用与新增责任不复制控制评分进程存储)。
**不把“新增实验功能”写成代码净减或技术债减少**；不以行数变化评价工程质量。

## 10. 完整矩阵可行性建议（不运行、不改后继状态）

- 实测成本：8 case 约 364 s，均值约 45.5 s/case；torque 臂 54.5–72.7 s、position 臂
  25.9–26.7 s（离线、Python FD、串行）。按 pilot 速度线性估计，208+6=214 case 约
  2.7–4.3 h 串行（粗估，未验证；未运行）。该估算不含确认集/重复/失败重跑/并发开销。
- 是否值得跑完整矩阵**不能由本 pilot 宣布**。pilot 结论是：工具链可用、身份/恢复/提取
  合同成立、4 对均形成可观测分歧；但任务成功 0/8、接触 mostly passive/miss、仅 1 个
  有效 seed，且 `all_jt` 段未转化为整体成功。直接扩大矩阵前需要的新决策至少包括：
  1. **成功判据**：用 `contact_outcome` 合格率、`safe_complete_success`、还是 `settle`
     或组合？本批 `safe_complete_success` 全 0，若作为主判据，矩阵可能只重复“全失败”。
  2. **确认集与样本量**：seed/延迟条件（除 W=0、D0=2R、burst/overrun 之外）、重复数、
     配对完整性阈值；4 对不足以支撑统计结论。
  3. **条件设计**：是否需要能产生更多 qualified 接触/停稳的延迟组合，否则 JT vs stop
     的差异只体现在控制来源，不体现在任务结果。
  4. **规模与时限**：214 case 的预算、并发与隔离、超时/清理边界的验收方式。
  5. **工具验收前置**：当前 v5 工具/合同尚未在真实回合运行；完整矩阵决策须等工具先通过验收。
- 建议顺序：先由后续任务决定是否设计第二阶段（更多 pair/seed 或面向任务成功的条件）
  并给出样本量与判据；**本任务未运行 208+6，不修改后继状态**。

## 11. 限制、未运行与审查裁决

### 11.1 限制与不可外推

- 4 对样本、1 个 seed（42）、1 次 primary attempt、W=0/D0=2R 单设计；不能判策略科学优劣、
  统计显著性、命中率或总体胜负。
- 任务成功率为 0/8（`safe_complete_success`）；接触仅 1 qualified、4 passive、3 miss；
  `not_qualified` 不等于未接触，`completed` 不等于评价成功。
- 仅离线 MuJoCo/Linux x86_64/Python FD；Windows 原生、真机、DDS、硬件时序均未验证；
  离线耗时不得称实时。
- 900 s 时限未触发（最大 8.1% 预算），“严格杀净/清理确认”未验证；软截止 899.8 s 与硬
  timeout 900 s 同量级，清理裕量未证明。
- `position-burst-stop` 全程 max tcp 0.2987 > `settle.tcp_limit_m_s=0.1` 与
  `position` jt 臂全程 max qdot 1.96–1.98 > 0.5，但窗口 settle ok；报告保留两者，
  不把窗口判定当全程保证。
- `torque-overrun-stop` 最小关节裕度 0.00051 rad（约 0.029°），仅本轨迹事实，不承诺
  其他姿态/平台安全。
- **当前 v5 工具与合同尚未产生真实数据**：本报告 §4–§8 的量化结果全部来自 B1 的 v1
  旧工具；只读重提（§3.3）只证明“可观察事实与不可证明身份可区分”，不构成当前工具的
  运行证据，也不得把当前合同字段写回原记录。

### 11.2 审查裁决与不修项

历史集中审查裁决中需要长期保留的结论：

1. `completion.json.artifacts` 的 3 个角色（payload/trajectory/snapshot）**不是缺陷**：
   批准计划未规定 4 角色，不得为凑数伪造第四份产物。
2. 不要求独立 `identity_match` / `input_sha256_match` 列：对账失败走 `invalid`/unknown +
   `missing_fields`/reason 已足够表达，不再加冗余列。
3. 不新增 `hard = soft + 宽限`：硬 timeout 保持协议 900 s，软截止仍在 import 后临调用
   折算并保留迟到/超时 payload；本批 900 s 未触发，维持现状。
4. 不统一历史命名（`YYYY-MM-DD_<topic>.md` 与连字符实践不一致）：由后续文档规则统一，
   本报告不改名。
5. 不改首请求 `identity_sha256=null` 的历史行为：首计划接纳判定不依赖它，按历史事实保留。
6. 历轮工具合同返修均**不**给旧数据升级身份、**不**重跑真实 pilot、**不**新增
   attempt/CSV 列、**不**改 manifest schema v1、**不**自行宣布验收。

### 11.3 历史证据事故记录（保留）

> 记录目的：避免“探针全部通过”被误当作“证据规则已闭合”，也避免把两类不同事故混写。
> 两类事故均未重跑真实回合、未新增 attempt、未改写原始 pilot 数据。

**事故 A：证据规则覆盖不足与双实现（R3 返修前）**

- **现象**：某轮返修曾申报合同门禁已闭合，但同一证据规则在协调器与提取器各自实现，
  旧探针/旧提取器只覆盖部分路径，两个既有合同反例（`payload.timing_report.schema` 被
  改为任意值；`completion.evaluation.settle.ok` 与 payload 相反）在协调器执行入口仍被
  接受，而提取器判 invalid。更深层原因：执行终态/科学结果/证据可信度被混写并多次重算，
  历史测试还构造生产不存在的 run 格式，导致正常 unknown 遮蔽负例。
- **修复**：收敛到 `scripts/exp/r1d_timing_evidence.py` 单一证据判定入口（协调器与
  提取器只做策略映射）；执行/resume/提取三入口对同一事实一致拒绝；补真实
  `episode_process` 子进程 E2E 与边界形状/资源互证探针。修复后合同测试只证明合同行为，
  不构成科学结论。

**事故 B：探针文件被复放覆盖（R3 复放阶段）**

- **事件**：R3 返修复放时直接运行 `evidence/R1-fix/probe_replay.py`，把该目录原有
  `evidence/R1-fix/probe_replay.json`（R1 轮封存的 11/11 探针结果）覆盖为当时代码产生
  的 9/11 结果。
- **影响与处置**：原封存 JSON 的 sha256 与 `SHA256SUMS` 失配，原始结果**未保留、也不
  伪造复原**；此后各轮探针输出按目录/轮次独立命名，并在证据目录保存 `SHA256SUMS.txt`。
  该覆盖事故未影响原始 pilot 数据：314 个原始文件 sha256 复验一致
  （`raw_unchanged.json`：sealed 314 / missing 0 / mismatched 0 / 146098944 B），旧
  `analysis/` 未被覆盖，只读重提写入独立目录（`analysis_r1fix/` 与任务记录
  `evidence/*/legacy_analysis/`）。

### 11.4 未闭环项

| 项 | 状态 |
|---|---|
| 工具/合同 | v5 已通过合同测试与独立代码核验；**未验收**、未合 main/未推送 |
| 当前工具真实数据 | **未运行**；合同测试只证合同行为 |
| 原 pilot 运行证据 | v1 工具、未提交工作树、线程环境无记录：`identity_verified=legacy_unprovable`，**不得升级为已验收** |
| 文档索引/命名 | 历史命名不统一（裁决不修，后续统一） |
| 候选状态 | 未合 main、未推送；审查/合并记录由任务工作流维护 |

## 12. 复现/只读复验命令

以下命令为 B1 已执行记录与当前合同的复验命令（标注者已执行）；**本报告未重跑 pilot，
也未无理由跑全量测试**（按计划“无需为报告再跑 8 回合”）。执行环境 conda `mujoco_tennis`，
工作目录为任务树根 `.worktrees/r1d-jt-delay-comparison-v1`：

```bash
# 0) 环境（Linux）
export LD_LIBRARY_PATH="$(python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))'):$LD_LIBRARY_PATH"

# 1) 回归环境构建（B1 已执行，本报告未重跑）
python setup.py build_ext --inplace

# 2) 合同回归（数量以命令输出为准）
python -m pytest tests/test_r1d_timing_comparison.py -q

# 3) 静态检查
ruff check scripts/exp/r1d_timing_contract.py \
  scripts/exp/r1d_timing_evidence.py \
  scripts/exp/run_r1d_timing_comparison.py \
  scripts/exp/_run_r1d_timing_episode.py \
  scripts/extract/extract_r1d_timing_comparison.py \
  tests/test_r1d_timing_comparison.py

# 4) 纯清单展开（8 case/4 pair，不加载 MuJoCo，不运行模型）
python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir results/r1d_timing_comparison_v1 --phase pilot --plan-only

# 5) 正式 pilot（B1 已执行；本报告未重跑，仅作记录）
python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir results/r1d_timing_comparison_v1 --phase pilot --run

# 6) 只读提取（输出独立目录；旧 analysis/ 保留、不覆盖、原始数据未改）
python -m scripts.extract.extract_r1d_timing_comparison \
  --root results/r1d_timing_comparison_v1 \
  --output-dir results/r1d_timing_comparison_v1/analysis_r1fix
```

结果与日志位置：`results/r1d_timing_comparison_v1/`（git-ignored，本地生成，可按上列命令
重建）；过程记录与证据副本在 `.workflow/r1d-jt-delay-comparison-v1/evidence/`（不随仓库
分发）。本报告未做 Windows/真机/实时验证。

## 13. 证据与产物（只读，不随仓库分发）

仓库内可复现资产：`configs/experiments/r1d_timing_comparison.yaml`（manifest）、
`scripts/exp/r1d_timing_contract.py`、`scripts/exp/r1d_timing_evidence.py`（统一证据模块）、
`scripts/exp/run_r1d_timing_comparison.py`、`scripts/exp/_run_r1d_timing_episode.py`、
`scripts/extract/extract_r1d_timing_comparison.py`、`tests/test_r1d_timing_comparison.py`
（B1 版在提交 `5a5dccd`，当前工具为 v5）；本报告与
[设计文档](../design/r1d_timing_comparison.md) 为文档收口后的版本，历史返修记录见
任务工作流（不随仓库分发）。

本地/任务记录证据（`results/r1d_timing_comparison_v1/`，git-ignored）：

| 文件 | 大小 (B) | sha256 |
|---|---|---|
| `run.json` | 3126 | `2a9de4025453b65ce81ef6cbf4e076d2f8e5390ebfa47faf258d5d0991a5602e` |
| `expansion.json` | 122802 | `b28cf4a0b9b7703238696d030a424625a47e1cd3cc04bc220cd40a285cab0180` |
| `analysis/attempts.csv` | 5959 | `d95296afb5a1ff2cd56a21c531604ecf13d21cdcb1666638f04c195627ec8c8c` |
| `analysis/cases.csv` | 1763 | `f9f54348b778f1f10852e4451979398d8a4cf594cebe86db8fe66ccc6749da00` |
| `analysis/pairs.csv` | 1201 | `57ca2cb041e48bce1bb3c901419208f554643e7c8e77bbfe52a93c7439fbb1a7` |
| `analysis/completeness.json` | 437 | `e33cc9c157daf179f3e52729d3841c49ef4fecbd87cdd98812e18442bf25ad23` |

历史只读重提到独立目录（旧 `analysis/` 未覆盖，原 8 回合未重跑）：

| 文件 | 大小 (B) | sha256 |
|---|---|---|
| `analysis_r1fix/attempts.csv` | 20410 | `395c102e2a6845c69e0c2ebb7ca8bfdc8e9ff8970df2dfcd7717bf71423612c3` |
| `analysis_r1fix/cases.csv` | 3940 | `b2784880c4dc3c9230407280474b3861cdb53d8e40508eeecc8eae31f8328bd0` |
| `analysis_r1fix/pairs.csv` | 2170 | `f2dffcd0a98e6076444d81db4c66f6d4baa78592361c692e1c8f75a79ad5c112` |
| `analysis_r1fix/completeness.json` | 1974 | `fdf5c10e74736e604ec8f80f4e464317221140b460f6f91a9b09b0a245e5c4c9` |

原数据不变复验（只读）：`evidence/Codex-R1/raw-before-fix.json`（52411 B）封存 314 个原始
文件的 sha256（cases 304 + `analysis/` 4 + 根目录 6 个 JSON/日志）；历史各轮返修分别重算
均 **314/314 一致（0 missing / 0 mismatched）**（任务记录 `evidence/*/raw_unchanged.json`：
sealed 314 / missing 0 / mismatched 0 / 146098944 B / `ok=true`），旧 `analysis/` 4 个
文件哈希与上表一致。

历史多轮只读重提均写入独立目录，不覆盖旧 `analysis/` 与原始数据：结果均为
8 attempt / 8 case / 4 pair、invalid 0，判定口径 `legacy_unprovable` 不变；其中一次
`pairs.csv` 与前一基线逐字节相同（`5f0b333c…`），另一次仅在 `identity_evidence` 增加
payload 事实列并在 `missing_fields` 变化，`completeness.json` 仅 `generated_utc` 不同。
细节与 diff 见任务记录 `evidence/` 目录（不随仓库分发）。


每 case 原始 attempt：`results/r1d_timing_comparison_v1/cases/<case_id>/attempt-0000/{case,completion,process}.json`
+ `v12_episode/`（payload/NPZ/snapshot）。completion sha256（逐 case，来自 `run.json`）：

| case | completion sha256 |
|---|---|
| torque-burst-jt | `7094153cea652ce72da30cd6419f4e4f8aa452c92119d0bb1b700918003632be` |
| torque-burst-stop | `3e976c1a3b87ef477e9cbc1a22da7b3e9bb538de3a20022819a44d0c2a7483fd` |
| torque-overrun-jt | `324da877f2ffefc7a7b824e6577b14461a11441add64564840186c5e499729ce` |
| torque-overrun-stop | `096fce5f11a5fb170f8ebe9e39d9ef3f8e723b440b347f319d62e849f9b3009d` |
| position-burst-jt | `bce37b9a220799c22c4056f308faa923ea975ccc14e7c69ca52b899027f61bb9` |
| position-burst-stop | `cc7adc42f6f1f920284576cda62abc871002a31b45c0df682dc6a3413572096e` |
| position-overrun-jt | `65e56b203c58a9332fee797fb0c383ded2ffd2504ad9cc9dc3223218cedb0ef4` |
| position-overrun-stop | `b8045fb2197844fc38c9ae30b96447c264b8d89e1259c465dc362195c5c88107` |

任务记录证据（`.workflow/r1d-jt-delay-comparison-v1/`，不随仓库分发）：
`evidence/B1-tools-pilot/`（B1 证据副本，含 manifest/run/expansion/completeness/CSV）、
`evidence/B2/facts.json`（290257 B，sha256 `4ad855611ac0ca95ffaac26eeeffdd199d732b5a99d670ce5fa9fe52331a3e2c`）、
`evidence/B2/facts.md`（55441 B，sha256 `caf5060f90f5325e75f0fb9b588a7c0c8fed11386dda3763e61fe657482ceec3`）、
`dispatches/B2.md`、`state.yaml`/`queue.yaml`/`review.md`（Codex 维护，本任务未改）；
原始 314 文件 sha256 封存见 `evidence/Codex-R1/raw-before-fix.json`；历次返修的探针、
日志与只读重提在 `evidence/` 下各轮目录（`R1-fix/`、`R2-fix/`、`R3-fix/`、`Z1/`、
`Z1-R1-fix/`、`Z1-R2-fix/`）；均不随仓库分发。

## 14. 未完成项与批次状态

- 本报告 + [设计文档](../design/r1d_timing_comparison.md) +
  `docs/experiments/README.md`/`docs/README.md`/脚本 README 索引已按当前规则收口；已被
  B1 收集的 pilot 证据与提取结果全部保留，未重跑、未删行。
- 工具合同（v5：统一证据模块单一入口）与合同测试/探针已完成；当前工具**未在真实回合
  运行**，**未验收**、未合 main、未推送；审查/合并记录由任务工作流维护。
- 未运行：新真实 pilot、208+6 完整矩阵、B3 及后继批次、Windows/真机/DDS/上电、任何
  默认策略变更。
- 未修改：`state.yaml`、`queue.yaml`、`review.md`、默认策略、`src/` 默认值（仅
  `sim_config.py` 惰性导入移动，不改默认值）、旧队列 hold。
