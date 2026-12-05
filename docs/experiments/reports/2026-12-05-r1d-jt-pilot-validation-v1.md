# R1D JT/延迟对照 pilot 验证报告（v5 工具首个真实数据，2026-12-05 执行）

> 批次：B1（任务 `r1d-jt-pilot-validation-v1`）；实现/运行/提取/Git 操作均由 DSH 执行。**交付状态分两层**：
> ① 前序任务 `r1d-jt-evidence-consolidation-v1` 的软件/文档收口已由用户确认验收（`acceptance.json`：
> `accepted_commit=2f75bc4…`、`kind=human_acceptance_only`、`merge_or_push_authorized=false`，即**已验收但未合 main、未推送**）；
> ② 本报告是本次 v5 科学 pilot 的**待用户验收**候选；R1 集中审查期以未提交工作树改动交付（B1 不产生任何 commit），
> 集中审查通过后由 P 批以 parent=`2f75bc4` 单提交入库（见 §16）。
> 运行身份：分支 `exp/r1d-jt-pilot-validation-v1`，基点 commit `2f75bc4de2a1ae0bc1ffb06e259dfab828f776b9`，
> tree `40d53a46d868b788c9d61b5f44d779ced0cfc104`。本轮**实际运行 HEAD 严格为 2f75bc4**；
> `2ff34b4` 只是历史科学父基点（旧 pilot 的运行记录里出现的是它），不是本轮 HEAD。
> 数据根：`experiment_data/r1d_jt_pilot_validation_v1/2f75bc4/campaign-0001/`。
> 本报告不把任何未运行内容写成结果；不把前序任务已确认的工具/文档验收混同为本报告科学结论的验收；
> 不宣称已合 main/已推送，不做真机或实时声明。

## 0. 结论摘要

| # | case | 首次计划 | 真正耗尽 | JT 接管步（`exhausted_jt`） | 接触结果 | 反馈停稳 | 完整安全成功 |
|---|------|----------|----------|------------------------------|----------|----------|--------------|
| 1 | torque-burst-jt | 接纳（步 40） | `plan_exhausted=1`（source=attributed_fallback） | 57 步 / 0.285 s，1 段 200–256 | qualified（步 253，0.4477 m/s，active） | 否 | 否 |
| 2 | torque-burst-stop | 接纳（步 40） | `plan_exhausted=1`（source=reason，步 200） | 0 | not_qualified（no_physical_contact） | 否 | 否 |
| 3 | torque-overrun-jt | 接纳（步 40） | `plan_exhausted=1`（source=attributed_fallback） | 137 步 / 0.685 s，1 段 120–256 | not_qualified（no_physical_contact） | 否 | 否 |
| 4 | torque-overrun-stop | 接纳（步 40） | `plan_exhausted=1`（source=reason，步 120） | 0 | not_qualified（no_physical_contact） | 否 | 否 |
| 5 | position-burst-jt | 接纳（步 40） | `plan_exhausted=1`（source=attributed_fallback） | 166 步 / 0.830 s，4 段 60–69/80–169/180–189/200–255 | not_qualified（passive，0.0599 m/s） | 是 | 否 |
| 6 | position-burst-stop | 接纳（步 40） | `plan_exhausted=1`（source=reason，步 60） | 0 | not_qualified（passive，0.00828 m/s） | 是 | 否 |
| 7 | position-overrun-jt | 接纳（步 40） | `plan_exhausted=1`（source=attributed_fallback） | 136 步 / 0.680 s，1 段 120–255 | not_qualified（passive，0.0321 m/s） | 是 | 否 |
| 8 | position-overrun-stop | 接纳（步 40） | `plan_exhausted=1`（source=reason，步 120） | 0 | not_qualified（passive，0.0232 m/s） | 是 | 否 |

- **执行完整性**：8/8 case 串行真实运行完成、0 失败、0 重试、0 跳过；worker `exit_code=0`、
  `resource_complete=true`；`run.json status=completed`；提取器 8 attempt / 8 case / 4 pair 全部完整，
  `identity_consistent=true`、`backend_consistent=true`、无 unknown/invalid/legacy/孤立 attempt。
- **科学结果**：`safe_complete_success` **0/8**；`overall_case_success` **0/8**（完整性筛选列）。
  0/8 由两类**相互独立**的原因联合决定（不是因果链）：① 接触不达标——torque 3 例无物理接触
  （torque-burst-stop / torque-overrun-jt / torque-overrun-stop），position 4 例为 passive 接触且拍面速度
  0.008–0.060 m/s < 0.3 m/s 门槛；② 反馈停稳不达标——torque 4/4 `settle.ok=false`（`qdot_ok` 与 `tcp_ok`
  均 false，末 20 个已执行物理帧 max|qdot| 2.4717–2.5510 rad/s 全部 > 0.5 rad/s 阈值），其判定独立于是否接触。
  torque-burst-jt 是唯一 qualified 接触（0.4477 m/s）但 settle 失败；position 4/4 settle 通过但接触面速度不足。
- **安全**：8/8 无禁止接触、无安全停止、无紧急停止、无 unsafe、恢复未失败、无记录错误
  （`safety_pass` 未作为提取列，但 payload `safety_evidence` 与 `evaluation.status=ok` 一致可核）。
- **JT 与 stop 的差异**：4/4 pair 可比较（`pair_identity_match=true`、`pair_structure_match=1`、
  `pair_analysis_eligible=1`、`jt_effect_observable=1`）。两侧首计划同被接纳（步 40）、耗尽起点相同
  （200/120/60/120）；JT 臂以 `buffer_fallback` 实际接管 57/137/166/136 步并继续运行到
  `main_cutoff`/`mpc_done`，stop 臂 0 步接管、以 `plan_exhausted` 停止（`policy_stop` 300/380/440/380 步）。
  接触侧差异仅 1 例（torque-burst-jt 唯一 qualified）。**仅 4 对 pilot 样本，不宣布总体赢家、不计算改善率。**
- **旧 0/8**：`legacy_unprovable` 单列（§12），不与本次 0/8 混合，不据此比较或估算改善。

## 1. 目的、范围与不可声称

本批按任务计划 V1→V2→V3 执行：

- **V1**：用固定基点代码做 `--plan-only`，冻结运行 HEAD/工具/科学闭包/环境/输入与 8 case/4 pair 展开；
- **V2**：用冻结代码对**原始 8 case 串行真实运行**一次（不调权重/阈值、不扩矩阵、不重试挑成功）；
- **V3**：只读提取到独立 `analysis-primary/`，核实接纳/耗尽/JT 与 stop 差异与完整性，形成本短报告。

不可声称（本报告适用范围）：

- 工具 v5 的实现与文档已随前序任务收口验收（2f75bc4；`human_acceptance_only`；未合 main、未 push）；
  本报告是本次科学 pilot 的**待用户验收**候选，不是新的工具验收声明；
- 完整矩阵（208+6）未运行；Windows/真机/实时均未验证；离线仿真耗时不得称实时；
- 4 pair pilot 不构成总体策略赢家结论，不做显著性或改善率声明；
- 本报告的 0/8 是新 v5 工具的真实数据；旧 v5 之前的 0/8 是 `legacy_unprovable` 历史数据，二者不混合；
- 不据本报告修改默认策略、阈值或任何已验收工具/科学代码。

## 2. 冻结身份与环境

### 2.1 运行位置、Git 身份与数据根

- 物理 worktree：`/home/fxy/.codex/worktrees/r1d-jt-pilot-validation-v1/Tennis_robot_mujoco_sim`
  （宿主硬要求建于 `~/.codex/worktrees`）；计划路径
  `/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-jt-pilot-validation-v1` 为指向该物理路径的
  symlink 入口（`readlink -f` 已验证），`git rev-parse --show-toplevel` 与 `realpath` 均为物理路径。
- 分支：`exp/r1d-jt-pilot-validation-v1`（从 2f75bc4 创建）；基点 commit
  `2f75bc4de2a1ae0bc1ffb06e259dfab828f776b9`，tree `40d53a46d868b788c9d61b5f44d779ced0cfc104`。
- 身份实际事实：本 worktree `.git/config` 配置 `user.name=Nothing-ray`、
  `user.email=63157032+Nothing-ray@users.noreply.github.com`；`git var GIT_AUTHOR_IDENT` /
  `GIT_COMMITTER_IDENT` 与该值一致；基点提交 2f75bc4 的实际 author/committer 均为
  `Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`，与来源前序实际提交一致。
  本机无 `gh`（`gh: not available`），故按身份规范以**实际提交与本地配置**核实，不猜测。
- 数据根（只写目录）：`/data/fxy/research/Tennis_robot_mujoco_sim/experiment_data/r1d_jt_pilot_validation_v1/2f75bc4/campaign-0001/`。
  V1 前该目录不存在；V1 只写 `expansion.json`，V2 写 `cases/`+`run.json`，V3 写 `analysis-primary/`。
- 运行 HEAD/tree 在 V1 前后、V2 前后、V3 前后与最终提取后均不变（2f75bc4 / 40d53a46…），
  8 个 attempt 全部在**已提交固定基点 2f75bc4 的 clean 科学/工具字节**上运行：`science_code.dirty=false`、
  `repo_commit/tree = 2f75bc4 / 40d53a46…`、工具闭包 7 文件逐字节一致；未重跑、未续跑（`resume_count=0`）。
  报告与索引的未提交改动产生于数据封存之后，不改变被运行的代码。

### 2.2 工具闭包（v5，7 文件逐字节）

`expansion.json.tool_code`（schema `r1d_tool_code_v2`，算法 `tool_sha256_v1`，
closure_sha256 `b7fc673a98ae5a6ac1b3e7f74918cc54cf9194e562b15c4a0d76d7db7e914f5a`，`tool_version=r1d_timing_comparison_v5`）：

| 文件 | sha256 | 字节 |
|---|---|---|
| `scripts/exp/_run_r1d_timing_episode.py` | `a2e74b9e74f44a71b237b186bccfeb89f3f6cf021ec65ca32e5728a96501131e` | 46937 |
| `scripts/exp/episode_process.py` | `267f077642f110c7a5590b8d2c0ebcca699a6abcf9c7b7ceb3a864f43e1c30af` | 126711 |
| `scripts/exp/r1d_timing_contract.py` | `ae54ebf7111ede51acf41e86e6dbb348b33f19ccce4e68bf20a76b3b45f78467` | 73204 |
| `scripts/exp/r1d_timing_evidence.py` | `d4de19f920565f387847ba5a363a965bef5d2cf80f641a0a8cfa5bc117700ad3` | 118446 |
| `scripts/exp/r1d_tuning_schema.py` | `75fe4786989b858ae232c809d0bb585528d89ede8fe20858988b2bc7fa05967d` | 65510 |
| `scripts/exp/run_r1d_timing_comparison.py` | `64b471ed67605b012659fdf829d5e082ab1a2eaddf4eb40c3e83185b40303060` | 112039 |
| `scripts/extract/extract_r1d_timing_comparison.py` | `41fe939461e99e63793710d38b89863b8ffe28de4aaa7045f80c20ac3a3281b1` | 121340 |

V1 plan-only、V2 运行、V3 提取及事后逐文件重算均与该清单一致；本轮没有改工具字节，
也没有升级/改写 `TOOL_VERSION`（版本标签与字节身份的关系见 §11.2）。

### 2.3 科学闭包与输入

`expansion.json.science_code`（schema `r1d_science_code_v2`，算法 `git_blob_v1`）：

- `repo_commit=2f75bc4de2a1ae0bc1ffb06e259dfab828f776b9`、`repo_tree=40d53a46d868b788c9d61b5f44d779ced0cfc104`；
- `closure_sha256=3e56b3350bd95d98998644b5fa8a02730a8e6f17f46f284d9583ddbd6146da71`、`file_count=1611`、
  `dirty=false`、`dirty_paths=[]`；闭包根 `[src, configs, assets, requirements.txt, setup.py]`；
- 构建产物（`src/cpp/build/`、`.so`）被 gitignore，未进入科学闭包；运行后 `git status --porcelain` 为空。

四类执行输入（expansion case `input_files` / attempt `completion.input_sha256` 互证）：

| 角色 | 路径 | sha256 |
|---|---|---|
| racket | `configs/rackets/blade100_v9_reference.yaml` | `ca90186dbf7579bd640e4d8407e114ba563f9d135887593c8ab05665ce7a4554` |
| robot_profile | `configs/robots/r1d_right.yaml` | `b72796f0cac0f0e3339538486f1eafb84b35bbbf23bda22c21e38e29b1626c42` |
| runtime | `configs/robots/r1d_v12_runtime_right.yaml` | `e15fc79cdc84b32493e0559a0f2f69acb279953db3d1431071d5ebaf02718f89` |
| task | `configs/r1d_v12.yaml` | `b33a5d868680bc389f484ff58509febb57c0b2ca903d08cf47c1471f36fa1e26` |

其他冻结摘要：scenario `configs/scenarios/r1d_v12_active.yaml` sha256
`0bb853af4c226b1264eb317415632e204dfe2e63afdaf9c3b254085fdbb0bfc0`；协议规范
`configs/experiments/r1d_v12_tuning.yaml:evaluation_protocol` sha256
`1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a`；manifest
`configs/experiments/r1d_timing_comparison.yaml` sha256
`f561f865e99bdc0d66d09f62f9dfa6dadb7175c240f2e30223c1fdb154234595`。

### 2.4 环境冻结

`expansion.json` 按 v5 合同只有 16 个顶层键（没有 environment 键），环境事实由以下三处共同冻结并留证，
而不是改工具去补字段：

- `evidence/B1/00-preflight/environment.txt`（运行前采集）：Python 3.11.16
  （`/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python`）、numpy 2.4.6、scipy 1.17.1、
  mujoco 3.9.0、pyyaml 6.0.3；Linux Ubuntu 22.04.5 x86_64；内存 62 GiB（以上来自该文件）；
  CPU 型号 Intel i9-12900K（24 线程/16 核/单 socket）为本机 `/proc/cpuinfo` 实测，environment.txt 未单列 CPU 段；`OMP_NUM_THREADS/NUMEXPR_NUM_THREADS/MKL_NUM_THREADS/OPENBLAS_NUM_THREADS/VECLIB_MAXIMUM_THREADS/LD_LIBRARY_PATH/MUJOCO_GL`
  运行前均未设置（按项目规范运行时临时设置 `LD_LIBRARY_PATH` 指向 mujoco 包目录，保证运行与构建使用同一套库）；
- `run.json.parent_thread_env`：五个线程变量全为 `null`，与上述一致；`run.json.python_executable` 与
  `run.json.pythonpath` 记录了实际解释器与 worktree 路径；
- 每个 attempt 的 `completion.json.metadata`：`python`、`numpy`、`platform`、`hostname`、`pid`、`thread_env`。

### 2.5 科学条件矩阵与关键参数

固定顺序 8 case（4 pair）：`torque-burst-jt, torque-burst-stop, torque-overrun-jt,
torque-overrun-stop, position-burst-jt, position-burst-stop, position-overrun-jt,
position-overrun-stop`；seed=42；每 pair 只差 `policy`（`jt`/`stop`）与派生的 `timing.exhaustion_policy`，
其余条件（含已解析配置、场景、四输入）逐字节相同（`pair_condition_sha256` 已核）。

关键派生参数（expansion `derivation`，8 case 同值）：`dt_s=0.005`、`replan_interval_steps=20`、
`replan_interval_s=0.1`（R=0.1 s）、`horizon_s=1.35`、`total_horizon_steps=270`、`first_response_delay_s=0.2`、
`prepare_wait_s=0`；`replan_delay_cycle_s`：burst=`[0.05,0.05,0.4]`，overrun=`[2.7]`。
评价协议：观察窗口 500 控制步、`min_post_contact_steps=100`、`settle.window_steps=20`、
拍面接触速度门槛 0.3 m/s、settle 门槛 qdot 0.5 rad/s / qdot ratio 0.1 / tcp 0.1 m/s（取自 payload evaluation）；
每 case 协议预算 900 s（`run.json.budget_s=900.0`，未触发）。

后端三层身份实测：`expected_backend={solver_backend:"auto", requested:"python",
effective:"python-fd", finite_difference:true}`；8/8 attempt 的 `completion.backend` 与 payload 后端四键一致，
`backend_consistent=true`（没有以别的后端冒充 python-fd）。

## 3. 命令、退出码与产物

### 3.1 V1（plan-only，冻结展开）

工作目录：物理 worktree；`LD_LIBRARY_PATH` 按项目规范设置为 mujoco 包目录。

```bash
/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir /data/fxy/research/Tennis_robot_mujoco_sim/experiment_data/r1d_jt_pilot_validation_v1/2f75bc4/campaign-0001 \
  --phase pilot --plan-only
```

- **退出码 0**（`evidence/B1/01-v1-plan-only/exit-code.txt`：`plan_only_exit=0`），stderr 为空；
  stdout 单行 JSON：`{"ok": true, "status": "plan_only", "case_count": 8, "pair_count": 4,
  "case_ids": [...], "output_root": ".../campaign-0001"}`。
- 产物只有 `expansion.json`（146063 B，sha256
  `7ccd97c92d5903447468feeaf7fb862c53337cc8533092820d62cef179c7afb2`）；
  `schema=r1d_timing_expansion_v2`、`tool_version=r1d_timing_comparison_v5`、`repo_commit=2f75bc4…`。
- plan-only 期间未加载 MuJoCo（有冻结门禁 `_assert_no_new_mujoco`，触发会 exit 3；未触发）；
  未创建 `cases/`、未写 `run.json`；8 case/4 pair 顺序与 case_key/pair_key 已留证
  （`evidence/B1/01-v1-plan-only/case-pair-keys.txt`）。
- V1 后 HEAD/tree 仍为 2f75bc4 / 40d53a46…，工作树 clean。

### 3.2 V2（原始 8 case 串行真实运行）

```bash
/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir /data/fxy/research/Tennis_robot_mujoco_sim/experiment_data/r1d_jt_pilot_validation_v1/2f75bc4/campaign-0001 \
  --phase pilot --run
```

- **协调器退出码 0**（`evidence/B1/02-v2-run/coordinator.exit-code.txt`：`coordinator_exit=0`）；
  `run.json`：`status=completed`、`counts={completed:8, failed:0, skipped_resumed:0}`、`resume_count=0`、
  `started_utc=2026-12-05T09:09:45+00:00`、`finished_utc=2026-12-05T09:15:59+00:00`（共约 374 s）。
- 8/8 case 记录 `worker_exit_code=0`、`resource_complete=true`、`wrapper_wall_s=74.881/76.143/59.798/56.789/26.749/26.647/26.301/26.073` s，
  全部 `<= budget_s=900`；无 `attempt_error.json`、无失败重试、无中断。
- 串行执行（冻结协调器逐 case 串行；一条 worker 子进程一个 case），未并行、未 kill 其它会话、
  未修改已有 attempt；`run.json.attempt_dir` 为相对 root 的记录路径，逐条解析均指向存在的 attempt。

### 3.3 V3（只读提取）

```bash
/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m scripts.extract.extract_r1d_timing_comparison \
  --root /data/fxy/research/Tennis_robot_mujoco_sim/experiment_data/r1d_jt_pilot_validation_v1/2f75bc4/campaign-0001 \
  --output-dir /data/fxy/research/Tennis_robot_mujoco_sim/experiment_data/r1d_jt_pilot_validation_v1/2f75bc4/campaign-0001/analysis-primary
```

- **退出码 0**（`evidence/B1/03-v3-extract/extract.exit-code.txt`：`extractor_exit=0`），stderr 为空。
- stdout 单行 summary：`schema=r1d_timing_extraction_summary_v2`、`tool_version=r1d_timing_comparison_v5`、
  `backend_consistent=true`、`identity_consistent=true`、`complete_attempt_count=8`、
  `executed_case_count=8`、`expected_case_count=8`、`expected_pair_count=4`、
  `invalid_attempt_count=0`、`legacy_attempt_count=0`。
- 四份产物（`analysis-primary/`）完整 SHA256（随报告携带，用于跨机器核验）：`attempts.csv`（136 列 × 8 行，
  24485 B，`ff396c488920ee1be4d4ac675bea82df5ba5d41a7315a2fb42944775fc2879e1`）、`cases.csv`（20 列 × 8 行，
  2692 B，`375dbb3ae74a9dab84e32c4ac650b5cb5b30f436ccfeb9dbe883d2983c00f1f3`）、`pairs.csv`（36 列 × 4 行，
  1922 B，`f85c20a03aaee724efdb3e25f2133372dc4f949095fe365a5cffcd7ccf0f6a4e`）、`completeness.json`
  （2248 B，`6069e47242c6cb7e841373071be1e3d58d1077d6899417fd8100d3ecd83ea31d`）。数据根封存清单
  `campaign-files.sha256` 为 310 行三列（sha256/size/relpath，校验 `awk '{print $1"  "$3}' … | sha256sum -c`），
  清单本身 sha256=`85c061253ea335342dad57ca91b0f1ffb80f0bafc223eb541644bc8ecbfb1250`（52160 B）；
  该清单完整副本仅存于本地任务记录 `evidence/B1/05-seal/`（`.workflow/` 按规范不入库，报告携带摘要哈希与校验方式）。
- 提取器只读 root 输入文档；除 `analysis-primary/` 外没有向 root 写其它文件。

### 3.4 复算确定性与封存

- 在 `/tmp/b1-extract-rerun` 用同一命令重跑提取：退出码 0，`attempts/cases/pairs` 三份 CSV
  **逐字节相同**，`completeness.json` 除 `generated_utc` 外 40 键相同（`determinism.txt`）。
- 数据根封存：310 文件 / 146183474 B（306 数据文件 + 4 分析文件），逐文件 `sha256 size relpath`
  清单 `evidence/B1/05-seal/campaign-files.sha256`，摘要 `seal-summary.txt`（sealed_utc、
  HEAD/tree、analysis hashes）；封存前后 HEAD/tree 未变。

## 4. 科学身份与完整性

`completeness.json` 关键结论（原值引用）：

- `expected_case_count=8`、`observed_case_count=8`、`complete_case_count=8`、`complete_attempt_count=8`、
  `observed_attempt_count=8`；`expected_pair_count=4`、`pair_complete_count=4`、`pair_analysis_eligible_count=4`；
- `unexecuted_case_ids=[]`、`missing_case_ids=[]`、`failed_case_ids=[]`、`primary_missing_case_ids=[]`、
  `primary_invalid_case_ids=[]`、`retry_case_ids=[]`、`invalid_attempts=[]`；`legacy_attempt_count=0`、
  `legacy_case_count=0`；
- `identity_consistent=true`、`identity_unknown_attempt_ids=[]`、`identity_inconsistent_attempt_ids=[]`、
  `identity_legacy_unprovable_attempt_ids=[]`；`backend_consistent=true`、`backend_inconsistent_attempt_ids=[]`、
  `backend_unknown_attempt_ids=[]`；`resource_unknown_attempt_ids=[]`、`resource_incomplete_attempt_ids=[]`、
  `completion_payload_conflict_attempt_ids=[]`、`pairs_with_incomplete_side=[]`；
- `anomalies` 仅 8 条「completed 但 `evaluation.safe_complete_success=false`」——这是**科学失败**的如实保留，
  不是工程异常（合法 partial/明确失败留在 8/4 固定分母，本批没有删行或重试）。

逐 attempt 身份互证（`attempts.csv`）：8/8 `identity_verified=true`、`legacy_case=0`、
`condition_schema=r1d_timing_condition_v2`、`completion_identity_sha256` 与 `case_identity_sha256` 一致、
三件工件 sha256/size/path 与 completion 记录一致、`input_sha256_match=1`、`artifact_digest_match=1`、
`tool_closure_match=1`、`science_closure_match=1`（24 个身份/物理列全部可核，无空值）。

8 个 case 的 `case_complete=1`、`primary_status=completed`、`overall_case_success="0"`、
`primary_identity_verified="true"`、`primary_legacy_case="0"`、`missing_fields=""`、
`reason="明确失败字段：evaluation.safe_complete_success"`；`executed_attempts=1`、`retry_attempt_ids=""`。
4 个 pair 的 `pair_complete=1`、`pair_identity_match="true"`、`pair_structure_match="1"`、
`pair_analysis_eligible="1"`、`jt_effect_observable="1"`、`missing_fields=""`。

## 5. 首次计划接纳与真正耗尽

### 5.1 首次接纳（8/8）

- 8/8 `first_plan_accepted="1"`：首请求 `request_id=0` 在 `submitted_runtime_s=0.0` 提交，经
  **人工首响应延迟 0.2 s**（`first_response_delay_s=0.2`）后 `ready/apply_runtime_s=0.2`、
  `apply_step=physical_step=40`，`apply_decision="applied"`、`plan_id=1`，`release.outcome=applied`；
- `first_plan_control_step="40"`、`first_plan_apply_runtime_s=0.2`（8/8 相同）；
- 请求账（`request_count/accepted_plans/rejected_total`）：
  torque-burst-jt 7/6/0、torque-burst-stop 7/6/0、torque-overrun-jt 2/1/0、torque-overrun-stop 2/1/0、
  position-burst-jt 7/5/2、position-burst-stop 3/2/0、position-overrun-jt 2/1/0、position-overrun-stop 2/1/0；
  仅 position-burst-jt 出现 2 个被拒请求（`rejected_reasons` 列有原文，未据此删 case）。

### 5.2 真正耗尽

`plan_exhausted="1"` 8/8，但来源不同，必须分栏：

- **JT 臂 4/4**：`plan_exhausted_source="attributed_fallback"`，`stop_reason=main_cutoff`（torque 2 例）
  或 `mpc_done`（position 2 例）——即“耗尽已被观测并经 buffer_fallback 归因确认”，但**运行并未在耗尽点停止**，
  而是继续执行接管证据后由观察窗口/控制器自然结束；
- **stop 臂 4/4**：`plan_exhausted_source="reason"`，`stop_reason=planning_terminal_reason="plan_exhausted"`，
  耗尽点即停止点，随后 `policy_stop` 生效（`policy_stop_steps=300/380/440/380`，对应步 200/120/60/120 起）。

耗尽证据的权威字段是 `timing.stop`/`timing.planning_terminal.reason` 与提取列 `plan_exhausted`；
`exhausted_jt` 只是“buffer_fallback 控制步属于已接纳计划且 physical_step 可定位”的可归因接管子集
（§6），二者不可互相替代。`startup_hold`（步 0–39 的启动等待）、正常远段 `jt`、k_hit 归零后的 hold、
`policy_stop`/`recovery_hold`/`follow_through` 均**不计入** `exhausted_jt`（该判定只接受
`control_source=="buffer_fallback"` 且 plan_id 属于 `decision=="applied"` 的计划）。
本批 8 例 `jt_unattributed_steps=0`，无“归因失败”被写成 0 的情况。

## 6. JT 接管的实际步（`exhausted_jt` vs `all_jt`）

| case | onset 步 | `exhausted_jt_steps` | 秒（步×dt） | 连续段（`exhausted_jt_segments_json`） | 最长段 | `all_jt` 累计步 |
|---|---|---|---|---|---|---|
| torque-burst-jt | 200 | 57 | 0.285 | `[{200,256,57}]` | 57 | 57 |
| torque-overrun-jt | 120 | 137 | 0.685 | `[{120,256,137}]` | 137 | 137 |
| position-burst-jt | 60 | 166 | 0.830 | `[{60,69,10},{80,169,90},{180,189,10},{200,255,56}]` | 90 | 166 |
| position-overrun-jt | 120 | 136 | 0.680 | `[{120,255,136}]` | 136 | 136 |
| 4 个 stop 臂 | ∅ | 0 | 0.0 | `[]` | 0 | 0 |

- 秒数按冻结合同 `步数×dt` 计算（dt=0.005 s），与 `jt_cumulative_s_all` 一致；
- 4 个 JT 臂 `jt_attribution="attributed"`、`buffered_fallback_steps` 与 `exhausted_jt_steps` 相等、
  `all_jt` 与 `exhausted_jt` 相等——本 pilot 中 buffer_fallback 全部可归因，没有“正常 JT 被误计入耗尽”；
- stop 臂 `jt_attribution="none"`、`exhausted_jt=0`、无 buffer_fallback；它们的停止由 `policy_stop` 承担，
  不能把“请求停止/函数返回/策略停止”写成反馈停稳（§8.3）。

## 7. 与 stop 的差异（4 pair）

| pair | 两侧首计划/耗尽起点 | JT 接管 | stop 接管 | JT 最终停止 | stop 最终停止 | 接触（JT vs stop） | settle（JT vs stop） | safe_complete |
|---|---|---|---|---|---|---|---|---|
| torque-burst | 均接纳；起点 200 | 57 步/0.285 s | 0 | main_cutoff | plan_exhausted（policy_stop 300） | qualified 0.4477 m/s vs 无接触 | 否 vs 否 | 0/0 |
| torque-overrun | 均接纳；起点 120 | 137 步/0.685 s | 0 | main_cutoff | plan_exhausted（policy_stop 380） | 无接触 vs 无接触 | 否 vs 否 | 0/0 |
| position-burst | 均接纳；起点 60 | 166 步/0.830 s（4 段） | 0 | mpc_done | plan_exhausted（policy_stop 440） | passive 0.0599 m/s vs passive 0.00828 m/s | 是 vs 是 | 0/0 |
| position-overrun | 均接纳；起点 120 | 136 步/0.680 s | 0 | mpc_done | plan_exhausted（policy_stop 380） | passive 0.0321 m/s vs passive 0.0232 m/s | 是 vs 是 | 0/0 |

pair 身份：`pair_condition_sha256` 与 pair_key（去掉 `pair:`）逐一相同
（`297c826e…`、`06b7e4…`、`d6675d…`、`117afa…`），两侧实际物理/资产/初球事实一致；
`pair_analysis_eligible=1`、`jt_effect_observable=1` 4/4，说明“耗尽后接管”这一效果在 4 对里都可观测，
**但可观测≠方向性赢家**：JT 臂唯一 qualified 接触出现在 torque-burst，其余 3 对接触侧不优于或仅有 passive；
两侧安全失败同为 0/8。故本报告只陈述 4 对内的实际差异，不宣布 JT 或 stop 总体更优，
也不把 4 对的方向写成命中率/成功率显著变化。

### 7.1 初始状态一致性与“第一分歧步”前的 buffer 消费证据

为证明 4 pair 是“同一初始物理状态/同一目标、仅耗尽策略不同”，并对“真正消费耗尽”给出自包含证据，
对两侧 `v12_episode.npz` 与 payload 做了只读核对：

- **初始状态**：4 pair 两侧 `X[0]`（7 维 q + 7 维 qdot）、`ball_pos[0]`、`ball_vel[0]`、
  `physics_identity.hash`、`target` 全部**逐位相等**（`np.array_equal`/字符串相等）；8 例 `qdot[0]` 均为 0。
  q0=`[0.091000,0.152000,0.021000,0.504000,-0.218000,0.321000,0.019000]`（8 例相同，精确值见证据 `evidence/R1-fix/root-facts.json`）；
  ball_pos[0]=`[-3.83116453,2.90497881,2.30919206]`、ball_vel[0]=`[-6.33342451,-2.98123027,0.17444641]`、
  target=`[-11.75,-0.90,1.25]`；torque pair `physics_identity.hash=c8fb338bb9d1f6b40861a09b0052a95711d6bdd5fbff0f1471d859747a5c3005`、
  position pair `=6e91634c95d50d7eebefc61fd7d44ba4bae05a42358fabaabb589f9612433d0b`（完整值，两侧相同）。
- **第一分歧步前的 buffer 消费**（`timing_report.controls` + `timing_report.requests[].apply_step`）：

| pair | 第一控制分歧步 | 分歧前最后使用计划 | apply_step | 分歧前该计划连续消费步 | 末 `accepted_buffer_index` / 段长 | 分歧步 control（JT / stop） |
|---|---|---|---|---|---|---|
| torque-burst | 200 | plan_id=6 | 190 | 190–199 | index 9 / 10 步 | buffer_fallback(plan 6) / policy_stop(无 plan) |
| torque-overrun | 120 | plan_id=1 | 40 | 40–119 | index 79 / 80 步 | buffer_fallback(plan 1) / policy_stop(无 plan) |
| position-burst | 60 | plan_id=2 | 50 | 50–59 | index 9 / 10 步 | buffer_fallback(plan 2) / policy_stop(无 plan) |
| position-overrun | 120 | plan_id=1 | 40 | 40–119 | index 79 / 80 步 | buffer_fallback(plan 1) / policy_stop(无 plan) |

- 证据语义：该 plan 的 `decision=="applied"` 只能说明“被接纳”；上表同时给出它在分歧前被**按序消费**的
  物理步范围、末 `accepted_buffer_index`（从 0 连续）与段长，且 `buffer_fallback` 的首个物理步恰为
  末消费步+1，因此“耗尽后由 buffer_fallback 接管”可自包含核验，而不是仅凭 plan_id 属于 applied 计划推断。
  stop 臂在分歧步为 `policy_stop` 且 plan_id 为空（§7/§8.3），其停止语义不能写成反馈停稳。
- 台账交叉：该 plan 安装时 `accepted_prefix_len`（安装后缓冲行数）=10/80/10/80，与上表消费段长一致；
  `apply_step=origin_step+install_offset`=190/40/50/40，`消费步数==accepted_prefix_len`；
  下一物理步 `control_source` 由 `accepted_plan` 切换为 `buffer_fallback`（JT）/`policy_stop`（stop），
  故缓冲在分歧步恰好耗尽，长度由“末 `accepted_buffer_index`+1”与台账 `accepted_prefix_len` 双证。
  注意：payload 无 `installed_prefix_len` 字段，本报告不使用它；`plan_id∈applied` 或 `apply_step` 非空
  均不足以证明耗尽（applied 缓冲可能被后续安装截断，ignored 请求也可能带 `apply_step`）。
- 更强因果：4 pair 两侧实际施加控制 `U[0:div]` 与状态 `X[0:div]` 逐位相同（`np.array_equal`），
  首个不同 `U` 下标恰为分歧步 div（200/120/60/120）、首个不同 `X` 行为 div+1；`ball_pos/ball_vel`
  在 `0..div` 亦逐位相同。即同一初态 + 前 div 步同一控制，分歧完全由第 div 步的耗尽策略造成，
  而非初态差异或数值噪声。

## 8. 接触、完整安全成功、停止与反馈停稳、资源完整性

### 8.1 接触（`attempts.csv` 与 payload `timing_report.evaluation.contact` 互证）

| case | contact_step | 时间 s | face_speed m/s | hit_type | contact_success | reason |
|---|---|---|---|---|---|---|
| torque-burst-jt | 253 | 1.265 | 0.44770048877045665 | active | true | ok |
| torque-burst-stop | -1 | — | — | miss | false | no_physical_contact |
| torque-overrun-jt | -1 | — | — | miss | false | no_physical_contact |
| torque-overrun-stop | -1 | — | — | miss | false | no_physical_contact |
| position-burst-jt | 256 | 1.28 | 0.05985649250342542 | passive | false | face_speed_too_low |
| position-burst-stop | 256 | 1.28 | 0.008282893150489976 | passive | false | face_speed_too_low |
| position-overrun-jt | 256 | 1.28 | 0.03212586221542877 | passive | false | face_speed_too_low |
| position-overrun-stop | 257 | 1.285 | 0.0232091632694518 | passive | false | face_speed_too_low |

- 1/8 qualified、4/8 passive（面速度低于 0.3 m/s 门槛）、3/8 无物理接触；`contact_control_alignment`：
  唯一 qualified 接触的控制来源是 `buffer_fallback`（plan_id=6），4 个 position 接触分别为
  `follow_through`/`policy_stop`/`follow_through`/`policy_stop`；3 个无接触为 `no_contact`（协议用 contact_step=-1 表示，不是 unknown）。
- 注意：**接触合格（contact_success）只说明接触事件合格，不等于完整安全成功**；本批唯一 qualified
  接触的 torque-burst-jt 仍因 settle 失败而 `safe_complete=false`。

### 8.2 完整安全成功与安全证据

- `eval_safe_complete_success="0"` 8/8；`eval_status="ok"` 8/8；`eval_failure_reason`：
  torque-burst-jt=`settle_failed`，torque 其余 3 例=`no_qualified_contact:no_physical_contact`，
  position 4 例=`no_qualified_contact:face_speed_too_low`；`explicit_failure_fields` 与 `reason` 列一致。
- 安全侧：payload `safety_evidence` 8/8 `observed_forbidden_contact_steps=0`、`safety_stop_count=0`、
  `emergency_stop_count=0`、`initial_forbidden_contact=false`、`incomplete_reasons=[]`；
  `timing.stop.unsafe=false`、`cancelled=false`、`timed_out=false`；`evaluation.safety` 无 unsafe 项、
  无 recovery 失败（position 两 JT 例有 recovery hold，见下）。
- 结论：本批**没有任何安全失败**；0/8 是“未达到完整安全成功”的科学失败，不等于发生禁止接触或安全停止。

### 8.3 停止语义与反馈停稳（四类事实分栏）

- **停止原因**：`stop_reason=main_cutoff`（2 例）、`mpc_done`（2 例）、`plan_exhausted`（4 例，均为 stop 臂）；
  `planning_terminal_reason` 与之一致；`observation_complete=true` 8/8、`sampling_complete=true` 8/8。
- **反馈停稳**（settle）：判定实现见 `src/sim/episode/assessment/scoring.py:1061-1112`（初始帧扣除见 `:959-963`），**独立**取执行序列
  末 `settle_window_steps=20` 个**已执行物理帧**（先扣除初始帧）：`qdot_ok` 要求每个关节
  |qdot| ≤ min(0.5 rad/s, 0.1×该关节 qdot_max)（本配置 qdot_max=18.8–37.7 rad/s，ratio 阈值
  1.88–3.77 rad/s 均高于 0.5，实际生效 0.5 rad/s），`tcp_ok` 独立要求末 20 帧 tcp 速度 ≤ 0.1 m/s，
  `settle_ok = qdot_ok and tcp_ok`；该判定**不读取** `contact_success`、`post_contact_steps` 或是否发生接触。
  因此：torque 4/4 settle=false（`qdot_ok=false`、`tcp_ok=false`；末 20 帧 max|qdot| 依次
  2.5509583 / 2.4881883 / 2.4716529 / 2.5066762 rad/s，均 > 0.5；这 4 个值由原始轨迹复算，见 `evidence/R1-fix/root-facts.json` 与 `evidence/Codex-R1/independent-verification.json`），其中 3 例同时无物理接触
  （post_contact_steps=0）——**无接触与未停稳是两条独立事实，不能写成“无接触导致未停稳”**；
  position 4/4 settle=true（`qdot_ok=true`、`tcp_ok=true`）。**请求停止、`plan_exhausted`、`mpc_done`、
  函数返回都不等于反馈停稳**，本报告没有把停止原因写成停稳结论。
- position-burst-jt / position-overrun-jt 有 `recovery_hold_steps=183`、`recovery_attempted=true`，
  `recovery.failed=false`；stop 臂同位置 0；这是策略差异的一部分，不是安全失败。

### 8.4 资源完整性（不同墙钟口径分栏）

- `resource_complete="1"` 8/8；`process.state=finished`、`exit_code=0`、`timed_out=false`、
  `interrupted=false`、无 `error`/`cleanup_error`；`run_attempt_status=completed`、
  `run_completion_sha256_match=1`；`worker_wall_s <= wrapper_wall_s <= budget_s=900`；
  `completion.deadline.deadline_exceeded=false`、`completion.resource.payload_written=true`、
  `payload_after_deadline=false`。
- 墙钟列（`episode_wall_s`=`process.json.wall_time_s`、`main_phase_wall_s`=`timing_report.wall_time_s`、
  `payload_wall_time_s`=`payload.wall_time_s`，单位 s；`episode_wall_s` 指提取列口径=process 记录点，
  不是 `completion.clocks.episode_wall_s` 字段；三者为不同记录点，不可合并或直接相减比较）：
  torque 4 例分别 56.79–76.14 / 56.19–75.35 / 56.21–75.39，position 4 例分别 26.07–26.75 / 23.01–26.11 /
  25.56–26.21；同一回合三列记录点最大差 3.37 s（position-burst-jt：process 26.75 与 main_phase 23.37，
  含 recovery），payload 与 main_phase 最大差 2.84 s；属记录点不同，均远小于 900 s 预算，
  本报告只分别记录，不合并成单一“运行时间”结论。（更正：R1 返修版曾把 `payload_wall_time_s` 的 torque 范围
  误写为 74.0–75.4，那只覆盖 2 例；现按全部 4 例实测改为 56.21–75.39。）

## 9. unknown 原因（逐项说明为何没有 unknown）

本批四份产物中**没有把未知写成 0/False 的路径**，也没有实际 unknown：

- 身份 unknown：0（8/8 `identity_verified=true`，三件工件与四输入互证齐全）；
- 后端 unknown：0（8/8 与 expected_backend 四键一致）；
- 接触对齐 unknown：0（唯一 qualified 命中 controls，4 个 passive 命中 controls；3 个 no_contact 是协议明确无接触，
  `contact_step=-1` 不是缺失）；
- JT 归因 unknown：0（4 个 JT 臂 `jt_attribution=attributed`，4 个 stop 臂 `none`，`jt_unattributed_steps=0`）；
- 反馈停稳 unknown：0（8/8 有严格 bool 的 settle.ok/qdot_ok/tcp_ok）；
- 资源/父进程 unknown：0（8/8 `resource_complete=1`、process 终态可核）；
- 提取列缺失：`attempts/cases/pairs` 的 `missing_fields` 全为空；`completeness.json` 的
  unknown/invalid/legacy/retry/resource 未知列表全为空。
- `anomalies` 8 条均为「completed 但 safe_complete_success=false」的**科学失败**保留，不是证据缺口。
- 旧 0/8 的 `legacy_unprovable` 单列（§12），不进入本批分母，也不以 unknown 混入。
- 本节 unknown 的覆盖范围是**提取完整性列、completion/process 终态与 payload 评测/归因字段**；它不等于所有
  运行时字段都有值：例如未被消费请求的 `solver_wall_s` 为 null（该字段只在请求被应用或首响应快照时写入，`request_events` 的 submit 事件仍记录 `solve_wall_s`，可只读补齐；不是 0），
  属于“未记录/未覆盖”语义，见 §10 第 3 条，不能外推为“全部请求耗时已知”。

## 10. 人工延迟与计算耗时分栏

人工注入延迟（`first_response_delay_s`/`replan_delay_cycle_s`）与求解器计算耗时是两类量；本节把
**已排程延迟、实际可见/应用等待、求解与 episode 耗时**分栏，避免把“配置延迟之和”当作“实际等待时间”。

- **首响应人工延迟**：8/8 case 统一 0.2 s，在 `submitted_runtime_s=0.0` 提交首请求、`ready/apply_runtime_s=0.2`、
  `apply_step=40` 应用；这是**人工注入的等待**，不是求解耗时。
- 四个可量化口径（来源标注：`timing_report.requests` / `request_events` / `controls`，单位 s）：
  1. **已排程人工延迟**：全部请求 Σ(`ready_runtime_s`−`submitted_runtime_s`)，含首响应 0.2 s；该值包含
     尚未被可见/消费的请求，**不等于**实际等待或实际消费时间；
  2. **实际可见/应用等待**：逐请求读 `visible_runtime_s`，**非空即计入，不以 `visible_physical_step` 是否存在作门控**
     （后者只标记可见的物理步，本 pilot 仅首请求记录该步，但其余请求的 `visible_runtime_s` 仍已记录）；8/8
     Σ(`visible_runtime_s`−`submitted_runtime_s`)=0.8/0.8/0.2/0.2/1.2/0.25/0.2/0.2 s。该量是**逐请求“提交→可见”
     时间差之和**，不是 episode 墙钟，也不是各请求之间的互斥等待时长（请求间可重叠）。被应用请求
     Σ(`apply_runtime_s`−`submitted_runtime_s`) 须门控 `apply_decision=="applied"`（本数据 `decision` 与 `apply_decision` 逐行相同，语义以 `apply_decision` 为准）且 `apply_runtime_s` 非空：
     position-burst-jt 的 request 3/6 虽带 `apply_runtime_s`，但 `decision=ignored`（`timed_expired_prefix`、`plan_id=null`）；
     其中 request 3/6 已可见（`visible_runtime_s` 非空），故计入可见等待、不计入应用等待（只按非空求和应用等待会得 1.2 而非 0.4）；
  3. **求解/episode 耗时**：`timing_report.requests[*].solver_wall_s` 对未被消费的请求为 **null**（该字段只在请求被应用或首响应快照时写入，`request_events` 的 submit 事件仍记录
     `solve_wall_s`，可只读补齐；不是 0）；表中同时给“requests 已记录非空 solver 之和（覆盖 n/m 请求）”与“按 `request_id` 合并
     `request_events` submit 事件 `solve_wall_s` 后的全部请求合计（仅补齐缺失请求，submit/consumed 事件不重复计入）”。
     两者与 `preparation_wall_s`、`timing_report.wall_time_s`、process `wall_time_s` 分栏（离线仿真量级；墙钟口径见 §8.4）。
     覆盖范围：8 例非空 `solver_wall_s` 分别覆盖 6/7、6/7、1/2、1/2、5/7、2/3、1/2、1/2 个请求；未覆盖请求均为
     `decision=ignored`（未消费）请求，其 submit 事件 solve 值见上表合计。§9 的“无 unknown”指提取完整性列与终态证据，
     与此处“未消费请求未记录 solver”的覆盖范围语义不同，不能外推为“全部请求耗时已知”；
  4. **buffer_fallback 接管持续时间**：`control_source=="buffer_fallback"` 的控制步数 × `dt`（来自
     `timing_report.controls`，不是 `requests`），JT 臂 57/137/166/136 步 = 0.285/0/0.685/0/0.83/0/0.68/0 s，
     stop 臂均为 0；该量是 JT 实际接管并继续消费缓冲的**持续时间**，耗尽后未必还有待消费的新计划，因此不是
     “消费等待”，也不等于全部已排程延迟。position-burst-jt 的 166 步为 **4 段累计**
     （60–69/80–169/180–189/200–255，与 accepted_plan 交替），不是单段连续接管；其余 3 个 JT 例各为单段连续。

| case | 首计划 solver_wall_s | preparation_wall_s | requests 非空 solver 之和（覆盖） | 合并 submit 后全请求 solver 合计 | 已排程延迟 Σ(ready−submitted)（含首响应 0.2） | 可见等待 Σ(visible−submitted)（非空请求） | 已应用等待 Σ(apply−submitted) | episode 墙钟（process） |
|---|---|---|---|---|---|---|---|---|
| torque-burst-jt | 10.607 | 10.808 | 20.697（6/7） | 21.365 | 1.2 | 0.8 | 0.8 | 74.88 |
| torque-burst-stop | 10.791 | 10.978 | 21.099（6/7） | 21.791 | 1.2 | 0.8 | 0.8 | 76.14 |
| torque-overrun-jt | 10.398 | 10.586 | 10.398（1/2） | 12.597 | 2.9 | 0.2 | 0.2 | 59.80 |
| torque-overrun-stop | 10.857 | 11.050 | 10.857（1/2） | 13.122 | 2.9 | 0.2 | 0.2 | 56.79 |
| position-burst-jt | 4.707 | 4.897 | 4.727（5/7） | 4.737 | 1.2 | 1.2 | 0.4 | 26.75 |
| position-burst-stop | 4.683 | 4.870 | 4.688（2/3） | 4.694 | 0.3 | 0.25 | 0.25 | 26.65 |
| position-overrun-jt | 4.718 | 4.913 | 4.718（1/2） | 4.723 | 2.9 | 0.2 | 0.2 | 26.30 |
| position-overrun-stop | 4.713 | 4.895 | 4.713（1/2） | 4.719 | 2.9 | 0.2 | 0.2 | 26.07 |

- **更正说明**：本报告早期版本曾把 1.0/1.0/2.7/2.7/1.0/0.1/2.7/2.7 s 写作“注入延迟合计”。核对逐请求记录后：
  该值只等于“**除首响应外的 replan 配置延迟之和**”，既不含统一的首响应 0.2 s，又把未被可见/消费的请求
  排程延迟计入，不能当作实际等待时间；现按上表并列修正（旧值如仍引用必须标注为“仅 replan 配置延迟之和”）。
  本次（R2）另更正两处：可见等待列此前按 `visible_physical_step` 误写为 8/8 0.2 s，现按全部非空
  `visible_runtime_s` 为 0.8/0.8/0.2/0.2/1.2/0.25/0.2/0.2 s；solver 汇总此前把 null 当 0，现拆为
  “requests 非空之和（标注覆盖请求数）”与“按 request_id 合并 submit 事件后的全请求合计”两列。
- 例：torque-burst-jt 首个 replan（request 1）在 `request_step=40` 提交、人工延迟 0.05 s、
  `solver_wall_s=2.2145` s；注入延迟与计算时长可以相差一个量级，不能相加成一个“延迟”。
- 全部耗时是**离线仿真**量级（首次计划求解约 4.7–10.9 s、preparation 约 4.9–11.0 s），不得称实时；
  注入延迟也不代表真机通信延迟。

## 11. 两处终审勘误（报告勘误，不是代码返修）

以下两处旧文档表述与冻结源码/当前策略不一致，本报告纠正。**不改冻结源码、不改版本常量、
不补历史身份、不重写旧数据**。

### 11.1 勘误一：退出码不能一概写成 “partial 返回 exit 1”

旧表述位置：`docs/experiments/design/r1d_timing_comparison.md`（行 85）「合法 timeout/error partial 保留并
返回 exit 1」；同文件行 110–116 的退出码表也把 worker 描述为「1=工程错误（合法 timeout/error partial
保留 exit 1 语义）」。这**不准确**，按冻结源码逐层说明：

- **worker**（`scripts/exp/_run_r1d_timing_episode.py:1156-1164` 的 `_completion_exit_code`）：
  `status ∈ {completed, timeout}` → **0**（合法 timeout 是已写 completion 的合法终态，不是退出码 1）；
  `status=error` 且 `failure_reason ∈ {input_mismatch, protocol_mismatch}` → **2**；
  其它 error → **1**（工程错误）。argparse 参数错误由 argparse 返回 2；
  已有 completion 时 worker 拒绝覆盖（不写伪成功）。
- **协调器**（`scripts/exp/run_r1d_timing_comparison.py`）：`--plan-only` 成功返回 **0**；
  输入/身份/摘要/expansion 等预检冲突返回 **2**（含已有 expansion 不一致、孤立 attempt 缺
  expansion/run 的零写入拒绝）；未预期异常返回 **1**（`:2713-2726`）；`--run` 结束时
  **整体 run 非 completed 返回 3**（`:2702-2710`，包括合法 timeout/error partial 的 attempt 被保留、
  run 记为 failed 的情形）。
- 因此：“合法 partial” 在 worker 层可以退出 0（timeout）或 1（error 工程错误），但到了协调器层
  只要整体 run 不是 completed 就是 3；`2`/`1`/`3` 分别对应不同层与不同含义，不能统一说成 “partial 返回 exit 1”。
- **退出码不能单独决定科学成败**：旧 v1 pilot 8 个 run 全部 exit 0，科学结论仍是 0/8
  `safe_complete_success`；本批 V2 协调器 exit 0 也只说明“执行/证据链成功”，科学结论由
  `evaluation.safe_complete_success` 与接触/停稳/安全/资源分项决定。要结合 `completion.json`
  （status、failure_reason、deadline、resource）、`process.json`（state、exit_code、timed_out、
  interrupted）与 `run.json`（status、counts）一起解释。

### 11.2 勘误二：版本标签不等于完整字节身份

旧表述位置：`docs/experiments/design/r1d_timing_comparison.md`（行 147–150）「工具变化必须提升版本，
不得沿用旧身份」；`scripts/exp/r1d_timing_contract.py`（行 975–983 的拒绝语）「当前工具文件字节与科学条件
记录不一致（工具已变化，必须升级 TOOL_VERSION 并重新展开）」。这是**绝对表述**，与同一工具链的
实际策略不一致：本次提取器重构后按设计保持 `TOOL_VERSION=r1d_timing_comparison_v5` 不变
（设计文档行 3–5 的策略原文；前序任务报告 `reports/B1.md:139-140` 同口径），工具身份改为
**完整字节闭包**（7 文件逐文件 sha256 的 `closure_sha256`，运行时用完整内容 deep equal 比对）来识别
“内部等价重构”。

- 结论：**版本标签（v5）是兼容/合同标签，不等于完整字节身份**；同一个 v5 不意味着工具字节相同，
  不同 v5 也可能只是内部等价重构。判断工具是否变化必须看 `tool_code.files` 的逐字节摘要与闭包 sha，
  不能只看 `TOOL_VERSION`。
- 本轮：工具字节从 plan-only 到最终提取未变（`b7fc673a…`），科学闭包未变（`3e56b335…`，dirty=false），
  因此 8 case 的科学身份可证；报告不据此改版本常量、不补历史身份、不重写旧数据。

## 12. 旧 0/8 `legacy_unprovable` 单列（不混合、不算改善）

旧 pilot 报告 `docs/experiments/reports/2026-12-05-r1d-timing-comparison-pilot.md`（行 3–8、53–59、150–159、233–239）：

- 8 个旧 run 由 **f6dd4da 之前的旧 v1 工具链**产生（未提交工作树），不是当前 v5 工具的真实运行证据；
- 旧身份只有 `tool_version`+manifest/expansion/协议 sha，**没有工具字节闭包**，按当前合同
  `identity_verified=legacy_unprovable`、`identity_consistent=null`，只能作历史运行证据；
- 旧科学结果 **0/8 `safe_complete_success`**；旧 `safety_pass=8/8`；旧接触 1 qualified+4 passive+3 miss；
  旧 4/4 pair 均观测到 jt 臂 buffer_fallback 与 stop 臂 policy_stop 的分歧。

本批（v5）同样得到 0/8 `safe_complete_success`，但**两者分母/身份/证据口径不同**：
旧 8 case 是 `legacy_unprovable` 历史数据，本批 8 case 是 v5 工具在 2f75bc4 上的真实数据。
本报告不把两组 0/8 混合成合并分母，不计算“改善率”，也不把“都是 0/8”解释为“策略无差异”；
4 pair 内可见的差异只有 §7 所列实际事实，不宣称总体赢家。

## 13. 规范应用与合规记录

| 规范/技能 | 本批落实（证据） |
|---|---|
| `AGENTS.md`、`docs/README.md`、`scripts/exp/README.md`、`scripts/extract/README.md` | 全程按事实来源/配置分层/安全边界执行；未改 `src/scripts/configs/assets/tests`，未新写脚本/框架，未改默认策略；离线仿真不提实时；报告数据来自固定 SHA（`docs` 报告与 `evidence/B1`）。 |
| `skills/experiment_design.md` | 复用既有 wrapper/run/extract 三层，不照搬旧 tmux/monkeypatch/多 worker 模板；真实 8 case **串行**运行，未并行、未 kill 会话；科学失败留分母，未重试挑成功；旧几何 hit/删失败分母规则未用于本实验（以原评价与 8 case 固定分母为准）。 |
| `skills/sim_run.md` | 环境/本树 C++ 扩展（在冻结 worktree 内构建，未跨树共享 .so）/模型加载一致；运行按动态库路径设置；不把离线耗时称实时；未采用旧“调权重/增大步数”排错建议。 |
| `skills/experiment_log.md` | 来源与日期、数据观察与研究判断分开；只读取所需路径变量，未输出无关秘密；按显式目录与固定分母统计，未用模糊列名或排除 `generation_failed`；**新报告不覆盖旧报告**（旧 pilot 报告原文未改）。 |
| `skills/file_management.md` | 正式报告与索引可达、过程记录不复制施工史；数据根与分析目录按 `experiment_data/` 规范；任务过程证据留在任务记录 `evidence/B1/`（`.workflow/` 与 `experiment_data/` 均不入库）。 |
| `/home/fxy/.agents/skills/using-superpowers/SKILL.md`、`executing-plans/SKILL.md` | 本会话内联执行计划（V1→V2→V3 台账），有限批次推进；DSH 完成全部实现/运行/测试/Git 操作；Codex 负责后续独立核验/审查，本报告不代替审查。 |
| `/home/fxy/.agents/skills/dsh-workflow/SKILL.md` 及 `references/git-identity.md`、`references/dsh-protocol.md` | 同一任务同一会话、本批全量规范随派发；身份按实际 worktree 配置与提交核实（`Nothing-ray` 邮箱与 GitHub 账户来源）；同一任务单分支单 worktree；B1 **不自动领取完整矩阵、不合 main、不 push、不接真机**；state/queue/review/plan 由 Codex 维护，本轮未改。 |
| `/home/fxy/.agents/skills/zoom-out/SKILL.md` | 仅在第三轮问题场景使用；本批首轮，无返修；未据此扩成代码重构任务。 |

其他合规事实：

- **codegraph**：冻结 worktree（及其上层）没有 `.codegraph/`；主树 `.codegraph/` 索引的是 main 脏树，
  不能当作本冻结树的图谱使用，因此**未宣称图谱可用**，改用 read/grep 按路径/内容检索；未自行创建索引。
- **队列/授权/hold**：`execution-authorization.json` 只授权本任务执行；其它 hold（`overnight-experiment-hold.json`）未解除；
  `state.yaml`/`queue.yaml`/`review.md`/`plan.md` 保持 Codex 维护状态，本批未改（写作前哈希已留证）。
- **只读保护**：主树用户改动（32 项）、前序 worktree、旧分支、旧数据、`evidence/Codex-start` 均只读；
  `plan.md` sha256 与派发一致（`e6b4fe5a…`）。
- **沙箱**：物理 worktree 位于会话 workspace 之外，创建/构建需要宿主一次性 `danger-full-access` 授权
  （已按审批流程执行）；未用其它方式绕过沙箱。
- **Git**：B1 未执行任何 commit/amend/merge/push/rebase；运行与提取期间 HEAD 不变（2f75bc4）。
  正式报告由后续 P 派发提交，parent 必须为 2f75bc4，tree 基点 40d53a46…；不在新 HEAD 重跑或重提同 campaign。

## 14. 限制与不可外推

- 仅 4 对 pilot 样本；不能宣布 JT/stop 总体赢家、不能外推命中率/成功率/显著性；
- 完整矩阵 208+6 未运行；未做 Windows/真机/实时验证；未验证不同 RDT/硬件延迟；
- 8/8 的 `overall_case_success=0` 是科学失败（settle/接触速度），不是工程失败；工程/证据链完整；
- 接触距离等 payload 物理细节（如 torque-burst-jt `contact_distance_m=-0.00814`）仅作事实记录，
  不在本报告中扩展解释为穿透/接触模型结论；
- 旧 pilot 数据 `legacy_unprovable` 不得升级为 v5 证据；本报告不补历史身份、不重写旧数据；
- 本报告是 B1 交付；R 轮以未提交候选交付集中审查（B1 不产生 commit），通过后由 P 批仅提交
  本报告与必要索引（parent 严格 2f75bc4，不重跑）。

## 15. 复现与证据

复现命令（cwd=`/home/fxy/.codex/worktrees/r1d-jt-pilot-validation-v1/Tennis_robot_mujoco_sim`，
先按 `AGENTS.md` 设置 `LD_LIBRARY_PATH`）：V1/V2/V3 命令见 §3.1–§3.3。`--plan-only` 对已有数据根重跑时，
冻结工具 `write_expansion`（`scripts/exp/run_r1d_timing_comparison.py:1301-1364`，既有文件分支 `:1343-1362`）
先复用既有 `expansion.json` 的 `generated_utc`，再与当前展开全文比较：**完全一致则复用既有 expansion
（不写、不拒绝、不产生新数据）；仅当科学身份/输入/工具字节等变化导致全文不一致时，才以 exit 2 拒绝覆盖**；
因此“重跑必然被拒绝”不成立。需注意：身份/输入/工具字节/`repo_commit` 漂移通常先被只读预检
（`_validate_existing_expansion`:1367-1477、`_validate_existing_run`:1480-1558、`_preflight_output`:1895-1977）
零写入拦为 exit 2，全文比较是第二道防线；“同身份”指在冻结 worktree、HEAD 仍为 2f75bc4、manifest/工具闭包/
科学闭包字节不变；从其它 HEAD/工作区重跑会先在 `:1401-1407` 因 `repo_commit` 不一致 exit 2（属条件拒绝，
不是无条件或字节必然拒绝）。本报告未重跑。
只读复核：`analysis-primary/` 四文件、`run.json`、`attempts.csv` 与 payload/process/completion 三件工件
均可用上述提取器/只读脚本复算；提取器复算确定性见 §3.4。

证据位置（任务记录，不入库）：
`/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/r1d-jt-pilot-validation-v1/evidence/B1/`
（`00-preflight`、`01-v1-plan-only`、`02-v2-run`、`03-v3-extract`、`04-post-run`、`05-seal`、`06-report`；
其中 `04-post-run/verification.txt` 为 343 项逐项核验，`attempt-facts.json` 为 8 case 全量事实，
`05-seal/campaign-files.sha256` 为数据根 310 文件逐文件哈希（清单本身 sha256 `85c06125…`，
52160 B，310 行，三列格式，本地存放不入库））。

## 16. 交付物与分支状态

- 本报告：`docs/experiments/reports/2026-12-05-r1d-jt-pilot-validation-v1.md`（R1/R2 集中审查期以
  **未提交工作树改动**交付，B1 不产生 commit）；
- 索引：`docs/experiments/README.md`、`docs/README.md` 增补/修订本报告与状态口径（同为审查期未提交改动）；
- 任务批报告/返回体：任务记录 `reports/B1.md`（R1/R2 返修分别另写 `reports/R1-fix.md`、`reports/R2-fix.md`，
  对应证据 `evidence/B1/`、`evidence/R1-fix/`、`evidence/R2-fix/`）；
- 数据：`experiment_data/r1d_jt_pilot_validation_v1/2f75bc4/campaign-0001/`（含 `analysis-primary/`；
  四文件完整 sha256 见 §3.3；数据根 310 文件封存清单 sha256 `85c06125…`，见 §3.3/§3.4）；
- 分支：`exp/r1d-jt-pilot-validation-v1`，R 轮审查时指向 2f75bc4（HEAD/tree 未被报告改动）；
  P 批提交后指向该报告提交；
- **入库形态（P 批）**：集中审查通过后，由 P 以 parent=`2f75bc4` 提交单个报告提交（含本报告与索引；
  tree 基点为 `40d53a46…`），不重跑/不重提本 campaign、不 amend 已验收工具提交。提交入库后本报告的
  运行身份仍是 2f75bc4 基点；本节“未提交/分支指向基点”只描述 R1 审查时点的交付形态，不是对工具能力
  或数据有效性的否定；
- 状态：等待集中审查（Codex 独立核验/审查）；未合 main、未 push、未接真机、未领取完整矩阵。
