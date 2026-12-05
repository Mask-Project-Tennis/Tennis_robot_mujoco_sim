# R1D JT/停止延迟对照 pilot 设计（JT 优先候选的公平配对验证）

**状态**: 工具/合同为 **v5**（统一证据模块 `scripts/exp/r1d_timing_evidence.py` 是唯一证据判定实现，
共享纯函数与常量在 `scripts/exp/r1d_timing_contract.py`，`TOOL_VERSION=r1d_timing_comparison_v5`；
B1 中提取器改为直接消费 `EvidenceReport`，工具字节闭包随之更新（工具身份仍按逐文件 sha 区分），`TOOL_VERSION` 保持 `v5`，CLI/CSV/JSON/退出码与提取语义不变）。
原 8 回合 pilot 由 **f6dd4da 之前的工具链**（v1 旧工具、未提交工作树）产生，执行结果见
[2026-12-05 R1D timing 对照 pilot 报告](../reports/2026-12-05-r1d-timing-comparison-pilot.md)；
当前工具/合同**尚未在真实回合上运行**，合同测试只证明工具行为，不是新的科学结论；**未验收**，
不构成默认策略变更 · **范围**: R1D 右臂、离线 MuJoCo 仿真 · **不影响**: `timing=None` 旧路径、
默认策略、现有冻结配置与安全阈值

## 目的

在既有 R1D 右臂 V12 管线（`src.sim.v12_episode.run_v12_episode` + `TimingExperimentSpec`）上，
用**同一观察窗口、同一协议、同一初态/seed/模式/物理/后端/延迟服务规则**，对既有两种耗尽策略
做小规模配对对照：

- `jt`：计划耗尽后沿用既有 JT 缓冲回退原语；
- `stop`：计划耗尽后锁存停止击球，只执行既有制动律至观察窗口结束。

本 pilot 回答三个工程问题，而不是给出控制策略胜负结论：

1. 现有 timing 设施能否完成**公平、可追溯、可恢复**的配对比较（工具正确性）；
2. 4 对样本中是否真实出现"首计划接纳 → 缓冲耗尽 → JT 回退 vs 停止锁存"的策略分歧
   （pilot 是否形成有效对照）；
3. 观察窗内真实物理接触、安全结果、资源截断和未完成项如何分布，是否足以支撑
   （或反对）扩大完整矩阵。

用户方向偏好 JT 只是研究优先级，**不是预设赢家**；本设计不据此调整参数或结论。
本设计当前对应 v5 统一证据工具/合同；报告中的 8 回合观测来自旧 v1 工具（f6dd4da 之前），
两者口径差异见报告「数据边界（先读）」与 §2.4 provenance。

## 基线与硬边界

- 固定 main 基点：`2ff34b4a1194ea1fc707ddf59062da2cba398c8d`（tree
  `b43b76e3ce8e18384433875cb2078b3e5c0e6944`，与已验收收口 `6c3fbcb` 生产内容一致）。
  本任务工具提交与 pilot 证据均从该基点派生；后续 main 变化不自动漂移。
- 不修改 R1D 权重/增益/模型/控制周期/有效期/求解预算/安全阈值，不放宽断言，不改
  `src/` 默认值；`timing=None` 旧路径与旧产物字节不变。唯一 `src/` 改动是
  `src/sim/sim_config.py` 的导入位置最小修正：把顶层 `load_robot_model` 导入移入
  `validate_simulation_inputs`，使纯配置解析（含 `--plan-only`）不因导入该模块加载
  MuJoCo；模型装配、校验语义、默认值、算法/物理/安全与 API 均不变。该修正经审查明确
  许可，并裁决不扩大为通用重构。
- 唯一回合入口为 `run_v12_episode(..., timing=TimingExperimentSpec(...), evaluation_protocol=...)`；
  配置解析、原评价与安全结论全部复用既有实现，实验工具**不重新计算评分/安全结论**。
- 全程离线仿真：不接真机、不上电、不发 DDS；性能为离线量级，**不得称实时**。

## 科学条件与 pilot 矩阵

固定：seed 42、W=`prepare_wait_s`=0、两模式（torque/position）、两策略（jt/stop）、
两延迟（burst/overrun）。`R = replan_interval × dt`、`H = total_horizon × dt`
均取自实际 resolved 配置（本基点两模式一致）：

| 量 | 值 | 来源 |
|---|---|---|
| dt | 0.005 s | resolved `dt` |
| replan_interval | 20 步 | resolved `mpc_config.replan_interval` |
| R | 0.1 s | 20 × 0.005 |
| total_horizon | 270 步 | resolved `mpc_config.total_horizon`（scenario mode override） |
| H | 1.35 s | 270 × 0.005 |
| D0 = 首响应延迟 | 0.2 s = 2R | `first_response_delay_s` |
| burst `Di` 循环 | [0.05, 0.05, 0.4] s | 0.5R、0.5R、4R |
| overrun `Di` 循环 | [2.7] s | 2H |
| 观察窗口 T | 500 控制步（2.5 s 仿真） | `configs/experiments/r1d_v12_tuning.yaml:evaluation_protocol.total_steps` |
| 每 case 资源预算 | 900 s 墙钟 | 同一协议 `timeout_s` |

2 模式 × 2 策略 × 2 延迟 = **8 case / 4 pair**，固定顺序
`torque-burst-jt, torque-burst-stop, torque-overrun-jt, torque-overrun-stop,
position-burst-jt, position-burst-stop, position-overrun-jt, position-overrun-stop`。

配对含义：同一 pair 的两臂共用 seed/模式/延迟/初态/物理/目标/协议/后端与延迟服务规则，
仅 `exhaustion_policy` 不同；两策略演化后的状态与计划允许不同。**不能**把执行结果 hash
纳入配对键。`W=0`、`D0=2R` 只制造初始等待，不保证产生耗尽或策略分歧。

基础输入：场景 `configs/scenarios/r1d_v12_active.yaml`（`common_physical` + 模式 overrides），
协议 `configs/experiments/r1d_v12_tuning.yaml:evaluation_protocol` 原值；不引入该文件的
T7 baseline 调参字段，不从 expected 冻结成绩反推输入。

## 工具结构与交付边界

| 文件 | 责任 |
|---|---|
| `scripts/exp/r1d_timing_contract.py` | 共享纯函数与常量单一来源：`TOOL_VERSION=r1d_timing_comparison_v5`；condition/case/expansion/completion schema、timing/process/工件角色/输入角色/expected backend/完成状态/配对事实等常量；单一 `scientific_condition` 派生 case/pair 身份；工具与科学代码字节闭包（工具身份闭包 7 文件）；执行身份与完整 resolved 配置校验；`payload_fact_evidence` 七项 payload 事实（canonical JSON 重算/绑定；物理顶层 hash 不可重算，只做 hash↔input 绑定与结构/条件绑定）。只依赖标准库，不加载仿真、不写文件。 |
| `scripts/exp/r1d_timing_evidence.py` | 本任务专用统一证据判定模块（唯一证据规则实现，不引入通用框架）：读取 attempt 目录的 case/completion/process/attempt_error/payload/snapshot manifest/run 记录，容错解析后产出 `EvidenceReport`：原始文档事实、`issues`（`missing`/`invalid`/`conflict`，带维度与精确字段代码）、按事实维度的三态检查（completion/process/artifacts/payload/consistency/identity/effect/overall）、七个 payload 事实、实际物理/场景/球初态事实、`status`/`identity_verified`/`overall_success`/`effect_observable`。权威语义：`completed` 是执行终态，原 `safe_complete_success` 是科学结果，证据可信度是第三维度，三者不混写；`missing` 记 unknown、明确冲突/错配记 invalid、legacy 只允许 `legacy_unprovable`；timeout/error 属合法 partial，不转换正常成功，也不要求科学成功。读取边界一次区分 absent/bad-shape/read-error/valid-object（数组/null/标量/坏 JSON 六类不崩溃，坏行 invalid 且 attempts/cases/pairs=8/8/4 分母保留，工件 OSError 不中断整表）；资源完整性按父 process/worker/deadline/wrapper 事实互证（矛盾记 `invalid`/`run.resource_complete` 冲突）；`completed` 恒要求完整 backend/输入/完整评价，非 `completed`（启动前截止耗尽 `run_attempted=false`、runner 异常 `run_attempted=true` 等未产出完整回合的终态）只要求基础终态身份/时钟/原因/`run_attempted` 与 process 终态清理，并核验已声明的证据（served/backend/input/evaluation 非 null 时）。 |
| `scripts/exp/run_r1d_timing_comparison.py` | 清单严格校验；纯配置展开 8 case/4 pair；冻结 **v5** 科学身份；`--plan-only`（不加载 MuJoCo/不运行模型，resolved `ball_physics` 保持完整非空）；`--run` 只读预检 + 串行执行与 resume；per-case attempt 目录；`run.json` 按 attempt 扁平追加记录（resume `skipped_resumed` 不带执行时钟/资源键）。执行/resume 只调用 `r1d_timing_evidence.evaluate_attempt_evidence`，把证据结论映射为“停批/记录/退出码/是否跳过”策略（冲突/身份/工件/payload 证据问题 exit 2/3；合法 timeout/error partial 保留并返回 exit 1；孤立 attempt 零写入拒绝）；完成证据门禁只调用 `_completion_gate_checks`，缺 timing schema/attempt_id/case_id/评价副本/后端/输入时执行 exit 3 停批、resume exit 2 零写入。 |
| `scripts/exp/_run_r1d_timing_episode.py` | 单回合 worker：回合前依次校验 identity/tool/science/resolved/protocol/四输入字节；执行参数只取自 condition；继承父进程线程环境并记录；在 import runner/writer 后、临调用前折算软截止；记录 6 个时钟边界；迟到/软超时保留 payload/轨迹/partial 与 `completion.json`；硬 timeout 仍取协议 900 s。artifact 记录使用 attempt 内相对路径。 |
| `scripts/extract/extract_r1d_timing_comparison.py` | 只读提取：`attempts.csv`（136 列）/`cases.csv`（20 列）/`pairs.csv`（36 列）/`completeness.json`；主分析固定 attempt-0000、全部 attempt 保留、失败/缺失入分母、retry 不替代首次失败；每个 attempt 只调用一次统一证据模块，按 `EvidenceReport` 映射 `status`/身份/缺失/冲突/overall/effect 与 pair 事实（身份/结构/资格/可观测并分列）；`all_jt` 与 `exhausted_jt` 分列、接触按 `contact_step` 精确对齐、legacy v1 只读且不可证明字段记 `legacy_unprovable`/unknown。 |
| `configs/experiments/r1d_timing_comparison.yaml` | 实验扰动与 pilot 选择（模式、策略、延迟、顺序、协议源与 sha256、derivation）；不覆盖控制/安全参数。manifest schema 仍为 `r1d_timing_comparison_v1`（文件格式版本），与工具/合同 schema `*_v2` 是两个层次，不得混称。 |
| `tests/test_r1d_timing_comparison.py` | 只测包装/身份/恢复/提取合同、统一证据判定、完成证据门禁、坏形状归一化与资源/父进程互证；真实 `episode_process` + 临时 fake worker 子进程贯通（不跑 MuJoCo 真实回合）。测试通过只证明合同行为成立，不构成科学结论，也不证明 v2–v5 真实数据已跑通。 |

### CLI

```bash
# 只展开清单（默认模式，不加载 MuJoCo；无 runtime monkeypatch；输出 8 case / 4 pair）
python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir results/r1d_timing_comparison_v1 --phase pilot --plan-only

# 真实 pilot（必须显式 --run；8 case 固定顺序串行，每 case 独立 worker）
python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir results/r1d_timing_comparison_v1 --phase pilot --run

# 只读提取与完整性/配对表（统一证据模块；输出目录必须显式指定；旧 analysis/ 保留、不覆盖）
python -m scripts.extract.extract_r1d_timing_comparison \
  --root results/r1d_timing_comparison_v1 \
  --output-dir results/r1d_timing_comparison_v1/analysis_r1fix
```

- 协调器退出码：`0`=成功/仅展开；`2`=manifest/身份/摘要校验失败（含“输出根存在
  attempt 目录但缺少 `expansion.json`/`run.json`”的孤立 attempt 预检，零写入拒绝）；
  `3`=尝试失败或缺少确认完成状态（含新 attempt `exit 0` 却无 `completion.json` 的工程异常：
  写 `attempt_error.json` 与 failed `run.json` 记录后停批；含 completion↔payload↔条件冲突，
  如评价/后端/四执行输入/球初态冲突）；`1`=其它工程错误。worker 退出码：`0`=completion
  已写（含 timeout）、`2`=输入/身份/配置/协议校验失败、`1`=工程错误（合法 timeout/error
  partial 保留 exit 1 语义、不写伪成功 completion）。
- attempt 目录保存 case 快照、`stdout/stderr`、`process.json`、`completion.json` 与既有
  v2 产物（存在才登记）；无 payload/未执行也必须在总表有行。
- resume 只跳过身份相同、终态完整、摘要可核验的 attempt（包括合法 timeout/error 科学
  失败），不自动重试；父进程终态必须严格（schema `r1d_tuning_process_v1`、
  `state="finished"`、`exit_code` 整数、`timed_out`/`interrupted` 布尔、`error` 键必须存在、
  `cleanup_error` 若有必须为 null、`finished_utc` 非空）；未知/活跃终态不再视为可恢复。
  重试必须显式 `--retry-case` + `--retry-reason`，新编号追加、旧文件不覆盖，且不替换首次
  attempt 的主分析地位。
- completion 工件角色与 attempt 内规范路径唯一绑定
  （payload=`v12_episode/v12_episode.json`、trajectory=`v12_episode/v12_episode.npz`、
  snapshot=`v12_episode/snapshot/manifest.json`），摘要/大小/重复/未知角色一律拒绝；
  `completed` 要求 `status=ok` 且 `execution_outcome=completed`，`timeout`/`error` 不强制
  （迟到但完整的 payload 允许），并校验 payload 的 `schema=v12_episode_v2`、
  status/execution_outcome、`timing_report.spec` 四键、evaluation、
  `physics_identity.available` 且 hash==`input_sha256.effective_physics`、8 个输入角色、
  `assets.digest==input_sha256.assets`、ball_initial 向量。

## 科学身份冻结（contract schema v2；工具当前 v5）

每个 case 的 `scientific_condition`（schema `r1d_timing_condition_v2`）包含：schema、
`tool_version`、comparison_id/phase/subset/replicate_id、mode/policy/delay_profile、seed、
场景路径与 sha256、四类任务输入文件 sha256（`robot_profile`/`runtime`/`racket`/`task`）、
`config_inputs`、**完整 resolved 科学配置**（路径中性化，`ball_physics` 必须为非空映射，
不得置 null）、config_summary、timing 合同、延迟 derivation、协议源与协议 sha256、
期望后端三层四键事实、`tool_code` 字节闭包与 `science_code` git 身份。

- `case_key = "case:" + sha256(canonical_json(condition))`；
  `pair_key = "pair:" + sha256(canonical_json(pair_condition))`，其中 `pair_condition`
  只去掉 `policy` 及由其派生的 `timing.exhaustion_policy`；case 文档中的 key/identity
  全部由 condition 冗余派生，禁止手写人类标签充当身份。
- **tool_code 字节闭包**：记录 `TOOL_VERSION` 与 7 个工具身份文件（`TOOL_FILES` 5 个工具
  脚本（含 `r1d_timing_evidence.py`）+ `TOOL_DEPENDENCY_FILES` 的
  `scripts/exp/episode_process.py`、`scripts/exp/r1d_tuning_schema.py`）的相对路径/字节
  sha256/size 清单及其闭包 sha256；工具变化必须提升版本，不得沿用旧身份。运行期依赖漂移
  同样被 `verify_execution_identity` 拒绝（`tool_code` 不一致）。
- **science_code**：记录 repo commit/tree、闭包根的 git blob 摘要、dirty 标记与
  dirty 路径；科学代码为脏时拒绝运行，不写"运行时重建"的哈希。
- 身份哈希排除输出目录、绝对 checkout 前缀、时戳等运输元数据。
- worker 在创建任何回合产物前，用当前工具闭包/科学闭包/场景与四输入字节/完整 resolved
  配置/协议 sha256 反查 condition；不匹配即拒绝（退出码 2），执行参数只从 condition
  派生，不允许顶层输入与签名条件漂移。
- manifest 文件 schema 仍为 `r1d_timing_comparison_v1`（冻结清单格式版本）；工具与
  condition/case/expansion/completion 合同 schema 为 `*_v2`。两者是不同层次，文档不得
  把“manifest schema v1”误读成“工具仍是 v1”，也不得把 v2 合同回写成 v1 已验收。

后端三层事实不得混称：resolved `solver_backend=auto`、R1D 适配器实际请求
`python`、实际运行必须为 `python-fd` 且 `finite_difference=true`；本 design 与
报告分别记录三层。任何不同后端不得纳入配对，须停止后续 case。

`--plan-only` 与“不加载 MuJoCo”：`src/sim/sim_config.py` 的最小惰性导入修正
（`load_robot_model` 仅在 `validate_simulation_inputs` 内导入），使协调器纯配置解析不触发
MuJoCo；同时 `resolved_config["ball_physics"]` 保持完整非空，plan-only 与真实运行解析
同一份配置。测试断言 plan-only 展开后 `mujoco` 未进入 `sys.modules`、未运行模型。
该修正只移动 import 边界，不改模型装配/默认值/算法/物理/安全。

legacy 追溯（**不可升级**）：原 pilot 8 回合由 **v1 工具**
（`TOOL_VERSION=r1d_timing_comparison_v1`）产生，运行时工具未提交
（`run.json#repo_commit=2ff34b4` 是科学代码基点，工具当时为工作树未提交状态），
父线程环境无记录。按当前合同，其 `identity_verified=legacy_unprovable`、
`identity_consistent=null`，`overall_case_success` 与 `jt_effect_observable` 均为
unknown，pair 的 `pair_identity_match=legacy_unprovable`。以上只能作为“历史运行证据
不足”说明，不得升级为已验收，也不得篡改原 identity 或伪造运行时 hash；不重跑替换
首次结果。

## 执行、时限与资源语义

- **执行身份校验**：worker 启动后、调用回合前，依次核对 case 文档（合同校验）、
  工具/科学闭包与 dirty 标记、场景与四类输入字节、完整 resolved 配置、协议 sha256；
  任何不一致拒绝执行且不产生 v12 产物。执行参数（robot/runtime/racket 配置、
  mode overrides、position_mode、serve box、球速、seed）只从 condition 派生。
- **线程环境**：不调用 `episode_environment` 强制
  `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`；worker 继承父进程环境原样运行，仅在
  `PYTHONPATH` 缺工作树根时局部补充；父/worker 的线程变量与可用环境证据写入
  `run.json`、`completion.json.metadata`。原 pilot 是旧工具强制线程=1 的运行，原父进程
  值无证据，只能记 unknown，不能声称完全遵循计划。
- 时限只从协议读取（当前 900 s），不新增接口；硬 timeout 仍为协议 900 s，**不新增
  `hard=soft+宽限`**。协调器启动 worker 前记录单调时刻 `t0`，传绝对软截止
  `t0 + budget`；worker 在 **import runner/writer 之后、临调用回合前**再用当前单调
  时刻折算剩余秒数（导入耗时不再被重新赠送），非正数直接写 timeout、不调用回合、
  不重赠预算。
- 记录 6 个单调时钟边界：case 加载、准备完成、回合入口、回合出口、payload 落盘、
  completion 完成时刻；软截止超出时仍尝试落盘，迟到/软超时保留已有的 payload、
  轨迹与 partial 证据，不丢弃既有 result。
- 虚拟时间（W/D0/Di）不 sleep、不用真实计算耗时抵扣；真实进程耗时与资源超时分表。
- 资源事实分列：协调器端到端、`process.wall_time_s`（通用进程工具口径，含前置准备）、
  worker 端到端、`wrapper_wall_s`（父进程包装器；写盘/清理越过软截止时据此判定资源
  不完整）、`timing_report.wall_time_s`（主段后、恢复前采样，**不是完整回合耗时**）、
  `deadline_exceeded`。启动/清理开销可使端到端超过软截止预算，不能宣称严格 900 s
  杀净；迟到但完整的 payload 保留、`resource_complete` 记 false、不计整体成功。
- 取消/timeout 复用既有进程树清理与 `ProcessRegistry`；清理未确认则停止后续启动。
  无新定时线程/第二进程管理器/信号矩阵。
- **completion 严格性**：工件 role 与 attempt 内规范路径唯一绑定
  （payload=`v12_episode/v12_episode.json`、trajectory=`v12_episode/v12_episode.npz`、
  snapshot=`v12_episode/snapshot/manifest.json`），摘要/大小/重复/未知角色拒绝；读取
  payload 校验 `schema=v12_episode_v2`、status/execution_outcome、`timing_report.spec`
  四键、evaluation、`physics_identity.available` 且 hash==`input_sha256.effective_physics`、
  8 个输入角色、`assets.digest==input_sha256.assets`、ball_initial 向量。`completed`
  要求 `status=ok` 且 `execution_outcome=completed`；timeout/error 不强制（迟到仍允许
  完整 payload）。提取器侧对同一批事实严格：缺必需证据记 unknown（空，不成功），
  明确冲突/错配/哈希不符记 invalid（0），两者不混用。completion 与 payload/条件的评价
  四项（`safe_complete_success`/`contact_success`/`status`/`failure_reason`）、
  `served`/`contact_outcome`、后端四键（requested/effective/solver_backend/
  finite_difference）与四执行输入必须互证；`completed` 要求
  `evaluation.safe_complete_success` 为真实 bool，且 payload 7 项事实
  （`payload_fact_evidence`）无 mismatch、无 missing。
- **父进程终态与恢复门禁**：父进程终态严格校验 schema `r1d_tuning_process_v1`、
  `state="finished"`、`exit_code` 整数、`timed_out`/`interrupted` 布尔、`error` 键必须
  存在、`cleanup_error` 若有必须为 null、`finished_utc` 非空；`completed` 要求
  `exit_code==0` 且非超时/中断。未知/活跃终态不再可恢复；缺
  `expansion.json`/`run.json` 但存在孤立 attempt 时零写入 `exit 2`；新 attempt `exit 0`
  却无 `completion.json` 记工程异常（写 `attempt_error.json` + failed `run.json` 记录后
  `exit 3` 停止后续 case）；合法 timeout/error 科学失败仍可续跑并跳过。终态校验由
  `_process_terminal_problem` 同时用于新 attempt 与 resume（`_validate_attempt_evidence`），
  `error` 键必须为 null 或 str、`cleanup_error` 非空即问题、`finished_utc` 非空；
  resume 跳过前重新核验 payload 事实与工件摘要。

## 提取合同（CSV 136/20/36 列）

- CSV 形状固定：`attempts.csv` 136 列 × 每实际 attempt 一行；`cases.csv` 20 列 ×
  8 行（未执行 case 也保留）；`pairs.csv` 36 列 × 4 行（任一侧缺失也保留）。
  JSON 中未知为 null，CSV 为空格 + `missing_fields`/`reason`，不把未知写成 0/False。
- 主分析固定 attempt-0000（`attempt_id==0`）：重试只追加 `retry_attempt_ids`，
  绝不提升、不做 latest/best-of；主分析缺失或损坏时主字段 unknown/invalid，
  8 case/4 pair 分母恒定。
- **生产 `run.json` 扁平记录**：每 attempt 一条含 `case_id`+`attempt_id` 的记录，
  提取器按 `(case_id, attempt_id)` 索引，不再依赖“每 case 一条计数记录”的旧假设；
  resume 追加的 `skipped_resumed` 不带执行时钟/资源键；同一 `(case_id, attempt_id)` 出现
  多执行记录时记 `invalid`（不静默取一条）。
- **摘要与身份核验**：逐 attempt 校验 `completion.artifacts` 记录的**角色/规范路径**
  （见执行合同）、路径/大小/sha256 与实际文件逐字节相符；核对 `run.json` 记录与
  completion 的 `completion_sha256`（identity 组件 `run.completion_sha256_match`）；
  重算 case/condition 身份；核对 timing schema/spec；核对 backend 三层四键；核对四类
  输入 sha256、assets/physics_identity 与球初态（identity 组件 `payload.physics_facts`）；
  核对 completion 与 payload 的 status/served/评分字段冲突。任何冲突标 `status=invalid`，
  把两处原始值写进 `reason` 与对应列，不选“较好来源”；失败/timeout 也核可得身份。
  缺必需证据记 unknown（空，不得当成功），明确冲突/错配/哈希不符记 invalid（0），
  两类不混用。
- `overall_attempt_success` 是联合完整性列：只有 served、`stop.observation_complete`、
  `sampling_complete`、`evaluation.safe_complete_success`、`timed_stop` 规划错误、
  `record_errors`、父进程终态清理、`resource_complete` 逐项为真才记 1；明确失败记 0；
  缺证据/未知记空（三态）。它只是完整性筛选列，不替代原评分。
  `stop.timed_out`/`cancelled`/`unsafe=True` 使整体成功为 0，`process.error` 非空为 0；
  payload 关键字段缺失记 unknown（空）。
- **实际物理事实自洽**：除声明摘要外，还比较实际物理事实——physics hash、
  assets digest、model/assets/scene_snapshot sha、ball_initial 向量；pairs 对两侧实际
  事实（同一 pair 除 policy 外应一致）比较，不一致时 `pair_identity_match=false`、
  `pair_structure_match=0`、`pair_analysis_eligible=0`。JT effect 可观察以
  identity/eligible/证据有效性门禁，**不要求** `safe_complete_success=true`。
- `contact_outcome` 保留 `qualified/not_qualified/unknown`；接触分类只取
  `timing_report.contact_outcome`，接触来源按 `contact_step` 与 controls 精确对齐
  （`contact_control_alignment`），不拿原 `contact_success` 替换 unknown。
  **接触合格 ≠ 完整成功**：接触合格可以为 true 而 `overall_attempt_success` 为 0；
  `not_qualified` 不等于未接触（可能是 passive 接触）。
- 停止事实分栏：`timing_report.stop`、`planning_terminal`、`timed_stop`、原评价
  `evaluation.settle.ok` 与 `evaluation.safety` 各自原义存储，不互相覆盖；规划停止、
  执行停止、观察完整、停稳是四个独立事实。`evaluation.settle.ok` 是 20 步窗口判定，
  metrics 的 max 是全程最大值，两者不是同一层次。
- **all_jt**：原样导出现有 `timing_report.jt`（所有 `jt` 与 `buffer_fallback` 来源的
  累计/最长连续段），不改称耗尽救场；以 `jt_*_all` 显式列出，旧列位置保留。
- **exhausted_jt**：只从 `timing_report.controls` 中 `control_source=="buffer_fallback"`
  且 `plan_id` 属于已接纳（decision=applied）计划、`physical_step` 可定位的执行记录
  派生；秒数 = 步数 × 该 case `dt`；连续段按 `physical_step` 相邻核验；不另写控制状态。
  `startup_hold`、正常远段 `jt`、`k_hit` 归零后的 hold 均不能硬判耗尽；无法归因的
  fallback 步数单列 `jt_unattributed_steps`，对应秒数保持 unknown（不得当 0）；
  controls 的 `physical_step` 必须为整数且严格递增，否则该 attempt 归因记
  `invalid_controls`。**all_jt 与 exhausted_jt 数值相等不等于概念等价**。
- **pairs**：每个预定 pair 一行；`pair_identity_match`/`pair_structure_match`/
  `pair_analysis_eligible`/`jt_effect_observable` 均为三态（1/0/unknown）。另做两侧
  实际物理事实比较，不一致时 `pair_identity_match=false`、
  `pair_structure_match=0`、`pair_analysis_eligible=0`，并把差异（如
  `pair_actual_facts_mismatch(.physics_identity_hash)`）写入 `missing_fields`/原因。
  `pair_analysis_eligible` 三态取值为不适格 `"0"`、不可判 `""`。
  legacy v1 数据 `pair_identity_match=legacy_unprovable`、`pair_structure_match=1`
  （结构可对齐）、`jt_effect_observable` unknown；不得把结构对齐写成身份已验证。
- 字段缺失与 `null`/`false`/`0` 严格区分：CSV unknown 用空单元格 + `missing_fields`，
  JSON 保持 null；不把未知写成 0。

## 复用与新增责任（不复制控制/评分/进程/存储）

| 实际复用 | 用法 |
|---|---|
| `src.sim.configuration.resolve_v12_config` + `scripts.exp.r1d_tuning_candidates.resolve_mode_config` 的选项映射 | 两模式纯配置解析（Namespace + explicit_options） |
| `src.sim.episode.evaluation_protocol.parse_protocol_strict` / `EvaluationProtocol` | 协议解析、严格校验、sha256 |
| `src.ilqt.plan_timing.TimingExperimentSpec` | W/D0/Di/policy 合同与校验 |
| `src.sim.v12_episode.run_v12_episode` | 唯一回合入口（timing + evaluation_protocol） |
| `src.sim.artifacts.snapshot.write_episode_artifacts_with_projection` | 既有 v2 产物落盘 |
| `scripts.exp.episode_process.run_episode_subprocess` / `ProcessRegistry` | 子进程树、硬超时、取消、清理、`process.json`；**不调用** `episode_environment`（线程=1 的旧调参常量不适用于本实验） |
| `scripts.exp.r1d_tuning_schema.atomic_write_json` 等原子写 | attempt 内 JSON/completion 原子写 |
| `scripts.extract.paired_analysis` 的配对表行形态（描述性计数，不引入 bootstrap/显著性平台） | pairs 表语义参考 |

| 新增/改动 | 用法 |
|---|---|
| `scripts/exp/r1d_timing_contract.py`（共享纯函数模块） | 三脚本共用的唯一 schema/身份派生/执行校验/线程环境实现；在本任务 3 脚本内消除重复，不新增通用框架或兼容包 |
| `scripts/exp/r1d_timing_evidence.py`（统一证据模块） | 协调器与提取器共用的唯一证据判定实现（唯一事实来源），不加载仿真、不写 attempt 产物 |
| `src/sim/sim_config.py`（5 行级最小惰性导入修正） | 顶层 `load_robot_model` 导入移入 `validate_simulation_inputs`，满足 plan-only 不加载 MuJoCo；不改默认/算法/物理/安全/API |

新增责任仅限：共享合同纯函数、清单校验与展开、身份冻结与恢复门禁、单回合 worker 的
预算折算与 completion、只读提取映射/配对/完整性、最小惰性导入修正、CLI 与文档；
**没有**实现控制器、评分器、信号/进程树清理、调度数据库或第二套产物框架。不把
“新增实验功能”写成代码净减，也不以行数变化充当技术债减少（审查已明确“薄工具不是
行数指标”，关键是消除重复 schema/校验）。

## 验证与执行门禁

合同回归与静态检查（命令为当前口径，具体数量以命令输出为准）：

```bash
python -m pytest tests/test_r1d_timing_comparison.py -q
python -m pytest tests/test_r1d_timing_comparison.py \
  tests/test_r1d_tuning_process_lifecycle.py tests/test_r1d_tuning_process_cleanup.py \
  tests/test_plan_timing.py tests/test_timing_r1_regressions.py -q -rs
ruff check scripts/exp/r1d_timing_contract.py scripts/exp/r1d_timing_evidence.py \
  scripts/exp/run_r1d_timing_comparison.py scripts/exp/_run_r1d_timing_episode.py \
  scripts/extract/extract_r1d_timing_comparison.py tests/test_r1d_timing_comparison.py
```

- 合同测试覆盖：8 case/4 pair 展开、身份闭包与执行门禁、剩余预算折算、失败/缺失入
  分母、重试不替换首次失败、JT 归因、unknown 字段、plan-only 不加载 MuJoCo、父线程
  环境继承、软超时保留 payload、pairs 三态，以及真实 `episode_process` 子进程贯通
  （不跑 MuJoCo 真实回合）。
- `--plan-only` 输出 8 case/4 pair，只写 `expansion.json`；测试断言展开后 `mujoco`
  未进入 `sys.modules`、未运行模型（惰性导入修正后仍不加载 MuJoCo）。
- 执行前身份/后端/配置/输入哈希与固定基点解析一致，才允许显式 `--run`。
- 旧 pilot 只读重提（命令见 CLI 最后一条）：attempts 8、cases 8、pairs 4、invalid 0，
  `legacy_unprovable` 口径不变；原始 314 个文件 sha256 复验一致（sealed 314 / missing 0 /
  mismatched 0 / 146098944 B），旧 `analysis/` 与原始数据均未覆盖。
- **历史证据事故（只保留指向，不重复维护）**：证据规则覆盖/双实现事故与探针文件覆盖
  事故（含 `evidence/R1-fix/probe_replay.json` 被覆盖、原封存 sha256 失配、未伪造复原、
  原始 pilot 未受影响）统一维护在
  [pilot 报告 §11.3](../reports/2026-12-05-r1d-timing-comparison-pilot.md#113-历史证据事故记录保留)；
  本设计页不再重复逐轮叙述。

## 审查裁决/不修项

- `completion.json.artifacts` 的 **3 个角色**不是缺陷：批准计划未规定必须有第 4 个
  角色，不得伪造第四份；文档按实际角色描述。
- **不要求独立 `identity_match` 列**：身份不一致标记 `invalid`/unknown 并写原因，
  已足以满足核对；不新增冗余列。
- **不新增 `hard=soft+宽限`**：硬 timeout 保持协议 900 s，与软截止的差异按
  `wrapper_wall_s`/`resource_complete` 如实记录，不扩大监护边界。
- **不统一历史命名**：legacy v1 字段/目录命名保留，当前合同只做只读识别与显式标注，
  不改写原文件。
- **不改首请求 `identity_sha256=null` 的历史行为**：原 v1 工件该字段缺失按原样保留，
  不补造。
- 原 pilot **不重跑**、不篡改原 identity、不伪造运行时 hash；线程环境无证据处记
  unknown，历史运行只能标“证据不足”。
- “薄工具不是行数指标”：只在本任务脚本内用共享纯函数/统一证据模块消除重复
  schema/校验，不新增通用框架或一组兼容包。
- 历次工具合同返修均**不**给旧 v1 数据升级身份、**不**重跑真实 pilot、**不**新增
  attempt；CSV 列数保持 136/20/36、manifest schema 保持 v1、不自行宣布验收。

## 限制与后续决策

- 只有 4 对样本，**不能**据此宣布总体赢家、命中率结论或真机实时能力；即使全部未触发
  策略分歧，也只能得出“pilot 未区分策略/工具可用”的结论，不能支持扩大矩阵的胜负假说；
  本 pilot 实际 4/4 pair 观测到分歧，仍不构成统计结论。
- 仅离线仿真、Linux x86_64、Python FD；Windows 原生路径、硬件/DDS 未验证。
- **当前合同没有真实数据**：原 8 回合是 v1 旧工具工件，只读重提只验证提取器合同
  （legacy 字段为 `legacy_unprovable`/unknown）；当前 v5 工具未在真实回合运行；在获得
  新授权并跑出真实 attempt 前，不得宣称已验收。
- 未运行后继完整矩阵（208+6）：需另行授权与新决策（确认/开发集划分、种子数与延迟
  条件扩展、每 case 时长与总成本、策略分歧统计量、停止语义判定、资源/并发上限、
  是否保留 `unknown` 分母）；本设计不运行、不修改其后继状态。
- 未做统计检验/显著性平台、实时性、实机/真机验证；结果只描述本 pilot 观测。

## 参考

- 计划：`.workflow/r1d-jt-delay-comparison-v1/plan.md`（revision 3，sha256
  `02b88d0529d7a2573f93c3b28604457ffe60425cd6fa676c7b43be73dcb23d7b`）
- 原 timing 语义设计：[r1d_timing_simulation.md](r1d_timing_simulation.md)
- pilot 报告：[2026-12-05-r1d-timing-comparison-pilot.md](../reports/2026-12-05-r1d-timing-comparison-pilot.md)
- 历史审查与过程证据：`.workflow/r1d-jt-delay-comparison-v1/review.md`、
  `.workflow/r1d-jt-delay-comparison-v1/evidence/`（含原始 314 文件哈希封存、只读重提
  diff、探针与保护校验；任务记录不随仓库分发）
- 证据根（git-ignored）：`.worktrees/r1d-jt-delay-comparison-v1/results/r1d_timing_comparison_v1/`；
  只读重提输出在 `analysis_r1fix/`，旧 `analysis/` 保留
