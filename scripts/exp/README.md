# scripts/exp — 批量实验与论文 smoke 编排

## 何时读

- 新增/运行批量实验（参数矩阵、worker、断点续跑）时。
- 改 R1D 论文 smoke 的 manifest、任务身份、续跑或产物聚合时。
- 需要区分“包装脚本 / 运行器 / 提取器”三层职责时。

## 职责

| 路径 | 职责 |
|------|------|
| `paper_smoke/` | R1D 论文 smoke：manifest、task spec、身份指纹、续跑、产物、catalog、CLI |
| `run_r1d_paper_smoke.py` | paper smoke 兼容入口（委托 `paper_smoke.cli`） |
| `r1d_tuning_schema.py` | T7 调参 T0：任务身份/载荷摘要（`r1d_tuning_task_v2` 六字段 / `r1d_tuning_task_v3` 八字段）、候选/case/task/attempt schema、预检 |
| `r1d_tuning_candidates.py` | T7 调参 T0：候选生成纯入口（`generate_candidates`），供物化/门禁复用，不写文件 |
| `r1d_tuning_cases.py` | T7 调参 T0：case/task 与阶段物化（同 content_sha256 幂等、不同拒绝覆盖）、上游 decision 消费与预检；候选由 `r1d_tuning_candidates.py` 生成 |
| `tuning_evidence/` | T7 调参 T1 深模块：证据 codec/store、attempt 验证、规范结果行、阶段 canonical 行 |
| `r1d_tuning_evidence.py` | 证据模块兼容 facade（33 项同对象重导出；实现已拆到 `tuning_evidence/`） |
| `tuning_gates/` | T7 调参 T1 深模块：阶段闭合/决策、冻结身份、阶段启动门禁（实现） |
| `r1d_tuning_gates.py` | 门禁模块兼容 facade（24 项公开名与 5 个受支持内部入口同对象转发；实现已拆到 `tuning_gates/`） |
| `_run_r1d_tuning_episode.py` | T7 调参 T1：单 task/attempt 子进程入口（输入校验 + 评价证据 + v2 产物 + 产物） |
| `run_r1d_tuning.py` | T7 调参 T2：有界多 worker 调度、协调器锁、resume、journal/CSV/catalog、不可变 run 记录 |
| `tuning_replay.py` | T7 调参 T3：只读离线回放（`--attempt-dir`），消费 attempt 内 v2 产物从保存配置/模型闭包重建，不重跑回合、不写 attempt |
| `episode_process.py` | T7 调参 T2：子进程组/Windows Job Object 与启动闸门、超时、process.json、统一 attempt resolution；Windows 合同见下文 §T2 子进程监督 |
| `batch_runner.py` | 通用批量运行器（子进程、UTF-8 日志、断点） |
| `run_catalog.py` | 实验/运行目录登记（主代理维护） |
| `run_rm65_joint_bandwidth.py` | RM65 单关节带宽批量实验正式入口（J2b）：一份 `mode="batch"` 的 `RunContext`、运行目录/清单、`results.csv` 与汇总图 |
| `run_exp17_joint_bandwidth.py` | 旧批处理入口兼容 facade：既有名字同对象转发到 `run_rm65_joint_bandwidth`，`main()` 委托执行，不再写 `experiment_data/` |
| `_run_expN_*.py` | 单实验包装：monkey-patch 约束 → 构造 `sys.argv` → 调主脚本 |
| `run_expN_batch.py` | 参数矩阵遍历 + 子进程 + 日志 |
| 其余 `exp9`–`exp16` 脚本 | 既有实验设施，保留兼容 |

## 深子包与兼容 facade

R1D 论文 smoke 已拆为深子包，旧模块路径保留兼容 facade（同一对象，不复制实现）：

| 关注点 | 推荐入口 | 兼容路径 |
|---|---|---|
| 论文 smoke | `scripts.exp.paper_smoke` | `scripts.exp.run_r1d_paper_smoke` |
| T7 调参证据 | `scripts.exp.tuning_evidence` | `scripts.exp.r1d_tuning_evidence` |
| T7 调参门禁 | `scripts.exp.tuning_gates` | `scripts.exp.r1d_tuning_gates` |

- 新代码优先 import `scripts.exp.paper_smoke`；改 `run_r1d_paper_smoke.py` 时必须转发到同一对象，禁止第二份 manifest 解析/任务身份实现。
- T7 证据代码优先 import `scripts.exp.tuning_evidence`；改 `r1d_tuning_evidence.py` 时必须转发到同一对象，禁止第二份证据编解码/结果行实现。详见 [tuning_evidence/README.md](tuning_evidence/README.md)。
- T7 门禁代码优先 import `scripts.exp.tuning_gates`；改 `r1d_tuning_gates.py` 时必须转发到同一对象，禁止第二份闭包/决策/冻结实现；身份/环境/候选清单三类 patch 经旧 facade 保持有效。详见 [tuning_gates/README.md](tuning_gates/README.md)。
- 依赖方向：`types ← 实现模块 ← facade`；`src/` 不得 import `scripts/`；import 期不得加载模型/启动仿真/写文件。
- 完整规则见根 `AGENTS.md`「可维护性子包」，模块职责见 `paper_smoke/README.md`、`tuning_evidence/README.md`、`tuning_gates/README.md`。

## 稳定入口

```bash
# 旧入口（推荐给脚本/文档）
python scripts/exp/run_r1d_paper_smoke.py \
  --manifest configs/experiments/r1d_paper_smoke.yaml \
  --output experiment_data/r1d_v12_parity/paper_smoke

# 新入口（等价）
python -m scripts.exp.paper_smoke.cli --help
```

```python
from scripts.exp.paper_smoke import (
    ManifestError,
    build_specs_from_manifest,
    load_manifest,
    resolve_manifest,
    validate_manifest,
)
from scripts.exp.paper_smoke.cli import main
```

- 以上名字在旧/新入口为同一对象；不要复制第二份 manifest 解析。
- `batch_runner.py` / `run_catalog.py` 属主代理独占，改前先确认调用方。

## 单关节跟踪批量实验（J2b）

`run_rm65_joint_bandwidth.py` 是 RM65 单关节带宽批量实验的正式入口；`run_exp17_joint_bandwidth.py`
保留为兼容 facade（既有常量/`CutoffEstimate`/全部帮助函数的同对象重导出，旧 `main()` 读取自身模块
全局后委托新实现，monkeypatch 接缝不变）。两个入口共用同一参数解析，`--experiment-config` 在旧入口
同样生效：旧默认参数集与旧模块全局仅作为“默认层”，优先级“内置默认 < 默认层 < YAML 文件 < 显式 CLI”。

```bash
PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python
MPLBACKEND=Agg MUJOCO_GL=egl $PY scripts/exp/run_rm65_joint_bandwidth.py \
    --backend fake --joints 0 --frequencies "0.5,1.0" --duration 0.5 \
    --output-dir /tmp/jt_batch_demo
```

- 默认参数在 `configs/experiments/rm65_joint_bandwidth.yaml`（sim、关节 0–5、频率
  `0.2/0.5/1/2/3/5/8/12` Hz、幅值 0.1 rad、时长 3 s、`dt=DT`、speed 1.0、输出
  `results/rm65_joint_bandwidth`）；优先级“内置默认 < YAML < 显式 CLI”，未知键拒绝，
  `SUPPRESS`/`None` 的未提供项不覆盖文件值。批量只接受 sim/fake。
- 分析配置只来自 YAML：先加载 J2a `AnalysisConfig.from_yaml()` 的唯一默认，再叠加显式字段并重新
  校验；不复制第二套默认数字。波形合法性仍委托 J1 `build_sweep_plan`。
- 一次运行共用一份 `mode="batch"` 的 `RunContext`，运行根为
  `<output_root>/<run_id>/`，内含 `config.json`、`manifest.json`、`results.csv`、`figures/`
  （`all_joints_bode.png`、`bandwidth_summary.png`，仅 `save_png=True`）以及各点/扫频身份目录；
  历史 `experiment_data/exp17_joint_bandwidth` 与 V12 exp17a–i 不再写入。
- 清单严格记录有效配置、完整执行计划、`code_sha`/`code_dirty` 与失败/中止状态；保存开关与单次 CLI
  一致（NPZ/CSV/PNG 独立），全关仍保留配置/清单/指标 JSON。完整合同见
  [`src/joint_test/README.md` §运行产物与有效配置追溯](../../src/joint_test/README.md#运行产物与有效配置追溯j2b)。
## R1D T7 调参（T0–T4）

> 仅用于 `docs/experiments/design/r1d_v12_parallel_tuning.md` 的仿真参数研究；
> 不修改 `experiment_data/exp*`、T7 冻结配置或 paper。正式 campaign 必须先生成
> `experiment_data/r1d_v12_tuning/<campaign_id>/`，并完成 P0 gate。

```bash
# 1) 显式准备前置（本入口任何模式都不会自动生成任务清单）：
#    把 paths.root 指向全新临时目录后调用既有 materialize_campaign（可重复执行；
#    同一 content_sha256 幂等复用，已存在且内容不同拒绝覆盖）。P1+ 需先有 P0 冻结，
#    冻结路径来自 campaign.paths["reports"]（默认 reports/freeze.json）。
python -c "import dataclasses; from pathlib import Path; \
from scripts.exp.r1d_tuning_schema import load_campaign; \
from scripts.exp.r1d_tuning_cases import materialize_campaign; \
base = load_campaign(Path('configs/experiments/r1d_v12_tuning.yaml')); \
campaign = dataclasses.replace(base, paths={**base.paths, 'root': '/tmp/r1d_tuning_prepare'}); \
materialize_campaign(campaign, 'P0')"

# 2) 只校验（配置/门禁/任务清单；不生成任务清单、不启动 worker）：
#    tasks/<phase>.jsonl 缺失时直接报错并指向第 1 步的安全准备方式。
python scripts/exp/run_r1d_tuning.py \
  --config /tmp/r1d_tuning_prepare/<campaign_id>/config.yaml \
  --phase P0 --workers 1 --dry-run

# 3) 单机小规模真实运行（任务清单必须已由第 1 步准备好）
python scripts/exp/run_r1d_tuning.py \
  --config /tmp/r1d_tuning_prepare/<campaign_id>/config.yaml \
  --phase P0 --workers 1 --limit 2

# 4) 只读离线回放单个 attempt 的 v2 证据（不重跑回合、不写 attempt）
python scripts/exp/tuning_replay.py \
  --attempt-dir /tmp/r1d_tuning_prepare/<campaign_id>/raw/<task_id>/attempt-0001

# 提取/统计（RunCatalog v1）
python scripts/extract/extract_r1d_tuning_results.py \
  --catalog experiment_data/r1d_v12_tuning/<campaign_id>/catalog.json --phase P0
```

### 阶段展开与门禁独立校验

- `expand_phase_plan` / `build_tasks` / `generate_phase_inputs` / `materialize_campaign`
  每次公开调用只在**调用内展开一次**：候选生成 → 上游决策校验/选参 → cases → 阶段
  conditions → 计划；同一份私有展开对象同时供任务构造与预期元组顺序比对，不跨调用
  复用、不落全局/会话缓存。
- 同路径输入文件（如 runtime/robot 配置）被修改后，下一次调用会重新读取并重新解析，
  不按路径或 mtime 缓存；物化每次先重新生成任务与内容摘要，再按 content SHA256 判定
  幂等，配置/决策变化不会被旧物化结果掩盖。
- `run_campaign` 在 `CoordinatorLock` 内、真实 `validate_phase_start` 成功之后才展开
  一次阶段计划，并用同一份 plan 做 P2–P4 决策 selected 的精确多重集校验；门禁内部
  的阶段启动/决策/冻结身份独立重算保留，不由展开复用替代，零任务短路与锁语义不变。
- v2 任务不构建 MuJoCo 模型；v3 的逐 (mode, resolved config, condition) 有效物理身份
  派生在同一调用内按唯一键复用，跨 case 不重复构建。

### attempt 产物与证据

每个 `raw/<task_id>/attempt-XXXX/` 下的文件语义：

| 文件 | 语义 |
|------|------|
| `input_validation.json` | 执行前输入校验记录（schema `r1d_tuning_input_validation_v1`）：task/attempt、code_identity_hash、task_payload_hash、input_manifest_hash、protocol_hash、validated、validated_utc、record_sha256。全部校验通过后写 `validated=true`；可执行任务校验失败时 worker **尝试**原子写 `validated=false` 隔离记录（写盘失败则可能没有该记录），不写 completion。 |
| `evidence.json` / `evidence.npz` | 评价证据（schema `r1d_tuning_evidence_v1`）：history/protocol/run_metrics/ContactEvidence/RecoveryOutcome 等与九个数组；completion 的 artifacts 必须显式携带 `evidence_json` / `evidence_npz`。unreachable 只写 `evidence_json`（kind=`unreachable`），不伪造轨迹证据。 |
| `evaluation.json` / `physics_snapshot.json` / `trajectory.npz` | 评分结果、物理快照与轨迹（文件名与旧约定一致）。 |
| `v12_episode/` | 同一回合的 v2 产物（`v12_episode.json` / `v12_episode.npz` / `snapshot/manifest.json` 等）：保存解析后配置、输入文件/资产快照与模型依赖闭包，是 `tuning_replay.py` 的唯一重建来源；缺失时回放显式拒绝，不静默回退读原输入。 |
| `completion.json` | attempt 终态（`r1d_tuning_attempt_v1`），artifacts 为上述文件的 `path/sha256/size`。 |
| `attempt_resolution.json` | 调度器写一次不可变的运行判定（schema `r1d_tuning_attempt_resolution_v1`）：input_validation/completion 摘要、exit_code、timed_out、interrupted、effective_status、validation_status、error_kind、reason、record_sha256。CSV/首态/resume 只消费它。 |
| `process.json` | 子进程存活标记（`r1d_tuning_process_v1`）：pid/state/起止时间；pid 是**监督进程 pid**（Windows 上为启动闸门 pid，不是真实 worker 子进程 pid），Job 绑定与整树终止都作用于闸门及其后代；协调器崩溃恢复据此拒绝并发。 |
| `scheduler_error.json` | 调度器侧隔离/审计记录（不冒充成功）。 |

`results.csv` 在旧 16 列后追加：`validation_status`、`error_kind`、`diagnostic_status`、
`resolution_sha256`、`input_validation_sha256`、`evidence_sha256`、`task_payload_sha256`。
旧表头（16 列）会被明确拒绝并提示使用新 campaign root 或重新物化。
`invalid` 行不计成功且阻断阶段晋级；`timeout`/`error` 即使有完整证据诊断也 `safe_complete_success=0`。

- `r1d_tuning_schema.py` / `r1d_tuning_cases.py` 是纯配置层，不导入 MuJoCo；
  `tuning_gates/`、`tuning_evidence/`（含其旧 facade）不反向 import runner/worker/extractor/cases。
- 新任务（`r1d_tuning_task_v3`；历史 v2 任务仍可执行）执行前必须通过
  `assert_task_executable`；v1 任务只读，执行入口直接拒绝并提示“重新物化”
  （不写任何验证/证据记录，返回码 2）。
- `_run_r1d_tuning_episode.py` 只写自己的 `raw/<task_id>/attempt-XXXX/`，顺序固定：
  1) 全部执行前校验（argv/mode/effective_config/球初态/协议/physics/代码身份/输入文件摘要）
     通过后才**原子写** `input_validation.json`（`validated=true`）；可执行任务校验失败时
     改为**尝试**原子写 `validated=false` 隔离记录（写失败则可能没有该记录）；
  2) 运行 V12 评价回合，返回后**同步**序列化证据（无后台 writer）；
  3) 写 `evaluation.json` / `physics_snapshot.json` / `trajectory.npz`、attempt 内
     `v12_episode/` v2 产物（既有 `src.sim.artifacts.write_episode_artifacts`）与 `completion.json`。
     仅当 v2 writer 因**科学内容不可物化**（回合数组含 NaN/Inf，抛
     `src.sim.artifacts.types.NonFiniteArtifactContentError`）拒绝时，worker 才显式跳过 v2
     写出，并在 `completion.execution_metadata.v2_artifacts` 记录 `written=false` + `reason`，
     保持 evaluation 原有的 `status`/`failure_reason`；该 attempt 没有 v2 回放闭包，
     `tuning_replay.py` 显式拒绝并带出跳过原因，不回退读原输入伪装成功。
     其余 v2 writer 异常（缺/为空模型依赖清单、数组/关节形状不一致、依赖复制后摘要漂移、
     坏配置等普通 `ValueError`，以及真实写盘 `OSError`）都是**产物完整性错误**：必须向上传播，
     在 `completion.execution_metadata.error_kind` 记 `artifact_integrity_error`（resolver 升级为
     `invalid`），不得降级为科学失败，也不得输出 `ok` completion，且不得清洗数据或伪造依赖闭包。
  校验失败不写 completion（返回码 2）：旧 v1 任务不写任何验证/证据记录；可执行任务
  **尝试**原子写 `validated=false` 的 `input_validation.json` 隔离记录（写盘失败则可能
  没有该记录），resolver 据此判 `invalid`/`input_integrity_error`（禁止重试）；无记录
  且非零退出才退化为 `unknown`。已写输入验证后的异常写
  `status=error` completion（返回码 1）。
- 只读回放：`python scripts/exp/tuning_replay.py --attempt-dir <root>/raw/<task_id>/attempt-XXXX`
  经既有 `load_episode_artifacts` / `build_replay_bundle` 从 v2 保存配置/快照/闭包重建，不读原
  robot/runtime/racket YAML、不重跑回合、不写 attempt；旧 attempt 无 `v12_episode/` 时显式报错
  （legacy 边界），不回退读原输入伪装成功。
- 主进程在子进程结束后写**一次不可变** `attempt_resolution.json`（已存在拒绝覆盖），
  并以它 + `verify_attempt_evidence` 规范行统一决定 CSV/首态/resume，不再只查 completion。
- `--resume` 只跳过 `validated` 有效终态；`invalid`（输入/产物完整性）不重试且阻断阶段晋级；
  `unknown`/`interrupted` 在新 attempt 重跑。协调器崩溃留下的无 resolution attempt 由
  `scan_existing_attempt` 恢复为 `interrupted`（确认无存活进程；不猜正常退出）。
- 阶段启动门禁 `gates.validate_phase_start`：P1 需要 `<campaign.paths["reports"]>/freeze.json`
  （P0 冻结，默认 `reports/freeze.json`），`tuning_replay.py` 按同一配置路径定位冻结记录校验模型
  依赖闭包；P2–P4 需要上一阶段 `decisions/{prev}.json` 通过校验且任务展开集合与 decision 一致。
- `--workers` 初始 900s 超时；P0 实测前不要假设多 worker 可用（R1D 历史要求 workers=1）；
  软 deadline 由调度器按 0.9× 注入，见下 §B4。

### B5/S12 任务 schema v3 与评分版本（`r1d_tuning_task_v3`）

B5/S12 起新物化的 T7 任务默认使用 `r1d_tuning_task_v3`；
`r1d_tuning_task_v2` 保持历史任务可读/可执行，旧 campaign 不自动升级。

- **载荷（8 字段）**：`TASK_PAYLOAD_FIELDS_V3` = 旧六字段 +
  `evaluation_contract_version` + `effective_physics_hash`，顺序固定；
  `task_payload_hash` 覆盖这 8 字段。v3 任务要求
  `evaluation_contract_version` 属于 `legacy_v1` /
  `r1d_execution_safety_v2` / `r1d_protocol_scoring_v3`，
  `effective_physics_hash` 为 64 位小写十六进制；v2 任务仍是六字段与旧
  task id（逐位不变）。
- **严格协议解析**：`CampaignConfig.from_dict` 对 v3 campaign 使用
  `parse_protocol_strict`（非映射/未知协议键 `ValueError`，缺失键用默认），
  v2 campaign 保留历史宽松 `from_dict`；新 campaign 的
  `task_schema_version` 默认 v3。
- **campaign 身份 v3**：`compute_campaign_id` 在 v3 时把
  `evaluation_contract_version`（`r1d_protocol_scoring_v3`）与
  `effective_physics_hash` 纳入摘要，因此新 campaign_id 与旧 v2 不同；旧
  campaign 的 id/任务不会被重算或自动升级，需显式重新物化。
- **worker 版本注入**：`_run_r1d_tuning_episode.py` 在评价执行期间用
  `try/finally` 设置/恢复 `R1D_EVALUATION_CONTRACT_VERSION`——v3 任务注入
  `r1d_protocol_scoring_v3`，v2 任务注入 `legacy_v1`。执行后核对
  `task.effective_physics_hash` 与回合 `metrics.physics_identity.hash`：
  不等/缺失写失败 completion（`failure_reason=effective_physics_mismatch`，
  退出码 1），且不写 v2 产物。
- **verify 重评分版本**：解析顺序为 显式参数 > completion/evaluation 中已存的
  `evaluation_contract_version` > task 的 `evaluation_contract_version`
  （v3）> `legacy_v1`；旧 completion 无版本字段按 `legacy_v1` 处理，禁止与
  v3 结果混用。
- **物理单源门禁**：`tuning_gates` 新增 `validate_physics_source_copies`，
  校验 runtime `joint_dynamics`/task `physics` 解析结果与
  `physics_estimates` 逐项一致；阶段启动门禁 manifest 记录
  `effective_physics_hash` 与 `evaluation_contract_version`。

### B4 失败生命周期与 worker/调度器退出码（S11）

- **软 deadline（协作式）**：调度器为每个 worker 子进程注入
  `R1D_SOFT_DEADLINE_S = max(1.0, 0.9 × timeout_s)`（秒；`--workers` 默认
  `timeout_s=900`）；`src/sim/episode/execution.py` 把它折算为绝对
  `time.monotonic()` 时刻交给 `EpisodeRunner`，主段在协作检查点退出并写
  `stop_reason="timeout"`。该机制**不能**中断正在执行的 native solver；子进程硬超时
  仍由 `episode_process.py` 的进程监督负责。环境变量缺失表示不设软期限，非法文本
  或非正值显式报错（不静默忽略）。
- **timeout / interrupted 终态**：软 deadline 到期时 worker 只写
  `status="timeout"` completion（`failure_reason="wall_timeout"`、
  `metrics.timed_out=True`、`safe_complete_success=False`、`artifacts={}`、
  `execution_metadata.v2_artifacts.written=false` 原因
  `run_incomplete_soft_deadline`），**不写** `trajectory.npz` / `v12_episode/` /
  `evaluation.json` / `physics_snapshot.json`；`KeyboardInterrupt` 写
  `status="interrupted"` completion（`v2_artifacts` 原因 `cancelled`）后原样重抛，
  以便 resume 补跑。两者均不覆盖既有 completion、不声明成功产物。
- **attempt 记录与失败证据**：`src/sim/episode/results.py` 的
  `build_attempt_record` / `write_attempt_record` 产出 schema
  `r1d_episode_attempt_v1` 的旁路记录（原子写、不吞 `OSError`）；`status="ok"` 当且
  仅当 `execution_outcome="completed"`。失败路径不写伪成功 NPZ/completion；产物
  完整性错误（普通 `ValueError`/`OSError`）记 `artifact_integrity_error` 并非零
  退出，不降级为科学失败。
- **`--fail-on-zero-success`（opt-in，默认关闭）**：启用时本 run
  `attempted>0` 且 `succeeded==0`（含零尝试任务清单）→ 退出码 1；默认退出码语义
  不变（既有 invalid/error/unknown 仍返回 1，准备/参数错误仍返回 2）。
- **结束摘要**：运行结束向 stdout 打一行 JSON（schema
  `r1d_tuning_summary_v1`、event `r1d_tuning_summary`，字段 attempted/
  succeeded/failed/timed_out/cancelled/error/invalid/unknown/skipped_resumed/
  zero_attempted/strict/interrupted_run，`--dry-run` 追加 `dry_run=true`），并把
  同一摘要写入 `manifest.json` 的附加 `summary` 键（旧 manifest 无该键按 legacy
  处理，不写 null）。S14/E-103 起摘要另含 `workers`（本次实际 worker 数）与
  `concurrency_verified`（`workers<=1` 为 true），旧键不变。
- **多 worker 并发状态（S14/E-103）**：保留 `--workers` 默认兼容；`workers>1` 时
  启动阶段打印中文 warning，明确“多进程并发未经本项目并发正确性验证、默认行为
  保留、本次运行不宣称并发性能/正确性实测”，并只在摘要/manifest 记录
  `concurrency_verified=false`。该 warning 不改变退出码，也不代表并发已验收。
- **测试**：`tests/test_r1d_tuning_worker_artifact_errors.py`、
  `tests/test_r1d_tuning_scheduler.py`、`tests/test_cli_failure_lifecycle.py`
  覆盖 timeout/interrupted 写盘、严格退出与摘要字段。

### T2 子进程监督：Windows 启动闸门、退出码与 pid 语义

> 合同来源：本节描述 `scripts/exp/episode_process.py` 的**当前实现**与其测试
> （`retain_job` 等为 a53150e 新增，不是更早版本的既有合同）。本仓库 CI 是 POSIX；
> Windows 分支通过注入 `_is_windows` + 假 kernel32/假 Job + 真实轻量 Python 启动闸门
> 做“注入 + 真实启动闸门”验证（不是纯 mock），**不构成原生 Windows 验收**
> （边界见本节末）。

- **Windows 必须传 registry**：Windows 上 `registry=None` 时，`run_episode_subprocess`
  在创建任何文件/目录/子进程/Job 之前直接抛 `ValueError`（副作用前失败）；POSIX 仍允许
  `registry=None`（父进程死亡语义由轻量 supervisor 承担）。原因：Job Object 句柄必须由
  持久 registry 持有，清理未确认时才能保留唯一可重试句柄。
- **启动闸门固定顺序**：Windows 上 Popen 的是 `python -I -S -c <闸门源码>` 启动闸门，它只
  阻塞读 stdin、没有任何后代；父进程完成下列顺序后才写 GO 字节放行，目标才真正启动：

  1. `registry.register`；
  2. 写 `process.json`（state=running）；
  3. `_assign_windows_job`（创建 Job 并绑定闸门 pid）；
  4. `registry.attach_job`（Job 所有权登记到 registry；`attach_job` 抛错时先把句柄
     转交 `registry.retain_job` 持久持有，再重抛首个异常。`attach_job` 因 registry
     条目缺失而静默跳过、或 `retain_job` 自身失败时，句柄**没有持久所有者**——这是
     已知缺口，见本节末“未验证边界”）；
  5. 取消检查；
  6. 写 GO 字节放行；
  7. 闸门进程内 `Popen` 目标命令。

  因此“GO 前无目标执行”是**设计意图与可验证合同**（Linux 上用注入 + 真实闸门路径的
  行为用例覆盖）；“目标及其后代从第一条指令起就在 Job 内、关闭启动→绑定窗口的后代
  逃逸”依赖 Windows Job 继承语义，属**原生 Windows 未验证**项（见本节末）。
- **退出码约定**：

  | 退出码 | 含义 |
  |---|---|
  | 125 | 闸门未收到 GO 就退出；真实目标从未启动。四种条件：① stdin EOF（父进程取消/死亡/未放行即关 stdin）；② 读到非 GO 字节；③ 读 stdin 抛 OSError；④ 解释器无 stdin buffer（如 pythonw） |
  | 127 | 闸门已收到 GO，但目标命令 `Popen` 启动失败（OSError） |
  | 其它 | 目标正常/异常退出码原样透传（Windows ≥2^31 高码见下一条有符号 int32 转换） |

- **高退出码（Windows）**：Windows 上 `Popen.returncode` 是 0..0xFFFFFFFF 的无符号 DWORD，
  而 CPython 3.12 及更早版本的 `sys.exit` 用 `PyLong_AsLong` 转换，超过 `0x7FFFFFFF` 的
  值会溢出并被静默折叠为 `0xFFFFFFFF`（bpo-24045 / gh-68233）。闸门因此在出口处先做
  32 位有符号转换（`_to_signed_int32`），`ExitProcess` 再取低 32 位，使 0 / 7 / 127 /
  崩溃码（如 `0xC0000005`）的位模式保持不变。该转换是**按 CPython ≤3.12 在 Windows
  上的行为（读 CPython 源码 `Python/pythonrun.c` 与议题 gh-68233 得出，未在本机复现）
  做的防御性转换**；Linux 上仅验证转换函数语义，**原生 Windows 端到端未验证**
  （pending-native，见本节末）。
- **pid 语义**：`process.json`/运行记录中的 pid 是**闸门进程 pid**，不是目标子进程 pid；
  Job 绑定与整树终止/确认都作用于闸门及其后代。POSIX 下同一字段是 supervisor/进程组
  leader 的 pid（Job 相关行为不适用）。
- **前提（失败关闭）**：闸门命令固定为
  `[sys.executable, "-I", "-S", "-c", <闸门源码>, *目标命令]`；闸门只使用标准库
  `sys`/`subprocess`，不 import 项目模块。`sys.executable` 缺失/为空时
  `_windows_launch_gate_command` 抛 `OSError`；`run_episode_subprocess` 把它转成
  `ProcessOutcome.error`（`exit_code=None`，非 timeout/interrupted），发生在打开
  stdout/stderr 之后、`Popen` 之前——**没有启动任何子进程**，也不重试或退化为直接
  启动（否则会重新打开“启动→绑定”窗口）。
- **取消时序**：GO 之前取消（调用前、Job 绑定或 registry 登记期间）→ 不写 GO、真实目标不
  启动，走“未放行闸门回收”（关闭 stdin 制造 EOF，只要求闸门 leader 回收），函数以
  `interrupted=True` 返回主动取消终态，闸门以 125 退出（`process.json` 的 exit_code 即
  125）；已放行后取消/超时 → 按 Job/进程组整树终止并确认。旧实现“无条件先放行、之后才在
  等待循环检查取消”的行为已由 D3 取消时序修复移除，不属当前合同。生产调用方
  `scripts/exp/run_r1d_tuning.py` 会把协调器主动取消归一为 `exit_code=0` 的 interrupted
  结果，取消不计科学失败。
- **清理窗口**：未放行闸门回收确认窗口默认 5 s（`_WINDOWS_LAUNCH_GATE_CONFIRM_TIMEOUT_S`，
  由契约用例守护），超时兜底 `kill` 后再等 1 s 强制终止宽限；确认整树退出后才注销 registry
  条目并关闭 Job，未确认则保留 registry 条目与 Job 句柄供 `terminate_all`/下一轮重试，
  绝不以 leader 退出冒充已清理。
- **两类清理语义必须分开记录，不得混称“已验收”**：① **协调器存活时**的清理/重试——
  `terminate_all` 对注册表内未确认条目重新 terminate + 确认，有仓库行为测试覆盖；
  ② **协调器自身死亡**——依赖 Windows Job 的 `KILL_ON_JOB_CLOSE`：句柄随进程死亡被内核
  关闭时终止整树。这一路**仓库内没有可复现测试（Linux 无该语义），只能原生 Windows
  验收**，属未完成项。
- **未验证边界（本批不验收）**：原生 Windows 命令行引用往返、原生 Windows 端到端退出码
  矩阵（含 ≥2^31 高码在经闸门往返后的实际值）、`KILL_ON_JOB_CLOSE` 的原生语义、`-I` 下
  stderr 编码、venv launcher 风险均未在原生 Windows 验证，不得据此宣称已支持或已规避。
  高退出码的 32 位有符号转换虽已按 CPython ≤3.12 语义实现并有本机单元测试，仍**不等于**
  原生 Windows 验收。此外：① `attach_job` 条目缺失静默跳过 / `retain_job` 自身失败时
  Job 句柄没有持久所有者（已知缺口，尚未闭合）；② 两份进程测试文件中的跨平台用例与
  Windows 专用用例**均未在原生 Windows 机器运行过**（本仓库 CI 是 POSIX，Linux 上
  platform 标记者直接 skip）；原生 Windows 待验用例清单由 S8 验收时按任务记录逐条
  执行（任务记录不入库，故此处不引用仓库内路径）。
  其中 venv launcher（`sys.executable` 指向 venv 启动器而非真实解释器）仅为观察到的
  风险点，**未证实**，不得写成事实。
- **本批范围**：Windows 7 与嵌套 Job（nested job）不在本批范围，本节不对其行为作断言。

## R1D timing 对照 pilot（B1，右臂仿真只读）

> 对照实验设计以 `docs/experiments/design/r1d_timing_comparison.md` 为唯一事实来源
> （v5 合同：`r1d_timing_evidence.py` 为统一证据判定）。不修改 R1D 权重、周期、求解
> 预算、物理与安全阈值，也不改默认策略或 `src` 默认值。
> 成本字段口径（`preparation_wall_s`/`solver_wall_s` 的范围与不可相加规则、如何据
> 既有报告显式填 `TimingExperimentSpec`）见
> [r1d_timing_simulation.md §成本字段口径](../../docs/experiments/design/r1d_timing_simulation.md#成本字段口径延迟参数的输入来源)；
> 本目录脚本不复制请求日志或另做测量。

| 文件 | 职责 |
|------|------|
| `run_r1d_timing_comparison.py` | 薄协调器：读 `configs/experiments/r1d_timing_comparison.yaml`，经 `r1d_timing_contract.py` 展开 8 case/4 pair 并冻结 v5 科学身份（统一证据模块 + tool/science 闭包）；`--plan-only` 只写 `expansion.json`（不加载 MuJoCo/不运行模型、无 runtime monkeypatch），`--run` 只读预检后串行执行/恢复 attempt 并写 `run.json`；按 attempt 扁平写 run 记录；只保留停批/resume/退出码策略，证据判定统一交给 `r1d_timing_evidence.py`；线程环境原样继承父进程并记录 |
| `_run_r1d_timing_episode.py` | 单回合 worker：校验工具/科学/输入/resolved/协议身份→继承并记录父线程环境→折算剩余预算（`R1D_SOFT_DEADLINE_S` 为剩余秒数）→过期直接写 timeout completion→否则解析配置/协议并调用 `run_v12_episode(..., evaluation_protocol, timing)`→写 v2 产物与 `completion.json`；软超时/迟到保留 payload/轨迹/partial |
| `r1d_timing_contract.py` | 三脚本共享的纯函数身份/校验模块（`TOOL_VERSION=r1d_timing_comparison_v5`；condition/case/expansion/completion schema `*_v2`），不加载仿真、不写文件；工具身份闭包 7 文件（5 个工具脚本 + `episode_process.py`/`r1d_tuning_schema.py` 运行期依赖），依赖漂移被 `verify_execution_identity` 拒绝；`payload_fact_evidence` 用 canonical JSON 重算/绑定 7 项 payload 事实，物理顶层 hash 只与 `input_sha256.effective_physics` 绑定 |
| `r1d_timing_evidence.py` | 统一证据判定模块：读取 attempt 目录→`EvidenceReport`（missing/invalid/conflict + 分维度三态检查 + identity/overall/effect），协调器与提取器共用同一规则实现，不加载仿真、不写 attempt 产物 |

```bash
# 只展开清单（默认模式；不加载 MuJoCo、不运行模型）
python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir results/r1d_timing_comparison_v1 --phase pilot --plan-only

# 正式 pilot（8 case 固定顺序、串行；每 case 剩余 900 s 资源预算）
python -m scripts.exp.run_r1d_timing_comparison \
  --manifest configs/experiments/r1d_timing_comparison.yaml \
  --output-dir results/r1d_timing_comparison_v1 --phase pilot --run

# 重试指定 case（保留首次 attempt 的主分析地位，不覆盖尝试历史）
python -m scripts.exp.run_r1d_timing_comparison --retry-case torque-burst-jt \
  --retry-reason "工程失败原因" --run

# 只读提取（旧 analysis/ 保留，不覆盖）
python -m scripts.extract.extract_r1d_timing_comparison \
  --root results/r1d_timing_comparison_v1 \
  --output-dir results/r1d_timing_comparison_v1/analysis_r1fix
```

- 退出码（协调器）：`0`=成功/仅展开；`2`=manifest/身份/摘要校验失败（含孤立 attempt 零写入）；
  `3`=尝试失败或无确认完成状态（含新 attempt 退出码 0 无 completion 的工程异常，停批）；
  `1`=其它工程错误。worker：`0`=completion 已写（含 timeout）、`2`=输入/身份/配置/协议校验失败、
  `1`=工程错误（合法 timeout/error partial 不写伪成功 completion）。
- 提取器输出（CSV schema 仍 v2）attempts 136 列 / cases 20 列 / pairs 36 列，主分析固定
  `attempt-0`；读取边界统一归一 absent/bad-shape/read-error/valid-object（坏形状不崩溃、坏行
  invalid 且 8/8/4 分母保留、工件 OSError 不中断整表）；缺必需证据 unknown、明确冲突 invalid，
  两者不混用；legacy v1 数据只读重提（`identity_verified=legacy_unprovable`，overall success 与
  `jt_effect_observable` 记 unknown）。
- 验证：`python -m pytest tests/test_r1d_timing_comparison.py -q`；联合回归命令见设计文档「验证与执行门禁」。
  合同/探针只证明工具行为，不构成科学结论；旧 pilot 8 个 run 为 f6dd4da 之前旧 v1 工具数据
  （0/8 `safe_complete_success`、身份 `legacy_unprovable`），当前工具未完成新的真实科学验证、未验收。
- 数据根 `results/r1d_timing_comparison_v1/`（git-ignored）；历史 pilot 共运行 **8 个 case**
  （v1 旧工具、`f6dd4da` 之前的原始数据）。**当前工具没有运行新的真实回合**，后续任何真实
  运行（含 208+6 完整矩阵）都需另行授权；不接真机/不上电、不发 DDS。

## 允许依赖

- `scripts/exp/` 可依赖 `src` 的公开 API 与标准库；`src/` 不得反向 import `scripts/`。
- `paper_smoke` 不启动真实仿真（测试用 fake）；不在 import 期读 manifest/写文件。
- 不改 `experiment_data/` 原始数据；新产物写到独立 `--output`。

## 论文 smoke 链路

`configs/experiments/r1d_paper_smoke.yaml`（19 组正文 + 3 个额外依赖；每比较 cell ≥2 个共同 seed 100/101）驱动的 smoke 链路：

1. `scripts/exp/run_r1d_paper_smoke.py`（或 `python -m scripts.exp.paper_smoke.cli`）按 manifest 跑 smoke；
2. `scripts/extract/extract_r1d_smoke_stats.py`（单 case physical/legacy 双口径）与 `scripts/extract/paired_stats.py`（配对统计）；
3. `scripts/plot/paper_figs.py --data-root/--out/--fig table3`、`scripts/tools/render_swing_hero.py` 出论文图/表；单 case smoke 图用 `scripts/plot/plot_r1d_smoke_stats.py`。

- 只交付 smoke 规模：2026-11-19 实测 `--limit 2 --seeds 100 101` 两回合均为 miss（`safety_filter_stop`），Fig.5/6 因数据不足如实跳过、table3 全 `--`；不得把不可估计格补成 0，也不得用 RM65 旧数据顶替。
- 未跑完整批量；不改 `paper/` 与旧 `experiment_data/exp*`，新产物写独立 `--output`（`experiment_data/r1d_v12_parity/`、`results/r1d_v12_parity/` 为 git-ignored 运行产物）。
- 完整使用/复现/限制见 [`docs/r1d_v12_usage.md` §8](../../docs/r1d_v12_usage.md)。

## 测试

```bash
python -m pytest \
  tests/test_paper_smoke_import_contracts.py \
  tests/test_paper_smoke_data_root.py \
  tests/test_r1d_manifest_consistency.py -q
# B4 失败生命周期（worker timeout/interrupted、严格退出、摘要）
python -m pytest tests/test_r1d_tuning_worker_artifact_errors.py tests/test_r1d_tuning_scheduler.py -q
# B5/S12 任务 schema v3 / campaign 身份 / worker 版本注入 / verify 版本解析
python -m pytest tests/test_r1d_tuning_schema.py tests/test_r1d_tuning_verify.py \
  tests/test_r1d_tuning_scheduler.py -q
```

## 最小用例

```python
from scripts.exp.paper_smoke import load_manifest, resolve_manifest, build_specs_from_manifest

manifest = load_manifest("configs/experiments/r1d_paper_smoke.yaml")
specs = build_specs_from_manifest(None, seeds=[100, 101])
print(len(specs))
```

更多细节见 `paper_smoke/README.md`。
