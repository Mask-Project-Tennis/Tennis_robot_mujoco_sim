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
| `r1d_tuning_schema.py` | T7 调参 T0：v2 任务身份/载荷摘要、候选/case/task/attempt schema、预检 |
| `r1d_tuning_cases.py` | T7 调参 T0：候选/case、任务清单、物化幂等、上游 decision 消费与预检 |
| `r1d_tuning_evidence.py` | T7 调参 T1：评价证据（evidence.json/npz）、input_validation、attempt_resolution、规范行 verify |
| `r1d_tuning_gates.py` | T7 调参 T1：阶段启动门禁、P0 freeze 校验、phase decision v2 校验 |
| `_run_r1d_tuning_episode.py` | T7 调参 T1：单 task/attempt 子进程入口（输入校验 + 评价证据 + 产物） |
| `run_r1d_tuning.py` | T7 调参 T2：有界多 worker 调度、协调器锁、resume、journal/CSV/catalog、不可变 run 记录 |
| `episode_process.py` | T7 调参 T2：子进程组/Job Object、超时、process.json、统一 attempt resolution |
| `batch_runner.py` | 通用批量运行器（子进程、UTF-8 日志、断点） |
| `run_catalog.py` | 实验/运行目录登记（主代理维护） |
| `_run_expN_*.py` | 单实验包装：monkey-patch 约束 → 构造 `sys.argv` → 调主脚本 |
| `run_expN_batch.py` | 参数矩阵遍历 + 子进程 + 日志 |
| 其余 `exp9`–`exp16` 脚本 | 既有实验设施，保留兼容 |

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

## R1D T7 调参（T0–T4）

> 仅用于 `docs/experiments/design/r1d_v12_parallel_tuning.md` 的仿真参数研究；
> 不修改 `experiment_data/exp*`、T7 冻结配置或 paper。正式 campaign 必须先生成
> `experiment_data/r1d_v12_tuning/<campaign_id>/`，并完成 P0 gate。

```bash
# 生成/校验本阶段任务清单（不仿真）
python scripts/exp/run_r1d_tuning.py \
  --config configs/experiments/r1d_v12_tuning.yaml \
  --phase P0 --workers 1 --dry-run

# 物化阶段任务（可重复执行；同一 content_sha256 幂等复用，内容不同拒绝覆盖）
python -c "from pathlib import Path; from scripts.exp.r1d_tuning_schema import load_campaign; \
from scripts.exp.r1d_tuning_cases import materialize_campaign; \
materialize_campaign(load_campaign(Path('configs/experiments/r1d_v12_tuning.yaml')), 'P0')"

# 单机小规模真实运行
python scripts/exp/run_r1d_tuning.py \
  --config configs/experiments/r1d_v12_tuning.yaml \
  --phase P0 --workers 1 --limit 2

# 提取/统计（RunCatalog v1）
python scripts/extract/extract_r1d_tuning_results.py \
  --catalog experiment_data/r1d_v12_tuning/<campaign_id>/catalog.json --phase P0
```

### attempt 产物与证据

每个 `raw/<task_id>/attempt-XXXX/` 下的文件语义：

| 文件 | 语义 |
|------|------|
| `input_validation.json` | 执行前输入校验记录（schema `r1d_tuning_input_validation_v1`）：task/attempt、code_identity_hash、task_payload_hash、input_manifest_hash、protocol_hash、validated、validated_utc、record_sha256。只有全部校验通过后才写。 |
| `evidence.json` / `evidence.npz` | 评价证据（schema `r1d_tuning_evidence_v1`）：history/protocol/run_metrics/ContactEvidence/RecoveryOutcome 等与九个数组；completion 的 artifacts 必须显式携带 `evidence_json` / `evidence_npz`。unreachable 只写 `evidence_json`（kind=`unreachable`），不伪造轨迹证据。 |
| `evaluation.json` / `physics_snapshot.json` / `trajectory.npz` | 评分结果、物理快照与轨迹（文件名与旧约定一致）。 |
| `completion.json` | attempt 终态（`r1d_tuning_attempt_v1`），artifacts 为上述文件的 `path/sha256/size`。 |
| `attempt_resolution.json` | 调度器写一次不可变的运行判定（schema `r1d_tuning_attempt_resolution_v1`）：input_validation/completion 摘要、exit_code、timed_out、interrupted、effective_status、validation_status、error_kind、reason、record_sha256。CSV/首态/resume 只消费它。 |
| `process.json` | 子进程存活标记（`r1d_tuning_process_v1`）：pid/state/起止时间；协调器崩溃恢复据此拒绝并发。 |
| `scheduler_error.json` | 调度器侧隔离/审计记录（不冒充成功）。 |

`results.csv` 在旧 16 列后追加：`validation_status`、`error_kind`、`diagnostic_status`、
`resolution_sha256`、`input_validation_sha256`、`evidence_sha256`、`task_payload_sha256`。
旧表头（16 列）会被明确拒绝并提示使用新 campaign root 或重新物化。
`invalid` 行不计成功且阻断阶段晋级；`timeout`/`error` 即使有完整证据诊断也 `safe_complete_success=0`。

- `r1d_tuning_schema.py` / `r1d_tuning_cases.py` 是纯配置层，不导入 MuJoCo；
  `r1d_tuning_gates.py` / `r1d_tuning_evidence.py` 不反向 import runner/worker。
- 新任务（`r1d_tuning_task_v2`）执行前必须通过 `assert_task_executable`；v1 任务只读，
  执行入口直接拒绝并提示“重新物化”。
- `_run_r1d_tuning_episode.py` 只写自己的 `raw/<task_id>/attempt-XXXX/`，顺序固定：
  1) 全部执行前校验（argv/mode/effective_config/球初态/协议/physics/代码身份/输入文件摘要）
     通过后才**原子写** `input_validation.json`（`validated=true`）；
  2) 运行 V12 评价回合，返回后**同步**序列化证据（无后台 writer）；
  3) 写 `evaluation.json` / `physics_snapshot.json` / `trajectory.npz` 与 `completion.json`。
  校验失败不写 `input_validation.json`/completion（返回码 2）；已写输入验证后的异常写
  `status=error` completion（返回码 1）。
- 主进程在子进程结束后写**一次不可变** `attempt_resolution.json`（已存在拒绝覆盖），
  并以它 + `verify_attempt_evidence` 规范行统一决定 CSV/首态/resume，不再只查 completion。
- `--resume` 只跳过 `validated` 有效终态；`invalid`（输入/产物完整性）不重试且阻断阶段晋级；
  `unknown`/`interrupted` 在新 attempt 重跑。协调器崩溃留下的无 resolution attempt 由
  `scan_existing_attempt` 恢复为 `interrupted`（确认无存活进程；不猜正常退出）。
- 阶段启动门禁 `gates.validate_phase_start`：P1 需要 `reports/freeze.json`（P0 冻结），
  P2–P4 需要上一阶段 `decisions/{prev}.json` 通过校验且任务展开集合与 decision 一致。
- `--workers` 初始 900s 超时；P0 实测前不要假设多 worker 可用（R1D 历史要求 workers=1）。

## 允许依赖

- `scripts/exp/` 可依赖 `src` 的公开 API 与标准库；`src/` 不得反向 import `scripts/`。
- `paper_smoke` 不启动真实仿真（测试用 fake）；不在 import 期读 manifest/写文件。
- 不改 `experiment_data/` 原始数据；新产物写到独立 `--output`。

## 测试

```bash
python -m pytest \
  tests/test_paper_smoke_import_contracts.py \
  tests/test_paper_smoke_data_root.py \
  tests/test_r1d_manifest_consistency.py -q
```

## 最小用例

```python
from scripts.exp.paper_smoke import load_manifest, resolve_manifest, build_specs_from_manifest

manifest = load_manifest("configs/experiments/r1d_paper_smoke.yaml")
specs = build_specs_from_manifest(None, seeds=[100, 101])
print(len(specs))
```

更多细节见 `paper_smoke/README.md`。
