# tuning_evidence — T7 调参证据深模块包

`scripts.exp.tuning_evidence` 承接原 `scripts/exp/r1d_tuning_evidence.py` 的实现；旧路径保留为
**同对象兼容 facade**，不复制实现。职责：评价证据的编解码与存储、attempt 终态校验、
input_validation / attempt_resolution 记录、规范结果行与阶段 canonical 行。

## 模块布局

| 文件 | 职责 |
|---|---|
| `constants.py` | schema 名、数组名、状态/错误种类等 18 个公开常量 |
| `errors.py` | `EvidenceError` 及 3 个子类、`AttemptResolutionError` |
| `codec.py` | 非有限值/标量编解码、contact/recovery/run_metrics 编码、canonical JSON 与摘要 |
| `scoring_contract.py` | 评分依赖唯一归属：唯一 import `src.sim.episode.assessment.scoring` 的模块；导出 `EVALUATION_SCHEMA`、`INDEX_CONVENTION`、`evaluate_evidence`、`evaluate_unreachable`，并提供 `index_convention_contract()` |
| `seams.py` | 受支持运行期 patch seam 的单一可变引用点 `_utc_now_text`；旧 facade 的赋值经 `_FacadeModule.__setattr__` 同步到此，实现包不反查 facade |
| `identity.py` | identity/protocol/task 身份与可执行性校验 |
| `arrays.py` | 存储数组转换、空历史写端规范化、形状校验、NPZ 读取 |
| `store.py` | 原子写 JSON/NPZ、artifact 条目与 digest 校验、证据文档读取 |
| `attempt_records.py` | input_validation 与 attempt_resolution 写/读与校验 |
| `rows.py` | 规范结果行构造、字段填充、artifact digest、completion 读取 |
| `verify.py` | `verify_attempt_evidence` 综合校验；经 `scoring_contract` 使用评分（本模块不直接 import `assessment.scoring`） |
| `phase.py` | `collect_phase_canonical_rows` 等阶段行收集 |
| `__init__.py` | 公开入口（33 项），仅重导出同一对象 |

## 合同（迁移不得改变）

- 空 U/tau 写端规范化为 `(0,nu)` 后严格校验；读端不规范化，坏 shape 抛裸 `ValueError`。
- 严格 JSON 非有限值编码、`evaluation_sha256=sha256_payload`、`_record_digest` canonical JSON、
  落盘 `canonical_json+"\n"`、结果行字段与 CSV 列序原字节不变（C3/extract 依赖）。
- 旧 facade 重导出 `np`、`_record_digest` 等历史 patch seam；`collect_phase_canonical_rows`
  保持经 facade 运行期可 patch。
- 评分依赖唯一归属 `scoring_contract.py`（唯一 import `assessment.scoring` 的模块，`store`/`verify`
  均经它取评分契约）；旧 facade 对 `_utc_now_text` 的 patch 经 `seams` 生效，实现包不反查、
  不 import 旧 facade。
- 不复制评分逻辑、不调度进程、不 import `r1d_tuning_gates`；`scripts` 与 `src` 边界不变。

## 验证

- F 基线：`evidence/C0/F-baseline/baseline.json` C2 5 场景（JSON/NPZ 字节 sha 严格对照）。
- 测试：`tests/test_r1d_tuning_evidence.py`、`tests/test_r1d_tuning_evidence_pipeline.py`、
  `tests/test_r1d_tuning_worker_numerical.py`、`tests/test_r1d_tuning_zero_step_production.py`、
  `tests/test_episode_assessment_evidence.py`。
