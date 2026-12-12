# src.real.r1d.diagnostics — R1D 诊断纯数据层

何时读：修改/审查 R1D 诊断证据模型、指标与判定、摘要/CSV/NPZ 写盘，或新增验收
（acceptance）对诊断证据的消费方式时。执行器/驱动生命周期与现场诊断入口见
[../README.md](../README.md)；现场执行说明见
[docs/unitree_real_acceptance.md](../../../../docs/unitree_real_acceptance.md)。

本子包把 R1D 诊断中的**证据快照、纯评估、摘要与写盘**从执行器/驱动生命周期中拆出，
作为可独立测试的纯数据层。行为语义与拆分前一致；集成边界是
[`src/real/r1d/r1d_diagnostics.py`](../r1d_diagnostics.py)（配置、执行器、采集、
cleanup/wait/stop、外部 Git/UTC 来源、旧公共导出）；旧路径
`src/real/r1d_diagnostics.py` 与 `src/real/diagnostics/` 只是兼容 facade（同一对象转发）。

## 依赖方向

```
records ← evaluation       （evaluation 只依赖 records，无 I/O）
records ← writing          （writing 只依赖 records）
evaluation ← reevaluation  （reevaluation 只复用 evaluation 的纯判定函数，另读 CSV/NPZ）
records, evaluation ← replay_evaluation   （重演纯评估/摘要；零 I/O/零时钟/零驱动）
r1d_config/robot_profile ← replay_config  （重演模板加载 + 纯校验，不 import 驱动/SDK/MuJoCo）
evaluation 与 writing 互不导入、互不依赖（并行消费 records 的纯数据）
records/evaluation/writing/reevaluation/replay_evaluation/replay_config ──×──> r1d_diagnostics
r1d_diagnostics ──> 本子包（组合调用 + 同对象兼容重导出）
```

- 本子包不 import 驱动、SDK、DDS、MuJoCo，也不在 import 期启动线程、读取环境、
  查询 Git 或写文件；`records` 不持有 arm/线程/时钟/输出目录。
- 旧路径保留兼容入口时**同一对象转发**（`is` 同一对象），不保留第二份实现：
  `compute_publish_interval_metrics` / `compute_tracking_error_metrics` /
  `evaluate_diagnostic` / `build_summary` / `write_raw_artifacts` / `write_summary`
  以及旧私有名均从本子包同对象重导出。

## 模块职责

### `replay_config.py` — 重演模板加载与纯校验（配置边界）

- 公开入口：`load_r1d_replay_template(path) -> R1DReplayTemplateConfig`（YAML 加载；
  未知键拒绝，`null` 表示“本次未冻结”）、`build_r1d_trajectory_replay_config(template,
  *, hardware, profile, template_path, hardware_path) -> R1DTrajectoryReplayConfig`
  （构造前先过 `validate_r1d_hardware_config(purpose="motion")`，再校验 side/joint_names
  与 profile 一致、replay/thresholds/provenance 全部冻结）。
- 控制周期**只**从 hardware 的 `timing.control_period_s` 派生；模板出现控制周期键即
  拒绝（重演模板不拥有控制周期）。失败统一 `ValueError`（消息含字段名）。
- 不 import 驱动/SDK/DDS/MuJoCo/网络/时钟；`load_r1d_replay_template` 只由调用方触发
  读 YAML，import 期不读文件、不写盘。字段与失败语义以 S2 契约为准，S3 只消费同名字段。

### `replay_evaluation.py` — 重演纯评估与摘要组装

- 公开入口：`evaluate_trajectory_replay(records, config, *, initial_alignment,
  pre_motion_window, replay_window) -> R1DReplayEvaluation` 与 `build_replay_summary(...)
  -> dict`（schema `r1d_trajectory_replay_v1`，文件名 `r1d_replay_summary.json`）。
- **零 I/O、零时钟、零驱动/SDK**：不读文件、不写盘、不 import yaml/pathlib/驱动/SDK/
  MuJoCo，也不修改输入记录/配置；`replay_config` 仅在 `TYPE_CHECKING` 下延迟导入。
- 避免第二套公式：发布间隔/逐关节跟踪误差/相位配对/实际响应比/停止指标全部复用
  `evaluation.py` 的同一实现（thin wrapper），失败降级与产物路径由 S3 负责。

### `reevaluation.py` — 纯证据重评估（I/O 边界）

- 公开入口：`evaluate_acceptance_artifacts(attempt_dir) -> dict`；只从 attempt 目录的
  `diagnostic_samples.csv`/`diagnostic_publish_records.csv`/`diagnostic_send_log.csv`/
  `sdk_call_events.csv`/`sdk_publish_payloads.npz` 与 summary 的 config 回显重建判定
  输入，重算 `verdict/reasons/checks` 并返回 `matches_summary/differences/
  unverifiable`，不重跑驱动、不写 attempt。
- 旧发送记录集中读取（S3）：summary `schema` 只接受 `r1d_acceptance_v1`；
  `records_format` 缺失=旧 `accepted_at` 格式（逐值 `isfinite` 核验、归一化
  `call_started_at/call_returned_at=None`），`r1d_records_v2`=新表头；显式 `null`/
  未知值/混合列/缺列/空 CSV 表头 → `unverifiable`；结果以 `evidence_notes` 报告
  “旧时刻未核实”等事实，不改变既有 verdict/checks/matches_summary，也不重写旧产物。
- 与在线判定共用 `evaluation.py` 的纯函数（逐相/逐关节/停止/采样判定单一实现），
  避免“在线一套、重评估一套”再次漂移。因此 `evaluation.py` 保持**导入集合精确受限**
  （`__future__/collections.abc/math/numpy/typing/records`，见
  `tests/test_r1d_diagnostic_evaluation.py::test_evaluation_module_imports_are_pure`）；
  一切文件 I/O 与 CSV/JSON 解析都放在 `writing.py`/`reevaluation.py`。
- 相位证据边界：逐相证据优先按 summary 相位行记录的 `evidence_publish_rows`/
  `evidence_sample_rows`（判定时实际可见行数）做前缀切片重建，保证离线重评估
  与在线判定使用同一证据集；旧 schema 无该字段时才回退时间窗过滤。延迟可见的
  发布行不会改变已判定结论（GLM-003）。
- 明确未执行运动的重建（C2-SP03）：单/多关节用例缺 `checks["joint_tracking"]` 时，若
  `verdict=fail`、无 `kind=active` 发布行、send 日志为空、`publisher_write` 的 ok 事件数恰等于
  成功停止帧发布数，则判定“明确未执行运动”，以 joint_tracking=None 重建 fail 与 checks，
  并 append-only 返回 `motion_executed=false`/`nonexecution_evidence`；出现任何运动后证据或
  字段不足仍 unverifiable（不伪造相位/起点）。
- 损坏证据防护（C3-SP01）：`sdk_publish_payloads.npz` 的 10 个数组须首维一致，`payload_q` 等
  逐行状态数组列数须为 35，否则 `_ArtifactError`→`unverifiable`（不泄漏 `IndexError`）；
  “明确未执行运动”另须与 summary 自记计数（`evidence.project_side`/`evidence.sdk_events`）
  逐项一致：日志被截断而 summary 记录非零时返回 `unverifiable`，不得声明 `motion_executed=false`。
- `wave`（单关节连续正弦）走 `_artifact_continuous_joint_tracking`：单相位、
  幅度/频率来自 config 回显，按“发送覆盖（含峰值覆盖/首帧连续性）+ 配对 +
  无过时反馈 + RMS”复用同一判定函数。

### `records.py` — 证据模型与冻结快照

- 行类型（`TypedDict`）：`SampleRecord`（12 键，含完整 35 槽帧与错误降级列）、
  `SendRecord`（`step/call_started_at/call_returned_at/target/code`；`None` 仅服务旧
  产物归一化）、`PublishRecord`、`StatusEvent`、`StopInfo`；`None` 表示该类证据不可得，
  不编造数值。
- `DiagnosticRecords`（frozen dataclass）：字段绑定冻结、行容器为 `tuple`；
  `snapshot_records(...)` 对每行做**新的行 `dict`**，其中 `ndarray` 值复制并置只读
  （写入抛 `ValueError`），其他值原样保留（**不承诺任意层级深复制**，嵌套可变对象
  仍可能与源共享）；行 `dict` 本身可改（改行不影响源证据），消费方约定只读。
- `snapshot_records(...)` 是**唯一快照构造入口**：调用后源容器/源数组的后续改动不影响
  快照；重复评估不累积、不改写输入。
- `DiagnosticConfigView`（`runtime_checkable` Protocol）：只读 16 字段 +
  `expected_target_span_rad()`；`DiagnosticEvaluation` / `DiagnosticProvenance`
  为冻结结果/来源对象。

### `evaluation.py` — 纯指标与判定

- `compute_publish_interval_metrics(published_ats, deadline_s)`：发布间隔
  `n_intervals` / `p50_s` / `p95_s` / `p99_s` / `max_s` / `deadline_s` /
  `deadline_overruns`；少于 2 条记录时分位值与 `deadline_overruns` 为 `null`，
  置 `unavailable=True` + `unavailable_reason`（不得记 0 通过）。
- `compute_tracking_error_metrics(pairs)`：每关节 `rms_rad` / `max_rad` + `n_matched`；
  无配对时 `null`、`n_matched=0`、`unavailable=True`。配对规则：每条发布与接收时刻
  严格晚于 `published_at` 的最早未消费反馈帧，帧身份 `(received_at, sequence)` 去重。
- `evaluate_diagnostic(records, config)`：按旧 `finalize()` 阈值与原因顺序组装判定——
  aborted 最高优先；发布间隔超期判据 `> 1.5 × 期限`（含 `1e-9` 容差）；目标跨度
  `< 0.5 × expected` 失败、等于边界不失败；缺阈值不通过；无配对样本 `unavailable`
  不得以零误差通过；停止延迟只认反馈侧口径。
- 本层不接触文件、时钟、arm、Git：阈值/边界测试可完全手工构造证据。
- `evaluate_acceptance(records, config, *, joint_tracking=None)`（分级验收判定）：
  发布间隔超期与旧诊断同口径（只看 `kind=active`），`publisher_write` 的
  `outcome=error` / `write_result=False` 原始事件判 fail 并计数；
  `single_joint`/`multi_joint` 的 verdict 只由 `checks["joint_tracking"]` 决定，
  旧 `tracking_metrics` 仅作参考；相位判定同时要求“覆盖 + 配对 + 无过时 + RMS +
  **实际响应比 ≥ 0.5**”（`actual_response_ratio`/`response_ok`，静止/反向不得通过，
  原因前缀 `实际响应不足：`），并由 `evaluate_acceptance` 强制要求 06/07 携带
  `joint_tracking`（缺失 → `缺少关节跟踪证据：`，`all_phases_passed is not True` →
  `关节跟踪未通过：`）；`wave` 由 `_evaluate_continuous_joint_window` 做峰值覆盖/
  首帧连续性/配对/RMS/响应比判定。
  基础 `point_to_point` 在冻结增量含非零项时由 `_acceptance_motion_response` 追加实际运动
  响应证据（`tracking_metrics["motion_response"]` append-only；锚点=首个有效样本，反馈归属
  时刻前最近成功发布；响应比 ≥0.5，静止/反向不得通过），`checks` 键集合不变。

### `writing.py` — 摘要装配与文件写出

- `build_summary(records, config, evaluation, provenance, *, send_accepted_code)`：
  纯组装 JSON 摘要（根键 `schema/records_format/generated_at_utc/verdict/reasons/mode/
  config/
  provenance/session/counts/publish_metrics/tracking_metrics/stop/npz_notes`；
  `records_format` 恒为 `r1d_records_v2`），
  `send_accepted_code` 显式注入。返回普通可变 `dict`（调用方可在写盘前追加字段/
  降级 verdict）；三组指标只是浅拷贝，嵌套结构仍与 evaluation 共享，按只读使用。
- `write_raw_artifacts(output_dir, records, *, send_code_names)`：写 3 个 CSV
  （publish / samples / send；列序、`None` 空串、浮点 `repr`、`success` 0/1 与旧一致）
  与 NPZ（22 键固定顺序：首键 `records_format` 标量、发送时刻键
  `send_call_started_at`/`send_call_returned_at`，其余同旧；矩阵 `(N,7)`/`(N,35)`，
  空 `(0,7)`/`(0,35)`，缺值 `NaN`，
  `sequence=None→-1`，`kind` 编码 `active=0`/`stop=1`/未知 `-1`）。
- 写盘门禁（S3）：`write_raw_artifacts`/`write_acceptance_artifacts` 在**任何目录
  创建/文件打开前**统一校验发送调用时刻（`None`/非有限/`returned < started` →
  `ValueError`，零 IO；零发送行合法）。
- `write_summary(output_dir, summary)`：`ensure_ascii=False, indent=2,
  allow_nan=False` + 尾换行写出 `diagnostic_summary.json`。
- 目录/文件异常**逐阶段向上抛出**，本层不吞错、不改 verdict。

## 集成边界（快照所有权与来源注入）

`_DiagnosticCollector.finalize()` 在 **cleanup 之后**冻结一次证据快照，评估/摘要/raw
写盘消费**同一对象**；`finally` 清空槽。外部来源只在集成边界读取一次
（`_git_commit_sha()` 与 UTC 时间），再以 `DiagnosticProvenance` 显式注入纯层。
失败/异常/Ctrl+C 一律先 cleanup 后 finalize；`read_only` 不 activate、不 send，
出现实际发布记录即失败——这些驱动与停止所有权仍由集成边界持有。

写盘失败的裁决在集成边界统一处理：仅初始 `pass` 降级为 `fail` 并追加原失败理由，
`fail`/`aborted` 不被反转（`artifacts=null` + `artifact_write_error`）。

## 边界与验收状态

- 本子包为纯数据/纯函数层，不含 CLI；实际诊断入口仍是
  [`scripts/tools/test_unitree_r1d.py`](../../../../scripts/tools/test_unitree_r1d.py)
  （read_only 缺省）。分级验收入口 `run_r1d_acceptance` 属 S4–S6 交付，是否复用
  本子包证据契约待定稿时核对（TODO(S6)）。
- 阶段 5 重演配置/纯评估（`replay_config.py`/`replay_evaluation.py`）由
  `src/real/r1d/trajectory_replay.py` 消费，已实现并通过离线/fake 测试；**未实机验证**。
- R1-A7-D 红线不变：G3 实机只读 / G4 运动前冻结 / G5 实机验收均**未启动/未验收**，
  未实机验证前不得宣称实机能力；本子包改动不新增任何硬件授权。
- 测试（不接触硬件）：

```bash
python -m pytest tests/test_r1d_diagnostic_records.py \
  tests/test_r1d_diagnostic_evaluation.py tests/test_r1d_diagnostic_writing.py \
  tests/test_r1d_diagnostic_logging_compat.py -q

# 阶段 5 重演纯层（模板加载/纯校验/纯评估，离线，不接触硬件）
python -m pytest tests/test_r1d_replay_diagnostics.py -q
```

## 兼容路径说明

- 旧路径 `src/real/diagnostics/`（含其 README）保留拆分前说明作为迁移历史；其中
  “旧模块是唯一集成边界”现指 `src/real/r1d/r1d_diagnostics.py`。本文件与实现同包，
  契约以本文件为准；两者出现冲突时按本文件与源码核对。

## 相关文档

- R1D 机体子包：[../README.md](../README.md)
- 真机边界层总览：[../../README.md](../../README.md)
