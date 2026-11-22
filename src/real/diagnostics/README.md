# src.real.diagnostics — R1D 诊断纯数据子包

本子包把 R1D 现场诊断（`read_only` / 低速 `tracking`）中的**证据快照、纯评估、
摘要与写盘**从执行器/驱动生命周期中拆出，作为可独立测试的纯数据层。行为语义与
拆分前一致；旧模块 [`src/real/r1d_diagnostics.py`](../r1d_diagnostics.py) 仍是唯一
集成边界（配置、执行器、采集、cleanup/wait/stop、外部 Git/UTC 来源、旧公共导出）。

## 依赖方向

```
records ← evaluation                    （新包内部：evaluation 只依赖 records）
records ← writing                       （新包内部：writing 只依赖 records）
evaluation 与 writing 互不导入、互不依赖（并行消费 records 的纯数据）
records/evaluation/writing ──×──> src.real.r1d_diagnostics     （禁止反向 import）
旧模块 r1d_diagnostics.py ──> 新包（组合调用 + 同对象兼容重导出）
```

- 新包不 import 驱动、SDK、DDS、MuJoCo，也不在 import 期启动线程、读取环境、
  查询 Git 或写文件；`records` 不持有 arm/线程/时钟/输出目录。
- 旧模块路径保留兼容入口时**同一对象转发**（`is` 同一对象），不保留第二份实现：
  `compute_publish_interval_metrics` / `compute_tracking_error_metrics` /
  `evaluate_diagnostic` / `build_summary` / `write_raw_artifacts` / `write_summary`
  以及旧私有名（`_pair_feedback_frames`、`_PUBLISH_INTERVAL_*`、`_PUBLISH_KIND_CODES`、
  `_NPZ_*`）均从本包同对象重导出。

## 模块职责

### `records.py` — 证据模型与冻结快照

- 行类型（`TypedDict`）：`SampleRecord`（12 键，含完整 35 槽帧与错误降级列）、
  `SendRecord`、`PublishRecord`、`StatusEvent`、`StopInfo`；`None` 表示该类证据不可得，
  不编造数值。
- `DiagnosticRecords`（frozen dataclass）：字段绑定冻结、行容器为 `tuple`；
  `snapshot_records(...)` 对每行做一份**新的行 `dict`**，其中 `ndarray` 值复制并
  置只读（写入抛 `ValueError`），其他值原样保留（不承诺任意层级深复制，嵌套可变
  对象仍可能与源共享）；行 `dict` 本身可改（改行不影响源证据），消费方约定
  按只读使用。`stop_info` 同样经 `_copy_row` 处理；
  `reasons`/`notes` 保序不去重；中止、未完成、时钟共享、完整帧可用与帧对齐标志随快照冻结。
- `snapshot_records(...)`：**唯一的快照构造入口**。调用后源容器/源数组的后续改动
  不影响快照中的行集合与数组内容；重复评估不累积、不改写输入。
- `DiagnosticConfigView`（`runtime_checkable` Protocol）：只读 16 字段 +
  `expected_target_span_rad()`，evaluation/writing 不依赖具体配置类。
- `DiagnosticEvaluation`（冻结判定结果：`publish_metrics` / `tracking_metrics` /
  `stop_metrics` / `verdict` / `reasons`）与 `DiagnosticProvenance`（显式注入的
  `generated_at_utc` / `code_sha` / `code_sha_error` / `sdk_version` / `schema_version`）。

### `evaluation.py` — 纯指标与判定

- `compute_publish_interval_metrics(published_ats, deadline_s)`、
  `compute_tracking_error_metrics(pairs)`、`_pair_feedback_frames(publish_rows, sample_rows)`
  与旧实现逐字段一致（含 unavailable 口径与对齐规则文案）。
- `evaluate_diagnostic(records, config) -> DiagnosticEvaluation`：按旧 `finalize()`
  的阈值与原因顺序组装判定——aborted 最高优先且中止说明置首；发布间隔超期
  （严格 `> 1.5×期限 + 1e-9`）；仅成功且目标有限的 `active` 记录 >= 2 条才比较实际
  目标跨度——跨度直接取发布记录中的 **SDK 侧原值**（不按 sign/offset 换算），
  `< 0.5×expected` 失败、等于边界不失败；sign/offset 只用于把 SDK 侧目标换算成
  模型序目标以计算配对跟踪误差；缺阈值不通过；无配对样本
  `unavailable` 不得以零误差通过；停止延迟只认反馈侧口径。`reasons` 为局部副本
  逐项追加，不去重、不写回；`notes` 不参与判定。
- 本层不接触文件、时钟、arm、Git：阈值/边界测试可完全手工构造证据。

### `writing.py` — 摘要装配与文件写出

- `build_summary(records, config, evaluation, provenance, *, send_accepted_code)`：
  纯组装旧 `finalize()` 的 JSON 摘要（根键 `schema/generated_at_utc/verdict/reasons/
  mode/config/provenance/session/counts/publish_metrics/tracking_metrics/stop/npz_notes`），
  `send_accepted_code` 显式注入，不导入驱动、不查询 Git/时间。返回**普通可变
  `dict`**（调用方可在写盘前追加字段/降级 verdict）：`publish_metrics` /
  `tracking_metrics` / `stop` 三组只是对 `DiagnosticEvaluation` 对应指标的
  `dict()` 浅拷贝，嵌套结构（如 `per_joint` 列表、`status_events` 元素）仍与
  evaluation 共享，消费方按只读约定使用、不就地修改共享部分。
- `write_raw_artifacts(output_dir, records, *, send_code_names)`：写 3 个 CSV
  （publish / samples / send；列序、`None` 空串、浮点 `repr`、`success` 0/1 与旧一致）
  与 NPZ（20 键固定顺序；矩阵 `(N,7)`/`(N,35)`，空 `(0,7)`/`(0,35)`，`float64`/`int64`，
  缺值 `NaN`，`sequence=None→-1`，`kind` 编码 `active=0`/`stop=1`/未知 `-1`）。
  返回文件名映射。
- `write_summary(output_dir, summary)`：`ensure_ascii=False, indent=2,
  allow_nan=False` + 尾换行写出 `diagnostic_summary.json`。
- 目录/文件异常**逐阶段向上抛出**，本层不吞错、不改 verdict。
- 写盘失败的裁决在旧模块 `finalize()` 集成边界统一处理：仅初始 `pass` 降级为
  `fail` 并追加原失败理由，`fail`/`aborted` 不被反转；`artifacts=None` +
  `artifact_write_error` 如实记录。

## 旧模块集成（快照所有权与来源注入）

`_DiagnosticCollector.finalize()` 在 **cleanup 之后**冻结一次证据快照，存入
`_finalizing_records` 槽，`evaluate_diagnostic` / `build_summary` /
`_write_artifacts`（raw writer）消费**同一对象**；`finally` 清空槽。直接调用
（不经过 run 生命周期）时 `_write_artifacts()` 无参仍可用：槽为空则即时构造临时
快照。外部来源只在旧边界读取一次：`_git_commit_sha()` 与 `datetime.now(timezone.utc)`
仍在旧模块运行时查找（保留旧 monkeypatch 路径），再以 `DiagnosticProvenance`
显式注入纯层。

失败/异常/Ctrl+C 一律先 cleanup 后 finalize；`read_only` 不 activate、不 send，
出现实际发布记录即失败——这些驱动与停止所有权**未迁移**，仍由旧模块持有。

日志兼容（A07）：拆分前阈值判定经 `self.fail()` 先记 `logger.error("诊断失败原因：%s")`
再追加原因；拆分后阈值原因由纯评估层生成，**旧模块 `finalize()` 在评估后把这批
新产生的失败原因逐条补记同一 ERROR 日志**（logger 仍为 `src.real.r1d_diagnostics`），
顺序与 `summary["reasons"]` 中对应项一致。采集/停止阶段已由 `fail()` 记录的原因
不重复记录；`abort()` 的中止说明与「内部错误」兜底原因在拆分前也不经 `fail()`，
故不补记。纯 `evaluation.py` / `writing.py` 不写日志。

## 边界与验收状态

- 本包为纯数据/纯函数层，不含 CLI；实际诊断入口仍是
  [`scripts/tools/test_unitree_r1d.py`](../../../scripts/tools/test_unitree_r1d.py)（read_only 缺省）。
- R1-A7-D 阶段 4 红线不变：G3 实机只读 / G4 运动前冻结 / G5 实机验收均**未启动/未验收**，
  未实机验证前不得宣称实机能力；本包改动不新增任何硬件授权。
- 测试（不接触硬件）：

```bash
conda run -n mujoco_tennis python -m pytest \
  tests/test_r1d_diagnostic_records.py tests/test_r1d_diagnostic_evaluation.py \
  tests/test_r1d_diagnostic_writing.py tests/test_r1d_diagnostics.py -q
```

## 相关文档

- 旧模块兼容入口与产品契约：[`src/real/r1d_diagnostics.py`](../r1d_diagnostics.py)
- 真机边界与 R1D 现场规程：[`src/real/README.md`](../README.md)、
  [`docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md`](../../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)
