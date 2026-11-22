# tuning_gates — R1D V12 T7 调参门禁深模块包

`scripts.exp.tuning_gates` 承接原 `scripts/exp/r1d_tuning_gates.py`（3718 行）的实现；旧路径保留为
**兼容 facade**（转发同一批导出对象），不复制实现。职责：阶段闭合状态计算、阶段决策 v2、冻结身份的采集/校验/
持久化，以及阶段启动前置校验（候选清单、P4 锁、冻结输入复核）。本包只做结构搬迁，行为、
异常类型与消息、持久化键集合、摘要口径与迁移前实现完全一致。

## 模块布局

| 文件 | 职责 |
|---|---|
| `errors.py` | `GateError(ValueError)`、`PhaseNotClosedError`、`FreezeError` |
| `constants.py` | schema 名、冻结检查/必填字段、阶段状态集合、默认仓库根、固定输入排除表等常量 |
| `digests.py` | 时间/JSON 归一、SHA 校验与摘要、任务 payload、`_selected_digest`/`_payload_digest` |
| `closure.py` | 结果行分类、mode 统计、`phase_completion_status` 阶段闭合判定（返回 19 键） |
| `decisions.py` | `write_phase_decision`/`validate_phase_decision`、下一阶段选源校验 |
| `identity.py` | 环境/代码身份、固定输入清单、候选清单、冻结记录写读与校验（含延迟 import：模型依赖与候选生成） |
| `start.py` | `validate_phase_start`：上一决策、P4 锁、P0 身份与冻结输入复核（含延迟 import：候选生成） |
| `seams.py` | 3 个可 patch 引用的唯一可变量：`collect_code_identity`、`installed_environment`、`build_candidate_manifest` |
| `__init__.py` | 公开入口（`__all__` 24 项），仅重导出同一对象 |

私有 helper 由旧 facade 从上述子模块逐名转发，因此旧命名空间保持逐名可访问；`__init__` 不批量
re-export 私有名（避免 lint 噪声，先例同 `scripts.exp.tuning_evidence`）。

## 何时读

- 需要阶段闭合/决策、冻结身份或启动门禁时，优先 import 本包（`from scripts.exp.tuning_gates import ...`）或
  `scripts.exp.r1d_tuning_gates` 兼容路径（模块对象不同，公开导出对象同一）。
- 需要 monkeypatch 身份/环境/候选清单构造时，patch **旧 facade 模块属性**即可（见下节 patch seam）。
- 不要在外部复抄候选生成/解析/评分或摘要公式，一律调用本包/schema 的入口。

## 最小用例

`phase_completion_status(tasks, rows)` 的参数顺序是**先 tasks 后 rows**：`tasks` 是本阶段计划任务
（v2 `TaskSpec` 序列），`rows` 是该阶段**全部**规范结果行（同一任务允许有多条 attempt）。返回
19 键字典：`campaign_id`、`phase`、`planned_tasks`、`terminal_tasks`、`terminal_task_ids`、
`missing_task_ids`、`invalid_task_ids`、`unknown_task_ids`、`interrupted_task_ids`、
`unexpected_task_ids`、`duplicate_task_ids`、`legacy_task_ids`、`unverified_task_ids`、
`status_counts`、`per_mode`、`phase_closed`、`reasons`、`task_categories`、
`terminal_attempt_ids`；阶段是否闭合只看 `phase_closed`。空 `tasks` 或空 `rows` 一律为 `False`；
非映射行或缺少合法 `task_id` 的行直接抛 `GateError`。

下面的例子是**纯内存**的闭合判定（不读 campaign 目录、不加载模型、不启动仿真）。在仓库根目录
用 stdin 执行 `python - <<'PY'`（当前目录会进入 `sys.path`）：

```python
from scripts.exp.r1d_tuning_schema import (
    TASK_SCHEMA_VERSION_V2,
    PhysicalCondition,
    TaskSpec,
    build_task_identity,
    compute_task_id,
    task_payload_digest,
)
from scripts.exp.tuning_gates import phase_completion_status
from src.sim.episode.evaluation_protocol import EvaluationProtocol

condition = PhysicalCondition("nominal", 1.0, 1.0, 1.0, None, "示例条件")
protocol = EvaluationProtocol()
payload = {
    "mode": "torque",
    "effective_config": {"seed": 0},
    "task_overrides": {},
    "ball_initial_state": {"position": [0.0, 0.0, 1.0]},
    "physics_condition": condition.to_dict(),
    "evaluation_protocol": protocol.to_dict(),
}
payload_sha256 = task_payload_digest(payload)
identity = build_task_identity(
    code_identity_hash="c" * 64,
    physics_model_hash="p" * 64,
    mode="torque",
    candidate_id="base",
    case_id="P1-torque-base",
    physics_condition=condition,
    evaluation_protocol_hash=protocol.hash,
    phase="P1",
    campaign_id="demo",
    payload_sha256=payload_sha256,
)
task = TaskSpec(
    schema_version=TASK_SCHEMA_VERSION_V2,
    task_id=compute_task_id(identity),
    campaign_id="demo",
    phase="P1",
    mode="torque",
    candidate_id="base",
    case_id="P1-torque-base",
    physics_condition_id=condition.condition_id,
    evaluation_protocol_hash=protocol.hash,
    code_identity_hash="c" * 64,
    physics_model_hash="p" * 64,
    identity=identity,
    argv=(),
    task_overrides=payload["task_overrides"],
    effective_config=payload["effective_config"],
    ball_initial_state=payload["ball_initial_state"],
    physics_condition=payload["physics_condition"],
    evaluation_protocol=payload["evaluation_protocol"],
    inputs={},
    task_payload_sha256=payload_sha256,
)
# 规范结果行：合法终态 = status 属于终态 + validation_status=validated + 可核验 resolution_sha256
row = {
    "task_id": task.task_id,
    "attempt_id": "attempt-0001",
    "phase": "P1",
    "campaign_id": "demo",
    "status": "ok",
    "validation_status": "validated",
    "diagnostic_status": "known",
    "resolution_sha256": "a" * 64,
}
status = phase_completion_status([task], [row])
print(status["phase_closed"])  # True
```

`validate_phase_start` 依赖真实 campaign 的冻结记录与前序证据，不能脱离 campaign 独立成功，
因此不提供“照抄即通过”的示例；准确签名如下：

```python
validate_phase_start(
    config, root, phase, tasks,
    *, workers: int, timeout_s: float,
    repo_root: Path = _DEFAULT_REPO_ROOT,
    previous_rows: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]
```

（`config`/`root`/`tasks` 由真实 campaign 提供；`_DEFAULT_REPO_ROOT` 是包内仓库根常量。）
返回字典用 `"ok": True` 表示通过（**没有** `"status"` 字段）：基础字段
`ok`/`phase`/`campaign_id`/`workers`/`timeout_s`/`task_count`；P0 追加
`code_identity_hash`/`code_commit`/`checks`；P1 追加
`freeze_path`/`freeze_sha256`/`p0_tasks_sha256`/`p0_summary_sha256`/`environment`/
`code_identity_hash`/`code_commit`/`checks`；P2–P4 追加 `freeze_path`/`freeze_sha256`/
`environment`/`code_identity_hash`/`code_commit`/`checks` 以及前序决策摘要
`previous`/`decision_path`/`decision_sha256`/`decision`/`previous_tasks_sha256`/
`source_evidence_sha256`；P4 再追加 `lock_path`/`lock_sha256`/`lock`。

真实调用形如（入口见 `scripts/exp/run_r1d_tuning.py`）：

```python
from scripts.exp.tuning_gates import validate_phase_start

# config/root/tasks 来自真实 campaign；previous_rows 由证据层按上一阶段任务清单
# 逐 attempt 收集（scripts.exp.tuning_evidence.collect_phase_canonical_rows）。
result = validate_phase_start(
    config, root, "P2", tasks,
    workers=4, timeout_s=600.0,
    previous_rows=previous_rows,
)
print(result["ok"])
```

各阶段前置（缺一项即抛 `GateError`/`FreezeError`，不存在“空跑即成功”）：

- 通用：`workers`/`timeout_s` 为正；任务 `task_id` 唯一、`phase`/`campaign_id` 与 config 一致、
  均为 v2 可执行任务；P0/P1 任务必须非空，P2–P4 允许为空（表示全部 mode 停止）；
  `root` 必须已存在。
- P0：要求干净 checkout（`dirty=False`），当前代码身份摘要与 `config.code_identity` 一致，
  且 P0 任务的 `code_identity_hash` 等于当前摘要。
- P1：`reports/freeze.json` 存在并通过 `validate_freeze(verify_current=True)` 全量校验
  （代码身份/环境/固定输入/候选清单等）；冻结 `workers`/`timeout_s` 与本次一致，P1 任务
  `code_identity_hash` 等于冻结值；`tasks/P0.jsonl` 与 `reports/P0_summary.json` 的摘要
  等于冻结记录。
- P2–P4：先做与 P1 相同的冻结全量校验（resume/dry-run/空任务计划都不豁免）；再要求前序
  阶段 `decisions/<前一阶段>.json`（v2 决策）与 `tasks/<前一阶段>.jsonl` 存在且互相一致，
  且**必须**传入 `previous_rows`（前一阶段全部经验证规范行，缺失直接报错，禁止只核 hash
  外形而不重算证据摘要）；本阶段各 mode 候选集合必须恰等于前序决策 `selected`，`selected`
  非空时还须加入该 mode 的 baseline（即 `selected ∪ baseline`，该 mode 停止时为 `∅`）。
- P4：额外要求 `decisions/P4_lock.json`，锁参候选必须来自 P3 决策 `selected` 且出现在
  P4 任务清单中。

旧路径 `scripts.exp.r1d_tuning_gates` 是**兼容 facade 模块**：它与 `scripts.exp.tuning_gates` 是两个不同的
模块对象（模块级 `is` 为 `False`），但包 `__all__` 的 24 个公开导出对象在 facade 上逐项 `is` 同一
（仅转发、不复制实现），因此上面的 import 可等价替换。

## 合同（迁移不得改变）

- 结果行键集合、阶段闭合 19 键返回、`excluded` 顺序、摘要公式（`candidates_sha256`、`_selected_digest`/
  `_payload_digest`）、冻结记录 16 个必填字段与 7 项检查、清单引用名与持久化文件布局原样不变。
- 异常类型与消息前缀、触发顺序不变：`GateError`/`PhaseNotClosedError`/`FreezeError` 及其
  `ValueError` 基类关系、旧 `stats`/`decisions` 目录拒绝、未闭合禁止晋级、全 miss 推断语义。
- 默认参数（`repo_root=_DEFAULT_REPO_ROOT` 等）值不变；`_DEFAULT_REPO_ROOT` 仍指向仓库根。
- 依赖方向：仅标准库 + `scripts.exp.r1d_tuning_schema` + 包内模块；不得 import runner/extractor/cases/evidence。
  延迟 import 只有 identity/start 中的模型依赖闭包与候选生成（原因：避免 import 期加载重依赖）。
- import 期无模型加载、无线程、无写盘；无动态 import；不复制候选生成/解析/评分。

## patch seam 设计

历史测试与消费者在旧模块上执行 `monkeypatch.setattr(gates, "collect_code_identity" | "installed_environment" |
"build_candidate_manifest", ...)`。实现模块的所有调用点统一经 `seams.xxx(...)` 取值：

- `seams.collect_code_identity` 初始绑定 schema 的 `collect_code_identity`；
- `seams.installed_environment`、`seams.build_candidate_manifest` 由 `identity.py` 定义后回填（模块末尾赋值）；
- 旧 facade 的 `_FacadeModule.__setattr__` 把三个名字的写入同步到 `seams`，读取时仍是 facade 属性；
- `validate_phase_start` 由 runner 以模块属性调用，facade 重导出同一对象即可，无需 seam 垫片。

因此不得在实现模块内用本地 `from ... import name` 后直接按名字调用这三个 seam（会静默绕过 patch），
也不得用延迟 import 制造循环。

## 验证

- 现行回归入口：`tests/test_r1d_tuning_gates.py`（闭包/决策 v2/冻结/启动校验）、
  `tests/test_r1d_tuning_freeze_chain.py`、`tests/test_r1d_tuning_cli_entry.py`、
  `tests/test_r1d_tuning_evidence_pipeline.py`、`tests/test_r1d_tuning_stage_contracts.py` 等。
- 迁移前本地过程记录、不随仓库分发、非当前复测依据。
