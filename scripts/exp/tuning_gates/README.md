# tuning_gates — R1D V12 T7 调参门禁深模块包

`scripts.exp.tuning_gates` 承接原 `scripts/exp/r1d_tuning_gates.py`（3718 行）的实现；旧路径保留为
**同对象兼容 facade**，不复制实现。职责：阶段闭合状态计算、阶段决策 v2、冻结身份的采集/校验/
持久化，以及阶段启动前置校验（候选清单、P4 锁、冻结输入复核）。本包只做结构搬迁，行为、
异常类型与消息、持久化键集合、摘要口径与旧实现（F 基线）完全一致。

## 模块布局

| 文件 | 职责 |
|---|---|
| `errors.py` | `GateError(ValueError)`、`PhaseNotClosedError`、`FreezeError` |
| `constants.py` | schema 名、冻结检查/必填字段、阶段状态集合、默认仓库根、固定输入排除表等常量 |
| `digests.py` | 时间/JSON 归一、SHA 校验与摘要、任务 payload、`_selected_digest`/`_payload_digest` |
| `closure.py` | 结果行分类、mode 统计、`phase_completion_status` 阶段闭合判定（21 键返回） |
| `decisions.py` | `write_phase_decision`/`validate_phase_decision`、下一阶段选源校验 |
| `identity.py` | 环境/代码身份、固定输入清单、候选清单、冻结记录写读与校验（含延迟 import：模型依赖与候选生成） |
| `start.py` | `validate_phase_start`：上一决策、P4 锁、P0 身份与冻结输入复核（含延迟 import：候选生成） |
| `seams.py` | 3 个可 patch 引用的唯一可变量：`collect_code_identity`、`installed_environment`、`build_candidate_manifest` |
| `__init__.py` | 公开入口（`__all__` 24 项），仅重导出同一对象 |

私有 helper 由旧 facade 从上述子模块逐名转发，因此旧命名空间保持逐名可访问；`__init__` 不批量
re-export 私有名（避免 lint 噪声，先例同 `scripts.exp.tuning_evidence`）。

## 何时读

- 需要阶段闭合/决策、冻结身份或启动门禁时，优先 import 本包（`from scripts.exp.tuning_gates import ...`）或
  `scripts.exp.r1d_tuning_gates` 兼容路径（同一对象）。
- 需要 monkeypatch 身份/环境/候选清单构造时，patch **旧 facade 模块属性**即可（见下节 patch seam）。
- 不要在外部复抄候选生成/解析/评分或摘要公式，一律调用本包/schema 的入口。

## 最小用例

```python
from scripts.exp.r1d_tuning_gates import phase_completion_status, validate_phase_start

status = phase_completion_status(rows)  # 结果行列表 -> 阶段闭合状态（21 键）
decision = validate_phase_start(config, root, "P2", tasks, workers=4, timeout_s=600.0)
print(decision["status"])
```

## 合同（迁移不得改变）

- 结果行键集合、阶段闭合 21 键返回、`excluded` 顺序、摘要公式（`candidates_sha256`、`_selected_digest`/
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

- 迁移证据：`/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/pre-tuning-structure-v1/evidence/C3/owner/report.md`
  （F 100 场景行为对照、逐节点源码/签名/常量对照、seam patch 运行时核验、pytest/静态检查结果）。
- 相关测试：`tests/test_r1d_tuning_gates.py`、`tests/test_r1d_tuning_freeze_chain.py`、`tests/test_r1d_tuning_cli_entry.py`、
  `tests/test_r1d_tuning_evidence_pipeline.py`、`tests/test_r1d_tuning_stage_contracts.py` 等。
