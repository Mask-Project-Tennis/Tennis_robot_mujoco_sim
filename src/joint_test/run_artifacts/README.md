# run_artifacts — 运行产物与 RunContext 深模块包

`src.joint_test.run_artifacts` 承接原 `src/joint_test/artifacts.py` 的实现；旧路径保留为
**同对象兼容 facade**，不复制实现。职责：运行 metadata/计划规范化、代码来源记录、
原子文件持久化、`RunContext` 运行目录状态机（点/扫频身份、产物登记、完成/失败收尾）。

## 模块布局

| 文件 | 职责 |
|---|---|
| `contracts.py` | 公开常量、`PointContext` 与内部契约类型 |
| `json_codec.py` | 严格 JSON 数据变换（依赖根纯数据变换层）：`_json_safe` 递归安全化，非有限浮点抛 `ValueError`；`normalization` 与 `persistence` 共用 |
| `normalization.py` | metadata/plan/产物声明/配置规范化与校验 |
| `metadata.py` | `build_point_plan_entry`、唯一 `build_run_metadata` |
| `persistence.py` | 原子 JSON 写、文件映射校验、运行目录创建 |
| `seams.py` | 受支持运行期 patch seam 的单一可变引用点：`datetime` 与 `write_json_atomic`（默认 `None` 表示用实现层默认原子写） |
| `provenance.py` | 代码来源采集（git rev-parse/status）与错误记录 |
| `context.py` | `RunContext` 状态机与 `create_run` |
| `__init__.py` | 公开入口（10 项），仅重导出同一对象 |

## 稳定 API

`create_run`、`RunContext`、`PointContext`、`build_run_metadata`、`build_point_plan_entry`
及 5 个常量。`RunContext` 是唯一状态提交者：候选 manifest 先原子写成功，再提交内存状态；
部分成功文件账本不丢；sweep→single→sweep、运动前产物声明、PNG 开关、覆盖拒绝与首异常语义不变。

## 兼容 seam

历史测试 monkeypatch `src.joint_test.artifacts` 的 `_write_json_atomic`（11 处）、`datetime`、
`subprocess` 与 `RunContext.allocate_point`。`datetime` 与 `_write_json_atomic` 是受支持的
可变引用点：旧 facade 的 `_FacadeModule.__setattr__` 把对 `src.joint_test.artifacts.datetime` /
`_write_json_atomic` 的赋值同步到 `run_artifacts.seams`；实现层只在调用期读该 seam
（`seams.datetime`、`seams.write_json_atomic`），不在运行期查找或 import 旧 facade，
本包不得出现 `sys.modules` 反读 facade。旧 facade 显式重导出这些名字且转发同一对象
（`is` 相同）：`datetime`/`subprocess`（标准库对象）、`_write_json_atomic`（实现层函数）、
`_json_safe`（实现位于 `json_codec`）。历史 11 处 `_write_json_atomic` patch 与 `datetime`
patch 语义保持不变；`subprocess` 与 `RunContext.allocate_point` 的 patch 依赖同一对象身份同样生效。
`provenance` 的项目根探测与拆分前 `Path(__file__).parents[2]` 等价，不得改变 code_sha/code_dirty 语义。

## 验证

- F 基线：`evidence/C0/F-baseline/baseline.json` C4 5 场景（目录/文件字节与稳定 manifest 摘要对照）。
- 测试：`tests/test_joint_tracking_artifacts.py`、`test_joint_tracking_run_context.py`、
  `test_joint_tracking_cli_artifacts.py`、`test_joint_tracking_batch_config.py`、
  `tests/test_joint_tracking_run_artifacts_seams.py`（C-RV1 旧入口时间/写盘注入与单向依赖防退化）等。
