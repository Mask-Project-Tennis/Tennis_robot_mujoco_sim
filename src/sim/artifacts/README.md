# `src/sim/artifacts` — V12 回合产物子包（D1/S1 拆分；B2 提交事务与受控读取）

本包由原 2804 行单文件 `src/sim/episode_artifacts.py` 机械拆分而来（D1）。
拆分只移动定义、不改变行为：函数/类实现逐字迁移，旧路径
`src.sim.episode_artifacts` 保留为纯 facade（同名重导出，`is` 相同、
`__module__` 指向新模块）。

D1 之后，原 `serialization.py` 中 16 个基础函数（哈希、行尾归一化、JSON
规范化、配置字典往返、仓库根与快照角色路径解析）迁到三个同级基础模块
`encoding.py` / `config_codec.py` / `source_paths.py`（S1，
`artifacts-dependency-v1`）。函数体与签名逐字保留；`serialization.py` 以
显式 `as` 重导出同一对象，旧导入路径不复制实现；迁移函数的 `__module__`
如实指向新定义模块。D1 时期 `dependencies → serialization`（模块级）与
`serialization → dependencies`（`build_episode_payload` 内函数级 import）构成
双向知识依赖；S1 后 `dependencies` 不再 import `serialization`，序列化侧只
保留 payload 组装所需的函数内引用。

B2（`r1d-sim-integrity-v1`，合同 T1–T8）新增 `transaction.py`，把
`v12_episode.json` / `v12_episode.npz` / `snapshot/` / 可选兼容投影
`r1d_episode.*` 作为**同一个提交**发布，并新增提交清单
`artifact_commit.json` 与受控读取会话。本文件是产物发布/读取协议的模块级
事实来源：发布侧（`transaction.py` + `snapshot.py` 写链）与读取侧
（`validation.py` / `materialization.py` / `replay.py`）在 B2/S5 均已按本
协议实现（`load_episode_artifacts` 经 `load_artifact_view` 受控读取；回放
bundle 由 `replay.py` 私有 registry 绑定规范化目录 + generation）。协议行为
见下文“B2 产物提交协议”。实现与本文若有差异，以代码和交付证据为准，并在
合并前更新本节。

## 模块边界与依赖方向

```
types
  ↑
encoding           哈希 / 行尾归一化 / JSON 规范化 / 资产集合摘要 / JSON 读取
  ↑
config_codec       ResolvedV12Config 字典往返
  ↑
source_paths       仓库根 / profile / model / 快照角色路径

transaction    →  types, encoding（+ 标准库/numpy）        锁/标记/暂存/清单/受控读取
serialization  →  encoding, config_codec, source_paths
serialization  →  dependencies（仅 build_episode_payload 函数内运行期 import）
dependencies   →  encoding, config_codec, source_paths
snapshot       →  serialization, dependencies, encoding, source_paths, transaction（发布）
validation     →  dependencies, encoding, config_codec, source_paths, transaction（受控读取）
materialization→  validation, dependencies, encoding, config_codec, source_paths
replay         →  materialization, validation
consumer_io    →  transaction, types（scripts 侧消费者的统一受控读取入口；
                  仅内部使用，不导出到包 `__init__`/facade）
```

上图只画跨模块直接依赖；每个模块还依赖 `types.py`。`serialization` 仅在
`build_episode_payload` 函数内 import `dependencies._assets_section`
（保持原有函数内引用位置，不承诺首次加载时刻），模块级无回边。S5 归位的
`snapshot.write_v12_r1d_artifacts` 与 `replay.replay_r1d_episode` 复用既有
模块，未新增模块或依赖边。

依赖是单向的：下层不得 import 上层。`transaction.py` 是最底层的**文件系统
事务**模块，只依赖 `types.py` / `encoding.py`、标准库与 numpy，不得 import
`serialization` / `dependencies` / `snapshot` / `validation` /
`materialization` / `replay`，也不得 import 任何回合编排或 runner 代码；
`snapshot`（发布）与 `validation`（受控读取）可以依赖它，反向不允许。三个
基础模块（`encoding` / `config_codec` / `source_paths`）不得 import
`transaction` / `serialization` / `dependencies` / `snapshot` / `validation` /
`materialization` / `replay`、旧 facade 或 `src.sim.episode.execution`
（它们保留的既有跨包函数内引用见下节“允许依赖”）。
任何模块都**禁止**反向 import `src.sim.episode_artifacts`（旧 facade）或
`src.sim.episode.execution`：兼容投影数据只能由调用方通过 `CompatProjection`
传入，子包不认识 runner。旧 `src.sim.r1d_runner` 已随 B2/S6 退休；其唯一 v1
兼容投影写入口已归位本子包 `snapshot.write_v12_r1d_artifacts`。实现模块的显式运行期
import 图必须无环，由 `tests/test_artifact_dependency_direction.py` 静态校验
（含函数内 import、相对导入、`TYPE_CHECKING` 分支与字面量动态导入）。

## 模块职责

| 模块 | 职责 | 主要符号 |
|------|------|----------|
| `types.py` | 产物类型、协议错误与 schema/role/清单常量（唯一类定义处） | `EpisodeArtifacts`、`EpisodeReplayResult`、`CompatProjection`、`ArtifactBusyError`、`IncompleteArtifactError`、`ArtifactIntegrityError`、`EPISODE_SCHEMA`、`ARTIFACT_*`、`SNAPSHOT_*`、`DEPENDENCY_*` |
| `encoding.py` | 哈希、行尾归一化、JSON 规范化与读取、资产集合摘要 | `_sha256_bytes`、`_sha256_file`、`_is_eol_normalized_role`、`_read_normalized_text`、`_role_file_digest`、`_jsonable`、`_canonical_json`、`_assets_digest`、`_read_json` |
| `config_codec.py` | `ResolvedV12Config` 与 JSON 可序列化字典往返 | `config_to_dict`、`config_from_dict` |
| `source_paths.py` | 仓库根、机器人描述/模型路径、快照角色路径解析 | `_repo_root`、`_profile_path_for_config`、`_model_path_for_profile`、`_role_paths`、`_role_paths_from_payload` |
| `transaction.py` | 产物文件系统事务：目录锁、发布中断标记、暂存目录、提交清单、一次发布、受控读取会话 | `acquire_artifact_lock`、`ArtifactLock`、`staging_directory`、`new_generation_id`、`build_commit_manifest`、`validate_commit_manifest`、`write_commit_manifest`、`read_commit_manifest`、`manifest_paths`、`verify_manifest_files`、`publish_staged_artifacts`、`normalize_relative_path`、`ArtifactReadSession`、`ArtifactReadView`、`artifact_read_session`、`load_artifact_view` |
| `serialization.py` | 数组校验、场景/命中信息、完整 payload 组装；基础函数同对象重导出 | `_arrays_from_result`、`_scene_snapshot`、`_hit_section`、`build_episode_payload` |
| `dependencies.py` | 模型资产/XML 依赖闭包扫描、条目归一化、暂存与复制 | `_model_asset_entries`、`_normalize_dependency_entries`、`_build_dependency_entries`、`_write_dependency_copies`、`resolve_verified_assets`、`_DependencyStager`、`_is_ascii_text`、`_loadable_asset_path` |
| `snapshot.py` | 产物写盘与快照元数据；事务写入口；R1D 旧 v1 兼容投影 writer（S5 归位） | `write_episode_artifacts`、`write_episode_artifacts_with_projection`、`write_v12_r1d_artifacts`、`_write_snapshot`、`_write_snapshot_metadata` |
| `validation.py` | 读取、来源优先级、模型/资产哈希校验、新协议严格校验（E-002） | `load_episode_artifacts`、`_snapshot_entries`、`_verify_model_assets`、`_verify_and_resolve_sources`、`_verify_loaded_model`、`_resolved_model_path` |
| `materialization.py` | 快照模型物化（跨盘/非 ASCII 路径）与回放 bundle 组装 | `_materialize_profile`、`_materialize_snapshot_model`、`_prepare_replay_config`、`_build_replay_bundle_with_snapshot`、`_model_origin_dir`、`_MATERIALIZED_MODEL_PREFIX` |
| `replay.py` | 公开回放入口、bundle 代际绑定与 viewer 可视化；R1D 内存数组被动查看器回放（S5 归位，不读写产物） | `build_replay_bundle`、`replay_episode_artifacts`、`replay_r1d_episode`、`_replay_frames`、`_visualize_replay` |
| `consumer_io.py` | 活跃消费者的统一受控读取入口：协议信号探测、新协议受控会话物化、legacy 旧格式 NPZ 显式判定（内部模块，不导出到包/facade） | `has_protocol_signal`、`open_consumer_artifacts`、`ConsumerArtifactAccess`、`load_legacy_episode_npz` |

## 基础函数迁移表（16 个）

| 函数 | 定义模块 | 旧的 `serialization` / facade 路径 |
|------|----------|-----------------------------------|
| `_sha256_bytes`、`_sha256_file`、`_is_eol_normalized_role`、`_read_normalized_text`、`_role_file_digest`、`_jsonable`、`_canonical_json`、`_assets_digest`、`_read_json` | `encoding.py` | 同对象重导出 |
| `config_to_dict`、`config_from_dict` | `config_codec.py` | 同对象重导出 |
| `_repo_root`、`_profile_path_for_config`、`_model_path_for_profile`、`_role_paths`、`_role_paths_from_payload` | `source_paths.py` | 同对象重导出 |

三处（定义模块 / `serialization` / 旧 facade）为同一对象；`__module__`
指向定义模块。包入口 `src.sim.artifacts` 的 `config_to_dict` /
`config_from_dict` 直接来自 `config_codec`。需要修改这些基础能力时直接改
定义模块，不要复制函数体或包装转发。

## 关键契约与实现说明

1. **仓库根解析**：`source_paths._repo_root()` 使用
   `Path(__file__).resolve().parents[3]`（文件位于
   `<root>/src/sim/artifacts/`，层级与迁移前一致）。全包统一复用它，禁止
   按 CWD 猜根；新增同级模块如移动目录必须同步修正层级。
2. **无循环依赖**：S1 之后 `dependencies` 不再 import `serialization`，两个
   模块之间不存在任何模块级互指边。唯一保留的交叉引用是
   `serialization.build_episode_payload` 函数内 import
   `dependencies._assets_section`，仅为保持原有函数内引用位置（不承诺首次
   加载时刻；包入口经 `replay → materialization → dependencies` 早已加载
   该模块），不再用于规避模块级循环。
3. **类型导入红线**：`V12EpisodeResult` 只从 `src.sim.episode.types`
   以 `TYPE_CHECKING` 或函数内延迟导入方式获取；`V12RobotBundle` 同理
   （`TYPE_CHECKING`）。不得 import `episode.execution`。
4. **brief 归属偏差**：为避免环，`_resolved_model_path` 定义在
   `validation.py`（`_verify_loaded_model` 使用）并由 `materialization.py`
   以 `as` 重导出；`_is_ascii_text` / `_loadable_asset_path` 定义在
   `dependencies.py`（`_DependencyStager` 使用）并由 `validation.py`
   重导出。两者均保持 `is` 相同，模块边界说明见 brief 时以本文件为准。
5. **`_DependencyStager` 分阶段迁移**：未重写算法，按原 `__init__` →
   `stage_model` / `stage_sibling_fragments`（暂存）→ `_asset_entry` /
   `_stage_xml_entry`（清单与重写）→ `_materialize_snapshot_model` 的
   `try/except BaseException` 与 `weakref.finalize`（清理）逐段对照。
6. **清理保证**：物化失败时 `_materialize_snapshot_model` 删除临时目录后
   重新抛异常；成功时通过 `weakref.finalize(bundle, cleanup)` 在 bundle
   释放时清理。
7. **facade 与 `__all__`**：旧模块原本没有 `__all__`，facade 也不定义；
   所有旧可见名（含测试直接使用的私有名）均显式 `as` 重导出。
   `src.sim.artifacts.__init__` 只暴露稳定入口，不做 MuJoCo 等重型 import；
   B2 起 facade 同时同对象重导出受控读取符号（`ArtifactReadSession`、
   `ArtifactReadView`、`artifact_read_session`、`load_artifact_view`）。
8. **旧导入与赋值语义（2026-12-08 广播退休）**：旧模块
   `src.sim.episode_artifacts` 只保留同对象重导出与既有 `logging`/`tempfile`
   设置——`from src.sim.episode_artifacts import ...` 与旧模块调用仍可用，
   对象与实现模块 `is` 相同、`__module__` 指向定义模块，签名/错误/
   产物格式不变；
   旧导入不等于所有模块名保持动态绑定，也不再作为新代码入口。给旧 facade
   属性赋值只重绑旧模块自己的名字：不再传播到定义/消费模块，不报错、不告警、
   无兼容开关/代理。外部打桩必须改真实查找点（`from ... import ...` 会建立
   独立名字绑定，只 patch 定义模块也可能错过消费路径，按消费点定位）：
   - `resolve_verified_assets` 消费于 `materialization.py`（回放 bundle
     物化），patch `src.sim.artifacts.materialization.resolve_verified_assets`；
   - `REQUIRE_RESULT_DEPENDENCY_MANIFEST` 由 `dependencies.py` 读取（依赖
     清单严格/弱证据分支），patch
     `src.sim.artifacts.dependencies.REQUIRE_RESULT_DEPENDENCY_MANIFEST`；
   - `_sha256_bytes` 定义于 `encoding.py` 且被同模块 `_role_file_digest`
     直接调用；摘要哨兵场景 patch `src.sim.artifacts.encoding._sha256_bytes`
     （其他模块若以 `from ... import` 自行绑定，须按各自查找点 patch）；
   - `_repo_root` 定义于 `source_paths.py`，`_snapshot_relative_path` 的
     消费者在 `dependencies.py`（模块级 `from ... import` 绑定），patch
     `src.sim.artifacts.dependencies._repo_root`。
   迁移时先定位真实查找点；不要用通用遍历广播或假实现补错误的 patch 位置。
   其中 `tempfile` 别名（`tests/test_episode_replay_sources.py` 经
   `artifacts.tempfile.mkdtemp` 打桩）指向同一个标准库模块对象，修改其
   属性属于共享对象引用语义，不是 facade 属性赋值广播；不为深层隔离引入
   复制/代理。transaction 的锁文件/`.artifact_incomplete` 标记是跨进程状态，
   不能靠 patch facade 伪造，读取/发布拒绝语义仍由 `transaction.py` 合同承担。
   内部消费者入口 `consumer_io` 仍不导出到包 `__init__`/facade（`scripts/`
   需直接从 `src.sim.artifacts.consumer_io` 导入；契约测试断言 facade 上
   没有 `open_consumer_artifacts`）。
9. **ruff 说明**：生成文件顶层声明 `# ruff: noqa: I001, PLC0414, UP035`
   —— 契约 §6 要求 `import X as X` 显式重导出，isort 会将其拆成每名一条
   或建议删除别名；`typing` 导入保持原文件风格。另有 3 处拆分前旧代码
   既有的 `BLE001`/`TRY004`/`SIM102` 告警，行为未变，按文件定点抑制；
   `TRY004` 随 `_read_json` 迁至 `encoding.py`（仍抛既有 `ValueError`，
   见该文件顶部 noqa 与中文说明），`serialization.py` 不再声明 TRY004。
   详见 `reports/D1.md`。
10. **文档并行改动**：`codex/docs-routing-v1` 分支也修改了本文件（其改动
    描述 D1 时期 `serialization ↔ dependencies` 双向知识依赖，并新增 v2
    产物/快照/回放大段说明）。本任务分支（`codex/artifacts-dependency-v1`）
    未吸收该分支，也未复制其内容；两个分支合并时需以本文件的 S1 依赖图为准
    手工整合，避免把已消除的循环依赖描述带回来。B2 在本文件上追加“B2 产物
    提交协议”章节，与上述历史说明不冲突。
11. **协议实现只在两层**：写侧事务集中在 `transaction.py` + `snapshot.py`
    写链；读侧严格校验集中在 `transaction.ArtifactReadSession` 与
    `validation.py` 的受控读取路径。`episode` / `episode.execution` /
    `r1d_runner` 都不得自己实现锁、清单、暂存或兼容投影写盘；兼容投影只能
    由 writer 通过 `CompatProjection` 传入同一事务。
12. **受控读取是消费者契约**：`payload`/数组/兼容投影/快照副本必须来自
    同一受控会话（同一把锁、同一代）；不允许“先验证再裸读”，也不允许在
    会话外对被清单登记的文件二次 `open`/`np.load`。分次读取场景（如
    `tuning_replay`）要么在同一会话内完成，要么在两次读取之间再校验
    `generation_id` 与目录一致。
13. **generation_id 不参与科学身份**：它只用于受控读取代际绑定与诊断，
    不进 `hit`/评分/科学输入哈希（T8）。B2 新增协议/安全元数据会让
    `v12_episode.json` 字节变化（新协议 payload 多出
    `artifact_commit_version`/`generation_id`），这是允许的；数值数组与既有
    字段语义保持不变。

## B2 产物提交协议（T1–T3）

### 目标输入快照（T6/T7 中性合同）

回合层可以把「目标准备期一次读取的声明输入」以中性数据交给产物层：
`ArtifactInputSnapshot(role, sha256, raw_bytes, relative_path)`。writer 把每个
输入写入 `snapshot/files/inputs/<role>.bin` 并登记 sha256，不记录源文件路径、
不读取当前磁盘文件；读取侧按清单三方校验（manifest sha、文件 sha、期望 sha），
源文件删除或改写后仍可从冻结字节重建，篡改则 `ArtifactIntegrityError`。
产物实现模块只消费该中性合同，**不得 import 目标/回合/控制器实现**
（`src.ilqt`、`src.sim.episode`、`src.sim.mpc_controller` 等），由
`tests/test_artifact_dependency_direction.py` 静态校验。


### 受控文件与 `artifact_commit.json` v1

“受控文件”= 由提交事务拥有、必须登记在同一份清单里的文件。目录内受控
文件与 `kind` 的对应关系（`transaction._classify_kind`，共 8 种）：

| 相对路径 | `kind` | 必要性 |
|----------|--------|--------|
| `v12_episode.json` | `artifact_json` | 必需 |
| `v12_episode.npz` | `artifact_npz` | 必需 |
| `snapshot/manifest.json` | `snapshot_manifest` | 必需 |
| `snapshot/resolved_config.json` | `snapshot_config` | 必需 |
| `snapshot/scene.json` | `snapshot_scene` | 必需 |
| `snapshot/files/**` | `snapshot_file` | 快照角色副本与依赖闭包副本（写侧总会写入 5 个角色副本 + 全部依赖副本） |
| `r1d_episode.json` | `compat_json` | 可选，仅当 writer 传入 `CompatProjection` |
| `r1d_episode.npz` | `compat_npz` | 可选，同上 |

清单 `artifact_commit.json` 本身**不登记、不哈希自身**（避免自指），且暂存
目录中出现任何未约定文件都会让构建/读取失败（`ArtifactIntegrityError`）；
所有受控文件均不得是符号链接。

清单结构（版本 1）：

```json
{
  "artifact_commit_version": 1,
  "generation_id": "<uuid4().hex / [A-Za-z0-9._-]{1,128}>",
  "episode_schema": "v12_episode_v2",
  "files": [
    {
      "path": "v12_episode.json",
      "sha256": "<64 位小写十六进制>",
      "size": 12345,
      "kind": "artifact_json"
    }
  ]
}
```

字段约束（`transaction.validate_commit_manifest`）：

- `artifact_commit_version` 必须等于 `1`（`ARTIFACT_COMMIT_VERSION`）；只
  接受版本 1，其它版本按“不支持的清单版本”拒绝，不做兼容猜测；
- `generation_id` 为非空字符串且匹配
  `[A-Za-z0-9._-]{1,128}`（`new_generation_id()` 生成 `uuid4().hex`）；
- `episode_schema` 为非空字符串，写侧固定 `EPISODE_SCHEMA =
  "v12_episode_v2"`，读取时与 payload 的 `schema` 交叉核对；
- `files` 为非空列表；每项 `path` 是暂存根/目标目录下的 POSIX 相对路径，
  拒绝绝对路径、反斜杠、空段、`.`/`..`（`normalize_relative_path`），
  拒绝重复路径，也拒绝把清单自身登记为受控文件；`sha256` 为 64 位小写
  十六进制；`size` 为非负整数（拒绝 `bool`）；`kind` 属于上述 8 种；
- `require_complete=True`（默认）时还要求必需 kind 齐全：
  `artifact_json`、`artifact_npz`、`snapshot_manifest`、
  `snapshot_config`、`snapshot_scene`。

生成/读写清单的 API：`build_commit_manifest(staging_dir, *,
generation_id, episode_schema=EPISODE_SCHEMA, compat_names=())`（遍历暂存
普通文件、跳过清单自身、按 `path` 排序、计算 sha256/size/kind 并自检）；
`write_commit_manifest`（严格 JSON：`ensure_ascii=False`、`indent=2`、
`allow_nan=False`、尾换行）；`read_commit_manifest`、
`validate_commit_manifest`、`manifest_paths`、`verify_manifest_files`
（逐文件校验缺失/符号链接/大小/摘要）。

[serialization.py](serialization.py) 的
`build_episode_payload(result, *, generation_id=None,
artifact_commit_version=None)` 只在传入 `generation_id` 时向 payload 写入
`artifact_commit_version: 1` 与 `generation_id`；`generation_id=None` 时输出
纯旧格式 payload（legacy 兼容）。`write_episode_artifacts` 的写链总会传入
本次 `generation_id`，因此新写出的 v2 payload 一定带两个新字段。

### 写入流程与线性化点

公开入口 `write_episode_artifacts(result, output_dir)` 保持冻结签名（无
兼容投影、不携带目标输入快照）；内部共享入口
`write_episode_artifacts_with_projection(result, output_dir, *,
compat_projection=None, input_snapshots=None)` 不加入包聚合导出，供
`snapshot.write_v12_r1d_artifacts` 与脚本入口（`scripts/rm65_mpc_v12.py`、
`scripts/exp/_run_r1d_tuning_episode.py`）发布兼容投影/目标输入快照。两者是同一
事务实现，不存在第二套写盘逻辑。

`input_snapshots` 是“角色 → 加载时 `raw_bytes` + sha256”的中性投影（角色集合见
`types.py` 的 `INPUT_SNAPSHOT_ROLES`，当前仅 `joint_reference`），来源是结果对象
`result.input_snapshots`（准备期冻结的原始字节）。传入后写入
`snapshot/files/inputs/<role>.bin`，`v12_episode.json` 的 `input_sha256` 记录角色
哈希；为空时不传（`None`），产物字节与冻结 2 参入口一致。`write_v12_r1d_artifacts`
不另建 role 投影、也不显式传 `input_snapshots`，而是由共享入口回落到同文件
`_project_input_snapshots_from_result`（与公开入口同一 helper）统一从
`result.input_snapshots` 投影：重复角色在暂存前 `ValueError` 拒绝、中性 Mapping
与唯一对象快照都按同一合同处理；脚本入口统一经
`input_snapshots_by_role(result.input_snapshots) or None` 传入，
避免启用 `tennis_joint_reference` 时静默丢目标输入。

一次写入的完整流程：

1. `generation = new_generation_id()`；
2. `with staging_directory(output)`：在目标**同父目录**创建
   `.<目标名>.staging-<随机后缀>`（保证发布可用同文件系统的 `os.replace`
   做原子替换；退出时清理暂存，清理失败不掩盖原异常）；
3. 暂存内生成全部内容：`_arrays_from_result` → `build_episode_payload(...,
   generation_id=generation)` → `_write_snapshot`（`snapshot/files/` 角色
   副本）→ 用快照 sha 覆写 `input_sha256` 五个角色 → `_build_dependency_entries`
   → `_write_dependency_copies(copy_all=True)`（自包含依赖闭包）→ payload
   依赖段 → `_write_snapshot_metadata`（`manifest.json`/
   `resolved_config.json`/`scene.json`）→ 可选 `_write_compat_projection`
   → v2 JSON（`allow_nan=False`）/NPZ → `_validate_staged_artifacts` 自检
   → `build_commit_manifest` → `write_commit_manifest`。此时清单已落在
   **暂存**目录，目标目录完全未被触碰；
4. `with acquire_artifact_lock(output, purpose="write")`：在
   `<target.parent>/.<name>.artifact.lock` 用 `O_CREAT|O_EXCL` 独占创建锁
   文件（内容为 JSON：pid/thread_id/purpose/target/created_at/token，并
   fsync）。其它线程/进程持有同一目标锁（含强退遗留锁）→ 立即
   `ArtifactBusyError`，不等待、不按时间偷锁、不自动清理；同一进程同一线程
   重入时只增加计数并返回 `reentrant=True` 的锁；
5. `publish_staged_artifacts(staging, output,
   expected_generation_id=generation)`（要求调用方已持锁，否则
   `ArtifactIntegrityError`）：
   a. 校验暂存清单存在且合法、`manifest.generation_id == expected`、
      `verify_manifest_files(staging)`；
   b. 确认目标目录没有 `.artifact_incomplete` 标记；
   c. 读取目标旧清单（若存在）得到上一代受控路径集合；
   d. `mkdir(target)` 后写入 `.artifact_incomplete`（`O_EXCL` 独占创建，
      内容含 `artifact_commit_version`/`generation_id`/`pid`/`thread_id`/
      `started_at`；已存在 → `IncompleteArtifactError`）；
   e. 只删除“上一代清单登记、本代不再出现”的受控文件；旧兼容投影
      `COMPAT_PROJECTION_WATCH_NAMES`（`r1d_episode.json`/`.npz`）若本代
      不发布则显式移除；其它旁路日志/未登记文件一律不动；
   f. 逐根级受控文件 `os.replace(staging → target)`（JSON/NPZ/兼容投影）；
   g. 旧 `snapshot/` 整体删除后 `os.replace(staging/snapshot →
      target/snapshot)`（快照目录整体换代）；
   h. 校验暂存目录除清单外无剩余未发布文件；
   i. **最后**把暂存清单 `os.replace` 为 `target/artifact_commit.json`；
   j. `clear_incomplete_marker`（标记在清除前消失或删除失败 →
      `IncompleteArtifactError`，本次发布按未完成处理）；
6. 离开锁上下文释放锁（同线程重入只在最外层释放时删除锁文件）。

- **线性化点**：清单替换 + 中断标记清除完成后，目录才呈现完整新代；而读者
  必须先持有同一把目录锁才能读取，因此不会观察到“新 JSON + 旧 NPZ/旧清单/
  旧快照”的混装中间态。成功返回时 `<target.parent>/..artifact.lock` 已删除、
  `<target>/.artifact_incomplete` 已清除。
- **失败**：发布开始后的任何异常都会保留 `.artifact_incomplete` 并原样抛出
  （`except BaseException: log + raise`），后续读取与再次发布都必须明确
  拒绝；`staging_directory` 的 `finally` 清理暂存目录，失败不会把半成品
  留在目标目录。注意发布开始后上一代受控文件可能已被删除，**旧代不保证
  可回滚**——这是合同允许的失败窗口，处理方式是人工确认后清理标记/锁并重跑
  写入。
- **强退遗留**：锁文件与中断标记都没有自动恢复/超时抢占逻辑；确认进程已
  强退后，必须人工核实并删除
  `<target.parent>/.<name>.artifact.lock` 与/或
  `<target>/.artifact_incomplete`，本实现不会自动修补。
- **兼容投影**：由 writer（如 `snapshot.write_v12_r1d_artifacts`）构造
  `CompatProjection(json_name, npz_name, payload, arrays)`；文件名必须是
  暂存根下的单文件名且不得与 `v12_episode.*`/`artifact_commit.json` 同名。
  投影 JSON 保持旧 v1 字段语义（`allow_nan=True`、尾换行，字段忠实优先），
  NPZ 写 `X`/`U`/`ball_pos`/`ball_vel`/`t`/`simulation_only`/`schema`；
  `_write_compat_projection` 写入暂存 → `build_commit_manifest` 以
  `compat_names` 登记为 `compat_json`/`compat_npz` → 随同一提交最后发布，
  不允许“先发 v2 再单独补 v1”。S5 起 R1D 兼容投影的构造与发布都在
  `snapshot.write_v12_r1d_artifacts`；`r1d_runner` 不再承载写盘责任。

### 读取流程：受控读取会话

包稳定导出的读取 API：

- `artifact_read_session(target_dir)` / `ArtifactReadSession(target_dir)`：
  持锁会话。`__enter__` 先 `acquire_artifact_lock(..., purpose=
  "artifact-read")`（冲突立即 `ArtifactBusyError`），再检查中断标记（存在 →
  `IncompleteArtifactError`，并立即释放锁）；`__exit__` 释放锁。
- `session.load_view() -> ArtifactReadView`：读取并缓存本次会话的视图，字段
  `payload`、`arrays`、`manifest`、`generation_id`、`legacy`、
  `directory`，以及 `file_paths`（本代清单登记的相对路径集合；legacy 为
  空集）。
  - 目录带清单（新协议）时先按清单校验全部受控文件：登记文件缺失、为符号
    链接、大小或摘要漂移 → `ArtifactIntegrityError`（不会误报成 legacy 的
    `FileNotFoundError`）；随后解析 JSON/NPZ，解析失败同样
    `ArtifactIntegrityError`；
  - legacy 目录缺 `v12_episode.json` / `v12_episode.npz` →
    `FileNotFoundError`；
  - NPZ 以 `allow_pickle=False` **完整物化**为内存数组后才返回（之后不再
    依赖文件句柄）；
  - 新协议（存在清单）：payload 的 `artifact_commit_version` 必须为 1；
    payload `generation_id` 必须与清单一致；清单 `episode_schema` 必须与
    payload `schema` 一致；`verify_manifest_files` 逐个校验登记文件（缺失/
    符号链接/大小/摘要漂移 → `ArtifactIntegrityError`）；JSON/NPZ 必须已
    登记；目录中存在**未登记**的兼容副本 `r1d_episode.json`/`.npz` →
    `ArtifactIntegrityError`（“新协议产物目录含未登记兼容副本，拒绝消费”）；
  - 无清单但 payload 声明 `artifact_commit_version` →
    `ArtifactIntegrityError`（新协议信号已出现，不得降级 legacy）；
  - 两者都无 → `legacy=True`、`generation_id=None`，按旧格式兼容读取。
- `session.read_registered_bytes(relative)` / `read_registered_json` /
  `read_registered_npz`：读取同一会话内的受控文件。新协议下文件必须已在
  清单登记（未登记 → `ArtifactIntegrityError`）、拒绝符号链接、并重新校验
  size/sha256；legacy 目录直接读（等价旧行为）。兼容投影必须经
  `read_registered_*` 读取：新协议目录中未登记的 `r1d_episode.*` 一律拒绝，
  不是“告警后继续”。
- `load_artifact_view(target_dir)`：一次性会话 + 物化视图，返回时锁已释放；
  视图里的 payload/数组已在内存，可安全跨函数/线程使用，但**不要再**用它
  去裸读会话外文件（需要额外受控文件时请使用 `ArtifactReadSession`）。
- `session.directory`：本次读取的规范化产物目录（`canonical_target_dir`
  的 `expanduser().resolve()` 结果）。

会话是**独占读**：同一目录同一时刻只允许一个受控会话（同线程可重入），不
同线程/进程读者互斥并立即 `ArtifactBusyError`。读取/回放的耗时工作应在
会话内一次完成，避免持锁期间做无关计算。

`validation.load_episode_artifacts(output_dir)` 是面向消费者的读取入口，
签名不变、返回 `EpisodeArtifacts`：`generation_id` 由受控读取会话填入
（legacy 为 `None`），内部经受控视图读取；新协议只认清单登记的副本，并且
必须通过 E-002 的 `scene_snapshot` 校验（见下节）。

### legacy 判定与严格读取模式

T5 legacy 判定（`ArtifactReadSession.load_view`）只看三个信号：

1. 目录存在 `artifact_commit.json` → 新协议；
2. payload 含 `artifact_commit_version` → 新协议（即使清单缺失也不得降级，
   直接 `ArtifactIntegrityError`）；
3. 目录存在 `.artifact_incomplete` → 一律拒绝（`IncompleteArtifactError`，
   优先级高于 legacy/新协议判定）。

只有三者都不存在时才按 legacy 读取，并要求调用方明确知道“这是没有提交清单
的旧格式”（`load_episode_artifacts` 对 legacy 保持旧版行为，只告警）。

新协议严格读取模式（T3/T4/T6）：

- 只消费本代清单登记并通过哈希校验的文件；快照闭包自包含，源 model/
  include/mesh/texture 缺失或漂移时**不回退**仓库/外部源（T4）；
- E-002 `scene_snapshot` 校验（`validation.py` 新协议路径，`load_episode_artifacts`
  与严格来源解析都执行）：`scene_snapshot` 必须是非空对象；
  `input_sha256["scene_snapshot"]` 非空且等于按既有规范化规则
  （`_canonical_json` + sha256）重算的摘要；必需角色
  `robot_profile`/`model`/`assets`/`scene_snapshot` 摘要非空；
  `scene.roles` 中 `SNAPSHOT_ROLES` 各值非空。缺失/为空 →
  `ArtifactIntegrityError`；纯 legacy 目录仍按原兼容规则只告警；
- 场景/依赖身份与提交清单是两套哈希：`generation_id` 只做存储代绑定，不与
  科学输入 hash 混用，也不影响算法评分（T8）；
- 旧 v2 payload 缺 `assets`/装配依赖清单/`input_sha256["model"]` 的兼容规则
  只适用于 legacy 目录（仅告警并跳过对应校验）；新协议目录缺必需角色摘要
  按 E-002 失败，不能把“未记录闭包”当作 legacy 绕过。

### 回放：bundle 代际绑定（T3）

- `build_replay_bundle(output_dir)`：经受控读取、来源校验与快照模型物化后
  构建机器人 bundle；B2 起 bundle 在 `replay.py` 的模块级私有 registry 中
  登记其来源（**规范化产物目录**，**generation_id**），随 bundle 回收
  （`weakref.finalize`）清理。返回值仍是 `V12RobotBundle`，不新增包装
  dataclass，也不向 bundle 暴露绑定属性。
- `replay_episode_artifacts(output_dir, *, speed=1.0, viewer=True,
  bundle=None)`：签名不变。新协议下传入的 `bundle` 必须由
  `build_replay_bundle` 在同一规范化目录、同一 `generation_id` 构建，否则
  抛 `ArtifactIntegrityError`（跨代/跨目录/无法证明来源一律拒绝）；
  legacy 目录保持旧行为（不校验 bundle 绑定）。回放**不修改**已保存产物；
  `EpisodeReplayResult` 字段不变。
- 分次 load/build（如 `scripts/exp/tuning_replay.py::_load_v2_artifacts_controlled`，
  由 `_load_v2_artifacts` 按协议信号分派）
  必须在同一受控会话内完成，或在两次读取之间再校验 `generation_id` 与目录
  一致；否则拒绝。混用两代的 payload/数组/bundle 会把不同提交的数据拼在
  一起，属于协议错误。`tuning_replay` 的具体做法是同一会话内
  `first = load_view()` → `load_episode_artifacts`/`build_replay_bundle` →
  `second = load_view()`，比较 `first/second.generation_id` 与
  `artifacts.generation_id`，不一致抛
  `TuningReplayGenerationError(TuningReplayError, ValueError)`
  （`scripts/exp/tuning_replay.py`；该类属 scripts 层，不在 artifacts 包内）。
- 同一线程同目录的锁可重入，因此“先 load 再 build”不会自锁死；其它线程/
  进程仍立即 `ArtifactBusyError`。

### 活跃消费者协作范围（T1 + R1-ART-01）

脚本侧消费者统一使用内部模块
`src.sim.artifacts.consumer_io`（只依赖 `transaction`/`types`，**不导出**到包
`__init__`/facade）提供的入口，不得各自复制协议信号判断：

- `open_consumer_artifacts(dir)`：**唯一的公共消费者入口**。在**同一个 artifact
  读互斥范围**内完成“判格式 + 完整物化读取”：视图存活期间一直持有读锁，
  `access.read_json(name)` / `access.read_npz(name)` / `access.read_bytes(name)`
  均在同一把锁内完成；`access.payload` / `access.arrays` 只在显式请求
  （`load_payload=True` / `load_arrays=True`）时物化，**未请求时为 `None`**。
  新协议目录按提交清单登记读取（size/sha256 重校验），legacy 目录保持原裸读
  语义；
- `has_protocol_signal(artifact_dir)`：三信号探测（`artifact_commit.json`、
  `.artifact_incomplete`、payload `artifact_commit_version`）；它只是
  `open_consumer_artifacts` 内部的格式探测，**不作为消费者读取入口**调用；
- `load_legacy_episode_npz(path)`：独立旧格式 episode NPZ（带 `metadata` 的
  扁平 dump）显式加载；若文件位于受控协议目录内或名为 `v12_episode.npz` /
  `r1d_episode.npz` → `ArtifactIntegrityError`，缺 `metadata` → `ValueError`。

下列生产消费者在读取新协议产物目录时必须走 `open_consumer_artifacts`（或经它
封装的受控入口），不得在会话外二次 `open`/`np.load` 清单登记文件：

| 消费者 | 关键受控读取点（R1-ART-01 迁移后名称） |
|--------|------------|
| `scripts/exp/paper_smoke/artifacts.py` | `_metrics_from_payload`、`_artifact_metrics`（同一 `open_consumer_artifacts` 视图内取 payload） |
| `scripts/exp/paper_smoke/resume.py` | `_artifact_metrics_and_issues`、`_controlled_artifact_issues`、`_artifact_issues`、`_validate_completed_artifacts` / `_collect_runs`（各自在**同一视图**内取齐 payload 与数组校验，并按 `generation_id` 核对代际） |
| `scripts/exp/collect_fig_assets.py` | `_read_r1d_artifact`（同一视图内判定命中 + 读登记 NPZ 字节）、`scan_npz` |
| `scripts/extract/extract_r1d_smoke_stats.py` | `_materialize_artifact`（每个产物目录单次 `open_consumer_artifacts` 物化：同一锁/同一代内取 mode、主 payload、登记文件与错误；统计主路径按该快照路由）；`_artifact_mode`/`_parse_artifact` 仅保留兼容包装，不得在统计主路径二次读取 |
| `scripts/tools/render_swing_hero.py` | `_read_protocol_episode`（**同一视图**取 NPZ 数组 + 主 `v12_episode.json` 权威 payload；同名 sidecar/兼容投影也在该视图 `read_json` 读取）、`_read_sidecar_metadata`/legacy 裸读分支（语义不变） |
| `scripts/exp/tuning_replay.py` | `_load_v2_artifacts_controlled`（锁内物化 payload，两次既有入口读取后核对 `generation_id`）、`_load_v2_artifacts`（`open_consumer_artifacts` 分派） |
| `scripts/tools/render_ball_trail.py`、`render_fig1_scene.py`、`place_fig1_balls.py`、`render_robot_scene.py`，`scripts/video/render_npz.py`、`pick_seeds.py`，`scripts/test/check_substep_sensitivity.py` | `load_legacy_episode_npz(...)`（独立旧格式 NPZ；协议目录/协议文件名显式拒绝，不再 `np.load` 裸读） |

规则：

- 新协议目录一律经受控读取并完整物化；**禁止“先验证后裸读”**（验证与
  会话外读取之间文件可能被覆盖），也禁止在会话外对清单登记文件二次
  `open`/`np.load`；
- 同一消费者在一次逻辑读取里需要 payload 与数组/校验结果时，必须在**同一
  会话/视图**内取得（`resume._collect_runs` 是范式）；跨会话取得的数据必须
  核对 `generation_id` 一致，否则拒绝拼接；
- **主 payload 与数组同视图（同代）**：协议目录的权威元数据在
  `v12_episode.json`，需要 payload 的消费者必须用同一视图的
  `access.read_json(ARTIFACT_JSON_NAME)`（或显式 `load_payload=True`）取得；
  不能把未请求 payload 时的 `None` 当作“元数据缺失”再回退默认值（会丢失
  robot_id/关节名/dt/seed/mode 与真实 `hit.physical_hit_step`）；
- `r1d_episode.json`/`r1d_episode.npz` 兼容投影必须经 `read_registered_*`
  读取；新协议目录中未登记的兼容副本 → `ArtifactIntegrityError`（拒绝消费，
  不是告警）；
- legacy 目录（三信号都不存在）保持原裸读路径与字段语义，行为不变；不得把
  “探测 legacy”当作“先裸读再校验”的借口；
- 独立旧格式 episode NPZ（不是受控协议目录、无清单）仍可用
  `load_legacy_episode_npz` 读取；它是“显式 legacy dump”，不享受新协议保证；
- 新增消费者照此办理，不要复制旧读取 helper；消费者迁移在 B2/S5 由
  scripts 侧完成，本子包不放消费者代码。

### 失败语义

| 触发场景 | 异常 | 说明 |
|----------|------|------|
| 目录被其它线程/进程持锁，或存在强退遗留锁文件 | `ArtifactBusyError` | 立即失败，不等待/不偷锁；遗留锁须人工核实后删除 |
| 读取/进入会话/再次发布时存在 `.artifact_incomplete` | `IncompleteArtifactError` | 拒绝读取与覆盖；人工确认后清理标记 |
| 发布中清除标记失败，或标记在清除前消失 | `IncompleteArtifactError` | 本次发布按未完成处理 |
| 旧清单损坏；暂存清单缺失；暂存 generation 与本次不一致 | `ArtifactIntegrityError` | 发布前中止，目标目录未被改动 |
| 清单字段非法（版本/路径/重复/sha/size/kind/必需类型缺失） | `ArtifactIntegrityError` | 读/写两侧共用校验 |
| 受控文件缺失、为符号链接、size 或 sha256 漂移 | `ArtifactIntegrityError` | 清单登记文件完整性 |
| 新协议目录存在未登记兼容副本，或读取未登记文件 | `ArtifactIntegrityError` | “拒绝消费”，不是 warning |
| payload 声明新协议但清单缺失/版本不符/generation 不一致 | `ArtifactIntegrityError` | 不得降级 legacy |
| 新协议 `scene_snapshot` 摘要缺失/不一致，必需角色为空（E-002） | `ArtifactIntegrityError` | legacy 目录仅告警 |
| 未持锁调用 `publish_staged_artifacts`，或锁被非持有线程释放 | `ArtifactIntegrityError` | 防止绕过事务的误用 |
| 回放 bundle 跨代/跨目录/未登记 | `ArtifactIntegrityError` | 新协议 bundle 代际绑定 |
| legacy 读取目录缺 `v12_episode.json` 或 `v12_episode.npz` | `FileNotFoundError` | 目录不是完整产物；新协议目录的同类缺失由清单校验报 `ArtifactIntegrityError` |
| `schema` 不是 `v12_episode_v2` | `ValueError` | 读取入口显式拒绝不支持的 schema |
| 回合数组含 NaN/Inf | `NonFiniteArtifactContentError` | `ValueError` 子类；写出前拦截，交调用方决定是否跳过写出 |
| 目录/文件 IO 失败（mkdir/写入/`os.replace`） | `OSError` | 发布失败保留标记；旧代不保证可回滚 |

三类协议错误 `ArtifactBusyError` / `IncompleteArtifactError` /
`ArtifactIntegrityError` 都是 `ValueError` 子类（兼容既有 `except
ValueError` 调用方）；`NonFiniteArtifactContentError` 同样是 `ValueError`
子类。文件系统 IO 失败仍是 `OSError`，不会被协议异常吞并。
**观测不完整回合（R4-01）**：`post-hit` 保持段 `step_full` 已执行随后
观测失败时，结果层保留已执行帧，并把缺失的 `ball_vel` 以显式零占位写入、
同时在 JSON 顶层记录 `incomplete_reasons=["observation_error"]` 与
`incomplete_frames=[...]`（存在才写，正常回合不新增键）；NPZ 仍只允许有限
值。读取方必须把这两个键视为“该帧球速未观测”，不得作为实测数据使用。


**协作 reader/writer 的跨进程互斥由 `O_CREAT|O_EXCL` 锁文件保证**（同一
主机、同一文件系统；包括经本包进入的并发 reader/writer 与“写入后立即
重发布”的覆盖顺序）。这是本协议的合同，不是“尽力而为”的提示。

**不保证**：掉电持久性（没有 WAL，也不对目录 fsync）、NFS/网络文件系统的
跨主机一致性、绕过本包协作的外部程序直接读写（例如手工改 JSON/NPZ 而不更新
清单——读取会报 `ArtifactIntegrityError`；若外部程序删掉清单但保留 payload，
会被“新协议信号缺失”拒绝）。需要这类保证时应把产物目录当作只由本协议写入
的封装。

## v2 产物、快照与回放

- schema 与文件：`EPISODE_SCHEMA = "v12_episode_v2"`。一次成功提交写出
  `v12_episode.json` + `v12_episode.npz` + `snapshot/` + `artifact_commit.json`，
  可选兼容投影 `r1d_episode.json`/`.npz`。`snapshot/files/` 存源配置/模型
  快照与依赖闭包副本，另有 `manifest.json`、`resolved_config.json`、
  `scene.json`。成功与失败回合都会落盘（失败不阻断旧 CLI 输出/退出码）。
  锁文件在目标目录的父目录（`.<name>.artifact.lock`），中断标记在目标目录
  内（`.artifact_incomplete`）；两者都不属于产物、不登记进清单。
- JSON 关键字段（`serialization.build_episode_payload`）：`schema`、
  `simulation_only`、`robot_id`、`mode`、`racket_id`、`joint_names`、`dt`、
  `seed`、`config`（解析后配置整体字典）、`input_sha256`（按角色
  `robot_profile`/`runtime`/`task`/`racket`/`model`，加 `scene_snapshot` 与
  `assets` 聚合摘要）、`scene_snapshot`、`assets`、`backend`、
  `phase_timings`、`wall_time_s`、`failure_reason`、`episode`、`hit`、
  `units`、`control`、`proximity`、`note`；写入依赖闭包后追加
  `dependencies` / `dependency_manifest_version` /
  `dependency_manifest_source`。新协议 payload 额外含
  `artifact_commit_version: 1` 与 `generation_id`（只用于受控读取/跨代绑定，
  不参与科学身份）。
- **B5 科学身份字段（条件写出）**：R1D 回合在 payload 顶层条件追加
  `target_metadata`（目标区域来源/临时性：`center` / `offset` /
  `workspace_radius` 的 `value`+`source`+`kind`+`provisional`）、
  `physics_identity`（`r1d_effective_physics_v1` 有效物理身份：
  version/hash/available/scope/inputs/parity）与
  `evaluation_contract_version`（本次评分合同版本，如
  `r1d_protocol_scoring_v3`）；`input_sha256` 在 `physics_identity.available`
  且 hash 非空时条件追加 `effective_physics` 角色。三者都是“有则写、无则
  不伪造”：旧产物缺键按 unknown 读取、不回填；RM65/fake 回合不写这些键。
- **artifact_commit 与 physics identity 分离**：`artifact_commit_version` /
  `generation_id` 是**存储代身份**（锁/清单/受控读取绑定），
  `physics_identity` 是**科学物理身份**（执行/规划模型实际数组 + override
  scale 派生，进 `input_sha256`）。两者不得混用：`generation_id` 不参与科学
  评分或哈希；YAML/物理配置变更会改变 `effective_physics` 摘要，但不会重写
  旧产物——旧 campaign 产物保持只读，需要新 revision/新产物。
- **B3/S8 执行安全字段**：从 B3 起，结果与产物顶层在同一来源追加
  `execution_outcome`（`completed`/`failed`）、`status`（`ok`/`error`）、
  `execution_stop_reason`、`safety_evidence` 与 `emergency_stop_count`；
  `safety_evidence` 为 contracts S3 的 version=1 快照（applicability /
  sampling_complete / executed_physical_steps / observed_forbidden_contact_steps /
  initial_forbidden_contact / first_observed_forbidden_contact / events /
  safety_stop_count / emergency_stop_count / incomplete_reasons），未知值为
  `null`、不从 `failure_reason`/`hit_type` 反推；历史 legacy 目录没有这些键时
  读取端视为 unknown，不补零、不影响旧数组与旧字段语义。顶层 `status` 是
  运行状态（completed→ok、其余→error），科学命中与否仍由 `hit` 字段与评分
  合同版本分别表达。
- NPZ 数组：`X (N+1,2n)`、`U (N,n)`、`ball_pos` / `ball_vel` /
  `racket_pos`（`N+1,3`）、`time (N+1,)`（一维时间轴，仅校验行数），
  `n = len(joint_names)`；NPZ 另存 `schema` 与 `simulation_only` 标量。
  `EpisodeArtifacts.X/U/...` 属性即按这些键读取。
- 命中口径：`hit.legacy_*` 保留旧「碰撞窗口内首次球—拍接触」口径
  （`first_ball_racket_contact_in_collision_window`）；`hit.physical_*` 为
  拍面真实接触口径（`first_physical_face_contact_face_speed_0p3`：拍面接触
  且拍速 > 0.3 m/s 记 `active`，≤ 0.3 记 `passive`）。`hit.contact_events[]`
  记录全部球—拍接触事件，仅 `distance_m <= 0` 时 `physical_contact=true`；
  正距离 margin 事件也会记录，但**不**升级为物理命中。`proximity` 段只是
  球/拍半径与 margin 的几何参数，不参与命中判定。
- 依赖快照：`dependencies` 段给出 `version` / `source`（`result` 为装配
  过程强证据，`derived` 为按配置推导的弱证据并告警）/ `files`（逐文件
  `relative_path`、`sha256`、`size`、`source`、`role`、`snapshot_path`
  等）/ `missing`；B2 起写侧用 `copy_all=True` 把全部依赖条目复制进
  `snapshot/files/`，形成自包含闭包（T4）。写入时用快照 sha 覆写对应角色
  的 `input_sha256`，缺失或被改动的依赖在读取/回放时拒绝。严格模式下 R1D
  新结果缺少装配依赖清单时拒绝写入，不能把「未记录闭包」伪装成已验证产物。
- 兼容投影与 legacy：新协议把 `r1d_episode.json`/`r1d_episode.npz` 作为
  `compat_json`/`compat_npz` 登记并随 v2 提交一起发布；读取时只能经
  `read_registered_*` 消费，未登记即拒绝。旧 stage3 入口
  `src/sim/r1d_runner.py::run_r1d_episode`（已退休）曾直写 v1 产物；论文 smoke/
  图表资产流程的旧裸读路径属于 legacy/消费者迁移范围（B2/S5），不能借
  “旧格式兼容”继续向新协议目录写旁路文件。`load_episode_artifacts` /
  回放入口只接受 `schema == "v12_episode_v2"`，不支持旧 R1D
  `r1d_sim_episode_v1`；旧 `v12_episode_v2` payload 缺 `assets`/装配依赖
  清单/`input_sha256["model"]` 的告警跳过规则只用于 legacy 目录（对应
  `test_replay_accepts_legacy_payload_without_asset_hashes`、
  `test_replay_warns_when_payload_lacks_model_hash`）。
- 回放：新协议只使用清单登记的本代快照副本，外部来源仅作 legacy 后备；
  模型角色的快照存在但与 `input_sha256["model"]` 不符时硬拒绝（即使外部
  模型碰巧匹配也拒绝）；快照缺失且外部哈希不符时同样拒绝；回放不修改已
  保存产物。bundle 代际绑定与跨代拒绝见“回放：bundle 代际绑定”。
- 验证入口：`tests/test_episode_artifacts.py`（接触口径、失败落盘、旧 v2
  payload 兼容读取（缺 `assets`/模型哈希）、篡改拒绝）、
  `tests/test_multi_robot_replay.py`（快照优先、模型哈希拒绝、回放不重写
  产物）、`tests/test_episode_asset_meshdir.py`（资产缺失/篡改、meshdir）、
  `tests/test_episode_artifact_transaction.py`（B2 新增：T7 事务场景）。

## 新增代码放哪里

- 新的产物字段/schema 常量/协议错误 → `types.py`；
- 新的哈希/JSON 规范化/配置字典往返/角色路径解析 → `encoding.py` /
  `config_codec.py` / `source_paths.py`（改定义模块，不要复制到别处）；
- 新的锁/标记/暂存/清单/发布/受控读取行为 → `transaction.py`（写盘顺序、
  清单字段与校验规则只能改这里）；
- 新的 payload 组装/数组校验/场景与命中信息 → `serialization.py`；
- 依赖扫描或暂存行为 → `dependencies.py`；
- 写盘/读盘/物化/回放行为 → 对应阶段模块；
- 兼容投影：R1D 旧 v1 投影由 `snapshot.write_v12_r1d_artifacts` 从结果对象的
  中性字段构造后交给同一事务写链；其它调用方构造 `CompatProjection` 传给
  `write_episode_artifacts_with_projection`。**不要**在 `artifacts` 子包里
  import runner，也不要另写一份“先写 v2 再补 v1”的逻辑；
- **不要**把逻辑写回 `src/sim/episode_artifacts.py`。

## 何时读

改 `v12_episode_v2` 产物字段、依赖快照、模型/配置哈希、物化目录或回放时；
改产物发布/读取协议（锁、标记、清单、兼容投影、generation 绑定）时**必须**
先读本文件的“B2 产物提交协议”；只读写已生成产物时用下方稳定入口，不必进入
`dependencies.py`/`materialization.py`。

## 稳定入口

```python
from src.sim.artifacts import (
    ArtifactReadSession,
    ArtifactReadView,
    EpisodeArtifacts,
    artifact_read_session,
    build_replay_bundle,
    load_artifact_view,
    load_episode_artifacts,
    replay_episode_artifacts,
    write_episode_artifacts,
)
```

`load_episode_artifacts` / `build_replay_bundle` 内部自动经受控会话读取；
需要在一个会话内分次读取 payload、数组与兼容投影/快照副本时显式使用
`ArtifactReadSession`（或 `artifact_read_session`）；只要一次物化视图时用
`load_artifact_view`。`write_episode_artifacts_with_projection`、
`acquire_artifact_lock`、`publish_staged_artifacts` 等属于事务内部/共享
入口，不加入包聚合导出，需要时从 `src.sim.artifacts.transaction` /
`src.sim.artifacts.snapshot` 显式导入。

S5 归位的两个入口同样不进包聚合导出，按定义模块显式导入：

```python
from src.sim.artifacts.replay import replay_r1d_episode   # R1D 内存数组被动回放
from src.sim.artifacts.snapshot import write_v12_r1d_artifacts  # R1D v1 兼容投影
```

`write_v12_r1d_artifacts` 只消费结果对象的中性字段（含 `metrics["r1d_artifact"]`
与 `input_snapshots`），不 import 回合/目标/控制器实现模块；`replay_r1d_episode`
只做 viewer 可视化，不读取、不校验、不改写任何已保存产物。

## 允许依赖

`artifacts` 只依赖自身子模块、标准库/numpy/pyyaml、`src.utils.mujoco_loader`，以及
`src.robot.model_assets` / `src.robot.model_building` / `src.robot.robot_profile`
的只读模型闭包与配置 helper（延迟导入）；禁止 import 旧 facade
`src.sim.episode_artifacts`、`src.robot.model_factory`、
`src.sim.episode.execution`（旧 `src.sim.r1d_runner` 已退休）；
MuJoCo 只在回放函数内延迟导入。

`transaction.py` 是额外约束最严的底层模块：只允许依赖标准库、numpy、
`types.py`、`encoding.py`，不允许依赖任何其它 artifacts 实现模块或回合/
runner 代码（`tests/test_artifact_dependency_direction.py` 已把它纳入实现
模块扫描）。

三个基础模块（`encoding`/`config_codec`/`source_paths`）除标准库、numpy、
`types.py` 与更下层基础模块外，还保留迁移前既有的跨包函数内引用：

- `config_codec.config_from_dict` 内的
  `src.sim.configuration.types.ResolvedV12Config`（构造配置对象）；
- `source_paths._profile_path_for_config` 内的
  `src.sim.v12_robot_adapter.default_rm65_profile_path`（缺省 RM65 回退）；
- `source_paths._model_path_for_profile` 内的
  `src.robot.robot_profile.load_robot_profile`（模型路径解析）；
- `source_paths._role_paths_from_payload` 内仅作类型校验的
  `ResolvedV12Config`。

这些引用保持在各函数体内，只为保持既有调用位置，不承诺首次加载时刻；
三个基础模块之间及 artifacts 内部仍严格向下单向依赖。

## 测试

B2 提交事务/受控读取验收（六文件；plan §8 命令）：

```bash
/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m pytest -q \
  tests/test_episode_artifact_transaction.py \
  tests/test_episode_artifacts.py \
  tests/test_multi_robot_replay.py \
  tests/test_episode_asset_closure.py \
  tests/test_artifact_import_contracts.py \
  tests/test_artifact_dependency_direction.py
```

- `tests/test_episode_artifact_transaction.py`（B2/S5 新增）：T7 事务场景
  ——暂存失败/每发布步骤注入异常时旧代不变、两个 writer、reader/overwrite
  屏障、强退后拒读、清单删改/未登记文件/未登记兼容副本、快照缺失但源仍在、
  legacy、中文路径、无关旁路文件与异常锁释放。
- `tests/test_episode_artifacts.py`：接触口径、失败落盘、旧 v2 payload
  兼容读取、篡改拒绝。
- `tests/test_multi_robot_replay.py`：快照优先、模型哈希拒绝、回放不重写
  产物。
- `tests/test_episode_asset_closure.py`：依赖闭包自包含与资产来源校验
  （外部资产移动/删除后仍用哈希匹配的字节、legacy 无依赖清单分支等）。
- `tests/test_artifact_import_contracts.py`：公开签名/常量/导出契约（含
  `EpisodeArtifacts.generation_id` 默认字段），以及 facade 赋值只重绑自身、
  退出后恢复的边界检查。
- `tests/test_artifact_dependency_direction.py`：AST 校验实现模块运行期
  import 无环（含 `transaction`）、基础模块不反向依赖、函数内/相对/动态
  字面量/`TYPE_CHECKING` 分支扫描，以及独立子进程导入顺序。

S1 基础模块回归：

```bash
python -m pytest -q \
  tests/test_artifact_foundations.py \
  tests/test_artifact_dependency_direction.py \
  tests/test_artifact_import_contracts.py \
  tests/test_refactor_shared_types.py \
  tests/test_model_asset_imports.py
```

- `tests/test_artifact_foundations.py`：16 个迁移函数的行为、签名、
  `__module__`、三处同对象导出、真实消费者 patch 命中与撤销恢复（不再经
  旧 facade 赋值传播）、跨 CWD 路径。

回归基线：B2 改造前六个既有产物测试文件为 `153 passed`（记录见 B2 交付
证据，不入库）；B2 验收要求上述事务测试全绿且既有六文件无新增失败。证据
日志按 plan §8 写入 `.workflow/r1d-sim-integrity-v1/evidence/<batch>/`
（不提交），报告需含绝对路径、命令/cwd、退出码与通过数。

## 最小用例

```python
from pathlib import Path

from src.sim.artifacts import (
    artifact_read_session,
    load_episode_artifacts,
    write_episode_artifacts,
)

# result 来自 run_v12_episode
out = Path("results/example_episode")
payload = write_episode_artifacts(result, out)  # 事务发布：JSON/NPZ/snapshot/清单
print(payload["schema"], payload["generation_id"])

artifacts = load_episode_artifacts(out)  # 严格受控读取；legacy 目录 generation_id 为 None
print(artifacts.payload["schema"], artifacts.generation_id)

# 同一会话内分次读取（如需要兼容投影或快照副本）
with artifact_read_session(out) as session:
    view = session.load_view()
    compat = session.read_registered_npz("r1d_episode.npz")  # 仅当 writer 登记了兼容投影
```
