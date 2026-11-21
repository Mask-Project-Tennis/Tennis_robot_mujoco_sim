# `src/sim/artifacts` — V12 回合产物子包（D1；S1 基础模块拆分）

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

## 模块边界与依赖方向

```
types
  ↑
encoding           哈希 / 行尾归一化 / JSON 规范化 / 资产集合摘要 / JSON 读取
  ↑
config_codec       ResolvedV12Config 字典往返
  ↑
source_paths       仓库根 / profile / model / 快照角色路径

serialization  →  encoding, config_codec, source_paths
serialization  →  dependencies（仅 build_episode_payload 函数内运行期 import）
dependencies   →  encoding, config_codec, source_paths
snapshot       →  serialization, dependencies, encoding, source_paths
validation     →  dependencies, encoding, config_codec, source_paths
materialization→  validation, dependencies, encoding, config_codec, source_paths
replay         →  materialization, validation
```

上图只画跨模块直接依赖；每个模块还依赖 `types.py`。`serialization` 仅在
`build_episode_payload` 函数内 import `dependencies._assets_section`
（保持原有函数内引用位置，不承诺首次加载时刻），模块级无回边。

依赖是单向的：下层不得 import 上层；三个基础模块
（`encoding` / `config_codec` / `source_paths`）不得 import
`serialization` / `dependencies` / `snapshot` / `validation` /
`materialization` / `replay`、旧 facade 或 `src.sim.episode.execution`
（它们保留的既有跨包函数内引用见下节“允许依赖”）。
任何模块都**禁止**反向 import `src.sim.episode_artifacts`（旧 facade）或
`src.sim.episode.execution`。实现模块的显式运行期 import 图必须无环，由
`tests/test_artifact_dependency_direction.py` 静态校验（含函数内 import、
相对导入、`TYPE_CHECKING` 分支与字面量动态导入）。

## 模块职责

| 模块 | 职责 | 主要符号 |
|------|------|----------|
| `types.py` | 产物类型与 schema/role 常量（唯一类定义处） | `EpisodeArtifacts`、`EpisodeReplayResult`、`EPISODE_SCHEMA`、`ARTIFACT_*`、`SNAPSHOT_*`、`DEPENDENCY_*` |
| `encoding.py` | 哈希、行尾归一化、JSON 规范化与读取、资产集合摘要 | `_sha256_bytes`、`_sha256_file`、`_is_eol_normalized_role`、`_read_normalized_text`、`_role_file_digest`、`_jsonable`、`_canonical_json`、`_assets_digest`、`_read_json` |
| `config_codec.py` | `ResolvedV12Config` 与 JSON 可序列化字典往返 | `config_to_dict`、`config_from_dict` |
| `source_paths.py` | 仓库根、机器人描述/模型路径、快照角色路径解析 | `_repo_root`、`_profile_path_for_config`、`_model_path_for_profile`、`_role_paths`、`_role_paths_from_payload` |
| `serialization.py` | 数组校验、场景/命中信息、完整 payload 组装；基础函数同对象重导出 | `_arrays_from_result`、`_scene_snapshot`、`_hit_section`、`build_episode_payload` |
| `dependencies.py` | 模型资产/XML 依赖闭包扫描、条目归一化、暂存与复制 | `_model_asset_entries`、`_normalize_dependency_entries`、`_build_dependency_entries`、`_write_dependency_copies`、`resolve_verified_assets`、`_DependencyStager`、`_is_ascii_text`、`_loadable_asset_path` |
| `snapshot.py` | 产物写盘与快照元数据 | `write_episode_artifacts`、`_write_snapshot`、`_write_snapshot_metadata` |
| `validation.py` | 读取、来源优先级、模型/资产哈希校验 | `load_episode_artifacts`、`_snapshot_entries`、`_verify_model_assets`、`_verify_and_resolve_sources`、`_verify_loaded_model`、`_resolved_model_path` |
| `materialization.py` | 快照模型物化（跨盘/非 ASCII 路径）与回放 bundle 组装 | `_materialize_profile`、`_materialize_snapshot_model`、`_prepare_replay_config`、`_build_replay_bundle_with_snapshot`、`_model_origin_dir`、`_MATERIALIZED_MODEL_PREFIX` |
| `replay.py` | 公开回放入口与 viewer 可视化 | `build_replay_bundle`、`replay_episode_artifacts`、`_replay_frames`、`_visualize_replay` |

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
   `src.sim.artifacts.__init__` 只暴露稳定入口，不做 MuJoCo 等重型 import。
8. **可变属性 patch 兼容垫片**：既有测试会
   `monkeypatch.setattr(artifacts, "resolve_verified_assets", ...)` 或替换
   `REQUIRE_RESULT_DEPENDENCY_MANIFEST` 后调用 facade 入口。拆分后实现读取
   各子模块的模块全局，因此 facade 末尾安装一个 `ModuleType` 子类，把对
   facade 的属性写入同步到定义该名字的子模块（teardown 恢复原值同样同步），
   保持旧 patch 语义。该垫片只做属性转发、不承载逻辑；转发目标模块列表
   `_ARTIFACT_MODULES` 共 10 个：`types`、`encoding`、`config_codec`、
   `source_paths`、`serialization`、`dependencies`、`snapshot`、
   `validation`、`materialization`、`replay`。同时 facade 保留
   `tempfile` 别名（既有测试通过 `artifacts.tempfile` 打桩 `mkdtemp`）。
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
    手工整合，避免把已消除的循环依赖描述带回来。

## 新增代码放哪里

- 新的产物字段/schema 常量 → `types.py`；
- 新的哈希/JSON 规范化/配置字典往返/角色路径解析 → `encoding.py` /
  `config_codec.py` / `source_paths.py`（改定义模块，不要复制到别处）；
- 新的 payload 组装/数组校验/场景与命中信息 → `serialization.py`；
- 依赖扫描或暂存行为 → `dependencies.py`；
- 写盘/读盘/物化/回放行为 → 对应阶段模块；
- **不要**把逻辑写回 `src/sim/episode_artifacts.py`。

## 何时读

改 `v12_episode_v2` 产物字段、依赖快照、模型/配置哈希、物化目录或回放时；
只读写已生成产物时用下方稳定入口，不必进入 `dependencies.py`/`materialization.py`。

## 稳定入口

```python
from src.sim.artifacts import (
    EpisodeArtifacts,
    build_replay_bundle,
    load_episode_artifacts,
    replay_episode_artifacts,
    write_episode_artifacts,
)
```

## 允许依赖

`artifacts` 只依赖自身子模块、标准库/numpy/pyyaml、`src.utils.mujoco_loader`，以及
`src.robot.model_assets` / `src.robot.model_building` / `src.robot.robot_profile`
的只读模型闭包与配置 helper（延迟导入）；禁止 import 旧 facade
`src.sim.episode_artifacts`、`src.robot.model_factory` 或 `src.sim.episode.execution`；
MuJoCo 只在回放函数内延迟导入。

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

```bash
python -m pytest -q \
  tests/test_artifact_foundations.py \
  tests/test_artifact_dependency_direction.py \
  tests/test_artifact_import_contracts.py \
  tests/test_refactor_shared_types.py \
  tests/test_model_asset_imports.py
```

- `tests/test_artifact_foundations.py`：16 个迁移函数的行为、签名、
  `__module__`、三处同对象导出、facade patch 转发/撤销、跨 CWD 路径。
- `tests/test_artifact_dependency_direction.py`：AST 校验实现模块运行期
  import 无环、基础模块不反向依赖、函数内/相对/动态字面量/`TYPE_CHECKING`
  分支扫描，以及独立子进程导入顺序。

## 最小用例

```python
from pathlib import Path
from src.sim.artifacts import write_episode_artifacts, load_episode_artifacts

# result 来自 run_v12_episode
out = Path("results/example_episode")
write_episode_artifacts(result, out)
artifacts = load_episode_artifacts(out)
print(artifacts.payload["schema_version"], sorted(artifacts.arrays)[:3])
```
