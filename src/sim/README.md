# src/sim — 仿真环境、V12 回合与产物

## 何时读

- 改 MuJoCo 仿真环境、V12 配置解析、回合编排、产物 schema/回放时。
- 需要从配置到 episode 结果、再到 JSON/NPZ 与 replay 的完整链路时。
- 排查 R1D/RM65 双机器人地址、位置/力矩模式或固定案例回归时。

## 职责

| 路径 | 职责 |
|------|------|
| `configuration/` | V12 配置：类型、校验、选择、默认值、覆盖、解析 |
| `episode/` | V12 闭环阶段函数：preparation / assembly / hooks / post_hit / results / execution + T1 评价/恢复与物理覆盖 |
| `artifacts/` | v2 产物：序列化、依赖快照、校验、物化、回放 |
| `v12_config.py` | 配置解析兼容 facade |
| `v12_episode.py` | `run_v12_episode` 兼容 facade |
| `episode_artifacts.py` | 产物/回放兼容 facade |
| `robot_adapters/` | 双机器人适配深模块：`types`/`rm65`/`r1d`/`factory`，`build_v12_robot` 唯一工厂 |
| `v12_robot_adapter.py` | 机器人适配兼容 facade（实现已拆到 `robot_adapters/`） |
| `env.py`、`rm65_env.py` | MuJoCo 环境基类与 RM65 双臂环境 |
| `r1d_*`、`profile_*`、`env_factory.py` | R1D 七维执行/规划环境 |
| `replay.py`、`hit_detection.py` | 轨迹回放与击打判定 |

### 命中字段口径（R1D 的 legacy 与 physical 同源）

- R1D 上 `hit.hit_type`（legacy）与 `hit.physical_hit_type`（physical）来自**同一**
  `SimComponent` 接触判定：同一 `_collect_contact_events` 的 `distance_m<=0` 谓词、
  同一 `racket_face` geom 对、同一 `face_speed_m_s>0.3` 阈值；因此
  `legacy_vs_physical_divergence` 在 R1D 结构上**不可达**（恒无差异）。
- 双字段保留用于 RM65 兼容（RM65 的 legacy 是接触名子串匹配、physical 是 geom 对，
  口径不同）与诊断冗余；**不要为制造差异修改判据**。产物命中主字段取 legacy
  `hit_type`，`physical_*` 字段用于交叉核对。
- 字段与回放校验见 [docs/r1d_v12_usage.md §7](../../docs/r1d_v12_usage.md#7-产物与回放)
  与 [artifacts/README.md](artifacts/README.md)。

### R1D 旧入口退休与原生固定案例的事实来源

- 旧 `r1d_runner.py` 单臂闭环入口（`--sim-task-config` /`r1d_fixed_ball_compat`）
  已按计划在 B2/S6 退休；CLI 不再接受该参数，不保留自动翻译。右臂固定案例改由
  V12 原生固定案例入口承接：`--robot-config` + `--runtime-config` +
  `--task-config configs/r1d_v12_fixed_right.yaml`（`configs/scenarios/r1d_stage3_reachable.yaml`
  冻结三路径/seed/期望命中）。
- 历史事实来源保留：旧入口的 v1 兼容投影写入口已归位
  `artifacts.snapshot.write_v12_r1d_artifacts`，viewer 回放归位
  `artifacts.replay.replay_r1d_episode`；旧 `--viewer` 回放语义与 v1 产物字段
  不变。
- 球位置/速度历史只维护 `SimComponent` 一份：生产入口只在初态播种首帧，JSON/NPZ
  输出与回放直接消费组件数组，不再另建逐步球速来源。
- 安全滤波拒绝/停止事实直接取普通 `EpisodeRunner.run()` 返回的
  `metrics["unsafe"]`；执行侧停止（`stop_reason="execution_stop"`）与安全拒绝
  是两类执行事实，不并入该标志、不冒充 `safety_filter_stop`。
- 实际求解后端取 `MPCController.effective_backend`（写入 `backend.effective`），
  请求值单独保留在 `backend.requested`；不再从规划环境推断实际后端。

## 稳定入口

```python
from src.sim.configuration import resolve_v12_config
from src.sim.episode import V12EpisodeResult
from src.sim.episode.evaluation import EvaluationProtocol
from src.sim.episode.physics import PhysicsOverride
from src.sim.v12_episode import run_v12_episode
from src.sim.artifacts import (
    EpisodeArtifacts,
    build_replay_bundle,
    load_episode_artifacts,
    replay_episode_artifacts,
    write_episode_artifacts,
)
from src.sim.robot_adapters import build_v12_robot
```

- `resolve_v12_config(args=None, explicit_options=None) -> ResolvedV12Config`
- `run_v12_episode(config, ...) -> V12EpisodeResult`（可选
  `ball_initial_state` / `evaluation_protocol` / `physics_override`，默认 None 保持 legacy）
- `write_episode_artifacts(result, output_dir) -> dict[str, Any]`
- `load_episode_artifacts(output_dir) -> EpisodeArtifacts`
- `build_replay_bundle(output_dir) -> V12RobotBundle`
- `replay_episode_artifacts(output_dir, *, speed=1.0, viewer=True, bundle=None) -> EpisodeReplayResult`
- `build_v12_robot(config, ...) -> V12RobotBundle`（RM65/R1D 双机器人绑定；`V12RobotBundle` 提供 `active_dof_indices` 只读地址视图）
- 旧路径 `src.sim.v12_config` / `v12_episode` / `episode_artifacts` / `v12_robot_adapter` 的兼容方式见下文「深子包与兼容 facade」。

## 深子包与兼容 facade

| 关注点 | 推荐入口 | 兼容路径（旧） | 兼容方式 |
|--------|----------|----------------|----------|
| V12 配置解析 | `src.sim.configuration` | `src.sim.v12_config` | 5 个公开名同名重导出（`is` 相同） |
| V12 回合编排 | `src.sim.episode` | `src.sim.v12_episode` | 类型/helper 同名重导出；`run_v12_episode` 由 facade 定义并委托 `episode.execution.run_v12_episode_impl` |
| 产物/快照/回放 | `src.sim.artifacts` | `src.sim.episode_artifacts` | 公开名同名重导出（`is` 相同） |
| 双机器人模型装配 | `src.sim.robot_adapters` | `src.sim.v12_robot_adapter` | 7 个公开名同名重导出（`is` 相同）；`_FacadeModule` 把 `_DEFAULT_CONFIG_PATH` 运行期赋值同步到实现（历史 patch 语义） |

- 新代码优先 import 推荐入口；改兼容路径时必须转发同一实现，禁止第二份实现（`configuration`/`artifacts` 是对象同一，`episode` 是 facade 稳定入口 + 调用时委托）。
- `run_v12_episode` 保留精确旧签名（含 `UNSET` 覆盖参数），并在调用时从 facade 模块读取 `build_v12_robot` / `MPCController` / `SimComponent` 注入实现，旧 monkeypatch 语义不变；新增阶段行为落到 `episode` 对应模块，不要写回 facade。
- `robot_adapters`：`types ← rm65/r1d ← factory ← __init__`；`types` 只依赖标准库/numpy/`src.robot` 类型，不依赖 `episode` / `artifacts`；`factory` 按 `robot_id` 统一装配 RM65/R1D。
- 依赖方向：`types ← 实现模块 ← facade`；facade 只做重导出/委托，不承载实现。

### 规划接触模型（RM-65）

- `robot_adapters.rm65` 的 `planning_env_factory` 调用
  `RM65Env(..., planning_contact_mode=True)`，在规划专用模型上按真实 geom
  归属只删除“球—臂”显式 `<pair>`，保留“球—world”显式 pair，并把臂侧
  geom 的 `contype/conaffinity` 清零；球—world 接触保留用于球轨迹预测。
  实现复用 `load_mujoco_model(xml_transform=...)` 的资产缓存/非 ASCII/
  只读降级路径，变换只删 pair 标签、其余 XML 文本逐字保留。
- 原因：MuJoCo 的显式 pair 绕过 `contype/conaffinity` 筛选，历史
  `set_arm_collision(False)` 无法阻止 `r_racket_face–ball` 接触，规划
  rollout 会随候选位置/球态漂移。执行环境 `RM65Env` 不经过该路径，全局
  碰撞、球反弹、执行安全与 `PredictiveSafetyFilter` 语义保持不变。
- 规划与执行模型除 pair/臂遮罩外逐位一致（关节/执行器/几何/积分器同源）；
  两后端共享同一规划环境。回归见 `tests/test_planning_contact_contract.py`。
- 当前 RM65 固定模板不含 `<include>`，该窄合同不承诺支持 include 变体：
  `MjSpec.from_string` 无基目录参数，包含文件会相对进程 CWD 解析且所有权
  可能不完整。变体模板须先展开 `<include>`；不得把本实现描述为完整
  XML/model 变换框架。旧直连执行 env 的五个脚本按本报告与本文档的 T0 历史
  范围声明，不由本规划合同覆盖（`scripts/README.md` 仅记录其基线/评估用途）。

## 允许依赖

- `configuration` 是叶子：只依赖标准库、numpy、`src.robot` 的 profile/参数类型；不导入 `episode` / `artifacts`。
- `episode` 可依赖 `configuration`、`v12_robot_adapter`、`src.ilqt`、`src.robot`；不反向依赖 `artifacts`。
- `artifacts` 只依赖自身子模块与通用工具；禁止 import 旧 `episode_artifacts` facade 或 `episode.execution`。
- `robot_adapters` 不得 import `scripts`；import 期不加载 MuJoCo 模型、不启动仿真、不写文件。
- `src.sim` 不得 import `scripts`；import 期不启动仿真、不写文件、不起线程。

## 测试

```bash
python -m pytest \
  tests/test_v12_config.py \
  tests/test_configuration_migration.py \
  tests/test_v12_shared_pipeline.py \
  tests/test_episode_decomposition.py \
  tests/test_v12_runtime_restore.py \
  tests/test_episode_artifacts.py \
  tests/test_artifact_import_contracts.py \
  tests/test_v12_robot_adapter.py \
  tests/test_active_dof_addressing.py \
  tests/test_r1d_v12_acceptance.py -q
```

## 最小用例

```python
from pathlib import Path
from src.sim.configuration import resolve_v12_config
from src.sim.v12_episode import run_v12_episode
from src.sim.artifacts import write_episode_artifacts, load_episode_artifacts

config = resolve_v12_config()
result = run_v12_episode(config)
out = Path("results/example_episode")
write_episode_artifacts(result, out)
artifacts = load_episode_artifacts(out)
print(artifacts.payload["schema"])
```

更多细节见 `configuration/README.md`、`episode/README.md`、`artifacts/README.md`、`robot_adapters/README.md`。
