# robot_adapters — V12 双机器人适配深模块包

`src.sim.robot_adapters` 承接原 `src/sim/v12_robot_adapter.py` 的实现；旧路径保留为
**同对象兼容 facade**（`src/sim/v12_robot_adapter.py`），不复制实现。本包负责把
`ResolvedV12Config` 装配成执行/规划双模型的 `V12RobotBundle`，覆盖 RM65 双臂与 R1D 单臂。

## 模块布局

| 文件 | 职责 |
|---|---|
| `types.py` | `SimulationEnv` Protocol、`V12RobotBundle`、`XWallSpec`、`ReplayState`、`RobotGeometry`、`Array` 与共享常量 |
| `rm65.py` | RM65 装配：`RM65SimulationEnv`、执行/规划环境、限位、执行器配置、几何与 X 墙 |
| `r1d.py` | R1D 装配：配置派生、后端/环境工厂、estimated damping/armature 注入、几何与保护接触 |
| `factory.py` | 唯一工厂 `build_v12_robot(config) -> V12RobotBundle`，按 `robot_id` 路由 |
| `__init__.py` | 公开入口（7 项），仅重导出同一对象 |

## 公开入口（稳定 API）

`build_v12_robot`、`V12RobotBundle`、`SimulationEnv`、`RM65SimulationEnv`、`XWallSpec`、
`ReplayState`、`RobotGeometry`。公开 `__all__` 与旧 facade 完全一致且顺序不变。

## 依赖方向与约束

- `types ← rm65 / r1d ← factory ← __init__`；旧 facade 单向引用本包。
- `types.py` 不依赖 `src.sim.episode` / `src.sim.artifacts`；`src` 不 import `scripts`。
- import 期不得加载模型、启动仿真、创建线程或写文件。
- 主动关节地址唯一来源：`V12RobotBundle.active_dof_indices`（RM65 0..5、R1D 6..12）；
  执行/规划模型隔离与物理常量刷新语义保持不变。

## 兼容 seam

`tests/test_v12_runtime_restore.py` 通过 monkeypatch 替换旧 facade 的
`_DEFAULT_CONFIG_PATH`。旧 facade 使用 `_FacadeModule` 把属性写入同步到本包定义该名字的
子模块（与 `src/sim/episode_artifacts.py` 既有拆分惯例一致），不承载业务逻辑。

## 验证

- 行为基线：`evidence/C0/F-baseline/baseline.json`（C1 4 场景）由旧实现捕获，拆分后同输入对照。
- 测试：`tests/test_v12_robot_adapter.py`、`tests/test_active_dof_addressing.py`、
  `tests/test_r1d_tuning_physics.py`、`tests/test_sim_components.py`、`tests/test_safety_contract.py` 等。
