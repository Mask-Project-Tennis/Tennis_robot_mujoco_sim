# Skill: 文件管理（file_management）

## 目的
管理项目文件：创建、移动、重命名、删除文件，确保符合 AGENTS.md 的全局规则以及
[src/README.md](../src/README.md)、[scripts/README.md](../scripts/README.md) 维护的模块/脚本索引。
调用时机：添加新文件、重组模块、清理项目时。

## 文件命名规范

| 类型         | 命名规则               | 示例                      |
|--------------|------------------------|---------------------------|
| Python 模块  | `snake_case.py`        | `kinematics.py`           |
| MuJoCo 模型  | `snake_case.xml`       | `rm65_model.xml`          |
| 配置文件     | `snake_case.yaml`      | `default.yaml`            |
| 测试文件     | `test_<module>.py`     | `test_kinematics.py`      |
| 脚本文件     | `snake_case.py`        | `train_ilqt.py`           |
| Skill 文件   | `snake_case.md`        | `framework_design.md`     |

## 核心规则

### 禁止事项
1. **禁止未经用户同意修改 `src/robot/rm65_model.xml`** — 它是 DOF 数、执行器和关节顺序的唯一事实来源
   （`src/robot/model.xml` 是旧单臂模型，不是主模型；模型事实以 [src/robot/README.md](../src/robot/README.md) 为准）
2. **禁止未经用户同意删除文件** — 必须先确认
3. **禁止硬编码路径** — 使用 `pathlib.Path` 处理文件路径
4. **禁止硬编码参数** — 可调参数放 `configs/*.yaml`
5. **禁止在源码中使用 `print`** — 使用 `logging` 模块

### 必须事项
1. **新建 Python 包目录必须创建 `__init__.py`**
2. **新建源文件优先复用已有行为/依赖测试；只有实际行为缺口才新增测试**
   （测试按行为而非“源文件镜像”组织；目录结构映射仅供定位现有覆盖，不要求一一对应）
3. **导入使用绝对路径**：`from src.ilqt.solver import ILQTSolver`
4. **文件路径使用 `pathlib.Path`**，不拼接字符串
5. **中文 docstring 和中文注释**，英文变量名

### 文档与导航维护规则

- 新增/改名/移动文档后，必须从 [docs/README.md](../docs/README.md)、根
  [AGENTS.md](../AGENTS.md) 或对应模块 README 可达；同步修所有入链（相对路径按文件深度）。
- 文档引用源码用**符号/模块**定位，不写易漂移行号；历史数字带日期与平台，未核实显式标注；
  仿真临时值不得写成硬件权威值。
- `docs/architecture/`、`.workflow/` 等过程资料**不提交进仓库**；长期有效的结论迁移到
  `docs/` 正式文档或模块 README。
- 模块 README 只维护“何时读/职责/入口/依赖/不变量/验证”，不复制算法公式、实验数字与
  脚本完整清单（这些各有单一事实来源）。
- 目录职责变化时同步：模块 README → 根 AGENTS 路由 → `scripts/README.md`；根文档只保留
  全局约束与路由，不复制局部细节。
- 是否拆分模块/文件按**变更场景**判断（共同变更/共享知识/变化概率），不以行数硬阈值；
  原则见 [framework_design.md §可维护性治理](framework_design.md#可维护性治理)
  与 [docs/agent_maintainability_governance.md](../docs/agent_maintainability_governance.md)。

## 文件创建检查清单

### 创建 Python 源文件
- [ ] 文件在正确的 `src/` 子目录下
- [ ] 所在目录有 `__init__.py`
- [ ] 函数签名有类型提示
- [ ] 公有函数有中文 docstring
- [ ] 核心逻辑有中文注释
- [ ] 已确认现有行为/依赖测试是否覆盖；仅缺口才新增 `tests/test_*.py`
- [ ] 无循环导入（复用现有导入契约检查）

### 创建 MuJoCo 模型文件
- [ ] 放在 `src/robot/` 目录
- [ ] 关节/执行器数量与目标机器人描述一致（RM65 双臂 12DOF；R1D 单侧 7DOF）
- [ ] 关节顺序与 [src/robot/README.md §模型维数与关节布局](../src/robot/README.md#模型维数与关节布局) 及生成脚本一致
- [ ] 包含球拍几何体作为末端执行器（`racket_center` site 链）
- [ ] 关节限位合理（防止 iLQR 生成不可行轨迹）
- [ ] R1D 模型片段由 `scripts/tools/build_r1d_model.py` 生成，勿手改生成产物

### 创建配置文件
- [ ] 放在 `configs/` 目录
- [ ] 使用 YAML 格式
- [ ] 包含所有可调参数（时间步长、iLQR 迭代次数、代价权重等）
- [ ] 有中文注释说明各参数含义
- [ ] 未知硬件值保留显式 `null`，不得代填

### 创建脚本文件
- [ ] 放在正确的 `scripts/` 子目录（见下方分类规则）
- [ ] 使用 `argparse` 解析命令行参数
- [ ] 需要时支持 `--config` 指定配置文件路径
- [ ] 输出目录与产物格式在 docstring 中写明
- [ ] 路径使用 `Path(__file__).resolve().parent...` 相对定位，层数与目录深度匹配
- [ ] 创建/移动后更新 `scripts/README.md`（AGENTS.md 只维护全局导航，不再维护完整脚本表）

## scripts/ 目录分类规则

### 根目录（被引用的核心仿真脚本）

**原则：被其他脚本通过 Python `import` 或 `subprocess` 调用的活跃脚本留在根目录。旧脚本归档至 `archive/`。**
根目录 8 个脚本的准确清单与用途以 [scripts/README.md §根目录](../scripts/README.md#根目录8-个) 为准。

| 脚本 | 分类理由（示例） |
|------|-----------------|
| `rm65_mpc_v12.py` | ★ 活跃主脚本，exp9-15 batch subprocess + wrapper import |
| `rm65_mpc_v11.py` | V11 薄壳（委托到 V12） |
| `rm65_mpc_ilqr_5_5.py` | Tube/iLQR 基线（工具脚本依赖） |
| `rm65_evaluate.py` | 评估脚本（realtime_batch import） |
| `run_20hits_video.py` | 独立运行 |
| `run_real_robot.py` | 真机入口 |
| `replay_trajectory.py` | 轨迹回放入口 |
| `trajectory_studio.py` | 轨迹交互式查看/编辑工具 |

> V6-V10 + tube 变体已归档至 `scripts/archive/`（详见 `archive/README.md`）

### 子目录分类

| 目录 | 用途 | 判定条件 |
|------|------|---------|
| `sim/` | 独立仿真脚本（变体、benchmark、训练） | 可独立运行的仿真，不被其他脚本引用 |
| `exp/` | 实验运行器（包装·批量·扫参） | 通过 subprocess 调用根目录仿真脚本 |
| `extract/` | 结果提取（日志/产物 → CSV/JSON） | 解析实验日志输出结构化数据 |
| `plot/` | 论文图表生成 | 读取数据文件生成 matplotlib 图表 |
| `tools/` | 独立工具（查看器·扫描·诊断）；`test_unitree_robot/` 为 R1D 分级验收分项目录（S4–S6 实现中，见 [README](../scripts/tools/test_unitree_robot/README.md)） | 一次性分析/可视化工具；分项验收按阶段独立运行 |
| `test/` | 快速验证脚本 | 通过 subprocess 调用仿真做快速测试 |

### 新建脚本的分类决策树

1. **被其他脚本引用？** → 留根目录
2. **是仿真主脚本（MPC/iLQR/控制循环）？** → `sim/`
3. **批量运行多个条件并收集结果？** → `exp/`
4. **解析日志输出 CSV/统计？** → `extract/`
5. **读取数据生成图表？** → `plot/`
6. **查看器/扫描器/一次性诊断？** → `tools/`
7. **快速验证某功能是否正常？** → `test/`

## 脚本移动检查清单

- [ ] 确认目标文件未被其他脚本引用（`grep` 搜索文件名）
- [ ] 移动到正确子目录
- [ ] 修复 `Path(__file__).resolve().parent` 层数（根=2层, 子目录=3层）
- [ ] 修复 docstring/usage 中的路径示例（`scripts/xxx` → `scripts/sub/xxx`）
- [ ] 更新 `scripts/README.md` 详细清单
- [ ] 仅当全局导航变化时更新 `AGENTS.md`（目录树已由模块 README 维护）

## 目录结构映射

源文件与测试文件的对应关系（以 `tests/` 实际文件为准；测试文件与 `src/` 结构对应）：

```
# ── 基础模块 ──
src/robot/kinematics.py           → tests/test_kinematics.py
src/dynamics/linearize.py         → tests/test_linearize.py（+ test_multi_robot_linearize.py、test_actuator_modes.py）
src/sim/env.py                    → 无专属测试；由 tests/test_kinematics.py、tests/test_linearize.py 等间接覆盖
src/sim/rm65_env.py               → tests/test_actuator_modes.py（+ test_multi_robot_env.py 等）
src/sim/replay.py                 → tests/test_replay.py
src/sim/hit_detection.py          → tests/test_hit_detection.py
src/utils/math_utils.py           → tests/test_math_utils.py

# ── iLQR 核心 + 共享模块 ──
src/ilqt/solver.py                → tests/test_mpc.py、tests/test_mpc_controller.py（+ test_solver_backend_selection.py）
src/ilqt/cost.py                  → tests/test_composite_cost.py、tests/test_cost_protocol.py、tests/test_cost_regression.py
src/ilqt/utils.py                 → 无专属测试；由 tests/test_mpc.py、tests/test_replan_core.py 等间接覆盖
src/ilqt/tube_types.py            → 无专属测试；由 tests/test_replan_core.py 等间接覆盖
src/ilqt/tube_builder.py          → (通过 test_replan_core 间接覆盖)
src/ilqt/tube_cost.py             → (通过 test_replan_core 间接覆盖)
src/ilqt/mpc_helpers.py           → tests/test_mpc_helpers.py
src/ilqt/replan_core.py           → tests/test_replan_core.py
src/ilqt/ball_predictor.py        → tests/test_ball_predictor.py

# ── 管线架构 ──
src/ilqt/mpc_controller.py        → tests/test_mpc_controller.py
src/ilqt/episode_runner.py        → tests/test_episode_runner.py
src/ilqt/step_context.py          → tests/test_episode_runner.py (StepContext hook 验证)
src/ilqt/strategy_config.py       → tests/test_episode_runner.py (StrategyConfig DI 验证)
src/ilqt/components/protocols.py  → tests/test_component_protocols.py
src/ilqt/components/sim_component.py      → tests/test_sim_components.py
src/ilqt/components/sim_perception.py     → tests/test_sim_components.py
src/ilqt/components/predictive_safety.py  → tests/test_sim_components.py + tests/test_safety_contract.py
src/ilqt/components/basic_safety.py       → tests/test_sim_components.py

# ── 策略模块 ──
src/ilqt/strategies/follow_through.py    → tests/test_follow_through.py
src/ilqt/strategies/hit_point_refiner.py → tests/test_hit_point_refiner.py
src/ilqt/strategies/replan_mode.py       → tests/test_replan_mode.py
src/ilqt/strategies/phase_schedule.py    → tests/test_strategies.py
src/ilqt/strategies/direction.py         → tests/test_strategies.py

# ── 真机边界层：RM65 子包（旧顶层路径为同对象 facade） ──
src/real/rm65/config.py           → tests/test_robot_interface.py (含 SafetyConfig)
src/real/rm65/robot_interface.py  → tests/test_robot_interface.py
src/real/rm65/fake_robot.py       → tests/test_fake_robot.py
src/real/rm65/real_runner.py      → tests/test_real_runner.py
src/real/robot_arm_protocol.py    → tests/test_fake_robot.py (isinstance；共享层)
src/real/rm65/runner_factory.py   → tests/test_real_runner.py + test_replan_core.py
src/real/rm65/robot_executor.py   → (通过 test_real_runner 间接覆盖)
src/real/perception_adapter.py    → (通过 test_real_runner 间接覆盖；共享层)
src/real/rm65/safety_adapter.py   → (通过 test_real_runner 间接覆盖)

# ── 真机边界层：R1D 子包（驱动/诊断/验收） ──
src/real/r1d/r1d_config.py        → tests/test_r1d_config.py
src/real/r1d/r1d_mapping.py       → tests/test_r1d_mapping.py
src/real/r1d/r1d_command_policy.py→ tests/test_r1d_command_policy.py
src/real/r1d/r1d_state_buffer.py  → tests/test_r1d_state_buffer.py
src/real/r1d/r1d_transport.py     → tests/test_r1d_transport.py
src/real/r1d/unitree_r1d_interface.py → tests/test_unitree_r1d_interface.py
src/real/r1d/r1d_factory.py       → tests/test_r1d_factory.py
src/real/r1d/r1d_diagnostics.py   → tests/test_r1d_diagnostics.py
src/real/r1d/diagnostics/records.py    → tests/test_r1d_diagnostic_records.py
src/real/r1d/diagnostics/evaluation.py → tests/test_r1d_diagnostic_evaluation.py
src/real/r1d/diagnostics/writing.py    → tests/test_r1d_diagnostic_writing.py
（S4–S6 新增 acceptance/sdk_probe/acceptance_config → tests/test_r1d_acceptance*.py、tests/test_r1d_sdk_probe.py；分项 CLI 入口为 scripts/tools/test_unitree_robot/，现场说明见 docs/unitree_real_acceptance.md）

# ── 跨子包/迁移契约 ──
tests/test_real_package_contracts.py → 依赖方向/facade 同一性/导入副作用/CLI 参数
tests/test_real_rm65_migration.py / tests/test_real_r1d_migration.py → 旧路径契约

# ── 网球场景 ──
src/tennis/ball.py                → tests/test_ball.py
src/tennis/hitting.py             → tests/test_ball.py

# ── 异步规划 ──
src/ilqt/async_replanner.py       → tests/test_async_replanner.py
src/ilqt/planning_env.py          → tests/test_planning_env.py + test_planning_env_ball.py
```

## 结果目录规范
- `results/` 目录存放运行输出（日志、轨迹数据、图表），不纳入版本控制
- 输出目录与产物格式以对应入口文档为准（如 [docs/r1d_v12_usage.md §7 产物与回放](../docs/r1d_v12_usage.md#7-产物与回放)）
- 批量实验数据统一放 `experiment_data/`，见 [experiment_design](experiment_design.md) 与 [docs/experiments/README.md](../docs/experiments/README.md)
