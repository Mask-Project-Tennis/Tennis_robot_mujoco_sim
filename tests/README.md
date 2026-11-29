# tests/ — 单元测试与回归测试

> 测试文件与 `src/`、`scripts/` 结构对应；运行命令统一从仓库根目录执行。
> 分类 marker（`acceptance` / `performance` / `slow`）注册在根目录 `pytest.ini`，默认全量执行，
> 可用 `-m` 过滤。marker 只做分类，不改变任何测试自身的断言、容差、期望与预算。

## 运行

```bash
# 全量测试（根 pytest.ini 设置 testpaths=tests，等价于 python -m pytest tests/ -q）
python -m pytest -q

# 快测：跳过 acceptance / performance / slow 分类用例
python -m pytest -q -m "not acceptance and not performance and not slow"

# 只跑验收、性能基准与长耗时用例
python -m pytest -q -m "acceptance or performance or slow"

# 单文件
python -m pytest tests/test_replay.py -v

# 按 keyword 筛选
python -m pytest tests/ -k "safety" -v

# 显示警告
python -m pytest tests/ -q -W default::RuntimeWarning
```

> `testpaths` 只限制默认发现边界；显式指定 `tests/` 以外的路径时仍按参数运行。

### 环境前置

- **C++ 扩展必须在当前工作树真实构建**：`python setup.py build_ext --inplace`；
  禁止跨工作树共享/链接 `.so`。未构建时 `tests/test_cpp_*` 只对“确有 C++ 语义”的用例明确报错
  （不静默跳过），纯 Python 回退用例照常运行。
- **历史等价性/安全证据用例需要冻结历史 checkout**：
  `EPISODE_ASSESSMENT_LEGACY_BASE=/path/to/legacy/worktree python -m pytest ...`；
  未设置时相关测试直接 fail 并给出修法，不 skip、不 xfail。
- **Linux 建议先设置 MuJoCo 动态库路径**：命令唯一维护在
  [AGENTS.md §构建与环境](../AGENTS.md#构建与环境)，本文件只引用、不重复展开。
  该设置用于让运行、模型加载与 C++ 扩展使用同一套 MuJoCo 动态库并保证扩展加载；
  它不是普通 `import mujoco` 能否成功的硬性前置，本机未设置时简单导入仍可成功。

> 快测集合仍包含真实 MuJoCo 仿真与子进程测试，不承诺固定秒数；分类只表示相对耗时预算，
> 具体行为以各测试文件内的断言与命令参数为准。

## 模块导航（按 tests/ 实际目录结构）

`tests/` 采用扁平布局（每个测试文件对应 `src/` 或 `scripts/` 的一个模块/关注点），
共享辅助模块为 `r1d_reference.py`、`_r1d_process_handshake.py`；
`fixtures/` 存放冻结数据与契约样例（`fixtures/t0_baselines/`、`fixtures/r1d_review_contract/`）。

| 关注点 | 代表性测试文件 |
|--------|----------------|
| 基础数值/模型/加载 | `test_kinematics.py`、`test_linearize.py`、`test_jacobian_cache.py`、`test_math_utils.py`、`test_noise.py`、`test_mujoco_loader.py`、`test_model_*.py` |
| iLQR/代价/C++ 加速 | `test_mpc.py`、`test_cost_*.py`、`test_composite_cost.py`、`test_cpp_*.py`、`test_multi_robot_*.py`、`test_warmstart_helpers.py` |
| 回合管线/组件 | `test_episode_runner.py`、`test_mpc_controller.py`、`test_component_protocols.py`、`test_sim_components.py`、`test_v12_*.py`、`test_runner_*.py`、`test_async_plan_generation.py` |
| 策略/重规划 | `test_strategies.py`、`test_follow_through.py`、`test_hit_point_refiner.py`、`test_replan_*.py`、`test_mpc_helpers.py` |
| 仿真环境/场景/执行 | `test_actuator_modes.py`、`test_planning_env*.py`、`test_court_*.py`、`test_tennis_scene.py`、`test_robot_factory.py`、`test_execution_*.py` |
| 感知/球/估计 | `test_ball*.py`、`test_estimator_pipeline.py`、`test_contact_observation_gap_detection.py` |
| 产物/回放/评估 | `test_replay*.py`、`test_artifact_*.py`、`test_episode_artifact*.py`、`test_episode_assessment_*.py`、`test_episode_safety_evidence.py`、`test_trajectory_*.py` |
| R1D 专项与验收 | `test_r1d_*.py`（模型/配置/管线/物理/调参/验收证据链）、`test_unitree_r1d_*.py` |
| 真机部署 | `test_real_*.py`、`test_robot_interface.py`、`test_safety_monitor.py`、`test_fake_robot.py`、`test_torque_to_position.py`、`test_adaptive_timer.py` |
| 脚本/实验设施/论文图表 | `test_joint_tracking_*.py`、`test_paper_*.py`、`test_paired_*.py`、`test_plot_r1d_smoke_stats.py`、`test_run_20hits_video.py`、`test_inspect_*.py` |
| 契约/迁移/防回归 | `test_*_contract*.py`、`test_*migration*.py`、`test_refactor_shared_types.py`、`test_production_sim_config_guard.py`、`test_facade_cancellation.py` |

## 编写规范

- **文件命名**：`test_<模块名>.py`，与 `src/`、`scripts/` 结构对应
- **中文 docstring**：所有测试函数和类使用中文 docstring（Google 风格）
- **Mock 优先**：不依赖 MuJoCo 的测试用 Fake 类（如 `FakeMPC`、`FakeExecutor`、`FakeRobot`）
- **环境变量**：需 MuJoCo 的测试通过 fixture 提供环境实例，不硬编码模型路径
- **TDD 纪律**：新功能先写 RED 测试，watch fail，再写 GREEN 实现
- **测试分类**：新增固定场景/冻结基线/端到端验收到 `acceptance`；对墙钟耗时或加速比设阈值到
  `performance`；运行时间较长、无独立验收语义的到 `slow`。只加 decorator，不改变测试内容；
  不得用 `addopts` 或文件级排除改变默认全量执行的行为。

## Mock 基础设施

位于 `test_episode_runner.py` 中的 Fake 类可跨文件复用：

| Fake 类 | 模拟对象 | 关键行为 |
|---------|---------|---------|
| `FakeMPC` | MPCController | 第 N 步 done，返回固定 MPCStepResult |
| `FakePerception` | PerceptionComponent | 总返回 (zeros(3), zeros(3)) |
| `FakeExecutor` | ExecutorComponent | 记录所有 execute 调用 |
| `FakeSafety` | SafetyComponent | 总是放行 |
| `UnsafeSafety` | SafetyComponent | 总是拒绝 |

`FakeRobot` 实现在 `src/real/fake_robot.py`，由 `test_fake_robot.py` 验证其满足
`RobotArmInterface` 协议，供真机模块测试使用。
