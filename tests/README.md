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
- **历史等价性/安全证据用例需要冻结历史 checkout（H2 oracle）**：用
  `EPISODE_ASSESSMENT_LEGACY_BASE=<ORACLE_DIR>` 指定历史 checkout 的绝对路径。
  未设置、路径不存在、HEAD 不符、工作区不干净或缺少仓库标记时，相关用例**直接 fail 并给出修法，
  不 skip、不 xfail**（`EPISODE_ASSESSMENT_BASE` 是 H1 旧变量，不能替代它）。
  受影响用例：
  - `tests/test_episode_assessment_equivalence.py::test_legacy_scoring_parent_vs_new`
  - `tests/test_episode_safety_evidence.py::test_legacy_v1_output_matches_frozen_implementation`

  `tests/test_episode_assessment_baseline_contract.py` 的 gate 用例用假仓库校验上述失败语义
  （缺失/空白/无效/错 HEAD/脏树/旧变量等），其 `test_frozen_commit_objects_match_pinned_shas`、
  `test_frozen_commit_is_ancestor_of_current_head` 还要求**当前仓库对象库**含冻结提交
  （正常克隆或 `git fetch origin main` 即满足）；`test_episode_assessment_current_behavior.py`
  不依赖该变量。未设置环境变量时：equivalence 用例明确 fail 要求设置，safety_evidence 用例会尝试
  回退到 `<ROOT>/.worktrees/r1d-sim-integrity-history`，该目录不存在时同样 fail。

  冻结 oracle 身份由测试常量固定，**不得用当前实现或其它提交冒充**：

  | 项 | 值 |
  |---|---|
  | commit / `HEAD` | `e8416ef05e24a6757bbf778615ed07c17c79134f` |
  | tree | `fef010f1730d2393fe9beb722fdb199f9b685d34` |
  | 仓库标记文件 | `src/sim/v12_episode.py` |
  | `src/sim/episode/execution.py` sha256 | `ea42c9d816c030f7b2fee409e72df901d698b3abc11c855267399f90b49ea3ab` |
  | `src/sim/episode/evaluation.py` sha256 | `4fe09548811d829c365d6519f8cb51638aa76f1d858dcbe45f0134f2fd4653c9` |
  | 工作区 | `git status --porcelain --untracked-files=all` 必须为空 |

  获取方式（不依赖他机固定路径；该提交是 `origin/main` 的历史祖先，完整克隆 /
  `git fetch origin main` 即已含该对象）：

  ```bash
  REPO=/path/to/Tennis_robot_mujoco_sim
  ORACLE="$REPO/.worktrees/r1d-sim-integrity-history"   # 可为任意绝对路径，下面配成同一路径
  FROZEN=e8416ef05e24a6757bbf778615ed07c17c79134f

  git -C "$REPO" fetch origin main
  git -C "$REPO" worktree add --detach "$ORACLE" "$FROZEN"

  # 校验身份（全部必须满足）
  git -C "$ORACLE" rev-parse HEAD                       # 必须等于 $FROZEN
  git -C "$ORACLE" rev-parse 'HEAD^{tree}'              # fef010f1730d2393fe9beb722fdb199f9b685d34
  git -C "$ORACLE" status --porcelain --untracked-files=all   # 输出必须为空
  sha256sum "$ORACLE/src/sim/episode/execution.py" \
            "$ORACLE/src/sim/episode/evaluation.py"     # 等于上表两个 sha256

  export EPISODE_ASSESSMENT_LEGACY_BASE="$ORACLE"
  python -m pytest tests/test_episode_assessment_equivalence.py \
      tests/test_episode_safety_evidence.py -q
  ```

  - 也可复用既有的只读 oracle checkout（例如共享仓库的
    `<ROOT>/.worktrees/r1d-sim-integrity-history`）：只读取，不修改、不切分支、不推送。
  - 若目标机器对象库不含该提交且远端不可用，可传输**单 ref 可恢复包**（自包含；只导出
    `refs/tags/frozen-oracle` 一个 ref，不导出其它 refs，也不推任何 ref）。在一台已有该提交
    对象的机器上创建、在目标机器恢复：

  ```bash
  # 创建（临时 seed 仓库承接 ref，不修改源仓库 refs）
  TMP=$(mktemp -d)
  git clone -q --shared --no-checkout "$REPO" "$TMP/seed"
  git -C "$TMP/seed" tag frozen-oracle "$FROZEN"
  git -C "$TMP/seed" bundle create "$TMP/frozen-oracle-e8416ef.bundle" refs/tags/frozen-oracle

  # 恢复（bundle 只含该 ref；克隆后 HEAD 即冻结提交）
  git clone -b frozen-oracle "$TMP/frozen-oracle-e8416ef.bundle" "$ORACLE"
  git -C "$ORACLE" rev-parse HEAD                       # 必须等于 $FROZEN
  ```

    本机实测：包约 104–105 MB，含该提交可达的 293 个 commit；`git bundle create` **不能**
    用 `--depth=1` 浅包（恢复时报缺父对象），必须用自包含包。
  - H1 历史逐字命令（见 `tests/test_episode_assessment_equivalence.py` 模块 docstring）除本
    oracle 外还要求 base-e3 checkout `148a921fca64452cd9b551ff3c1313bdff454cef`
    （`EPISODE_ASSESSMENT_BASE=<ROOT>/.worktrees/r1d-sim-integrity-base-e3`，且 cwd 必须是历史
    checkout）；`EPISODE_ASSESSMENT_BASE` 不被 H2/H3 oracle 测试接受，不要用它替代
    `EPISODE_ASSESSMENT_LEGACY_BASE`。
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
