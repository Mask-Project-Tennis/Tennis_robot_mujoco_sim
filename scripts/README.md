# scripts/ 目录结构

## 组织原则

- **根目录保留活跃核心脚本**（V12 + 工具入口）
- **按功能分类入子目录**（sim/exp/extract/plot/tools/test）
- **旧脚本归档至 `archive/`**（V6-V10 + tube + 旧实验，详见 `archive/README.md`）

## 脚本索引

| 目录 | 数量 | 内容 | 运行方式 |
|------|------|------|---------|
 | `scripts/` (根) | 8 | 活跃核心脚本 | `python scripts/xxx.py --args` |
| `sim/` | 5 | 独立仿真（MPC/iLQR/Training/工具） | `python scripts/sim/xxx.py --args` |
| `exp/` | ~21 + 子包 | 活跃实验基础设施（exp9-15 + R1D 论文 smoke `paper_smoke/` + T7 调参 `r1d_tuning_*`：证据/门禁/调度） | `python scripts/exp/xxx.py --args` |
| `extract/` | 10 + 子包 | 结果提取：日志/产物 → CSV/JSON（含 `paired_analysis/`） | `python scripts/extract/xxx.py` |
| `plot/` | 15 + 子包 | 论文图表生成 + R1D per-case smoke 图（含 `paper/`） | `python scripts/plot/xxx.py` |
| `tools/` | 23 + 分项目录 | 独立工具（查看器·扫描·诊断·可视化·轨迹残影渲染·R1D 模型构建与预览·R1D 只读/低速诊断·R1D 传输发布基准）+ `test_unitree_robot/` R1D 分级验收分项目录（已实现，离线/fake 验证；含阶段 5 V12 轨迹转换/重演 `08`/`09`） | `python scripts/tools/xxx.py`；分项见 [tools/test_unitree_robot/README.md](tools/test_unitree_robot/README.md) |
| `test/` | 1 | 快速验证脚本（check_substep_sensitivity.py） | `python scripts/test/check_substep_sensitivity.py` |
| `archive/` | 59 | 已归档（V6-V10 + tube + 旧实验 + 旧 sim 脚本） | 详见 `archive/README.md` |

## 可维护性子包与兼容入口

| 关注点 | 新入口 | 兼容入口 |
|---|---|---|
| 论文 smoke manifest/任务/续跑 | `scripts.exp.paper_smoke` | `scripts/exp/run_r1d_paper_smoke.py` |
| 配对统计 | `scripts.extract.paired_analysis` | `scripts/extract/paired_stats.py` |
| 论文图表 | `scripts.plot.paper` | `scripts/plot/paper_figs.py` |
| T7 调参证据/结果行 | `scripts.exp.tuning_evidence` | `scripts/exp/r1d_tuning_evidence.py` |
| T7 调参门禁/阶段启动 | `scripts.exp.tuning_gates` | `scripts/exp/r1d_tuning_gates.py` |

- 新代码优先 import 新包；兼容入口必须转发同一对象，禁止第二份实现。
- `scripts/` 不得被 `src/` 反向 import；`batch_runner.py`/`run_catalog.py` 属主代理独占。
- 详细说明见各子包 README：[exp/](exp/README.md#深子包与兼容-facade)、[extract/](extract/README.md#深子包与兼容-facade)、[plot/](plot/README.md#深子包与兼容-facade)、[tuning_evidence/](exp/tuning_evidence/README.md)、[tuning_gates/](exp/tuning_gates/README.md)；论文 smoke 链路见 [exp/README.md §论文 smoke 链路](exp/README.md#论文-smoke-链路)。
- 深子包 README：[paper_smoke/](exp/paper_smoke/README.md)（论文 smoke）、[paired_analysis/](extract/paired_analysis/README.md)（配对统计）、[paper/](plot/paper/README.md)（论文图表）；分别对应上表 `scripts.exp.paper_smoke` / `scripts.extract.paired_analysis` / `scripts.plot.paper`。

## 常用命令

下列命令在仓库根目录执行；仿真/真机命令的边界与前置条件见各专题文档，未通过的验收能力不得当作已验收。

**真机命令需现场授权（先读）**：`run_real_robot.py`、`replay_trajectory.py` 等真机入口执行**真机路径**前需现场授权，并满足对应机体既有前置——R1D 阶段 4 须 G3 实机只读通过、G4 全部确认项冻结（G3/G4 仅约束 Unitree R1D，不适用于 RM65）；RM65 按既有安全流程执行。`replay_trajectory.py` 未加 `--mock` 时**默认连接真机**，离线验证/流程演练必须显式加 `--mock`（FakeRobot，无真机）。本节仅汇总前置提示，不新增、不取消任何操作授权；详见 [src/real/README.md §安全红线](../src/real/README.md#安全红线先读)。R1D 分级验收的分项顺序、前置与判据见 [docs/unitree_real_acceptance.md](../docs/unitree_real_acceptance.md)（待现场执行，不是已运行报告）与 [tools/test_unitree_robot/README.md](tools/test_unitree_robot/README.md)。

```bash
# 仿真（力矩模式，默认）
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7
# 位置模式仿真
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --position-mode
# 离线测试
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 9
# 真机限位部署（追加到上述命令；TCP 1.0 m/s，默认仿真为 1.8）
#   --limits-config configs/real_robot.yaml
# 真机机器人描述（追加；默认即 configs/robots/rm65.yaml，阶段 1 仅支持 RM65）
#   --robot-config configs/robots/rm65.yaml
# TCP 软惩罚实验（追加；默认 0 禁用）
#   --Q-tcp-soft 5000
# 关节安全扫描
python scripts/tools/scan_joint_safety.py
# R1D 右臂闭环仿真（V12 注册表 + 共享管线，离线；完整参数与产物见上方 R1D 小节）
python scripts/rm65_mpc_v12.py --robot-config configs/robots/r1d_right.yaml \
  --output results/r1d_episode_right --seed 42 --no-plot
# 需要显式原生任务文件（五顶层 schema，如固定来球三字段）时追加：
#   --task-config configs/r1d_v12_fixed_right.yaml
# R1D×V12 固定案例 / 论文 smoke：见上方 R1D×V12 小节与 docs/r1d_v12_usage.md §0
# R1D 阶段 5A 离线转换：受控 V12 position 产物 → 自证重演 bundle（零硬件配置/零 SDK，不连接设备）
python scripts/tools/test_unitree_robot/08_convert_v12_trajectory.py \
  --episode-dir results/r1d_episode_right --output-dir results/r1d_replay_bundles/ep_0001
# R1D 阶段 5B 离线预检：--dry-run 零连接/零 attempt 目录/不导入真实 SDK
# （未冻结的 hardware/重演模板会在连接前退出 2，属预期；真实运动需 G4 冻结 + 现场授权）
python scripts/tools/test_unitree_robot/09_trajectory_replay.py \
  --bundle-dir results/r1d_replay_bundles/ep_0001 \
  --hardware-config configs/robots/r1d_hardware_<side>.yaml \
  --replay-config configs/robots/r1d_replay_template.yaml \
  --slot-policies <冻结槽位策略 YAML> --dry-run
# 多机器人关节查看器（默认 RM65；R1D 加 --robot-config configs/robots/r1d_right.yaml --racket-config configs/rackets/blade100_v9_reference.yaml）
python scripts/tools/rm65_joint_viewer.py
# 代码检查
ruff check src/ tests/ scripts/
```

### CLI 退出码与失败证据（B4/S11；E-101）

- 成功（`execution_outcome="completed"`）写出 v2 产物后返回 `0`；失败**非零退出**
  并显式打 stderr：RM65 的运行期异常与写盘异常、R1D overlay 的写盘异常为 `exit 1`，
  stderr 标 `episode_failed=true`（运行期）或 `artifact_write_failed=true`（写盘），
  带 `robot_id`/`stage`/`error_type`；R1D overlay 的运行异常路径仍走
  `parser.error`（`exit 2`）。
- 失败时尽力在 `--output` 目录写旁路 `<output>/execution_failure.json`：它是
  attempt 记录（schema `r1d_episode_attempt_v1`，extra 标
  `record_kind="cli_execution_failure"`、`artifact_schema="v12_execution_failure_v1"`、
  `artifact_committed=false`），不属于 v2 受控产物集合、不进 `v12_episode/` 事务，
  记录 outcome/failure_reason/stage/robot_id/error_type/error_message/traceback；
  该文件写不出来只记日志，不改变原始失败语义。
- 参数/配置解析错误仍走 `parser.error`（argparse `exit 2`），不写成功产物、也不
  改写既有参数校验与 R1D 既有入口的退出码边界。
- 失败路径**不得**补写伪成功 completion/NPZ：产物写盘与运行异常分别显式失败，
  不吞异常、不静默假装成功。
- 测试：`tests/test_cli_failure_lifecycle.py`（CLI 退出码/失败记录、worker
  timeout/interrupted completion、调度器 strict 退出与摘要）、
  `tests/test_episode_failure_lifecycle.py`（runner 软 deadline/attempt 记录）。

## 核心算法脚本

| 脚本 | 用途 | 关键特性 |
|------|------|---------|
| `rm65_mpc_v12.py` | ★ 最新版本（V12） | EpisodeRunner 管线架构 + MPCController 策略化 + 可组合组件；力矩模式命中率（200 seeds）：7 m/s 85.4%（[2026-09-10 exp13 重跑报告](../docs/experiments/reports/2026-09-10_exp13_v12_arch_rerun.md)）、9 m/s 94.4%（[2026-09-10 exp15 重跑报告](../docs/experiments/reports/2026-09-10_exp15_v12_speed_sweep_rerun.md)） |
| `rm65_mpc_v11.py` | V11 薄壳（29 行） | 委托到 V12 main()，行为一致 |
| `rm65_mpc_ilqr_5_5.py` | Tube/iLQR 基线 | 工具脚本依赖基类 |
| `sim/rm65_mpc_ilqt.py` | 简化 MPC+iLQR | 无 Tube，基础两阶段 iLQR |
| `sim/train_ilqt.py` | 离线 iLQR 优化演示（随机来球，无持久产物） | 默认两阶段优化（位置预热 + 位置/速度精调，`--single-phase` 跳过预热）+ `plot_results` 绘图 + 可选 `--viewer`；CLI 仅 `--viewer`/`--seed`/`--single-phase`，不保存轨迹文件。需要持久产物请走 V12 主流程（`v12_episode_v2` JSON/NPZ，见 [docs/r1d_v12_usage.md §7](../docs/r1d_v12_usage.md#7-产物与回放) 与 [src/sim/artifacts/README.md](../src/sim/artifacts/README.md#v2-产物快照与回放)） |
| `tools/rm65_joint_viewer.py` | 关节调节查看器 | position 执行器，拖动滑条控制关节角 |

> V6-V10 + tube 变体 + 旧实验脚本已归档至 `archive/`（详见 `archive/README.md`）。

## 根目录（8 个）

| 文件 | 用途 |
|------|------|
| `rm65_mpc_v12.py` | ★ V12：EpisodeRunner 管线架构 + MPCController 策略化（力矩模式 7 m/s 命中率 85.4%，200 seeds，[2026-09-10 exp13 重跑报告](../docs/experiments/reports/2026-09-10_exp13_v12_arch_rerun.md)）；R1D 单臂仿真入口（`--robot-config`/`--runtime-config`/`--task-config`，见下方 R1D 小节） |
| `rm65_mpc_v11.py` | V11 薄壳（29 行，委托到 V12 main） |
| `rm65_mpc_ilqr_5_5.py` | Tube/iLQR 基线（工具脚本依赖） |
| `rm65_evaluate.py` | 评估脚本（用法见 [docs/rm65_evaluate_usage.md](../docs/rm65_evaluate_usage.md)） |
| `run_20hits_video.py` | 连续 20 次击打视频生成 |
| `run_real_robot.py` | 真机入口（--robot-config 可选机器人描述，默认 configs/robots/rm65.yaml；描述加载/校验失败以日志+退出码 2 呈现）。真机边界与 RealRunner 生命周期见 [src/real/README.md](../src/real/README.md)，逐 API 测试见 [tools/test_real_robot/README.md](tools/test_real_robot/README.md) |
| `replay_trajectory.py` | 真机轨迹重演 CLI（含 `--speed` 安全检查；**默认连接真机**：未加 `--mock` 时构造 `RobotInterface` 并 connect，会向真机下发关节命令；离线验证/流程演练必须加 `--mock` 使用 FakeRobot）。真机执行需**现场授权**并满足对应机体既有前置：R1D 阶段 4 须 G3 只读通过、G4 冻结（仅 R1D 作用域，不适用于 RM65）；本 CLI 当前真机后端为 RM65 `RobotInterface`，按 RM65 既有安全流程执行（见 [src/real/README.md §安全红线](../src/real/README.md#安全红线先读)）。`--speed` 默认 0.1、>1.0 拒绝（仅支持减速）。字段语义与三层速度防御见 [src/real/README.md §轨迹重演](../src/real/README.md#轨迹重演字段语义与真机重演) |
| `trajectory_studio.py` | 轨迹交互式查看/编辑工具（CLI/TUI，可用 print 输出界面；用途与参数见脚本 docstring） |

## R1D 单臂控制 + 双侧渲染入口（共享 V12 管线；旧三件套入口已退休）

> 2026-11-19 起 R1D 仿真统一走 R1D×V12 共享管线（见下一节）。S6 起旧固定任务
> 入口（`--sim-task-config` / `r1d_fixed_ball_compat` 模式 / 旧
> `run_r1d_episode` 分派）已退休，该 flag 现被 argparse 正常拒绝（退出码 2，不做
> 自动翻译）。旧 `r1d_sim_episode_v1` 兼容投影仍由共享产物 writer 写出
> （`r1d_episode.json`/`r1d_episode.npz`，帧语义不变）；历史基线配置
> `configs/r1d_sim_{left,right}.yaml` 继续作为配置契约/历史读取保留。

`scripts/rm65_mpc_v12.py` 同时是 R1-A7-D 单臂闭环仿真入口，R1D 分支走共享 V12
管线。R1D 路径接受 `--robot-config`/`--runtime-config`/`--task-config`/`--output`/
`--seed`/`--no-plot`/`--viewer`/`--log-level`/`--racket-config`/`--task-overrides`
（`--seed`/`--no-plot`/`--viewer`/`--output`/`--log-level` 为共享基础参数；
`--robot-config`/`--runtime-config`/`--task-config` 为 R1D 配置项），其余 RM65 旧
参数（`--fix-joint5`/`--dump-trajectory`/`--limits-config`/`--ablation` 等）被拒绝
（退出码 2）；`--serve-box`/`--ball-speed`/`--no-bounce`/`--position-mode`/
`--async-replan` 自 T4/T5 起为 R1D 共享能力。

```bash
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml \
  --output results/r1d_episode_right --seed 42 --viewer
# 显式原生任务文件（五顶层 schema；固定来球三字段）示例：
#   --task-config configs/r1d_v12_fixed_right.yaml
```

> 批处理/无头环境把 `--viewer` 换成 `--no-plot`（R1D 下仅表示不回放；`--viewer` 会阻塞到窗口关闭）。

- 注册表已登记（如 `configs/robots/r1d_right.yaml`）时 runtime/task/球拍路径自动解析；显式给出时侧别（left/right）必须一致，否则退出码 2；未注册 profile 必须显式 `--runtime-config` + `--task-config`。
- 模型为“单侧主动臂 + 对侧静态渲染臂”：右臂模板中左臂无关节/无执行器，只作为视觉挂件；`nq/nv/nu=7` 不变。两侧模板都带 RM65 checker 球场/白线与落地支撑柱。
- 产物：`--output` 目录由同一工件事务一次发布——v2 规范产物 `v12_episode.json`/`v12_episode.npz`（`X`(N+1,14)/`U`(N,7)/`ball_pos`/`ball_vel`(N+1,3)/`time`，含 `artifact_commit.json` 清单）+ 旧 `r1d_sim_episode_v1` 兼容投影 `r1d_episode.json`/`r1d_episode.npz`（`X`/`U`/`ball_pos`/`ball_vel`/`t`，帧语义不变；兼容投影是同一执行事实的冻结视图，不是第二套积分）。
- 可视化：加 `--viewer` 会在产物写完后用 MuJoCo 被动查看器循环回放（0.2× 慢放；窗口关闭后进程退出）。无图形环境时只记警告，不影响产物。
- 固定可达案例（阶段 3 验收；冻结数值只在 **Linux x86_64 / Python FD 本机**成立，Windows/default 未复验 = pending-native，不得跨平台代填；路径相对 scenario 文件解析）：
  - 右臂：`configs/scenarios/r1d_stage3_reachable.yaml`（右臂三路径、`seed 42`、`expected_hit_type: active`）。2026-11-25（B2/WP4 S5）起该案例恢复 **active 物理命中硬验收**：`tests/test_r1d_closed_loop.py::test_right_fixed_case_safety_and_deterministic` 断言 contact step 209、time 1.045 s、拍面 1.1019603124783244 m/s、`total_steps=safe_steps=222`、`mpc_done=true`、`failure_reason=null`、已执行 TCP 速度不越 runtime 硬限 1.8 m/s、同 seed 三次逐位一致。**已知冻结差异（2026-12-09 迁移复验，保留原断言）**：V12 原生入口同条件实测首个物理接触为 210（总步 222、active、安全/收尾断言成立）；209 及下游冻结值不改写，该 node 会在 209 断言处失败，详见 [使用指南 §5.1](../docs/r1d_v12_usage.md#51-阶段-3-右臂固定案例原生-v12-入口)。2026-11-24 的 `expected_hit_type: miss`（远段 JT 抢跑→规划侧安全停止、未触球）是当时的安全停止回归口径，保留为历史沿革，**不再代表当前期望**；`tests/test_r1d_v12_acceptance.py` 的 V12 两模式仍独立成立。
  - 左臂（2026-12-02 已退出击球兼容验收）：原 `configs/scenarios/r1d_stage3_left_reachable.yaml` 与对应固定案例测试已删除，恢复基点为 `72cdbda`；左侧基础配置/模型/渲染仍可运行，但不承诺左侧击球结果。V12 共享管线（下一节）仍是**右臂主动、左臂渲染**。
- 离线仿真口径：旧 r1d_runner 单臂入口历史记录为首 plan 约 6–14 s、整回合 8–14 s（Python 有限差分后端，2026-11-25 本机 S5 右固定案例首 plan ≈9.3 s、wall 10.7–12.7 s，历史参考）；V12 原生固定案例 2026-12-09 本机复验首 plan ≈11.9–12.2 s、整回合 wall ≈65–77 s（含 222 步主段与安全准入）。均为离线量级，**不得称实时**。
- 左侧命令仍可运行（`--robot-config ... r1d_left.yaml` 等三份 left 配置），仅用于基础配置/渲染/通用数学验证；左臂击球兼容验收已于 2026-12-02 退出，论文/V12 验收口径以右臂为主（V12 共享管线左臂只渲染）。

## R1D × V12 Parity（阶段 4，2026-11-19）

同一 `scripts/rm65_mpc_v12.py` 在 `--robot-config configs/robots/r1d_right.yaml` 时走
`src/sim/configuration` → `v12_robot_adapter.py` → `src/sim/episode` → `src/sim/artifacts`
共享管线；无需再传旧三件套（注册表自动指向 `r1d_v12_runtime_right.yaml`/`r1d_v12.yaml`/
`blade100_v9_reference.yaml`）。`--serve-box/--ball-speed/--position-mode/--seed/--no-plot/
--async-replan/--racket-config/--task-overrides` 均可用于 R1D；显式 runtime 仍可经
`--runtime-config` 给出，任务覆盖用 `--task-config`（旧 `--sim-task-config` 三件套入口
已于 S6 退休，被 argparse 拒绝）。

```bash
# 固定案例（两模式真实 active）完整命令：见 docs/r1d_v12_usage.md §4
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml --seed 42 --no-plot \
  --serve-box --ball-speed 7 --output results/r1d_active_position --position-mode \
  --task-overrides mpc.total_horizon=270 --task-overrides mpc.fixed_horizon=260 \
  --task-overrides mpc.racket_speed=1.5 --task-overrides mpc.target_speed=1.5 \
  --task-overrides mpc.normal_weight=0

# R1D 论文 smoke（19 组+3 额外依赖，默认每 cell 2 seeds 100/101）
python scripts/exp/run_r1d_paper_smoke.py \
  --manifest configs/experiments/r1d_paper_smoke.yaml \
  --output experiment_data/r1d_v12_parity/paper_smoke
```

- 产物：`v12_episode.json`（schema `v12_episode_v2`，含 ContactEvent/身份/哈希）+ `v12_episode.npz`
  + `snapshot/`；R1D 另写旧 `r1d_episode.json/.npz` 兼容投影。
- 统计/绘图：`scripts/extract/extract_r1d_smoke_stats.py`、`scripts/plot/plot_r1d_smoke_stats.py`、
  `scripts/plot/paper_figs.py --data-root/--out/--fig table3`、`scripts/tools/render_swing_hero.py`。
- 验收测试：`tests/test_r1d_v12_acceptance.py`；完整使用/限制/证据见 `docs/r1d_v12_usage.md`。

## sim/ — 独立仿真（5 个）

| 文件 | 用途 |
|------|------|
| `rm65_mpc_ilqt.py` | 简化 MPC+iLQR（无 Tube） |
| `rm65_mpc_ilqr_5_7_python.py` | 纯 Python iLQR benchmark |
| `rm65_mpc_fast.py` | 快速模式 |
| `train_mpc.py` | MPC Rolling Planner 训练 |
| `train_ilqt.py` | 两阶段 iLQR 优化 + 可视化（`--single-phase` 可跳过位置预热，不保存轨迹） |

> 已归档至 `archive/sim/`：`rm65_constrained_fast.py`、`rm65_joint_limit.py`、
> `rm65_mpc_fast_workspace.py`（HittingCost 子类，随组合化重构归档）、
> `rm65_batch_viz.py`、`rm65_realtime_batch.py`、`rm65_realtime_play.py`（旧批量/实时脚本）。

## exp/ — 活跃实验基础设施

- `run_rm65_joint_bandwidth.py`：RM65 单关节带宽批量实验正式入口（J2b）。一份 `mode="batch"` 的
  `RunContext`、运行目录/清单、`results.csv` 与汇总图；默认参数见
  `configs/experiments/rm65_joint_bandwidth.yaml`，优先级“内置默认 < YAML < 显式 CLI”，只接受 sim/fake，
  输出到 `results/rm65_joint_bandwidth`，不写历史 `experiment_data/`。
- `run_exp17_joint_bandwidth.py`：旧带宽批处理入口的兼容 facade；既有常量/`CutoffEstimate`/帮助函数为
  同对象重导出，`main()` 委托新实现（保留 monkeypatch 接缝），`--experiment-config` 与正式入口同样
  生效（旧默认参数集只作默认层），历史结果语义见
  [实验记录](../docs/experiments/design/exp17_joint_bandwidth.md)。

活跃实验脚本（引用 V11/V12 或独立的批量运行器/提取器）。
完整清单见 `scripts/exp/` 目录。

### R1D T7 调参（证据完整性 E2d；入口见 `scripts/exp/README.md` §R1D T7 调参）

| 文件 | 职责 |
|------|------|
| `r1d_tuning_schema.py` | v2 任务身份/科学载荷摘要、候选/case/task/attempt schema |
| `r1d_tuning_candidates.py` | 候选生成纯入口（`generate_candidates`），供物化/门禁复用，不写文件 |
| `r1d_tuning_cases.py` | case/task 与阶段物化（同 content_sha256 幂等、不同拒绝覆盖）、上游 decision 消费；候选由 `r1d_tuning_candidates.py` 生成 |
| `tuning_evidence/` | 证据深模块：`evidence.json`/`evidence.npz`、`input_validation.json`、不可变 `attempt_resolution.json`、规范行 `verify_attempt_evidence` |
| `r1d_tuning_evidence.py` | 证据模块兼容 facade（实现已拆到 `tuning_evidence/`） |
| `r1d_tuning_gates.py` | 阶段启动门禁 `validate_phase_start`、P0 `freeze.json` 校验（路径来自 `campaign.paths["reports"]`）、phase decision v2 |
| `_run_r1d_tuning_episode.py` | 单 attempt worker：执行前真实校验→原子写 input_validation→评价回合→同步序列化证据→attempt 内 v2 产物→completion |
| `run_r1d_tuning.py` | 有界多 worker 调度：gates 消费、resolution/verify 行、CSV 23 列、不可变 run 记录、resume；任务清单缺失时显式报错（不自动生成、不启动） |
| `tuning_replay.py` | 只读离线回放 `--attempt-dir <...>/attempt-XXXX`：从 v2 保存配置/快照/闭包重建 bundle，不重跑回合、不写 attempt；旧 attempt 无 v2 产物显式拒绝 |
| `episode_process.py` | 子进程树清理、超时、`process.json`、统一 `resolve_attempt_outcome`/`scan_existing_attempt` |

- 成功判定只认“完整证据 + 有效 input_validation + 有效 resolution”；CSV/仅 completion
  不得把 timeout/错误输入/completion-without-validation 升级为成功。
- 旧 `results.csv`（16 列）与 v1 任务（`r1d_tuning_task_v1`）不静默兼容：调度器拒绝
  旧表头并要求新 campaign root 或重新物化。
- E1 评价证据契约（`V12EpisodeResult.evaluation_evidence`）见
  [src/sim/episode/README.md §E2d](../src/sim/episode/README.md#e2d-单次捕获同对象评分结果携带证据executionpy--typespy--resultspy)。
- B4/S11 退出码与失败语义：调度器按 `R1D_SOFT_DEADLINE_S = max(1.0, 0.9 × timeout)`
  注入 worker 软 deadline（协作式，不中断 native solver），timeout/interrupted
  attempt 只写非成功 completion；`--fail-on-zero-success` 为 opt-in（默认退出码
  不变），结束输出单行 `r1d_tuning_summary_v1` 摘要并写入 manifest `summary` 键。
  详见 `scripts/exp/README.md` §B4 失败生命周期与 worker/调度器退出码。

### R1D timing 对照 pilot（B1，右臂仿真只读；入口见 `scripts/exp/README.md` §R1D timing 对照 pilot）

| 文件 | 职责 |
|------|------|
| `run_r1d_timing_comparison.py` | 薄协调器：展开 8 case/4 pair、冻结 v5 科学身份，提供 `--plan-only`/`--run`，只保留停批/resume/退出码策略，证据判定委托 `r1d_timing_evidence.py` |
| `_run_r1d_timing_episode.py` | 单回合 worker：工具/科学/输入/协议身份与预算校验后运行 `run_v12_episode`，写 v2 产物与 `completion.json`；软超时保留 payload/轨迹/partial |
| `r1d_timing_contract.py` | 三脚本共享的纯函数身份/校验模块（`TOOL_VERSION=r1d_timing_comparison_v5`；condition/case/expansion/completion schema `*_v2`；工具身份闭包 7 文件） |
| `r1d_timing_evidence.py` | 统一证据判定模块（唯一事实来源；协调器与提取器共用） |
| `../scripts/extract/extract_r1d_timing_comparison.py` | 提取 `attempts.csv`（136 列）/`cases.csv`（20 列）/`pairs.csv`（36 列）/`completeness.json`；主分析固定 `attempt-0`，旧 v1 数据只读重提、不改写原产物 |

- 设计/命令/退出码/完成合同/提取合同/验证以 `docs/experiments/design/r1d_timing_comparison.md` 为唯一事实来源；
  数据根 `results/r1d_timing_comparison_v1/`（git-ignored），只覆盖 pilot 8 case，不改 R1D 权重/周期/
  求解预算/物理/安全阈值，不接真机、不上电、不发 DDS。
- 旧 pilot 8 个 run 为 f6dd4da 之前旧 v1 工具数据（0/8 `safe_complete_success`、身份
  `legacy_unprovable`）；当前工具未完成新的真实科学验证、未验收。

## tools/ — 独立工具（阶段 2 新增 3 个，阶段 4 新增 2 个；`test_unitree_robot/` 为 R1D 分级验收分项目录）

| 文件 | 用途 |
|------|------|
| `joint_tracking_test.py` | RM65 六关节波形/扫频工具（sim/fake/real）：生成与预检使用同一规范化 `WaveformConfig`，任何归位/运动前先完成整组参数解析与 `JointSafetyGuard` 预检；每次顶层运行在 `--output-dir` 下按 `run_id` 独立创建运行目录并保存有效配置/清单/指标（J2b），`--save-npz/--save-csv/--save-png` 独立生效，`--no-plot` 只关弹窗、`--no-metrics` 只关终端；real 尚未真机验收，不作为 R1D 七关节诊断入口 |
| `inspect_robot_model.py` | R1D 模型预览与可追溯参数导出（`--robot-config` r1d_left/right.yaml + `--runtime-config` 必传，输出 JSON 报告 + front/side/oblique 三视图，`--render` 可选；异常配置退出 2） |
| `build_r1d_model.py` | R1D 官方整机 URDF → 双侧裸臂/环境/资产片段导出（字节确定，勿手改产物） |
| `build_d2_model.py` | D2 历史资产构建（型号更正后保留，不作 R1-A7-D 验收） |
| `test_unitree_r1d.py` | R1D 只读/低速诊断工具（阶段 4；四基础强制参数 `--robot-config`/`--hardware-config`/`--output-dir`/`--acquire-timeout-s`，`--mode read_only/tracking` 缺省 read_only；tracking 另强制 `--tracking-error-limit-rad` 与 `--stop-latency-limit-s` 验收阈值，且需 G4 冻结的 motion 档配置否则如实失败退出非 0；产物 JSON verdict + provenance 可追踪指标。**实机诊断入口：G3 通过前不得连接硬件，见 `docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md`；分级验收分项流程见 [docs/unitree_real_acceptance.md](../docs/unitree_real_acceptance.md)（待现场执行）；真机边界与 R1-A7-D 阶段 4 契约见 [src/real/README.md](../src/real/README.md)**） |
| `bench_r1d_transport_publish.py` | R1D 传输层发布路径基准（离线 fake SDK，不加载 unitree_sdk2py/cyclonedds）：对照冻结基线 `9a5b3f7` 旧无锁 publish/close 与当前 `SdkR1DTransport`，测发布 p50/p99、组包+CRC、RLock 开销与 close 在途 Write 等待；强制自检 `write_in_flight_at_close` 基线与当前实现分别为 True/False，失败非零退出。`--pairs/--rounds/--build-iterations/--lock-iterations/--close-block-ms/--json`，非性能门禁、不外推实机 DDS 时序） |

### test_unitree_robot/ — R1D 分级验收分项目录（已实现，离线/fake 验证）

`scripts/tools/test_unitree_robot/` 承载 Unitree R1-A7-D 分级验收的分项脚本：
`01_sdk_offline.py`、`02_read_only.py`、`03_control_hold.py`、`04_point_to_point.py`、
`05_stop_exit.py`、`06_single_joint.py`、`07_multi_joint.py` 与共享 `_common.py`，另有
`summarize_attempts.py` 只读汇总。每项独立运行、独立 attempt 目录（已存在拒绝覆盖）；
运动项需 `--enable-motion` + 摘要 + 操作员确认（非 TTY 需 `--yes`），确认/参数失败在
连接前退出 2；`06` 单关节由模板唯一非零增量决定、`07` 用 `--mode sequential|simultaneous`，
逐关节判阈、失败即停不重试；不提供跳过前置的一键全跑入口。退出码 `0`=pass/`1`=fail 或
aborted（`01` 的 `unverifiable` 为 1）/`2`=用法错误。现场执行说明与判据见
[docs/unitree_real_acceptance.md](../docs/unitree_real_acceptance.md)（**待现场执行**），
工具细节见 [tools/test_unitree_robot/README.md](tools/test_unitree_robot/README.md)。
**未接真实 SDK/硬件，G3/G4/G5 未启动**；旧只读/低速诊断入口 `test_unitree_r1d.py` 继续
保留，产物 `r1d_diagnostic_v1` 语义不变。

阶段 5（5A/5B，独立于 `01`→`07` 分级验收门禁，同受 G3/G4 约束）：`08_convert_v12_trajectory.py`
把受控 V12 `position` 产物转换为自证重演 bundle（退出码 `0`/`2`，零硬件配置依赖、
零 SDK 导入、不连接设备，只写 bundle 输出目录）；`09_trajectory_replay.py` 加载 bundle
做连接前全轨迹限位/步长预检，经操作员确认后在真实硬件上限速重演（`0`=pass 或
`--dry-run` 预检通过、`1`=fail/aborted、`2`=连接前任何失败；`--dry-run` 零连接、
零 attempt 目录、不导入真实 SDK）。**仅离线/fake 测试，未实机验证，待现场执行**；
阶段 3 NPZ 不得绕过 5A 转换直送真机；契约见 [src/real/r1d/README.md](../src/real/r1d/README.md)
与 [src/sim/artifacts/README.md](../src/sim/artifacts/README.md)。

其余 17 个既有工具（查看器·扫描·诊断·可视化·轨迹残影渲染）完整清单见 `scripts/tools/` 目录。

`joint_tracking_test.py` 入口规则：real 后端必须显式 `--i-understand-real-risk`；无关波形组合
（如 `SINE` + `--end-freq`）、空 `--sweep-freqs`、非法参数或超出 guard 上限的配置，都会在任何归位
或发送关节命令之前被拒绝（非零退出、无 traceback）；real 路径当前仅 mock 验收，尚未真机验收。

## archive/ — 已归档（59 个）

V6-V10 + tube 变体 + 旧实验脚本 + 旧 sim 脚本（HittingCost 子类 + 旧批量/实时），
保留供 `git log --follow` 历史追溯。详见 `archive/README.md`。
