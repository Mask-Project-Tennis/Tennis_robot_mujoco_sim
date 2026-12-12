# 网球机器人 — MPC + iLQR + Tube 击打仿真与真机平台

[English](README.md) | **简体中文**

面向 **RM-65B 双臂机器人**与 **Unitree R1-A7-D 单臂（7 自由度）机器人**的共享
网球击打平台。使用 **MPC（模型预测控制）** 作为外层闭环框架，**iLQR（迭代线性
二次调节器）** 作为内层轨迹优化求解器，**空间走廊式终端代价（代码中称 Tube）**
实现时空鲁棒性，**多层安全滤波**保障关节/TCP 约束。

当前重点推进 **R1D 右臂真机击球路径及其安全规划**；RM-65B 支持保留，论文统计
仍只使用 RM-65B。离线仿真、软件层验证与实机验收分别报告——未实机验证的能力
不得表述为“已验收/已具备”。

支持两种控制模式：
- **力矩模式（默认）**：MPC 输出关节力矩，MuJoCo 直接驱动
- **位置模式（`--position-mode`）**：MPC 输出关节角度，MuJoCo PD 执行器模拟真机控制器，iLQR 直接规划 q_desired 轨迹

真机部署按机体分别维护：RM-65B 路径使用 Realman SDK 位置控制（IP 通信
`rm_movej_follow`），三层安全架构（控制器固件 + 软件监控 + 紧急停止）；R1D 路径
使用 `unitree_sdk2py`，处于分级验收链路，当前**软件层完成、仅经离线/fake 验证**：
G3 实机只读 / G4 运动前冻结 / G5 实机验收均**未启动**（见
[`docs/unitree_real_acceptance.md`](docs/unitree_real_acceptance.md)），阶段 3 的
`simulation_only=true` NPZ 未经阶段 5 转换校验不得直送真机。

---

## 环境安装

**一键安装：** `bash install.sh` —— 自动创建 conda 环境、安装依赖、编译可选 C++
扩展，并跑一个单集冒烟测试（预期 `hit_type=active`）。幂等可重复运行；手动步骤如下。

```bash
# 创建 conda 环境
conda create -n mujoco_tennis python=3.11
conda activate mujoco_tennis
pip install -r requirements.txt

# 编译 C++ 加速模块（iLQR 线性化 + 前向/后向传递，1.50× 加速）
python setup.py build_ext --inplace

# Linux 环境需要设置 MuJoCo 库路径
export LD_LIBRARY_PATH="$(python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))'):$LD_LIBRARY_PATH"
```

依赖：`mujoco>=3.0`, `numpy>=1.24`, `scipy>=1.10`, `matplotlib>=3.7`, `pyyaml>=6.0`

---

## 快速开始

### 仿真

```bash
# ★ V12 最新版 — EpisodeRunner 管线架构（力矩模式，默认）
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --viewer

# V12 位置模式（模拟真机角度控制）
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --position-mode --viewer

# 指定随机种子
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 42 --viewer

# 离线仿真（无渲染，更快）
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 9 --no-plot

# 关节调节查看器（拖动滑条控制关节）
python scripts/tools/rm65_joint_viewer.py
```

### Unitree R1-A7-D（当前真机重点）

论文与论文统计仍只使用 **RM-65B**；R1-A7-D 是当前真机重点：单侧 7 自由度主动臂
+ 对侧无关节静态渲染臂、RM65 风格球场/落地支撑、右臂固定案例验收。它不改变
论文中的任何结果。

```bash
# 右臂固定可达案例（V12 原生配置），双侧查看器
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml \
  --runtime-config configs/robots/r1d_sim_runtime_right.yaml \
  --task-config configs/r1d_v12_fixed_right.yaml \
  --output results/r1d_fixed_right --seed 42 --no-plot
```

预期：真实 `physical_hit_type=active`（冻结案例保留原 `hit.step=209`；
2026-12-09 迁移复验实测首个命中为 210，已知冻结差异见
`docs/r1d_v12_usage.md` §5.1）。`--viewer` 会打开标题为
`MuJoCo : r1d_right_tennis_scene` 的窗口；关闭窗口即退出。对侧左臂无关节/
执行器，因此 `nq/nv/nu` 仍为 7，规划契约不变。旧 `--sim-task-config` 入口已
退休（解析器按未知参数拒绝，退出码 2，不做自动翻译）。

R1D 验收工具位于
[`scripts/tools/test_unitree_robot/`](scripts/tools/test_unitree_robot/README.md)
（分项 `01`–`07`，按 G3/G4 门逐项放行）。阶段 5 新增离线 V12 `position` 轨迹转换
（`08_convert_v12_trajectory.py`）与先预检后限速重演
（`09_trajectory_replay.py`）；两者软件层完成、仅经离线/fake 验证，`--dry-run`
路径不连接任何硬件。

### 真机部署

```bash
# 1. 修改真机配置（IP 地址、安全参数、PD 增益）
vim configs/real_robot.yaml

# 2. 逐个验证真机接口（先只读，后运动）
python scripts/tools/test_real_robot/01_connect_disconnect.py    # 连接测试
python scripts/tools/test_real_robot/02_read_joints.py           # 读关节角度
python scripts/tools/test_real_robot/04_send_zero_pose.py        # 回零位
# ...完整清单见 scripts/tools/test_real_robot/README.md
```

### 测试

```bash
# 运行全部测试
pytest tests/

# 仓库治理传感器（静态检查，不推进物理仿真）
pytest tests/test_repo_governance_sensors.py -q

# 代码检查——规则固定在 pyproject.toml（T201 禁 print、TID252 绝对导入）
ruff check src/ tests/ scripts/
```

---

## 复现 RM-65B 仿真研究

论文的全部统计与图表由三个脚本从已跟踪的逐 episode 结果重建，无需重跑仿真
（下面的单 episode 运行为可选自检）。

### 1. 环境

见 [环境安装](#环境安装)。C++ 加速模块可选（有 NumPy 回退），论文数字使用了它。

### 2. 自检：运行一个 episode

```bash
MUJOCO_GL=egl python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 1 --no-plot
```

预期：末行 `__RESULT__` 中 `hit_type=active`（单机约 1.4 s；误差数值跨平台可能略有差异）。

### 3. 复现全部统计

```bash
python scripts/extract/paired_stats.py   # 逐 episode 配对分析 -> 统计 JSON
python scripts/extract/aux_stats.py      # 敏感性 sweep + TCP 超限诊断
```

`paired_stats.py` 写出 `experiment_data/paper_stats_active.json`（论文使用的统计
JSON，跟踪入库的基准副本）。`aux_stats.py` 写出 `experiment_data/aux_stats.json`，
复现敏感性 sweep（93.9–94.9%；corridor-only 84.8%）与 TCP 超限诊断（19.2% 的
episode 峰值超过 1.0 m/s，mean 1.09，p90 1.01）。

### 4. 复现图表

```bash
python scripts/plot/paper_figs.py --fig 1hero 3alt 4 5 6 7 8 table --out repro_outputs
```

写出 `repro_outputs/*.pdf`（Fig. 1、Fig. 3–8）与
`repro_outputs/table_data/table1_comparison.tex` + `table2_ablation.tex`（Table I–II），
与投稿版本一致。

### 5. 预期输出

| 量 | 预期值 |
|---|---|
| `paper_stats_active.json` sha256 | `4cddd8aa87cab34b724b273ff26a9960d59af757394869faedcb1b80b8f0cd4c` |
| Table I，nominal 7 m/s，full | 83.8 % |
| Table I，nominal 9 m/s，full | 95.9 % |
| E1 速度扫描，7 m/s | 84.3 % |
| E2 TCP 1.0 m/s 限速，7 m/s | 35.9 %（无约束 84.4 %） |
| 敏感性 sweep（9 m/s） | 93.9–94.9 %（corridor-only 84.8 %） |
| TCP 超限比例 | 19.2 % 的 episode（mean 1.09，p90 1.01 m/s） |

### 6. 数据对照表

| 实验 | 目录 | 产出 |
|---|---|---|
| E1 能力扫描 | `experiment_data/exp15_speed_v2` | Fig. 5、正文 |
| E2 限速代价 | `experiment_data/exp16_limits_v2` | Fig. 5、TCP 诊断 |
| E3 nominal 四档 | `experiment_data/exp17d_mechanism` | Fig. 6(a)、Table I |
| E4 扰动网格 | `experiment_data/exp17b_perturb`、`exp17f_mechanism_perturb` | Fig. 6(b,c)、Table I |
| E4b 7 m/s 网格 | `experiment_data/exp17e_perturb7` | Fig. 6(b,c)、Table I |
| E5 感知扫描 | `experiment_data/exp17a_noise`、`exp17c_obsfreq` | 仅 artifact |
| E7 高功率角点 | `experiment_data/exp17g_spatial_power`、`exp17h_extreme` | Fig. 6(d)、Table I |
| E8 限速×机制 | `experiment_data/exp17i_limits_ablation` | Table II、正文 |
| E6 实时预算 | `experiment_data/exp18_fig_assets/timing.json` | Fig. 8 |
| 轨迹资产 | `experiment_data/exp18_fig_assets/raw/*.npz` | Fig. 1、3、4、7 |
| 敏感性 sweep | `experiment_data/exp18_sensitivity` | 正文（Section VI） |
| TCP 豁免 | `experiment_data/exp18_tcp_exempt` | 正文（Section VI） |
| hard-min 基线 | `experiment_data/exp19_hardmin` | 正文（§VI-C） |
| TCP 限速下 hard-min | `experiment_data/exp21_hardmin_tcp10` | 正文（§VI-D） |
| 共享输入交叉验证 | `experiment_data/exp22_shared_spatial` | 正文（§VI-C）；`check_shared_input.py` |
| 协议 pilot | `experiment_data/exp20_shared_pilot`、`exp20b_shared_fb`、`exp20c_shared_targets` | 设计记录 |

---

## 双模式执行器

项目支持力矩和位置两种控制模式，仿真和真机共用同一套 MPC+iLQR 框架。

### 力矩模式（默认）

MPC 输出关节力矩 `u = tau(6)`，MuJoCo `motor` 执行器直接输出力矩到关节。

```bash
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7
```

### 位置模式（`--position-mode`）

MPC 输出期望关节角度 `u = q_desired(6)`，MuJoCo `general` 执行器内部 PD 闭环：
```
tau = Kp * (q_desired - q) - Kd * qdot
```
iLQR 在 PD 执行器动态下规划最优 q_desired 轨迹，前馈补偿重力+科氏力。

```bash
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --position-mode
```

**真机使用位置模式** — Realman SDK `rm_movej_follow` 接受角度指令，PlanningEnv 用 MuJoCo PD 执行器模拟真机控制器。

### 关键差异

| 特性 | 力矩模式 | 位置模式 |
|------|---------|---------|
| 控制量 u | tau(6) 力矩 | q_desired(6) 期望角度 |
| B 矩阵 | `dt * M⁻¹` | `dt * M⁻¹ * diag(Kp)` |
| 安全滤波 β 缩放 | `beta * u` 力矩缩放 | `q + beta*(u - q)` 位置插值 |
| 紧急制动 | `u = -20·qdot` 阻尼力矩 | 保持当前角度 |
| 随挥 | `J^T * F` PD 控制器 | `solve_ik()` 逆运动学 |
| 真机部署 | ❌ SDK 无力矩 API | ✅ `rm_movej_follow` |

---

## 真机部署架构

```
                    真机控制管线
┌─────────────────────────────────────────────────┐
│  每个控制 tick:                                   │
│                                                  │
│  RobotInterface.get_arm_state()  ← 真机关节角度   │
│  BallPerceiver.get_latest_filtered() ← 动捕+KF   │
│           ↓                                      │
│  PlanningEnv (MuJoCo 纯计算)                     │
│    • set_arm_state(x_real)  ← 把真机状态搬进仿真  │
│    • iLQR 在仿真中规划最优轨迹                    │
│    • step_from_state(x, u)  ← 试不同的控制        │
│           ↓                                      │
│  RobotInterface.send_joint_command(q_desired)    │
│    → rm_movej_follow → 真机执行                   │
└─────────────────────────────────────────────────┘
```

| 模块 | 文件 | 职责 |
|------|------|------|
| **PlanningEnv** | `src/ilqt/planning_env.py` | MuJoCo 纯计算（FK/Jacobian/前向仿真），不接触真机 |
| **RM-65B 真机层** | `src/real/rm65/` | Realman SDK 封装、执行器/runner 工厂、安全监控、轨迹记录/回放 |
| **R1D 真机层** | `src/real/r1d/` | `unitree_sdk2py` 传输、状态缓冲/映射、命令策略、SDK 探测、阶段 5 bundle/重演 |
| **感知** | `src/perception/` | 显式物理时刻球估计（`BallObservationGate` + `BallEstimator`，`observed_at` / `state_at`） |
| **配置** | `configs/real_robot.yaml`、`configs/robots/r1d_*.yaml` | RM65 真机分节配置；R1D 硬件/重演模板的未知值保持 `null`，G4 冻结前不代填 |

`src/real/` 顶层的旧模块（如 `robot_interface.py`）保留为同一对象的兼容 facade；
机体职责以对应子包为准（见 [`src/real/README.md`](src/real/README.md)）。

### 三层安全架构（RM-65B 路径）

下方三层（`rm_set_*` 固件配置 / `SafetyMonitor` / `rm_set_arm_stop`）仅覆盖 RM-65B
真机路径，不覆盖 Unitree R1D 路径。

```
Layer 1: 控制器固件（连接时自动配置）
  rm_set_collision_state / rm_set_self_collision_enable / rm_set_controller_torque_limit

Layer 2: SafetyMonitor（每 tick 软件检查）
  关节位置/速度/TCP 速度超限 → slow_stop()

Layer 3: 紧急停止（兜底）
  rm_set_arm_stop()（不可恢复）/ 硬件急停按钮
```

### 真机接口测试工具

逐个验证 SDK API，确保可靠后才集成到项目中。RM-65B 工具位于 `scripts/tools/test_real_robot/`：

| 脚本 | 风险 | 说明 |
|------|------|------|
| `01_connect_disconnect.py` | 零 | 连接→安全配置→读角度→断开 |
| `02_read_joints.py` | 零 | 持续表格显示角度/速度 |
| `03_read_temperature.py` | 零 | 持续读温度/电压/电流 |
| `04_send_zero_pose.py` | 微 | 流式插值回零位 |
| `05_send_joint_command.py` | 中 | 发送任意角度（`--deg`/`--rad`/交互式） |
| `06_safety_config_verify.py` | 零 | 读回安全参数验证 |
| `07_emergency_stop.py` | 中 | 缓停+急停测试 |
| `08_full_motion_test.py` | 中 | 正弦波运动测试 |

详见 [`scripts/tools/test_real_robot/README.md`](scripts/tools/test_real_robot/README.md)

R1D 分级验收链位于 `scripts/tools/test_unitree_robot/`；后项必须前项通过，不提供
“一键跑完所有硬件项”入口：

| 分项 | 脚本 | 门 | 职责 |
|------|------|----|------|
| `01` | `01_sdk_offline.py` | 环境就绪 | 已安装 SDK 版本/来源、IDL、CRC；不装依赖、不建 DDS |
| `02` | `02_read_only.py` | G3 实机只读 | 35 槽状态采样；publish/send 必须为空 |
| `03` | `03_control_hold.py` | G4 运动前冻结 | 取得控制权后保持姿态，反馈稳定 |
| `04` | `04_point_to_point.py` | G4 | 受限点对点运动、方向/到位判据 |
| `05` | `05_stop_exit.py` | G4 | 停止序列确认与退出可观测 |
| `06` | `06_single_joint.py` | G4 | 单个显式选中关节（正弦跟踪或升余弦） |
| `07` | `07_multi_joint.py` | G4 | 逐关节依次 / 同相位多关节 |
| `08` | `08_convert_v12_trajectory.py` | 阶段 5A（离线） | V12 `position` 产物 → 自证重演 bundle；零硬件配置、零 SDK |
| `09` | `09_trajectory_replay.py` | 阶段 5B（离线预检） | 先预检后限速重演；`--dry-run` 零连接 |

安全须知、门禁与结论语义见
[`scripts/tools/test_unitree_robot/README.md`](scripts/tools/test_unitree_robot/README.md)。

---

## 核心算法

### MPC + iLQR 闭环架构

```
每 N 步重规划（由 replan-interval 控制）:
  1. 观测球当前位置和速度
  2. find_hitting_point_physics → 物理仿真预测击打点
  3. Softmin 多终端代价 → 允许在候选时间窗口内任意时刻击球
  4. 生成 Warm-start 控制序列（后摆轨迹 PD）
  5. solve_few_iters → iLQR 优化轨迹
  6. 安全滤波（关节/TCP/半空间约束）
  7. 执行第一个控制指令（力矩或角度）
  8. 下一时间步重复
```

### 空间走廊鲁棒击球（Tube）

鲁棒层不对时间变化的不确定性管道建模，而是改造终端代价以容纳一条可行击球带：

```
候选击球窗口：以预测最优击球步 best_k 为中心，半宽 window_half_ms（默认 50 ms）

空间走廊（垂直偏离 hinge loss，不绑定时间-空间对应）:
  cost = ½·s_k·Q_p_tube·max(0, ‖P_⊥(p_ee - p_ball,k)‖ - r_racket)²
  走廊半宽 = 拍半径（0.12 m），走廊内零代价

Softmin 终端聚合（候选球状态，锐度 β）:
  l_N^sm = softmin_i ( c_i )，所有候选在共享终端状态上求值
```

速度方向与拍面法向由终端代价承担、不在走廊项内——走廊保持纯空间松弛。
代码模块名 `Tube*` 为历史命名，论文中称「空间走廊（spatial corridor）」。

### 多层安全滤波

```
1. 关节约束：位置/速度/加速度/力矩 四重限制
2. TCP 速度硬限制（仿真默认 1.8 m/s）
3. X 平面墙：臂不越过身体中线（X ≥ -0.1）
4. 逐步安全滤波：β 递降 [0.8, 0.6, 0.4, 0.2, 0.0]；全部失败 → 紧急制动
```

### 感知层：显式物理时刻估计（`src/perception/`）

感知是规划层的上游输入，不属于仿真环境。其合同是**显式物理时刻**：

- `BallObservationGate` 在采样边界按 `observed_at` 物理时刻决定本次观测是否到期，
  并维护观测采样计划；
- `BallEstimator` 融合观测，并以 `estimate_at(state_at)` 提供只读查询；早于最后
  融合观测时刻的查询会被拒绝，而不是静默外推；
- `RM65Env` 不内置估计器——`get_ball_state()` 只返回真值，观测噪声/门控必须留在
  规划输入路径上。

仿真链路：真值 → 观测噪声注入 → 观测门控 + 卡尔曼滤波 → 规划消费。细节见
[`src/perception/`](src/perception/) 与 [`src/ilqt/README.md`](src/ilqt/README.md)。

---

## V12 命令行参数

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `--serve-box` | flag | — | 使用长方体发球区模式 |
| `--ball-speed` | float | None | 球到达击打点时水平速度 (m/s) |
| `--position-mode` | flag | — | 位置模式（默认力矩模式） |
| `--seed` | int | None | 随机种子 |
| `--viewer` | flag | — | MuJoCo 查看器回放 |
| `--no-plot` | flag | — | 禁用 matplotlib 可视化 |
| `--horizon` | int | None | 短地平线步数 |
| `--iter` | int | None | 每次重规划迭代数 |
| `--replan-interval` | int | None | 重规划间隔步数 |
| `--window-ms` | float | 50.0 | 候选时间窗半宽 (ms) |
| `--softmin-beta` | float | 5.0 | Softmin 温度参数 |
| `--corridor-radius` | float | 0.12 | 空间走廊半宽 (m) |
| `--max-tcp` | float | None | TCP 线速度硬限制 (m/s) |
| `--terminal-exempt-steps` | int | None | 终段 qdot/TCP 豁免步数 |

> V11 已废弃，请使用 V12。完整参数列表运行 `python scripts/rm65_mpc_v12.py --help`

---

## 目录结构

```
mujoco_sim/
├── README.md                             # 英文版（默认）
├── README.zh-CN.md                       # 本文件（中文）
├── AGENTS.md                             # 项目开发规范（详细）
├── pyproject.toml                        # ruff 规则（T201 禁 print、TID252 绝对导入）
├── requirements.txt
├── setup.py                              # C++ 扩展构建（pybind11）
│
├── configs/
│   ├── default.yaml                      # 基础仿真参数
│   ├── mpc.yaml                          # MPC 专用参数
│   ├── v5_active_hit.yaml                # V5 主动击球配置
│   └── real_robot.yaml                   # 真机配置（7节+丰富注释）
│
├── scripts/
│   ├── rm65_mpc_v12.py                   # ★ V12 最新仿真主脚本（EpisodeRunner 管线架构）
│   ├── rm65_mpc_v11.py                   # V11 薄壳（委托到 V12）
│   ├── archive/                          # 已归档脚本（V6-V10 + tube + 旧实验）
│   ├── tools/
│   │   ├── rm65_joint_viewer.py          # 关节调节查看器
│   │   ├── test_real_robot/              # RM-65B 真机接口测试工具（01-08）
│   │   ├── test_unitree_robot/           # R1D 分级验收（01-07）+ 阶段 5（08-09）
│   │   │   ├── README.md                 # 安全须知 + 使用说明
│   │   │   ├── _common.py                # 公共连接/预检模块
│   │   │   └── 01~09_*.py                # 分项脚本
│   │   └── ...
│   ├── exp/                              # 批量实验设施 + paper_smoke/ 子包
│   ├── extract/                          # 结果提取 + paired_analysis/ 子包
│   └── plot/                             # 论文图表 + paper/ 子包
│
├── src/
│   ├── robot/
│   │   ├── model_assets/                 # 模型文件依赖闭包（references/dependencies）
│   │   ├── model_building/               # 模型装配（types/template/racket/scene/loading）
│   │   ├── model_factory.py              # 兼容 facade
│   │   └── rm65_model.xml                # MuJoCo 模型（双臂12DOF + 球拍 + 球）
│   ├── sim/                               # MuJoCo 仿真 + 回放 + 击打检测
│   │   ├── configuration/                # V12 配置解析（types/validation/selection/resolution）
│   │   ├── episode/                      # V12 回合阶段函数 + V12EpisodeResult
│   │   ├── artifacts/                    # v2 产物/快照/回放
│   │   ├── rm65_env.py                   # RM65Env 仿真环境（力矩/位置双模式）
│   │   ├── replay.py                     # 轨迹回放共享模块（碰撞窗口 + 弹性反弹）
│   │   └── hit_detection.py              # 击打检测共享模块
│   ├── ilqt/                             # iLQR + MPC + 管线 + 策略 + 组件
│   │   ├── solver.py                     # iLQR 后向-前向迭代
│   │   ├── cost.py                       # 代价函数（Tube + Softmin）
│   │   ├── planning_env.py               # PlanningEnv 规划计算环境
│   │   ├── mpc_controller.py             # ★ MPCController（策略注入 + MPCConfig）
│   │   ├── episode_runner.py             # ★ EpisodeRunner（4 组件 + 5 hook）
│   │   ├── step_context.py               # StepContext hook 数据容器
│   │   ├── strategy_config.py            # StrategyConfig 策略注入容器
│   │   ├── robot_env_protocol.py         # RobotEnv Protocol
│   │   ├── async_replanner.py            # 异步重规划器
│   │   ├── robot_limits.py               # 安全滤波
│   │   ├── strategies/                   # 可插拔策略（5 个 Protocol）
│   │   └── components/                   # 可组合组件（3 Protocol + SimComponent + Safety）
│   ├── real/                             # 真机边界层
│   │   ├── config.py                     # RealRobotConfig — 兼容 facade（同对象转发至 rm65/ 或 r1d/）
│   │   ├── robot_interface.py            # Realman SDK 封装 — 兼容 facade（同对象转发至 rm65/ 或 r1d/）
│   │   ├── safety_monitor.py             # SafetyMonitor — 兼容 facade（同对象转发至 rm65/ 或 r1d/）
│   │   ├── torque_to_position.py         # 力矩→位置积分器（备用）— 兼容 facade（同对象转发至 rm65/ 或 r1d/）
│   │   ├── ball_sensor.py                # BallSensor ABC + SimulatedBallSensor
│   │   ├── ball_perceiver.py             # BallPerceiver（KF 滤波）
│   │   ├── adaptive_timer.py             # 自适应频率控制
│   │   ├── rm65/                         # RM-65B：Realman SDK、执行器、安全、记录/回放
│   │   └── r1d/                          # R1D：unitree SDK、策略、阶段 5 bundle/重演
│   ├── dynamics/                         # 动力学线性化
│   ├── perception/                       # 显式物理时刻球估计（观测门控 + 卡尔曼滤波）
│   ├── tennis/                           # 网球轨迹预测 + 击打点计算
│   ├── cpp/                              # C++ 加速（pybind11）
│   └── utils/                            # 工具（模型加载/噪声注入/数学）
│
├── tests/                                # 单元/回归测试 + 静态治理传感器
├── experiment_data/                      # 逐 episode 结果/日志/图表资产（跟踪子集）
├── docs/                                 # 技术文档
└── paper/                                # 论文 LaTeX 工程（本地，不入库）
```

> 详细模块说明见 [`src/README.md`](src/README.md)，脚本清单见 [`scripts/README.md`](scripts/README.md)

### 可维护性子包（2026-11-21）

仿真/实验链路已拆为深子包，旧模块路径保留为同一对象的兼容 facade（不复制实现）。
完整注册表（推荐 import → 兼容路径）与依赖方向规则单一维护在
[`src/README.md`](src/README.md) 与 [`scripts/README.md`](scripts/README.md)，
此处不再重复表格。改兼容路径必须转发到同一对象（`is` 同一对象）：非 `src.real`
的 facade 组由 `tests/test_repo_governance_sensors.py` 守护，`src.real` 的
28 条路径由 `tests/test_real_package_contracts.py` 守护。

---

## 配置文件

### `configs/default.yaml` — 仿真参数

```yaml
sim:
  dt: 0.005              # 仿真步长 (s)

cost:
  Q_p: [50000, 50000, 50000]   # 终端位置代价权重
  Q_v: [200, 200, 200]         # 终端速度代价权重
  R: 0.0001                    # 控制代价权重

hitting:
  racket_speed: 5.0             # 标称挥拍速度 (m/s)
  workspace_radius: 0.85        # 工作空间半径 (m)
```

### `configs/real_robot.yaml` — 真机配置

```yaml
robot:
  ip: "192.168.1.18"             # 机械臂 IP 地址
  port: 8080

control:
  control_mode: "ip"             # "ip"(rm_movej_follow) | "canfd"(rm_movej_canfd)
  dt: 0.005                      # MPC 规划步长

safety:
  collision_stage: 5             # 碰撞灵敏度 0-8（⚠️ 首次5，稳定后降低）
  torque_limit: [50, 50, 50, 30, 30, 30]  # N·m
  max_tcp_speed: 1.0             # TCP 最大线速度 m/s（⚠️ 实验时调整）

position_mode:
  kp: [200, 200, 100, 50, 50, 20]   # PD 位置增益（⚠️ 实验时调整）
  kd: [20, 20, 10, 5, 5, 2]         # PD 速度增益
  enable_feedforward: true           # 重力+科氏力前馈补偿

perception:
  sensor_type: "simulated"       # "simulated" / "optitrack" / "realsense"
  pos_noise_std: 0.005           # 位置噪声 m（⚠️ 标定后修改）
```

> 完整配置说明和参数注释见 `configs/real_robot.yaml`，标记说明见 [`AGENTS.md`](AGENTS.md) § 真机部署架构
