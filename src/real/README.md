# src/real — 真机部署模块

本目录是「仿真 → 真机」的硬件边界层：把 [`src/ilqt`](../ilqt/episode_runner.py) 中验证过的 MPC+iLQR+Tube 管线接到
**Realman RM-65B 双臂**（位置模式角度指令）与 **Unitree R1-A7-D 单臂**（阶段 4 驱动，待实机验收）上。

- **本目录不含 MuJoCo 仿真**：规划计算环境仍是 [`src/ilqt/planning_env.py`](../ilqt/planning_env.py)（MuJoCo 纯计算、不接触硬件）。
- **本目录不定义协议事实**：R1D 协议唯一事实来源是 [`configs/robots/r1d_protocol_manifest.yaml`](../../configs/robots/r1d_protocol_manifest.yaml)；硬件数值载体是 `configs/robots/r1d_hardware_{left,right}.yaml`（全 null，待 G4 现场冻结）。
- 纯仿真链路请看 [`src/sim/README.md`](../sim/README.md)，模型装配请看 [`src/robot/README.md`](../robot/README.md)，RM65 真机参数请看 [`configs/real_robot.yaml`](../../configs/real_robot.yaml)。

## 安全红线（先读）

> **作用域**：G3/G4 与 Unitree SDK 要求是 **R1-A7-D 阶段 4 / Unitree R1D** 的安全边界；**RM65 真机按项目既有安全流程与现场规程执行**。本文档不新增也不取消任何操作授权。

| 红线 | 含义 |
|---|---|
| G3 前不碰硬件（R1-A7-D 阶段 4 / Unitree R1D） | G3 实机只读核对通过前，**不连接硬件、不上电、不外发 DDS**。 |
| G4 前禁运动（R1-A7-D 阶段 4 / Unitree R1D） | 全部现场确认项冻结前，禁止 `--mode tracking` 等任何运动指令。 |
| null 禁代填 | 校准 / 限值 / timing 未知时保持 `null`，不得用仿真值、经验值或默认值填补。 |
| 仿真值不是真机值 | 阶段 3 的 NPZ（`simulation_only=true`）与 `r1d_sim_runtime_*.yaml` provisional 数值**不得直接送真机**，也不得转述为实机权威。 |
| 未验收不宣称能力 | 真机链路未实机验收前，文档与汇报中不得声称「已在实机命中/跟踪」。 |
| SDK 实机只在部署主机（R1-A7-D 阶段 4 / Unitree R1D） | 真实 SDK 的部署与实机使用仅限官方部署主机（Ubuntu + `unitree_sdk2py@814556d1` + `cyclonedds==0.10.2`）。Windows 开发机仅有 2026-11-16 用户批准的离线安装例外（`-e . --no-deps` rev-pin `814556d1` + cyclonedds 11.1.0 wheel），仅用于离线 IDL/CRC 向量测试，见 [2026-11-17-unitree-stage4.md](../../docs/experiments/reports/2026-11-17-unitree-stage4.md)；当前不连接硬件、不上电、不外发 DDS。 |
| 三层安全不可绕过 | 固件安全参数、软件 `SafetyMonitor`、急停兜底见 [三层安全架构](#三层安全架构)，任何调试都不得绕过。 |

> 历史与验收状态必须带日期或指向 `docs/experiments/reports/` 的带日期报告，不得当作永久现状。

## 真机部署概述与控制模式

把 MPC+iLQR+Tube 框架从 MuJoCo 迁移到真实机械臂，核心挑战是**力矩→位置控制转换、动捕感知、坐标系标定、动力学差异**。

- **控制模式**：位置控制（角度指令）。MPC 用 MuJoCo PD 执行器规划 `q_desired` 轨迹，执行层下发关节角。
- **感知**：动捕/相机（**待选定**）追踪网球位置 → 卡尔曼滤波 → 抛物线轨迹预测；当前仅有 `SimulatedBallSensor`。
- **规划计算**：[`PlanningEnv`](../ilqt/planning_env.py) 基于 MuJoCo 做 FK / Jacobian / 前向仿真，不接触真机硬件。
- **坐标系**：通过 [`configs/real_robot.yaml`](../../configs/real_robot.yaml) 标定真实底座位姿（位置 + 旋转）。

数据流（RM65 真机）按两条入口区分：

**A. 主 CLI 分步路径**（`scripts/run_real_robot.py` → `RealRunner.start/step/stop`）：

```
BallSensor → BallPerceiver ─────────────────────────┐
RobotInterface（读臂状态）──────────────────────────┼→ RealRunner.step（AsyncReplanner 后台重规划）
SafetyMonitor（每 tick 安全检查，含 TCP 速度）──────┘
                              ↓
               RobotInterface.send_joint_command(q_desired)
```

**B. 程序化整回合路径**（`RealRunner.run_episode` → `EpisodeRunner`）：

```
PerceptionAdapter ┐
SafetyAdapter ────┼→ EpisodeRunner.run（MPCController + iLQR）→ RobotExecutor → RobotInterface
RobotInterface ───┘
```

两条路径共用 `PlanningEnv`、`RobotLimits` 与 `SafetyMonitor`；主 CLI 不走
`EpisodeRunner`，每拍安全与下发由 `RealRunner.step` 直接处理。两条路径都**不使用**
规划侧 `PredictiveSafetyFilter`（该滤波器仅用于 V12 仿真装配，见
[核心机制文档](../../docs/rm65_mpc_ilqr_core.md) 第六节）。

轨迹重演是旁路链路：`ReplayTrajectory → TrajectorySource → (TcpSpeedLimiter) → RobotSink → RobotInterface`，见 [轨迹重演](#轨迹重演字段语义与真机重演)。

## 触发条件与职责边界

**需要读本文档**：改真机接口 / `RealRunner` / 轨迹重演 / R1D 单臂驱动；接新硬件；排查真机与仿真行为差异；准备现场上机流程。

**不需要读**：纯仿真（→ [`src/sim/README.md`](../sim/README.md)）、模型装配与关节绑定（→ [`src/robot/README.md`](../robot/README.md)）、算法原理（→ [`docs/rm65_mpc_ilqr_core.md`](../../docs/rm65_mpc_ilqr_core.md)）。

**本目录不做**：MuJoCo 仿真、规划算法实现、C++ 加速、卡尔曼滤波本身（在 [`src/perception/ball_estimator.py`](../perception/ball_estimator.py)）、协议冻结（在 manifest）、硬件数值冻结（在 `r1d_hardware_*.yaml`）。

## 模块清单（对齐源码）

`src/real/` 当前 31 个 `.py`（含 `__init__.py`）。按关注点分组：

### 配置与安全

| 文件 | 职责 | 关键符号 |
|---|---|---|
| [`config.py`](config.py) | 真机部署配置（YAML 加载、度→弧度） | `RealRobotConfig.from_yaml` |
| [`safety_monitor.py`](safety_monitor.py) | 软件层三重安全检查 | `SafetyMonitor.is_safe` / `slow_stop` / `emergency_stop` |
| [`adaptive_timer.py`](adaptive_timer.py) | 控制循环节奏（EMA 平滑、超时降频） | `AdaptiveTimer.tick_start` / `tick_end` |

### SDK 与驱动

| 文件 | 职责 | 关键符号 |
|---|---|---|
| [`robot_interface.py`](robot_interface.py) | Realman RM-65B SDK 封装（连接即配固件安全） | `RobotInterface.connect` / `get_arm_state` / `send_joint_command` |
| [`robot_arm_protocol.py`](robot_arm_protocol.py) | 真机 / Mock 共同接口 | `RobotArmInterface`（`@runtime_checkable`） |
| [`fake_robot.py`](fake_robot.py) | 离线 Mock（一阶动力学） | `FakeRobot` |
| [`torque_to_position.py`](torque_to_position.py) | 力矩→位置积分（备用，位置模式不用） | `TorqueToPositionIntegrator.integrate` |

### 感知

| 文件 | 职责 | 关键符号 |
|---|---|---|
| [`ball_sensor.py`](ball_sensor.py) | 球位置传感器抽象 + 仿真实现 | `BallSensor` / `SimulatedBallSensor` |
| [`ball_perceiver.py`](ball_perceiver.py) | 传感器→有限差分→KF 滤波 | `BallPerceiver.update` / `get_latest_filtered` |

### 管线组装与适配

| 文件 | 职责 | 关键符号 |
|---|---|---|
| [`real_runner.py`](real_runner.py) | 真机主循环编排（分步 + 整回合） | `RealRunner.start` / `step` / `stop`；整回合 `run_episode` |
| [`runner_factory.py`](runner_factory.py) | 真机侧工厂与共享常量 | `build_robot_arm` / `build_robot_limits` / `build_real_robot_mpc_config` |
| [`robot_executor.py`](robot_executor.py) | `RobotArmInterface` → `ExecutorComponent` | `RobotExecutor` |
| [`perception_adapter.py`](perception_adapter.py) | `BallPerceiver` → `PerceptionComponent` | `PerceptionAdapter` |
| [`safety_adapter.py`](safety_adapter.py) | `SafetyMonitor` → `SafetyComponent` | `SafetyAdapter` |

### 轨迹重演

| 文件 | 职责 | 关键符号 |
|---|---|---|
| [`trajectory_types.py`](trajectory_types.py) | 重演轨迹共享类型 | `ReplayTrajectory` |
| [`trajectory_recorder.py`](trajectory_recorder.py) | 仿真侧记录（真机侧可重演） | `TrajectoryRecorder`（`save` / `load` / `make_hook`） |
| [`trajectory_source.py`](trajectory_source.py) | 轨迹源装饰器链 | `TrajectorySource` / `FileSource` / `ResampledSource` |
| [`trajectory_sink.py`](trajectory_sink.py) | 命令消费责任链 | `CommandSink` / `RobotSink` / `TeeSink` |
| [`trajectory_safety.py`](trajectory_safety.py) | 轨迹静态安全检查纯函数（无 IO） | `check_joint_limits` |
| [`replay_pipeline.py`](replay_pipeline.py) | 真机重演核心管线（CLI/Studio 共用） | `run_replay` / `ReplayConfig` / `ReplayResult` / `pre_motion` |
| [`resample_strategy.py`](resample_strategy.py) | 时间轴拉伸 + 三次样条插值 | `InterpolatingResampler` |

> `replay_pipeline.py`、`trajectory_safety.py` 是在原模块清单之后新增的（均已被 git 跟踪），原清单未列不代表不存在。

### R1-A7-D 单臂驱动（阶段 4）

| 文件 | 职责 | 关键符号 |
|---|---|---|
| [`r1d_types.py`](r1d_types.py) | 整机协议数据类型（纯数据层，35 槽） | `R1DStateFrame` / `R1DTransport` / `R1D_PHASES` |
| [`r1d_mapping.py`](r1d_mapping.py) | 七关节映射（模型序 ↔ 槽位） | `R1DJointMapping.from_profile` |
| [`r1d_config.py`](r1d_config.py) | 硬件配置加载/校验/purpose 门槛 | `validate_r1d_hardware_config` |
| [`r1d_command_policy.py`](r1d_command_policy.py) | 全机命令构造与非目标部件保持策略 | `R1DSlotHold` 等纯策略 |
| [`r1d_state_buffer.py`](r1d_state_buffer.py) | 状态缓存（时效 + 会话隔离） | 线程安全快照缓存 |
| [`r1d_transport.py`](r1d_transport.py) | 实际 SDK 传输适配（懒加载） | `SdkR1DTransport` |
| [`unitree_r1d_interface.py`](unitree_r1d_interface.py) | 单臂驱动（生命周期/看门狗/发布） | `UnitreeR1DInterface` |
| [`r1d_factory.py`](r1d_factory.py) | 独立构造工厂 | `build_r1d_arm` |
| [`r1d_diagnostics.py`](r1d_diagnostics.py) | 只读/低速诊断执行器、旧入口与兼容导出（同对象转发） | `run_r1d_diagnostic` / `R1DDiagnosticConfig` |
| [`diagnostics/`](diagnostics/README.md) | 诊断纯数据子包（证据快照 / 纯评估 / 摘要与写盘） | `snapshot_records` / `evaluate_diagnostic` / `build_summary` |

## 各模块职责

### `config.py` — RealRobotConfig

- 控制器安全参数：`collision_stage` / `torque_limit` / `max_tcp_speed` / `max_line_acc`；
- 位置模式 PD：`kp` / `kd` / `enable_feedforward`；
- 感知参数：`sensor_type` / `pos_noise_std` / `vel_noise_std`；
- 关节零位偏移：仿真 vs 真实关节零位差异（`joint_zero_offset`，弧度）；
- `from_yaml()` 支持 YAML 度→弧度自动转换（`q_lower` / `q_upper`），并支持 `ip`/`port` 别名；
- 真机默认 `max_tcp_speed=1.0 m/s`（仿真默认 1.8，见 `configs/default.yaml`）。

### `robot_interface.py` — RobotInterface

- 封装 Realman SDK：`rm_get_joint_degree()` 读角度，`rm_movej_follow()` 写角度；**源码没有 `rm_movej_canfd` 下发路径**（旧描述有误，已按源码修正）。
- `connect()` 成功后自动配置控制器安全参数（碰撞灵敏度 / 自碰撞 / 力矩限制 / TCP 速度 / 线加速度）。
- 内部处理弧度↔角度转换，对外统一弧度制。
- 关节速度：数值微分（SDK 状态字典实测不可靠，错误码 165/-3）。
- SDK 在 `connect()` 内**懒导入**，因此 import 本模块不会加载硬件 SDK。

### `ball_sensor.py` / `ball_perceiver.py` — 球感知

- `BallSensor` ABC：`start()` / `stop()` / `get_latest() → (pos, ts)` / `is_running`；
- `SimulatedBallSensor`：push 模式（测试 + MuJoCo 仿真用）；未来实现走同一 ABC（`OptiTrackSensor` / `RealSenseSensor` 均为规划名，**尚未实现**）；
- `BallPerceiver`：`BallSensor.get_latest()` → 有限差分速度 → [`BallEstimator`](../perception/ball_estimator.py) KF 滤波 → `(pos, vel)`；
  两个公开入口：`update()` 读一次传感器并触发 KF 更新（无数据返回 `None`；传感器时间戳未变即过时数据时返回缓存、不更新 KF）；
  `get_latest_filtered()` 只读最近一次滤波结果（尚未 `update` 过时为 `None`），不触发新观测；
- 有限差分噪声自动缩放 `σ_v = σ_p·√2/dt_obs`；挂钟时间同步（修复 exp8 的 dt 陷阱）；过时数据短路，避免零速度注入 KF。

### `safety_monitor.py` — SafetyMonitor

- 三重检查：关节位置超限（`q_desired` 对 `q_lower`/`q_upper`）/ 关节速度超限 / TCP 速度超限；
- `is_safe()` 返回 False 时上层委托 `RobotInterface.slow_stop()` 或 `emergency_stop()`；
- 是 [三层安全架构](#三层安全架构) 的软件层，不得被上层跳过。

### `robot_arm_protocol.py` / `fake_robot.py`

- `RobotArmInterface`：`@runtime_checkable` Protocol，真机（`RobotInterface`）与 Mock（`FakeRobot`）的共同接口；方法为
  `connect()` / `disconnect()` / `get_arm_state()` / `send_joint_command()` / `emergency_stop()` / `slow_stop()`。
  （旧描述中的 `send_joint_angles()` / `get_joint_state()` 在源码中不存在。）
- `get_arm_state()` 返回 `(2n,)` 数组：前 n 为关节角、后 n 为关节速度；RM65 右臂 n=6。
- `FakeRobot`：一阶动力学（角度命令低通跟踪），仅测试用，不接触真实硬件；记录 `command_history` 与急停计数供断言。

### `real_runner.py` / `runner_factory.py`

- `RealRunner`：真机主循环，含两条入口：
  - **主 CLI 分步异步路径**：`start()` / `step()` / `stop()`；首帧规划在 `start()`
    内同步完成，之后由 `AsyncReplanner` 后台线程周期重规划，`step()` 每 tick
    同步应用结果；
  - **整回合编排路径**：`run_episode(max_steps=500)` 用 `MPCController` +
    `PerceptionAdapter` + `SafetyAdapter` + `RobotExecutor` 组装 `EpisodeRunner`
    并调用其 `run()`。
  两条路径都不经规划侧 `PredictiveSafetyFilter`；真机侧安全检查由 `SafetyMonitor`
  （`run_episode` 中经 `SafetyAdapter`）承担。
- `runner_factory`：
  - `build_robot_arm()`：按 `RobotProfile` 构造驱动（RM65；**拒绝 R1D profile**，R1D 走 `r1d_factory.build_r1d_arm`）；
  - `build_robot_limits()`：从 `RealRobotConfig` 构建 `RobotLimits`（关节限位/TCP/dt，真机路径比 YAML 更严）；
  - `build_real_robot_mpc_config()`：构建真机专用 `MPCConfig`（位置模式、球拍速度、tube 配置）；
  - 重导出 `build_solver`（纯 ILQTSolver 工厂属于 `src/ilqt` 层），并维护共享常量
    `DT / INIT_Q / KP / KD / SHOULDER_POS / WORKSPACE_RADIUS`（对齐 V11 真机配置）。

### 适配器三件套（Adapter Pattern）

- [`robot_executor.py`](robot_executor.py) — `RobotExecutor`：`RobotArmInterface` → `ExecutorComponent`（下发角度命令）；
- [`perception_adapter.py`](perception_adapter.py) — `PerceptionAdapter`：`BallPerceiver` → `PerceptionComponent`（读球状态）；
- [`safety_adapter.py`](safety_adapter.py) — `SafetyAdapter`：`SafetyMonitor` → `SafetyComponent`（安全检查）。

## 公开入口与 RealRunner 生命周期

### 进程级入口

| 入口 | 用途 | 说明 |
|---|---|---|
| [`scripts/run_real_robot.py`](../../scripts/run_real_robot.py) | 真机部署主入口 | 组装 `PlanningEnv` + `RobotInterface` + `BallPerceiver` + `SafetyMonitor` + `AsyncReplanner` → `RealRunner`；`--mock` 用 `FakeRobot`+`SimulatedBallSensor` 离线冒烟；默认 [`configs/real_robot.yaml`](../../configs/real_robot.yaml)；当前**仅支持 RM65**，对 R1D profile 拒绝（R1D 接线留待阶段 5） |
| [`scripts/replay_trajectory.py`](../../scripts/replay_trajectory.py) | 真机轨迹重演 CLI | 薄壳：解析参数 → `ReplayConfig` → `replay_pipeline.run_replay`；另有 [`scripts/trajectory_studio.py`](../../scripts/trajectory_studio.py) 共用同一管线 |
| [`scripts/tools/test_unitree_r1d.py`](../../scripts/tools/test_unitree_r1d.py) | R1D 只读/低速诊断 CLI | 见 [R1-A7-D 单臂驱动](#r1-a7-d单臂驱动阶段4待实机验收)；需现场授权，开发机不得执行 |
| [`scripts/tools/test_real_robot/`](../../scripts/tools/test_real_robot/README.md) | Realman 逐 API 验证脚本 | 连接/读关节/回零位/安全参数等，见其 [README](../../scripts/tools/test_real_robot/README.md) |

### 程序构造入口

```python
# RM65（真机，需现场授权）
from src.real.runner_factory import build_robot_arm, build_robot_limits, build_real_robot_mpc_config

# R1D 单臂（阶段 4；acquire_timeout_s 必填，不提供默认值）
from src.real.r1d_factory import build_r1d_arm
arm = build_r1d_arm(profile, hardware_config, acquire_timeout_s=..., transport=None, clock=time.monotonic)
```

`build_r1d_arm` 只做构造，不连接、不取得控制权、不发布；`run_real_robot.py` 目前仍拒绝 R1D `--robot-config`。

### RealRunner 生命周期

| 阶段 | 行为 |
|---|---|
| `start()` | 连接机器人 → 启动球传感器 → 启动异步重规划线程 → 读初始球/臂状态 → 计算期望击打速度 → 同步首帧规划 |
| `step()` | 节奏控制（`AdaptiveTimer`）→ 读球 → 读臂状态 → 应用异步规划结果 → 安全检查（`SafetyMonitor.is_safe`，含 TCP 速度）→ 不安全则 `slow_stop()` 并结束 → 下发 `q_desired` |
| `stop()` | 停止重规划线程、停止传感器、断开连接 |

主 CLI 的调用顺序（`scripts/run_real_robot.py` 的 `main()`）：`runner.start()` →
`while not runner.done and step_count < max_steps: runner.step()` →
`metrics = runner.stop()`；`step()` 返回 `safe=False` 时循环提前退出。`stop()` 返回
的 metrics 含 `total_steps` / `safe_steps` / `ball_unreachable` / `safety_failed` /
`done` / `replan_submit_count` / `replan_complete_count`，**不含 `stop_reason`**。

### 程序化整回合路径 `run_episode(max_steps=500)`

- 入口：`RealRunner.run_episode`；`RealRunner` 构造依赖与主 CLI 相同（`real_runner.py:65`）。
- 内部：组装 `MPCController`（位置模式、`async_mode=False`）+ `PerceptionAdapter` +
  `SafetyAdapter` + `RobotExecutor`，连接机器人、启动球传感器后调用
  `EpisodeRunner.run(max_steps=...)`，`finally` 中停传感器、断连接
  （`real_runner.py:450-511`）。
- 返回：`EpisodeRunner.run()` 的 metrics，含 `total_steps` / `safe_steps` /
  `mpc_done` / `first_plan_ms` / `stop_reason` / `unsafe` 等字段；
  `stop_reason` 只取 `mpc_done` / `max_steps` / `no_ball` / `unsafe` 四种
  （`src/ilqt/episode_runner.py:85-89`、`:225-236`）。初始球状态不可用时
  early return：`total_steps=0`、`safe_steps=0`、`error=no_ball`、
  `stop_reason=no_ball`、`unsafe=False`（`episode_runner.py:134-141`）。
- 适用场景：需要完整 `EpisodeRunner` 钩子/指标的程序化调用；当前调用者仅有
  `tests/test_real_runner.py`（`TestRealRunnerEpisodeMode` 的 `run_episode(10)`
  冒烟），`scripts/` 无调用、`src/README.md` 仅索引提及；主 CLI 与现场流程不走该入口。

### 依赖与不变量

- 分层：`src/real` 允许 import `src/ilqt` / `src/perception` / `src/utils`；`src/ilqt` 不得反向 import `src/real`（真机侧只做适配，规划环境不感知硬件）。
- import 期不得加载 SDK / 连接硬件 / 启动线程 / 写文件；SDK 在 `connect()` 或 `SdkR1DTransport` 首次使用时懒加载。
- 物理量单位：对外统一弧度与 rad/s；只在 SDK 边界做度↔弧度转换。
- 同一诊断链路中，驱动与传输必须共享**同一个 `clock`**（停止确认跨时基比较）。

## 三层安全架构

| 层级 | 位置 | 内容 | 失败/触发动作 |
|---|---|---|---|
| Layer 1：控制器固件 | `RobotInterface.connect()` 配置 | `rm_set_collision_state` / `rm_set_self_collision_enable` / `rm_set_controller_torque_limit` / `rm_set_arm_max_line_speed` | 由机械臂控制器实时执行，软件不可绕过 |
| Layer 2：`SafetyMonitor`（软件，每 tick） | [`safety_monitor.py`](safety_monitor.py) | 关节位置/速度/TCP 速度超限 | `slow_stop()`（缓停）或 `emergency_stop()` |
| Layer 3：紧急停止（兜底） | `RobotInterface` | `rm_set_arm_stop()`（不可恢复）/ `rm_set_arm_slow_stop()`（缓停）/ 硬件急停按钮 | 人工/上层触发 |

TCP 速度在重演链路另有独立装饰器层，见 [重演与三层 TCP 速度防御](#重演管线与三层速度防御)。

## 安全注意事项

1. **紧急停止**：`RobotInterface.emergency_stop()` 调用 `rm_set_arm_stop()`；触发后通常需重新上电才能恢复运动能力。
2. **关节位置限制**：`SafetyMonitor` 检查 `q_desired` 在 `q_lower`/`q_upper` 范围内；真机限位来自 `configs/real_robot.yaml`。
3. **速度限制**：真机比仿真保守（`max_tcp_speed=1.0 m/s`，仿真默认 1.8）。
4. **首次运行**：必须先用 `SimulatedBallSensor` + MuJoCo（`scripts/run_real_robot.py --mock`）做端到端验证，再考虑上真机。
5. **渐进步进**：先低速（`ball_speed=3`）验证，再逐步提高到 7 m/s；每次只改一个变量。

> 逐 API 真机验证脚本、配置文件选择与常见错误码：见 [`scripts/tools/test_real_robot/README.md`](../../scripts/tools/test_real_robot/README.md)。

## 轨迹重演字段语义与真机重演

### `ReplayTrajectory` 字段语义

[`trajectory_types.py`](trajectory_types.py) 的 `ReplayTrajectory`（**2026-09-12 修正**）：

| 字段 | 语义 |
|---|---|
| `q_desired` | **仅位置模式**有值，弧度目标角；力矩模式为空 `(0,6)` |
| `u` | 安全滤波后的控制指令：位置模式=目标角，力矩模式=力矩 Nm |
| `q_actual` | 实际关节轨迹；`--use-actual` 时替代 `q_desired` 作为重演指令（避免重演超限的规划目标，但同样须过硬限位预检：超限且未 `--force-mode` 时拒绝，`status=limit_violation`） |
| `timestamps` / `dt` | 轨迹时间轴 |
| `init_q` / `init_q_left` | 轨迹起点关节角（重演前预运动的目标） |
| `tcp_pos` / `ball_pos` / `hit_step` | 诊断/回放辅助信息，`hit_step=-1` 表示未击中 |
| `metadata` | 模式等元信息（`is_position_mode` 等） |

**关键结论**：真机只能重演位置指令。力矩模式轨迹的控制量在 `u`、`q_desired` 为空，需位置模式轨迹或 `--use-actual`（用 `q_actual` 替代 `q_desired`）。
位置模式 `q_desired` 可达 J2=130°、J6=±360°，超出真机限位，因此 **`--use-actual` 是推荐/常用选项**（`ReplayConfig.use_actual` 默认 `True`）。

### 重演模式判定与失败状态

[`replay_pipeline.py`](replay_pipeline.py)：`run_replay(cfg)` 校验顺序——加载 `RealRobotConfig` → 加载轨迹 →
位置模式判定（非位置模式且未 `--force-mode` → `control_mode_mismatch`）→ `--use-actual` 但 `q_actual` 空（`empty_q_actual`）→
0 步（`empty`，非失败）→ 非 `use_actual` 且 `q_desired` 空（`empty_q_desired`，力矩模式轨迹无位置指令）。

`ReplayResult.status` 实际有 9 个取值：`ok` / `empty` / `control_mode_mismatch` / `empty_q_actual` /
`empty_q_desired` / `connect_failed` / `pre_motion_aborted` / `limit_violation`（预检超硬限位且未 `--force-mode`）/ `safety_abort`；
`success = status in ("ok","empty")`；`peak_step` 表示「第 `peak_step+1` 步失败」。
注：`ReplayResult.status` 的 `Literal` 注解与 docstring 漏列 `empty_q_desired`（源码第 332 行实际会返回），引用时以运行时行为为准。

### 重演管线与三层速度防御

`run_replay` 内部：`TrajectoryRecorder.load` → `ResampledSource`（时间轴拉伸 `speed`，必须 ≤1.0，默认 0.1）→
`TcpSpeedLimiter` 装饰器（`max_tcp_speed>0` 时在迭代前后设置/恢复固件限速）→ `RobotSink`（每步安全检查）→ `RobotInterface`。

TCP 速度三层防御：

1. **固件**：`RobotInterface.connect()` 下发 `config.max_tcp_speed`（真机默认 1.0 m/s，不可在代码中提高）；
2. **`TcpSpeedLimiter`**：按 `ReplayConfig.max_tcp_speed` 临时收紧/恢复；
3. **`SafetyMonitor`**：`RobotSink.send()` 每步用雅可比算 TCP 速度，超限即 `slow_stop()`。

### 预运动与方向修正

`pre_motion(robot, traj, duration_s=10.0, rate_hz=100.0, max_qdot_deg_s=180.0)`：
读当前关节角与 `init_q` 的差 → 差距 <0.5° 跳过、>30° 需人工确认 → 计算最小安全时长
（`1.875 × max_delta_deg / max_qdot_deg_s`）→ 多步五次多项式插值下发 → 轮询到位（容差 1.0°，最终 <2.0° 才算成功）。
`rm_set_arm_max_line_speed` 对单点 `rm_movej_follow` 无效（实测），故改为手动多步插值；预运动不叠加 `TcpSpeedLimiter`
（实测与插值冲突会震动）。J6 ±180° 回绕用 `arctan2(sin, cos)` 取最短角路径。

### 记录侧

[`trajectory_recorder.py`](trajectory_recorder.py) 在仿真侧通过 `make_hook()` 挂到 EpisodeRunner 的
**`on_executed_hooks`**（execute 完整返回后、执行侧停止/取消/超时判定之前运行）记录
`q_desired` / `q_actual` / `timestamp` / `tcp_pos` / `ball_pos` / `u`；因此执行侧停止步也落帧。
`save()` 输出新格式 `.npz`，`load()` 兼容旧 pickle
（旧格式会把 `u` 当作 `q_desired`，`dt` 默认 0.005）。模式判定优先级：显式 > `env.actuator_mode` > metadata > 保守按力矩模式并告警。

## R1-A7-D单臂驱动阶段4待实机验收

### 状态与入口

- **范围与状态**：Unitree R1-A7-D 整机接口下的单臂 7 关节驱动**软件层**（fake 全覆盖 + 本机离线安装的真实 SDK 序列化/CRC 向量，安装背景为 2026-11-16 用户批准的 Windows 开发机离线例外）。
  阶段 4 交付为 12 个测试文件 **387 passed**（[2026-11-17-unitree-stage4.md](../../docs/experiments/reports/2026-11-17-unitree-stage4.md)）。
  三项 P1 修复后全量回归 **1675 passed + 3 skipped**（2026-11-18，排除 2 个既有 C++ ABI 文件；
  [2026-11-18-stage4-p1-fixes.md](../../docs/experiments/reports/2026-11-18-stage4-p1-fixes.md)）。
- **验收边界**：G3 实机只读 / G4 冻结 / G5 验收**均未启动**，未实机验证，不宣称实机能力。
  评审与复审：2026-11-17 团队评审 0C/10I/36M → 同日修复轮全关（[2026-11-17-stage4-review.md](../../docs/experiments/reports/2026-11-17-stage4-review.md)）；
  2026-11-18 复审 2P1+4P2 → 同日全关（[2026-11-18-stage4-acceptance-review.md](../../docs/experiments/reports/2026-11-18-stage4-acceptance-review.md)）。
- **CLI 入口**：[`scripts/tools/test_unitree_r1d.py`](../../scripts/tools/test_unitree_r1d.py)。
  `--robot-config` / `--hardware-config` / `--output-dir` / `--acquire-timeout-s` **四个参数全部强制显式**、无默认值；
  `--mode` 缺省 `read_only`；`--mode tracking` 必须同时给 `--enable-motion`（双重闸门），且硬件配置须过 `purpose="motion"` 门槛；
  read_only 与 tracking 专属参数互斥，违反即退出码 2；退出码 `0=pass` / `1=fail 或 aborted` / `2=参数或配置错误`。
- **程序构造入口**：[`r1d_factory.py`](r1d_factory.py) 的 `build_r1d_arm(profile, config, *, acquire_timeout_s, transport=None, clock=time.monotonic, ...)`。
  `acquire_timeout_s` 必填；注入 `transport` 可零 SDK import 测试；构造阶段不 connect / 不 acquire / 不 publish。
  驱动工厂 `build_robot_arm` 拒绝 R1D profile，`run_real_robot.py` 对 R1D 亦拒绝（阶段 5 才接线）。
- **协议事实来源**：[`configs/robots/r1d_protocol_manifest.yaml`](../../configs/robots/r1d_protocol_manifest.yaml)（G1 冻结）：
  `unitree_hg LowCmd_` 35 槽、`rt/lowcmd` 发布 / `rt/lowstate` 订阅、左臂槽 15–21 / 右臂 22–28、
  非标准 CRC32（多项式 `0x04C11DB7`、初值 `0xFFFFFFFF`、无最终异或）；
  `serialized_length_note` 记录 1004/2092 只是 CRC 打包结构像长度，**不承诺原生 `serialize()` 字节布局**；
  实机行为层（`mode_machine` 枚举、停发/失联行为、退权恢复等）为 `null` + 问询清单，G3/G4 前不得代填。
- **硬件数值载体**：[`configs/robots/r1d_hardware_right.yaml`](../../configs/robots/r1d_hardware_right.yaml)（左侧同构）——
  校准 `joint_signs`/`joint_offsets_rad`、限值、timing 当前全为 `null`，待 G4 现场冻结；`layout.layout_verified: false`。
- **完整使用/复现/限制**：[`docs/r1d_v12_usage.md`](../../docs/r1d_v12_usage.md)（T9 交付，含 §9 留出集与限制、§10 证据索引）。

### 诊断指标与只读边界

诊断已拆为两层（行为语义不变）：[`r1d_diagnostics.py`](r1d_diagnostics.py) 保留配置、执行器、采集、cleanup/wait/stop、外部 Git/UTC 来源、旧公共导出（同对象转发）；纯数据层在 [`diagnostics/`](diagnostics/README.md)——`records.py` 冻结证据快照（字段绑定冻结、行容器 `tuple`；行 `dict` 为新的普通 `dict` 可改、行内 `ndarray` 复制只读、其他值原样保留，**不承诺任意层级深复制**；消费方约定只读，边界细节见子包 README）、`evaluation.py` 做纯指标与判定（不接触文件/时钟/驱动）、`writing.py` 装配 JSON 摘要并写 3 CSV + NPZ（`provenance` 显式注入，异常逐阶段上抛）。旧模块 `finalize()` 在 cleanup 之后冻结一次快照，评估/摘要/raw 写盘消费同一对象；写盘异常仅把初始 `pass` 降级为 `fail` 并追加原始失败理由，`fail`/`aborted` 不被反转（`artifacts=null` + `artifact_write_error`）。完整契约与依赖方向见 [`diagnostics/README.md`](diagnostics/README.md)。

[`r1d_diagnostics.py`](r1d_diagnostics.py)：

- `run_r1d_diagnostic(arm, config, output_dir)` 产出 JSON 摘要（schema `r1d_diagnostic_v1`）+ 3 个 CSV（publish / samples / send）+ NPZ；
  JSON 含 `verdict`（`pass` / `fail` / `aborted`）、`reasons`、`publish_metrics`、`tracking_metrics`、`stop` 与 `provenance`
  （`sdk_version`、`code_sha`、`hardware_config{path, sha256}`、`side`、`units{position: rad, velocity: rad/s}`）。
  `tracking_metrics` 仅在 `tracking` 模式生成，`read_only` 模式为 `null`；`stop` 为停止序列指标。
- **发布间隔指标** `compute_publish_interval_metrics`：`n_intervals` / `p50_s` / `p95_s` / `p99_s` / `max_s` /
  `deadline_s` / `deadline_overruns`；发布记录 <2 条时 `n_intervals=0`，分位值与 `deadline_overruns`
  为 `null`（`deadline_s` 仍回显配置期限），并置 `unavailable=True` + `unavailable_reason`（无样本不能报 0）。
  超期判据 = 间隔 > 期限 × 1.5（「错过半拍以上」才计入）。
- **跟踪误差指标** `compute_tracking_error_metrics`：每关节 `rms_rad` / `max_rad` + `n_matched`；
  无配对样本时每关节误差值 `null`、`n_matched=0` 且 `unavailable=True`（不得以零误差通过）。配对规则：每条发布与「接收时刻严格晚于其 `published_at` 的最早未消费反馈帧」配对，
  帧身份 `(received_at, sequence)` 去重（防止同一帧重复计入、夸大覆盖率）。
- **只读边界**：`read_only` **不 activate、不 send**；全程 `publish`/`acquire` 必须为 0，出现任何实际发布记录立即判失败。
  `tracking` 从实测姿态锚定开始，仅选中关节按升余弦波形运动，其余关节目标恒为锚定值；结束回到起始目标并走完整停止流程（未确认即失败）。
  失败路径（序列中断 / 数据不足 / 停止未确认 / Ctrl+C / 异常）一律生成失败结论并清理资源。
- 诊断时长取硬件配置 `timing.diagnostic_duration_s`（工具不提供 CLI 覆盖，防止与现场冻结值漂移）；未冻结则退出码 2。

### 位置语义、看门狗与现场规程

- **位置语义**：`q_sdk = sign·q_model + offset`（逐关节，模型序 = `profile.active_joint_names`，单位 rad；速度只变符号：
  `dq_model = sign·dq_sdk`，不加偏置）；`dq`/`tau` 恒 0（除显式槽位策略），不搬仿真重力补偿。未知校准 `null` 时不能构造映射、不能启用运动。
- **看门狗**（五类）：命令过期 / 状态过期 / 周期超时 / 控制权丢失 / 未确认停止。能力缺省即禁用并写 `capability_notes`
  （如 `state_timeout` 为 `null` 时状态缓存禁用且 `connect` 拒绝）。
- **停止**：有限停止帧序列 + 反馈确认；未确认 → `FAULT` 终态，不主动退权（机载恢复机制未公开）。
- **发布节奏**：每控制周期至多一帧；期限自实际发布时间顺延、不追赶补发；停止登记后未发布的运动帧在发布锁内复查并撤销；
  退权窗口的急停升级并入终态。
- **非目标部件**：由 4.3 冻结的槽位保持策略承担（其它手臂 / 腰 / 升降 / 底盘按 manifest 保持语义），诊断层不另造默认值。
- **现场规程**：[`docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md`](../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)
  （4.9 只读核对 / 4.10 低速跟踪待命流程，**不构成实机授权**）。
- **完整问询清单**：manifest `open_questions` 汇总 10 条；完整 Q1–Q11（上机前必须回答）见
  [2026-11-16-r1d-sdk-control-contract.md](../../docs/experiments/reports/2026-11-16-r1d-sdk-control-contract.md) §7。

### 硬件配置与 purpose 梯度

[`r1d_config.py`](r1d_config.py) 的 `validate_r1d_hardware_config(config, profile, *, purpose)` 分三档，配置模板见 `configs/robots/r1d_hardware_{left,right}.yaml`：

| purpose | 强制条件 |
|---|---|
| `offline` | 基础一致性：robot_id 相符、ndof=7、side 前缀、`joint_slots` 与 `profile.active_joint_names` 集合相等 |
| `read_only` | 另需 `network_interface` 非 null + `timing.state_timeout_s` 为正有限值（connect 依赖状态缓存）；**不强制** `layout_verified` |
| `motion` | 另需 `layout_verified: true`、`calibration.verified: true` 且 `joint_signs`/`joint_offsets_rad` 非 null、`limits.verified: true`、timing 三字段正有限 |

> 注意：`r1d_hardware_right.yaml` 文件头注释称 read_only 也需 `layout_verified: true`，与 `r1d_config.py` 实现不一致（2026-11-18 勘误后以 `motion` 为强制档）；以源码为准，YAML 修正列入跨组请求。

## 仿真与真机事实边界

- **R1D 关节阻尼 / armature**：R1D URDF 未声明，V12 路径按 **estimated** 注入（参考 RM65 同口径，不改 XML/URDF）；替换官方值需重跑验收与留出集。
  具体数值与依据见 [`docs/r1d_v12_usage.md`](../../docs/r1d_v12_usage.md) §9。
- **R1D X 墙未启用**：R1D 路径由命名保护接触对承担，不要假设 X 墙在真机生效。
- **左臂仅渲染**：R1D 仿真/驱动只驱动单侧 7 关节，左臂为固定姿态静态渲染；不得据此声称双臂实机能力。
- **未连真机、未上电**：R1D 阶段 4 全程未连接硬件、未上电、未运动、未外发 DDS；当前不得执行实机命令。
  真实 SDK 部署要求为官方部署主机（G3+）：`unitree_sdk2py@814556d1` + `cyclonedds==0.10.2`，见 manifest 与
  [2026-11-17-unitree-stage4.md](../../docs/experiments/reports/2026-11-17-unitree-stage4.md)；
  Windows 开发机仅有 2026-11-16 用户批准的离线安装例外（`-e . --no-deps` + cyclonedds 11.1.0 wheel，仅做离线 IDL/CRC 向量测试）。
  该历史环境状态不是永久事实，也不构成实机授权。
- **测试基线不是永久现状**：全量 `pytest tests/` 的既有失败/错误按日期记录——`12F+3E` 为 T0 基线既有旧测试
  （[`docs/r1d_v12_usage.md`](../../docs/r1d_v12_usage.md) §9 第 5 条）；`14F+3E` 记录于
  [2026-11-18-r1d-v12-parity.md](../../docs/experiments/reports/2026-11-18-r1d-v12-parity.md)。引用时必须带日期与来源。
- **provisional ≠ 权威**：`configs/robots/r1d_sim_runtime_*.yaml` 的仿真临时值、阶段 3 NPZ（`simulation_only=true`）
  都不是实机限值或实机就绪证据；实机数值以 G4 现场冻结的 `r1d_hardware_*.yaml` 为准。
- **不得称实时**：R1D 仿真首 plan 与整回合为离线量级（例如 V12 parity 首 plan 36–61 s，见
  [2026-11-18-r1d-v12-parity.md](../../docs/experiments/reports/2026-11-18-r1d-v12-parity.md)），真机链路同样未验证实时性。

## 历史进展（实施顺序）

原根文档此处是一张 Stage 0–7「实施进度」表；这些阶段**没有逐阶段的带日期验收报告**，且与
`docs/experiments/reports/` 中 R1-A7-D 的「阶段 1–4」（模型链 / 闭环 / 整机驱动）不是同一套编号，不能互相映射。
因此这里只保留**可核实的实施顺序与当前代码入口**：

| 阶段 | 内容 | 当前证据 |
|---|---|---|
| Stage 0 | `config.py` + `real_robot.yaml`（7 节注释） | [`config.py`](config.py)；[`configs/real_robot.yaml`](../../configs/real_robot.yaml) |
| Stage 1 | `robot_env_protocol.py`（Protocol） | [`src/ilqt/robot_env_protocol.py`](../ilqt/robot_env_protocol.py) |
| Stage 2+3 | `planning_env.py`（MuJoCo 纯计算） | [`src/ilqt/planning_env.py`](../ilqt/planning_env.py)；[`tests/test_planning_env.py`](../../tests/test_planning_env.py) |
| Stage 4 | `robot_interface` / `torque_to_position` / `adaptive_timer` / `safety_monitor` | 对应本目录文件；[`tests/test_robot_interface.py`](../../tests/test_robot_interface.py) 等 |
| Stage 5 | `ball_sensor` / `ball_perceiver` | 对应本目录文件 |
| Stage 6 | `MPCController` + `EpisodeRunner` 解耦 | [`src/ilqt/mpc_controller.py`](../ilqt/mpc_controller.py) / [`episode_runner.py`](../ilqt/episode_runner.py) |
| Stage 7 | `real_runner.py`（`start`/`step`/`stop`）+ `run_real_robot.py` | 本目录 + [`scripts/run_real_robot.py`](../../scripts/run_real_robot.py)；[`tests/test_real_runner.py`](../../tests/test_real_runner.py) |

> 原表 Stage 6 曾写「V12 命中率 4/4 > V11 的 2/4」；在全仓库 `docs/experiments/reports/` 中未找到可对应的带日期证据
> （grep `4/4` 仅命中一处与 V11 无关的图资产记录），故删除该数字，不再转述。

## 待确认事项（null 禁代填）

- **真机 MuJoCo 模型**：当前使用占位模型（[`src/robot/rm65_model.xml`](../robot/rm65_model.xml)），真机模型开发中。
- **动捕系统**：待选定；`BallSensor` 已抽象出接口，但尚无真实传感器实现。
- **球拍安装**：真机球拍安装方式需测量确认（与仿真中垂直安装是否一致）。
- **底座位姿**：需要实际测量后填入 [`configs/real_robot.yaml`](../../configs/real_robot.yaml)。
- **R1D 击球侧**：manifest `selected_arm.side` 为 `null`（击球侧未定，不能设默认）。
- **R1D 实机行为**：`mode_machine` 枚举、停发/失联行为、退权恢复机制、500 Hz 可达成性等均未公开或未冻结，
  保持 `null` 并在 G3/G4 现场确认后填写（清单见 manifest 与上引问询报告 §7）。

## 验证入口

静态检查（不接触硬件）：

```bash
# 语法/风格（只读）
conda run -n mujoco_tennis ruff check src/real/
# 入口存在性
ls src/real/*.py scripts/run_real_robot.py scripts/replay_trajectory.py
```

离线测试（Mock / FakeRobot，不接触硬件）：

```bash
conda run -n mujoco_tennis python -m pytest \
  tests/test_real_runner.py tests/test_robot_interface.py tests/test_safety_monitor.py \
  tests/test_fake_robot.py tests/test_torque_to_position.py -q

conda run -n mujoco_tennis python -m pytest \
  tests/test_replay_pipeline.py tests/test_replay_trajectory.py tests/test_trajectory_source.py \
  tests/test_trajectory_recorder.py tests/test_trajectory_studio.py tests/test_inspect_trajectory.py -q

# R1D 软件层（fake 全覆盖；真实 SDK 序列化向量需本机已装 SDK 路径）
conda run -n mujoco_tennis python -m pytest \
  tests/test_r1d_config.py tests/test_r1d_mapping.py tests/test_r1d_command_policy.py \
  tests/test_r1d_state_buffer.py tests/test_r1d_transport.py tests/test_unitree_r1d_interface.py \
  tests/test_r1d_factory.py tests/test_r1d_diagnostics.py tests/test_unitree_r1d_tool.py -q

# R1D 诊断纯数据子包（记录 / 评估 / 写盘，不接触硬件）
conda run -n mujoco_tennis python -m pytest \
  tests/test_r1d_diagnostic_records.py tests/test_r1d_diagnostic_evaluation.py \
  tests/test_r1d_diagnostic_writing.py -q
```

离线端到端冒烟（不接触硬件）：

```bash
conda run -n mujoco_tennis python scripts/run_real_robot.py --mock --ball-speed 3
```

真机脚本（**仅现场授权后执行**，不得在开发机运行）：逐 API 验证见
[`scripts/tools/test_real_robot/README.md`](../../scripts/tools/test_real_robot/README.md)；
R1D 只读诊断见 [`scripts/tools/test_unitree_r1d.py`](../../scripts/tools/test_unitree_r1d.py)（read_only 缺省，仍需 G3 授权）。

## 相关文档

- 逐 API 真机验证与配置： [`scripts/tools/test_real_robot/README.md`](../../scripts/tools/test_real_robot/README.md)
- R1D×V12 使用/复现/限制： [`docs/r1d_v12_usage.md`](../../docs/r1d_v12_usage.md)
- 规划计算环境： [`src/ilqt/planning_env.py`](../ilqt/planning_env.py)
- 仿真链路索引： [`src/sim/README.md`](../sim/README.md)
- 模型与关节绑定： [`src/robot/README.md`](../robot/README.md)
- 带日期验收报告： [`docs/experiments/reports/2026-11-17-unitree-stage4.md`](../../docs/experiments/reports/2026-11-17-unitree-stage4.md)、
  [`2026-11-18-stage4-p1-fixes.md`](../../docs/experiments/reports/2026-11-18-stage4-p1-fixes.md)、
  [`2026-11-16-unitree-stage3.md`](../../docs/experiments/reports/2026-11-16-unitree-stage3.md)
