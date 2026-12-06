# src.real.rm65 — RM-65B 机体子包（真机边界）

何时读：部署/维护 RM-65B 真机路径、位置控制、三层安全、轨迹重演、或排查
`run_real_robot.py` / `replay_trajectory.py` 的真机行为时。R1D 相关任务读
[../r1d/README.md](../r1d/README.md)；共享层（感知/计时/机器人协议）读
[../README.md](../README.md)。

本子包只承载 RM-65B（12 自由度双臂工业机械臂，位置模式角度指令）的真机边界实现，
**不含 MuJoCo 仿真**（规划计算在 `src/ilqt/planning_env.py`），也不依赖
`src.real.r1d`。旧顶层路径（`src.real.config`、`src.real.robot_interface`、
`src.real.real_runner` 等）保留为薄兼容 facade，见 [§兼容路径](#兼容路径)。

## 任务 → 入口

| 任务 | 入口 | 说明 |
|---|---|---|
| 装配机械臂驱动 | `runner_factory.build_robot_arm(config, *, profile, mock, init_q, binding=None)` | 只构造对象，不 `connect`；`mock=True` 返回 `FakeRobot`，否则返回 `RobotInterface`；参数不合法在构造前抛 `ValueError` |
| 真机主 CLI | `scripts/run_real_robot.py` | 由 `RealRunner.start()/step()/stop()` 驱动；首次先 `--mock` 端到端，再按现场规程低速上机 |
| 程序化整回合 | `RealRunner.run_episode(max_steps=500)` | 组装 `MPCController`（位置模式、`async_mode=False`）+ `PerceptionAdapter` + `SafetyAdapter` + `RobotExecutor`；`finally` 停传感器/断连 |
| 轨迹重演 | `scripts/replay_trajectory.py` → `replay_pipeline.run_replay(ReplayConfig)` | **默认连接真机**；离线验证/流程演练必须显式加 `--mock`（`FakeRobot`） |
| 预运动到轨迹起点 | `replay_pipeline.pre_motion(...)` | 仅 `run_replay` 内部使用，见 [§重演管线与三层速度防御](#重演管线与三层速度防御) |
| 记录执行轨迹 | `trajectory_recorder.TrajectoryRecorder` + `on_executed_hooks` | 记录 `q_desired/q_actual/timestamp/tcp_pos/ball_pos/u`；`load()` 兼容旧 pickle |
| 真机逐 API 验证 | [`scripts/tools/test_real_robot/`](../../../scripts/tools/test_real_robot/README.md) | 首次先 01–03 只读脚本；运动脚本急停按钮在手边 |

## 模块职责（15 个实现模块）

| 模块 | 职责 |
|---|---|
| `config.py` | `RealRobotConfig`（真机配置：限位、TCP 速度、扭矩、碰撞/奇异检查等）；配置来自 `configs/real_robot.yaml`（生产）与 `configs/real_robot_test.yaml`（保守测试） |
| `robot_interface.py` | `RobotInterface`：RM65 SDK 连接、安全参数配置、`send_joint_command`、慢停/急停 |
| `fake_robot.py` | `FakeRobot`：与 `RobotInterface` 同协议的离线替身（`--mock` 路径） |
| `robot_arm_protocol.py`（顶层共享） | `RobotArmInterface` Protocol：两套驱动共享的窄接口 |
| `safety_monitor.py` | `SafetyMonitor`：每 tick 关节位置/速度/TCP 速度检查，触发安全停止 |
| `runner_factory.py` | `build_robot_arm`、`validate_rm65_profile`、`build_robot_limits`、`build_real_robot_mpc_config` 等装配入口 |
| `real_runner.py` | `RealRunner`：真机回合生命周期（见下） |
| `robot_executor.py` | `RobotExecutor`：把规划结果变成关节指令的执行组件 |
| `perception_adapter.py` | `PerceptionAdapter`：`BallSensor → BallPerceiver` 的管线适配 |
| `safety_adapter.py` | `SafetyAdapter`：把 `SafetyMonitor` 接入可组合管线 |
| `torque_to_position.py` | 力矩轨迹 → 位置指令转换（仅位置模式真机可执行） |
| `trajectory_types.py` / `trajectory_safety.py` | 重演轨迹容器与安全检查 |
| `trajectory_recorder.py` | 执行期轨迹记录器 |
| `trajectory_source.py` | `ResampledSource` 等轨迹源（含顶层 `resample_strategy` 复用） |
| `trajectory_sink.py` | `TcpSpeedLimiter`、`RobotSink` 等轨迹汇 |
| `replay_pipeline.py` | `ReplayConfig` / `ReplayResult` / `pre_motion` / `run_replay` |

## RealRunner 生命周期

- `start()`：连接机器人 → 启动球传感器 → 启动 `AsyncReplanner` 线程 → 经
  `PerceptionAdapter.observe(now=单调钟)` 接纳设备样本并 `get_ball_estimate` 读初始球/
  臂状态（不可用即按原语义 `ball_unreachable=True` 结束，不伪造缓存/零速度）→ 计算
  期望击打速度 → 同步首帧规划。
- `step()`：`AdaptiveTimer` 节奏 → 每步先 `observe` 再读球/臂估计（当前估计不可用时
  不生成新规划请求；历史后验仅作诊断，不伪造新样本/缓存提交）→ 应用异步规划结果 →
  `SafetyMonitor.is_safe()`
  （含 TCP 速度）→ 不安全则 `slow_stop` 并结束 → 否则
  `send_joint_command(q_desired)`。设备时间戳是感知时间的唯一来源，未知时钟/外参
  不默认有效；该层仅 fake/离线验证，未接真实传感器。
- `stop()`：停 replan 线程 → 停球传感器 → 断连；返回 metrics：
  `total_steps` / `safe_steps` / `ball_unreachable` / `safety_failed` / `done` /
  `replan_submit_count` / `replan_complete_count`（不含 `stop_reason`）。
- `run_episode()`：程序化整回合；先以显式单调钟 `snapshot_now` 接纳样本并查询
  首估计，把 `initial_ball_estimate` 与 `ball_state_at_offset=snapshot_now` 交给
  `EpisodeRunner`；预热可交付时本回合不再 reset，否则由 runner 唯一 reset 后按
  显式时刻判定合法 `no_ball`。R3 起同一次 `time.monotonic` 作为 `now_provider`
  交给 `EpisodeRunner`，首快照与随后每个物理边界的 `observe`/查询同源（不再用
  `offset + n·dt` 伪造读取时刻）；`PerceptionAdapter` 只读转发
  `unavailable_reason`，`sensor_not_running`/`time_mapping_unknown` 等真实原因
  原样进入 metrics。metrics 含 `stop_reason ∈
  {mpc_done, max_steps, no_ball, unsafe}` 与首估计四溯源
  （`ball_sample_id`/`observed_at`/`state_at`/`source`）。当前产品调用者只有
  `tests/test_real_runner.py`（R3 用例断言逐边界真实时刻与真实原因转发），不是
  主 CLI 路径。

真机路径统一为**位置控制**（角度指令）；规划仍用 `src/ilqt/planning_env.py` 的纯计算
MuJoCo 环境。两条执行路径（主 CLI / 程序化整回合）共用 `PlanningEnv`、`RobotLimits`、
`SafetyMonitor`，都不使用规划侧 `PredictiveSafetyFilter`。

## 三层安全架构

| 层 | 机制 | 说明 |
|---|---|---|
| Layer 1：控制器固件 | `RobotInterface.connect()` 配置 `rm_set_collision_state` / `rm_set_self_collision_enable` / `rm_set_controller_torque_limit` / `rm_set_arm_max_line_speed` | 固件侧碰撞/扭矩/线速度限制 |
| Layer 2：`SafetyMonitor` | 每 tick 检查关节位置/速度/TCP 速度 | 越界触发 `slow_stop` / `emergency_stop` |
| Layer 3：停止 | `rm_set_arm_slow_stop`（可恢复）/ `rm_set_arm_stop`（急停，通常需重新上电）/ 硬件急停按钮 | 软件停止不承诺替代硬件急停 |

安全约束：真机限位以 `configs/real_robot.yaml` 为准；真机部署 `max_tcp_speed=1.0`
（仿真默认 1.8，不得混用）；首次上机先用 `configs/real_robot_test.yaml` 保守参数并
`--mock` 走通流程，再按现场规程逐步提速；急停后通常需要重新上电，恢复流程按现场
规程执行，不得由 agent 自动尝试。

## 轨迹重演字段语义与真机重演

`ReplayTrajectory` 关键字段：

- `q_desired`：仅位置模式下的弧度目标（力矩模式记录为空 `(0, 6)`）；真机只能重演
  位置指令。
- `u`：规划侧安全滤波后的控制指令（真机不直接下发）。
- `q_actual`：仿真实际轨迹；`--use-actual` 时替代 `q_desired`，超限且未
  `--force-mode` → `status=limit_violation`。
- `timestamps` / `dt`；`init_q` / `init_q_left`（重演前预运动目标）；
  `tcp_pos` / `ball_pos` / `hit_step`（`-1` 表示未击中）；`metadata`（含
  `is_position_mode` 等）。

`ReplayConfig` 关键参数：`speed`（默认 0.1，必须 ≤ 1.0，仅减速）、
`use_actual`（默认 True，推荐）、`mock`（默认 False）、`pre_motion_duration`
（默认 10.0 s）、`max_tcp_speed`（默认 0.0=不额外限制）、`force_mode`（危险，
跳过控制模式检查）、`config_path`（默认 `configs/real_robot.yaml`）。

`run_replay` 校验顺序：加载 `RealRobotConfig` → 加载轨迹 → 位置模式判定
（`control_mode_mismatch`）→ `--use-actual` 但 `q_actual` 空（`empty_q_actual`）→
0 步（`empty`，非失败）→ 非 `use_actual` 且 `q_desired` 空（`empty_q_desired`）。
`ReplayResult.status` 完整取值：`ok` / `empty` / `control_mode_mismatch` /
`empty_q_actual` / `empty_q_desired` / `connect_failed` / `pre_motion_aborted` /
`limit_violation` / `safety_abort`；`success = status in {ok, empty}`。

## 重演管线与三层速度防御

管线：`TrajectoryRecorder.load` → `ResampledSource`（`speed`）→ `TcpSpeedLimiter`
（`max_tcp_speed > 0` 时临时收紧并恢复固件限速）→ `RobotSink`（每步安全检查）→
`RobotInterface`。

TCP 速度三层防御：①固件 `config.max_tcp_speed`；②`TcpSpeedLimiter` 逐帧收紧；
③`SafetyMonitor`（`RobotSink.send` 内的雅可比 TCP 速度检查）。

`pre_motion(robot, traj, duration_s=10.0, rate_hz=100.0, max_qdot_deg_s=180.0)`：
读当前角与 `init_q` 差值，`< 0.5°` 跳过、`> 30°` 需人工确认；最小安全时长
`1.875 × max_delta / max_qdot`；五次多项式多步插值，轮询到位容差 `1.0°`、最终
`< 2.0°`。`rm_set_arm_max_line_speed` 对单点 `rm_movej_follow` 无效，因此手动插值；
预运动不叠加 `TcpSpeedLimiter`；J6 ±180° 用 `atan2(sin, cos)` 处理。

## 约束（本子包不变量）

- 仅位置控制；未知硬件值保持显式 `null`，不代填。
- 导入期不得加载模型/启动仿真/写文件/连接硬件；`src/` 不得 import `scripts/`。
- 依赖方向：`types ← 实现模块 ← facade`；`rm65` 不 import `r1d`，通用层不 import
  机体包（由 `tests/test_real_package_contracts.py` 守护）。
- 仿真临时值（`provisional`）不得写进真机配置或真机报告；历史数字带日期/平台引用。

## 测试入口

```bash
# 核心真机/轨迹组
python -m pytest tests/test_robot_interface.py tests/test_fake_robot.py \
  tests/test_real_runner.py tests/test_torque_to_position.py \
  tests/test_trajectory_recorder.py tests/test_trajectory_source.py \
  tests/test_trajectory_sink.py tests/test_replay_trajectory.py \
  tests/test_v12_dump_trajectory.py

# 迁移与包契约
python -m pytest tests/test_real_rm65_migration.py tests/test_real_package_contracts.py
```

质量门：`ruff check src/ tests/ scripts/`；`mypy src/`（基线错误数见根 AGENTS 与
`docs/agent_maintainability_governance.md`，不得新增）。

## 兼容路径

旧顶层模块（`src.real.config`、`src.real.robot_interface`、`src.real.fake_robot`、
`src.real.real_runner`、`src.real.runner_factory`、`src.real.robot_executor`、
`src.real.perception_adapter`、`src.real.safety_adapter`、`src.real.safety_monitor`、
`src.real.torque_to_position`、`src.real.trajectory_*`、`src.real.replay_pipeline` 等）
均为本文实现的薄 facade，**同一对象转发**（`is` 相同），不承载第二份实现；新代码优先
import `src.real.rm65.*`。历史 monkeypatch 兼容边（`runner_factory` 内对旧 facade 的
函数内延迟 import）保留在既有位置，不要搬到新包内。

## 相关文档

- 真机边界层总览与共享层：[../README.md](../README.md)
- R1D 机体子包：[../r1d/README.md](../r1d/README.md)
- R1D×V12 使用/复现/限制：[docs/r1d_v12_usage.md](../../../docs/r1d_v12_usage.md)
- 真机逐 API 测试：[scripts/tools/test_real_robot/README.md](../../../scripts/tools/test_real_robot/README.md)
