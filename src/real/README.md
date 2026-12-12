# src.real — 真机边界层

本包连接真实机器人（RM-65B 双臂 / Unitree R1-A7-D 单臂）与离线替身，**不含 MuJoCo
仿真**：规划计算仍由 `src/ilqt/planning_env.py` 的纯计算 MuJoCo 环境完成。包内按机体
分成两个互不依赖的子包，共享感知/计时/协议模块：

```
src/real/
├── rm65/          ← RM-65B 真机路径（位置控制、三层安全、轨迹重演）
├── r1d/           ← Unitree R1-A7-D 单臂驱动 + 分级验收（阶段 4，待实机验收）
│   └── diagnostics/   ← R1D 诊断纯数据层（证据快照/纯评估/写盘）
├── adaptive_timer.py, ball_sensor.py, ball_perceiver.py,
│   perception_adapter.py, resample_strategy.py, robot_arm_protocol.py   ← 共享层
└── <旧顶层模块>.py  ← 薄兼容 facade（同一对象转发，不承载第二份实现）
```

旧路径兼容语义见 [§兼容路径](#兼容路径)；两个机体子包的导航见
[rm65/README.md](rm65/README.md)、[r1d/README.md](r1d/README.md)。

## 任务 → 先读

| 任务/场景 | 先读 | 再深入 |
|---|---|---|
| RM-65B 真机部署、位置控制、异常排查 | [rm65/README.md](rm65/README.md) | [scripts/tools/test_real_robot/README.md](../../scripts/tools/test_real_robot/README.md) |
| 轨迹重演/回放真机执行 | [rm65/README.md](rm65/README.md) | [src/sim/artifacts/README.md](../sim/artifacts/README.md) |
| R1D 驱动、SDK 契约、只读诊断 | [r1d/README.md](r1d/README.md) | [docs/r1d_v12_usage.md](../../docs/r1d_v12_usage.md) |
| R1D 诊断证据/判定/写盘 | [r1d/diagnostics/README.md](r1d/diagnostics/README.md) | 源码 `src/real/r1d/diagnostics/` |
| R1D 分级验收（read_only/hold/点对点/停止/单/多关节） | [docs/unitree_real_acceptance.md](../../docs/unitree_real_acceptance.md) | [scripts/tools/test_unitree_robot/README.md](../../scripts/tools/test_unitree_robot/README.md) |
| 现场 4.9 只读 / 4.10 低速跟踪 | [现场待命规程](../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md) | 本文 [§安全红线](#安全红线先读) |
| 改共享感知/计时/机器人协议 | 本文 | 对应模块 docstring |

## 安全红线（先读）

| 红线 | 内容 | 违反后果 |
|---|---|---|
| G3 前不碰硬件（仅 R1D） | G3 实机只读通过前不连接硬件、不上电、不外发 DDS | 未授权实机操作 |
| G4 前不运动（仅 R1D） | G4 全部确认项冻结前禁止 `tracking` 等运动模式 | 未冻结参数驱动实机 |
| 未知值不代填 | 硬件数值未知一律显式 `null`，禁止示例/猜测/仿真值代填 | 伪造硬件事实 |
| 仿真值不是真机值 | 阶段 3 NPZ（`simulation_only=true`）与 `r1d_sim_runtime_*.yaml`（provisional）不得直接送真机 | 越权迁移 |
| SDK 只在部署主机 | 真实 SDK 仅 Ubuntu + `unitree_sdk2py@814556d1` + `cyclonedds==0.10.2`；Windows 仅 2026-11-16 批准的离线 IDL/CRC 例外 | 环境不一致 |
| 未验收不宣称能力 | 未实机验证的能力不得写“已验收/已具备”；离线耗时不得称实时 | 虚假验收 |
| 三层安全不可绕过 | 固件限制 / `SafetyMonitor` / 急停与硬件急停按钮 | 安全失效 |

RM65 真机按既有安全流程执行（`--limits-config configs/real_robot.yaml`、只读脚本前置、
首次 `--mock`、保守测试配置、急停在手边）；本包不新增、不取消任何工作流授权。
R1D 现场规程与本文都不构成实机授权。

## 共享层（与机体无关）

| 模块 | 职责 | 主要符号 |
|---|---|---|
| `adaptive_timer.py` | 真机/实时循环的自适应节拍 | `AdaptiveTimer` |
| `ball_sensor.py` | 球状态来源抽象与离线替身 | `BallSensor` / `SimulatedBallSensor` |
| `ball_perceiver.py` | 球观测 → 感知输入（门控驱动、设备时间戳映射、显式时刻查询） | `BallPerceiver` |
| `perception_adapter.py` | 可组合管线的感知适配（实现 `PerceptionComponent`） | `PerceptionAdapter` |
| `resample_strategy.py` | 轨迹重采样策略 | `ResampleStrategy` / `InterpolatingResampler` |
| `robot_arm_protocol.py` | 两套驱动共享的窄接口 | `RobotArmInterface` |

共享层不得 import `rm65`/`r1d`；机体子包可以复用共享层（由
`tests/test_real_package_contracts.py` 的静态依赖检查守护）。

共享感知合同：传感器样本时间戳是唯一时间事实来源，但"设备时域→回合时域"的映射
必须由调用方**显式声明**：`BallPerceiver` 构造参数 `device_time_offset`（设备时刻 +
offset = 回合时刻）与 `position_frame="world"` 缺省均为 None，未知映射时 `observe`
只记录设备时间/接收时刻、不初始化估计器、不送规划，`estimate_at` 返回 None 并以
`time_mapping_unknown`/`position_frame_unknown` 说明；模拟/在线入口各自显式声明
（`scripts/run_real_robot.py` 的模拟传感器声明 `device_time_offset=0.0,
position_frame="world"`）。同一时间戳的重复样本按 `sample_id` 去重、不重复消耗
噪声；`PerceptionAdapter` 提供 `observe(step, *, now)`（触发一次接纳）与
`get_ball_estimate(step, *, state_at)`（纯读，不推进后验），旧 `get_ball_state` 责任
已退出。未知时钟或未知外参不得默认有效：设备时间缺失时返回"不可用"而不是伪造速度/
缓存。`unavailable_reason` 只读转发（R3-03）：`sensor_not_running`/
`time_mapping_unknown` 等真实原因原样进入 timed 记录
（`timing_initial_estimate.unavailable_reason`），不猜映射、不改写为
`initial_estimate_requires_serving` 等可发球解决的统一文本。

程序化整回合 `RealRunner.run_episode` 把显式单调钟快照（`initial_ball_estimate` 与
`ball_state_at_offset=snapshot_now`）交给 `EpisodeRunner`，由本回合唯一 reset 后的
显式时刻查询决定是否合法 `no_ball`。R3 起同一次 `time.monotonic` 绑定为
`now_provider` 交给 runner，首快照与随后每个物理边界的 `observe`/查询都取该真实
时钟读数，不再用 `offset + n·dt` 伪造本次读取时刻（首规划期间到达的新样本按真实
时刻可被查询到）。`start()`/`_submit_replan()` 的 `PlanRequest` 携带
`ball_sample_id`/`ball_observed_at`/`ball_state_at`/`ball_source` 四标量，
`PlanResult` 与既有 plan attempt/accept 记录保留同名字段（见
[src/ilqt/README.md §异步重规划结果契约](../ilqt/README.md#异步重规划结果契约b4s10b-001b-002b-007b-008)），
只记录溯源、不改控制决策。该层只用 fake/离线替身验证，未接真实传感器。

## 机体子包与实验域

| 维度 | RM-65B（`rm65/`） | Unitree R1-A7-D（`r1d/`） |
|---|---|---|
| 实验域 | 现有 MPC/iLQR 真机验证路径（双臂、位置模式） | R1-A7-D 阶段 4 单臂驱动与分级验收（软件完成、待实机） |
| 装配入口 | `runner_factory.build_robot_arm(...)` | `r1d_factory.build_r1d_arm(...)`（构造不 connect） |
| 执行模式 | 位置控制角度指令 | SDK `unitree_hg` 35 槽 lowcmd / lowstate |
| 安全门槛 | 固件限制 + `SafetyMonitor` + 急停 | G3/G4 现场门槛 + 驱动看门狗 + 停止确认 |
| 产物 | 轨迹 NPZ、`ReplayResult`、metrics | `diagnostic_summary.json` + CSV/NPZ（旧 schema）；`r1d_acceptance_summary.json`（`r1d_acceptance_v1`，06/07 含 `checks["joint_tracking"]`） |
| 测试组 | 真机/轨迹 9 文件组 + 迁移/契约 | R1D 13 文件组 + 迁移/契约 + 新增验收/探测 |
| 现状 | 既有真机路径；数值以 `configs/real_robot*.yaml` 为准 | **软件层完成、G3/G4/G5 未启动，未实机验证** |

两个子包互不 import；左右臂（R1D left/right）各自维护自己的配置、槽位与场景事实，
不得互相代填。

## 验收工具链（已实现，仅离线/fake 验证）

R1D 分级验收工具链已实现并通过**离线/fake** 测试；**未接真实 SDK/硬件，G3/G4/G5 未启动**，
不得把软件通过当实机验收。CLI 参数以脚本 `--help` 为准，字段以 `r1d_acceptance_v1` 为准。

| 组成 | 入口 | 现状 |
|---|---|---|
| 验收用例库 | `src/real/r1d/acceptance.py`（`R1DAcceptanceConfig`、`run_r1d_acceptance`、`evaluate_acceptance`） | 已实现 6 用例；`evaluate_acceptance(..., joint_tracking=...)` 仅对 06/07 append-only |
| SDK 离线探测 | `src/real/r1d/sdk_probe.py`（`probe_r1d_sdk`） | 已实现；结论 `verified`/`unverifiable`/`fail`，`unverifiable` 不是通过 |
| 验收配置校验 | `src/real/r1d/diagnostics/acceptance_config.py` | 已实现（YAML 加载 + 纯校验，拒绝未冻结参数） |
| 配置模板 | `configs/robots/r1d_acceptance_template.yaml`（硬件相关值全 `null`） | 可加载；**待 G4 冻结**，不是可上机默认配置 |
| 分项 CLI | `scripts/tools/test_unitree_robot/`（`01_sdk_offline` … `07_multi_joint` + `summarize_attempts`） | 已实现（离线/fake）；顺序 01→02→07，运动项需显式使能与操作员确认 |
| 现场使用说明 | [docs/unitree_real_acceptance.md](../../docs/unitree_real_acceptance.md) | **待现场执行**说明，不是已运行报告 |

旧诊断入口 `scripts/tools/test_unitree_r1d.py` + `run_r1d_diagnostic` 保留，旧
`r1d_diagnostic_v1` schema 与字段语义不变；新验收证据是另一个 schema，不得混用。
验收只由现场操作员按冻结次数逐次启动，不实现无人值守 campaign；fake 与真实结果
分别标记，不得混合计为真机通过。

## 轨迹重演字段语义与真机重演

RM65 的真机轨迹重演（真机只能重演位置指令）字段语义、`ReplayConfig`/
`ReplayResult`（9 种 status）、`pre_motion` 预运动与校验顺序详见
[rm65/README.md §轨迹重演字段语义与真机重演](rm65/README.md#轨迹重演字段语义与真机重演)。

R1D 阶段 5 已实现**位置模式**的离线转换（5A）与限速重演工具（5B）：
`src/real/r1d/stage5_bundle.py`（V12 `position` 产物 → SHA256 自证 bundle，显式拒绝
`torque` 模式产物与非 active 命中；只放行 `position`）与
`src/real/r1d/trajectory_replay.py`（连接前重采样与全轨迹限位/步长预检 →
初始对齐/升余弦 `pre_motion`/主段/受限停止 → 证据写盘）；入口为
[`08_convert_v12_trajectory.py`](../../scripts/tools/test_unitree_robot/08_convert_v12_trajectory.py)
（离线，零硬件配置/零 SDK）与
[`09_trajectory_replay.py`](../../scripts/tools/test_unitree_robot/09_trajectory_replay.py)
（`--dry-run` 零连接；真实执行需 G4 冻结 + 操作员确认，退出码 0/1/2）。
`speed_factor<=1.0` 仅表示时间拉伸重演，**不声称原速复现**。

**状态：仅离线/fake 测试，未实机验证、G3/G4 未启动**，不得宣称实机能力；R1D
阶段 3 轨迹 NPZ（`simulation_only=true`）**仍不得**绕过阶段 5 转换直送真机。详见
[r1d/README.md §阶段 5 离线管线与红线](r1d/README.md#阶段-5-离线管线与红线) 与
[scripts/tools/test_unitree_robot/README.md](../../scripts/tools/test_unitree_robot/README.md)。

## 重演管线与三层速度防御

`TrajectoryRecorder.load → ResampledSource → TcpSpeedLimiter → RobotSink →
RobotInterface`；TCP 速度三层防御（固件 `max_tcp_speed` / `TcpSpeedLimiter` /
`SafetyMonitor`）与 `pre_motion` 细节见
[rm65/README.md §重演管线与三层速度防御](rm65/README.md#重演管线与三层速度防御)。

## 兼容路径

B1 结构迁移后，旧顶层路径（`src.real.config`、`src.real.robot_interface`、
`src.real.fake_robot`、`src.real.real_runner`、`src.real.runner_factory`、
`src.real.robot_executor`、`src.real.perception_adapter`、`src.real.safety_adapter`、
`src.real.safety_monitor`、`src.real.torque_to_position`、`src.real.trajectory_*`、
`src.real.replay_pipeline`，以及 `src.real.r1d_*`、`src.real.unitree_r1d_interface`、
`src.real.diagnostics`）全部是**薄 facade**：

- 只做**同一对象转发**（`is` 相同），禁止第二份实现；
- `src/real/diagnostics/` 是旧顶层路径 `src.real.diagnostics` 的兼容 facade 包（只按旧路径逐符号转发）；其 [diagnostics/README.md](diagnostics/README.md) 是 facade 包说明，实现与当前契约的单一事实来源见 [r1d/diagnostics/README.md](r1d/diagnostics/README.md)；
- 新代码优先 import 新包（`src.real.rm65.*` / `src.real.r1d.*`）；
- 历史 monkeypatch 兼容边（`rm65/runner_factory.py` 内对旧 facade 的两处函数内
  延迟 import）保留，不要搬进新包；
- `tests/test_real_package_contracts.py` 锁定依赖方向、facade 同一性、导入期无副作用
  与消费者白名单；`tests/test_real_rm65_migration.py` / `tests/test_real_r1d_migration.py`
  锁定迁移行为。

## 约束（本包不变量）

- 导入期不得加载 SDK/MuJoCo、不启动线程、不建 DDS 通道、不写文件。
- 依赖方向：`types ← 实现模块 ← facade`；`src/` 不得 import `scripts/`；`rm65` 与
  `r1d` 互不依赖；通用层不 import 机体包。
- 真机数值未知保持 `null`；配置分层以 `src/robot/README.md §配置分层与事实来源`
  为准；仿真临时值不得转述为真机权威值。
- 本包文档只维护“何时读/职责/入口/依赖/不变量/验证”；算法与实验数字指向各自单一
  事实来源，不在此复制。

## 验证入口

```bash
# RM65 真机/轨迹组
python -m pytest tests/test_robot_interface.py tests/test_fake_robot.py \
  tests/test_real_runner.py tests/test_torque_to_position.py \
  tests/test_trajectory_recorder.py tests/test_trajectory_source.py \
  tests/test_trajectory_sink.py tests/test_replay_trajectory.py \
  tests/test_v12_dump_trajectory.py

# R1D 领域组
python -m pytest tests/test_r1d_config.py tests/test_r1d_factory.py \
  tests/test_r1d_mapping.py tests/test_r1d_command_policy.py \
  tests/test_r1d_state_buffer.py tests/test_r1d_transport.py \
  tests/test_unitree_r1d_interface.py tests/test_unitree_r1d_tool.py \
  tests/test_r1d_diagnostics.py tests/test_r1d_diagnostic_records.py \
  tests/test_r1d_diagnostic_evaluation.py tests/test_r1d_diagnostic_writing.py \
  tests/test_r1d_diagnostic_logging_compat.py

# 迁移/包契约（含 test_r1d_acceptance*.py、test_r1d_sdk_probe.py）
python -m pytest tests/test_real_package_contracts.py \
  tests/test_real_rm65_migration.py tests/test_real_r1d_migration.py
```

质量门：`ruff check src/ tests/ scripts/`；`mypy src/`（不得新增基线错误）。
全量测试的前置（C++ 扩展、MuJoCo 动态库、`EPISODE_ASSESSMENT_LEGACY_BASE`）见根
[AGENTS.md §测试与验证入口](../../AGENTS.md#测试与验证入口)；真机脚本仅在现场授权后执行。

## 相关文档

- RM-65B 子包：[rm65/README.md](rm65/README.md)
- R1D 子包：[r1d/README.md](r1d/README.md)、[r1d/diagnostics/README.md](r1d/diagnostics/README.md)
- 现场验收说明（待现场执行）：[docs/unitree_real_acceptance.md](../../docs/unitree_real_acceptance.md)
- R1D 使用/复现/限制：[docs/r1d_v12_usage.md](../../docs/r1d_v12_usage.md)
- 现场待命规程：[2026-11-17-r1d-field-standby-protocol.md](../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)
- 真机逐 API 测试：[scripts/tools/test_real_robot/README.md](../../scripts/tools/test_real_robot/README.md)
- 可维护性治理：[docs/agent_maintainability_governance.md](../../docs/agent_maintainability_governance.md)
