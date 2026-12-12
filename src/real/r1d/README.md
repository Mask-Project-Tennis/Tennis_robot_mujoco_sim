# src.real.r1d — Unitree R1-A7-D 机体子包（阶段 4，待实机验收）

何时读：维护/扩展 R1-A7-D 单臂驱动、SDK 契约、只读诊断、分级验收工具，或准备
现场 4.9/4.10 任务时。RM-65B 任务读 [../rm65/README.md](../rm65/README.md)；共享层
读 [../README.md](../README.md)；诊断纯数据层读 [diagnostics/README.md](diagnostics/README.md)。
现场执行说明（待现场执行，不是已运行报告）见
[docs/unitree_real_acceptance.md](../../../docs/unitree_real_acceptance.md)。

本子包只承载 Unitree R1-A7-D（单侧 7 自由度）的驱动与验收工具，**不含 MuJoCo 仿真**；
不依赖 `src.real.rm65`。旧顶层路径（`src.real.r1d_config`、`src.real.r1d_factory`、
`src.real.unitree_r1d_interface`、`src.real.diagnostics` 等）保留薄兼容 facade
（同一对象转发），见 [§兼容路径](#兼容路径)。

## 状态与红线（先读）

- **软件层完成、待实机验收**：G3 实机只读 / G4 运动前冻结 / G5 实机验收均**未启动**。
- **G3 前不连接硬件、不上电、不外发 DDS**；**G4 全部确认项冻结前禁止 tracking 运动**。
  红线只在 R1-A7-D 作用域生效，不适用于 RM65。
- 现场规程（4.9 只读核对 / 4.10 低速跟踪）：[docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md](../../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)。
  该规程与本文都不构成实机授权；连接/上电/接管/运动须经现场人员与主代理逐项确认。
- 文档分层：本文是**待现场执行说明**，禁止把计划写成“已通过”，禁止虚构实测数字；
  历史仿真结果带日期/平台引用（见根 AGENTS“历史与验收状态记录”）。

## 任务 → 入口

| 任务 | 入口 | 说明 |
|---|---|---|
| 构造单臂驱动 | `r1d_factory.build_r1d_arm(profile, config, *, acquire_timeout_s, transport=None, clock=time.monotonic, slot_policies=None, expected_mode_machine=None, command_timeout_s=None, stop_sequence_frames=1, stop_confirm_dq_threshold=None, join_timeout_s=5.0, switcher_timeout_s=None, release_retry_interval_s=None, state_queue_len=None)` | 只构造对象，**不 connect / 不 acquire / 不 publish**；`acquire_timeout_s` 必填显式；`transport` 注入 fake 走零 SDK 路径；注入 `clock` 须与诊断共享同一时基 |
| 加载/校验硬件配置 | `r1d_config.load_r1d_hardware_config`、`validate_r1d_hardware_config(config, profile, *, purpose)` | `purpose ∈ {offline, read_only, motion}` 梯度见 [§配置分层与门槛](#配置分层与门槛) |
| 只读/低速诊断（旧入口） | `r1d_diagnostics.run_r1d_diagnostic(arm, config, output_dir, *, clock=None, wait_until=None)` | 产物 `diagnostic_summary.json` + 3 CSV + NPZ；read_only 不 activate/不 send |
| 现场诊断 CLI（旧入口） | `scripts/tools/test_unitree_r1d.py` | 四基础强制参数 + `--mode read_only`（缺省）/`tracking`；退出码 0/1/2 |
| 分级验收（新） | `r1d/acceptance.py::run_r1d_acceptance(arm, config, output_dir, *, clock=None, wait_until=None)` + `R1DAcceptanceConfig`（含 `joint_sequence_mode`） | 已实现 6 用例：read_only/hold/point_to_point/stop/single_joint/multi_joint；single_joint 支持 `point_to_point`（升余弦）与 `wave`（连续正弦）；`arm` 必须 CLOSED，一次尝试拥有连接到清理完整生命周期；产物 schema `r1d_acceptance_v1`；`provenance.evidence_kind` 三态（`real_sdk`/`fake`/`unknown`）与 `installed_sdk_version` 区分期望/实际 SDK；运动前完整映射轨迹预检（位置限位 + 帧间速度）；`stop` 按冻结时长采样；provenance 另记协议 manifest 哈希与驱动实际生效参数；公开入口在连接/接管前核对
配置↔驱动身份（`acceptance_identity()`：side/关节名顺序/控制周期/冻结校准）；基础
`point_to_point` 冻结增量非零时用实际响应比（≥0.5）判运动/方向；**仅离线/fake 验证，
未实机** |
| SDK 离线探测（新） | `r1d/sdk_probe.py::probe_r1d_sdk(output_dir)` | 已实现：只查已安装 SDK/版本/IDL/CRC/接口，不安装依赖、不建 DDS 通道；输出 `r1d_sdk_probe.json`；缺失/错版本=`unverifiable`（不是通过），`machine_acceptance` 恒 `false` |
| 验收配置加载/纯校验（新） | `r1d/diagnostics/acceptance_config.py` | 已实现：模板 YAML 加载与纯校验（`build_r1d_acceptance_config`）；控制周期仅取硬件 `timing.control_period_s`；模板硬件值全 `null`，不是可上机默认配置 |
| 分项现场脚本（新） | `scripts/tools/test_unitree_robot/`（`01_sdk_offline` … `07_multi_joint` + `summarize_attempts`） | 已实现（离线/fake）；顺序 01→02→07，运动项需 `--enable-motion`+摘要+操作员确认；见 [脚本 README](../../../scripts/tools/test_unitree_robot/README.md) 与 [docs/unitree_real_acceptance.md](../../../docs/unitree_real_acceptance.md) |
| 阶段 5A 离线转换（新） | `stage5_bundle.convert_v12_episode_to_bundle` / `write_r1d_replay_bundle` / `load_r1d_replay_bundle` | 受控 V12 `position` 产物 → SHA256 自证重演 bundle（只放行 `position`，显式拒绝 `torque`/legacy/非 active 命中；写盘原子 + 自校验）；CLI `scripts/tools/test_unitree_robot/08_convert_v12_trajectory.py`（退出码 0/2，零硬件配置/零 SDK） |
| 阶段 5B 限速重演（新） | `trajectory_replay.plan_r1d_replay_trajectory` / `run_r1d_trajectory_replay` | 连接前重采样与全轨迹限位/步长预检（`R1DTrajectoryPrecheckError`）、初始对齐/升余弦 `pre_motion`/受限停止、写盘 `r1d_replay_summary.json`；CLI `09_trajectory_replay.py`（`--dry-run` 零连接；真实执行 0/1/2）；**仅离线/fake，未实机** |

## 模块职责

| 模块 | 职责 |
|---|---|
| `r1d_types.py` | 35 槽 SDK 帧类型、不可变帧、槽位常量（`R1D_SLOT_COUNT`） |
| `r1d_config.py` | 机器人/硬件配置加载、`purpose` 门槛校验（`offline`/`read_only`/`motion`） |
| `r1d_command_policy.py` | 全机 35 槽命令策略：非目标槽保持、目标槽命令、停止帧 |
| `r1d_mapping.py` | 模型序 ↔ SDK 槽位映射；`q_sdk = sign·q_model + offset` |
| `r1d_state_buffer.py` | 状态缓存：会话隔离、序号单调、快照不可变 |
| `r1d_transport.py` | DDS 传输：SDK 懒加载、IDL/CRC 打包、`rt/lowcmd` 发布 / `rt/lowstate` 订阅、close 幂等 |
| `unitree_r1d_interface.py` | `UnitreeR1DInterface`：控制权获取/释放、看门狗、停止流程、逐 tick 发布；正式状态读取入口 `get_state_frame()`（raw 35 槽只读）与 `get_arm_state_with_frame()`（同帧 model 14 维+原帧；FAULT 下仅证据读取开放，控制读取与发令限制不变） |
| `r1d_factory.py` | `build_r1d_arm`：注入面与默认值（构造不 connect） |
| `r1d_diagnostics.py` | 诊断配置、执行器、采集、cleanup/wait/stop、外部 Git/UTC 来源、旧公共导出；保留旧单关节波形契约 |
| `diagnostics/` | 纯数据层（证据快照 / 纯评估 / 摘要与写盘），见 [diagnostics/README.md](diagnostics/README.md) |
| `stage5_bundle.py`（新） | 阶段 5A：V12 `position` 产物 → 自证重演 bundle（`r1d_replay_bundle.json`/`.npz`）；`convert_v12_episode_to_bundle`（实际状态 X 或 desired=首状态+U）、`write_r1d_replay_bundle`（原子写 + 完整自校验）、`load_r1d_replay_bundle`（JSON/NPZ 字节 SHA256 精确比对）；未转换/legacy/非 active 命中以带 `reason_code` 异常拒绝 |
| `trajectory_replay.py`（新） | 阶段 5B：`plan_r1d_replay_trajectory`（按 `speed_factor` 时间拉伸重采样 + 连接前全轨迹限位/步长/初始偏差预检）、`run_r1d_trajectory_replay`（连接前拒绝不建目录不连接；执行初始对齐/pre_motion/主段/受限停止并写证据）；摘要 schema `r1d_trajectory_replay_v1` |
| `diagnostics/replay_config.py`（新） | 重演模板加载与纯校验；`build_r1d_trajectory_replay_config` 合并模板 + hardware + profile 为只读配置；控制周期唯一来源 hardware `timing.control_period_s`（模板出现控制周期键即拒绝）；不 import 驱动/SDK/MuJoCo |
| `diagnostics/replay_evaluation.py`（新） | 重演纯评估与 `r1d_trajectory_replay_v1` 摘要组装；零 I/O/零时钟/零驱动，复用 `evaluation.py` 的发布间隔/跟踪误差/停止指标函数（同一公式，不复制） |
| `acceptance.py`（新） | 分级验收用例库：6 用例、CLOSED 驱动单次生命周期、SDK 事件采集、证据快照→纯判定→写盘；`evaluate_acceptance(..., joint_tracking=...)` 仅对 single/multi append-only |
| `sdk_probe.py`（新） | SDK 离线能力探测（不建 DDS 通道）：11 个 `checks`（类/方法级接口 + `dependency_cyclonedds_spec` 与协议 manifest pin 比对），结论 `verified`/`unverifiable`/`fail`；DDS 版本不匹配 → `fail`，不可核实 → `unverifiable` |
| `diagnostics/acceptance_config.py`（新） | 验收模板加载与纯校验（YAML → `R1DAcceptanceConfig`），拒绝未冻结/非法参数 |
| `diagnostics/reevaluation.py`（新） | 纯证据重评估：只读 attempt 的 CSV/NPZ + summary config 回显，重建记录并重算判定（`evaluate_acceptance_artifacts`）；与在线判定共用 `diagnostics/evaluation.py` 的纯函数，`evaluation.py` 本身保持无 I/O；对“明确未执行运动”的
运动前失败可在缺相位证据时重建 fail（`motion_executed=false`），运动后缺证据仍 unverifiable |

## 配置分层与门槛

| 文件 | 作用 | 现状 |
|---|---|---|
| `configs/robots/r1d_left.yaml` / `r1d_right.yaml` | 机器人描述（7 关节名/顺序，模型模板） | 可离线使用 |
| `configs/robots/r1d_hardware_left.yaml` / `r1d_hardware_right.yaml` | 硬件数值载体（通信、关节槽位、校准、限位、时序） | 硬件相关值全 `null`，待 G4 冻结 |
| `configs/robots/r1d_protocol_manifest.yaml` | 协议唯一事实来源（话题/IDL/CRC/控制权生命周期/open_questions） | 已冻结；`open_questions` 待 G4 问询 |
| `configs/robots/r1d_acceptance_template.yaml`（新） | 验收用例配置模板 | 已实现加载；`case`/`side`/`joint_names` 与硬件数值 `null`，**待 G4 冻结**，不是可上机默认配置 |
| `configs/robots/r1d_replay_template.yaml`（新） | 阶段 5B 重演模板（`speed_factor`/采样周期/初始偏差/阈值/冻结来源；不拥有控制周期） | 已实现加载；`side`/`joint_names` 与硬件相关值全 `null`，**待 G4 冻结**，不是可上机默认配置 |

`validate_r1d_hardware_config` 的 `purpose` 梯度（以源码为准）：

- `offline`：基础一致性（`robot_id`、`ndof=7`、side 前缀、`joint_slots` 与 profile 集合相等）。
- `read_only`：另需 `communication.network_interface` 非 `null` + `timing.state_timeout_s`
  正有限（不强制 `layout_verified`；首轮只读采集允许 `false`）。
- `motion`：另需 `layout_verified: true`、`calibration.verified: true` 且
  `joint_signs`/`joint_offsets_rad` 非 `null`、`limits.verified: true`、`timing` 三字段正有限。

未知项保持 `null`，禁止用示例值/仿真值代填；诊断时长取硬件配置
`timing.diagnostic_duration_s`，控制周期取 `timing.control_period_s`（不另设 CLI 覆盖，
未冻结时退出码 2）。

## 阶段 5 离线管线与红线

阶段 5 把阶段 3 的**位置模式**仿真轨迹转成可自证的 bundle，并在真机上做**限速**
重演；它不改变阶段 4 的红线，也不新增任何硬件授权。

- **5A 离线转换**（`stage5_bundle.py` + `08_convert_v12_trajectory.py`）：一键放行
  `position` 受控产物，显式拒绝 `torque`、未提交/legacy、非 active 命中；bundle 自带
  provenance（源输入/代码 SHA）并对 JSON/NPZ 做 SHA256 自证，写盘后立即用
  `load_r1d_replay_bundle` 复验。CLI 零硬件配置依赖、零 SDK 导入、不连接设备、只写
  bundle 输出目录，退出码只用 `0`/`2`。
- **5B 限速重演**（`trajectory_replay.py` + `09_trajectory_replay.py`）：先做连接前
  重采样（`speed_factor<=1.0`，只表示时间拉伸，不声称原速复现）、全轨迹限位/步长与
  初始偏差预检；`R1DTrajectoryPrecheckError` 等任何连接前拒绝都以退出码 `2` 退出，
  **零连接、零 attempt 目录**。预检通过后经操作员确认（`--enable-motion` 必需，
  `--yes` 或 TTY 交互）才连接；执行含初始对齐、升余弦 `pre_motion`、主段与受限停止，
  每次尝试写独立 attempt 目录（6 个共享原始产物 + `r1d_replay_summary.json`）。
- `--dry-run` 只打印连接前摘要，**不需要** `--enable-motion`，零连接、零 attempt
  目录、不构造驱动、不导入真实 SDK。
- **状态：仅离线/fake 测试，未实机验证，G3/G4/G5 未启动**；阶段 3 NPZ
  （`simulation_only=true`）不得绕过 5A 转换直送真机。入口说明见
  [scripts/tools/test_unitree_robot/README.md](../../../scripts/tools/test_unitree_robot/README.md)，
  纯评估/配置见 [diagnostics/README.md](diagnostics/README.md)。

## 协议事实（来自 manifest 与 G1 契约报告）

- `unitree_hg` 的 `LowCmd_` 为 **35 槽**；左臂槽位 15–21、右臂 22–28。
- 发布 `rt/lowcmd`、订阅 `rt/lowstate`；非标准 CRC32（多项式 `0x04C11DB7`、初值
  `0xFFFFFFFF`、无最终异或）。
- `serialized_length_note`：1004/2092 只是 CRC 打包结构看起来像长度，**不承诺**原生
  `serialize()` 的字节布局。
- `mode_machine` 枚举值、lowcmd 停发/失联行为、`ReleaseMode` 后的恢复路径仍为
  `null`/问询清单（Q1、Q2、Q4；见
  [G1 报告 §7](../../../docs/experiments/reports/2026-11-16-r1d-sdk-control-contract.md)）。
- 位置语义：`q_sdk = sign·q_model + offset`（模型序 = `profile.active_joint_names`），
  速度 `dq_model = sign·dq_sdk`；`dq`/`tau` 恒 0（除显式槽位策略），不搬仿真重力补偿。
- 停止语义：有限停止帧序列 + 反馈确认；未确认 → `FAULT` 终态，不主动退权
  （机载恢复机制未公开）。停止/释放**不得声称已恢复厂商原模式**——恢复方式待 G4 Q4 冻结。

## 诊断与验收产物

- 旧诊断 schema（保留）：`diagnostic_summary.json`（`verdict ∈ {pass, fail, aborted}`、
  `reasons`、`publish_metrics`、`tracking_metrics`、`stop`、`provenance`）+
  `diagnostic_publish_records.csv` / `diagnostic_samples.csv` / `diagnostic_send_log.csv` +
  `diagnostic_raw.npz`；read_only 下 publish/send 表必须为空。发送记录自 S3 起写
  `r1d_records_v2`：send CSV 用 `call_started_at/call_returned_at`，NPZ 以
  `send_call_started_at`/`send_call_returned_at` 取代 `send_accepted_at`，两类摘要
  根键与 NPZ 均带 `records_format`；未知/非有限/逆序调用时刻在任何写盘 IO 前统一拒绝。
- 新验收 schema（已实现，仅离线/fake 验证）：`r1d_acceptance_summary.json`
  （`r1d_acceptance_v1`）；每次尝试独立目录 `<UTC>-<case>-<side>`，已存在拒绝覆盖；
  记录 code SHA/dirty、SDK/部署环境、机体/side、模板与硬件配置哈希、运行参数、原始
  SDK 事件、项目发布与反馈、指标、停止证据、fail/aborted 原因；`provenance` 的
  `evidence_kind` 由传输**实例**声明（无注入的真实 `SdkR1DTransport` 为 `"real_sdk"`；
  注入 `bundle=` 的同一类实例为 `"fake"`，杜绝替身被汇总成实机），未声明即 `"unknown"`。`checks` 键
  `case/side/thresholds/sdk_evidence/sample_coverage/position_reached/stop_confirmation`；
  仅 `single_joint`/`multi_joint` 末尾追加 `checks["joint_tracking"]`（append-only，
  含逐关节相位/覆盖/配对/RMS 等；全文见
  [docs/unitree_real_acceptance.md §7](../../../docs/unitree_real_acceptance.md#7-产物与汇总读取)）。
- 纯证据重评估（已实现）：`from src.real.r1d.diagnostics.reevaluation import
  evaluate_acceptance_artifacts`；只读 attempt 产物重算 `verdict/reasons/checks`，
  与 summary 对比（`matches_summary/differences/unverifiable`），用于“raw 与 verdict
  对应”的离线复核。
- 汇总读取（`summarize_attempts`，已实现）：只读列出全部 attempt（不写 attempt、不覆盖
  原件、不筛选最好结果），报告计划/实际次数、失败/中止/无效/缺失；以任一原始产物
  识别 attempt（缺 summary 的中断尝试计 `invalid`+`incomplete`，不得漏报）；必要来源
  身份（case/side/两个 sha/code_sha/sdk_version/evidence_kind）缺失即无效；三态分类
  `real`/`fake`/`unclassified`——只有 `provenance.evidence_kind=="real_sdk"`、SDK
  证据自洽（`evidence.sdk_evidence_available` 与观测计数一致）且
  `provenance.installed_sdk_version` 非空（实际安装 SDK 的证据）才算 `real`，其余
  （缺失/`unknown`/证据不可用）为 `unclassified`，不得计为真机通过；`attempt_meta.json`
  的显式 fake/offline 标记只作 fake 补充证据。模板/硬件 sha 与 `side` 按 case 分组
  校验（同一 case 内一致，跨 case 允许不同并逐 case 写入 `cases`）；`--json` schema
  `r1d_acceptance_attempts_summary_v1`；退出码 0/1/2。

## 约束（本子包不变量）

- 导入期不得加载 SDK/MuJoCo、不启动线程、不建 DDS 通道、不写文件。
- 真实 SDK 仅在部署主机使用：Ubuntu + `unitree_sdk2py@814556d1` + `cyclonedds==0.10.2`；
  Windows 只有 2026-11-16 用户批准的离线安装例外（`-e . --no-deps` + cyclonedds 11.1.0，
  仅用于离线 IDL/CRC 向量），不得用于实机。
- 500 Hz 可达成性未在部署主机实测（Q9），不得预承诺；`max_tcp_speed` 等数值以现场冻结为准。
- 左右臂各自维护自己的配置/槽位/场景事实，不得互相代填。
- 只在 R1D 作用域解除 G3/G4 的授权不存在；本文不新增、不取消任何工作流授权。

## 测试入口

```bash
# R1D 领域组（离线，不接触硬件）
python -m pytest tests/test_r1d_config.py tests/test_r1d_factory.py \
  tests/test_r1d_mapping.py tests/test_r1d_command_policy.py \
  tests/test_r1d_state_buffer.py tests/test_r1d_transport.py \
  tests/test_unitree_r1d_interface.py tests/test_unitree_r1d_tool.py \
  tests/test_r1d_diagnostics.py tests/test_r1d_diagnostic_records.py \
  tests/test_r1d_diagnostic_evaluation.py tests/test_r1d_diagnostic_writing.py \
  tests/test_r1d_diagnostic_logging_compat.py

# 新增（已实现，离线/fake）：验收/探测/工具/包契约
python -m pytest tests/test_r1d_acceptance.py tests/test_r1d_acceptance_tools.py \
  tests/test_r1d_sdk_probe.py tests/test_real_package_contracts.py

# 阶段 5（离线/fake，不接触硬件）：5A bundle / 5B 重演 / 纯诊断 / 08·09 CLI
python -m pytest tests/test_r1d_stage5_bundle.py tests/test_r1d_replay_diagnostics.py \
  tests/test_r1d_trajectory_replay.py tests/test_r1d_stage5_tools.py
```

`tests/test_r1d_sdk_serialization.py` 需要已批准 SDK 版本离线环境；缺失时如实记
“未验证”，不得以 skip 冒充完成。

## 兼容路径

旧顶层模块（`src.real.r1d_types`、`src.real.r1d_mapping`、`src.real.r1d_config`、
`src.real.r1d_command_policy`、`src.real.r1d_state_buffer`、`src.real.r1d_transport`、
`src.real.unitree_r1d_interface`、`src.real.r1d_factory`、`src.real.r1d_diagnostics`、
`src.real.diagnostics`）均为本文实现的薄 facade，**同一对象转发**（`is` 相同），
不承载第二份实现；新代码优先 import `src.real.r1d.*`。

维护注意（迁移事实，非缺陷）：

- **logger 名随迁移变化**：模块 logger 由 `src.real.<mod>` 变为 `src.real.r1d.<mod>`
  （`diagnostics` 子包为 `src.real.r1d.diagnostics.<mod>`）。仓库内测试/文档已同步；
  外部日志过滤器若按旧名配置需自行更新。
- **状态证据取样改走正式接口（驱动私有属性仍为集成边界）**：S2 起，诊断采集与
  验收采样经 `get_state_frame()` / `get_arm_state_with_frame()` 读取（FAULT 仅允许
  尚新鲜缓存的证据读取，控制读取与发令限制不放开）；不再读取 `arm._buffer` /
  `arm._model_state_from_frame`。运动前置等待与实测锚点仍用公开
  `arm.get_arm_state()`；共享时基仍读取 `arm._clock` / `arm._transport._clock`，
  停止指标口径校正属后续非目标；修改驱动内部字段时需同步这些读取点（由
  `tests/test_r1d_acceptance.py`、`tests/test_r1d_diagnostics.py` 与
  `tests/test_unitree_r1d_interface.py` 覆盖）。

## 相关文档

- 现场执行说明（待现场执行）：[docs/unitree_real_acceptance.md](../../../docs/unitree_real_acceptance.md)
- 现场待命规程（4.9/4.10）：[docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md](../../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)
- SDK 控制契约（G1）：[docs/experiments/reports/2026-11-16-r1d-sdk-control-contract.md](../../../docs/experiments/reports/2026-11-16-r1d-sdk-control-contract.md)
- 阶段 4 工程报告：[docs/experiments/reports/2026-11-17-unitree-stage4.md](../../../docs/experiments/reports/2026-11-17-unitree-stage4.md)
- 诊断纯数据层：[diagnostics/README.md](diagnostics/README.md)
- 真机边界层总览：[../README.md](../README.md)
