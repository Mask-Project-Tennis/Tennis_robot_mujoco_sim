# Unitree R1-A7-D 分级验收工具：现场使用说明（待现场执行）

本文是 Unitree R1-A7-D 阶段 4 分级验收工具的**待现场执行说明**，不是已运行报告：
其中所有实机数值、阈值与判定都以现场 G4 冻结值为准，当前没有“已通过”的结果。
工具（`src/real/r1d/acceptance.py`、`sdk_probe.py`、`diagnostics/acceptance_config.py`
与 `scripts/tools/test_unitree_robot/` 的 `01`–`07` + `summarize_attempts`）已实现并通过
**离线/fake** 测试；**未接真实 SDK/硬件，G3/G4/G5 均未启动**。CLI 参数以脚本
`--help` 为准，产物字段以 `r1d_acceptance_v1` / `r1d_sdk_probe.json` schema 为准。
驱动与协议事实见 [src/real/r1d/README.md](../src/real/r1d/README.md)，
现场待命规程见
[2026-11-17-r1d-field-standby-protocol.md](experiments/reports/2026-11-17-r1d-field-standby-protocol.md)。

## 1. 文档定位与边界

- **适用范围**：仅 Unitree R1-A7-D（单侧 7 自由度，阶段 4）。RM-65B 真机流程见
  [scripts/tools/test_real_robot/README.md](../scripts/tools/test_real_robot/README.md)，
  两套流程不得互相套用；**厂商对 RM65 或其它机型的实践不等于宇树认证**。
- **不解除红线**：G3 实机只读通过前不连接硬件/不上电/不外发 DDS；G4 全部确认项冻结前
  禁止 tracking 等运动。本文只是操作说明，不新增、不取消任何授权。
- **证据口径**：软件证据（离线测试、注入 transport、SDK 离线探测）与硬件/现场证据
  （真实 SDK 连接、实际反馈、停止确认）必须分别标注；软件通过不能替代实机通过，
  fake 结果不能计入真机通过。
- **未知项**：硬件数值未知一律 `null`，禁止示例/仿真值代填；仿真临时值（provisional）
  与阶段 3 NPZ（`simulation_only=true`）不得作为真机配置或轨迹输入。

## 2. 现场前置

### 2.1 部署主机与环境

- 官方部署主机（Ubuntu），真实 SDK 版本 `unitree_sdk2py@814556d1`、`cyclonedds==0.10.2`；
  主机型号/架构/网卡名（`communication.network_interface`）写入硬件配置并留档。
- 环境核对留档：Python 版本、`pip show unitree_sdk2py`/`cyclonedds`、`git rev-parse HEAD`；
  Windows 仅有 2026-11-16 批准的**离线**安装例外（仅 IDL/CRC 向量），不能用于实机。
- **`01_sdk_offline` 检查项**（只读环境探测，输出 `r1d_sdk_probe.json`，不建 DDS 通道）：
  `manifest_present`、`python_version`、`package_spec`、`dependency_cyclonedds_spec`、
  `package_metadata_version`、`modules_import`、`interfaces_present`、`idl_fields`、
  `crc_deterministic`、`source_commit`、`no_dds_channel_created`；结论
  `verified`/`unverifiable`/`fail`，`machine_acceptance` 恒为 `false`，
  **不可验证不是通过**；退出码 `0`/`1`/`2`。
  其中 `interfaces_present` 做**类级 + 方法级**核对（`ChannelPublisher.Init/Write/Close`、
  `ChannelSubscriber.Init/Close`、`MotionSwitcherClient.SetTimeout/Init/CheckMode/
  ReleaseMode`、`CRC.Crc`、`ChannelFactoryInitialize` 可调用），类在而方法缺失同样判
  `fail`；`no_dds_channel_created` 按探测起止的 `sys.modules` 快照判定（未导入
  SDK/DDS 模块才算成立），不是硬编码 `ok`。

### 2.2 人员与硬件

- 现场人员负责：实物核对（铭牌/序列号/固件/侧别/升降/急停按钮）、示教/断电小幅挪动
  做映射核对、硬件急停在手边、异常时执行硬件急停。
- 网络与主机侧配置、控制权交接由现场人员确认；任何“停止发布≠已停止”的判断以现场
  为准（Q2）。

### 2.3 G4 冻结清单（运动项启动前必须全部确认）

1. 全机非目标槽位保持策略（Q3，逐槽 `mode/q/dq/kp/kd/tau`）。
2. 失联/停发行为（Q2）。
3. 控制权释放后的恢复路径（Q4；**停止/释放不得声称已恢复厂商原模式**，恢复方式以
   实测/厂商答复为准）。
4. `mode_machine` 枚举值与实机回读（Q1）。
5. 实机数值冻结：`joint_signs`/`joint_offsets_rad`、`q_lower`/`q_upper`/`dq_limit`/
   `tau_limit`/`kp`/`kd`、`timing.control_period_s`/`state_timeout_s`/
   `diagnostic_duration_s`、验收参数与阈值。峰值速度约束 `A·π·f ≤ 选中关节 dq_limit`。
6. 部署主机位置与网络接口（Q10）。
7. 500 Hz 发布可达成性实测口径（Q9；未实测前不承诺）。
8. 实物铭牌/固件与机型版本（Q11，智能版 vs 旗舰版）。

任一未冻结 → 运动项**不启动**；只读项按 G3 前置单独放行。

## 3. SDK 能力矩阵（框架；逐项现场核对）

> 下表的“离线可查”列由 `01_sdk_offline` 的同名 `checks` 键核对；任一检查非 `ok` 记为
> `unverifiable`（不是通过）。“现场证据”列由现场回填实测结果，未回填前不得标“通过”。

| 项目所需能力 | SDK 侧依赖 | 离线可查（`01`） | 现场证据 | 当前状态 |
|---|---|---|---|---|
| 35 槽 `LowCmd_`/`LowState_` IDL | `unitree_hg` 消息定义 | IDL 可 import、字段齐全 | 实机回读状态帧 | 待现场 |
| 话题发布/订阅 | `rt/lowcmd` / `rt/lowstate` | 话题名常量 | 实际收发计数 | 待现场 |
| CRC 打包 | 非标准 CRC32（poly `0x04C11DB7`、init `0xFFFFFFFF`、无最终异或） | 向量可计算/校验 | 实机接受命令 | 待现场 |
| 控制权取得/释放 | `SelectMode`/`ReleaseMode` 等 | 接口存在性 | 实际切换与状态回读 | 待现场（Q4） |
| `mode_machine` 取值 | 控制模式字段 | 字段位置 | 实机回读枚举（Q1） | 待现场 |
| 左/右臂槽位映射 | 左 15–21 / 右 22–28 | 配置一致性 | 逐关节小幅挪动核对 | 待现场 |
| 发布频率 | DDS + 主机 | 不适用 | p50/p95/p99/max 间隔（Q9） | 待现场 |
| 状态新鲜度 | 订阅队列/时间戳 | 不适用 | 状态间隔与失联行为（Q2） | 待现场 |
| 停止确认 | 停止帧序列 + 反馈 | 接口存在性 | 停止后反馈确认与延迟 | 待现场 |

离线探测的结论口径：**缺失/错版本/接口不可用 = 不可验证（不是通过）**；
`01` 不建 DDS 通道、不连接硬件。

## 4. 分项顺序与操作

分项脚本位于 [scripts/tools/test_unitree_robot/](../scripts/tools/test_unitree_robot/README.md)：
`01_sdk_offline` → `02_read_only` → `03_control_hold` → `04_point_to_point` →
`05_stop_exit` → `06_single_joint` → `07_multi_joint`，另有 `summarize_attempts` 汇总。

阶段 5 的 `08_convert_v12_trajectory.py`（V12 `position` 产物离线转换）与
`09_trajectory_replay.py`（限速重演）是独立于上述分项的离线转换 → 限速重演链路：
第一期（位置模式）软件层完成、仅经离线/fake 验证、未实机；第二期（力矩/阻抗模式回放）
仍封锁，待规划层刹停可行域收口后开放。分项、退出码与红线见
[工具 README](../scripts/tools/test_unitree_robot/README.md)与 [R1D 真机包](../src/real/r1d/README.md)。

公共参数（`02`–`07`）：`--robot-config`、`--hardware-config`、`--template`（均必填，
`--template` 的 `case` 必须与脚本一致）、`--acquire-timeout-s`（默认 5.0）、
`--output-root`（默认 `results/unitree_acceptance`）、`--attempt-id`（可选单层目录名）、
`--log-level`（默认 `WARNING`）。运动脚本另接受 `--stop-sequence-frames`（默认 1）与
`--expected-mode-machine`。操作员确认用 `--yes`；非 TTY 且无 `--yes` 时在连接前退出 2。

| 分项 | 目的 | 通过判据（要点） | 命令/参数 |
|---|---|---|---|
| `01` SDK 离线 | 环境与接口可用性 | 11 项 `checks` 全 `ok` 且结论 `verified`；缺失/错版本=`unverifiable` | `01_sdk_offline.py [--output-root DIR] [--attempt-id ID]` |
| `02` 只读 | 35 槽状态采集、频率/新鲜度 | SDK 基础事件齐全、有效样本覆盖 ≥ `max(2, ceil(0.5×expected))`；发布/发送记录为 0、不取得控制权 | `02_read_only.py <公共参数>` |
| `03` 控制权/保持 | 取得控制权并保持当前姿态 | 实测锚点一致、保持漂移不超 `position_reached_rad`、非目标槽位不动、停止确认 | `03_control_hold.py <公共参数> --enable-motion --slot-policies <冻结策略> [--yes]` |
| `04` 点对点 | 以实测姿态为基准小幅运动到目标 | 末帧到位、方向正确、跟踪误差与停止确认通过；**结束不回起始姿态** | `04_point_to_point.py` 同 `03` 参数 |
| `05` 停止退出 | 停止序列与退出路径 | 停止有反馈确认、停止延迟不超 `stop_latency_limit_s`、最终阶段可观测；不声称恢复厂商模式 | `05_stop_exit.py` 同 `03` 参数 |
| `06` 单关节 | 单个选中关节连续跟踪：`wave`=连续正弦（幅值/频率，批准能力“单关节连续”），或 `point_to_point`=升余弦小幅运动 | 覆盖/配对/无过时反馈、逐关节 RMS ≤ `tracking_error_limit_rad`、停止确认、发布无超期；`wave` 额外要求目标峰值覆盖与首帧连续性 | `06_single_joint.py` 同 `03` 参数（关节由模板唯一非零增量决定，无 `--joints`；执行方式由模板 `motion.mode` 决定） |
| `07` 多关节 | 选中关节集 sequential 或 simultaneous | 逐关节分别达标（不取平均）；sequential 某相位失败即中止且不发送后续关节目标 | `07_multi_joint.py` 同 `03` 参数 + `--mode {sequential,simultaneous}`（默认 sequential） |

约束：

- 每项独立运行、独立 attempt 目录；前置未通过不得启动后续项。
- 运动项启动前展示侧别/关节/配置摘要并要求操作员确认；参数未冻结/含 `null`/
  NaN/Inf/关节名非法时在连接前拒绝。
- `06`/`07` 每关节独立记录；任一失败/中止立即结束序列，**不自动下一关节、不自动重试**。
- 不提供“一键跑全部硬件项”的入口；离线项可批量。
- 旧诊断入口 `scripts/tools/test_unitree_r1d.py`（read_only/tracking）保留，其产物
  schema `r1d_diagnostic_v1` 不变；新验收是另一个 schema，两者不得混用。

## 5. “以实际姿态小幅运动”的设计

- 运动项从**当前实测姿态**、零速度出发，用升余弦 `0.5*(1-cos(π·p))` 平滑到
  “实测锚点 + 冻结增量”的末端目标（`point_to_point`）；`06` 另支持批准能力
  “单关节连续”：`wave` 以 `q = anchor + A·sin(2πft)` 驱动选中关节，幅值不得超过该
  关节冻结增量绝对值、时长内至少一个完整周期；`07` 只支持 `point_to_point`
  （逐关节/同步）。到达/结束保持到停止请求，**不自动返回起始姿态**
  （回位/回零不属于本工具；失败/中止只停止，不追加回位）。选关节峰值速度参考
  `A·π·f`（升余弦）/`A·2πf`（连续正弦），不得超过该关节冻结 `dq_limit`。
- 用例与执行方式在配置构造/模板加载期显式绑定（`case→motion_mode`：
  `read_only` 无运动；`hold`→`hold`；`point_to_point`→`point_to_point`；
  `stop`→`hold`；`single_joint`→`point_to_point` 或 `wave`；`multi_joint`→
  `point_to_point`），未批准组合直接拒绝，未实现模式不会被静默当成其它模式执行。
- 选中关节集由模板 `deltas_rad` 的非零项按模型序派生：`06` 恰 1 个、`07` ≥2 个，
  无 CLI 关节覆写；其余 6 个关节目标恒为本次实测锚点，35 槽中非目标槽由冻结槽位策略保持。
- 目的：在最小行程内验证控制权、方向、跟踪、停止，不引入大范围运动风险。
- **与 RM65 历史回零步骤区分**：RM65 `test_real_robot` 的“回零位/预运动”是其既有
  流程；本工具不做回零、不复用其步骤，也不把任一机型的做法当宇树认证。
- 左右臂分别使用各自测试数据与配置，不互相代填；选中关节集按 profile 映射 7 维目标，
  禁止硬编码右臂槽位。

## 6. 失败判据

- SDK 返回成功但实际未运动、反馈过时、方向相反、未到位；
- 停止未确认或停止延迟超限；异常/Ctrl+C 后仍有后续运动帧；
- 非目标槽位出现越限偏移；
- 基础 `point_to_point` 冻结增量含非零项时，实际反馈相对命令的响应比 < 0.5
  （静止 / 反向 / 反馈通道失效；原因前缀 `实际响应不足：`）或响应证据不可得
  （`运动响应不可得：`）；
- 验收配置与被测驱动的侧别 / 关节名顺序 / 控制周期 / 冻结校准不一致：公开入口
  在连接与接管之前直接 `ValueError`（不建 attempt 目录、零连接、零发布）；
- 实际发布超出周期/超期（`> 1.5 × 期限`，验收判定与旧诊断层
  同口径地对 `kind=active` 的发布间隔判超期）；
- SDK 原始事件记录 `publisher_write` 返回失败（`Write()` 返回 false / `write_result=False`）
  ——原始事实按 `outcome=error` 记录并导致 fail，不用项目侧包装替代；
- 反馈为空/过时、缺配对样本、指标 `unavailable`（不得记 0）；
- 证据写盘失败（返回失败，不伪装完整结果）；
- 任一操手中止 → `aborted`，不是 pass。

- `06`/`07` 额外判据：发送覆盖/配对样本不足、`stale_feedback > 0`、任选中关节 RMS 超阈值、
  `sequential` 某相位失败（后续关节目标未发送）；对应失败前缀
  `目标覆盖不足：`、`缺少跟踪配对：`、`反馈过时或乱序：`、`关节跟踪超限：`、`序列中止：`、
  `逐关节跟踪未通过：`、`关节跟踪预检失败：`、`关节跟踪目标不一致：`（后者零发送）。

判据只认**实际反馈**，不因“命令已发送/SDK 返回 0”判通过。

## 7. 产物与汇总读取

- attempt 目录：`<output-root>/<UTC %Y%m%dT%H%M%SZ>-<case>-<side>/`，默认
  `--output-root results/unitree_acceptance`；`--attempt-id` 可指定单层目录名；
  目录已存在 → 退出码 `2`（拒绝静默覆盖）。`01` 的 case 位为 `sdk_offline`。
- 每次尝试写 `r1d_acceptance_summary.json`（schema `r1d_acceptance_v1`）与原始产物：
  `diagnostic_publish_records.csv`、`diagnostic_samples.csv`、`diagnostic_send_log.csv`
  （列 `step,call_started_at,call_returned_at,code,code_name,target_model_0..6`）、`diagnostic_raw.npz`、
  `sdk_call_events.csv`、`sdk_publish_payloads.npz`；`01` 写 `r1d_sdk_probe.json`。
- summary 根键：`schema/records_format/generated_at_utc/verdict/reasons/attempt/config/provenance/
  evidence/checks/publish_metrics/tracking_metrics/stop/artifacts`；`checks` 键
  `case/side/thresholds/sdk_evidence/sample_coverage/position_reached/stop_confirmation`，
  仅 `single_joint`/`multi_joint` 在 `checks` 末尾追加 `joint_tracking`（append-only，
  旧四用例键集合与顺序不变）。
- `checks["joint_tracking"]`（06/07 才出现）：`execution_mode`
  （`single`/`sequential`/`simultaneous`）、`selected_joints/selected_indices`、
  `not_executed_joints`、`waveform`（`raised_cosine`=点到点升余弦 /
  `sine_continuous`=单关节连续正弦）、周期/相位/总时长、
  `tracking_error_limit_rad`、`phases[]`（逐关节 `delta_rad`、`start_ratio/end_ratio`、
  `send_frames/expected_send_frames`、`paired_samples/expected_paired_samples`、
  `stale_feedback`、`no_match_publishes`、`target_reached_ratio`、`rms_rad/max_rad`、
  `coverage_ok/pairs_ok/stale_ok/passed`、`actual_response_ratio/response_ok`（实际反馈
  相对命令的实际响应比：`Σ(fb−anchor)·(target−anchor)/Σ(target−anchor)²`，静止反馈为 0、
  反向为负，必须 ≥ 0.5）、`evaluated_at_s` 与之配套的证据边界
  `evidence_publish_rows/evidence_sample_rows`；`wave` 相位另含
  `amplitude_rad/frequency_hz/target_peak_rad/target_peak_ratio/first_step_delta_rad/
  first_step_ok`）、`stale_feedback/no_match_publishes`、
  `target_coverage_ok/all_phases_passed`；逐关节判阈、不取平均。
- `provenance` 含 `code_sha/code_sha_error/sdk_version/schema_version/evidence_kind` 与
  `sdk_observation{evidence_available,events_total,payloads_total,observer_error_count,
  events_by_api}`；另记录可核验的代码/环境证据：`code_dirty`（生成时
  `git status --porcelain` 非空即 `true`）、`code_dirty_error`、`python_version`、
  `platform_name`、`cyclonedds_version`、`installed_sdk_version`、
  `sdk_identity_expected`、`protocol_manifest_path`/`protocol_manifest_sha256`/
  `protocol_manifest_error`（`configs/robots/r1d_protocol_manifest.yaml` 的路径与哈希，
  缺失/读取失败记 `null`+`error`，不编造）、`driver_parameters`/`driver_parameters_error`
  （驱动构造时实际生效参数：控制/反馈/命令超时、停止帧序列、停止确认阈值、
  `expected_mode_machine`、slot policy 来源与内容哈希、DDS domain/interface/topics 等）。
  `sdk_version` 保留冻结的**期望** SDK 身份常量（旧 schema
  兼容），`installed_sdk_version` 才是**实际安装**版本（未安装为 `null`），二者不得
  混淆。`evidence_kind` 取值 `real_sdk`/`fake`/`unknown`，判定顺序：①传输层**实例**自报合法值
  → 原样采信（注入 `bundle=` 构造的 `SdkR1DTransport` 实例自报 `fake`，只有无注入的真实
  构造自报 `real_sdk`）；②实例是真实 `SdkR1DTransport` 且未自报 → `real_sdk`；③无传输层 → `unknown`；
  ④其余注入的传输替身 → `fake`（明确不是真实 SDK 边界）。写盘失败 →
  `artifacts=null` + `artifact_write_error`，非 aborted 降 fail；summary 写失败追加
  `summary_write_error`。
- `config` 回显固定 22 键（`case/side/joint_names/control_period_s/duration_s/
  sample_period_s/motion_mode/target_rad/deltas_rad/amplitude_rad/frequency_hz/
  position_reached_rad/tracking_error_limit_rad/stop_confirm_dq_rad_s/
  stop_latency_limit_s/publish_deadline_s/joint_signs/joint_offsets_rad/
  source_template_path/source_template_sha256/source_hardware_config_path/
  source_hardware_config_sha256`）。`joint_sequence_mode` 不在 config 回显里，记录在
  `checks["joint_tracking"].execution_mode`；模板 `frozen_at`/`frozen_by` 在构造配置时
  是必需校验项，不重复写入 config 回显（可追溯性由模板路径与 sha256 承担）。
- 汇总读取（只读，不写 attempt、不覆盖原件、不筛选最好结果）：
  `python scripts/tools/test_unitree_robot/summarize_attempts.py --output-root <根>
  [--output-root …] [--expected-attempts N] [--json]`；列出全部 attempt 并报告计划/实际
  次数、失败/中止/无效/缺失；attempt 归属以 attempt 目录内**任一**原始产物
  （summary、send log、publish records、samples、raw npz、SDK events）为线索，缺少
  summary 但存在原始产物的目录按 `invalid`+`incomplete` 计入并逐条说明（中断的 attempt
  不得漏报）；`--json` schema `r1d_acceptance_attempts_summary_v1`
  （`roots/attempts/summary{planned,actual,pass,fail,aborted,invalid,missing,real_attempts,
  fake_attempts,unclassified_attempts,incomplete_attempts,duplicate_attempt_ids,sides,template_sha256,
  hardware_sha256,cases{case:{template_sha,hardware_sha,side,attempts,verdicts}},
  sdk_versions,code_shas}/problems/qualified/exit_code/note`）；三态分类：`real` 仅当
  `provenance.evidence_kind=="real_sdk"` 且 SDK 证据成立（`sdk_observation.evidence_available`
  与 `evidence.sdk_evidence_available` 为 true、两处 events/payloads 计数一致、
  `events_total>0`，且 `provenance.installed_sdk_version` 非空——真实传输层只可能在 SDK
  可导入时存在，缺失即证据链不完整）时成立；`fake` 为显式 fake 标记；其余（含缺失/`unknown`/证据不可用）
  一律 `unclassified`，**不得**算实机合格。模板/硬件 sha 与 `side` 按 case 分组校验
  （同一 case 内必须一致；跨 case 允许不同并逐 case 写入 `cases`；`code_sha` 仍要求全局
  一致）。**未提供 `--expected-attempts` 时不得 qualified**（`expected_attempts_provided=false`，
  problems 记“未提供计划次数”），因为无法判断是否满足计划次数。退出码 `0`=全部 attempt
  均为 `real` 且 `pass`、次数满足 `--expected-attempts`、无 problems；`1`=失败/中止/无效/次数不足/`fake` 或 `unclassified`；`2`=参数错误
  （根不存在、`--expected-attempts < 1`）。
- 来源分类主判据是 summary 的 `provenance.evidence_kind`（`real_sdk`/`fake`/`unknown`）
  + SDK 证据自洽（`evidence.sdk_evidence_available`、观测计数与 `sdk_observation`
  一致）；可选 `attempt_meta.json` 的显式 `fake`/`fake_transport`/`offline`/`simulated`
  标记或 `environment`/`transport` 文本提示作为 fake 的**补充**证据。未声明
  `evidence_kind`、声明 `unknown`、证据不可用或 SDK 证据与 attempt 不匹配 →
  `unclassified`；`fake` 与 `unclassified` 均阻止 `qualified`，fake 与真实混用或
  全部为 fake/unclassified 也不得汇总为实机通过（`qualified=false`）。
- 必要来源身份（缺少即无效，不计 `real`）：`attempt.case` 属于批准六用例、
  `attempt.side ∈ {left,right}`、`config.source_template_sha256` 与
  `source_hardware_config_sha256` 非空且长度 ≥32、`provenance.code_sha` 非空（仅有
  `code_sha_error` 不算）、`provenance.sdk_version` 非空、`evidence_kind` 为合法三态；
  任一缺失/非法 → `invalid`+`unclassified` 并逐项写入 problems。

- 纯证据重评估（不重跑、不连接硬件、不写 attempt）：
  `from src.real.r1d.diagnostics.reevaluation import evaluate_acceptance_artifacts`
  ——只从 attempt 目录的 CSV/NPZ 原始产物与 summary 的 config 回显重建判定输入，重算
  `verdict/reasons/checks` 并与 summary 对比，返回 `matches_summary/differences/
  unverifiable`；篡改任一原始 CSV 应表现为差异/失败，而不是静默通过；`sdk_publish_payloads.npz`
  数组行数/形状不一致或摘要计数与重建行数不一致时同样返回 `unverifiable`（不崩溃、不把
  “日志丢失”当成“没有发生运动”）。重评估与在线
  判定共用同一份纯判定函数（`src/real/r1d/diagnostics/evaluation.py` 保持无 I/O，其
  导入集合受 `test_evaluation_module_imports_are_pure` 精确约束）。重评估结果 append-only
  含 `motion_executed`/`nonexecution_evidence`：仅当核验为“明确未执行运动”时为
  `false`/计数，其余为 `null`（不声称执行与否）。
- 判定口径（2026-11-26 对抗审查修复后）：`single_joint`/`multi_joint` 的跟踪判定只由
  `checks["joint_tracking"]`（逐相/逐关节）决定，`tracking_metrics` 的旧“发布-采样”
  配对口径保留为参考/回归值、不再 gate（避免同一 summary 同时“通过/失败”）；
  `sequential` 相位边界**先判定后发送**，失败帧不再给后续关节发“幻影增量”；运动采样
  的 `received_at` 取状态帧自身接收时刻（不是读取完成时刻），相位起点前的反馈计入
  `unattributed` 而非 `stale`；`shared_clock`/`full_state_available`/`frame_aligned`
  由实际时钟对象、帧完整性与采样时刻判定，不再硬编码常量。
- 判定口径（2026-11-26 GLM 前置审查处置后）：验收判定与旧诊断层同口径地对
  `kind=active` 发布间隔超期（`> 1.5×期限`）判 fail；`publisher_write` 的
  `outcome=error` 或 `write_result=False` 原始事件使验收 fail 且在
  `checks.sdk_evidence.publisher_write_failures` 记录次数；`06` 的 `wave` 仅对
  `single_joint` 生效并按“发送覆盖（含峰值覆盖与首帧连续性）/配对/无过时反馈/
  逐关节 RMS”判定；相位证据边界以**判定时可见的发布/采样行数**
  （`evidence_publish_rows`/`evidence_sample_rows`）为准，重评估按同一前缀切片重建
  证据集（延迟可见的发布行不会改变已判定结论；时间窗仅作旧 schema 兼容回退）。
- 判定口径（2026-11-26 Codex 第 1 轮审查处置后）：①06/07 相位同时要求“目标覆盖 +
  反馈配对 + 无过时反馈 + RMS ≤ 阈值 + **实际响应比 ≥ 0.5**”，静止/反向反馈不得通过
  （原因前缀 `实际响应不足：`）；②06/07 必须携带 `checks["joint_tracking"]`，缺失 →
  `缺少关节跟踪证据：`，`all_phases_passed is not True` → `关节跟踪未通过：`；③运动用例在
  **任何发送之前**用驱动实际 policy 校验完整映射轨迹（位置限位 + 帧间速度
  `dq_limit×control_period_s`），失败原因前缀 `整轨迹预检失败：` 且不产生成功运动发布；
  ④`stop` 用例按冻结 `duration_s`/`sample_period_s` 采样（第 2 个样本后请求停止），
  执行时长与 `sample_coverage` 判据一致；⑤离线探测中 CycloneDDS 版本必须与协议 manifest
  精确 pin 一致（`cyclonedds==0.10.2`），不一致 → `fail`，不可核实 → `unverifiable`，
  不得判 `verified`。
- 判定口径（2026-11-26 Codex 第 2 轮审查处置后）：①基础 `point_to_point` 在冻结
  增量含非零项时追加“实际运动响应”证据（`tracking_metrics["motion_response"]`，
  append-only 子键，`checks` 键集合不变）：锚点取首个有效样本的模型序反馈，目标按
  `q_target=(q_sdk−offsets)·signs` 换算，反馈归属其时刻前最近一条成功发布（与
  06/07 的相位配对口径一致）；每个 `|Δ|>0` 关节要求
  `Σ(fb−anchor)·(tgt−anchor)/Σ(tgt−anchor)² ≥ 0.5`（静止≈0、反向≈负），证据不可得
  同样 fail；②`run_r1d_acceptance` 在连接/建目录前核对配置与驱动身份：驱动须提供
  `acceptance_identity()`（side / robot_id / joint_names 顺序 / control_period_s /
  joint_slots / 冻结校准），不一致合并为一条
  `验收配置与被测驱动不一致（连接/接管前拒绝）：…`，零目录 / 零连接 / 零发布；
  `read_only` 未冻结校准仍合法；③纯证据重评估对“明确未执行运动”的运动前失败
  （无 `kind=active` 发布行、send 日志为空、`publisher_write` 的 ok 事件全部可由停止帧
  解释、在线 `verdict=fail`）可在缺 `checks["joint_tracking"]` 时重建 fail 与 checks，
  并 append-only 记录 `motion_executed=false` 与 `nonexecution_evidence` 计数；出现任何
  运动后证据、在线 verdict 非 fail 或字段不足仍 `unverifiable`（不伪造相位或起点）。
- 判定口径（2026-11-26 Codex 第 3 轮审查处置后）：①CLI 槽位完整性预检的目标槽位唯一来源是
  真实硬件配置的 `hardware.layout.joint_slots`（`R1DLayoutConfig.joint_slots`）；映射缺失/为空
  不跳过而是 fail-closed（退出码 2，零驱动构造、零 attempt 目录、零连接），缺槽/目标槽重叠同样
  在构造前拒绝，`read_only` 不强制运动槽策略；②纯证据重评估的“明确未执行运动”声明必须与
  summary 自记计数一致：`evidence.project_side` 的 `samples`/`send_calls`/`publish_records` 与
  `evidence.sdk_events` 的 `events_total`/`payloads_total`/`events_by_api.publisher_write` 必须
  分别等于重建行数，任一不一致或缺失即 `unverifiable`；③`sdk_publish_payloads.npz` 各数组首维/
  形状不一致时返回 `unverifiable`，不得向公开重评估接口泄漏 `IndexError`。

## 8. 与既有规程/报告的关系

- 4.9 只读核对与 4.10 低速跟踪的现场规程保持有效；本文细化分项工具的操作与判据，
  不替代也不放宽其中门槛。
- 阶段 3/4 的软件交付、仿真与离线测试结果见
  [docs/experiments/README.md](experiments/README.md) 与各报告；本文不复制、不外推
  这些数字为实机结果。
- 历史记录中的旧路径/旧入口（如 `test_unitree_r1d.py`）继续作为兼容入口，其语义不变。

## 9. 相关文档

- 工具目录约定：[scripts/tools/test_unitree_robot/README.md](../scripts/tools/test_unitree_robot/README.md)
- R1D 驱动与协议：[src/real/r1d/README.md](../src/real/r1d/README.md)
- 诊断数据层：[src/real/r1d/diagnostics/README.md](../src/real/r1d/diagnostics/README.md)
- 现场待命规程：[2026-11-17-r1d-field-standby-protocol.md](experiments/reports/2026-11-17-r1d-field-standby-protocol.md)
- SDK 控制契约：[2026-11-16-r1d-sdk-control-contract.md](experiments/reports/2026-11-16-r1d-sdk-control-contract.md)
- 真机边界层总览：[src/real/README.md](../src/real/README.md)
