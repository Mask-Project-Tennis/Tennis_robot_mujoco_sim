# scripts/tools/test_unitree_robot — R1D 分级验收分项工具

何时读：准备/执行 Unitree R1-A7-D 现场分级验收（离线探测 → 只读 → 控制权/保持 →
点对点 → 停止退出 → 单关节 → 多关节），或修改这些脚本与共享参数时。现场流程与判据的
完整说明见 [docs/unitree_real_acceptance.md](../../../docs/unitree_real_acceptance.md)；
驱动/协议事实见 [src/real/r1d/README.md](../../../src/real/r1d/README.md)。

> **状态：已实现（S4–S6 交付），仅通过离线/fake 测试；未接真实 SDK/硬件，
> G3/G4/G5 均未启动。** 实际 CLI 参数与默认值以脚本 `--help` 为准，产物字段以
> `r1d_acceptance_v1` / `r1d_sdk_probe.json` schema 为准。
>
> 本工具不新增/不取消任何实机授权：G3 实机只读通过前不连接硬件/不上电/不外发 DDS；
> G4 全部确认项冻结前禁止运动项。现场规程见
> [2026-11-17-r1d-field-standby-protocol.md](../../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)。

## 安全须知（先读）

1. 所有脚本**只允许在现场授权窗口内**运行；先跑 `01`（离线），再按 `02 → 07` 顺序逐项
   放行，不提供“一键跳过前置跑全部硬件项”的入口。
2. 只读项（`02`）不取得控制权、不发布运动命令；出现任何实际发布记录即失败。
3. 运动项（`03`–`07`）必须显式使能，启动前展示侧别/关节/配置摘要并要求操作员确认；
   参数未冻结、含 `null`、NaN/Inf、关节名非法时在**连接前**拒绝。
4. 运动幅度从最小冻结值开始，首关节建议远端腕关节；一次只允许一个显式选中关节
   （`06`/`07` 按项内约定）。
5. 硬件急停按钮必须由现场人员在手边待命；异常响动、状态流中断、非预期运动立即中止。
6. `Ctrl+C` / 异常 / 反馈故障一律先停止并清理；**不得在异常后自动回位或重试**，
   结论按失败/中止记录，禁止把中断写成通过。
7. `fake`/注入 transport 的 attempt 必须显式声明 `provenance.evidence_kind="fake"`
   （或不声明，汇总按 `unknown`/`unclassified` 处理）；只有真实 `SdkR1DTransport`
   写入的 `evidence_kind="real_sdk"`、SDK 证据自洽且 `provenance.installed_sdk_version`
   非空（实际安装 SDK 的证据）的 attempt 才算实机记录，不得与
   fake 混合汇总为“实机通过”。
8. 每次尝试写独立目录，已存在的 attempt 目录拒绝覆盖；写盘失败按失败返回。

## 前置门槛

| 门 | 含义 | 允许的脚本 |
|---|---|---|
| 环境就绪 | 部署主机 Ubuntu + `unitree_sdk2py@814556d1` + `cyclonedds==0.10.2`；环境核对留档 | `01` |
| G3 实机只读 | 只读核对通过、现场人员在位、硬件配置 `purpose=read_only` 可校验 | `02`（不含任何运动） |
| G4 运动前冻结 | 全部现场确认项冻结（槽位策略/失联/释放恢复/mode_machine/数值/部署主机/频率/铭牌） | `03`–`07` |

G4 未冻结时，运动脚本应在参数解析阶段退出（错误码非 0），不得先连接再报错。

## 分项顺序与职责

| 分项 | 脚本 | 目的 | 关键证据 |
|---|---|---|---|
| 0. SDK 离线 | `01_sdk_offline.py` | 只查已安装 SDK 的版本/来源、IDL、CRC、项目所需接口可用性；**不安装依赖、不建 DDS 通道** | probe 结果 + 环境信息；缺失/错版本记“不可验证”，不算通过 |
| 1. 只读 | `02_read_only.py` | 采集 35 槽状态与时间戳，核对数据新鲜度/频率；不取得控制权、不发布 | 样本/频率证据；publish/send 必须为空 |
| 2. 控制权/保持 | `03_control_hold.py` | 取得控制权后保持当前姿态，验证实际反馈稳定、目标槽保持、非目标槽位不动 | 保持段反馈、槽位保持证据 |
| 3. 点对点 | `04_point_to_point.py` | 以实际姿态为基准做受限小幅运动到目标，验证方向、到位与反馈一致性 | 目标 vs 实际、方向/到位判据、实际响应比（冻结增量非零时，`Σ(fb−anchor)·(tgt−anchor)/Σ(tgt−anchor)² ≥ 0.5`） |
| 4. 停止退出 | `05_stop_exit.py` | 验证停止序列有反馈确认、退出/释放路径可观测；**不得声称恢复厂商原模式** | 停止确认与延迟证据 |
| 5. 单关节 | `06_single_joint.py` | 单个选中关节（由模板 `deltas_rad` 唯一非零项决定，无 `--joints`）：模板 `motion.mode=wave` 时做连续正弦跟踪（幅值/频率，批准能力“单关节连续”），`point_to_point` 时从实测姿态升余弦到 `锚点+增量`；结束停止、不回位 | 逐关节 RMS、发送覆盖/配对（`wave` 另含峰值覆盖与首帧连续性）、停止确认、发布间隔 |
| 6. 多关节 | `07_multi_joint.py` | `--mode sequential` 逐关节依次执行（总时长=相位时长×关节数），每相位结束立即判定，失败即中止且不发送后续关节目标；`simultaneous` 同相位逐关节判阈、不取平均 | 每关节误差/覆盖/配对分别记录，不被平均掩盖 |
| 汇总 | `summarize_attempts.py` | 只读列出全部 attempt（不写 attempt、不覆盖原件、不筛最好结果）：计划/实际次数、失败/中止/无效/缺失、混合与 fake 标记 | 汇总报告；fake 与真实分别标记，不混合计为实机通过 |

顺序约束：`02` 通过后才允许 `03`；`03`/`04`/`05` 通过后才允许 `06`；`06` 通过后才允许
`07`。任一前置失败时后续项不得启动。脚本不内置“一键跑全部硬件项”的入口，门禁由现场
操作员按上表逐项执行；每项结论从该 attempt 的 `verdict` 与 `checks` 读出。

## 阶段 5：V12 轨迹转换与重演（`08`/`09`）

阶段 5 是独立于上表 `01`→`07` 分级验收的**离线转换 → 限速重演**链路（5A/5B），
同样受 G3/G4 红线约束：G4 全部确认项冻结前只能 `--dry-run` 离线预检；真实运动需
现场授权并按 G4 冻结后的 hardware/重演模板执行。

| 分项 | 脚本 | 目的 | 必填参数 | 退出码 |
|---|---|---|---|---|
| 5A 转换 | `08_convert_v12_trajectory.py` | 受控 V12 `position` 产物 → 自证重演 bundle（`r1d_replay_bundle.json`/`.npz`）；写盘后立即用 `load_r1d_replay_bundle` 自校验；**零硬件配置依赖、零 SDK 导入、不连接设备**，只写 `--output-dir` | `--episode-dir`、`--output-dir`；可选 `--robot-config`（默认 `configs/robots/r1d_right.yaml`）、`--source {actual,desired}`、`--allow-non-hit` | `0`=成功；`2`=参数/5A 准入/转换/写盘/自校验任何失败（**不使用 1**） |
| 5B 重演 | `09_trajectory_replay.py` | 加载 bundle → 连接前重采样与全轨迹限位/步长预检 → 操作员确认 → 真实硬件限速重演；`--dry-run` 只打印预检摘要 | `--bundle-dir`、`--hardware-config`、`--replay-config`、`--slot-policies`；可选 `--robot-config`（默认 `r1d_right.yaml`）、`--output-root`（默认 `results/unitree_replay`）、`--acquire-timeout-s`（默认 5.0）等 | `0`=dry-run 预检通过或重演 `pass`；`1`=`fail`/`aborted`；`2`=连接前任何失败（零连接、零 attempt 目录） |

```bash
# 5A 离线转换（不需要硬件配置；不导入 SDK、不连接设备）
python scripts/tools/test_unitree_robot/08_convert_v12_trajectory.py \
  --episode-dir results/v12_episode_right --output-dir results/r1d_replay_bundles/ep_0001

# 5B 离线预检（--dry-run：零连接、零 attempt 目录、不导入真实 SDK；未冻结配置预期退出 2）
python scripts/tools/test_unitree_robot/09_trajectory_replay.py \
  --bundle-dir results/r1d_replay_bundles/ep_0001 \
  --hardware-config configs/robots/r1d_hardware_<side>.yaml \
  --replay-config configs/robots/r1d_replay_template.yaml \
  --slot-policies <冻结槽位策略 YAML> --dry-run
```

- `--dry-run` **不需要** `--enable-motion`，只做连接前预检并打印侧别/关节/帧数/
  `speed_factor`/峰值隐含速度等摘要；真实执行必须 `--enable-motion` 且经 `--yes`
  或 TTY 交互确认。`speed_factor<=1.0` 仅表示时间拉伸，**不声称原速复现**。
- 连接前任何失败（硬件未达 motion 门槛、模板未冻结/非法、bundle 未转换/损坏、slot
  策略缺失或覆盖不全、轨迹预检拒绝、缺 `--enable-motion`、拒绝确认）一律退出码 `2`，
  且不创建 attempt 目录、不连接硬件。
- 阶段 3 NPZ（`simulation_only=true`）不得绕过 5A 转换直送真机（AGENTS.md 阶段 4
  红线）；V12 产物契约见 [src/sim/artifacts/README.md](../../../src/sim/artifacts/README.md)，
  阶段 5 模块与红线见 [src/real/r1d/README.md](../../../src/real/r1d/README.md)。
- **状态：已实现，仅通过离线/fake 测试；未接真实 SDK/硬件，未实机验证，G3/G4/G5
  未启动，待现场执行。** 未实机验证前不得表述为“已验收/已具备”。

## 运行方式与共享参数

```bash
# 01 离线探测（不建 DDS 通道、不连接硬件；本机缺 SDK 时 verdict=unverifiable、退出 1）
python scripts/tools/test_unitree_robot/01_sdk_offline.py \
  [--output-root results/unitree_acceptance] [--attempt-id <单层名>]

# 02 只读（公共参数；不取得控制权、不发布）
python scripts/tools/test_unitree_robot/02_read_only.py \
  --robot-config configs/robots/r1d_<side>.yaml \
  --hardware-config configs/robots/r1d_hardware_<side>.yaml \
  --template <冻结的验收模板> [--acquire-timeout-s 5.0] [--attempt-id <名>]

# 03–06 运动项：必须显式使能 + 操作员确认；参数/模板在连接前校验
python scripts/tools/test_unitree_robot/03_control_hold.py \
  --robot-config ... --hardware-config ... --template ... \
  --enable-motion --slot-policies <冻结槽位策略 YAML> \
  [--yes] [--stop-sequence-frames 1] [--expected-mode-machine <值>]
# 04_point_to_point.py / 05_stop_exit.py / 06_single_joint.py 同参数

# 07 多关节：在 06 参数基础上选择执行语义（默认 sequential）
python scripts/tools/test_unitree_robot/07_multi_joint.py ... \
  --enable-motion --slot-policies <策略> [--mode sequential|simultaneous]

# 只读汇总（不写 attempt、不覆盖原件、不筛选最好结果）
python scripts/tools/test_unitree_robot/summarize_attempts.py \
  --output-root results/unitree_acceptance [--output-root <另一根>] \
  [--expected-attempts N] [--json]
```

公共参数：`--robot-config`/`--hardware-config`/`--template`（必填，模板 `case` 必须与
脚本一致）、`--acquire-timeout-s`（默认 5.0）、`--output-root`（默认
`results/unitree_acceptance`）、`--attempt-id`（可选单层目录名）、`--log-level`
（默认 `WARNING`）；运动项另有 `--stop-sequence-frames`（默认 1）与
`--expected-mode-machine`。共享 `_common.run_acceptance_attempt` 的顺序是：加载配置 → 运动确认 → 加载槽位策略 →
完整性预校验（目标槽位唯一来源为真实硬件配置的 `hardware.layout.joint_slots`；映射缺失/
为空、缺槽或与目标槽重叠时 fail-closed、退出码 2）→ 建 attempt 目录 → 构造驱动 → 执行；
因此确认失败、参数非法或槽位策略不完整时零连接、零 attempt 目录。`read_only` 不要求运动
槽位策略。

## 设计要点：以实际姿态小幅运动

本工具的运动项采用“**从实测姿态出发、小幅、到冻结增量目标后停止**”的设计：升余弦
`0.5*(1-cos(π·p))` 从当前实测关节角、零速度出发平滑到 `锚点 + 冻结增量`，到达后保持到
停止请求，**不自动返回起始姿态**；失败/Ctrl+C 也只停止、不追加回位。峰值速度参考
`A·π·f`，不得超过该关节冻结的 `dq_limit`。这与 RM65 历史工具里的“回零位”步骤
**不是同一件事**：RM65 `test_real_robot` 的回零/预运动属于其既有流程；本工具不做回零，
也不把任一机型的做法当宇树认证。

约束：选中关节集按 robot profile 的映射生成 7 维目标（不得硬编码右臂槽位）；非目标
槽位由 G4 冻结的保持策略决定（不得默认全零或不发）；左右臂使用各自测试数据，不互相
代填。

## 参数冻结与操作员确认

- 所有硬件数值（幅度/频率/时长/阈值/槽位策略/校准/限值/时序）来自**已冻结**的硬件
  配置与验收配置；控制周期唯一来源是硬件配置（`timing.control_period_s`），验收 YAML
  不得另设冲突默认值。
- 模板 `configs/robots/r1d_acceptance_template.yaml` 的硬件相关字段全为 `null`，
  不是可上机默认配置；`null`/NaN/Inf/重复或错误关节/未冻结参数必须在连接前拒绝。
- 运动入口启动前打印本次侧别、关节、配置来源与摘要，等待操作员显式确认。
- 重复验收由操作员按冻结次数逐次启动；工具不实现无人值守 campaign。

## 失败判据（不因“命令已发送”判通过）

- SDK 返回成功但实际未运动 / 反馈过时 / 方向相反 / 未到位（基础 `04` 与 06/07 还要求
  实际反馈相对命令的响应比 ≥ 0.5；静止≈0、反向为负，原因前缀 `实际响应不足：`）；
- 停止未确认、停止延迟超限、异常后仍有后续运动帧；
- 非目标槽位出现超限偏移；
- 反馈为空或过时、缺少配对样本、指标 `unavailable`（不得记 0 通过）；
- 发布间隔超过期限（判据 `> 1.5 × 期限`，与既有诊断口径一致）；
- 证据写盘失败（返回失败，不伪装完整结果）；
- 配置与被测驱动身份不一致（侧别 / 关节名顺序 / 控制周期 / 冻结校准）：公开入口在
  连接与接管前直接失败，不建 attempt 目录、零连接、零发布；
- 操作员中止 / `Ctrl+C` / 异常 → 记为 aborted，不是 pass。

## 产物与汇总读取

- 每次尝试独立目录：`<output-root>/<UTC %Y%m%dT%H%M%SZ>-<case>-<side>/`（默认
  `--output-root results/unitree_acceptance`；`--attempt-id` 可指定单层名；目录已存在 →
  退出码 2）。`01` 的 case 位为 `sdk_offline`。
- 每次写 `r1d_acceptance_summary.json`（schema `r1d_acceptance_v1`）+ 原始产物
  `diagnostic_publish_records.csv`、`diagnostic_samples.csv`、`diagnostic_send_log.csv`
  （自 S3 起为 `r1d_records_v2`：列 `step,call_started_at,call_returned_at,code,code_name,
  target_model_0..6`，记录真实调用开始/返回时刻；旧 attempt 仍可被
  `evaluate_acceptance_artifacts` 集中兼容读取，不改写）、`diagnostic_raw.npz`、
  `sdk_call_events.csv`、`sdk_publish_payloads.npz`；`01` 写 `r1d_sdk_probe.json`。
- `checks` 键 `case/side/thresholds/sdk_evidence/sample_coverage/position_reached/
  stop_confirmation`；仅 06/07 在末尾追加 `checks["joint_tracking"]`（逐关节相位/覆盖/
  配对/RMS 等，append-only；相位行含 `actual_response_ratio/response_ok`，实际响应比
  ≥0.5 才通过）。字段与判据全文见
  [docs/unitree_real_acceptance.md §7](../../../docs/unitree_real_acceptance.md#7-产物与汇总读取)。
- `summarize_attempts` 只读（不写 attempt、不覆盖原件、不筛选最好结果），列出全部
  attempt 并报告次数与问题（缺 summary 的中断 attempt 以原始产物识别并计
  `invalid`+`incomplete`；必要来源身份缺失即无效）；`--json` schema
  `r1d_acceptance_attempts_summary_v1`。
  来源分类主判据是 summary 的 `provenance.evidence_kind`（`real_sdk`/`fake`/`unknown`）
  + SDK 证据自洽（`evidence.sdk_evidence_available`、观测计数与 `sdk_observation`
  一致）；`attempt_meta.json` 的显式 fake/offline 标记仅作补充证据。未声明/`unknown`/
  证据不可用 → `unclassified`；`fake` 与 `unclassified` 均阻止 `qualified`。模板/硬件
  sha 与 `side` 按 case 分组校验（同一 case 内必须一致，跨 case 允许不同并逐 case 列出
  `cases`；`code_sha` 仍要求全局一致）。
- 旧诊断入口 [test_unitree_r1d.py](../test_unitree_r1d.py) 与其 `r1d_diagnostic_v1`
  产物语义不变，新旧 schema 不得混用。

## 退出码

- `01`–`07`：`0`=pass（`01` 为 `verified`）、`1`=fail/aborted（`01` 为
  `unverifiable`）、`2`=参数/配置/模板/操作员确认/目录已存在等用法错误（在连接前退出）。
- `08`/`09`（阶段 5）：见上文“阶段 5”小节；`08` 只用 `0`/`2`，`09` 为 `0`（dry-run
  预检通过或重演 pass）/`1`（fail 或 aborted）/`2`（连接前任何失败）。
- `summarize_attempts`：`0`=全部 attempt 均为 `real` 且 `pass`、次数满足
  `--expected-attempts`（**未提供计划次数时不得 qualified**，输出
  `expected_attempts_provided=false` 并计 problem）、无 problems；`1`=失败/中止/无效/次数不足/`fake` 或
  `unclassified`；`2`=参数错误（根不存在、`--expected-attempts < 1`）。
- `--help` 均为 0；脚本不提供跳过前置的一键全跑入口。

## 相关文档

- 现场执行说明（待现场执行，不是已运行报告）：[docs/unitree_real_acceptance.md](../../../docs/unitree_real_acceptance.md)
- R1D 子包与契约：[src/real/r1d/README.md](../../../src/real/r1d/README.md)
- 现场待命规程：[2026-11-17-r1d-field-standby-protocol.md](../../../docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)
- RM65 逐 API 测试（不同机体，禁止混用流程）：[test_real_robot/README.md](../test_real_robot/README.md)
