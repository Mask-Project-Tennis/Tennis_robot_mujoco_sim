# R1D 仿真完整性与实验平台整改报告（r1d-sim-integrity-v1）

- 日期：2026-11-24（Asia/Shanghai；实际整改结束日；任务起点为 2026-11-23）
- 任务：r1d-sim-integrity-v1（仿真/产物/评分/安全证据/实验平台完整性整改，B1–B7 + 集中评审）
- 基线：`e8416ef05e24a6757bbf778615ed07c17c79134f`（分支 `r1d-sim-integrity-v1`；检查点分支 `r1d-sim-integrity-v1-review-checkpoint`。2026-11-25 勘误：原文写的 `codex/r1d-sim-integrity-v1` 在本地不存在，见下方勘误块）
- 范围：47 条审计发现（K-001 + A/B/C/D/E/F 六组）+ 授权的文档治理迁移；不改真机、不跑长时间实验、不改用户数据
- 状态：**离线集成验证完成；三轮工程审查及定点验证完成（Codex 第三轮五项定点验收全部通过）；待用户验收；本地已合入 main、未推送远端、未真机验收**（2026-11-25 勘误：原文“未合并”在快进合并后已过期，见下方勘误块）
- 任务记录（不随仓库分发）：`/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/r1d-sim-integrity-v1/`

> **2026-11-25 合并预检勘误（MC-05；B2/S7 文档切片追加，不改写上文历史表述）**
> 1. 正文（含 §10、§11）出现的分支名 `codex/r1d-sim-integrity-v1` 应为 `r1d-sim-integrity-v1`
>    （本地没有 `codex/*` 分支；审查检查点分支为 `r1d-sim-integrity-v1-review-checkpoint`）。
> 2. “未合并/未合并 main”已过期：该任务已**快进合入本地 main、未推送远端**、未真机验收；
>    本报告记录的是合并前基点上的离线验证，合并后行为以 main 上测试为准。
> 3. 正文与 §8.2 的 `WF/…` 是归档前位置；现任务记录归档在
>    `.workflow/archive/2026-11-24-r1d-sim-integrity/r1d-sim-integrity-v1/`（`WF/` 前缀即指该目录，
>    其下 `reports/`、`evidence/` 与原文一一对应）。归档根说明见 `.workflow/archive/README.md`。
> 4. **提交说明数字口径（MC-36）**：历史提交说明里“清缓存只告警继续”**不是基点行为**（基点 loader 没有清缓存代码，
>    清缓存是整改引入的）；“WP1 124/196”“WP6 子集 163”“R1–R3 定向 107”的集合未定义、无法复现，不得再引用为
>    测试规模；“ruff 76 对 96”的绝对值双方独立复现都是 91 对 103/104。历史提交消息不改写，以后引用需写明集合与
>    统计口径（如：文件集合、node 集合、ruff 版本/配置）。

## 1. 任务与范围

### 1.1 背景

一次只读审计在 R1D×V12 仿真/评估/产物/文档链路中发现 47 条一致性问题（P1 3 条、P2 20 条、P3 24 条），
覆盖：验收冻结值（K）、模型/环境与物理身份（A）、规划/异步控制（B）、执行安全与接触观察（C）、
评分与评价契约（D）、产物事务与实验入口（E）、文档/治理边界（F）。本任务按计划分 B1–B7 批次整改、
逐项补测试与证据，并在 B7 做全量验证、47 条对账与集中评审前的临时检查点提交。

### 1.2 整改范围（在范围内）

- `src/ilqt/`、`src/sim/`（含 configuration/episode/artifacts/robot_adapters）、`src/robot/`、`src/dynamics/`、
  `scripts/exp/`、`scripts/tools/` 等相关实现与模块 README；
- 新增测试与既有测试迁移（`tests/`）：固定案例验收、产物事务、评分 v3、安全证据、失败生命周期、
  文档链接核验与真实消费者路径；
- `docs/`（含实验报告索引与治理文档）、根 `AGENTS.md`、`skills/` 中与本次发现相关的治理规则与文档口径。

### 1.3 明确不在范围内（不得声称完成）

- 真机连接/上电/DDS/实机运动（RM65 与 R1D 均未连接；R1D G3/G4/G5 未启动）；
- Windows 平台复测、跨后端（C++ 与 Python FD）等价性结论；
- 大规模调参实验、campaign 重跑、留出集重跑、论文实验复跑；
- 合并主干、推送远端、恢复旧实验数据、改写历史用户改动。

## 2. 47 条整改总览（按 A–F 分组）

> 本表是索引。最终处置（fixed / retained_with_evidence / refuted_with_evidence）、实际改动符号、
> 持久测试 nodeid、原始证据与限制以 `reports/final-findings.yaml`（任务记录内 47 条逐项记录）为准。
> 合并修改仍逐 ID 单列证据；本表“整改要点”仅用于导航。

### A 组：模型与环境（9 条）

| ID | P | 批次 | 整改要点 | 证据指针 |
|----|---|------|----------|----------|
| A-001 | P2 | B5 | estimated 阻尼/armature 收敛到仿真 runtime 单一来源（`joint_dynamics`），模型数组由规范值实际生效、副本不一致拒绝 | `reports/B5.md`；`src/robot/constants.py`；`tests/test_r1d_env_parity.py` |
| A-002 | P2 | B5 | 版本化有效物理摘要 `r1d_effective_physics_v1`（由实际构建数组/scale/dt 派生；数组变化即 hash 变；旧缓存显式 available=False） | `reports/B5.md`；`src/sim/episode/physics.py`；`tests/test_r1d_physics_identity.py` |
| A-003 | P2 | B5 | 构建期校验 runtime.dt 与 config.dt 一致（四方 1e-12 断言，当前 `0.005`） | `reports/B5.md`；`assert_r1d_timestep_consistency` |
| A-004 | P2 | B5 | resolved 配置与产物保留 `target.source/kind/provisional`；历史缺标记记 unknown 不回填 | `reports/B5.md`；`ResolvedV12Config.target_metadata`；`tests/test_episode_target_metadata.py` |
| A-101 | P2 | B5 | 球参数（半径/恢复/切向摩擦/质量）归任务配置，标称值单一来源，副本受校验 | `reports/B5.md`；BALL_RADIUS=0.033、BALL_MASS=0.058、BOUNCE_TANGENTIAL_FRICTION=0.95 |
| A-102 | P2 | B5 | 共享 planning 工厂构建，消除两套参数注入重复（参数一致、model/data 独立） | `reports/B5.md`；`build_r1d_planning_env`、`assert_r1d_env_parity` |
| A-103 | P2 | B5 | 构建/reset 统一初始化虚拟球（无上回合球态残留） | `reports/B5.md`；`set_initial_ball_state` |
| A-104 | P3 | B5 | 拍 body 与掩码统一来自装配结果/现有参数（不造多球拍框架） | `reports/B5.md`；`R1D_RACKET_BODY` |
| A-105 | P3 | B5 | 验证 TCP 所属拍 body 子树与模型几何位置（正常通过、错误所属/明显错位拒绝） | `reports/B5.md`；`_resolve_geometry(require_tcp_in_racket=True, face_tolerance_m=0.05)`；`tests/test_r1d_geometry_validation.py` |

### B 组：规划与异步控制（9 条）

| ID | P | 批次 | 整改要点 | 证据指针 |
|----|---|------|----------|----------|
| B-001 | P2 | B4 | 迟到规划允许 1..replan_interval 非空有效前缀（6/4/2/1 档）并在耗尽前重规划；过期/空前缀拒绝 | `reports/B4.md`；`tests/test_async_plan_generation.py` |
| B-002 | P2 | B4 | `PlanResult` 增 outcome/failure_reason/error/generation，保留 request_step；旧代迟到结果不覆盖新代 | `reports/B4.md` |
| B-003 | P2 | B1 | 六个失败夹具改为 FK/IK+限位复核的可达夹具，保留原意断言与不可达负例，不改生产模型/限位 | `reports/B1.md`；`tests/test_multi_robot_mpc.py::_reachable_workspace_center` |
| B-004 | P3 | B1 | warm-start 使用合理时域预算（20→40 步）并补短预算退化语义测试 | `reports/B1.md` |
| B-005 | P3 | B5 | 肩点与工作空间中心拆分字段并兼容旧 alias；冲突拒绝、无坐标静默变化 | `reports/B5.md`；`MPCConfig.workspace_center`/`effective_workspace_center`；`tests/test_r1d_workspace_center.py` |
| B-006 | P3 | B6+B7 | 中文 docstring 维度参数化（NQ/NV/NU/(nu,)；B7 补 follow_through 两处），仅文档字符串无行为变化 | `reports/B6.md`、`reports/B7.md`；`src/ilqt/mpc_controller.py`、`src/ilqt/strategies/follow_through.py` |
| B-007 | P3 | B4 | solved 目标与 refine 建议分开，建议不覆写当前解；采纳新目标必须重新求解 | `reports/B4.md` |
| B-008 | P3 | B4 | guard 改用请求的当前 `k_hit_current` 且首 plan 跳过（有意的行为变化） | `reports/B4.md` |
| B-009 | P3 | B4 | stop 超时保留 worker 身份，退出前拒绝 restart，事件屏障验证无双 worker/跨代发布 | `reports/B4.md` |

### C 组：执行安全（9 条）

| ID | P | 批次 | 整改要点 | 证据指针 |
|----|---|------|----------|----------|
| C-001 | P1 | B3 | 真实物理步双阶段接触观察覆盖五 phase，违例停止并保留完整证据，查询无副作用 | `reports/B3.md`；`src/sim/contact_observation.py`；`tests/test_execution_contact_observation.py` |
| C-002 | P2 | B4 | 外层 attempt 结构化失败/deadline，保留 runner 异常清理合同 | `reports/B4.md`；`tests/test_episode_failure_lifecycle.py` |
| C-003 | P2 | B6 | RM65 越过 X 墙后锁存停止，取消隐藏 PD 补步（一次 execute 至多一个 dt） | `reports/B6.md`；`tests/test_execution_x_wall_stop.py`（10 例） |
| C-004 | P2 | B6 | flight 保持目标在阶段开始固定，统一记录全部物理步（六类 history）；B7 更正派生指标口径（评价分支互斥，不可达） | `reports/B6.md`、`reports/B7.md`；`tests/test_first_plan_flight_history.py`（7 例）；`evidence/B7/c004-branch-mutex.json` |
| C-005 | P3 | B6 | 保留 legacy/physical 双口径并说明当前同源，不为造差异改判据 | `reports/B6.md`；`docs/r1d_v12_usage.md`、`src/sim/README.md` |
| C-006 | P3 | B6 | KF 开启但无正观测频率时在新运行配置解析入口拒绝（可操作错误信息） | `reports/B6.md`；`src/sim/configuration/resolution.py::_finalize`；`tests/test_episode_kf_config.py` |
| C-007 | P3 | B6 | 与 F-003 合并，审计点名处改为符号/模块定位 | `reports/B6.md`；B7 文档探针符号校核全命中 |
| C-008 | P3 | B6 | X 墙阈值只用 `XWallSpec.limit`（自定义墙生效、无墙/R1D 分支保持） | `reports/B6.md`；`src/sim/robot_adapters/types.py` |
| C-010 | P3 | B3 | 透传安全器已有 `emergency_stop_count` 并与实际安全停止分开（单源计数、未知为 null、metrics→产物→重评分） | `reports/B3.md`；`tests/test_episode_safety_evidence.py` |

### D 组：评分与评价契约（6 条）

| ID | P | 批次 | 整改要点 | 证据指针 |
|----|---|------|----------|----------|
| D-001 | P2 | B5 | v3 原始拍面证据按协议阈值评分并继承 v2 安全门禁（不依赖 `hit_type=active`）；真实入口默认 v3 | `reports/B5.md`；`r1d_protocol_scoring_v3`；`tests/test_episode_scoring_v3.py` |
| D-002 | P2 | B5 | `k_hit_remaining` 实际接线并禁止恢复阶段终段豁免（不大于豁免步数即拒绝） | `reports/B5.md`；`src/sim/episode/execution.py` |
| D-003 | P2 | B5 | 新用户配置严格拒绝未知键，legacy 反序列化隔离 | `reports/B5.md`；`parse_protocol_strict`；`tests/test_episode_protocol_strict.py` |
| D-004 | P3 | B5 | 移除不可达失败分支，保留独立 `stop_before_contact` 证据；不重写旧结果 | `reports/B5.md` |
| D-005 | P3 | B5 | 新证据严格 bool（字符串 false/0、NaN 不得变 True）；历史样本只读扫描 | `reports/B5.md`；`_strict_event_bool` |
| D-006 | P3 | B5 | 拍面身份来自 bundle 解析 geom/surface_kind；legacy 精确名路径明确 | `reports/B5.md`；`contact_face_geom_name` |

### E 组：产物与实验入口（6 条）

| ID | P | 批次 | 整改要点 | 证据指针 |
|----|---|------|----------|----------|
| E-001 | P1 | B2+B7 | 稳定路径暂存、incomplete 标记、锁与清单（`artifact_commit.json` v1 + generation）；兼容投影与消费者同代；B7 修 R1D 图资产优先规范 v12 NPZ 并有真实消费者测试 | `reports/B2.md`/`B2-completion.md`、`reports/B7.md`；`src/sim/artifacts/transaction.py`；`tests/test_episode_artifact_transaction.py`、`tests/test_fig_asset_r1d_consumer.py` |
| E-002 | P3 | B2 | `scene_snapshot` 摘要实际验证（canonical SHA-256 + 必需角色）；新协议空/缺角色拒绝，legacy 分支单独测，快照闭包不回源补齐 | `reports/B2.md`；`tests/test_episode_artifact_transaction.py` |
| E-003 | P3 | B3+B4 | 新增运行 `execution_outcome`/`status`/`execution_stop_reason` 与 safety_stop/emergency 计数合同；无合法 NPZ 不伪造产物 | `reports/B3.md`/`B4.md`；`tests/test_episode_safety_evidence.py`、`tests/test_episode_failure_lifecycle.py` |
| E-101 | P2 | B4 | 统一 CLI 写盘/数值失败为非零退出并尽力记录 attempt（磁盘失效不承诺失败文件存在） | `reports/B4.md`；`tests/test_cli_failure_lifecycle.py` |
| E-102 | P2 | B4 | 兼容默认退出；新增 opt-in `--fail-on-zero-success` 非零与阶段汇总 | `reports/B4.md`；`tests/test_cli_failure_lifecycle.py` |
| E-103 | P3 | B6 | 保留 workers 默认；多 worker 缺验证时中文警告并记 `concurrency_verified`，不冒充并发实测 | `reports/B6.md`；`scripts/exp/README.md` |

### F 组：文档与治理边界（7 条）

| ID | P | 批次 | 整改要点 | 证据指针 |
|----|---|------|----------|----------|
| F-001 | P2 | B1 | 随 K-001 增加日期/平台复测勘误，保留历史出处，不写“未复跑即 3 passed” | `reports/B1.md`；`AGENTS.md`、`docs/r1d_v12_usage.md` |
| F-002 | P2 | B1 | 澄清 replay 默认真机与离线 `--mock`；不改变默认、不试连硬件 | `reports/B1.md`；`scripts/README.md`、`skills/sim_run.md` |
| F-003 | P3 | B6+B7 | 与 C-007 合并修正模块/符号导航 | `reports/B6.md`；B7 文档探针 |
| F-004 | P3 | B6 | 失效分支与耗时数字标来源/日期/平台或历史未核实，不引用不存在的当前分支 | `reports/B6.md` |
| F-005 | P3 | B6 | 修正“实时”措辞（离线量级不得称实时），保留真实限制说明 | `reports/B6.md` |
| F-006 | P3 | B6+B7 | 修复失效历史链接与缺数据处理（8+2 条）；缺失数据标“未随仓分发/本地不可得”，不造空文件、不误改模板占位 | `reports/B6.md`；B7 scoped 文档探针 0 broken |
| F-007 | P3 | B5+B6 | `target.*` 来源/provisional 口径统一（usage、AGENTS、robot README、产物 `target_metadata`） | `reports/B5.md`/`B6.md` |

### K 组：验收冻结值（1 条）

| ID | P | 批次 | 整改要点 | 证据指针 |
|----|---|------|----------|----------|
| K-001 | P1 | B1 | 修正已核验 Linux 冻结扭矩值，保留 physics-constant refresh 与 Windows 未复验值；torque 重复一致、1e-12 判据不变 | `reports/B1.md`；`tests/test_r1d_v12_acceptance.py`；`AGENTS.md` K-001 勘误 |

## 3. A1–A20 验收结论

> 状态口径：✅ 已由批次报告与 B7 最终证据满足；🟡 部分满足且残留已记录；⬜ 未完成。
> R1 返修（第一轮集中审查返修）覆盖的 A4/A5/A6/A7/A8/A10/A13/A14/A15/A16/A17/A18/A19/A20 证据追加见 §10；结论方向不变。

- **A1 固定案例验收与重复性**：✅ Linux 固定验收 `tests/test_r1d_v12_acceptance.py` 由 1 failed/2 passed（57.47 s）修复为 3 passed（56.93 s）；torque 重复逐位一致；`1e-12` 判据与物理常量刷新未回退；Windows/default 未复验并显式标注。B7 最终重跑结果见 §4.5.2。
- **A2 已知 MPC 夹具失败逐项关闭**：✅ 六个失败夹具改为 FK+`solve_ik_checked(pos_tol=0.02)`+限位复核的可达夹具，原意断言保留、不可达负例保留；未改生产模型/限位。
- **A3 历史全回合与迁移覆盖**：✅ H1 两层固定旧 checkout 记录完整；当前代码经 H2 legacy 纯评分 oracle 与 H3 新入口验证；B7 复核两个 checkout HEAD 与 clean 状态未变（§4.2）。
- **A4 产物暂存失败/并发不污染旧结果**：✅ 跨进程锁、incomplete 标记、发布顺序、残留标记拒绝、双 writer/readers 交错、bundle 跨代与兼容写入中断均有故障注入测试；T2 口径为“同主机/同文件系统 O_CREAT|O_EXCL 锁；不保证掉电/NFS/外部裸读”。
- **A5 新协议同代与旧协议显式**：✅ 新协议 JSON/NPZ/snapshot/R1D 兼容投影/prebuilt bundle 绑定同一 generation；缺 snapshot 不能回源通过；消费者迁移 6 个活跃脚本 + 7 个旧格式脚本走 legacy 读取器。R1D v1 兼容投影字段集有限，B7 已将 R1D 图资产消费者改为优先规范 `v12_episode.npz` 并有真实 writer→consumer 测试；兼容投影仍在盘且 t 语义不变（《B7 组 E-001 收口》）。
- **A6 R1D 每个执行物理步都被观察**：✅ `ContactObservation` 双阶段采样覆盖五 phase；observer on/off 轨迹一致；真实 R1D 短回合 e2e 记录 `sampling_complete=True`、`incomplete_reasons=[]`。
- **A7 真实禁止接触阻止下一步且不伪造**：✅ 违例步计入执行步、不计安全步；停止在下一步前生效；预测拒绝不写接触事件；多对同帧只记一次；observer 故障产生结构化 observation_error 并停止。
- **A8 产物/重评分区分零接触、观察到违例与未知**：✅ `safety_evidence` v1 有 applicability/sampling_complete/计数/事件/原因；unknown/incomplete 不可通过安全评分；`safety_stop_count` 定义唯一、缺证据为 null。
- **A9 共享 runner 兼容旧执行器/RM65/fake**：✅ acceptance+physics、合并回归、H2/H3、B7 回归通过；无硬件路径；replay 默认真机边界已文档化。
- **A10 稳定入口/facade/身份可追溯**：✅ 兼容 facade 转发同一对象；`artifact_commit_version`/generation/`SCORING_CONTRACT_VERSION` 进入 campaign 身份；v2 task_id 冻结；有效物理 hash 版本化；旧 campaign 只读不误命中。
- **A11 全量测试与静态检查**：✅ B7 全量 pytest 与静态检查结果见 §4.5/§4.6；失败逐 nodeid 归因，新增 0（既有失败见 §4.5.1）。
- **A12 最终提交合同**：✅（检查点）B7 生成任务范围临时审查 checkpoint 提交：parent=`e8416ef`、提交身份 `Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`、原工作区 12 个保护文件/hold/history checkout 不变；SHA/tree 见 `reports/B7.md` §提交与保护。最终单成品提交待集中评审后另行整理（未 merge/未 push）。
- **A13 异步迟到结果与停止超时**：✅ 异步代际 epoch、1..ri 有效前缀、stop join 超时保留 worker 身份且拒绝 restart、晚到结果不跨代污染；异常/不可达可见。
- **A14 运行/产物状态与 CLI 退出**：✅ `status` 仅 completed→ok；`execution_outcome` 优先级 hard safety > failed > cancelled > timed_out > completed；CLI 失败非零；无合法 NPZ 不伪造产物；零成功策略默认兼容并有 opt-in 严格选项。
- **A15 v3 评分与原始证据独立**：✅ v3 原始拍面证据按协议阈值（0.1/0.3/0.5 与相等边界）评分，不依赖 `hit_type=active`；未知键/非严格 bool/几何身份/k_hit 配置均有测试；真实入口默认 v3。
- **A16 有效物理身份与一致性**：✅ `r1d_effective_physics_v1` 由实际构建参数生成；四方 dt 1e-12；两个 planning 工厂参数一致、model/data 独立；reset 球初态一致；`target.*` provisional 可追溯。
- **A17 RM65 无隐藏补步与 KF 配置合同**：✅ `SimComponent` 删除额外 PD `step_full` 推回，越界仅锁存并由 runner 停止；`first_plan_flight` 保持目标自阶段开始固定、六类 history 统一；KF 配置错配在解析入口拒绝。
- **A18 skills 治理规则与文档事实**：✅ `docs/agent_maintainability_governance.md` 落盘并路由；两个 skills 写入治理规则；`paper_writing.md` 旧 PD 推回文案与 β 列表已按 F 系列修正；文档探针项目自有范围 0 broken/0 anchor/0 placeholder。
- **A19 47 条逐项证据映射**：✅ `reports/final-findings.yaml` 已生成：47 唯一 ID、fixed 46 / retained_with_evidence 1（C-005）/ refuted 0，全部 closed；每条含实际改动符号/文件、持久测试、原始证据、限制。合并修改逐 ID 留证。
- **A20 前后差分与语义变化分列**：✅ K-001 冻结值、B5 场景哈希重冻、B4 控制语义、B3 安全证据、B6 执行语义均有前后差分数值与原因；C-004 的派生指标影响经评价分支互斥静态+运行期证据确认不可达，不对不可得历史数字编造差值，B6 报告口径在 B7 更正（§5.5）。

## 4. 验证方法与环境

### 4.1 环境与后端（B7 最终验证）

来自 `WF/evidence/B7/environment-final.txt`：

- 时间：2026-11-23T23:11:46+08:00；工作目录 `.../.worktrees/r1d-sim-integrity-v1`；
- Python 3.11.16、MuJoCo 3.9.0、Linux-6.8.0-138-generic-x86_64（glibc 2.35）、numpy 2.4.6、scipy 1.17.1；
- `LD_LIBRARY_PATH=/usr/local/cuda/lib64:`（不含 MuJoCo 库目录）→ `src.cpp.is_available()=False`；
- 工作区 HEAD `e8416ef05e24a6757bbf778615ed07c17c79134f`；B7 最终验证在 **Python FD 后端**运行，与 B1–B6 证据一致；
- B7 曾在同一 worktree 按仓库既有 `python setup.py build_ext --inplace` 构建 C++ 扩展（`build-ext.log`；产物被 `.gitignore` 忽略），并在 `validation-base` 基点 worktree 构建（用于基点既有失败复现，`base-build-ext.log`）。
- **后端口径**：B1–B6 与 B7 最终验证均为 Python FD；R1D 固定案例的 solver 维度为 `NQ=7`，C++ kernel 的兼容检查为 `NQ=6`，因此 R1D 恒走 Python FD，`is_available` 不影响冻结值。B7 第一轮全量 pytest（构建扩展后、未设 MuJoCo LD）与最终轮环境相同（均 `cpp_is_available=False`），不存在跨后端数字混用。

### 4.2 H1：历史全回合 oracle（不机械重跑）

- 固定旧 checkout：`/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history`（HEAD `e8416ef`，B7 复核 clean）与
  `.../r1d-sim-integrity-base-e3`（HEAD `148a921fca64452cd9b551ff3c1313bdff454cef`，B7 复核 clean）。
- B1 历史记录（history checkout 内）：

```bash
EPISODE_ASSESSMENT_PHASE=E3 \
EPISODE_ASSESSMENT_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-base-e3 \
/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m pytest -q -rA \
  tests/test_episode_assessment_equivalence.py tests/test_episode_assessment_baseline_contract.py
```

  结果：**1 failed / 25 passed / 0 skipped（209.08 s）**；失败 nodeid
  `tests/test_episode_assessment_equivalence.py::test_real_round_parent_vs_new`；唯一差异
  `evaluation.metrics.control_effort_integral_n2m2s`（父 62.346156898135 vs 新 106.68737407834911），
  归因历史提交 `3517c6b` 的 PT-R1-01“按 active_dofs 取广义力”修复；8+1 个回合全部执行、前 3 组合逐位一致、
  torque effort 两侧 None（254/500 步）、6 个数组逐位相同（`reports/B1.md`；探针 `evidence/B1/probe_h1_attrib.py`、
  `probe_h1_repeat.py`、`evidence/B1/h1-attrib/attrib-report.json`；B7 复核 sha256 `710401e8…`）。
- **口径**：H1 不重跑、不宣称全通过；该 1 failed 属已知历史契约差异并有归因，迁移到 H2/H3 时保持只读。

### 4.3 H2：当前代码 legacy 纯评分 oracle（对冻结 e8416ef）

- 方式：`EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history`
  下运行评估等价/契约测试（`tests/test_episode_assessment_equivalence.py`、
  `tests/test_episode_assessment_baseline_contract.py`）；B7 最终执行结果见 §4.5.2。
- 冻结身份：history HEAD `e8416ef`、`src/sim/episode/execution.py` sha256 `ea42c9d8…`、`evaluation.py` sha256
  `4fe09548…`，与 2026-07-12 基线证据 `919b2eb8…` 逐字段/float 位模式比较（`reports/B1.md`）。
- 严格性（B7 科学审计复核）：H2/H3 共 48 个测试（H2 39 + H3 9）；比较器类型严格、float 按 IEEE-754 位模式、
  dict 逐键、list 逐项；`_ADDITIVE_NEW_METADATA` 为空，未登记新字段一律失败；无 skip/xfail。
- 负例：缺 `EPISODE_ASSESSMENT_LEGACY_BASE` → 3 failed/36 passed；错基点（base-e3）→ 3 failed/36 passed，
  报错信息含期望 `e8416ef`、实际 `148a921`（证明无静默降级）。

### 4.4 H3：新行为在真实入口验证

- 覆盖：B1 当前行为/入口测试（883 行）、B3 真实 R1D 短回合 e2e（`sampling_complete=True`）、
  B5 v3 默认评分入口/未知键/几何身份/k_hit 配置（`tests/test_episode_scoring_v3.py` 40 例、
  `tests/test_episode_protocol_strict.py` 13 例）、B6 v3 task 身份（`tests/test_tuning_evidence_identity_v3.py` 8 例）
  与失败生命周期（`tests/test_episode_failure_lifecycle.py` 38 例、`tests/test_cli_failure_lifecycle.py` 17 例）。
- H1/H2 通过不等于 v3 验收；v3 经真实入口（model/data 构建 → 执行 → 产物 → 重评分）验证（§4.5.2 定向命令）。

### 4.5 全量 pytest（B7 验收命令）

```bash
cd /data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-v1
PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python
EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history \
  PYTHONDONTWRITEBYTECODE=1 "$PY" -m pytest -q tests/ > WF/evidence/B7/full-pytest-final.log 2>&1
```

- 证据：`WF/evidence/B7/full-pytest-final.log`（最终轮，修复后测试代码），首轮对照 `WF/evidence/B7/full-pytest.log`。
- 结果：**8 failed / 5136 passed / 10 skipped / 3 errors（923.33 s）**
- **新增失败 0**：与 §4.5.1 基线失败 nodeid 逐项对照，最终轮失败全部属于既有基线（6 failed + 3 errors 的同一组 nodeid）与既有环境问题（`tests/test_mujoco_loader.py` 3 failed，基点同样失败），无 B1–B7 新增失败（证据见 `WF/evidence/B7/full-pytest-final.log`：8 failed 中 3 项为 `tests/test_mujoco_loader.py`（基点同失败）、5 项为 `tests/test_multi_robot_sim_entrypoint.py` 3 项与 `tests/test_r1d_closed_loop.py` 2 项（基点 6F+3E 的同一组 nodeid）；3 errors 均为 `test_multi_robot_sim_entrypoint.py` 既有用例；**新增失败 0**）。首轮出现的 5 项 B1–B6 引入的测试契约漂移（court_scene ITF runtime 未同步 `joint_dynamics`、episode_asset_meshdir 4 项新协议夹具降级）已按合同修复（改测试/配置，不改生产语义），修复定向复跑 105 passed。

#### 4.5.1 基线既有失败（B7 定点复现）

- 证据 `WF/evidence/B7/base-preexisting.log`（`validation-base` worktree，HEAD e8416ef，同环境 C++ 构建后）：
  **6 failed / 55 passed / 1 skipped / 3 errors（12.73 s）**——`tests/test_multi_robot_sim_entrypoint.py`
  （3 failed + 3 errors）、`tests/test_r1d_closed_loop.py`（2 failed）、`tests/test_refactor_shared_types.py`（1 failed）；
  nodeid 与 B4 报告完全一致，证明非 B1–B7 引入。
- `tests/test_mujoco_loader.py` 3 failed 在基点同样失败（`WF/evidence/B7/base-extra-failures.log`），属既有环境/测试问题。
- scheduler interrupt 用例：B7 复现 8/8 失败（`FileNotFoundError .../results.csv`），根因为 `run_campaign` 前置阶段
  （read_tasks/_check_phase_inputs/CoordinatorLock/_validate_phase_gates/_verify_phase_expansion）在本机约 1.0–1.5 s
  且随负载变化，测试固定 `threading.Timer(1.0)` 会在任何 attempt 启动之前中断；修复为轮询首个 `raw/*/attempt-*`
  出现后再 interrupt（daemon 线程 10 ms、30 s 兜底、stop Event join），生产代码未改；修复后 5/5 passed。
  证据 `flake-interrupt-diagnosis.md`、`flake-interrupt-fix.log`。**生产语义未变，属测试计时竞争，不阻塞。**

#### 4.5.2 定向验收与迁移（B7 最终执行）

- H2/H3+current_behavior（`EPISODE_ASSESSMENT_LEGACY_BASE=history`）：48 passed（2.17 s）。
- 固定验收 `tests/test_r1d_v12_acceptance.py tests/test_mujoco_model_state.py tests/test_r1d_tuning_physics.py`：24 passed（56.77 s）。
- 产物/消费者 8 文件：246 passed（8.32 s）；B3–B6 新/受影响 17 文件：330 passed（28.35 s）；
  `tests/test_multi_robot_mpc.py tests/test_multi_robot_safety.py`：76 passed（3.78 s）。
- 汇总日志：`WF/evidence/B7/targeted-all.log` 及各 `targeted-*.log`。

#### 4.5.3 R1 定向验收（2026-11-24，Python FD）

- R1 新增测试 8 文件：**77 passed（16.57 s）**；受影响回归 35 文件（含 H2/H3）：**973 passed（85.59 s）**。
- 固定验收 `tests/test_r1d_v12_acceptance.py tests/test_mujoco_model_state.py tests/test_r1d_tuning_physics.py`：
  **24 passed（57.05 s）**；`tests/test_multi_robot_mpc.py tests/test_multi_robot_safety.py`：**76 passed（3.87 s）**。
- 基点既有入口：**5 failed / 56 passed / 1 skipped / 3 errors**，nodeid 与 B7 基点 6F+3E 相同
  （`test_refactor_shared_types.py` 已通过，基点 1F）→ **新增失败 0**。
- 全量 pytest（`EPISODE_ASSESSMENT_LEGACY_BASE=history`，Python FD）：
  **8 failed / 5235 passed / 10 skipped / 3 errors in 942.31 s**，失败 nodeid 与 B7 最终轮既有失败完全一致
  （`test_mujoco_loader.py` 3F + `test_multi_robot_sim_entrypoint.py` 3F+3E + `test_r1d_closed_loop.py` 2F）。
- 证据：`WF/evidence/review-1-fix/green/`（`r1-new-tests.log`、`r1-regression.log`、`r1-fixed-acceptance.log`、
  `r1-preexisting-nodeids.txt`、`full-pytest-r1.log`、`r1-full-failures.txt`）。

### 4.6 静态检查（B7）

| 检查 | 命令 | B7 结果（证据） |
|---|---|---|
| ruff | `python -m ruff check src/ tests/ scripts/` | 全量 **2048 errors**（基线 base **2074**，净 −26）；对 B1–B7 变更跟踪 py 98 + 未跟踪 py 27 逐项 delta：**NEW rules {}（0 新增）**；B7 修复 `scripts/tools/render_swing_hero.py` 的 1 条 net-new RUF100 后归零（`WF/evidence/B7/ruff.log`、`ruff-base.log`、`ruff-delta.log`） |
| mypy | `python -m mypy src/` | **224 errors / 65 files（checked 190）**（基线 base **229 / 65**，checked 186）；归一化后 ADDED **2**（均为既有 `mujoco` 缺 stub 的 `import-untyped` 同类：`src/sim/contact_observation.py`、`src/sim/robot_adapters/r1d_envs.py`）、REMOVED **7**（union-attr 2、arg-type 4、assignment 1），净 **−5**（`WF/evidence/B7/mypy.log`、`mypy-base.log`、`mypy-delta.log`） |

| R1 复跑 | 同上（2026-11-24） | ruff **2048 errors**（base 2074，净 −26）；变更跟踪 py 126 + 未跟踪 py 8 逐项 delta：**NEW rules {}（0 新增）**，REMOVED EXE001 4/TRY004 1/RUF100 25。mypy **224 / 65**（base 229/65）：ADDED **2**（`mujoco` stub 类 `import-untyped`：`src/sim/contact_observation.py`、`src/sim/robot_adapters/r1d_envs.py`）、REMOVED 7，净 −5。证据 `WF/evidence/review-1-fix/green/ruff-r1.log`、`ruff-delta-r1.log`、`mypy-r1.log`、`mypy-delta-r1.log` |

> 归因口径：不存在“无新增类别”式笼统结论；新增诊断逐条列出位置与类别，stub 缺失如实说明。

### 4.7 平台与后端限制

- 仅 **Linux x86_64** 复测；Windows/default 期望值与平台差异未复验，不得外推。
- B7 曾构建 C++ 扩展但最终验证在 `is_available=False`（Python FD）下运行；R1D 固定案例恒走 Python FD；
  跨后端等价性未验证。
- 所有规划/回合耗时均属**离线仿真量级**，不得称实时；无真机、无 DDS、无硬件在环。
- 无 Windows CI、无大规模并行调参环境；资源/并发相关结论仅限本机同文件系统。

## 5. 关键前后差分（可核验数字）

### 5.1 K-001：R1D torque 固定案例冻结值复测（B1）

- 修复前：`tests/test_r1d_v12_acceptance.py` **1 failed / 2 passed（57.47 s）**；
  冻结 face_speed `1.7893074867918355`，实测 `1.7893126535479662`（差 `5.17e-6`，超 `1e-12`）。
- 修复后：**3 passed（56.93 s）**；torque 单跑重复逐位一致（B1 证据）。
- 物理语义未变：接触步 259、`contact_distance=-0.007511915739458842` 不变；“refresh MuJoCo derived constants after overrides”
  修复保留；默认 expected `1.7893074935443316` 与 Windows-amd64 值未改、未外推。

### 5.2 B5：场景哈希重冻（有意变更，非“调参放宽”）

- `configs/scenarios/r1d_v12_active.yaml`（2026-11-23 注释）：
  `input_sha256` runtime 由 `8eafd10a…` → `e15fc79c…`；task 由 `522c487c…` → `b33a5d86…`。
- 原因：B5 将球/物理常量收敛到单一来源、修正目标元数据与有效物理身份，输入定义实际变化；
  旧 campaign 冻结输入不再逐字相等，只读保留、不回溯改写。
- 旧 campaign 身份/任务缓存：v2 task_id 冻结 `0ea44159cb1f41ddf714e21e3de86c4957fced9452862a7da235c2993a7001f7`；
  v3 严格校验且 `SCORING_CONTRACT_VERSION` 进入 campaign id。

### 5.3 B4：控制/异步语义变化

- 异步规划接受 1..`replan_interval` 的非空有效前缀（6/4/2/1 档），耗尽前提前重规划；过期、空前缀拒绝，不伪造控制行。
- `PlanResult` 显式 `outcome/failure_reason/error/generation`，旧代迟到结果不覆盖新代状态。
- `stop()` 超时保留 worker 身份，退出前拒绝 restart；事件屏障验证无双 worker/跨代发布。
- B-008：guard 改用请求的 `k_hit_current` 且首 plan 跳过（**有意行为变化**，测试覆盖 200/400 horizon 与临近击球边界）。
- CLI：失败非零退出；`--fail-on-zero-success` 为 opt-in（默认退出行为兼容）；`timed_out` 走独立状态。
- **B-007（refine 语义，2026-11-25 合并预检补列 MC-02）**：refine 结果不再覆写 `_p_hit`/`_k_hit`，
  只写入 `_refine_suggestion`；命中时刻/参考量只由当次规划决定，refine 仅作建议保留。
- **远段 JT 时域翻倍（2026-11-25 合并预检补列 MC-02）**：`replan_core.py` 的 `jt_horizon` 在远段由
  `replan_interval` 改为 `2*replan_interval`，属 RM65 主路径执行语义变化。
- **口径（MC-02）**：上面两条与其余 B4 变化都是整改前后语义差异，端到端证据是单元测试与 14 个未改动的
  RM65 闭环测试文件（2ac4549 上 226 passed / 4 skipped，2026-11-24 报告期）；**RM65 历史命中率数字对应整改前
  语义，不得当作当前能力或当前复测结果**（§7.1“未重跑 campaign”只说明实验规模，未点明这一点）。

### 5.4 B3：安全证据与执行状态（新增，不覆盖旧语义）

- 新增 `safety_evidence` v1（12 键）：applicability/sampling_complete/executed_physical_steps/observed_forbidden_contact_steps/
  initial_forbidden_contact/first_observed_forbidden_contact/events/safety_stop_count/emergency_stop_count/incomplete_reasons 等；
  缺证据为 `null`、不填 0。
- 评分契约：`legacy_v1` 19 键逐字段不变；R1D 安全评分 v2 = 23 键、fail-closed；`safety_stop_count` 每回合 0/1；
  `emergency_stop_count` 只消费 `PredictiveSafetyFilter` 生命周期内既有制动触发计数（非真机物理停止）。
- 运行状态：顶层 `execution_outcome`/`status`/`execution_stop_reason`；运行状态与科学评分分开，`completed` 含 miss。

### 5.5 B6：执行层安全语义与 history 记录

- **C-003/C-008**：RM65 `SimComponent` 在 `step_full` 后仅按 `xpos[:,0] > XWallSpec.limit` 锁存
  `execution_stop_reason="x_wall_violation"`，runner 下一步停止；**删除额外 PD `step_full` 推回**（每次 execute 至多一个 dt）；
  自定义墙阈值生效，R1D（无墙）分支保持。测试 `tests/test_execution_x_wall_stop.py` 10 例。
- **C-004**：`advance_ball(elapsed_s)` 使用固定 `q_hold` 并统一记录六类 history（X/U/ball_pos/ball_vel/tcp_speed/tau），
  `post_hit` 真实组件六类、legacy 四类；`elapsed<=0` 返回 0。测试 `tests/test_first_plan_flight_history.py` 7 例。
- **B7 口径更正（替代 B6 初版担忧）**：评价协议分支（`evaluation_protocol is not None`）固定
  `post_hit_steps=0`/`post_hit_skipped_reason="evaluation_protocol"`，从不调用 `run_post_hit`；
  `first_plan_flight=True` 在评价协议下直接 ValueError。新增 post_hit tcp/tau 仅存在于**非评价**运行的内存 history，
  不落盘（snapshot 数组白名单无 tcp/tau）、无科学指标消费者。运行期探针（`evidence/B7/c004-branch-mutex.json`）：
  固定 seed42 评价模式 torque/position 均 `post_hit_calls=0` 且 evaluation 存在（torque `status=ok`/`total_steps=270`，
  position `status=ok`/`total_steps=318`）；非评价模式 `post_hit_calls=1` 且 evaluation 为 None。
  → **C-004 对评价派生指标（control_effort/settle 等）无影响**；B6 前派生指标历史数值在现有证据中不存在，
  不编造“前后数值”，最终对账 disposition=fixed、status=closed（`reports/final-findings.yaml`）。

## 6. 文档与治理（附加授权范围）

- 新增正式治理文档 `docs/agent_maintainability_governance.md`（研究笔记迁移：结论、一手来源逐条访问核对、
  实证限制、项目观察已处理/保留/待验证、文档分工、检查与例外、收敛/验收标准），并在 `docs/README.md` 路由。
- `skills/framework_design.md` 增“可维护性治理”小节（深接口、按变更场景判断耦合、导入/依赖检查与合理例外、
  任务导航、单一事实来源、持续收敛）；`skills/file_management.md` 增“文档与导航维护规则”（可达性与入链同步、
  引用源码用符号/模块不写易漂移行号、历史数字带日期与平台、sim 临时值不得当硬件权威），并将旧“新建源文件必须配镜像测试”
  改为“复用已有行为/依赖测试，只有实际缺口才补测”；`experiment_design.md`/`experiment_log.md` 同步措辞/模板说明。
- 文档事实修正：F-003/F-004/F-005/F-006/F-007、C-005 已由 B6 修复；B7 复核探针：项目自有文档
  （`docs/ skills/ AGENTS.md src/ scripts/ README.md`）**132 文件/450 链接 → 0 broken / 0 anchor / 0 placeholder**；
  全仓 86 broken + 31 anchor + 3 placeholder 全部在 `assets/`（vendored 第三方，不修）。
- `skills/paper_writing.md` 旧“执行后 PD 推回”与合并 β 列表已按 B6 新语义修正（F 系列授权同步）。
- 正式报告落盘本文件后，`docs/README.md` 与 `docs/experiments/README.md` 已添加/保留路由行。

## 7. 限制与未运行实验

### 7.1 未运行/不可声称

- **真机**：RM65 与 R1D 均未连接、未上电、未发 DDS；R1D G3 实机只读/G4 冻结/G5 验收均未启动；
  本报告任何结论不得表述为“实机验收/已具备真机能力”。
- **Windows**：未复测；历史 Windows 冻结值与默认 expected 保留，不得据 Linux 结果外推。
- **跨后端**：B7 最终验证为 Python FD；C++ 扩展仅用于基点既有失败复现与构建验证，未做跨后端等价性对比。
- **实验规模**：未跑大规模调参、未重跑 campaign/留出集/论文实验；相关设计文档仍为“设计存档，未运行”。
- **47 条对账**：`reports/final-findings.yaml` 已生成 47 条（fixed 46 / retained_with_evidence 1 / refuted 0，全部 closed）；
  其中 C-005 为保留兼容双口径不改判据（`retained_with_evidence`），其余为 fixed。
- **C-006**：仅解析期入口拒绝 KF 错配；绕过 `resolve_v12_config` 直接构造 perception dict 的手工脚本不保证。
- **C-004 派生指标**：评价分支与 post_hit 互斥，已确认对评价派生指标不可达；非评价路径新增内存 history 不落盘、无消费者。
- **B2 R1D v1 兼容投影**：字段集有限（缺 metadata/tcp_pos/hit_step/dt），R1D 图资产消费者已优先规范 `v12_episode.npz`；
  兼容投影保留供旧目录回退与显式 legacy 读取。
- 本地已合入 main、未推送远端、未改写原工作区用户改动（2026-11-25 勘误：原“未合并 main”已过期）。

### 7.2 已知既有失败/环境噪声

- 基线既有失败（`validation-base` 上 6 failed + 3 errors）与 `tests/test_mujoco_loader.py` 3 failed 均为既有问题，
  不属本次引入；逐 nodeid 见 `WF/evidence/B7/base-preexisting.log`、`base-extra-failures.log` 与 `reports/B7.md`。
  **R1 更正**：其中 `tests/test_refactor_shared_types.py::test_v12_episode_result_fields_and_default_factories`
  仅在**基点**失败，B7 最终轮与 R1 轮均已通过；不得再列为当前失败（B7 报告 §9 的旧表述已由 B7 §9 更正记录与 R1 §10 覆盖）。
- ruff/mypy 的既有告警为存量；本次新增诊断为 0（ruff）/2 条同类 mujoco stub 缺失（mypy，已在 §4.6 归因）。

## 8. 复现命令与证据路径

### 8.1 命令

```bash
# 环境（task worktree）
cd /data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-v1
PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python

# 全量测试（B7 最终，Python FD 后端）
EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history \
  PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -q tests/

# H2/H3 评估契约
EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history \
  $PY -m pytest -q tests/test_episode_assessment_equivalence.py tests/test_episode_assessment_baseline_contract.py

# 固定案例验收与 B5 物理/身份定向
$PY -m pytest -q tests/test_r1d_v12_acceptance.py tests/test_mujoco_model_state.py tests/test_r1d_tuning_physics.py

# 静态检查
$PY -m ruff check src/ tests/ scripts/
$PY -m mypy src/
```

### 8.2 证据路径（任务记录，不随仓库提交）

| 内容 | 路径 |
|---|---|
| 批次报告 B1–B7 | `WF/reports/B1.md`…`B7.md`、`B2-completion.md` |
| 47 条最终对账 / A1–A20 | `WF/reports/final-findings.yaml`、`WF/reports/final.md` |
| B7 环境/后端 | `WF/evidence/B7/environment.txt`、`environment-final.txt`、`build-ext.log`、`base-build-ext.log` |
| B7 全量测试/基线/flake | `WF/evidence/B7/full-pytest-final.log`、`full-pytest.log`、`base-preexisting.log`、`base-extra-failures.log`、`flake-interrupt*.log/.md` |
| B7 静态检查 | `WF/evidence/B7/ruff*.log`、`mypy*.log` |
| B7 文档与对账审计 | `WF/evidence/B7/docs-audit.md`、`scientific-audit.md`、`reconciliation-draft.yaml`、`reconciliation-flags.md`、`formal-report-draft.md` |
| H1/B1 探针/归因 | `WF/evidence/B1/probe_h1_attrib.py`、`probe_h1_repeat.py`、`h1-attrib/attrib-report.json` |
| B2–B6 证据 | `WF/evidence/B2/`、`evidence/B2-completion/`、`evidence/B3/`、`evidence/B4/`、`evidence/B5/`、`evidence/B6/` |

## 9. 交付状态

- 代码/测试/文档改动：见 `reports/final-findings.yaml` 与 B1–B7 报告；B7 检查点提交 SHA/tree/父提交/身份与保护复核见 `reports/B7.md`。
- R1（第一轮集中审查返修）：9 组问题修复与验证见 §10 与 `reports/review-1-fix.md`；新临时审查 checkpoint 记录见该报告。
- R2（第二轮集中审查返修）：6 组问题修复与验证见 §11 与 `reports/review-2-fix.md`；新临时审查 checkpoint 记录见该报告。
- R3（第三轮、最后一轮集中审查返修）：5 组问题修复、真实入口 RED→GREEN 探针、全量/定向/静态验证与文档收口见 §12 与 `reports/review-3-fix.md`；新临时审查 checkpoint 记录见该报告。
- 定点验收（2026-11-24）：Codex 第三轮（最后一轮）五项定点验收全部通过——主审 R3-01 关闭、standards R3-02 关闭、
  spec R3-03..05 关闭（fixed commit `29473271e6c2bbd655ea3b70da6ec87686836aa5`、tree `121711a76920a828b66cb5d4b6a05e4f03e1e2a2`；
  证据 `WF/evidence/review-3-verification/`；三轴矩阵分别独立执行、数量不可相加，详见 §13）。未启动第四轮审查。
- 本地已合入 main、未推送远端（2026-11-25 勘误：原“未合并主分支”已过期）；成品按已批准流程整理为相对基点的单提交，整理完成后等待用户验收（本次文档终态与 EOF 格式收尾见 `WF/reports/delivery-preparation.md`）。本报告不代表真机验收。

## 10. 第一轮集中审查返修（R1，2026-11-24）

- 输入：`WF/evidence/review-1/primary.md`（产物边界 + 独立回归，R1-01/R1-02）、`spec.md`（6 组，R1-03..R1-08）、
  `standards.md`（S-01=R1-03、S-02=R1-09）。
- 实现位置：task worktree（branch `codex/r1d-sim-integrity-v1`，被审 checkpoint `0c5fe338…`），RED 探针先于修复复现，
  修复后同一探针转绿；完整逐项表、命令与证据见 `reports/review-1-fix.md`。

### 10.1 逐项处置

| ID | 问题（摘要） | 处置 | 关键符号/文件 | 持久测试 |
|---|---|---|---|---|
| R1-01 | legacy 分类与数据读取未共用锁；null 版本降级 legacy | 锁内分类+物化、键存在即协议信号 | `artifacts/consumer_io.py`、`transaction.py`、6 消费者 | `test_artifact_legacy_transition.py` 等 |
| R1-02 | 锁创建后 write/fsync 异常泄漏 | 异常只清本次新建锁、不登记 | `transaction.py::acquire_artifact_lock` | `test_episode_artifact_transaction.py` |
| R1-03 | v3 task 物理身份用 campaign 文件摘要复制 | 真实构建/覆盖派生 per-task identity，唯一物化内核 | `scripts/exp/r1d_tuning_cases.py`、`r1d_tuning_schema.py` | `test_effective_physics_identity_v3.py` |
| R1-04 | 结果投影丢终止事实、CLI 忽略结构化失败 | 保留 execution_stop_reason/error，CLI 结构化退出码 | `episode/results.py`、`scripts/rm65_mpc_v12.py` | `test_results_status_propagation.py`、`test_rm65_cli_status_exit.py` |
| R1-05 | 物理步计数取 on_step 次数、无权威时钟 | 时间合同 + live data.time 权威步数 + 漏采原因 | `contact_observation.py` | `test_contact_observation_gap_detection.py` |
| R1-06 | observer 停止未进 safety_evidence；emergency 终值不一致 | 单源 `_finalize_phase_safety` 计入 observer.stop_reason | `episode/execution.py`、`post_hit.py` | `test_episode_safety_evidence.py`、`test_post_hit_deadline.py` |
| R1-07 | 评分合同版本缺 robot 作用域 | `_resolve_run_contract_version(..., robot_id)`：RM65 legacy_v1 | `episode/execution.py`、`scoring.py`（不改） | `test_episode_assessment_current_behavior.py` |
| R1-08 | mpc.step 后无 deadline/planning_failed 拦截；post_hit/recovery 无 deadline | runner 检查点 2.1b/2.6/2.7 + 三阶段 deadline，恢复超时记录 | `episode_runner.py`、`post_hit.py`、`recovery.py` | `test_runner_deadline_planning.py`、`test_post_hit_deadline.py` |
| R1-09 | 标称球参数只进执行、预测器仍常量 | 同一 `BallPhysicsConfig` 接执行/主规划/独立 factory 预测 | `ball_predictor.py`、`profile_sim_env.py`、`profile_planning_env.py`、`r1d_envs.py`、`physics.py` | `test_r1d_ball_physics_prediction.py`、`test_r1d_config_single_source.py` |

### 10.2 R1 验证（与 B7 同环境，Python FD）

- R1 新测试 8 文件：**77 passed in 16.57s**；受影响回归 35 文件（含 H2/H3 48）：**973 passed in 85.59s**。
- 固定验收：acceptance+model_state+physics **24 passed in 57.05s**；multi_robot mpc+safety **76 passed in 3.87s**。
- 基点既有入口：**5 failed / 56 passed / 1 skipped / 3 errors**（nodeid 与 B7 基点 6F+3E 相同；`test_refactor_shared_types.py` 通过，基点 1F）→ 新增失败 0。
- 全量 pytest：**8 failed / 5235 passed / 10 skipped / 3 errors in 942.31 s**（失败 nodeid 与 B7 既有 8F+3E 完全一致，新增 0）；
  ruff 2048（base 2074，逐文件归一化 **新增 0**）；mypy 224/65（base 229/65，ADDED 2 条同为 `mujoco` stub 类 `import-untyped`）。
  逐文件日志见 `WF/evidence/review-1-fix/green/`。
- H1/H2/H3：H1 未重跑（双 checkout 仍 clean），H2/H3 在受影响回归中通过，冻结值未重录。

### 10.3 R1 行为差分（预期内）

- 终止事实：lossy metrics 投影下 `execution_outcome/status/execution_stop_reason` 不再被二次归一为 completed/ok/null。
- CLI：产物写成功后 failed/cancelled/timed_out 退出码 1（R1D overlay 1；R1D legacy 从 payload 结构化键映射）。
- 安全证据：observer 因禁止接触停止时 `safety_stop_count=1`、`emergency_stop_count` 取同一 assembly 终值。
- 合同版本：RM65 默认 `legacy_v1`（不再被 v3/R1D safety_evidence 否决），R1D 默认 v3 且 R1D 专用 env 版本对 RM65 拒绝。
- 物理身份：v3 task identity 变为逐条件真实身份；v2 task_id/to_dict 与 HEAD 逐字节相同（旧 campaign 不升级）。
- 球物理：执行与三条预测入口使用同一标称球参数（0.0343 m / e=0.70 / μ=0.90）；显式 PhysicsOverride 仅改执行弹跳。

### 10.4 R1 限制

- 读锁要求产物父目录可创建 `.<name>.artifact.lock`（真正只读介质上消费者会失败/ArtifactBusyError）。
- 身份修复未端到端跑真实 v3 campaign/回合（合同约束）；物化每条件一次真实模型构建（约 0.25 s）。
- 协作式软 deadline 无法抢占求解器内部原生调用；恢复超时用固定 `failure_reason="timed_out"`（RecoveryOutcome 7 字段契约被冻结）。
- Windows 未运行；H1 不重跑；不输出算法优劣/真机验收结论。

### 10.5 R1 检查点提交

- 相对被审 checkpoint `0c5fe338b741797624ef1a1cecad13ad4dde5b3a`：41 files changed, 5775 insertions(+), 446 deletions(-)；
  author/committer `Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`；提交后 worktree clean；未 merge、未 push。
- 该检查点的最终 SHA/tree/parent 以任务记录 `WF/reports/review-1-fix.md` §5 与
  `WF/evidence/review-1-fix/r1_verification.json` 为准（本报告不内嵌自身提交 SHA，避免修订时的自引用不一致）。
- 保护核对（R1 end）：12/12 用户文件 sha256/bytes OK、原工作区 status 与快照逐行一致、hold sha256 未变、
  history/base-e3/validation-base clean（`WF/evidence/review-1-fix/protection-check-end.txt`）。

## 11. 第二轮集中审查返修（R2，2026-11-24）

- 输入：`WF/evidence/review-2/primary.md`（R2-01 渲染元数据、R2-02 统计混代）、`spec.md`（R2-03..R2-06，
  含三个可直接复制的实际入口反例）、`standards.md`（R2-STD-01 离线 verify/rescore 物理身份绑定）。
- 实现位置：task worktree（branch `codex/r1d-sim-integrity-v1`，被审 checkpoint `41e2ce38…`）；先建立失败测试/探针
  复现，再修复并转绿；完整逐项表、命令与证据见 `reports/review-2-fix.md`。

### 11.1 逐项处置

| ID | 问题（摘要） | 处置 | 关键符号/文件 | 持久测试 |
|---|---|---|---|---|
| R2-01 | 渲染 canonical NPZ 丢权威主 JSON 元数据 | 同一持锁视图取主 payload（`read_json(ARTIFACT_JSON_NAME)`），保留已登记 sidecar/legacy | `scripts/tools/render_swing_hero.py::_read_protocol_episode` | `tests/test_render_swing_hero_metadata.py` |
| R2-02 | 统计 mode 预筛与科学字段两次读取可混代 | 每目录单次受控物化（单锁单 generation），预筛与 per-seed 共用快照 | `scripts/extract/extract_r1d_smoke_stats.py::_materialize_artifact`/`collect_case_stats` | `tests/test_extract_r1d_mode_generation.py` |
| R2-03 | verify/rescore 未绑定实际生效物理身份 | 公共验证边界核对 completion/v12 产物物理身份（version/hash），冲突/缺失→invalid；v2 兼容 | `scripts/exp/tuning_evidence/verify.py::_require_physics_identity_binding` | `tests/test_tuning_evidence_physics_identity_binding.py` |
| R2-04 | deadline 未覆盖 post_plan/filter/multi-step 内部循环等边界 | 同一绝对 deadline 贯穿 runner 10 检查点、advance_ball 逐物理步、post_hit/recovery 循环边界 | `episode_runner.py`、`sim_component.py::advance_ball`、`post_hit.py`、`recovery.py` | `test_runner_deadline_planning.py`、`test_advance_ball_deadline.py`、`test_post_hit_deadline.py` |
| R2-05 | 取消事实不阻止后续阶段；CLI 中断无 attempt 记录 | 共享 `run_control.CancellationToken` 贯穿 runner/首飞/post_hit/recovery；CLI 三路径 KeyboardInterrupt 写 cancelled attempt 后原样抛出 | `src/ilqt/run_control.py`、`episode_runner.py`、`post_hit.py`、`recovery.py`、`scripts/rm65_mpc_v12.py` | `test_runner_cancellation.py`、`test_phase_cancellation.py`、`test_rm65_cli_status_exit.py` |
| R2-06 | RM65 结果投影丢失已知紧急制动计数 | `build_result` 在归一前提升同一生命周期的 `emergency_stop_count`（0/正值保留，未知 None 不补 0） | `src/sim/episode/results.py::build_result` | `tests/test_results_status_propagation.py` |

### 11.2 R2 验证（与 B7/R1 同环境，Python FD）

- R2 新增/扩展测试 12 文件：**183 passed in 1.73s**；H2/H3+current_behavior **59 passed**；产物/消费者 246 passed；
  acceptance+physics 24 passed；multi_robot 76 passed；兼容/生命周期/结构/安全证据 205 passed；verify/统计相关 175 passed/2 skipped。
- 全量 pytest：**8 failed / 5301 passed / 10 skipped / 3 errors in 947.34s**，失败 nodeid 与 R1/B7 既有失败完全一致（新增 0）。
- ruff 2042（R1 2048 / base 2074，逐文件归一化新增 0）；mypy 224/65（与 R1 归一化集相同，新增 0）。
- H1 未重跑（双 checkout 仍 clean）；冻结值未重录。

### 11.3 R2 行为差分（预期内）

- 渲染：默认读取 canonical R1D NPZ 即得到 robot/关节/dt/seed/mode 与真实 `hit_step`（不再默认为 RM65 或 argmin 回退）。
- 统计：mode 判定与命中/分母来自同一 generation，跨代覆盖不再混入另一模式样本。
- 验证：v3 物理身份冲突的 completion 由 validated/ok 变为 invalid（`EvidenceIntegrityError`），不再出现“worker 拒绝而离线 verify 通过”。
- 超时/取消：post_plan/filter/advance_ball/post_hit/recovery 边界到期不再执行该步；取消优先于超时；CLI 中断写 cancelled attempt 并非零退出（原异常仍抛出）。
- 结果投影：已知紧急制动 0/正值落盘仍为 0/正值（不再被归一为 null）。

### 11.4 R2 限制

- 协作式检查只能覆盖“返回 Python 后”的边界；`mpc.step`/单个 `execute`/原生求解器内部不可抢占（既有合同）。
- `advance_ball` 的 deadline 透传依赖签名探测，旧单参测试替身保持原调用面；统计只物化 JSON（不消费 NPZ）。
- 物理身份比较大小写不敏感、version 精确；v2 缺字段保持兼容；R1D 与 RM65 的紧急制动计数同源不相加。
- Windows 未运行；H1 不重跑；不输出算法优劣/真机验收结论。

### 11.5 R2 检查点提交

- 相对被审 checkpoint `41e2ce38009fd3d7594a28fdde86721efbb3396f` 的任务内临时审查提交：**26 files changed, 4153 insertions(+), 358 deletions(-)**；author/committer
  `Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`，提交后 worktree clean；未 merge、未 push。
- 该检查点的最终 SHA/tree/parent 以任务记录 `WF/reports/review-2-fix.md` §5 与
  `WF/evidence/review-2-fix/r2_verification.json` 为准（本报告不内嵌自身提交 SHA，避免修订时的自引用不一致）。
- 保护核对（R2 end）：12/12 用户文件 sha256/bytes OK、原工作区 status 与快照逐行一致、hold sha256 未变、
  history/base-e3/validation-base clean（`WF/evidence/review-2-fix/protection-check-end.txt`）。

## 12. 第三轮集中审查返修（R3，2026-11-24，最后一轮）

- 输入：`WF/evidence/review-3/primary.md`（R3-01 + 准确性收口）、`standards.md`（R3-STD-01/R3-02）、
  `spec.md`（R3-SPEC-01..03 = R3-03/04/05）。返修起点：被审 checkpoint `0141d5a795052940275a444d5ebbbe7fbae84d82`
  （tree `3043202640492471cd08708f08494e78af5a6b87`）；先复现 RED，再在同一真实入口转 GREEN；
  完整逐项表、命令与证据见 `reports/review-3-fix.md` 与 `WF/evidence/review-3-fix/`。

### 12.1 逐项处置

| ID | 优先级 | 状态 | 根因 → 修复要点 |
|---|---|---|---|
| R3-01 | P1 | ✅ fixed | 统计按模式过滤目录后仍把被拒目录的快照传给 `all_seeds` 合并（manifest/CSV seed 回流另一模式物理字段）→ `collect_case_stats` 过滤 `artifact_dirs` 时同步收敛 `materialized` 快照；被拒快照不参与统计，期望 seed 仍按 missing/error 记账，不删行/不虚增成功率 |
| R3-02 | P2 | ✅ fixed | `_v12_artifact_physics_identity` 把“未声明 v12 产物”与“已声明但 `physics_identity` 缺失/null”都压成 None，`_require_physics_identity_binding` 于是跳过产物检查 → 引入三态值对象；v3 正常终态（ok/failed 且 task 有有效 hash）下已声明产物缺身份/null/非法一律 `EvidenceIntegrityError`（phase invalid）；match/conflict、v2、未声明产物与 timeout/error/interrupted 边界不变 |
| R3-03 | P1 | ✅ fixed | 取消令牌只到 runner 未进 `advance_ball` 内部循环、公共 facade 无参数 → `run_v12_episode` 增 keyword-only `cancellation`；`_advance_ball_with_deadline` 与 `SimComponent.advance_ball` 逐物理步检查（取消优先于 deadline）；首飞中取消只保留已完成步（探针 4→1 步） |
| R3-04 | P1 | ✅ fixed | filter/execute 后的协作终态 break 早于安全事实采集，超时/取消覆盖同一步 X 墙/观察器违例 → runner 先记录 filter/execute 结果（违例步 `step_count+1`、不计 `safe_steps`），再判协作终态；终止优先级 execution_stop > unsafe > cancelled > timeout；post_hit 消费 `execution_stop_reason` 锁存，匹配结果不再归一为 completed |
| R3-05 | P1 | ✅ fixed | prepare 前已折算 deadline，但 prepare 返回/不可达早退无终态检查，直接 completed/ok → prepare 返回后立即判定（取消优先）；命中在不可达早退/组装/首规划前返回 `build_early_stop_result`（timed_out/wall_timeout 或 cancelled，status=error），保留 `unreachable` 真实事实、不组装/不规划/不伪造轨迹与停止次数；正常不可达仍 completed/ok |

同批准确性/文档收口：`src/sim/artifacts/README.md` 统计消费者路由改为真实 `_materialize_artifact`；
`reports/review-2-fix.md`/`r2_verification.json` 的 mypy 引用更正为真实最终日志与主审复核证据；
正式报告按 plan §10 改名 `2026-11-24-r1d-sim-integrity.md` 并同步活跃索引；`src/ilqt/README.md` 补 `run_control.py` 职责；
`tests/test_episode_decomposition.py` 登记 facade 追加的 keyword-only `cancellation`（只追加可选参数，未放宽断言）。

### 12.2 R3 验证（与 B7/R1/R2 同环境，Python FD）

- 真实入口 RED→GREEN：4 个审查探针全部转绿（日志 `WF/evidence/review-3-fix/green/probe-*.log`）：
  首飞取消 4→1 物理步；X 墙+timeout/cancel → `execution_stop`/`x_wall_violation`/`safe_steps=0`/`safety_stop_count=1`/failed；
  filter 拒绝+timeout → unsafe/failed；prepare 不可达+timeout/cancel → `timed_out`/`cancelled` + error；
  v12 身份 missing/null/conflict → `EvidenceIntegrityError`/phase invalid。
- R3 新增测试 6 文件（extract 过滤回流、verify v12 身份、advance 取消、facade 取消、runner 安全事实、prepare 早退）：**56 passed in 0.93 s**（`green/r3-integration-newtests.log`）。
- 定向受影响矩阵（cwd=task worktree，`EPISODE_ASSESSMENT_LEGACY_BASE=history`）：
  `test_episode_assessment_compat/decomposition/failure_lifecycle/runner/first_plan_flight_history/post_hit_deadline/phase_cancellation/runner_deadline_planning/runner_cancellation/advance_ball_deadline/episode_safety_evidence/results_status_propagation/rm65_cli_status_exit`
  → **311 passed in 23.28 s**；`test_render_swing_hero_metadata/extract_r1d_mode_generation/tuning_evidence_physics_identity_binding/tuning_evidence_identity_v3/r1d_tuning_evidence_pipeline/r1d_tuning_evidence/r1d_paper_smoke_contract/r1d_statistics`
  → **119 passed, 1 skipped in 117.34 s**；H2/H3 + current_behavior + contact observation + acceptance/model_state/physics + multi_robot
  → **190 passed in 62.38 s**。
- **全量 pytest**（`green/full-pytest-r3.log`）：**8 failed, 5357 passed, 10 skipped, 1324 warnings, 3 errors in 938.31 s**（`green/full-pytest-r3.log`）；失败 nodeid 与 R1/R2/B7 完全一致（`tests/test_mujoco_loader.py` 3F 基点既有、`tests/test_multi_robot_sim_entrypoint.py` 3F+3E 基点既有、`tests/test_r1d_closed_loop.py` 2F 基点既有），R3 新增测试 56 条全通过、**新增失败 0**。
- **ruff**：全仓 **2042 errors**（R2 2042），R3 改动/新增 15 个 py 文件逐文件 delta **NEW rules {}（0 新增）**；
  **mypy**：`src/` **224 errors / 65 files（checked 191）**，对 R2 最终集 **ADDED 0 / REMOVED 0**（新增文件无新诊断）。
- H1 未重跑：history `e8416ef`、base-e3 `148a921f` 均 clean，保留 B1 的 1 failed/25 passed 与 active-DOF 归因。

### 12.3 R3 行为差分（预期内）

- 修复前“超时/取消覆盖同一步安全违例”是非预期行为；修复后该步按安全失败报告（hard safety 优先），
  `safe_steps` 不再把违例步计为安全、`safety_stop_count=1`，属合同“违例已完成步保留真实轨迹但不计安全步”的落实。
- prepare 阶段超时/取消由 completed/ok 变为 timed_out/cancelled + error（无合法轨迹时只写 attempt，不伪造 v2 产物）。
- 统计侧被拒模式样本从“ok/100%”变为 missing/error（分母 0、rate None）；同代同模式正常样本结果不变。
- v12 已声明产物缺身份在 v3 正常终态由 validated 变为 invalid；match/conflict、v2、未声明产物与异常终态不变。
- 正常路径（无超时/取消、无安全违例）行为逐字不变：runner metrics、acceptance 固定案例、H2/H3 冻结 legacy 全字段对照继续通过。

### 12.4 R3 限制（如实记录）

- 协作式 deadline/取消只能在“返回 Python 后”的边界生效；`mpc.step`/单个 `execute`/原生求解器内部不可抢占（既有合同）。
- post_hit 若要在打后段产生**新的** X 墙锁存，仍依赖组件内 `execute`/观察器路径（真实打后段走 `step_full`，本批消费同一锁存事实，未新增打后独立 X 墙检查）。
- `advance_ball` 的 cancellation/deadline 透传依赖签名探测；旧单参测试替身保持原调用面。
- R3-05 的 R1D 早退复用既有 `_finalize_unreachable_safety_evidence` 初始证据边界；测试基线为 RM65 真实 prepare。
- 统计只物化 JSON（不消费 NPZ）；v2 物理身份缺字段保持兼容；Windows 未运行；未跑真实 campaign；无算法优劣/真机验收结论。

### 12.5 R3 检查点提交与保护

- 相对被审 checkpoint `0141d5a795052940275a444d5ebbbe7fbae84d82` 的任务内临时审查提交（保留祖先、不 squash）；
  最终 commit/tree/parent/stat 与 author=committer 记录见 `WF/reports/review-3-fix.md` §5 与
  `WF/evidence/review-3-fix/r3_verification.json`（本报告不内嵌自身提交 SHA，避免修订时自引用不一致）；提交后 worktree clean。
- 保护核对（R3 end）：12/12 用户文件 sha256/bytes OK、原工作区 status 与快照逐行一致、hold sha256 未变、
  history/base-e3/validation-base clean（`WF/evidence/review-3-fix/protection-check-end.txt`）；未连硬件/上电/DDS、未恢复旧 campaign、未装依赖、未 merge/push。

## 13. 第三轮定点验收（Codex，2026-11-24）

- 性质与范围：对受到审查的固定 checkpoint（commit `29473271e6c2bbd655ea3b70da6ec87686836aa5`、tree
  `121711a76920a828b66cb5d4b6a05e4f03e1e2a2`、增量起点 `0141d5a795052940275a444d5ebbbe7fbae84d82`）
  执行第三轮五项定点验收，不启动第四轮全面审查；验收前 `git status` 干净，且验收过程中未修改源码/测试/Git。
- 三轴独立结果（分别执行、分轴记录，数量不可相加冒充唯一总量；证据 `WF/evidence/review-3-verification/`）：
  - **主审：R3-01 关闭**。`collect_case_stats` 过滤 artifact_dirs 时同步过滤 `materialized`，仅允许已接受的同代快照
    进入 `_seed_entry`；原 `filtered_snapshot_probe.py` 逐字重跑，双向模式 × manifest/CSV 四例均恢复
    missing、`n_valid=0`/`denominator=0`/`rate=None`，期望 seed 保留且无另一模式字段回填。新 filtered_snapshot、
    原双读竞态、公共 smoke 统计、固定 acceptance 与 H2/H3 兼容 6 文件：**75 passed in 65.31 s**（exit 0）。
  - **Standards：R3-02 关闭**。已声明且摘要核验通过的 v12 产物，在 v3 正常终态缺失/显式 null/非法身份时由公共
    verify/rescore 入口拒绝、phase 隔离为 invalid；原四组摘要链探针复跑并另加 8 组非法身份（数组、字符串、空映射、
    缺/错 version、缺/null/整数 hash）全部 `EvidenceIntegrityError` + invalid。独立 pytest 4 文件 **66 passed in 2.16 s**，
    12 组脚本探针单列（不并入 pytest 数量）；未声明产物、v2 兼容与异常终态边界保持。
  - **Spec：R3-03..05 关闭**。R3-03：首飞逐步取消 real 探针 4→1 物理步、history 1 步、stop 1 次；R3-04：X 墙锁存
    与 timeout/cancel 同边界保持 `x_wall_violation`、`safe_steps=0`、`safety_stop_count=1`、failed，新增 runner/post_hit
    × observed_forbidden_contact/observation_error × timeout/cancelled 8 例与 filter reject × timeout/cancelled 2 例均保留
    安全原因；R3-05：真实 RM65 prepare 不可达 + timeout/cancel → `timed_out`/`cancelled` + error，正常不可达仍
    completed/ok，R1D prepare 正负对照通过。独立定向 **157 passed in 1.29 s**（公共入口/双机器人/同边界/prepare 正负探针）。
- 其余事实未改变：全量 pytest 仍为 **8 failed / 5357 passed / 10 skipped / 3 errors**（失败 nodeid 均为已证实历史失败，
  新增 0）；静态仍为 **ruff 2042 errors、mypy 224 errors / 65 files**（相对 R2 新增 0；相对 base 仅 2 条 MuJoCo 缺 stub
  诊断已归因），不宣称全仓测试全绿或静态全绿。Windows/硬件/campaign 未运行；无算法优劣或真机验收结论。
