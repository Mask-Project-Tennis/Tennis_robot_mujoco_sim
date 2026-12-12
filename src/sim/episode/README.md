# episode — V12 闭环 episode 层

## 当前阶段（B2：阶段拆分）

`run_v12_episode` 原本是约 778 行的单体函数（`src/sim/v12_episode.py`
L703-1480）。B2 把它拆成下列阶段模块；旧路径只保留 facade：

| 模块 | 职责 | 稳定入口 |
|------|------|----------|
| `preparation.py` | 运行时覆盖解析、`build_v12_robot`、限位应用、机器人/场景事实、发球（RNG 唯一创建/消费）、击打点 + IK 余量过滤、候选窗口/Tube、球速扰动、环境重置与球初态 | `prepare_episode(config, *, 9 个覆盖参数, robot_builder=...)` → `EpisodePreparation` |
| `assembly.py` | MPCConfig/MPCController、感知/安全/执行组件、`EpisodeRunner`、轨迹记录 hook 组装；RM65/R1D 分支差异；感知模式先构造唯一 `build_episode_perception(world)` 再复用；B1 起执行组件构造不再接收 MPC 参数（MPC 仍由装配层唯一构造，仅供规划与恢复快照） | `assemble_episode(prep, *, mpc_controller_cls, sim_component_cls, dump_trajectory, post_exec_hooks, perception=None)` → `EpisodeAssembly` |
| `hooks.py` | `TrajectoryRecorder` 构造、`on_executed_hooks`（记录类）与 `post_exec_hooks`（诊断类）分槽、球初态 history 播种 | `build_execution_hooks(prep, *, dump_trajectory, post_exec_hooks)` → `(recorder_or_none, on_executed_hooks, post_exec_hooks)` **3 元组**（仅 `dump_trajectory` 非 None 时构造 recorder）；`_seed_ball_history(...)` |
| `post_hit.py` | 击打后 20 步保持（stop_reason 门控 + 协作取消/deadline + 逐帧 recorder）；每步先经 `assembly.safety.filter`，物理步进/权威 physical_step/运动学刷新/X 墙/六类 history 经 `SimComponent.execute_post_hit_step` | `run_post_hit(prep=, assembly=, run_metrics=)`、`post_hit_hold_control(...)`、`_apply_post_hit_phase`、`_execute_post_hit_hold`（`_run_post_hit_hold` 为薄入口） |
| `execution_safety.py` | 规划候选的执行安全事实（I1/B3）：克隆执行环境只读视图，对完整 `(X, U)` 逐步检查关节/控制盒、制动速度、TCP、X 墙与保护对；由 `assemble_episode` 注入 `MPCController.set_execution_candidate_validator`；同名模块的 `repair_initial_sequence` 用原制动律修复被执行准入拒绝的初值（C） | `ExecutionSafetyFacts(env, robot_limits, ...)`、`validate_trajectory(X, U)`、`repair_initial_sequence(arm_state, U_init)` |
| `results.py` | 指标汇总、R1D 产物元数据、`V12EpisodeResult` 构造、dump_trajectory；透传 `evaluation` / `physics_snapshot` / `evaluation_evidence`；失败生命周期终态与 attempt 记录 | `build_result(...)`、`build_unreachable_result(prep, ...)`、`build_early_stop_result(prep, *, cause, ...)`（只接受 `timed_out`/`cancelled`，由 prepare 返回边界的协作早退调用）、`finalize_execution_status(...)`、`build_attempt_record(...)`、`write_attempt_record(...)` |
| `execution.py` | 编排：prepare → assemble → run → post_hit（legacy）/评价分支（恢复→**采集一次证据→同一对象评分**） → result | `run_v12_episode_impl(...)` |
| `evaluation_protocol.py` | 唯一评价协议定义：字段校验、规范 JSON/hash helper（旧路径同对象转发） | `EvaluationProtocol`、`canonical_json`、`sha256_text` |
| `assessment/records.py` | T7 评价冻结记录类型（唯一类定义）：`RecoveryOutcome`、`ContactEvidence`、`EvaluationEvidence` | `RecoveryOutcome`、`ContactEvidence`、`EvaluationEvidence` |
| `assessment/scoring.py` | T7 纯评分：协议门禁、合格接触判定、v2 索引/有限性输出、指标汇总、`evaluate_unreachable` | `contact_success`、`evaluate_evidence`、`evaluate_unreachable`、`EVALUATION_SCHEMA` |
| `assessment/evidence.py` | T7 证据采集与组合入口（一次采集 + 一次评分，协议门禁先于采集）；E2d 的 worker 通过 `capture_evaluation_evidence` + `scoring.evaluate_evidence` 单次捕获、同对象评分并同步序列化 | `capture_evaluation_evidence`、`evaluate_episode` |
| `assessment/recovery.py` | T7 恢复保持（`_hold_control` 控制生成 + `run_recovery_hold` 逐步 filter/execute；历史 logger 名 `src.sim.episode.evaluation`） | `_hold_control`、`run_recovery_hold` |
| `evaluation.py` | 纯兼容 facade：只做同名重导出（`is` 相同、`__module__` 指向 `assessment.*`），不保留第二份实现 | 旧路径全部名字（`EvaluationProtocol`、`contact_success`、`run_recovery_hold`、`evaluate_episode`、历史私有 helper） |
| `physics.py` | T7 物理失配覆盖：先拒绝共享执行/规划模型；只改执行模型 damping/armature/球拍质量/restitution，刷新派生常量并保存双环境快照（含派生字段）；B5/S13 另提供有效物理身份 `effective_physics_identity`（`r1d_effective_physics_v1`，按构建后实际数组/override scale 派生） | `PhysicsOverride`、`apply_physics_override`、`capture_physics_snapshot`、`effective_physics_identity` |
| `types.py` | 共享结果类型（B1/P1 迁入，唯一类定义） | `V12EpisodeResult` |
| `objective_wiring.py` | B2/T6 目标输入接线 helper：目标 spec/settings 解析、`base_dir`、声明输入原始字节→`ArtifactInputSnapshot` 转换（中性数据，不带源路径） | `prepare_episode_objective(...)`、`resolve_objective_base_dir(config)`、`objective_inputs_to_artifact_snapshots(inputs)`、`input_snapshots_by_role(snapshots)` |

## 执行安全事实注入（B2-continuation / I1–I3）

- `assemble_episode` 在构造 `assembly.safety` 与 `ForbiddenContactChecker` 之后，
  构造 `ExecutionSafetyFacts` 并调用 `mpc.set_execution_candidate_validator(...)`：
  规划求解器接受的候选轨迹必须与执行层同一 `RobotLimits`、控制模式、X 墙事实与
  保护对逐步一致；没有注入的旧/测试调用者（`candidate_validator=None`）不做执行
  层准入，能力边界必须在报告中声明，不能当作生产验收。
- `PredictiveSafetyFilter` 的有限恢复（`RecoveryWindow`）使用执行环境完整物理
  克隆逐步推进（含球/接触/时间），预测前后 live 环境、观察器与 warm start 不被
  污染；候选全失败后，裁剪后的原制动命令也必须经同样的完整余段验证才可执行
  （I2），验证失败继续 fail-closed，不返回未经验证的制动命令。
- 有限恢复续段的制动项与尾段保持项在真实执行模型下使用**同一阻尼系数的隐式
  Euler 稳定离散**（`execution_physics.discrete_damping_control`：
  `(M+dt*K) qdot_next = M qdot + dt*(f - b)` 后施加 `tau = f - K qdot_next`，其中
  `f = S*g_ctrl` 是注入策略控制空间补偿换算出的**关节力矩**（`g_ctrl` 才是控制
  空间数组）、默认 `f = g(q)`；k 仍为历史 20/10，不改模型/dt/阈值）：
  dt→0 严格回到 `-k*qdot+f`（默认 `f=g(q)` 即原连续律 `-k*qdot+g`），质量阵/
  耦合进入离散动力学，施加力矩不显式抵消科氏/离心项；`b-f` 是偏置残差，默认
  `f=g(q)` 时即科氏/离心项。静止 `qdot=0` 且默认 `f=g(q)` 时退化为重力补偿、
  默认静止保持与旧行为一致（注入补偿不等于模型重力时不声称静止保持），同时
  消除低惯量腕关节显式离散阻尼的数值失稳。
- 制动/保持的**注入策略合同**：安全滤波的 live 紧急制动与有限恢复续段、
  `ExecutionSafetyFacts.repair_initial_sequence` 在真实模型下必须按实际请求的
  env/state 调用注入的 `gravity_control` 策略，并把控制空间数组交给上述唯一离散律
  （同时进入速度解与输出力矩）；策略异常沿既有 fail-closed/拒绝路径传播，不回退
  模型默认重力、不虚构零控制。`post_hit_hold_control`/`_build_recovery_tail_control`
  已计算的重力值同样被消费；`stop_braking_control` 保持内部默认来源。
- `run_post_hit` 在生产路径缺 `assembly.safety` 时直接 `ValueError`，不再默认放行
  未滤波尾段控制；其保持控制与实际击打后保持段共用上述唯一实现（真实环境传入
  执行/预测环境，替身环境保留原公式）。

## 执行端去 MPC 与 prepared 执行目标（B1/S1–S2）

B1 撤掉执行组件对 `MPCController` 的对象依赖：`SimComponent.__init__` 不再接收 `mpc`，
实例上无 `_mpc`、无 `bind_controller` / `prepare_execution_phase` / `_prepared_step_k_hit`；
规划器只由装配层构造并交给 `EpisodeRunner` 使用。每步“用哪个击球窗口”改为显式只读数据交接：

- **普通路径**：`mpc.step(...)` 返回后，runner 先在本步局部固定 `result.execution_target`
  （post_plan hooks 之前，hook 改旧诊断副本不影响它）；hooks 与安全检查后、`safety.filter`
  之前调用 `executor.prepare_execution_step(target)`。首计划成功后若没有第一个 step
  （例如立即进入恢复），在门禁（取消/超时、规划失败、执行侧停止）之后显式交付一次
  `mpc.execution_target_snapshot()`。
- **timed 路径**：`_timed_execute_checked_step` 在安全滤波前交付
  `prepare_execution_step(target, phase=映射相位, physical_step=step_count)`；
  `active` 使用 `result.execution_target`，`waiting`/`policy_stop`/`planner_failure`/
  `recovery` 一律显式 `None`（不从未知旧字段补齐）。
- **无计划步**：等待首计划、策略停止、规划失败走 `execute_unplanned`；
  timed recovery 制动段先显式 `prepare_execution_step(None, phase="recovery",
  physical_step=_step)`，再沿原 `execute` 执行（不走 `execute_unplanned`）；
  普通/timed active 的 `execute` 要求本步已准备非空目标。同一准备只在当前权威
  物理步有效：prepare 后物理步前进（一次 `execute`/`execute_unplanned`）再
  `execute` 会被拒绝，必须按当前步重新 prepare（不静默沿用上一步）。
- **首 Tube**：普通路径构造时传 `initial_hitting_tube`；timed 路径构造 `None`，
  首响应被接纳后经 `install_initial_hitting_tube(tube)` 一次性安装（ignored 不安装、
  首次显式 `None` 也计一次交付、重复安装或构造已有非空 Tube 时 `RuntimeError`），
  随后 `enable_timed_phase_contract()`；`InitialResponse` 的 take/close 与 stop-once 不变。
- **恢复**：legacy recovery 在门禁后经 `assembly.mpc.execution_target_snapshot()` 取保留目标
  （stop 后仍可查、不要求 `_episode_started`），每步滤波前重新交付；timed recovery 每步
  `prepare_execution_step(None, phase="recovery", physical_step=_step)`；控制/预算/计数不变。
- **目标通道零复制**：`ExecutionTarget.p_hit/n_des` 是 MPC 自有 `_p_hit`/`_n_des` 的只读
  view（安装后 `setflags(write=False)`），MPC→Runner→Sim 不复制数组；执行端只保存引用。
  保留的 copy 各有隔离责任：PlanResult→MPC 安装 copy、`MPCStepResult` 旧诊断 copy、
  `U_buffer` 行→`u_cmd` copy、异步请求隔离 deepcopy、历史/热启动/refiner 复制。
  “零复制”只指本通道，**不代表整回合零分配，也未做性能测量，不得称实时/加速**。
- **语义与 None**：`ExecutionTarget.k_hit` 是返回边界的执行窗口（世界系 `p_hit`/`n_des`
  的单位与法向约定见 `src/ilqt/step_context.py` 该类型 docstring，单一来源）；正常消费分支
  先递减再发布，初始/随挥/恢复等分支保留当前窗口，不是每步都递减的倒计时，也不等同于安全
  速度豁免预算；`MPCStepResult.k_hit`/`phase` 仍是遥测/相位口径（随挥时 result.k_hit=0 表示
  相位，而目标仍是触发前窗口）；普通 done 当轮一次 hold、timed done 不补步的执行次数差异
  保持；从未接纳计划时公开快照返回 `None`，不拿 0/99 伪装窗口。
- **D4 规划失败归属**：`SimComponent.get_metrics()` 只汇总自身物理指标，不再追加
  `planning_failed`/`planner_error`；最终键由 `EpisodeRunner` 既有失败锁存与结果汇总输出
  （键/文本/优先级不变），Sim 不新增影子错误字段。
- **真实设备边界**：本交接只涉及仿真执行组件；真实设备 `RobotExecutor.execute(u)` 签名与
  发送路径不变，`execute`/send 返回仍只表示指令已提交/调用返回，**不当作设备完成确认**。

验证：`tests/test_timing_r2_component_evidence.py::test_prepared_target_is_shared_without_controller`
/ `::test_stale_preparation_cannot_authorize_next_execute`、
`tests/test_timed_episode.py::test_unbound_world_never_reads_candidate_mpc`、
`tests/test_episode_runner.py::test_runner_prepares_before_filter_after_post_plan_hook`、
`tests/test_episode_decomposition.py::test_zero_main_steps_recovery_uses_initial_execution_target`、
`tests/test_timing_r1_regressions.py::test_r2_first_plan_rejection_retries_on_real_boundaries`
/ `::test_r2_first_solver_error_preserves_planning_failure`。

## B2/T6 目标输入接线（episode 层）

- 每回合在 `prepare_episode` 内、任何早退分支（`hit_info is None` / 到期 /
  取消）之前，**恰一次**调用 `DEFAULT_OBJECTIVE_FACTORY.prepare`：`spec` 取
  `config.objective_spec`（`None` 时用 `default_objective_spec()` 的缺省
  `tennis_hit`），`settings` 由 `objective_settings_from_config(config.mpc_config,
  motion_weights=cost_config["motion_weights"], tube_config=tube_cfg)` 投影，
  `joint_names` 取本回合 `bundle.joint_names`（空则按规划环境
  `env_joint_names` 推导），`actuator_mode` 由 `is_position_mode` 决定。
- 冻结的 `(objective_factory, objective_inputs)` 存入
  `EpisodePreparation` 新字段，组装阶段只把**同一对象**透传给
  `MPCController(objective_factory=..., objective_inputs=...)`，不重新
  prepare、不复制、不跨回合缓存；同一 `objective_spec` 也随 `MPCConfig`
  下传，避免直接 MPC 入口与 episode 层目标分叉。
- `base_dir`（解析 `spec.params.reference_path` 相对路径的基准）优先取
  已解析配置 `task_path`/`runtime_path`/`racket_path`/`robot_profile_path`
  中第一个非 `None` 的父目录（R1D 即 `configs/`），全部缺省时回退
  `Path.cwd()`（RM65 语义）。声明输入只由工厂在 `prepare` 时读取一次。
- 结果层：`V12EpisodeResult.input_snapshots` 是该回合冻结
  `ObjectiveInputs.sources` 的 `tuple[ArtifactInputSnapshot, ...]`
  （`role`/`sha256`/`raw_bytes`，`relative_path="inputs/<role>.bin"`，
  **不含 source 路径**）。`artifacts/snapshot.py::write_v12_r1d_artifacts` 把该
  元组透传给 `write_episode_artifacts_with_projection`，产物快照因此在源文件
  删除后仍可重建参考轨迹；无声明输入的回合该字段为 `()`、旧产物字节不变。
- 范围：本层不扩展旧 RM65 CLI（`scripts/rm65_mpc_v12.py` 的
  `write_episode_artifacts` 冻结入口）与其他实验 runner 的参考输入能力；
  它们保持既有产物语义，未覆盖项见 B2 报告。

## 球输入与时序合同（S1–S4）

- **输入快照**：感知模式下 episode 层只接纳一次首帧：`prepare_episode_world`
  之后 `build_episode_perception(world)` 构造唯一感知组件并 `reset()` 一次，
  `observe(0, now=0.0)` 加噪/接纳，`get_ball_estimate(0, state_at=0.0)` 取得
  `BallEstimate`；目标
  （`prepare_episode_target(..., ball_estimate=..., origin_step=0)`）、首请求
  （`begin_deferred_start(..., ball_estimate=...)`）与 `EpisodeRunner.run` 的初始
  球态共用同一快照，`assemble_episode(..., perception=...)` 复用同一门控/RNG，
  不再第二次构造或 reset。真值路径保持旧 `prepare_episode` 顺序逐位不变。
- **位置-only 未就绪**：首帧只有位置时目标与求解不启动，沿既有
  `no_ball`/`ball_state_unavailable` 零执行口径返回（不伪造
  `ball_unreachable`/安全证据，不调用 `evaluate_unreachable`/
  `build_early_stop_result`）。
- **溯源**：`EpisodeRunner.run` 把首估计的 `sample_id`/`observed_at`/`state_at`/
  `source` 写入 `metrics["initial_ball_estimate"]`；timed 模式写入
  `metrics["timing_initial_estimate"]`（含首估计可用性、物理步与就绪虚拟时刻
  及不可用原因）。结果层只透传这两个键，真值路径不写、旧产物字节不变。
- **timed 首响应用工厂**：`EpisodeRunner.run_timed(response=None,
  first_response_factory=...)` 在感知模式下等首个合法完整估计再一次性构造
  `InitialResponse`（`origin_step=n`、`start_runtime_s=L+n·dt`，`n>=H` 不再启动
  新准备）；发球沿用原 `W`/`D0` 虚拟时钟合同，规划截止 `L+H·dt`、主段截止按
  timed 模式预算投影（cap 只作上限）、观察截止 `L+T·dt` 不因晚就绪改变；`W=None`
  且速度只能发球后
  获得时不自等，返回 `no_usable_initial_plan` 并以
  `initial_estimate_requires_serving` 说明。
- **感知时域（R1-01）**：显式 timing 的虚拟运行时刻 `r = W + n·dt` 只用于
  可见性/D0/截止调度；感知 `observe/query` 统一使用物理执行时域（发球前 0、
  发球后 `n·dt`）。首响应工厂仍在可见的 `start_runtime_s = L + n·dt` 上构造，
  但首估计的 `observed_at/state_at` 是物理时刻，不发球前用虚拟时间外推球。
- **观测调度（R1-08）**：沿原配置参考周期确定采样截止（`obs_interval =
  round(1/(f·dt))`，即原 5 ms 门控时刻），只在实际执行边界接纳；非整比物理
  `dt` 按"到达的采样截止"处理、不回放不存在的样本、记录实际观测时刻。
- **更新与去重**：同一回合感知 reset 只在准备阶段发生一次；后续每步
  `observe(step, now=n·dt)` 由门控按来源身份与当前代次去重，查询只投影不推进
  后验；已有有效计划时无新样本可继续消费，不新增失联超时或外推门槛，
  JT/耗尽/停止物理推进逻辑不变。

- **首次就绪事件（R2-01）**：timed 感知的首个完整估计一旦被观察即记录实际
  `ready_runtime_s`/物理步，不按 `serve_at` 反推；即使首响应工厂在可见窗口内
  被取消，已发生的就绪事实仍保留，取消的 `release_physical_step` 保持 `None`。
  `W=None` 时不可用原因沿提供者真实来源（如 `sensor_stopped`/
  `time_mapping_unknown`）记录，仅计划限定的确定位置-only 组合使用
  `initial_estimate_requires_serving`。
- **未就绪安全证据（R2-02 / R3-04 职责归属）**：真实 R1D 位置-only 未就绪的零执行
  回合，初态安全证据由 execution 编排在准备未就绪分支显式产生
  （`_finalize_unreachable_safety_evidence`：观察器挂接、live 数据绑定与初始位形
  检查都发生在编排侧），并以 `safety_evidence=` 显式传入
  `results.build_ball_state_unavailable_result`；结果层只消费该快照，不再反向
  import `execution`，结果打包不产生 live 环境副作用。证据内容仍为
  `applicability=applicable`、`sampling_complete=True`、0 执行步、
  `initial_forbidden_contact=False`，保持实际球初态、`ball_unreachable=False`
  与 `failure_reason=ball_state_unavailable`；`safety_evidence=None` 表示没有
  真实安全事实来源（RM65/测试替身），如实保留、不伪造。
- **实际快照与溯源（R2-03）**：`EpisodeRunner.run` 的估计模式由实际读取到的
  非 `None` 快照决定；真值提供者经只读 `estimates_from_observations=False`
  声明其估计不属于观测来源。首估计、timed 首估计与后续请求统一携带
  `ball_sample_id`/`ball_observed_at`/`ball_state_at`/`ball_source`；异步提交与
  过期重提的记录使用同一份四标量，仅记录溯源、不镜像 p/v、不改控制决策。
- **签名探测退出（S3）**：`EpisodeRunner` 不再用 `inspect.signature` 探测控制器/
  执行器能力。估计模式只由实际读取到的非 `None` 快照与提供者来源声明决定，随后按
  `MPCController.start/step` 的既有关键字合同直接传 `ball_estimate`/`physical_step`；
  首规划飞行模式已退休（B2/S6），不再有 `advance_ball` 单步入口。测试替身按同一现行
  合同接收这些关键字。
- **显式执行步长（B1/S1）**：普通 `EpisodeRunner.run` 新增 keyword-only
  `simulation_dt`，且它是球读取时域的唯一来源：`now_provider` 优先（真机只走它），
  否则 `n == 0` 只用 `ball_state_at_offset`、`n > 0` 必须有有限正 `simulation_dt`，
  缺失显式 `RuntimeError`；V12 从 `prep.execution.dt`、R1D 从已校验 dt 传入。
  唯一读取入口为 `_read_ball_estimate`（`(BallEstimate|None, (pos, vel)|None)`），
  旧 `_read_ball_state` 与 `_ball_query_dt` 三级反查（executor `_env.dt` →
  `mpc.config_dt` → `mpc.config.dt`）已删除；首规划前后两次读取、`no_ball`/
  预取消/首读异常语义保持不变。
- **活动计划显式边界与缺拍（B1/I3/I4）**：普通 `MPCController.step` 接受显式
  `physical_step`（`None` 连续推进；bool/负/回退/重复在副作用前拒绝），运行器只在
  明确 `simulation_dt` 且无 `now_provider` 时转发当前物理边界。已安装计划的锚点、
  行号投影、k_hit 投影与周期触发条件（`n == 0 or n // ri > prev // ri`，跨周期只提交
  一次、busy 不积压）见 [src/ilqt/README.md §活动计划时间消费](../../ilqt/README.md)。
- **首规划飞行退休（B2/S6）**：`first_plan_flight` Python/CLI 参数、
  `first_plan_flight_value`、专属补飞分支、`SimComponent.advance_ball` 与
  `exp23_nofreeze` 当前注册均已退出；旧保存配置缺省/`None`/严格 `False` 规范化移除，
  `True`/映射/其他结构显式拒绝，旧 Python/CLI 参数按正常参数错误失败。证据相位名
  `first_plan_flight` 仍由 timed 路径经执行组件
  `begin_execution_phase(timed_serving=True)` 显式声明，保留在观察相位序列中。
- **首响应候选所有权（R2-04 / S1–S3 修订）**：`InitialResponse` 在交付前是候选
  控制器的唯一所有者：`release()` 只交付准备事实，`applied`/`ignored` 之后由调用方
  经 `take_controller()` 一次性接管（只有 `applied` 才绑定/激活），`error`/
  `unreachable` 不接管、仍由响应负责；`close()` 幂等关闭未接管候选，`take`/`close`
  不改写已记录的准备/交付事实，也不产生 applied/visible/执行事实。`run_timed` 在纯
  参数校验结束后承担传入响应的关闭责任：`no_ball` 早退、prologue/工厂取消、异常与
  正常结束都会对未接管的响应恰一次 `close()`；接管后的控制器由 runner 恰一次
  `stop()`，两者互斥。已有主异常时清理失败只记录日志并保留原异常对象；正常收尾的
  `stop()` 抛错照旧直接传播且不二次 stop、不执行 `on_done`。不再保留独立的
  `_timed_uninstalled_candidate` 记账或 `_first_candidate_controller` 猜测。
- **显式时域入口（R2-06）**：真实 `RealRunner.run_episode` 以
  `initial_ball_estimate` 与 `ball_state_at_offset=snapshot_now` 把唯一 reset 后的
  真实快照接入 runner；预热可交付时本回合不再 reset，不可用则按既有 `no_ball`
  零执行返回，不新增等待或伪造速度。R3 起同一次 `time.monotonic` 绑定为
  `now_provider` 交给 `EpisodeRunner.run`：首快照与每个物理边界的
  `observe`/查询同源（不再用 `offset + n·dt` 伪造），普通回合首个物理边界只
  `observe`/查询一次并以同一读取结果兼作估计能力判定与首快照；完整读取时刻
  合同见 [src/ilqt/README.md §感知与噪声](../../ilqt/README.md#感知与噪声规划层上游输入)。

## 回合预算事实（S1–S3）

- **事实所有者**：`src/sim/episode_runtime.py` 中的冻结标量记录
  `EpisodeBudgetFacts` 与唯一构造函数 `resolve_episode_budget_facts`（复用既有
  cap 解析/校验，不新增阈值）。`prepare_episode_world` 在运行时限位覆盖应用后
  **一次**构造预算；`EpisodeWorld` / `EpisodePreparation` 的必填 `budget` 字段
  是**同一对象**交接，不携带可变配置引用，也不提供 `None` 缺省或“缺字段猜配置”
  的回退。
- **消费方式**：编排（`execution.py`）只读预算记录的模式投影——普通主段预算、
  timed 主段截止、普通早退历史报告值——并在结果层调用中传显式整数。
  `assembly.py` 只在恢复窗初值处读取 `prep.budget.main_steps`，随后仍按评价实际
  预算更新。结果层（`results.py`）只投影已准备事实或调用方传入的整数。
- **真实模式差异**：H 是规划期限，不因执行上限改变；B 来自显式 cap，否则由 H 与
  有效随挥步数构成，cap 只作上限、不是强制执行长度。普通与 timed 对观察窗口 T 的
  使用不同：普通主段预算在 T 存在时取两者较小值，timed 主段截止只在显式 cap 存在
  时与 T 取小，无 cap 时 T 只限定观察窗口。N 是真实已执行步数，只能来自执行记录，
  不能用 B、T 或轨迹数组长度替代。
- **旧报告值限制**：`legacy_early_max_steps` 是普通早退（不可达 / 球状态未就绪 /
  准备返回边界早退）结果中 `episode.max_steps` 的**历史展示值**：规划期限与配置
  原始随挥步数之和，不因 `no_follow_through` 归零，也**不是本次实际执行预算**。
  本项保留旧 JSON 数值并显式命名；修正该历史口径属于独立行为变更。
- **直接 builder 合同**：三个早退公开 builder 保留
  `main_budget: int | None = None` 签名，缺省时只投影
  `prep.budget.legacy_early_max_steps`（不读配置/协议、不解释 cap）；正常
  `build_result` 缺省仍投影 `prep.total_steps`（旧直接调用合同）。私有
  `_unreachable_result` 的 `main_budget` 为必填整数，结果层不再从配置推算预算。
  生产编排的全部结果调用均显式传整数；`V12EpisodeResult` 的 JSON 键、类型、失败
  原因与零执行事实不变，也不新增预算对象进产物。

## T1 评价协议（`assessment/` / `evaluation.py` facade / `physics.py`）

- 评价实现已拆分到 `assessment/`：记录类型（records）、纯评分
  （scoring）、证据采集与组合入口（evidence）、恢复保持（recovery）；
  `evaluation.py` 只是同名对象兼容 facade，不保留第二份实现，
  因此旧路径导入的名字与实现模块 `is` 相同。

- `run_v12_episode` 新增 `ball_initial_state`、`evaluation_protocol`、`physics_override`、
  `cancellation` 四个可选参数（facade 旧签名逐字保留、只在其后追加）：前三者全为 `None`
  时保持 legacy 行为；`cancellation` 是协作式取消令牌（`None` 表示不可取消），
  与评价模式正交，且在 runner/击打后/恢复各协作边界优先于软超时。
- 评价模式主段预算由准备预算事实按普通投影得到（评价观察窗口只作上限）：准备
  阶段按真实击球时域 + 有效随挥确定的预算不得被协议总步数放大，协议总步数只作
  上限；同时把安全器 `k_hit_remaining` 设为 `int(protocol.k_hit_remaining)` 并接线
  到 `assembly.safety`；若 `k_hit_remaining <= terminal_exempt_steps` 抛
  `ValueError`（评价路径全程禁用终段速度豁免；B5/S12 D-002）。主段
  `runner.run(max_steps=<该预算>)`；安全拒绝后不再推进物理步；只有正常
  `mpc_done`/`max_steps` 才进入 `run_recovery_hold`，恢复段每步过同一
  `PredictiveSafetyFilter`；旧 `post_hit` 20 步保持自 T4 起同样逐步经
  `assembly.safety` 过滤，不再存在未滤波执行路径。
- 评价模式不再有“拒绝生效首规划飞行”的分支（B2/S6）：该模式已退休，旧保存配置
  `first_plan_flight=True` 由运行时恢复入口显式拒绝，旧 Python/CLI 参数按正常参数
  错误失败。
- 恢复门禁顺序固定（先拒绝，后预算/开关）：① 主段 `unsafe=True` 或
  `stop_reason` 非 `mpc_done`/`max_steps` → `main_stop_unsafe` /
  `main_stop_<reason>`；② `assembly.mpc.ball_unreachable=True` → 零步
  `failed=True, failure_reason="ball_unreachable"`（先于“预算已满”成功）；
  ③ `start >= total_steps` 零步成功；④ `recovery_hold=False` →
  `recovery_disabled`；⑤ 逐步生成控制 → `safety.filter` → 执行。
- 恢复段 `execute` 抛异常不补造 `RecoveryOutcome`、不猜测物理步数：记录
  “确认完整返回的 execute 次数”后原异常对象重抛；`_hold_control` 失败保留
  `recovery_control_error:...` 结构化失败（此时尚未执行）。
- 主段 / 恢复段异常都穿透到 `run_v12_episode` 调用方，不进入
  `evaluate_episode` 评分或结果构造；错误路径没有 `V12EpisodeResult`，评价
  指标只覆盖完整返回的主段与恢复步。
- 联合编排测试钉住：主段 3 步 + 恢复 2 步共 5 次执行
  （`test_evaluation_control_then_recovery_respects_total_budget`）；主段异常与
  恢复段异常分别不进入恢复/评价/结果
  （`test_evaluation_runner_error_skips_recovery_and_result`、
  `test_evaluation_recovery_error_skips_evaluation_and_result`）。
- `EvaluationProtocol`（唯一实现见 `evaluation_protocol.py`）默认 500 步、触后
  ≥100 步、接触 deadline 为完成步 400（事件 step 399 合格、400 不合格）、末段
  20 步 qdot/TCP 稳定、全程无终段豁免；`safe_complete_success` 与 `status=ok` 分离。
- `physics.py` 只改 `bundle.execution`，`bundle.planning` 保持标称。应用前先做
  **共享模型拒绝**：`execution is planning` 或 `execution.model is planning.model`
  一律 `ValueError`（消息明确要求执行/规划为独立模型），且在参数 mutation 之前
  拒绝，异常路径零半写入。
- 参数 mutation（damping/armature/球拍质量+惯量）全部完成后，只在执行模型上调用
  一次 `refresh_model_constants`（`src/utils/mujoco_model_state.py`，内部 scratch
  `MjData` + `mj_setConst`）；全 1.0 标称条件也刷新，可修复外部直接改参数后的
  stale 派生常量。规划模型不刷新；不重建环境、不调用 reset/forward/step、不触碰
  live data；恢复系数仍只写执行侧（`set_bounce_restitution`/属性），在刷新之后。
- 快照同时记录执行/规划两套数组与 SHA256，`execution`/`planning` 两段除原有
  `dof_damping`/`dof_armature`/`racket_body_mass`/`racket_body_inertia` 外，新增
  JSON 可序列化派生常量审计字段 `dof_M0`、`dof_invweight0`、
  `racket_body_subtreemass`、`racket_body_invweight0`；`arrays_equal_snapshot`
  比较全部新字段。兼容旧 v1 快照：双方均缺新派生字段时跳过比较（旧快照可自
  比较相等），新派生字段仅单边缺失时视为不等；旧四字段缺失仍按不等处理（不跳过）。
  schema 仍为 `r1d_tuning_physics_v1`（向后兼容增量），但
  `sha256` 现在覆盖含新字段的完整状态：同参数快照的 sha256 与 S2 修复前不同属
  预期，旧读者忽略未知字段即可。
- 结果新增 `V12EpisodeResult.evaluation` 与 `.physics_snapshot`，默认 `None`。
- E2d 在 `V12EpisodeResult` **末尾**追加 `evaluation_evidence`（默认 `None`）：评价
  分支只捕获一次证据，并对**同一对象**评分后经 `results.build_result` 透传；legacy
  与 unreachable 分支恒为 `None`。该字段是“借用”的 history 数组视图，只在同步调用
  期间有效：worker 必须在返回后、reset/reuse 之前序列化，不得后台写线程，也不得
  对整份 `V12EpisodeResult` 做 `dataclasses.asdict` 落盘。

## E2a 异常清理契约（`EpisodeRunner.run`）

- 清理边界从“尝试 `self._mpc.start(...)`”开始，覆盖主循环与 `stop_reason` 判定；
  区间内任一步抛 `BaseException`（含
  `KeyboardInterrupt`）时只尝试一次 `mpc.stop()`，清理错误只记录日志、不覆盖
  原异常，随后裸 `raise` 重抛原异常对象与 traceback。
- 异常路径不调用 `on_done_hooks`、不汇总/返回 metrics、不进入恢复/评分；清理
  边界之外（`perception.reset`、初始读状态、初始 `no_ball` 早退）不新增 stop。
- 正常路径顺序不变：`mpc.stop()` → `on_done_hooks` → executor/hook 指标汇总；
  正常 stop 抛错直接传播（不二次 stop、不执行 on_done），`on_done` /
  `get_metrics` 故障时 MPC 已停止，同样不再次 stop。
- 新增局部计数 `completed_execute_calls` 仅在 `execute` 正常返回后 +1，只用于
  异常日志说明“确认完整返回的 execute 次数”；不写入返回字典，也不从
  `mpc._step_count`、history 长度或仿真时间反推物理步数（抛出异常的 execute
  可能已推进部分物理，真实步数未知）。

## E2a 边界与验证限制

- 随挥 80/81：`PlannedFollowThrough.is_done` 判定为
  `step_in_follow > follow_through_steps`
  （`src/ilqt/strategies/follow_through.py`）。配置
  `follow_through_steps=80` 时索引 80 仍输出随挥控制、索引 81 才结束
  （`is_done(80)==False`、`is_done(81)==True`，共可输出索引 `0..80`）。
- 晚触发预算截断：主段预算来自准备阶段的预算事实（无 cap 时为规划期限 + 有效
  随挥，评价模式再与协议观察窗口取小；cap 只作上限）。直到
  horizon 才强制触发随挥时，预算 `horizon+80` 只能容纳索引 `0..79`；
  planned 模式在 `k_hit<=1` 时提前触发（早于 horizon）即可容纳索引 80。E2a
  保持原预算截断语义，不宣称“80 步随挥一定完整”，也不修改结束比较符、预算或
  策略；`tests/test_mpc_controller.py::test_planned_follow_through_80_boundary`
  与 `::test_budget_capacity_for_follow_through_trigger_timing` 钉住该既有行为。
- 验证边界（Q0 待复测）：本批只执行有限目标回归与联合编排测试；4 个既有基线
  失败与 11 个既有 ruff 项保持未修、不归因于本任务，“新增节点通过”不等于
  “全部验证通过”。Q0（100 回合完整复测/全量门禁）仍需在最终整合版本执行，
  本批结果不能替代 Q0。

## E2d 单次捕获→同对象评分→结果携带证据（`execution.py` / `types.py` / `results.py`）

- 评价分支顺序固定为：主段 `run` → `run_recovery_hold` → `capture_evaluation_evidence`
  （**恰好一次**）→ `scoring.evaluate_evidence(evidence, protocol)`（同一对象）→
  `build_result(..., evaluation=..., evaluation_evidence=evidence,
  physics_snapshot=prep.physics_snapshot)`。不允许“先评分、再重新采集一份证据”或
  “按评分结果反推证据”，否则无法证明写出的证据就是被评分的对象。
- `wall_time_s` 用 `time.perf_counter() - t_total_start` 显式传入采集入口；证据 JSON
  的 `wall_time_s` 与同一次评分一致。
- 采集/评分通过**模块属性**调用（`assessment.evidence` / `assessment.scoring`），
  便于契约测试替换入口并断言“采集一次、评分一次、评分对象就是采集对象”；不在
  import 期绑定函数，也不复制第二份评分实现。评分算法本体仍只在
  `assessment/scoring.py`。
- 不可达（`hit_info is None`）不伪造轨迹证据：不可达回合不产生 `EvaluationEvidence`
  （`evaluation_evidence is None`），worker 以 `evaluation["status"] == "failed"` 且
  `evaluation["failure_reason"] == "ball_unreachable"` 判定不可达，调用
  `write_unreachable_evidence` 只写 `evidence.json`（不写 `evidence.npz`，不写
  `trajectory.npz`）；不得以 `evaluation.kind` 字段做该判定（评分结果无此键）。
- src 侧不做文件 IO、不启动后台 writer、不 import `scripts/`；证据落盘（
  `evidence.json`/`evidence.npz`）与 `completion.json` 的 artifacts 一致性检查由
  `scripts/exp/r1d_tuning_evidence.py` 与 worker 负责。

## B3 执行安全观察与停止传播（S6/S7/S8；C-001/C-010/E-003）

- **采集位置与采样语义**（`src/sim/contact_observation.py`）：`ContactObservation`
  在每个真实执行物理步内、父 `BoundRobotEnv.step` 返回之后、弹跳解析/刷新之前
  采样两阶段——`integrator_contacts` 复制本步积分后的 `data.contact`，并用
  `post_state_query` 在独立 `MjData` 上按当前 `qpos` 做 `mj_forward` 后查询保护
  对距离。不额外物理步、不改 `qpos/qvel/ctrl/qfrc_*`、不碰球拍掩码与 warm-start；
  规划 scratch 数据不接入。初始位形用 `check_initial` 单列（不计
  `executed_physical_steps`），相位顺序 `first_plan_flight → execution →
  post_hit → recovery`（`begin_phase` 幂等且禁止回退；相位推进统一经执行组件
  公开入口声明，见下条）。
- **观察边界单一入口（B1/S1–S3）**：接触观察器的相位推进与已知事实读取只经执行
  组件公开接口，编排/尾段调用方不再通过 `contact_observer` 或 `executor._env`
  私有寻址：
  - 相位：Runner 普通主执行段与 post_hit/recovery 之外的 timed 位置经
    `begin_execution_phase(*, timed_serving=False)`（timed `first_plan_flight→
    execution`）；`post_hit._execute_post_hit_hold`（`_run_post_hit_hold` 为同语义
    薄入口）在原门禁之后、保持步循环之前经 `begin_post_hit_phase()`；恢复保持段在原门禁之后经 `begin_recovery_phase()`
    （必要时先经普通 execution 入口）。无公开观察能力的旧替身在调用方安全 no-op，
    需要观察证据的替身显式提供方法，不退回查观察器。
  - 事实：`execution_stop_reason` 保持原优先级（观察器停止原因优先，其次执行层
    锁存）；timed 清理与 on_done 之后经 `get_observation_facts()` 读取已知标量，
    只写既有 `sampling_complete` / `initial_forbidden_contact` 两个 metrics 键，
    不缓存、不采样、不提前 finalize。
  - 尾段流程（S3 收口后）：post_hit 每步经唯一公开入口
    `SimComponent.execute_post_hit_step(u_cmd) -> PostHitStepResult` 完成物理推进、
    权威 `physical_step` 递增、运动学刷新、X 墙锁存与六类 history 原子追加；返回值
    的 `tcp_pos` 是刷新后当步最新值（recorder 不再滞后一步）；步后球速统一经
    `env.get_ball_vel()` 单轨读取（不采用 `step_full` 第 3 项真值旁路），普通观测
    异常保留已执行帧并停止新增步。编排层不再构造 `_PostHitPhysicsView`、不访问
    `safety._physics_view`、不反射 `_record_step_histories`，也没有四列表回退；
    post_hit/recovery 的 deadline、取消、错误优先级与停止步计数不变；
    `ContactObservation.finalize()` 仍由 `execution.py` 在回合末独立调用，
    不并入任一相位入口。
- **覆盖范围**：`ProfileSimEnv.step`（`execute`/`execute_unplanned`）、
  `SimComponent.execute_post_hit_step`（post_hit 保持段唯一物理入口，
  每步先经 `assembly.safety.filter`，预测拒绝即停且不补步）、`run_recovery_hold` 内
  `execute` 都经过同一步钩子；每物理步每 pair 每阶段最多一条事件，违例步按
  物理步去重计数。
- **停止传播**（只读可选属性 `executor.execution_stop_reason`）：`EpisodeRunner`
  在初始位形、主循环 `execute` 后检查（timed 相位照旧经同一钩子）；观测停止时该
  物理步计入 `total_steps` 但不计 `safe_steps`，终止优先级高于其他终态，
  `stop_reason="execution_stop"`，并返回额外 `execution_stop_reason`/
  `safety_stop_count`（正常/`no_ball` 路径字典键逐字不变）。击打后保持段
  （`post_hit`）与恢复段（`recovery`）直接步进也逐步检查并截断；命中时由
  `post_hit._latch_execution_stop_fact` 写同一 `run_metrics` 键
  （`safety_stop_count` 覆盖写 1，不累加），因此**这两段同样会给结果带上**
  `execution_stop_reason`——不存在“只有主循环这一个分支写该键”的旧口径。BaseException 清理、
  `mpc.stop` 恰一次与既有 stop-once 契约不变；RM65/fake 不强制观察器，也不
  补假零。
- **证据与状态**：`execution.py` 在不可达早退与正常返回前用同一
  `ContactObserver.finalize()` 生成 contracts S3 version=1 的 `safety_evidence`，
  注入 `run_metrics` 并传给 `build_result`/`build_unreachable_result`；结果与
  产物顶层新增 `execution_outcome`（completed/failed）、`status`（ok/error）、
  `execution_stop_reason`、`safety_evidence`、`emergency_stop_count`。未知值
  写 `null`、不伪造 0；安全停止即 failed（即使此前已击中也失败）。产物写出
  仍走 B2 事务提交，不新增文件。
- **评分版本**：评价分支把 `safety_evidence` 传给 `capture_evaluation_evidence`
  并在 `evaluate_evidence` 显式指定生效合同版本。B5/S12 起 R1D 默认
  `r1d_protocol_scoring_v3`（可用环境变量
  `R1D_EVALUATION_CONTRACT_VERSION` 显式覆盖，详见下节）；RM65/fake 保持
  `legacy_v1`，历史 v2 重评分必须显式 `r1d_execution_safety_v2`。v2/v3 判据与
  23 键输出见 `assessment/README.md`；legacy 输出逐字段不变。
- **测试**：`tests/test_execution_contact_observation.py`（采样/无副作用/两阶段/
  margin/异常/not_applicable）、`tests/test_episode_safety_evidence.py`（各相位
  违例/停止传播/证据字段/真实 R1D 短回合 e2e/版本隔离）、
  `tests/test_episode_assessment_current_behavior.py`（legacy 19 键 + v2 23 键
  基线）、`tests/test_episode_runner.py` / `test_episode_decomposition.py`
  （键集合与编排冻结）、`tests/test_sim_components.py` 共同钉住。

## B4 失败生命周期与软 deadline（S11；C-002/E-101）

`execution_outcome`/`status` 映射、软 deadline 的协作语义与 attempt 记录 schema 在本批
冻结（`results.py`、`execution.py`、`episode_runner.py`；B3 的安全停止优先级不变）：

- **execution_outcome（completed/failed/cancelled/timed_out）**：
  `results.finalize_execution_status(run_metrics, *, safety_evidence=None, timed_out=False,
  cancelled=False, execution_error=None)` 按优先级判定——hard safety（B3 观测停止/初始违例/
  观测故障/恢复安全停止）→ `failed`；cancelled → `cancelled`；软 deadline（参数或
  `run_metrics["timed_out"]`）→ `timed_out`；execution_error 或
  `run_metrics["planner_error"]` → `failed`；其余 → `completed`。
  **`status` 仅当 `execution_outcome="completed"` 时为 `"ok"`**，其余一律 `"error"`；
  `execution_error` 键仅在非 None 时加入，普通产物键集/哈希不漂移。
- **execution_stop_reason 规范化**：hard safety 的 B3 既有 reason
  （`observed_forbidden_contact` / `observation_error` 等）优先；随后 `unsafe` →
  `safety_filter_stop`、cancelled → `cancelled`、软 deadline → `wall_timeout`、
  规划异常 → `planner_error`；`_resolve_failure_reason` 对 timed_out/cancelled/
  planner_error 不落 `ball_state_unavailable`。
- **软 deadline 是协作式的**：`EpisodeRunner.run(..., deadline_monotonic=...)`（仅关键字，
  绝对 `time.monotonic()` 时刻）在编号检查点 0/1/3/4/5/6/7/8/9/10 检查
  （编号含代码注释，清单以
  `src/ilqt/episode_runner.py` 源码为准）；到期只置内部 `timed_out` 并退出，
  **不执行当步**、不计 `safe_steps`、不加 `safety_stop_count`，
  `stop_reason="timeout"` 且在 metrics 追加 `"timed_out": True`（正常路径键集逐字不变）。
  同一步若安全滤波已拒绝，unsafe 事实（`stopped_unsafe`）与 `on_unsafe` hooks 先于该
  检查点记录，两类事实并存、终止原因按安全事件优先（R3-04）；旧说法“到期不调
  `on_unsafe`”只在纯超时（当步未被安全拒绝）时成立。该机制**不能中断**正在执行的
  native solver 调用；卡在求解器内部的进程由上层进程监督的硬超时兜底（worker/
  调度器，见 `scripts/exp/README.md` §B4 失败生命周期与 worker/调度器退出码），
  不得据此宣称硬实时或线程级强制停止。
- **评价分支短路**：`execution.run_v12_episode_impl(..., soft_deadline_s=None)` 把
  `soft_deadline_s`（或环境变量 `R1D_SOFT_DEADLINE_S`）折算成绝对时刻；run_metrics
  超时时跳过恢复/证据采集/评分（`post_hit_steps=0`、`post_hit_skipped_reason="timeout"`、
  `evaluation_skipped_reason="wall_timeout"`），但仍固化部分 `safety_evidence` 并按上述
  优先级终态，不把未完成回合写成成功。
- **attempt 记录（schema `r1d_episode_attempt_v1`）**：
  `results.build_attempt_record(*, outcome, failure_reason, error, traceback,
  artifacts_available, artifact_committed, generation_id=None, extra=None)` 产出 JSON
  原生字段；`results.write_attempt_record(path, record)` 同目录临时文件 + `os.replace`
  原子写。失败路径**不得**写伪成功 NPZ/completion，也不得吞掉原始异常：写盘 `OSError`
  由调用方记录后继续传播原始异常（`write_attempt_record` 本身不吞）。
- **测试**：`tests/test_episode_failure_lifecycle.py`（outcome/status/stop_reason 矩阵、
  软 deadline 三检查点、attempt 记录原子写）、`tests/test_episode_safety_evidence.py`、
  `tests/test_v12_episode_termination.py`（hard safety 优先与产物键集不变）共同钉住。

- **命中后正常收尾与 at-hit 拍速（B1R2）**：真实 active 命中且
  `run_metrics["mpc_done"]` 为真时，命中后球飞离工作区导致的
  `mpc.ball_unreachable` latch **不**改写 `failure_reason`（与已退休的旧
  `r1d_runner._summarize` 的“曾 active 命中 + 控制器正常结束 = 正常收尾”
  语义一致；旧实现见 Git 历史）；异常、规范化执行安全停止、超时、取消、规划异常仍先于该分支返回，
  不会被“曾命中”覆盖；不可达早退（未命中）仍报 `ball_unreachable`。
  产物 `hit.racket_face_speed` 取首个球拍接触事件的真实速度事实
  （`SimComponent.v_ee_at_hit`），不得用全回合最大值冒充；全回合最大值继续
  保留在 `metrics.max_racket_face_speed`。

## B5/S12 评分版本默认与执行链（`execution.py`）

B5/S12 起 R1D 评价分支的默认评分合同是 `r1d_protocol_scoring_v3`；v2 降为
显式历史版本，legacy_v1 输出不变（判据细节见 `assessment/README.md`）。

- **默认与显式覆盖**：`execution.py` 常量
  `DEFAULT_EVALUATION_CONTRACT_VERSION = "r1d_protocol_scoring_v3"`；
  `_resolve_run_contract_version(protocol)` 读取 worker/测试专用环境变量
  `R1D_EVALUATION_CONTRACT_VERSION`：未设置或 strip 后为空 → 默认 v3；非空时
  必须在 `legacy_v1` / `r1d_execution_safety_v2` / `r1d_protocol_scoring_v3`
  白名单内，否则抛 `ValueError`（fail fast）。版本只在评价路径解析，legacy
  路径不读该变量。
- **传播**：生效版本写入 `run_metrics["evaluation_contract_version"]`，并以
  显式参数传给 `evaluate_evidence` / `evaluate_unreachable`；同时把 R1D 权威
  拍面 geom 名经 `capture_evaluation_evidence` 传入证据（`face_geom_name`，
  D-006）。不使用“按证据推断 v2”的旧路径。
- **worker/task 绑定**：T7 worker 按 task schema 解析版本（v3 任务 →
  `r1d_protocol_scoring_v3`，v2 任务 → `legacy_v1`），以环境变量注入本回合；
  v3 任务的 `effective_physics_hash` 还必须与回合
  `metrics.physics_identity.hash` 一致，否则写失败 completion
  （`failure_reason=effective_physics_mismatch`）且不写 v2 产物。task schema
  v3 的 8 字段载荷、campaign id 与 verify 重评分版本见 `scripts/exp/README.md`。
- **旧产物重评分**：读取旧 completion/evaluation 时按其中已存的
  `evaluation_contract_version` 重评分；旧记录无该字段视为 `legacy_v1`，历史
  v2 结果必须显式 `r1d_execution_safety_v2`。不得用新默认 v3 去重评分旧证据/
  旧缓存，也不得把不同版本的结果混用（身份隔离见
  `src/sim/artifacts/README.md`）。

## E2b 评价 v2 契约（`evaluation_protocol.py` / `assessment/scoring.py`；旧路径 `evaluation.py` 为兼容 facade）

### 唯一协议入口（F05）

- `EvaluationProtocol` 的唯一实现位于 `src/sim/episode/evaluation_protocol.py`；
  `src.sim.episode.evaluation.EvaluationProtocol` 与
  `scripts.exp.r1d_tuning_schema.EvaluationProtocol` 都是同一对象的绝对 import
  转发（`is` 同一对象），不存在第二份定义或第二套校验。
- 默认科学协议 `protocol_version='v1'`、dict/hash 冻结不变；规范 JSON 为排序键、
  紧凑分隔、`ensure_ascii=False`、`allow_nan=False`，默认 hash
  `1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a`
  （`900.0` 不规范化成 `900`）。
- 校验全部在类内，直接构造、`from_dict`、worker 反序列化一致：整数字段必须是
  原生 int（拒绝 bool/float(1.0)），窗口字段 `>=0` 或 `>0` 按契约；四个阈值字段
  必须是有限数值且 `>=0`（允许 0，拒绝 bool/数值字符串）；`timeout_s` 有限且
  `>0`；`recovery_hold` 必须是 bool；
  `contact_deadline_step + min_post_contact_steps <= total_steps`；
  `from_dict` 忽略未知扩展键。保留 `to_dict()`/`from_dict()`/`.hash` 接口。

### 原事件索引与完成步（F03）

- `SimComponent.contact_events[].step` 是从 0 开始的执行索引，采于该步物理推进
  之后；`time_s=step*dt` 是 legacy 事件时间。生产者、`ContactEvent`、公共
  `hit_step` 与原始事件字段均不变。
- 评价输出 `contact.contact_step`/`contact.contact_time_s` 保留事件原值；新增
  `contact.contact_completed_step = step+1`（无事件/负索引为 `None`）与
  `contact.contact_completed_time_s = completed_step*dt`。
- 已执行步 `N = len(X_history) - int(history_includes_initial_state)`（下限 0）；
  初始帧不是执行步，也不属于末段 settle 窗口。触后观察步
  `post_contact_steps = max(0, N - contact_completed_step)`，无有效事件为 0。
- deadline 是完成步上限 400：事件 step 399（完成第 400 步）合格，step 400 不合格；
  physical/face/`racket_face`/`active`/拍速严格大于阈值等原条件不变。事件
  `step >= N` 属越界证据：`evidence_issues=["contact_step_out_of_range"]`、整回合
  不得成功，若原 `failure_reason` 优先级均未命中则用
  `invalid_evaluation_evidence`。`contact_success` 独立函数不掌握 N，不承担该检查，
  也不修改原始事件。
- 顶层新增 `index_convention={"event_step":"zero_based_post_step",
  "completed_step":"one_based_count",
  "post_contact_steps":"executed_minus_contact_completed"}`；不可达早退输出同样携带。

### 非有限证据与错误分类（F04）

- 评价前只读扫描全部已提供数值：X/U、ball_pos/ball_vel、TCP、实际 tau history，
  以及接触事件中实际提供的 `time_s`/`distance_m`/`face_speed_m_s`；缺失
  `distance_m` 仍为 `None`，不等同于 NaN。
- 出现 NaN/±Inf 或有限输入计算溢出时：`safe_complete_success=False`、
  `status="failed"`、`safety.numerical_failure=True`，并在
  `safety.numerical_failure_sources` 按固定顺序（recovery, run_metrics.error,
  X_history, U_history, ball_pos_history, ball_vel_history, tcp_speed_history,
  tau_history, contact_events, metrics）有序去重记录来源；空列表表示无数值失败。
- 受污染指标置 `None`（min joint margin、max qdot、max tcp、effort、wall time），
  独立的有限指标照常保留；不得 `nan_to_num` 填 0、不得滤掉坏帧后宣称成功，也不得
  就地清洗或写回原始 histories/事件/限位（原始非有限证据留给 E2d）。返回字典
  递归只含 JSON 原生类型，可 `json.dumps(..., allow_nan=False)` 落盘。
- `failure_reason` 原优先级不变（无合格接触 → 触前/触后安全停 → 观察不足 →
  禁止接触 → numerical_failure → settle → 未完成）；numerical 分类由
  `numerical_failure_sources` 单独保留，不被首要原因覆盖。
- 非有限限位/dt 属非法评价输入，抛 `ValueError`（不伪装科学失败）；低层结构损坏
  （缺属性/类型/shape 错误）不广义吞错，交 worker error 分支。

### v1 科学协议与 v2 实现 schema

- `protocol_version` 仍为 `'v1'`，协议 dict/hash 与历史一致；评价实现版本变化用
  输出 `schema="r1d_tuning_evaluation_v2"` 与新代码身份表达。
- `status` 仍表示“回合是否完整执行且无数值故障”（`safe_complete_success` 与
  `status=ok` 分离，settle 失败仍 `ok`）；科学成功只看 `safe_complete_success`。
  越界证据是唯一由索引完整性强制 `status=failed` 的情形。
- 历史产物的 `evaluation.json` 为 `r1d_tuning_evaluation_v1`，不得默认迁移或与 v2
  混读；下游读取新增字段前应先显式判断 schema。本任务不新增磁盘格式，E2d 负责
  原始非有限证据的磁盘保留。

### F03/F04/F05 影响表（只改变判定/记录，不改变控制动作）

| 缺陷 | 修复前 | 修复后 | 钉住测试 |
|---|---|---|---|
| F03 触后观察 | 用 `N - event.step` 的接触完成步偏差（比真实完成步大 1）：500 步时 event 400 报 100（实际完成步 99），边界判定随之放宽；初始帧仍可能进入 settle 窗口 | 用 `N - (step+1)`：event 399→100 合格、400→99 不合格；初始帧不计执行步、不进 settle 窗口；越界事件 failed | `test_completed_contact_index_boundaries`、`test_initial_frame_does_not_count_as_step`、`test_settle_window_excludes_initial_frame`、`test_out_of_range_event_cannot_succeed`、`test_legacy_contact_event_is_unchanged` |
| F04 非有限 | 只查部分 history，TCP/tau 非有限仍可能成功；指标可含 NaN 导致 `allow_nan=False` 落盘失败并退化为 worker 通用 error | 全来源扫描与 `numerical_failure_sources`；受污染指标 None；严格 JSON；worker 落 `status=failed` 而非 error，原始非有限轨迹保留 | `test_nonfinite_evidence_is_serializable_failure`、`test_nonfinite_failure_keeps_primary_reason`、`test_finite_metric_overflow_is_failure`、`test_missing_optional_values_are_not_nan`、`tests/test_r1d_tuning_worker_numerical.py` |
| F05 协议重复 | src 与 scripts 各一份 `EvaluationProtocol`，默认值相同但校验规则不同（v2 被 scripts 接受、k_hit=0、零阈值差异） | 唯一 `evaluation_protocol.py`，两旧路径同对象转发；统一严格类型/有限性/交叉校验，默认 dict/hash 冻结不变 | `test_evaluation_protocol_is_single_object`、`test_protocol_default_hash_frozen`、`test_protocol_validation_matrix`、`test_protocol_from_dict_ignores_unknown_keys` |

### Codex review R1 补强契约（只在上述 v2 契约内收紧，不新增科学语义）

- **有限输入的计算溢出（R1-01）**：不仅检查原始 history 是否非有限，还要检查
  有限输入派生出的中间量/输出量，例如 `completed_step*dt`、触限阈值
  `qdot_ratio_limit*qdot_max`、`q - q_lower`/`q_upper - q` 与 `sum(tau**2)*dt`。
  在 `np.minimum`/`np.min`/`np.max` 等 reduction 掩盖个别 `inf` 之前检查；
  命中时记 `metrics` 数值失败来源、受污染输出置 `None`，其余独立有限指标保留。
- **必要结构校验（R1-02）**：`X_history` 每帧必须 `(2*NQ,)`、`U_history`/
  `tau_history` 每帧 `(NU,)`、`ball_pos_history`/`ball_vel_history` 每帧 `(3,)`、
  `tcp_speed_history` 每元素为标量；缺属性/错 shape 抛 `ValueError` 并在消息中
  指明数组名，禁止依赖 NumPy 广播“意外”接受或拒绝。空 history、短 tau（499 帧
  不积分）等合法退化语义不变。
- **唯一协议对象不可鸭子绕过（R1-03）**：`contact_success`、`evaluate_episode`、
  `evaluate_unreachable` 与 `run_recovery_hold` 入口都要求
  `type(protocol) is EvaluationProtocol`（同一对象），伪协议抛 `TypeError`，
  不得以字段齐全的替身进入评分或恢复控制路径。合法协议路径与 E2a 契约不变。
- **`run_metrics` 归一与拒绝（R1-04）**：合法 NumPy 标量（`np.int64`/`np.bool_`/
  `np.str_`）归一为 JSON 原生 `int`/`bool`/`str`；非法字段/类型/结构（NaN 计数、
  浮点计数、布尔/字符串混用、非 Mapping 等）明确 `TypeError`/`ValueError`，
  绝不把 NaN 变 0 或伪造成功。输出 `run_metrics` 为归一后的 JSON 原生字典。
- **按指标依赖分开污染（R1-05）**：位置分量非有限只置 `min_joint_margin_rad=None`，
  速度分量非有限只置 `max_qdot_rad_s=None`；另一侧仍有限的独立指标照常输出。
  两者都命中时数值失败与来源分类规则同前。
- **缺失 `mpc_done` 的旧 `None` 语义（R2-01）**：真实 `EpisodeRunner.run` 的初始
  `no_ball` 合法早退字典（`src/ilqt/episode_runner.py`）没有 `mpc_done` 键，旧
  评价输出 `run_metrics.mpc_done=None`。因此 R2 把 `mpc_done` 加入可缺失/显式
  `None` 的字段集合（输出 `None`，不伪造 `False`），实际提供的非布尔值仍
  `TypeError`；`stop_reason`/`error` 在 R1 时已是可选字段（正常完成路径无
  `error` 键），本批未再放宽；其余字段的必填与拒绝规则不变（R1-04）。审计
  Runner 两条返回路径：初始 `no_ball` 早退与正常完成都提供 `total_steps`/
  `safe_steps`/`stop_reason`/`unsafe`，仅早退路径缺 `mpc_done`，因此仅该字段
  需要兼容。真实链路
  `EpisodeRunner.run → run_recovery_hold → evaluate_episode → 严格 JSON` 的
  `status=failed`、失败原因与零执行步证据由钉住测试覆盖，不修改 Runner。
- 钉住测试：`tests/test_r1d_tuning_evaluation_boundaries.py` 中
  `test_finite_input_overflow_in_completed_time_is_metrics_failure`、
  `test_finite_threshold_product_overflow_is_metrics_failure`、
  `test_finite_margin_intermediate_overflow_is_metrics_failure`、
  `test_damaged_history_shape_is_rejected`、
  `test_duck_typed_protocol_is_rejected_at_every_entry`、
  `test_protocol_guard_keeps_valid_recovery_path`、
  `test_numpy_scalars_in_run_metrics_are_normalized_to_json_native`、
  `test_invalid_run_metrics_is_rejected`、`test_run_metrics_must_be_mapping`、
  `test_q_only_nonfinite_keeps_finite_max_qdot`、
  `test_qdot_only_nonfinite_keeps_finite_margin`、
  `test_real_runner_no_ball_early_exit_evaluation_keeps_structured_failed`、
  `test_absent_mpc_done_keeps_legacy_none_semantics_only_for_absence`；R1-06 为
  `tests/test_r1d_tuning_schema.py::_protocol_class` 返回注解。

## 状态所有权（单一所有者）

| 有状态对象 | 唯一所有者 | 说明 |
|------------|-----------|------|
| `bundle` / `execution` / `planning` | `EpisodePreparation` | 组装、运行、指标阶段只持有引用，不重建 |
| RNG（`np.random.default_rng`） | `EpisodePreparation` | **只创建一次**；准备阶段消费次数/顺序与旧实现一致，后续阶段不得新增采样 |
| `EpisodeBudgetFacts`（`budget`） | `prepare_episode_world` 构造的 `EpisodeWorld` | 冻结标量记录，World 一次构造；Prep 同对象交接，编排只读模式投影，结果层只投影显式整数或准备事实 |
| `x0` / `p0_real` / `v0_real` | `EpisodePreparation` | 组装阶段写入 SimComponent histories 时使用副本 |
| `mpc` / `perception` / `safety` / `sim_component` / `runner` | `EpisodeAssembly` | `runner.run` 由编排层调用，阶段内不重复创建 |
| `SimComponent` 本步 prepared 目标/相位 | `EpisodeRunner` → `SimComponent.prepare_execution_step` | 每步一次，`execute` 消费后失效；执行端只保存只读引用与标量，不复制数组、不反查控制器 |
| timed 候选控制器 | `InitialResponse` → `EpisodeRunner` | 交付前由 `InitialResponse` 独占（`close()` 幂等清理）；`applied`/`ignored` 经 `take_controller()` 一次性移交后由 runner 恰一次 `stop()`，`error`/`unreachable` 不接管 |
| `TrajectoryRecorder` | `EpisodeAssembly.recorder` | 由 `hooks.build_execution_hooks` 创建，hook 放 `on_executed_hooks` 槽 |
| `SimComponent.X_history` / `U_history` / `ball_pos_history` / `ball_vel_history` / `tcp_speed_history` / `tau_history` | `post_hit` 阶段经 `execute_post_hit_step` 追加 | `assembly` 只做初始播种；`build_result` 只读并拷贝成数组 |
| 指标 dict 与最终结果 | `results.build_result` | 其余阶段不构造 `V12EpisodeResult` |

**释放/退出**：普通准备/装配/运行路径没有需要显式 `close()` 的资源；MuJoCo
环境随 `bundle` 生命周期回收，函数返回即结束。timed 路径的 `InitialResponse`
例外：未接管的候选由响应 `close()` 恰一次清理，见上文 R2-04 条目。`run_v12_episode_impl` 不是“唯一退出点”，而是三条
返回路径：①`prepare_episode` 返回边界上的**协作式早退**（绝对 deadline 已到期或取消
令牌已置位）经 `build_early_stop_result` 返回 `timed_out`/`cancelled` 终态，不构造
assembly/MPC/runner、不进入首次规划与不可达判定；②不可达早退
（`hit_info is None`）经 `build_unreachable_result` 返回，不进入 `assemble`。正常路径
在 `build_result` 返回后结束。模块级无缓存/无全局状态。

### API 变化与字段删除（B2 合并预检，公开披露）

口径：本切片相对基点（`a53150e`）只**删除**了 `EpisodeAssembly.hooks` 一个字段；其余条目是基点及其
父提交（`2ac4549`、`b76c9df` 的 r1d 完整性整改）已生效的接口变化，此处统一公开披露，便于旧调用方升级
（仓库内已无旧用法）。

- **`EpisodeAssembly.hooks` 字段删除**（S2，`assembly.py`）：该字段是拆分时遗留的
  “合并后 post_exec hook 列表”副本，**自拆分起没有任何读取方**（runner 用的是
  `on_executed_hooks` 槽与 `post_exec_hooks` 形参）；删除后构造实参同步移除。
  消费者影响：外部代码若读 `assembly.hooks` 会在属性访问时 `AttributeError`；
  应改用 `assembly.on_executed_hooks`（记录类）或组装时传入的 `post_exec_hooks`。
- **`build_post_exec_hooks` → `build_execution_hooks`，返回值 2 元组 → 3 元组**
  （`hooks.py`）：`build_execution_hooks(prep, *, dump_trajectory, post_exec_hooks)`
  返回 `(recorder_or_none, on_executed_hooks, post_exec_hooks)`，两槽语义不同
  （记录类 vs 诊断类），不得混用；旧一元组解包写法会 `ValueError`。
- **`SimComponent.check_x_wall_stop` 新增**（`src/ilqt/components/sim_component.py`）：
  POST-step X 墙判定唯一实现，`execute` 与击打后直接步进路径共用；只锁存
  `execution_stop_reason="x_wall_violation"`，**不推回、不补步**，由 runner/post_hit
  下一步停止。
- **`EpisodeRunner.on_executed_hooks` 新槽**（第 6 个 hook 槽）：execute 完整返回后、
  执行侧停止/取消/超时判定之前调用；`post_exec_hooks` 旧语义逐字保留（仅对完整通过
  判定的步运行）。
- **`results.build_early_stop_result` 新增稳定入口**：只接受 `timed_out`/`cancelled`
  两种 cause，由 `execution.py` 在 prepare 返回边界命中取消/超时时调用。
- **回合预算事实与准备字段**（S1/S2，见 §回合预算事实）：`EpisodeBudgetFacts` /
  `resolve_episode_budget_facts` 定义在 `src/sim/episode_runtime.py`；
  `EpisodeWorld` / `EpisodePreparation` 新增必填 `budget` 字段（同一对象交接，
  无 `None` 缺省、无配置回退）；`_resolve_main_steps_budget`、
  `_resolve_unassembled_main_budget` 与编排内的内联预算换算已删除，原安全准入
  职责保留为 `_configure_evaluation_safety`。
- **结果层预算参数合同**（S3）：三个早退公开 builder（不可达 / 球状态未就绪 /
  准备边界早退）保留 `main_budget: int | None = None` 签名，缺省只投影
  `prep.budget.legacy_early_max_steps`；正常 `build_result` 缺省仍投影
  `prep.total_steps`；私有 `_unreachable_result.main_budget` 必填且不再从配置
  推算。生产调用全部显式传整数，直调方按自身语义传值或缺省。
- **主控制段的 history/记录行口径（MC-33）**：生产装配 `assemble_episode` 会先为三类含初始状态的
  history 播种一帧：`X_history[0]`（`prep.x0`）、`ball_pos_history[0]`/`ball_vel_history[0]`
  （环境实际初态 `p0_real`/`v0_real`，见 `hooks._seed_ball_history`），并置
  `history_includes_initial_state=True`。此后每个**已执行物理步**由
  `SimComponent._record_step_histories` 按固定顺序追加六类各一行。以下 `n`/`n+1` 口径只适用于
  **主控制段**（不含击停后 post-hit 保持段与评价 recovery 段）：
  - 主控制段完整返回 `execute` 的 `n` 个步中，`X_history`/`ball_pos_history`/
    `ball_vel_history` 在段内本地视角长度为 `n+1`：索引 `0` 是初始帧（`t=0`），索引 `k` 是
    第 `k` 个执行步末状态（`k=1..n`）；`ball_vel_history` 与 `ball_pos_history` 一样含初始帧，
    不要把它当成只随执行步追加。
  - `U_history`/`tcp_speed_history`/`tau_history` 长度为 `n`：索引 `i`（从 0 起）对应第
    `i` 个执行步施加的控制/本步 TCP 速度/驱动关节力矩，与 `X_history[i+1]` 同一步。
  - 仅在该主控制段内，recorder 轨迹（`q_actual` 等）长度为 `n` 且行索引与 `U_history` 同步：
    `recorder[i]` 对应 `U_history[i]` 与 `X_history[i+1]`；其 `timestamp` 取
    `StepContext.step_count·dt`（该步起点）。该直接对齐关系不能推广到全回合。
- **全回合的 recorder 帧数（E+P）**：主控制段的 recorder 行由 `on_executed_hooks` 槽经
  `recorder.make_hook()` 写入，只覆盖完整返回的 `execute` 步（含执行侧停止步，
  `E = run_metrics.total_steps`）；post-hit 阶段由 `post_hit.py` 显式调用
  `recorder.record(...)` 写行，时间戳按该阶段自己的索引生成，**不是** `StepContext`；
  其 `tcp_pos` 取 `PostHitStepResult.tcp_pos`（刷新运动学后的当步最新值，不滞后一步）。
  若启用 dump，recorder 总帧数 = `E + post_hit_steps`，`results.build_result` 在保存前按该
  expected 值 fail-closed 校验。评价 recovery 步会增长组件 history，但不调用该记录
  hook、不进 recorder；因此**不得从全量 `X`/`U` 长度推断 recorder 帧数**。
- **停止步的保留**：以执行侧停止（如 X 墙 `x_wall_violation`）结束的回合，停止步的物理步进
  **已实际执行**，该步六类 history 与 recorder 行各保留恰一次、不补步、不推回（主控制段首步
  即停止时 `n=1`，即 `U_history`/recorder 为 1、`X_history`/`ball_pos_history` 为 2，见
  `tests/test_execution_x_wall_stop.py` 的生产装配用例）；停止原因另外写入运行指标
  `execution_stop_reason`/`safety_stop_count`。
- **原始组件口径不是生产合同**：原始 `SimComponent` 单独使用（不经 `assemble_episode` 播种、
  `history_includes_initial_state=False`）时，六类 history 都只随执行步追加（均为 `n`）；
  那是组件局部行为，不是上述生产装配的统一合同。

## 行数审查（contracts §1.7：>150 行函数 / >600 行文件）

| 位置 | 行数 | 职责边界 | 不再拆的理由（摘要） |
|------|------|----------|----------------------|
| `preparation.prepare_episode` | 394 | 配置→机器人→RNG/发球→击打点/IK→阈值/方向→窗口/Tube→扰动→重置 的单一路径协议 | 共享局部状态 + 严格 RNG/调用顺序；抽段需可变上下文或 30+ 参数，顺序漂移会改 RNG 消费。纯逻辑已抽 helper |
| `results.build_result` | 476 | 指标汇总 + 拍心轨迹重建 + metrics 字面量 + dump | 主体是 40+ 键、必须逐字保持的 schema 字面量；抽 helper 会变成 40 参数转发层且更易漂移。纯判定已抽 helper |
| `results._unreachable_result` | 258 | 早退结果 + 独立 metrics 字面量镜像 | 与主路径字面量相邻便于 schema 对照；抽共享构造会掩盖两条口径独立 |
| `assembly.assemble_episode` | 195 | RM65 / R1D 两条互斥组件构造分支 | 再抽会把 `prep` 十余字段当参数透传；同处对照两套安全/接触参数更利于审查 |
| `preparation.py` | 925 | 准备阶段 helper + 快照 dataclass + 上述协议函数 | 文件由多个职责单一 helper/dataclass 组成，不是单体函数 |
| `results.py` | 1743 | 指标/artifact helper + 主/早退两条结果构造 | 与旧实现逐字对齐的 schema 集中地；后续若继续增长，可按 “artifact 元数据 / 指标” 拆文件（见下） |
| `assessment.evidence.evaluate_episode` | 63 | 组合入口：协议门禁→证据采集→纯评分（一次采集 + 一次评分） | 生命周期顺序本身是冻结契约；采集与评分分别位于 `capture_evaluation_evidence` 与 `scoring.evaluate_evidence`，两者入口校验不重复 |
| `assessment.recovery.run_recovery_hold` | 256 | 恢复门禁顺序 + 逐步 filter/execute（E2a 冻结契约） | 门禁顺序与异常清理契约要求单函数逐行对照，抽分派会掩盖顺序变化 |
| `evaluation.py` | 96 | 纯兼容 facade：同名重导出（`is` 相同）+ 历史 logger 转发 | 不得保留第二份实现；按 H2 规范只做 facade，实现位于 `assessment/` |

后续可选拆分点（需先补 golden 测试，不在 B2 做）：
1. `preparation`：把 IK 余量搜索抽为 `_refine_hit_point_with_ik(...)`（输入
   `execution/p_hit/k_hit_total/init_q/limits/ball_positions_all`，输出新
   `k_hit/p_hit/v_ball_hit`）——纯计算、无 RNG，风险最低。
2. `preparation`：把候选窗口 + Tube 构造抽为 `_build_hit_window(prep 局部事实)`。
3. `results`：把 `_r1d_artifact_metadata` 及 R1D 产物子结构移到
   `episode/r1d_artifact.py`，把 `results.py` 压回指标主路径。
4. `results`：若未来 metrics schema 稳定，可定义 `EpisodeMetrics` dataclass
   一次性承载键集合；当前阶段为避免口径漂移仍保留字面量。

原则：不为行数制造转发层；任何拆分不得改变调用顺序、RNG 消费或 metrics schema。

> 行数口径：表中数字为 2026-11-25 工作树用 AST（`end_lineno - lineno + 1`）/`wc -l`
> 实测；审查记录里的旧值（如 `results.py` 961/1667）不再引用。该表是历史重点
> 审查对象的维护清单，不声称穷举全部 >150 行函数（如 `scoring.evaluate_evidence`
> 451 行、`execution._run_after_main_phase` 151 行；`post_hit` 尾段在 B1/S3 收口后
> 以 AST 实测为 `_execute_post_hit_hold` 244 行、薄入口 `_run_post_hit_hold` 51 行，
> 以源码为准）。

## 旧路径 facade 契约（`src/sim/v12_episode.py`）

- 保留 `run_v12_episode` **逐字签名**（含 9 个 `UNSET` 覆盖参数、`post_exec_hooks`，
  以及追加在末尾的 `ball_initial_state`/`evaluation_protocol`/`physics_override`/
  `cancellation` 四个可选参数；追加参数不改变旧位置/关键字调用）与
  `__all__ = ["V12EpisodeResult", "run_v12_episode"]`。
- 重导出旧调用方/测试可见的名字（含私有 helper），对象与阶段模块内**同一**。
- `run_v12_episode` 在**调用时**读取本模块 `build_v12_robot` /
  `MPCController` / `SimComponent` 并注入 `run_v12_episode_impl`，因此
  `tests/test_v12_runtime_restore.py` 的 monkeypatch 仍然生效。
- 禁止把阶段逻辑搬回 facade：`run_v12_episode` 函数体只有 docstring +
  一次 `return run_v12_episode_impl(...)`（由
  `tests/test_episode_decomposition.py` 的 AST 断言守住）。

## 顺序红线

1. 配置分辨率 → 构建 bundle → 应用限位 → 唯一 RNG → 重置/发球 → 击打点/IK →
   候选窗口 → 扰动 → 重置/球初态 → 组装 → `runner.run` → 击打后保持 → 指标/落盘。
2. 显式覆盖 > `config.runtime_overrides` > 默认；`False` / `0` 是有效值。
3. 早退 `failure_reason="ball_unreachable"` 与 `post_hit_skipped_reason` 不变。
4. **prepare 返回边界的协作式早退最先判定**：`prepare_episode` 返回后、任何不可达
   早退/组装/首次规划之前，用同一绝对 deadline 与取消令牌（取消优先）判定终态；
   命中经 `build_early_stop_result` 返回 `timed_out`/`cancelled`，不构造
   assembly/MPC/runner、不伪造轨迹与停止次数，只保留 prepare 已形成的事实。
5. 评价模式正常可达路径：`prepare` → `assemble` →
   `runner.run(max_steps=<普通模式预算投影>)`（评价观察窗口只作上限）→
   `run_recovery_hold` → `evaluate_episode`
   → `build_result`；`run_post_hit` 不得被评价分支调用；主段/恢复段异常直接
   穿透，不构造结果、不进入评分。
6. 评价模式下 `prepare` 判定不可达（`prep.hit_info is None`）是合法早退：
   仍调用 `evaluate_unreachable` 构造 `failed` 评价字典，再经
   `build_unreachable_result` 返回；此后不进入 `assemble`、`runner`、恢复或
   评分。早退结果不伪装成功。
7. 首规划飞行模式已退休（B2/S6）：旧保存配置 `first_plan_flight=True` 在运行时恢复
   入口显式拒绝，旧 Python/CLI 参数按正常参数错误失败；本模块不再有该拒绝分支。

## 允许依赖

- 标准库、`numpy`、`src.ilqt.*` 组件、`src.sim.episode_runtime`、
  `src.sim.configuration.types`、`src.sim.v12_robot_adapter`、`src.robot.constants`、
  `src.utils.mujoco_model_state`（`physics.py` 的纯派生常量刷新）。
- 不依赖 `src.sim.v12_episode`（防循环）；`import src.sim.episode` **只**导出
  `V12EpisodeResult`，不急切导入任何阶段实现（`tests/test_refactor_shared_types.py`
  的干净子进程契约），也不构建模型、不启动仿真、不写文件。需要阶段 API 时
  直接 `from src.sim.episode.preparation import prepare_episode` 等。

## 测试

```bash
python -m pytest tests/test_episode_decomposition.py tests/test_episode_runner.py tests/test_r1d_tuning_evaluation.py -q
# S1/S3 预算事实纯规则矩阵与结果层直接 builder 投影
python -m pytest tests/test_episode_budget.py -q
python -m pytest tests/test_r1d_tuning_schema.py tests/test_r1d_tuning_evaluation.py \
  tests/test_r1d_tuning_evaluation_boundaries.py tests/test_r1d_tuning_worker_numerical.py \
  tests/test_r1d_tuning_scheduler.py tests/test_r1d_tuning_results.py -q
python -m ruff check src/sim/episode src/ilqt/episode_runner.py tests/test_episode_decomposition.py tests/test_episode_runner.py tests/test_r1d_tuning_evaluation.py
# B4/S11 失败生命周期与软 deadline
python -m pytest tests/test_episode_failure_lifecycle.py tests/test_episode_safety_evidence.py tests/test_v12_episode_termination.py -q
# B1/S1–S2 执行端去 MPC 与 prepared 执行目标（目标共享/严准备/首 Tube/0 主段恢复）
python -m pytest tests/test_timing_r2_component_evidence.py tests/test_timed_episode.py \
  tests/test_episode_runner.py tests/test_episode_decomposition.py tests/test_mpc_controller.py -q
# B5/S12 评分版本（v3 默认、env 覆盖、k_hit 接线、严格协议）
python -m pytest tests/test_episode_scoring_v3.py tests/test_episode_protocol_strict.py \
  tests/test_episode_safety_evidence.py tests/test_episode_assessment_current_behavior.py -q
```

评价模式主段预算、恢复门禁、异常清理与“错误不进入评分”的契约由
`tests/test_episode_decomposition.py` 的三条 E2a/S4 联合测试、
`tests/test_episode_runner.py` 的异常清理测试与
`tests/test_r1d_tuning_evaluation.py` 的恢复门禁测试共同钉住。

E2b 的索引/有限性/唯一协议由 `tests/test_r1d_tuning_schema.py`（唯一对象、冻结
hash、校验矩阵）、`tests/test_r1d_tuning_evaluation.py`（成功/失败主场景）、
`tests/test_r1d_tuning_evaluation_boundaries.py`（完成步边界、初始帧、越界证据、
非有限矩阵、优先级、溢出、缺失值）与 `tests/test_r1d_tuning_worker_numerical.py`
（fake 回合经真实 worker 写出失败 completion 且保留原始非有限轨迹）钉住。


## 历史验证迁移（H1 / H2 / H3）

原 `tests/test_episode_assessment_equivalence.py` 把物理/协议文件逐字 SHA 固定后
比较“当前代码 vs 历史父提交”的整回合逐位等价；B1/S2 按 plan §8 把它拆成三层，
当前分支不再运行整回合逐位等价合同（该合同由固定只读 history checkout 内的原
文件继续执行）。三层职责：

- **H1 历史整回合 oracle**：固定只读 checkout
  `.worktrees/r1d-sim-integrity-history`（HEAD 冻结 `e8416ef05e24a6757bbf778615ed07c17c79134f`）
  内原封不动的测试文件 + E3 父基点 `.worktrees/r1d-sim-integrity-base-e3`
  （HEAD 冻结 `148a921fca64452cd9b551ff3c1313bdff454cef`）。命令 **cwd 必须为
  history checkout**：

  ```bash
  cd /data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history
  EPISODE_ASSESSMENT_PHASE=E3 \
  EPISODE_ASSESSMENT_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-base-e3 \
  /home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m pytest -q \
    tests/test_episode_assessment_equivalence.py tests/test_episode_assessment_baseline_contract.py
  ```

- **H2 当前 legacy 纯评分 oracle**：`tests/test_episode_assessment_equivalence.py`
  （主测试，含固定证据输入与两 root 子进程）+ `tests/test_episode_assessment_baseline_contract.py`
  （冻结身份/门禁单元回归）。环境变量只认
  `EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history`；
  **缺失/空白/不存在/缺 marker/与当前 worktree 相同一律 pytest.fail，绝不 skip**，
  旧变量 `EPISODE_ASSESSMENT_BASE` 不再被接受。冻结身份：HEAD `e8416ef`、
  `src/sim/episode/execution.py` SHA256 `ea42c9d8…`、
  `src/sim/episode/evaluation.py` SHA256 `4fe09548…`、历史 checkout 工作区干净
  （`git status --porcelain --untracked-files=all`）。两个 root 用**同一份固定
  序列化原始证据输入**（纯 NumPy/JSON，无 MuJoCo），分别调用纯评分
  `scoring.evaluate_evidence` / `contact_success` / `evaluate_unreachable`；
  共享字段逐字段严格比较（浮点按位、NaN 特判、类型严格），`safety` 逐键比较，
  当前实现新增字段必须显式列入 `_ADDITIVE_NEW_METADATA` 并逐路径校验，不得整
  字典忽略。B5 的 legacy_v1 显式选择只接在 `_score_current_legacy` 单点。
  注意：S2 时父/新同源（同一 HEAD），H2 主测试属 harness 自校验；其防退化
  价值在 B3/B5 引入行为变更后体现，比较器负例测试保证它有牙齿。运行：

  ```bash
  cd /data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-v1
  EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history \
  PYTHONDONTWRITEBYTECODE=1 \
  /home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m pytest -q \
    tests/test_episode_assessment_equivalence.py tests/test_episode_assessment_baseline_contract.py
  ```

- **H3 当前行为基线**：`tests/test_episode_assessment_current_behavior.py`，
  **不依赖** legacy base，验证当前分支纯评分两次子进程逐位一致、19 顶层键/
  schema/index_convention/子字典键集结构基线、5 组 fixture 与 12 个边界 case
  语义、`evaluate_episode` 包装层与纯评分一致、recovery 3 组 fixture 核心语义
  与重复执行一致。B3/B5 在这里按新评分版本增加断言，而不是修改 H2 的 legacy
  预期：

  ```bash
  cd /data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-v1
  PYTHONDONTWRITEBYTECODE=1 \
  /home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python -m pytest -q \
    tests/test_episode_assessment_current_behavior.py
  ```

旧 nodeid → H1/H2/H3 归属表：

| 旧 nodeid | 归属 | 当前验证位置 / 说明 |
|---|---|---|
| `equivalence.py::test_missing_base_env_fails_not_skips` | H2 | 环境变量门禁 fail-not-skip 负例（缺失/旧变量/空白/不存在/marker/同 worktree）由 `tests/test_episode_assessment_baseline_contract.py` 承担；真实门禁与冻结身份由 H2 主测试 `test_legacy_scoring_parent_vs_new` 开头校验 |
| `equivalence.py::test_fixture_parent_vs_new` | H2 + H3 | H2 `test_legacy_scoring_parent_vs_new`（纯评分 5 组 + supplement + 12 边界）；H3 承接 recovery 3 组语义与 `evaluate_episode` 包装层对比 |
| `equivalence.py::test_fixture_runner_deterministic_on_new_root` | H3 | `test_current_scoring_is_deterministic_across_children`（+ recovery 重复执行） |
| `equivalence.py::test_real_round_parent_vs_new` | H1 | 仅 history checkout 原文件执行；当前分支已删除整回合逐位等价 |
| `baseline_contract.py::test_default_phase_is_e1` | H1 | E1 phase 概念只属于历史整回合合同 |
| `baseline_contract.py::test_e3_phase_freezes_approved_parent` | H1 | 同上 |
| `baseline_contract.py::test_unknown_or_blank_phase_fails_not_skips`（8 参数） | H1 | H2 替代：`test_missing_legacy_env_fails_not_skips` / `test_blank_legacy_env_fails_not_skips`（均在 baseline_contract） |
| `baseline_contract.py::test_clean_parent_accepted_for_both_phases`（2 参数） | H1 + H2 | H2 `test_identity_accepts_clean_pinned_root` + `test_real_git_clean_status_passes_and_tracked_change_rejected` |
| `baseline_contract.py::test_dirty_parent_rejected_for_both_phases`（2 参数） | H1 + H2 | H2 `test_identity_rejects_dirty_status` + 真实 git 已跟踪改动拒绝 |
| `baseline_contract.py::test_unreadable_parent_status_rejected` | H2 | `test_identity_rejects_unreadable_status` |
| `baseline_contract.py::test_e1_rejects_identical_parent_new_execution` | H1 | E1 专属合同 |
| `baseline_contract.py::test_e3_allows_identical_parent_new_execution` | H1 | E3 专属合同 |
| `baseline_contract.py::test_e3_rejects_wrong_parent_head` | H2 | `test_identity_rejects_wrong_head`（钉死 `e8416ef`） |
| `baseline_contract.py::test_e3_rejects_wrong_parent_execution_sha` | H2 | `test_identity_rejects_wrong_execution_sha` + 新增 `test_identity_rejects_wrong_evaluation_sha` |
| `baseline_contract.py::test_phase_execution_shas_match_approved_commit_objects` | H2 | `test_frozen_commit_objects_match_pinned_shas`（改为冻结提交的 execution.py/evaluation.py 两个对象） |
| `baseline_contract.py::test_real_git_clean_parent_passes_and_tracked_change_rejected` | H2 | `test_real_git_clean_status_passes_and_tracked_change_rejected` |
| `baseline_contract.py::test_real_git_untracked_shadow_module_rejected_by_default` | H2 | `test_real_git_untracked_shadow_module_rejected`（`--untracked-files=all`） |
| `baseline_contract.py::test_real_git_hidden_untracked_config_still_rejected` | H2 | `test_real_git_hidden_untracked_still_rejected`（仓库配置隐藏未跟踪仍拒绝） |

说明：`src/sim/episode/assessment/README.md` 中旧的
`EPISODE_ASSESSMENT_BASE=/abs/path/to/parent_worktree` 命令示例已过期，当前入口
以本节为准（该文件不在 B1/S2 写 scope，改动列入 B1 报告遗留项）。

## 何时读

- 改 V12 回合阶段顺序、RNG 消费、配置应用、执行端目标交接（`prepare_execution_step`）、post-hit/hold 或结果字段时；
只调用回合时用 `from src.sim.v12_episode import run_v12_episode`，不必进入阶段模块。

## 最小用例

```python
from src.sim.configuration import resolve_v12_config
from src.sim.v12_episode import run_v12_episode

config = resolve_v12_config()
result = run_v12_episode(config)
print(result.hit_type, result.hit_step, len(result.X))
```
