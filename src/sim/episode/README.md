# episode — V12 闭环 episode 层

## 当前阶段（B2：阶段拆分）

`run_v12_episode` 原本是约 778 行的单体函数（`src/sim/v12_episode.py`
L703-1480）。B2 把它拆成下列阶段模块；旧路径只保留 facade：

| 模块 | 职责 | 稳定入口 |
|------|------|----------|
| `preparation.py` | 运行时覆盖解析、`build_v12_robot`、限位应用、机器人/场景事实、发球（RNG 唯一创建/消费）、击打点 + IK 余量过滤、候选窗口/Tube、球速扰动、环境重置与球初态 | `prepare_episode(config, *, 9 个覆盖参数, robot_builder=...)` → `EpisodePreparation` |
| `assembly.py` | MPCConfig/MPCController、感知/安全/执行组件、`EpisodeRunner`、轨迹记录 hook 组装；RM65/R1D 分支差异 | `assemble_episode(prep, *, mpc_controller_cls, sim_component_cls, dump_trajectory, post_exec_hooks)` → `EpisodeAssembly` |
| `hooks.py` | `TrajectoryRecorder` 构造与 `post_exec_hooks` 合并、球初态 history 播种 | `build_post_exec_hooks(...)`、`_seed_ball_history(...)` |
| `post_hit.py` | 击打后 20 步保持（stop_reason 门控 + 逐帧 append） | `run_post_hit(prep=, assembly=, run_metrics=)`、`_apply_post_hit_phase`、`_run_post_hit_hold` |
| `results.py` | 指标汇总、R1D 产物元数据、`V12EpisodeResult` 构造、dump_trajectory；透传 `evaluation` / `physics_snapshot` / `evaluation_evidence` | `build_result(...)`、`build_unreachable_result(prep, ...)` |
| `execution.py` | 编排：prepare → assemble → run → post_hit（legacy）/评价分支（恢复→**采集一次证据→同一对象评分**） → result | `run_v12_episode_impl(...)` |
| `evaluation_protocol.py` | 唯一评价协议定义：字段校验、规范 JSON/hash helper（旧路径同对象转发） | `EvaluationProtocol`、`canonical_json`、`sha256_text` |
| `assessment/records.py` | T7 评价冻结记录类型（唯一类定义）：`RecoveryOutcome`、`ContactEvidence`、`EvaluationEvidence` | `RecoveryOutcome`、`ContactEvidence`、`EvaluationEvidence` |
| `assessment/scoring.py` | T7 纯评分：协议门禁、合格接触判定、v2 索引/有限性输出、指标汇总、`evaluate_unreachable` | `contact_success`、`evaluate_evidence`、`evaluate_unreachable`、`EVALUATION_SCHEMA` |
| `assessment/evidence.py` | T7 证据采集与组合入口（一次采集 + 一次评分，协议门禁先于采集）；E2d 的 worker 通过 `capture_evaluation_evidence` + `scoring.evaluate_evidence` 单次捕获、同对象评分并同步序列化 | `capture_evaluation_evidence`、`evaluate_episode` |
| `assessment/recovery.py` | T7 恢复保持（`_hold_control` 控制生成 + `run_recovery_hold` 逐步 filter/execute；历史 logger 名 `src.sim.episode.evaluation`） | `_hold_control`、`run_recovery_hold` |
| `evaluation.py` | 纯兼容 facade：只做同名重导出（`is` 相同、`__module__` 指向 `assessment.*`），不保留第二份实现 | 旧路径全部名字（`EvaluationProtocol`、`contact_success`、`run_recovery_hold`、`evaluate_episode`、历史私有 helper） |
| `physics.py` | T7 物理失配覆盖：先拒绝共享执行/规划模型；只改执行模型 damping/armature/球拍质量/restitution，刷新派生常量并保存双环境快照（含派生字段） | `PhysicsOverride`、`apply_physics_override`、`capture_physics_snapshot` |
| `types.py` | 共享结果类型（B1/P1 迁入，唯一类定义） | `V12EpisodeResult` |

## T1 评价协议（`assessment/` / `evaluation.py` facade / `physics.py`）

- 评价实现已拆分到 `assessment/`：记录类型（records）、纯评分
  （scoring）、证据采集与组合入口（evidence）、恢复保持（recovery）；
  `evaluation.py` 只是同名对象兼容 facade，不保留第二份实现，
  因此旧路径导入的名字与实现模块 `is` 相同。

- `run_v12_episode` 新增 `ball_initial_state`、`evaluation_protocol`、`physics_override`
  三个可选参数；全部为 `None` 时保持 legacy 行为。
- 评价模式主段预算取 `min(prep.total_steps, protocol.total_steps)`：准备阶段按
  真实击球时域 + 随挥算出的预算不得被协议总步数放大，协议总步数只作上限；
  同时把安全器 `k_hit_remaining` 设为 `max(99, terminal_exempt_steps + 1)`，
  即评价全程禁用终段速度豁免。主段 `runner.run(max_steps=<该预算>)`；安全
  拒绝后不再推进物理步；只有正常 `mpc_done`/`max_steps` 才进入
  `run_recovery_hold`，恢复段每步过同一 `PredictiveSafetyFilter`，不使用旧
  `post_hit` 20 步未滤波保持。
- 评价模式在 `prepare_episode` 之后、不可达早退之前拒绝生效的
  `first_plan_flight=True`（抛 `ValueError`）；首次飞行会改变物理步与评分口径，
  评价路径不支持。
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

- 清理边界从“尝试 `self._mpc.start(...)`”开始，覆盖首次飞行 `advance_ball`、主
  循环与 `stop_reason` 判定；区间内任一步抛 `BaseException`（含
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
- 晚触发预算截断：主段预算沿用 `prep.total_steps = total_horizon +
  follow_through_steps`（评价模式再与 `protocol.total_steps` 取小）。直到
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
| `x0` / `p0_real` / `v0_real` | `EpisodePreparation` | 组装阶段写入 SimComponent histories 时使用副本 |
| `mpc` / `perception` / `safety` / `sim_component` / `runner` | `EpisodeAssembly` | `runner.run` 由编排层调用，阶段内不重复创建 |
| `TrajectoryRecorder` | `EpisodeAssembly.recorder` | 由 `hooks.build_post_exec_hooks` 创建 |
| `SimComponent.X_history` / `ball_*_history` | `post_hit` 阶段追加 | `assembly` 只做初始播种；`build_result` 只读并拷贝成数组 |
| 指标 dict 与最终结果 | `results.build_result` | 其余阶段不构造 `V12EpisodeResult` |

**释放/退出**：没有需要显式 `close()` 的资源；MuJoCo 环境随 `bundle`
生命周期回收，函数返回即结束。`run_v12_episode_impl` 是唯一退出点：
早退（`hit_info is None`）只经 `build_unreachable_result` 返回，不进入
`assemble`；正常路径在 `build_result` 返回后结束。模块级无缓存/无全局状态。

## 行数审查（contracts §1.7：>150 行函数 / >600 行文件）

| 位置 | 行数 | 职责边界 | 不再拆的理由（摘要） |
|------|------|----------|----------------------|
| `preparation.prepare_episode` | ~350 | 配置→机器人→RNG/发球→击打点/IK→阈值/方向→窗口/Tube→扰动→重置 的单一路径协议 | 共享局部状态 + 严格 RNG/调用顺序；抽段需可变上下文或 30+ 参数，顺序漂移会改 RNG 消费。纯逻辑已抽 helper |
| `results.build_result` | ~370 | 指标汇总 + 拍心轨迹重建 + metrics 字面量 + dump | 主体是 40+ 键、必须逐字保持的 schema 字面量；抽 helper 会变成 40 参数转发层且更易漂移。纯判定已抽 helper |
| `results._unreachable_result` | ~170 | 早退结果 + 独立 metrics 字面量镜像 | 与主路径字面量相邻便于 schema 对照；抽共享构造会掩盖两条口径独立 |
| `assembly.assemble_episode` | ~156 | RM65 / R1D 两条互斥组件构造分支 | 再抽会把 `prep` 十余字段当参数透传；同处对照两套安全/接触参数更利于审查 |
| `preparation.py` | 852 | 准备阶段 helper + 快照 dataclass + 上述协议函数 | 文件由多个职责单一 helper/dataclass 组成，不是单体函数 |
| `results.py` | 961 | 指标/artifact helper + 主/早退两条结果构造 | 与旧实现逐字对齐的 schema 集中地；后续若继续增长，可按 “artifact 元数据 / 指标” 拆文件（见下） |
| `assessment.evidence.evaluate_episode` | ~60 | 组合入口：协议门禁→证据采集→纯评分（一次采集 + 一次评分） | 生命周期顺序本身是冻结契约；采集与评分分别位于 `capture_evaluation_evidence` 与 `scoring.evaluate_evidence`，两者入口校验不重复 |
| `assessment.recovery.run_recovery_hold` | ~150 | 恢复门禁顺序 + 逐步 filter/execute（E2a 冻结契约） | 门禁顺序与异常清理契约要求单函数逐行对照，抽分派会掩盖顺序变化 |
| `evaluation.py` | ~190 | 纯兼容 facade：同名重导出（`is` 相同）+ 历史 logger 转发 | 不得保留第二份实现；按 H2 规范只做 facade，实现位于 `assessment/` |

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

## 旧路径 facade 契约（`src/sim/v12_episode.py`）

- 保留 `run_v12_episode` **逐字签名**（含 9 个 `UNSET` 覆盖参数）与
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
4. 评价模式正常可达路径：`prepare` → `assemble` → `runner.run(max_steps=min(
   prep.total_steps, 协议总步数))` → `run_recovery_hold` → `evaluate_episode`
   → `build_result`；`run_post_hit` 不得被评价分支调用；主段/恢复段异常直接
   穿透，不构造结果、不进入评分。
5. 评价模式下 `prepare` 判定不可达（`prep.hit_info is None`）是合法早退：
   仍调用 `evaluate_unreachable` 构造 `failed` 评价字典，再经
   `build_unreachable_result` 返回；此后不进入 `assemble`、`runner`、恢复或
   评分。早退结果不伪装成功。
6. 评价模式下 `first_plan_flight` 解析后生效值为 True 时，在 `prepare` 之后、
   `hit_info is None` 早退之前抛 `ValueError`；优先级高于上述不可达早退
   （两者同时成立时只抛错，不构造不可达结果）。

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
python -m pytest tests/test_r1d_tuning_schema.py tests/test_r1d_tuning_evaluation.py \
  tests/test_r1d_tuning_evaluation_boundaries.py tests/test_r1d_tuning_worker_numerical.py \
  tests/test_r1d_tuning_scheduler.py tests/test_r1d_tuning_results.py -q
python -m ruff check src/sim/episode src/ilqt/episode_runner.py tests/test_episode_decomposition.py tests/test_episode_runner.py tests/test_r1d_tuning_evaluation.py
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


## 何时读

改 V12 回合阶段顺序、RNG 消费、配置应用、post-hit/hold 或结果字段时；
只调用回合时用 `from src.sim.v12_episode import run_v12_episode`，不必进入阶段模块。

## 最小用例

```python
from src.sim.configuration import resolve_v12_config
from src.sim.v12_episode import run_v12_episode

config = resolve_v12_config()
result = run_v12_episode(config)
print(result.hit_type, result.hit_step, len(result.X))
```
