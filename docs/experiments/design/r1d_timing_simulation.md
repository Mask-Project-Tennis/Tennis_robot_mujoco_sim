# R1D 显式 timing 仿真设计（延迟发球 / 虚拟可见 / JT↔停止对照）

**状态**: 实现完成、工程验证中（S4–S6） · **范围**: R1D 右臂仿真 · **不影响** `timing=None` 旧路径

## 目的

在既有 R1D 右臂 V12 管线（`run_v12_episode`）上增加**显式时序实验模式**，用于回答：

1. 首计划尚未就绪时，机器人能否按固定逻辑时刻等待、到期发球并继续受检观察；
2. 当首响应/重规划结果被注入虚拟延迟时，回合是否只在规定虚拟可见时刻使用它，
   而不会被更快的真实求解或更慢的主机等待改变逻辑结果；
3. 当前计划耗尽时，沿用原 JT 缓冲回退（`jt`）与锁存停止并受检制动（`stop`）
   两种策略在同一观察窗口下的工程行为差异。

该模式是**实验设施**，不是新的控制律：不改变目标权重、增益、物理参数、控制周期、
求解预算或安全阈值，也不宣称实时性能（离线仿真量级）。

## 术语与时间轴

| 符号 | 含义 |
|------|------|
| `W` = `prepare_wait_s` | 发球逻辑时刻（秒）。`None` 表示“首个有效首结果就绪才发球”；有限值表示固定时刻，即使结果提前就绪也等到 `W` |
| `D0` = `first_response_delay_s` | 首响应虚拟延迟。`None` 表示首响应永不自动可见（该组合只允许有限 `W`） |
| `Di` = `replan_delay_cycle_s` | 重规划请求的虚拟延迟循环；第 i 个请求使用 `Di[i % len(Di)]` |
| `exhaustion_policy` | `"jt"`：缓冲耗尽后沿用原 `_compute_buffer_fallback` 的 JT 计算原语；`"stop"`：锁存停止击球，只执行既有制动律至观察结束 |
| `r` | 虚拟运行时间（秒），`r = 0` 为发球前虚拟起点 |
| `n` | 发球后已完成的物理步数 |
| `T` | 原评价协议总观察步数（`EvaluationProtocol.total_steps`，当前 500） |
| `dt` | 控制/物理步长（沿用环境） |

语义规则：

- **发球前不推进臂/球物理步**。准备与首求解在宿主侧完成，其真实墙钟仅作为
  `preparation_wall_s` 证据记录。`D0`/发球时刻是**虚拟事件**：宿主不为等待
  `D0` 而 sleep，虚拟事件到达即按逻辑时间推进释放/发球，因此同一
  `D0`/`W`/`preparation_wall_s` 输入的可见步、控制序列与停止事实不随真实
  算力波动。真实资源 deadline/取消仍按协作边界单独检查，可截断未释放/未发球
  回合（这是有意的宿主等待/资源超时行为变更；逻辑虚拟事件不变）。
- 有限 `W`：发球逻辑时刻固定为 `W`；结果提前就绪也不提前发球。
- `W=None`：仅在首响应 `outcome=ok` 且可接纳时发球；`error`/`unreachable` 以未发球
  终态结束（记 `planner_error`/`unreachable`）。
- 发球后 `r = W + n*dt`。首响应的 `origin_step = 0`（相对发球）；发球后提交的请求
  `origin_step = n_submit`。结果 `k_hit` 按 `origin_step + result.k_hit_new - n` 换算，
  过门禁后安装；过期前缀被裁剪，不重放、不插值、不补发。
- `W=0` 且 `D0=0` 在发球边界处理就绪，不额外制造“免费提前一步”。
- 单逻辑在途：`DelayedReplanMode` 每次只持一个请求/结果；busy 时的拒绝不消耗
  `request_id`、不重复求解；同一控制边界最多提交一次；被拒绝的普通过期结果
  保留 controller 供后续规划，但**不得**作为目标、JT 或 warm-start 来源。
- 结果就绪与旧缓冲耗尽同时发生时，先检查新候选，再判耗尽；安全/停止锁存
  优先于接纳。
- 主控制截止 `main_cutoff_step = total_horizon + follow_through_steps`（相对发球；
  即“原主控制截止”：原计划 horizon 步加随挥步，`no_follow_through=True` 时
  `follow_through_steps=0`，退化为 `total_horizon`）。`n` 达到该值后锁存停止击球，
  之后只运行既有制动律直至观察预算结束；`T` 以内的物理观察不被压缩。
- 正常完成（`stop_reason=mpc_done` 且规划正常结束）走既有 `run_recovery_hold`
  （固定 q_ref、runtime kp/kd）。策略停止（`stop` 策略耗尽、规划失败、无可用首计划、
  主控制截止）**不**进入该函数（其入口只接受 `mpc_done`/`max_steps`），而是由 timed
  分支用同一既有制动律逐步受检执行到 `T`。
- **观察完整与规划完成是两个事实**：`observation_complete` 只表示物理观察步数达到
  原协议 `T`（包括主控制截止/策略停止后由制动律补满），**不**表示规划正常完成；
  正常完成须独立满足 `stop_reason=mpc_done`。计算终态（`unreachable`/`planner_error`）
  与 `max_steps` 即使观察补满，也不得写成 `mpc_done`；`timing_report` 中不得用
  `observation_complete` 覆盖或替换原 `stop_reason` 与原评价的 `mpc_done` 事实。

## 安全与 None 语义

- 无已接受击球窗口时，执行/预测事实 `ExecutionPhysicsFacts.k_hit = None`：
  碰撞门控保留首次真实球—拍接触通道；`strict_braking_check(k_hit_remaining=None)`
  **不触发**终段速度豁免（全程严格检查）。
- 每个物理步给安全预测器设置真实 `RecoveryWindow(physical_step=n,
  remaining_main_steps=T-n, remaining_post_hit_steps=0)`；`n=T` 时不再构造窗口。
- 新模式下候选验证采用“当前候选一步 + 其后既有制动律到 T”的有限退路回放；
  这不是对未来 MPC/JT 轨迹的预测，也不延长求解预算。被安全滤波器拒绝时，
  不执行其返回的未验证制动、不补步，保留真实已完成步计数。
- 当前代 planner `error`/`unreachable` 锁存计算失败；后续物理接触不能隐藏该失败。
  旧代/过期/空前缀属于普通拒绝，可继续已有有效计划。

## 证据与报告

`V12EpisodeResult.timing_report`（缺省 `None`，旧产物不新增键）在 timing 模式下写入
`schema="r1d_timing_v1"`，字段包括：

- `spec`：本次有效时序参数快照（W/D0/Di/policy）；
- `release`：首响应可见时刻、结果（applied/ignored/error/unreachable/…）、可见时物理步、
  准备墙钟；
- `requests` / `controls`：每请求的 submit/ready/apply/拒绝记录（按 `request_id`
  合并延迟模式请求日志、MPC 接纳账本与首响应 0 号准备链快照；原始日志字段另见
  `request_events`），每实际控制步的 `physical_step / phase / control_source / plan_id /
  accepted_buffer_index / runtime_s`；
- `jt`：JT 累计步与最长连续段；`policy_stop_steps`；
- `stop`：停止原因、观察是否完整、超时/取消/不安全；
- `execution`：真实完成物理步数与 execute 次数；
- 原评价结果与末状态分别保留，物理失败不得用后续接触掩盖。
- `timing_report` 是 timing 模式的**权威报告视图**（由单一权威记录生成，不另设可写总线）；
  `evaluation`、`stop` 与原规划/执行终态分栏保留，后续接触或观察补满不得覆盖失败。
- 缺字段修复状态（R1-fix 批次，对应 R1-10）：补齐 `sampling_complete` 与
  `contact_outcome`（`qualified` / `not_qualified` / `unknown`）、首请求预告来源
  （`scheduled_serve` 预告，不是传感器观测）、有效参数快照（W/D0/Di/policy 原样）、
  逐请求 apply/拒绝原因/代际/真实求解与处理 wall、完整及安装序列 hash；三种完整性
  （`served` / `observation_complete` / `sampling_complete`）分开报告、不互相顶替。
- 事实唯一出口（R2-03）：`sampling_complete` 以恢复后、评价采集之前的最终安全证据
  为唯一权威值，在 `execution` 装配处同步进 `metrics` 一次；runner 回合结束时写入的
  同名字段只是恢复前中间值，可被该最终值覆写，报告/结果层/产物只读最终值。
  `contact_outcome` 在最终事实装配处由 `metrics.sampling_complete`、
  `metrics.observation_complete` 与原评价 `contact_success` 生成一次
  （`True` → `qualified`；`False` 且采样与观察均完整 → `not_qualified`；其余 →
  `unknown`）；接触事实导出不再接收第二份安全证据、不再自行归并采样来源。接触/采样
  缺失或截断时保持 `unknown`，不得用后续补满覆盖失败。

### 终态投影与交付边界（R2 修正）

- `release` / `visible` / `serve` / `apply` 是四个独立事实：`release` 是首响应整包
  实际交付给宿主的时刻（可在发球之前发生，不限有限 `W`；`W=None` 且首响应不可接纳
  时也可能已交付未发球）；`visible` 只随实际交付产生（与 `release` 同时刻，未交付
  时为 `None`）；`serve` 是真正进入发球执行的时刻，与 `release`/`visible` 相互独立
  （`W=None` 下只有可接纳首响应才发球）。`apply` 事实来自真实 MPC 接纳/拒绝决策
  边界账本的 `apply_runtime_s`/`apply_step`：真实 MPC 的拒绝同样可能记录非空 apply
  决策边界；是否成功安装/生效必须结合 `decision == applied`、`plan_id` 与安装序列
  哈希判断，不能把非空 `apply` 直接当作安装成功。无 controller（无真实 MPC 接纳
  调用）或宿主准备阶段就失败、从未发生真实接纳调用的路径，`apply` 必须为空，不得
  从 `visible` 或 `release` 伪造。
- 未交付原因：有限 `D0` 但在可见前结束 → `ended_before_visible`；`D0=None`
  （永不交付）→ `never_visible`；已交付未发球 → `released_not_served`。报告
  拒绝原因按此投影；runner 的 `timing_first_response_delivery` 与报告顶层
  `visible_*` 使用同一 release 事实，不以 `served` 抹掉 `visible`。
- `stop.reason` / `timed_stop.reason`：最终归一执行停止原因优先（恢复安全停止时
  为安全原因），缺失回退规划停止原因；`timing_report.planning_terminal` 保留恢复前
  主段原因（如 `mpc_done`）与 `controller_done`；`mpc_done` 独立字段保持原义，
  恢复取消/超时 latch 不得覆写主段规划终态。


评价复用 `capture_evaluation_evidence` / `evaluate_evidence`：`served`、
`observation_complete`、`sampling_complete` 分开报告；`contact_outcome` 三分
（`qualified` / `not_qualified` / `unknown`）。工程回合物理失败（未命中、停止）是
科学结果，不通过调参挽救；也不把“未观察到的接触”写成“已证明未命中”。

## 成本字段口径（延迟参数的输入来源）

`TimingExperimentSpec` 的 `D0`/`Di` 是**实验显式注入的虚拟延迟**，不是测量值；
延迟取值只能来自既有成本证据，且各字段来源与范围不同，不能混算：

- `preparation_wall_s`：首响应准备的整段墙钟（准备链 + 首求解 + 结果准备，见
  `src/sim/episode/assembly.py` 的 `prepare_initial_response` 计时），只作首响应
  总准备成本证据。它**包含**首求解，不能与 `solve_wall_s`/`solver_wall_s` 或
  `D0` 相加当作端到端延迟。
- `DelayedReplanMode.request_log` 的 `solve_wall_s`（`wall_time_s` 是同一值的
  兼容别名；见 `src/ilqt/strategies/replan_mode.py` 的 submit/consumed 事件）：
  每个重规划请求中**只计 `_replan_fn` 实际求解**的墙钟；不含请求深拷贝、感知
  采样、发布/安装与宿主调度。它只是“求解本身”的下界，不是请求从提交到可用的
  全成本。
- `timing_report.requests[*].solver_wall_s`（规范化逐请求报告字段，与上一条
  `request_log.solve_wall_s` **不同来源、不可混同**）：它不是原始请求日志的
  求解字段。0 号请求来自首响应准备链（候选 MPC 的首求解账本与
  `InitialResponse.timing_snapshot()` 快照合并，见 `src/ilqt/mpc_controller.py`、
  `src/sim/episode/assembly.py` 与 `src/sim/episode/execution.py`；只有真实调用
  首求解并完成测量才非空，未调用为 `None`）；`applied` 请求由 MPC 接纳账本写入；
  未被消费/未应用的请求可以为 `None`。不得用 0 补齐，也不得用一个来源反推另一个
  来源的值；需要逐请求原始求解值时，读 `timing_report.request_events` 中同源
  事件的 `solve_wall_s`。
- `first_plan_ms`：普通路径 `EpisodeRunner.run` 的首规划**诊断**指标，计时区间
  包围整个 `mpc.start`（`src/ilqt/episode_runner.py` 的 `t_first_plan` 区间）：
  **包含** start 内部初始化、首求解以及首计划/活动缓冲安装；**不含**此前的感知
  reset 与首次球读取，也**不含**随后的执行发布与恢复；未执行首规划（预取消/预到期）
  时如实记 0。它不参与 timed 时序决策，也不能当作准备链或 solver 成本证据；
  timed 路径使用上述 `preparation_wall_s`/`solve_wall_s`/`solver_wall_s` 证据。
- 缺字段保持缺失（`None`），**不得填 0、猜测或由缺失值自动推导实验参数**；
  旧产物可能只有 `first_plan_ms`，不得把它改名为首响应总成本，也不得由它反推
  `D0`/`Di`。
- 实测成本与显式注入延迟**不得重叠相加**：`ready_runtime_s = submitted_runtime_s + Di`
  是注入的虚拟可见时刻，不是真实墙钟；报告分别保留实测成本与注入参数。

最小示例（读取既有报告的成本字段，再显式填 `TimingExperimentSpec`）：

```python
from src.ilqt.plan_timing import TimingExperimentSpec
from src.sim.v12_episode import run_v12_episode

# 既有产物 payload：从 timing_report 读取成本字段（缺字段/旧产物为 None）。
timing_report = report["timing_report"]
release = timing_report["release"]
preparation_s = release.get("preparation_wall_s")   # 整段准备+首求解实测（证据）
first_row = next(
    (
        row
        for row in timing_report["requests"]
        if int(row.get("request_id", -1)) == 0
    ),
    None,
)
# 首响应整包快照字段；未调用首求解为 None，不得填 0，也不得反推 request_log。
solver_s = None if first_row is None else first_row.get("solver_wall_s")

# 缺成本证据时保持未知：不得自动填 0，也不得由未知值自动推导 D0/Di。
if solver_s is None or preparation_s is None:
    raise ValueError(
        "该报告缺少 preparation_wall_s/solver_wall_s，成本未知；"
        "禁止自动填 0 或由未知值推导延迟，请改用独立指定的实验值"
    )

# 实验者据 solver_s 的量级人为选定延迟档位（示例值）；注入延迟是独立指定量，
# 不把 solver_s 换算成 D0，也不与实测成本相加。None 另有“永不交付”语义，
# 不能拿缺失值顶替。
first_response_delay_s = 0.2   # 独立指定；与实测成本无关
replan_delay_cycle_s = (0.05, 0.1)  # 同上，独立指定
timing = TimingExperimentSpec(
    prepare_wait_s=0.0,
    first_response_delay_s=first_response_delay_s,
    replan_delay_cycle_s=replan_delay_cycle_s,
    exhaustion_policy="jt",
)
result = run_v12_episode(config, evaluation_protocol=EvaluationProtocol(), timing=timing)
assert result.timing_report["schema"] == "r1d_timing_v1"
```

## 使用方式

```python
from src.ilqt.plan_timing import TimingExperimentSpec
from src.sim.v12_episode import run_v12_episode

timing = TimingExperimentSpec(
    prepare_wait_s=0.0,        # 到期发球；None=首结果就绪才发球
    first_response_delay_s=0.2,
    replan_delay_cycle_s=(2.7,),
    exhaustion_policy="jt",    # 或 "stop"
)
result = run_v12_episode(config, evaluation_protocol=EvaluationProtocol(), timing=timing)
assert result.timing_report["schema"] == "r1d_timing_v1"
```

组合限制（模型推进前拒绝）：

- 仅 R1D 右臂；必须提供原 `evaluation_protocol`；
- 禁止真实 `async_mode=True`、`dump_trajectory`、`physics_override`；`W=None` 时禁止
  `D0=None`；
- 首规划飞行（`first_plan_flight`）已在 B2/S6 退休，timed 模式不再需要该组合限制：
  旧保存配置 `first_plan_flight=True` 会被显式拒绝，旧 Python/CLI 参数按正常参数
  错误失败；复现旧首飞结果请使用固定基点 `394274ec8e836a94361df1259b8f20dc32c3995c`；
- `timing=None` 时新参数完全不参与、旧行为与旧产物字节不变；
- 左臂击球支持不恢复；RM65 旧回归保留。

## 验证

- 时序数据与延迟可见：`tests/test_plan_timing.py`；
- 准备/装配/共享首计划：`tests/test_timed_episode.py`；
- 无计划安全物理步与 None 语义：`tests/test_execution_physics_single_source.py`、
  `tests/test_post_hit_safety_filter.py`；
- 回合编排与报告：`tests/test_timed_episode.py`、`tests/test_execution_evidence_runner.py`；
- 旧路径回归：`tests/test_episode_decomposition.py`、`tests/test_r1d_v12_acceptance.py`、
  `tests/test_r1d_closed_loop.py`、`tests/test_v12_shared_pipeline.py`。

八回合工程验证（两模式 × 两时序设置 × 两耗尽策略）使用固定场景
`configs/scenarios/r1d_v12_active.yaml`，每回合保存原评价与 `timing_report`；
结果与逐项对照保存在任务记录目录，不把原始日志入库。

## 限制

- 仅离线 MuJoCo 仿真；性能为离线量级，**不得称实时**；
- 未接硬件、未接 DDS；不新增真机能力；
- 不支持 RM65 新时序模式、不支持左臂击球；
- 不改变原冻结权重/增益/物理/周期/求解预算/安全阈值；
- 原评价协议下物理失败（未命中/停止）是允许的科学结果，工程验证不做命中调参；
- 旧 `exp23_nofreeze` 首飞组合网格（RM65）已在 B2/S6 退休；新 timed 模式是另一
  入口/口径，**不等价覆盖**旧 RM65 全部组合。历史数据/报告只读保留，复现旧首飞
  行为请使用基点 `394274ec8e836a94361df1259b8f20dc32c3995c`。
