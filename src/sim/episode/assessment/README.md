# episode.assessment — 恢复执行 / 证据采集 / 纯评分分离（E1）

本包是 V12 episode 评价链路的**深模块**：把原来集中在
`src/sim/episode/evaluation.py` 的三类关注点拆成独立、可单独测试的层。

| 关注点 | 模块 | 职责 |
|--------|------|------|
| 契约记录 | `records.py` | 唯一的冻结记录类型：`RecoveryOutcome`、`ContactEvidence`、`EvaluationEvidence` 及类型别名 |
| 恢复执行 | `recovery.py` | `run_recovery_hold` / `_hold_control`：主控制段结束后的保持控制、安全滤波、物理执行与 E2a 门禁语义 |
| 证据采集 | `evidence.py` | `capture_evaluation_evidence`：写者停止后一次性读取回合状态；`evaluate_episode` 兼容入口（一次采集 + 一次评分） |
| 纯评分 | `scoring.py` | `contact_success` / `evaluate_evidence` / `evaluate_unreachable` 及纯 helper：只读证据与协议，按 `legacy_v1` / `r1d_execution_safety_v2` / `r1d_protocol_scoring_v3` 三份合同返回既有 JSON 结构 |

`src/sim/episode/evaluation.py` 只保留**同对象 facade**（旧路径兼容）：
逐名重导出父模块原有的 25 个模块级名字以及 `EvaluationProtocol`，不复制实现、
不定义 wrapper。旧调用方与既有测试继续从旧路径导入；新代码推荐使用本包。

## 依赖方向与 import 副作用

```
records  ←  scoring  ←  evidence  ←  execution
   ↑          ↑
   └──────  recovery
scoring / recovery  →  evaluation_protocol（唯一 EvaluationProtocol）
```

- `assessment/__init__.py` 是**轻量**入口：只从 `records` 导出冻结类型，不急切
  导入 `evidence`/`scoring`/`recovery`，也不加载 MuJoCo。`import
  src.sim.episode.assessment` 不会建模型、启动仿真或写文件。
- `records.py`、`scoring.py` 顶层不 import MuJoCo，也不 import
  `evidence`/`recovery`/`execution`/`preparation`/`resources`；纯评分可在没有
  仿真环境、没有模型文件的机器上单独运行。
- `evidence.py` 顶层不 import `scoring`（`evaluate_episode` 内延迟 import），
  避免“采集层反向依赖评分层”的 import 期耦合；独立使用 `capture_evaluation_evidence`
  不需要评分层可用。
- `recovery.py` 顶层 import `mujoco`（力矩模式前馈需要 `mj_rne`），副作用等级与
  父 `evaluation.py` 顶层 `import mujoco` 相同。
- 本包不读时间/文件/RNG、不访问配置全局、不推进一步物理（恢复执行除外）。

## 推荐入口

```python
# 1) 在线编排（与旧 evaluation.evaluate_episode 行为一致）：
#    协议门禁 → 一次 capture → 一次 score，不缓存、不重复采集。
from src.sim.episode.assessment.evidence import evaluate_episode

evaluation = evaluate_episode(
    prep=prep,
    assembly=assembly,
    run_metrics=run_metrics,
    protocol=protocol,
    recovery=recovery,
)

# 2) 分步采集 + 纯评分（同一线程内紧邻调用，见下文借用期限）：
from src.sim.episode.assessment.evidence import capture_evaluation_evidence
from src.sim.episode.assessment.scoring import evaluate_evidence

evidence = capture_evaluation_evidence(
    prep=prep,
    assembly=assembly,
    run_metrics=run_metrics,
    recovery=recovery,
    wall_time_s=wall_time_s,
)
evaluation = evaluate_evidence(evidence, protocol)

# 3) 离线纯评分（不建机器人/不加载 MuJoCo）：
from src.sim.episode.assessment.records import (
    ContactEvidence, EvaluationEvidence, RecoveryOutcome,
)
from src.sim.episode.assessment.scoring import evaluate_evidence

evidence = EvaluationEvidence(
    nq=..., nu=..., dt=..., history_includes_initial_state=False,
    x_history=x_frames, u_history=u_frames,
    ball_pos_history=..., ball_vel_history=...,
    tcp_speed_history=..., tau_history=...,
    contact_events=(ContactEvidence(...), ...),
    q_lower=q_lower, q_upper=q_upper, qdot_max=qdot_max,
    run_metrics={"total_steps": 12, "safe_steps": 12, "mpc_done": True,
                 "stop_reason": "mpc_done", "unsafe": False},
    last_stop_reason=None,
    recovery=RecoveryOutcome(start_step=12, end_step=12, steps=0),
    wall_time_s=0.0,
)
evaluation = evaluate_evidence(evidence, protocol)

# 4) 单点判定 / 不可达（内部同样只做纯计算）：
from src.sim.episode.assessment.scoring import contact_success, evaluate_unreachable
contact = contact_success(contact_events, protocol)
unreachable = evaluate_unreachable(protocol)  # 默认 reason="ball_unreachable"

# 5) 恢复保持（会真实 filter/execute，需要活跃回合对象）：
from src.sim.episode.assessment.recovery import run_recovery_hold
recovery = run_recovery_hold(
    prep=prep, assembly=assembly, protocol=protocol, run_metrics=run_metrics,
)
```

## 同步借用契约（重要）

`EvaluationEvidence` **不是深拷贝快照**。采集与评分共用同一线程内一个很短的
“写者已停止 → 评分完成 →（可选）序列化完成”窗口，窗口内以借用方式读取原始
history/限位，不复制大数组/长列表。`frozen=True` 只阻止字段属性重绑，**不能**
保证底层 ndarray/list 不可变。

### 借用 vs 值快照

| 字段 | 语义 | 说明 |
|------|------|------|
| `x_history`/`u_history`/`ball_pos_history`/`ball_vel_history`/`tcp_speed_history`/`tau_history` | **借用** | ndarray 为同一对象、list 为同一 list；不 copy、不改 `writeable`、不 tuple 化、不 setflags |
| `q_lower`/`q_upper`/`qdot_max` | **借用** | 直接引用 `prep.limits` 的有效限位数组 |
| `contact_events` | 值快照 | `tuple[ContactEvidence, ...]`，只保留被评分消费的标量字段，完整原始顺序；`time_s`/`face_speed_m_s` 的显式 `None` 原样保留（缺键仍 0.0） |
| `run_metrics` | 值快照 | 只投影六键（`total_steps`/`safe_steps`/`mpc_done`/`stop_reason`/`unsafe`/`error`）中**存在**的键，缺键不伪造 |
| `recovery` | 值快照 | 冻结 `RecoveryOutcome`（不可变） |
| `last_stop_reason`/`dt`/`nq`/`nu`/`history_includes_initial_state`/`wall_time_s` | 值快照 | 标量原值（`dt` 不做 float 归一，保证异常消息 repr 与旧入口一致） |

### 借用期限（必须遵守）

1. 只能在**写者停止后**采集：主控制段、恢复保持段都已结束，不会再 execute/filter；
2. 采集与评分必须在**同一线程**内紧邻完成（`capture → score →（可选）serialize`）；
3. 窗口内调用者**禁止**：继续 `step`/`execute`/`filter`/模型 API、写 history 数组或
   对借用数组 `setflags(write=False/True)`、跨线程共享证据、把证据缓存到全局/类/
   闭包/异步任务、把原始数组再交给别的组件；
4. 窗口结束（评分返回/序列化完成）后，本包不再引用这些对象，调用者可自由复用底层缓冲；
5. 跨线程/长期保存需要调用方**自行复制**：在窗口内深拷贝为普通内存，再构造新的
   证据或序列化产物。E2d 的磁盘 schema/序列化 writer 负责这一点。

### 生命周期违约示例（错误）

```python
evidence = capture_evaluation_evidence(prep=..., assembly=..., ...)

# 违约 1：采集后继续推进仿真/写 history —— 评分会读到与“写者停止”时不同的数据。
prep.execution.step(...)              # 不允许
sim_component.X_history.append(new_x) # 不允许

# 违约 2：跨线程/异步执行评分或持有证据 —— 借用窗口要求同一线程。
asyncio.create_task(score_later(evidence))   # 不允许

# 违约 3：缓存证据供后续回合/全局使用 —— 底层数组会被写者复用。
CACHE["last_evidence"] = evidence            # 不允许

# 违约 4：为了“安全”给借用数组改 flags 或就地清洗非有限值。
evidence.x_history[-1].setflags(write=False) # 不允许（改属主对象）
evidence.x_history[-1][~np.isfinite(...)] = 0.0  # 不允许（改属主数据）

# 违约 5：把 evidence 交给会延迟/反向读取的消费者（日志、队列、线程池）。
```

正确做法：在窗口内同步完成 `evaluate_evidence`，需要留存的只有评分结果
（JSON 原生 dict）或按 E2d 规范显式序列化的副本；如必须保存原始证据，先深拷贝：

```python
snapshot = EvaluationEvidence(
    nq=evidence.nq, nu=evidence.nu, dt=evidence.dt,
    history_includes_initial_state=evidence.history_includes_initial_state,
    x_history=np.array(evidence.x_history, copy=True),   # 显式复制
    # ... 其余 history/限位同样显式复制 ...
    contact_events=evidence.contact_events,
    run_metrics=dict(evidence.run_metrics),
    last_stop_reason=evidence.last_stop_reason,
    recovery=evidence.recovery,
    wall_time_s=evidence.wall_time_s,
)
```

## 非有限值契约

必须区分两类“异常数值”，二者走不同路径：

1. **输入契约非法（调用方错误）**：`dt` 缺失/非正/非有限、`limits` 形状不是
   `(nq,)` 或含非有限值、history 形状与逐帧宽度不符、`run_metrics` 不是映射或
   字段类型非法等。评分层在打分前直接抛 `ValueError`/`TypeError`（消息与旧入口
   一致），**不产生评价结果**。这类值不是“数值失败”，不得计入
   `numerical_failure`，调用方必须修正输入。
2. **合法输入中的非有限数据（数据质量事实）**：history、接触事件
   （`time_s`/`distance_m`/`face_speed_m_s`）、`wall_time_s` 等取值可以为
   `NaN`/`Inf`。采集层**原样保留**（不抹零、不替换、不提前清洗）；评分层按协议
   把它计入 `numerical_failure=True` 与 `numerical_failure_sources`（来源顺序：
   `recovery`、`run_metrics.error`、六类 history、`contact_events`、`metrics`），
   或令对应指标为 `None`，输出仍保证严格 JSON（`allow_nan=False`）。

边界补充：

- 缺 optional history 用 `None` 表示“缺失”（旧评分入口抛 `ValueError`），
  零长度历史与“缺失”语义不同，评分层按旧契约分别处理；
- `ContactEvidence.time_s`/`face_speed_m_s` 的**显式 `None`** 不是缺失键：缺键
  仍取父缺省值 `0.0`，显式 `None` 原样保留到证据；评分层只在父实现真正消费该
  字段的物理 `face` 接触路径抛父同款 `TypeError`，非物理/非 `face` 事件则跳过。
  采集层禁止把 `None` 洗成 `0.0`（会改变事件可评性与抛错时机）。

## 与 `evaluation.py` facade 的关系

- 旧路径 `src.sim.episode.evaluation` 保留父模块原有导出面（`contact_success`、
  `evaluate_episode`、`evaluate_unreachable`、`run_recovery_hold`、
  `RecoveryOutcome`、`EvaluationProtocol`、`logger`、`EVALUATION_SCHEMA`、
  `INDEX_CONVENTION`、私有 helper 等），每个名字与实现模块中的对象 **`is` 相同**，
  `__module__` 指向实现模块。
- facade **不**转发 E1 新增的 `capture_evaluation_evidence`/`evaluate_evidence`/
  `ContactEvidence`/`EvaluationEvidence`；新代码请直接从 `assessment.*` 导入。
- `execution.py` 保持统一编排：`prepare → assemble → run → recovery（或
  legacy post-hit）→ capture→evaluate → result`；评价模式下调用
  `assessment.evidence.evaluate_episode`（内部一次 capture + 一次 score），
  顶层 import 名与既有 monkeypatch 注入点保持不变。

## E2d 交接：完整证据字段与序列化要求

E2d 负责“产物 schema + 序列化 writer/reader”，**不得**在本文件字段名/采集时点
之外重新定义证据。序列化应保存下列全部字段（从原始 `EvaluationEvidence`
独立保存，禁止从汇总 `evaluation` dict 反推）：

| 字段 | 类型 / shape | 借用/快照 | 序列化注意 |
|------|--------------|-----------|-----------|
| `nq` / `nu` | `int` | 快照 | 原值 |
| `dt` | `float` | 快照 | 原值（含非有限，按 E2d 编码） |
| `history_includes_initial_state` | `bool` | 快照 | 原值 |
| `x_history` | `VectorHistory`，`(N+b, 2*nq)`，`b=int(flag)` | 借用 | 原样保存含初始帧；`N` 由评分层推导 |
| `u_history` | `(N, nu)` | 借用 | 原样保存 |
| `ball_pos_history` / `ball_vel_history` | `(N+1, 3)` 或 `None` | 借用 | `None` 表示缺失，不得替零 |
| `tcp_speed_history` | `(N,)` 或 `None` | 借用 | 不含初始帧；`None` 表示缺失 |
| `tau_history` | `(N, nu)` 或 `None`（较短历史允许 `(M, nu)`，`M<N`） | 借用 | 按原对象完整保存（不转 `None`、不裁剪）；只有 `None` 才表示缺失；积分不可得仅令评分指标 `control_effort_integral_n2m2s=None` |
| `contact_events` | `tuple[ContactEvidence, ...]` | 快照 | 完整原始顺序；全部 9 字段；`time_s`/`face_speed_m_s` 显式 `None` 原样保留（缺键仍 0.0），NaN/Inf 可逆编码；禁止把显式 `None` 洗成 0.0 |
| `q_lower` / `q_upper` / `qdot_max` | `(nq,)` | 借用 | 原样保存 |
| `run_metrics` | `Mapping[str, object]` | 快照 | 只含实际存在六键，缺键不补；`mpc_done` 缺失合法（`None`） |
| `last_stop_reason` | `str \| None` | 快照 | 原值 |
| `recovery` | `RecoveryOutcome` | 快照 | `to_dict()` 全部 7 字段 |
| `wall_time_s` | `float \| None` | 快照 | 原值（可非有限） |
| `safety_evidence` | `Mapping[str, object] \| None` | 快照 | B3/S8：执行安全证据 version=1 的规范 JSON 值；`None` 表示未适用（RM65/fake/旧证据），**不得**与“零违例”混同；序列化/反序列化按原映射保留，未知字段拒绝 |

E2d 读取约束：

- 序列化格式（JSON 字段名、数组/NaN/Inf 的可逆编码、digest/schema 版本）由 E2d
  自定，可新增字段；但**不得**改本表字段名、shape 语义、借用/缺失语义、采集时点；
- 反序列化后只构建 `EvaluationEvidence`，再调用唯一的
  `scoring.evaluate_evidence` 重算；禁止另写第二套评分实现；
- 数组必须保存为独立副本（磁盘/跨进程已脱离借用窗口）；NaN/Inf 必须可逆编码，
  不得在写盘时洗零。

## B3/S8 执行安全证据与版本化评分（C-001/C-010/E-003）

本节的实现落在 `src/sim/contact_observation.py`（采集）、`records.py`
（`EvaluationEvidence.safety_evidence` 快照字段）、`scoring.py`（版本化判据）
与 `src/sim/episode/results.py` / `execution.py`（结果与编排接线）。

- **单一来源**：安全证据只来自真实执行环境的 `ContactObserver`（`ProfileSimEnv`
  的物理步钩子），经 `run_metrics["safety_evidence"]` 一次注入结果/产物/评分；
  评分层不自行从 `X_history`/`stop_reason`/`hit_type` 反推。无法证明生命周期
  完整时写 `sampling_complete=false`，不能把“没有证据”当成“零违例”。
- **三类停止语义必须区分**：
  1) **预测拒绝**（`last_stop_reason` 为过滤器的 `stop_reason`，如
     `x_wall_forbidden`/`unreachable`）：规划侧未通过，未发生真实禁触；
  2) **实际禁止接触**（`safety_evidence.observed_forbidden_contact_steps > 0`）：
     真实物理步内观测到保护对 `distance <= 0`，即使此前已击中也判失败；
  3) **证据不完整**（`sampling_complete=false`）：观察器异常、漏采样或未知
     直接步进，评分 fail-closed 并给出 `safety_evidence_incomplete`。
- **离散观测限制**（如实记录）：采样是每积分步后按“本步积分接触副本 + 当前
  位形独立查询”两阶段检查；`mj_step` 内部子步扫掠与穿过后复原的瞬时接触可能
  检测不到，`observed_forbidden_contact_steps == 0` 只表示“已采样位形与积分
  接触中未观测到”，不是连续时间无碰撞证明。正 margin 仅诊断，不升级为违例。
- **停止计数与运行状态分开**：`safety_stop_count` 是本回合锁存的 0/1
  安全终止事件数（预测拒绝、实际禁触、X 墙、观察器故障）；`emergency_stop_count`
  是规划安全器既有制动触发计数（仅规划器生命周期内，不等于真机物理急停）；
  `execution_outcome`/`status` 是运行状态（completed→ok、failed→error），
  不代表科学命中与否；三者都不代替评分结果。
- **版本化合同**：`EVALUATION_CONTRACT_VERSION_LEGACY = "legacy_v1"` 保持旧
  19 键输出逐字段不变（历史重评分/旧缓存）；B5/S12 起 R1D 新回合默认
  `r1d_protocol_scoring_v3`（见下一节），`r1d_execution_safety_v2` 降为显式
  历史版本。v2/v3 输出在旧 19 键上追加
  `evaluation_contract_version` / `safety_evidence` / `safety_pass` /
  `safety_problems` 共 23 键；通过条件为 applicability=applicable、
  sampling_complete=true、无 initial 违例、observed_forbidden_contact_steps=0，
  且原成功条件不变；unknown/incomplete 一律 false 并给明确 `safety_problems`，
  不误报“已碰撞”。RM65/fake 保持 legacy_v1（不适用安全采样）。
- **身份隔离**：合同版本进入评分证据与调参 campaign 身份；旧缓存/旧
  campaign 不会因“新增字段”被假命中，也不会自动升级。

## B5/S12 评分合同 v3（`r1d_protocol_scoring_v3`，R1D 默认）

B5/S12 起 R1D 评价回合默认评分合同是 `r1d_protocol_scoring_v3`
（`EVALUATION_CONTRACT_VERSION_V3`）；`r1d_execution_safety_v2` 降为显式历史
版本，`legacy_v1` 保持旧 19 键逐字段不变。三个版本都只在 `scoring.py` 一处
解析与判分，`evaluation.py` facade 不复制实现。

- **版本解析（显式优先）**：`_resolve_evaluation_contract_version(evidence,
  explicit)` 显式参数优先；`None` 时按证据推断——
  `safety_evidence.applicability == "applicable"` → v3，否则 legacy_v1
  （**不再推断 v2**）。显式版本不在白名单（`legacy_v1` /
  `r1d_execution_safety_v2` / `r1d_protocol_scoring_v3`）抛 `ValueError`。
  历史 v2 结果/旧缓存重评分必须显式传 `r1d_execution_safety_v2`，不能依赖
  推断。
- **合格接触（D-006 权威拍面单源）**：`_contact_success_v3` 只按真实拍面原始
  证据判：`physical_contact is True`（严格布尔，`bool()` 强制值拒绝）、
  `surface_kind == "face"`、`other_geom_name == face_geom_name`（权威拍面 geom
  名由 `EpisodeAssembly.contact_face_geom_name` 透传到
  `EvaluationEvidence.face_geom_name`；R1D 取 `bundle.geometry.racket_face_geom`，
  RM65 为 `None`）、`face_speed_m_s` 有限且**严格大于**
  `protocol.contact_min_face_speed_m_s`、
  `completed_step <= contact_deadline_step`。v3 **不看 `hit_type`**、不再用
  硬编码 `racket_face` 名匹配；失败时给明确 `reason`：
  `no_physical_contact` / `face_geometry_unresolved` / `non_face_geom` /
  `non_finite_face_speed` / `face_speed_too_low` / `contact_too_late` /
  `no_qualified_contact` / `invalid_physical_contact`。显式 v3 但证据缺
  `face_geom_name` 时 fail-closed（`face_geometry_unresolved`）。
- **完整继承 v2 安全否决（D-005）**：v3 复用 `_evaluate_safety_evidence`，
  applicability=applicable、`sampling_complete is True`、无 initial 违例、
  `observed_forbidden_contact_steps == 0` 等条件与 v2 相同；
  `failure_reason` 优先级仍为 v2 规则（`safety_evidence_incomplete` >
  `observed_forbidden_contact`）再回退 legacy 优先级；`status` 语义同 v2
  （legacy 合格但安全否决 → `error`）。unknown/incomplete/违例一律拒绝，
  不因缺少证据而误报成功。
- **D-004 清理**：删除不可达的 `safety_filter_stop_before_contact` 失败分支
  （B3 时期死分支）；输出键 `safety.stop_before_contact` 保留、语义不变，
  legacy/v2 输出不受影响。
- **k_hit_remaining 接线（D-002）**：`src/sim/episode/execution.py` 不再把安全器
  `k_hit_remaining` 设为 `max(99, terminal_exempt_steps + 1)`，改为
  `int(protocol.k_hit_remaining)` 后接线到 `assembly.safety`；若
  `k_hit_remaining <= terminal_exempt_steps` 在评价路径抛 `ValueError`
  （评价全程禁止终段速度豁免）。默认 99 保持，显式 120 生效。
- **身份影响**：评分合同版本写入 `evaluation` 输出、`run_metrics` 与产物顶层
  `evaluation_contract_version`，并进入 T7 task/campaign 身份与 verify 重评分
  版本解析（见 `src/sim/episode/README.md` 与 `scripts/exp/README.md`）；旧
  campaign/旧产物不会因新增版本字段被假命中，也不会自动升级；重评分旧证据
  必须显式指定与写入时一致的版本。

## 测试入口

```bash
# B3：执行安全观察与版本化评分（含真实 R1D 短回合 e2e）
pytest tests/test_execution_contact_observation.py \
       tests/test_episode_safety_evidence.py \
       tests/test_episode_runner.py \
       tests/test_v12_episode_termination.py \
       tests/test_episode_assessment_scoring.py \
       tests/test_episode_assessment_evidence.py \
       tests/test_episode_assessment_records.py -q

# B5/S12：v3 默认合同、严格拍面判定、严格协议解析与版本解析
pytest tests/test_episode_scoring_v3.py \
       tests/test_episode_protocol_strict.py \
       tests/test_episode_assessment_current_behavior.py \
       tests/test_episode_assessment_compat.py \
       tests/test_episode_assessment_records.py \
       tests/test_episode_assessment_evidence.py \
       tests/test_episode_assessment_scoring.py -q

# 既有评价 + 兼容 facade + 编排
pytest tests/test_episode_assessment_compat.py \
       tests/test_episode_decomposition.py \
       tests/test_r1d_tuning_evaluation.py \
       tests/test_r1d_tuning_evaluation_boundaries.py -q

# H2/H3（当前分支；H1 历史整回合 oracle 只在固定 history checkout 内执行）
EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history \
  pytest tests/test_episode_assessment_equivalence.py \
         tests/test_episode_assessment_baseline_contract.py \
         tests/test_episode_assessment_current_behavior.py -q
```

## 维护提示

- 本包承担评价语义：改 `scoring.py` 等于改协议行为。任何行为改动都应先跑
  父/新 equivalence，再跑旧评价测试；纯结构重构不得改变协议 hash、schema、
  index 约定、原因优先级、步数预算、控制公式、RNG 与物理值。
- 新增字段/入口需要同时更新：`records.py` 契约、本 README、E2d 交接表与
  facade 导出面审计（旧路径不扩大）。
- B5/S12 已把默认评分合同切到 `r1d_protocol_scoring_v3`。再改版本必须同时
  更新 `scoring.py` 常量/白名单、`evaluation` 输出键契约、产物顶层字段、
  调参 task/campaign 身份与 verify 版本解析、H3 当前行为基线；legacy_v1
  输出必须保持逐字段不变，不能用“忽略 safety 字典”的方式放行新旧差分。
