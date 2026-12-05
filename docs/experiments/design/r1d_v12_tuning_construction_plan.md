# R1D V12 T7 调参施工方案（历史记录）

> 2026-12-06 归档说明：本文保留已提交的 T0–T4/P0 实施记录及当时冻结协议；下文“P1 未启动”等状态仅指记录时点。后续 P0–P4 结果见[调参指南](../../r1d_tuning_guide.md)，本页不作为当前任务队列。

> 状态：**T0/T2/T3/T1/T2 真实接线/T4 已完成；P0 gate 已完成（100/100 终态），P1 未启动**。本文冻结实验协议、执行契约与阶段门禁；P0 结果见 §8.3，仅作 gate 诊断，不改变科学协议。
>
> 依据：[`r1d_v12_parallel_tuning.md`](r1d_v12_parallel_tuning.md)（2026-11-20，设计存档）。
> 关联：[`r1d_v12_parity_matrix.md`](r1d_v12_parity_matrix.md)、[`../reports/2026-11-18-r1d-v12-parity.md`](../reports/2026-11-18-r1d-v12-parity.md)、`docs/architecture/2026-11-20-sim-experiment-construction-plan.md`（本地过程资料，未随仓库分发，本地不可得）。
>
> 本方案不修改 `experiment_data/exp*`、T7 冻结配置和 paper；所有新实验数据只能写入 `experiment_data/r1d_v12_tuning/<campaign_id>/`。

---

## 0. 一页结论

1. **重构 F0 已完成并合入交付提交 `13b95bf`**；调参分支 `sim-exp/tuning-integration` 直接从该提交起，已包含通过 F0 的交付内容，**不需要先合并 `main`**。原“T1 与重构争同一批文件”的冲突已解除。
2. **选定顺序（D4=B 的接续）**：先固定接续基线并迁移 T0/T2/T3；再做 T1 真实闭环；然后 T2 真实单回合接线 + T4 端到端；最后 P0 gate，再 P1–P4。
3. **已冻结**：候选空间 48 组/模式（第 0 组基线 + 47 组随机，按有效配置去重）；评价协议 v1（500 步、触后 ≥100 步、末段 20 步、全程无终段豁免、恢复保持只在正常结束后执行）。
4. **当前状态**：T0/T2/T3 已从 `tuning-prep` cherry-pick 到 `sim-exp/tuning-integration`（`8ac37a0` / `4a7f484` / `83bae9d` / `efdca25`）；T1 已落 `src/sim/episode/evaluation.py` + `physics.py` 并通过真实两模式冒烟，提交 `4283f73` + `43982a1`；T2 真实单回合接线已完成（`run_campaign` 1 torque + 1 position，`completion → journal/CSV/catalog → T3` 全链路通过），T3 嵌套指标读取修复 `e4696b1`，触后安全停只统计合格接触的修复 `3d327de`；T4 文档/索引已更新。P0 gate 已完成（2026-11-21 15:51–15:57 CST，commit `e98c4c7`，campaign `r1d-t7-0f7f27ce3dd4`，100/100 终态，W=8，wall 338.44s）。T0–T4 合并 59 项测试通过。P1 等代码身份冻结后启动。科学协议仍按 D2/D3 冻结。

---

## 1. 决策记录

| 编号 | 决策 | 取值 | 状态 |
|---|---|---|---|
| D1 | 本轮范围 | 只出方案，暂不实现 | 已确认 |
| D2 | 候选空间 | 按设计冻结：每模式 48 组 | 已确认 |
| D3 | 评价协议 | 按设计 v1 冻结 | 已确认 |
| D4 | 排期 | **B 方案（已完成）**：T0/T2/T3 迁移、T1/T2 真实接线、T4、P0 gate 均已完成 | 已确认（2026-11-20）；2026-11-21 P0 完成 |
| D5 | 首期实施范围 | T0–T4 全量 + P0 gate（按 B 方案分两段实施） | 已完成；P1 待启动 |
| D6 | campaign 启动 | 必须等 T1–T4 验收 + P0 gate + 代码身份冻结 | P0 已通过；P1 启动时确认 |

> D2/D3 冻结后，任何修改都必须升设计版本、重算协议哈希和 `campaign_id`，不能在 campaign 中途改。

---

## 2. 目标、成功定义与边界

### 2.1 科学问题

T7 固定 seed42 已证明两模式真实拍面 active，但冻结 torque 配置靠较短评价时域结束；留出集出现触后腕 pitch safety stop。本实验回答三个问题：

1. 控制参数能否提高**完整安全击球率**，而不只是提高接触率？
2. 收益能否在**新来球**上重现？
3. 对估计阻尼/armature/球拍质量/弹跳系数失配是否敏感？

torque、position 分别选参、分别报告；模型真实物理参数与控制器参数分层，禁止把“增加仿真阻尼”当作控制性能提升。

### 2.2 成功定义

- `contact_success`：`physical_contact=true`、`surface_kind=face`、`other_geom_name=racket_face`、同物理帧拍速 `>0.3 m/s`、物理判定 active。最小距离只单独记录，不作为成功条件。
- `safe_complete_success`：合格接触 + 足够触后观察（≥100 步）+ 全评价期无安全拒绝/EMERGENCY/禁止接触/数值异常 + 末段稳定（连续 20 步 `abs(qdot) <= min(0.5 rad/s, 0.1*qdot_max)` 且 TCP ≤ 0.1 m/s）。
- `status=ok` **不等于**主指标；只有 `safe_complete_success=true` 才算完整成功。

### 2.3 明确不做

- 不修改 `experiment_data/exp*`、T7 冻结配置、paper。
- 不扩大安全限值、不缩短 horizon、不忽略 safety stop 来提高分数。
- 不把仿真阻尼/armature 的增加解释为控制性能提升。
- 不宣称硬件、实时性或论文完整复现证据。
- 不在 P4 看过结果后继续调参；不换 P2 其他候选替换 P4 结论。

---

## 3. 与重构施工方案的关系

### 3.1 冲突矩阵

重构方案当前状态：**F0 已完成并合入 `13b95bf`（approved / 可交付）**；`main` 与 `sim-exp/integration` 均在该提交，工作树干净。调参分支 `sim-exp/tuning-integration` 直接以 `13b95bf` 为基线，不再等待 F0，也不需要先合并 `main`。

| 重构任务 | 涉及文件 | 与调参的关系 | 冲突等级 | 处理 |
|---|---|---|---|---|
| P1 公共类型 | `src/sim/episode/{types.py,...}` | T1 评价模块直接落在新包 | 已解除 | T1 写入 `src/sim/episode/evaluation.py` |
| A1/B1/C1 | `src/sim/configuration/`、`src/sim/episode/`、`src/sim/artifacts/` | 迁移 `v12_episode.py`、`v12_robot_adapter.py`、`episode_artifacts.py` | 已解除 | 旧 facade 保留，T1 只改阶段模块和可选参数 |
| A2/B2/C2、D1/E1 | 继续拆分/收敛 | 可能改 `episode_runner.py`、`sim_component.py` | 已解除 | F0 已完成，T1 可直接追加记录/分支 |
| F0 | 全链路 parity | 要求行为/签名/数值/产物不变 | 已通过 | P0 gate 已通过，P1 待启动 |
| T0 | `scripts/exp/r1d_tuning_schema.py` 等 | 全新文件 | 无 | 已迁移，19 项测试通过 |
| T2 | `scripts/exp/run_r1d_tuning.py` 等 | 全新文件 | 无 | 已迁移；真实 1 torque + 1 position 接线通过 |
| T3 | `scripts/extract/extract_r1d_tuning_results.py` | 全新文件 | 无 | 已迁移；真实 completion 嵌套指标读取已修复 |
| T4 | `scripts/README.md`、`src/README.md`、`AGENTS.md` | 改索引文档 | 低 | 已完成；P0 已通过 |

### 3.2 F0 完成后的接续结论

F0 已完成并合入 `13b95bf`，上一版 §3.2 的四条“不能在 F0 前落 T1”理由（同文件、parity 门禁、CPU 竞争、代码身份）均已不再适用。T1 现在直接写新包：球初态注入接 `src/sim/episode/preparation.py`，评价/恢复接 `execution.py`/`post_hit.py`，指标接 `sim_component.py`/`results.py`，产物接 `src/sim/artifacts/`；旧 `src/sim/v12_episode.py` facade 只转发新增可选参数，保持对外签名和 legacy 默认行为。campaign 仍须在 T1–T4 验收、P0 gate 和代码身份冻结之后启动，避免任务身份跨提交漂移。

### 3.3 当前接续顺序

```text
13b95bf（F0 交付，approved）
  └─► sim-exp/tuning-integration
        ├─► 已迁移 T0/T2/T3（8ac37a0 / 4a7f484 / 83bae9d / efdca25），44 passed
        ├─► T1 评价协议 + 单回合真实闭环（src/sim/episode/）  ✅ 4283f73
        ├─► T2 真实单回合接线（两模式小规模）                  ✅ 1 torque + 1 position
        ├─► T4 文档/索引/端到端                                ✅ 本次
        ├─► P0 gate（100 正式任务 + 固定诊断样本测 W=1/2/4/8/16）  ✅ 100/100 终态
        └─► P1 → P2 → P3 → P4（阶段屏障，不自动连跑；P1 未启动）
```

- P0 已完成：commit `e98c4c7`，campaign `r1d-t7-0f7f27ce3dd4`，100 个任务全部终态，W=8，wall 338.44s；结果见 §8.3。
- 当前只推进到 P0 gate 结束；P1 尚未启动，等待用户确认与代码身份冻结。
- T2/T3 的 44 项测试和 fake episode 验证不能替代真实单回合；T4 已打通 1 torque + 1 position 的真实端到端，P0 已完成 100 个正式任务。
- P0 通过后才允许 P1；阶段间不自动连跑。

### 3.4 worktree 与迁移边界

- 历史准备分支：`sim-exp/tuning-prep @ 359cf4e`（基线 `399e568`），保留不动。
- 当前工作分支：`sim-exp/tuning-integration`，worktree `/data/fxy/research/Tennis_robot_mujoco_sim_worktrees/tuning-integration`，基线 `13b95bf`。
- T0/T2/T3 已 cherry-pick 到当前分支；T1 只允许改 `src/sim/episode/`、`src/sim/artifacts/`、`src/sim/v12_episode.py` facade、`src/sim/v12_robot_adapter.py`、`src/sim/profile_sim_env.py`、`src/ilqt/components/sim_component.py`等服务代码，并为改动补测试。
- `main` 暂不合并；交付前如需合并，由协调者另开合并步骤，不阻塞 T1。

### 3.5 既有批量设施复用结论（2026-11-20 复核）

对照 `skills/experiment_design.md`、`scripts/exp/batch_runner.py`、`scripts/exp/run_r1d_paper_smoke.py`、`results/r1d_v12_parity/t7/run_validation.py`、`scripts/exp/run_catalog.py` 后，**科学协议不变，工程实现有 4 处修正**：

1. **复用 `batch_runner` 的身份/resume/CSV 原语，不复用它的进程模型。**
   - 复用 `RunIdentity`、`ResumeKey`、`make_config_id`、`compute_config_hash`、`parse_result_line`、`CSV_FIELDS`、`build_command`。
   - `batch_runner.run_batch` 用 `ProcessPoolExecutor + subprocess.run(capture_output=True, timeout=...)`，默认 60s，且超时只杀子进程；不满足本方案要求的“有界 ThreadPoolExecutor + Popen + 进程组/Job Object + 原子 completion”。T2 只借原语，不改造 `run_batch`。
2. **`catalog.json` 直接对齐 `RunCatalog v1`**（`scripts/exp/run_catalog.py`）：`schema_version=1`、`robot_id/run_root/data_root/runs_csv/manifest_path/source_sets` 必填、`path_base=run_root`；T3 用 `load_catalog`/`resolve_run_path`，不再另造 catalog schema。
3. **T0 的 TaskSpec 必须保存完整 argv 与有效配置**，不能学 `run_validation.py` 只传 `--robot-config` 而依赖默认值。`--runtime-config`、`--racket-config`、`--task-overrides` 与解析后的有效配置全部显式写入 TaskSpec 并参与 `task_id`；发球几何必须按 **R1D 分支**取有效值：`resolve_v12_config` 的 `serve_box_halfsize` 是 RM65 语义 `[4.0,0.1,0.15]`，`src/sim/episode/preparation.py::_resolve_serve_box_halfsize` 会交换 X/Y 得到 R1D 的 `[0.1,4.0,0.15]`；`_resolve_serve_box_center` 会把中心从 `[0,-8,1.2]` 改为 `target_center + (serve_distance,0,0)`，基线为 `[-3.75,-0.9,1.2]`。T0 必须以这两个 R1D 有效值生成 case，不能直接读 `serve_config` 的 RM65 语义值。
4. **超时与并发按既有事实修正**：`batch_runner` 默认 60s 太短；`run_validation.py` 用 1800s；`r1d_paper_smoke` 默认 900s。T0/T2 初始冻结 900s，P0 实测 p99 后再统一修订。`run_r1d_paper_smoke.py` 因历史多进程 MuJoCo 段错误强制 `workers=1`；P0 必须实测 W=1/2/4/8/16，若 W>1 出现新增崩溃则先定位，不能假设 16 worker 可用。

另：`run_r1d_paper_smoke.py` 的 `_validate_completed_artifacts`（JSON+NPZ 键+身份校验）、`_collect_runs`（路径相对化）、`_catalog_payload`（catalog 落盘）比 `run_validation.py` 更完整，T2/T3 应复用这些模式；`scripts/exp/run_r1d_paper_smoke.py` 是比通用 skill 更贴近 R1D 的参考。

---

## 4. 科学协议（冻结）

### 4.1 阶段与预算

总预算 **9,940 回合**。阶段屏障：前一阶段全部任务终态（或明确缺失）后才选择，未闭合不能晋级。

| 阶段 | 回合 | 设计 | 输出/决策 |
|---|---:|---|---|
| P0 | 100 | 冻结基线 × 50 新案例 × 2 模式 | 验证完整评价、测 W、定统一超时；不改科学指标 |
| P1 | 3,840 | 48 配置（含基线）× 40 共用案例 × 2 模式 | 每模式选 4 个非基线合格候选 |
| P2 | 2,000 | 4 候选 + 基线 × 200 新案例 × 2 模式 | 每模式固定 1 个；候选点估计须高于基线 |
| P3 | 2,000 | 1 候选 + 基线 × 10 物理条件 × 50 新案例 × 2 模式 | 每条件不低于同条件基线 0.10；否则保留基线 |
| P4 | 2,000 | 锁定候选 + 基线 × 500 新案例 × 2 模式 | 配对确认；最终报告，不再调参 |

- P1 少于 4 个合格候选：只晋级实际合格者；无合格候选则该模式停止并报告原因，不重复跑基线。
- 单回合是最小调度单位；不把一个候选的 seeds 绑在某个 worker；搜索顺序由独立 `schedule_seed` 打乱。
- P1–P4 不自动连跑；阶段决策文件记录候选与原因。

### 4.2 候选空间（每模式 48 组）

以修复后有效配置展开值为基线 B；保持底座/升降/初始姿态/球拍/工作区/来球分布/安全上限一致。所有乘数先展开成绝对值写入 candidate 文件，再从原始配置层解析；候选覆盖在 derive/禁用随挥归零前应用。

每模式固定 48 组：

- 第 0 组：原 T7 控制参数（基线）。
- 第 1–47 组：从有限集合独立均匀抽取，RNG 为 `numpy.random.default_rng(20261120)`；torque 先生成，position 后生成。
- 按**有效配置**去重后继续抽样至 47 组；生成器版本、完整候选列表、摘要搜索前保存。
- 禁用随挥时，不因无效 follow 参数产生多个等价候选。

**torque（8 维）**：

| 维度 | 取值 | 映射 |
|---|---|---|
| 目标拍速 | 1.0 / 1.5 / 2.0 / 2.5 / 3.0 m/s | `mpc.racket_speed` 与 `mpc.target_speed` 同值 |
| 法向代价 | 0 / 5e3 / 5e4 / 5e5 | `mpc.normal_weight` |
| 控制代价 | B × 0.5 / 1 / 2 / 4 | `cost.R` |
| 控制变化代价 | B × 1 / 2 / 4 / 8 | `cost.Q_du`，阶段乘数保持 B |
| 随挥开关 | 关闭 / 开启 | `mpc.no_follow_through` |
| 随挥比例增益 | 100 / 200 / 300 | `mpc.follow_kp`（仅开启时有效） |
| 随挥阻尼增益 | 20 / 40 / 60 | `mpc.follow_kd`（仅开启时有效） |
| 终端目标前移 | 0.04 / 0.08 / 0.12 m | `mpc.follow_through_length`（仅开启时有效） |

torque 开启随挥的候选额外固定：`mpc.follow_through_steps=80`（0.4s）、`mpc.follow_through_v_terminal=0.0`、`mpc.follow_trigger=planned`。关闭时 steps/length/v_terminal 全归零。基线第 0 组仍是原 T7 关闭随挥。80 步是设计固定选择，不是实验最优值。

**position（8 维）**：

| 维度 | 取值 | 映射 |
|---|---|---|
| 目标拍速 | 0.75 / 1.0 / 1.25 / 1.5 / 1.8 m/s | `mpc.racket_speed` 与 `mpc.target_speed` 同值 |
| 法向代价 | 0 / 5e3 / 5e4 / 5e5 | `mpc.normal_weight` |
| 控制代价 | B × 0.5 / 1 / 2 / 4 | `cost.R` |
| 控制变化代价 | B × 1 / 2 / 4 / 8 | `cost.Q_du`，阶段乘数保持 B |
| 肩肘 kp 比例 | 0.75 / 1 / 1.25 | `actuator.kp[0:4] = B.kp[0:4] * 比例` |
| 肩肘阻尼比 | 0.75 / 1 / 1.5 | `kd[0:4] = B.kd[0:4] * sqrt(kp比例) * 阻尼比` |
| 腕 kp 比例 | 0.5 / 0.75 / 1 / 1.25 | `actuator.kp[4:7] = B.kp[4:7] * 比例` |
| 腕阻尼比 | 1 / 1.5 / 2 | `actuator.kd[4:7] = B.kd[4:7] * 阻尼比` |

position 的随挥保持原 T7 配置（不搜索）。两模式都不做全笛卡尔积。

**预检**：若基线某代价为 0，乘法无法形成不同候选，T0 预检必须提示并修订设计版本，禁止静默补值。接口必须证明候选覆盖真正进入执行与规划环境（尤其 position kp/kd、torque 开启随挥实际触发非零步数）。

### 4.3 固定项

- `mpc.total_horizon=270`、`mpc.fixed_horizon=260`，不搜索。
- 冻结物理：r1d_right / r1d_v12_runtime_right / r1d_v12 / blade100_v9_reference，target `[-11.75,-0.9,1.25]`，workspace_radius 0.80，serve-box 7 m/s / 8 m / bounce 0.75，estimated damping/armature。
- 基线无噪声（`perception.obs_freq=0`）；名义噪声保持基线。
- 关闭 viewer/绘图/async replanner；`first_plan_flight=False`。
- 安全阈值不变；评价期全程不用终段豁免。

### 4.4 选参与晋级

排序（先硬否决，再排序）：

1. `safe_complete_success` 率降序；
2. 禁止接触率升序；
3. 触后 safety stop 率升序；
4. `candidate_id` 字典序。

- 三种率的分母都是该候选**全部计划案例数**；另报“已发生合格接触案例中的触后停止率”作条件诊断，不能替换排名分母。
- 硬否决：出现禁止接触或数值发散的候选不推广。
- 安全过滤正常拒绝算失败样本，不删行。
- P1 不把多重比较 p 值当结论；`control_effort_integral` 不参与同分决胜。

晋级门槛：

- **P2**：候选完整安全成功率点估计 > 基线，否则该模式停止。
- **P3**：候选在每个压力条件完整安全成功率不能低于同条件基线超过 0.10，且不得出现禁止接触/发散（0.10 是探索阶段预注册门槛，不是统计非劣性证明）；失败则保留基线，不改选第二名。
- **P4**：每模式只比较 1 候选 vs 基线，用相同案例成对差值；输出成功率及 Wilson 区间、成对 bootstrap 差值区间、精确 McNemar 检验；两模式构成两个确认比较，Holm 校正并同时给未校正/校正值。只有方向正确、校正后支持提升且安全硬条件满足，才称“本测试分布上优于基线”；证据不足如实报告。

### 4.5 物理失配（P3 的 10 个条件）

1. 标称；
2. 执行侧 damping ×0.5；
3. 执行侧 damping ×1.5；
4. 执行侧 armature ×0.5；
5. 执行侧 armature ×2；
6. 球拍质量 ×0.9；
7. 球拍质量 ×1.1；
8. 执行侧 restitution=0.65；
9. 执行侧 restitution=0.85；
10. 组合最难：damping ×0.5、armature ×2、质量 ×1.1、restitution=0.85。

- 质量缩放按比例缩放 `body_mass` 与 `body_inertia`，保持几何/质心。
- **仅执行模型改变，规划模型保留标称估计**；保存 execution/planning 两套实际数组和 SHA256。
- 恢复保持的 PD 增益仍是该候选冻结 runtime 增益，不随失配条件改。

### 4.6 来球集与随机数

- 名义分布：当前 serve-box、7 m/s、距离 8 m、弹跳系数 0.75。
- 每个 case 提前保存实际 `p0/v0`、生成参数、噪声流身份；不只记录整数 seed。
- 不同候选/两模式消费同一 case；候选增益不得参与来球生成。
- case seed 分区：P0 10000–10049；P1 11000–11039；P2 20000–20199；P3 30000–30049；P4 40000–40499。0–9、42、paper smoke 的 100/101 只作历史回归。
- 每个 case 噪声按 `(case_id, 传感器通道, 物理采样步)` 确定，不按候选实际调用 RNG 次数推进。当前基线无噪声，T0 记录 `noise_protocol=none`；若未来启用噪声，必须按此键实现，不能沿用顺序 RNG。

### 4.7 身份与目录

不可变任务表；身份定义：

- `candidate_id` = 模式 + 展开后控制配置摘要。
- `case_id` = 初始球状态 + 噪声协议/seed + 生成器版本摘要。
- `task_id` = SHA256(schema + 代码内容身份 + robot/racket/实际物理模型哈希 + mode + candidate_id + case_id + 压力条件 + 评价协议哈希)。
- `campaign_id` = 冻结设计 + 代码身份 + 初始候选列表 + 各阶段输入生成规则与 seed 范围摘要/可读前缀（不能仅用日期）；后续阶段由晋级记录和实际 case 内容生成独立 `phase_manifest_hash`，不为提前得到 `campaign_id` 读取 P4 输入。
- `attempt_id` = 第几次实际启动；重启不改 `task_id`、不覆盖旧 attempt。
- 输出路径/worker 数/机器名/启动时间不入 `task_id`，单独记 execution metadata。
- 代码身份优先干净提交；允许未提交时必须保存 tracked diff 与新增文件内容清单/hash。

目录结构：

```text
experiment_data/r1d_v12_tuning/<campaign_id>/
├── config.yaml
├── catalog.json
├── manifest.json
├── candidates/
├── cases/
├── tasks/<phase>.jsonl
├── raw/<task_id>/attempt-0001/
│   ├── completion.json
│   ├── evaluation.json
│   ├── physics_snapshot.json
│   ├── trajectory.npz
│   ├── stdout.log
│   └── stderr.log
├── journal.jsonl
├── results.csv
├── decisions/
└── reports/
```

`catalog.json` 直接使用 `RunCatalog v1`（`scripts/exp/run_catalog.py`）：`schema_version=1`、`robot_id`、`run_root`、`data_root`、`runs_csv`、`manifest_path`、`source_sets`、`path_base=run_root`；`runs_csv` 指向 `results.csv`，`manifest_path` 指向 run_root 内的 `manifest.json`（由 T2 阶段清单生成）；路径相对 catalog 解析，整棵 campaign 可搬移。最终按模式输出，唯一键完整 `task_id`，配对用同 mode/物理条件/评价协议中的 `case_id` 对比不同 `candidate_id`。

---

## 5. 评价协议 v1（冻结）

### 5.1 时间轴

- `dt=0.005s`；全程 **2.5s / 500 步**，两模式所有候选一致。
- 安全失败立即停，**不推进物理步**；正常规划结束不缩短观察。
- 合格接触后至少 **0.5s / 100 步**观察；接触晚于 **2.0s / 400 步**不能判完整成功。
- 末段连续 **0.1s / 20 步**：`abs(qdot) <= min(0.5 rad/s, 0.1*qdot_max)` 且 TCP ≤ 0.1 m/s。
- 保持现有全部安全阈值；**全程不用终段豁免**；安全过滤器显式设 `k_hit_remaining = max(99, terminal_exempt_steps + 1)`，不影响 MPC 内部 `_k_hit`。
- 每回合墙钟上限默认 900s；P0 吞吐后统一修订并冻结。

### 5.2 接触成功

```text
contact_success =
    physical_contact == true
    and surface_kind == "face"
    and other_geom_name == "racket_face"
    and face_speed_at_hit > 0.3 m/s
    and physical_active == true
```

最小距离只单独记录，不作为成功条件。

### 5.3 完整安全成功

```text
safe_complete_success =
    contact_success
    and post_contact_steps >= 100
    and no_safety_rejection_during_evaluation
    and no_emergency_stop
    and no_forbidden_contact
    and no_numeric_failure
    and settle_window_stable(last 20 steps)
```

`status=ok` 不等于主指标；只有上式为 true 才计数。

### 5.4 恢复保持

评价器必须有显式阶段：**原 MPC/随挥 → 安全恢复保持 → 评价结束**。

- 只有原控制正常结束（`mpc_done`/`max_steps`）才进入恢复保持；safety stop 后不得执行恢复。
- 恢复参考 `q_ref` = 正常结束帧关节位置。
- position 模式：`u_hold = q_ref`。
- torque 模式：`u_hold = kp*(q_ref - q) - kd*qdot + ff`；`kp/kd` 用该候选冻结 runtime 增益；`ff` 复刻 `rm65_env` 的 `mj_rne(model, data, 0, ...)` 前馈口径（位置模式前馈把 bias 写 `qfrc_applied`，torque 模式清零）。
- 每一步先过**同一个** `safety.filter`，再执行物理步；不可安全恢复则记录失败并停。
- **禁止复用旧 `_run_post_hit_hold` 的 20 步未滤波代码**。

### 5.5 同时报告的指标

- 接触前/后 safety stop 数与关节名；
- 触后停止延迟（步/秒）；
- 最小关节限位裕量；
- 最大 qdot / TCP；
- 接触拍速；
- 位置误差；
- 恢复时间；
- `control_effort_integral = sum_k(sum_j(tau[k,j]^2))*dt`（N²·m²·s），`tau` 为实际驱动关节 `qfrc_actuator + qfrc_applied`，不含被动力；只在完成 500 步且记录完整的样本上报告，**不作为排名依据**。

### 5.6 产物

每回合 attempt 目录至少写：

- `completion.json`：`task_id`、`attempt_id`、`status`、`failure_reason`、`metrics`、artifact manifest（路径/角色/SHA256/大小）、退出状态；
- `evaluation.json`：协议版本、逐阶段结果、接触/恢复时序、失败原因；
- `physics_snapshot.json`：execution/planning 两套 damping/armature、球拍质量/惯量、restitution、SHA256；
- `trajectory.npz`：X/U/ball/rackets/时间轴（按现有 v2 产物兼容）；
- `stdout.log`、`stderr.log`。

`completion.json` 必须先写同目录临时文件、完整刷新关闭后原子替换；不能凭 log 存在判 done。

---

## 6. 工程架构

### 6.1 模块划分

| 层 | 文件 | 职责 |
|---|---|---|
| T0 协议/输入 | `scripts/exp/r1d_tuning_schema.py` | `TaskSpec`/`AttemptResult`/`CampaignConfig`、schema、加载/保存、哈希 |
| T0 输入生成 | `scripts/exp/r1d_tuning_cases.py` | 候选、cases、tasks、seed 分区、去重、预检 |
| T0 配置 | `configs/experiments/r1d_v12_tuning.yaml` | campaign 配置、协议、阶段、候选、物理条件、路径 |
| T1 评价 | `src/sim/episode/evaluation.py` | 接触/完整成功判定、恢复保持、指标 |
| T1 单回合 | `scripts/exp/_run_r1d_tuning_episode.py` | 应用物理覆盖、注入球、跑 `run_v12_episode`、写 attempt |
| T2 调度 | `scripts/exp/run_r1d_tuning.py`、`episode_process.py` | 有界 worker、单写入者、超时、进程组、锁、resume；复用 `batch_runner` 身份原语 |
| T3 提取 | `scripts/extract/extract_r1d_tuning_results.py` | 读 `RunCatalog v1` catalog/journal/completion、生成 results.csv、统计/阶段选择 |
| T4 接线 | CLI、`scripts/README.md`、`src/README.md`、`AGENTS.md` | 端到端验收 + 索引 |

### 6.2 公共接口

```python
def load_campaign(path: Path) -> CampaignConfig: ...
def build_tasks(config: CampaignConfig, phase: str) -> list[TaskSpec]: ...
def load_task(path: Path, task_id: str) -> TaskSpec: ...
def run_episode_task(task: TaskSpec, attempt_dir: Path) -> AttemptResult: ...
def run_campaign(config: CampaignConfig, *, workers: int, resume: bool) -> int: ...
def summarize_campaign(catalog_path: Path) -> dict[str, Any]: ...
```

T0 定义不可变 `TaskSpec`（第 4.7 节全部身份及 config/case/physics/evaluation 输入路径）、`AttemptResult`（`task_id`、`attempt_id`、`status`、`failure_reason`、各指标、artifact manifest）、`CampaignConfig`。接口变更由协调者一次性更新。

### 6.3 T1 接入点（F0 后新包）

稳定入口仍是 `src/sim/v12_episode.py` 的 `run_v12_episode` facade；它委托 `src/sim/episode/execution.py::run_v12_episode_impl`。T1 在 facade 和 impl 上新增**可选**参数，默认 `None` 时完全保持 legacy：

```python
ball_initial_state: tuple[np.ndarray, np.ndarray] | None = None
evaluation_protocol: EvaluationProtocol | None = None
physics_override: PhysicsOverride | None = None
```

默认 `None` 时必须完全保持 legacy 行为：

- `ball_initial_state=None`：仍按 `default_rng(seed)` 走 serve_box；
- `evaluation_protocol=None`：不进入 500 步评价、不跑恢复保持、保留旧触后 20 步行为；
- `physics_override=None`：不改变现有物理数组。

评价模式：

1. 在第一次 `bundle.reset()` 前注入 p0/v0，跳过 serve 抽样，但继续用 p0/v0 走击打点/IK/Tube 计算；
2. 第二次 reset 后 `execution.set_ball_state(p0_real, v0_real)`；
3. 构造 `PredictiveSafetyFilter` 后显式设 `k_hit_remaining = max(99, terminal_exempt_steps + 1)`；
4. 正常结束后不调用 `src/sim/episode/post_hit.py` 的旧 20 步，而由 `src/sim/episode/evaluation.py::run_recovery_hold(...)` 执行到 500 步；
5. 汇总 `evaluation`、`physics_snapshot`，写 attempt 产物。

实现位置按新包阶段函数接入：球初态在 `src/sim/episode/preparation.py` 的 serve_box 分支之前替换；评价分支在 `src/sim/episode/execution.py` 的 `run_post_hit` 之前分叉；结果字段在 `src/sim/episode/types.py::V12EpisodeResult` 末尾追加默认值；产物写到 `src/sim/artifacts/` 的 attempt 目录。

### 6.4 物理覆盖

- P3 只改 `execution.model`：
  - damping/armature 写 `model.dof_damping[dof]`/`model.dof_armature[dof]`；
  - 球拍质量/惯量按比例缩放 `model.body_mass[bid]`/`model.body_inertia[bid]`，body 名 `r1d_racket`；
  - restitution 通过 `ProfileSimEnv` 实例属性 `bounce_restitution` 生效，默认仍 `BOUNCE_RESTITUTION=0.75`。
- planning 模型保持标称；`planning_env_factory` 每次新建模型时不得读覆盖值。
- 保存 execution/planning 两套数组与 SHA256；回放消费保存值，不重新取常量。

### 6.5 调度器、进程与续跑

- 主进程有界 `ThreadPoolExecutor` 管理 `Popen`，线程只等待不仿真；`workers=W` 为最多 W 个仿真子进程。
- 子进程导入数值库前固定 `OMP_NUM_THREADS=1`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`NUMEXPR_NUM_THREADS=1`、`PYTHONUTF8=1`；记录 Python/MuJoCo/NumPy/BLAS、CPU、物理核、内存、线程环境。
- POSIX：独立进程组 + 心跳/控制管道；停止只针对本次拥有的进程组，不全局 `pkill python`。
- Windows：本运行器拥有的 Job Object（`KILL_ON_JOB_CLOSE`），子进程先加入容器再仿真，禁止 breakaway。
- 超时由调度器从实际启动计时，不能只给 `future.result` 设 timeout。
- 同一 campaign root 只允许一个协调器持锁（PID/身份/心跳）；崩溃恢复先确认旧进程结束再释放死锁。
- worker 只写自己的 attempt 目录；主进程验证身份/schema/摘要/完整性后才写 `journal.jsonl`、生成 `results.csv`；不能多 worker 追加同一 CSV。
- 状态机：
  - 正常完成 = 终态，跳过；
  - safety stop/数值失败/子进程 error/timeout = 终态，主指标 0，保留日志；
  - 用户取消/协调器崩溃且无有效 completion = `interrupted`，下次新 attempt，不伪装 miss/成功；
  - completion 已落盘但汇总未写 = 验证后补记；
  - 已有终态但摘要损坏/冲突 = 隔离报错，不自动选成功。
- 科学失败不自动重试；显式诊断重试新 attempt，主分析用首次终态；基础设施系统性错误须统一失效规则、保留原数据、另建 campaign。
- 阶段闭合后分母为计划任务数；error/timeout 不删行。

### 6.6 吞吐与 W 选择

- P0：50 案例/模式分五组 10 案例，测 W=1/2/4/8/16；超过物理核或内存预算的档位不启动；每档用同一小型固定样本重复吞吐对照（诊断，不计入 9,940）。
- 要求 W=1 与 W>1 的有效配置/输入/物理判定一致；同机确定性下 X/U 一致，否则先定位。
- 上限：`W <= 物理核数`；`W * 单回合峰值RSS + 协调器占用 <= 0.7 * 启动时可用内存`。
- 选择无新增异常且吞吐接近最大值（差 ≤5%）的**最小 W**。
- 记录吞吐、完成/error/timeout、每回合 wall p50/p95/p99、启动耗时、峰值内存、CPU 利用率；剩余小时 = 剩余回合 / 已验证回合每小时。
- P0 不达标仍保存诊断，不改科学指标。

---

## 7. 施工任务 T0–T4

### T0：协议与输入（约 1.5 施工日）

> 状态：**已完成**（`57a880f`；`tests/test_r1d_tuning_schema.py` 19 passed）。

**文件**

- `scripts/exp/r1d_tuning_schema.py`
- `scripts/exp/r1d_tuning_cases.py`
- `configs/experiments/r1d_v12_tuning.yaml`
- `tests/test_r1d_tuning_schema.py`

**工作**

1. 冻结 `TaskSpec`/`AttemptResult`/`CampaignConfig` dataclass 和 JSON schema（含 schema_version）。
2. 实现候选生成：每模式 48 组、`default_rng(20261120)`、torque 先/position 后、按有效配置去重、展开绝对值、保存候选列表和摘要。
3. 实现 case 生成：按 seed 分区生成 p0/v0、保存生成参数和噪声身份；当前 `noise_protocol=none`。
4. 实现 task 生成：阶段、模式、candidate/case、物理条件、评价协议哈希、`task_id`；TaskSpec 保存完整 argv（`--robot-config`/`--runtime-config`/`--racket-config`/`--task-overrides`）与解析后的有效配置，禁止依赖 CLI 默认值。
5. 实现预检：基线代价为 0 时乘法无法形成候选必须报错；候选覆盖键必须在 `_OVERRIDE_VALIDATORS` 白名单内；position kp/kd、torque follow 字段必须可表达；发球几何按 R1D 分支解析：半尺寸 `[0.1,4.0,0.15]`、中心 `target_center + (serve_distance,0,0)`，不得直接使用 `serve_config` 的 RM65 语义 `[4.0,0.1,0.15]`/`[0,-8,1.2]`。
6. 写测试：round-trip、哈希稳定性、task_id 对模型/参数/协议变化敏感、候选去重、case 确定性、48 组数量。
7. 冻结 catalog 与 CSV 契约：`catalog.json` 对齐 `RunCatalog v1`；`results.csv` 基于 `batch_runner.CSV_FIELDS` 追加 `task_id`/`attempt_id`/`candidate_id`/`case_id`/`phase`/`safe_complete_success` 等调参列。

**验收**

- `pytest tests/test_r1d_tuning_schema.py -q` 通过；
- 同一输入重复生成 → 字节级候选/case/task 清单一致；
- 修改候选/协议/物理任一字段 → 相关 `task_id` 必变；
- 不依赖 MuJoCo 仿真即可运行。

### T1：单回合与恢复（约 3 施工日，F0 已完成）

> 状态：**已完成**（`4283f73`；`tests/test_r1d_tuning_evaluation.py` 12 passed；真实 torque/position 各 1 回合通过）。

**文件**

- `src/sim/episode/evaluation.py`
- 修改 `src/sim/episode/preparation.py`、`execution.py`、`post_hit.py`、`types.py`、`results.py`
- 修改 `src/sim/v12_episode.py` facade、`src/sim/v12_robot_adapter.py`、`src/sim/profile_sim_env.py`、`src/ilqt/components/sim_component.py`
- `scripts/exp/_run_r1d_tuning_episode.py`
- `tests/test_r1d_tuning_evaluation.py`

**工作**

1. `EvaluationProtocol`：500 步、触后 100、deadline 400、settle 20、qdot/TCP 阈值、`k_hit_remaining=99`、timeout 900s。
2. `contact_success`、`safe_complete_success` 判定；逐阶段记录原控制/恢复/结束。
3. `run_recovery_hold`：正常结束后逐步过滤 + 物理推进；position/torque 两模式；不可恢复即失败。
4. `run_v12_episode` 可选参数：`ball_initial_state`、`evaluation_protocol`、`physics_override`；默认 None 保持 legacy。
5. 物理覆盖：execution-only damping/armature/racket mass/restitution；保存双环境快照。
6. `SimComponent` 追加 `tau_history`、`tcp_speed_history`；`V12RobotBundle` 暴露 `hold_kp/hold_kd`；`ProfileSimEnv` 实例 restitution。
7. attempt 产物：`completion.json` 原子写、`evaluation.json`、`physics_snapshot.json`、`trajectory.npz`、日志。
8. 测试：安全 stop 后物理步数 =0；恢复段每步过 filter；legacy 默认不变；球注入等于 case；position kp/kd 同时进入 execution/planning；torque follow 开启分支实际执行非零步数；物理覆盖不污染 planning。

**验收**

- 新测试通过；
- 保护测试全绿（见 §8.4）；
- legacy seed42 T7 两模式结果与冻结期望一致（数值容差按平台表）；
- 评价模式 500 步可完整落盘，`completion.json` 字段齐全。

### T2：多 worker 调度（约 2 施工日）

> 状态：**已完成**（`03c6b86`；10 passed；真实 `run_campaign` 1 torque + 1 position 通过）。

**文件**

- `scripts/exp/run_r1d_tuning.py`
- `scripts/exp/episode_process.py`
- `tests/test_r1d_tuning_scheduler.py`

**工作**

1. 有界 ThreadPoolExecutor + Popen；线程只等待，不仿真。
2. 单写入者 journal/CSV；completion 验证；attempt 目录隔离。
3. 超时从实际启动计时；POSIX 进程组、Windows Job Object；停止只杀本次拥有进程；初始 900s，P0 后统一修订。
4. campaign root 单协调器锁（PID/身份/心跳）；崩溃恢复。
5. `--dry-run`：只生成/验证本阶段清单，不仿真；P4 dry-run 还须检查锁参记录。
6. `--resume`：跳过有效终态；interrupted 新 attempt；损坏摘要隔离报错；复用 `batch_runner` 的 CSV 身份校验思想，换输出根/worker 数仍命中同一 `task_id`。
7. 复用 `run_r1d_paper_smoke.py` 的 `_validate_completed_artifacts` 模式：续跑跳过前校验 `v12_episode.json` + NPZ 键 + 身份；路径相对 `run_root` 落盘。
8. 测试：workers=1/4 结果等价；并发不超 W；一次 timeout 不挂整批；取消/崩溃无子进程残留；completion 已写但 CSV 未写可恢复；换输出根/worker 数 task_id 不变；W>1 无新增崩溃（P0 实测）。

**验收**

- 调度器测试通过；
- mock `run_episode_task` 可端到端跑完 100 个假任务；
- 进程表在取消后无本 campaign 子进程。

### T3：提取与统计（约 1.5 施工日）

> 状态：**已完成**（`8c85c8a` + `e4696b1`；15 passed；真实 campaign 提取验证通过）。

**文件**

- `scripts/extract/extract_r1d_tuning_results.py`
- `tests/test_r1d_tuning_results.py`

**工作**

1. 用 `scripts/exp/run_catalog.py` 的 `load_catalog`/`resolve_run_path` 读 `RunCatalog v1`，再读 `journal.jsonl`/`completion.json`，生成 `results.csv`（一行一个 task/attempt）。
2. 分模式、分阶段、失败分母、未完成计划任务计数；error/timeout 不删行。
3. 阶段选择：P1 排序取 4；P2 点估计 > 基线；P3 每条件非劣 0.10；P4 配对。
4. 统计：Wilson、成对 bootstrap、精确 McNemar、Holm；同时输出未校正/校正值。
5. 全 miss：`null + unavailable_reason=all_miss`，不用 `[0,0]`。
6. 测试：合成数据覆盖成功/失败/超时/损坏；配对正确；分母正确；Holm 正确；全 miss 退化。

**验收**

- 提取脚本对 P0 合成数据生成完整 CSV 和 summary；
- P4 统计结果与独立参考实现一致（可用 scipy 对照）；
- 不把 `status=ok` 当完整成功。

### T4：接线、文档与端到端验收（约 0.5 施工日）

> 状态：**已完成**（文档/索引已更新；真实 2-task 端到端通过；P0 gate 已完成）。

**工作**

1. CLI：`python scripts/exp/run_r1d_tuning.py --config ... --phase P0 --workers 4 --dry-run`；`--resume`；提取 CLI。
2. `scripts/README.md`、`src/README.md`、`AGENTS.md` 索引。
3. 一次端到端：T0 生成 P0 清单 → T2 dry-run → T1 单回合 → T3 提取 → 汇总。
4. P0 gate 通过后才允许 P1。

**验收**

- 文档索引无死链；
- 端到端命令可复制执行；
- P0 dry-run 清单数量 = 100（50 case ×2 模式）；
- 所有新文件有中文 docstring/注释。

### 依赖图

```text
13b95bf ──► T0/T2/T3（已迁移，44 passed）
                └──► T1（4283f73）──► T2 真实接线（1+1）──► T3 真实提取（e4696b1）──► T4（文档）──► P0 gate ──► P1...
```

---

## 8. 验收与测试

### 8.1 单元/集成测试

- T0：schema round-trip、哈希、候选去重、case 确定性、task_id 敏感性。
- T1：接触判定、完整成功判定、恢复保持、安全 stop 不推进、球注入、物理快照、legacy 默认。
- T2：并发上限、超时、取消、崩溃、锁、resume、单写入者。
- T3：失败分母、配对、Wilson/bootstrap/McNemar/Holm、all-miss。

### 8.2 最小验证集（设计 §10）

- workers=1/4 结果等价；
- 并发不超 W；
- 一次超时不会挂住整批；
- 取消/崩溃不留子进程；
- completion 已写但 CSV 未写能恢复；
- 更换输出根/worker 数仍命中相同 task_id；
- 模型/参数/评价协议变化必改 task_id；
- 损坏快照/重复任务明确失败；
- 两模式不混合；
- all-miss 推断字段 null + 原因；
- 短时域接触不能判完整成功；
- 安全拒绝后物理步数 = 0；
- 触后和恢复段无终段豁免；
- 候选 kp/kd 与实际模型一致；
- torque 随挥开启分支实际执行非零步数。

### 8.3 P0 gate（已完成）

- **运行**：2026-11-21 15:51:59–15:57:37 CST；代码身份 `e98c4c7`；campaign `r1d-t7-0f7f27ce3dd4`；数据目录 `experiment_data/r1d_v12_tuning/r1d-t7-0f7f27ce3dd4/`；100 个任务（50 case × 2 模式）。
- **终态**：100/100 完成，`failed=72`、`ok=28`，0 error / 0 timeout / 0 interrupted；completion 全部通过校验；无残留子进程；无 forbidden / numerical failure / EMERGENCY。
- **W 选择**（10-task 固定样本，同一批任务）：W=1 255.93s、W=2 136.76s、W=4 71.88s、W=8 39.01s、W=16 44.20s；峰值 RSS 分别 605 / 1168 / 2266 / 4692 / 5876 MB。20-task 复核：W=8 71.10s、W=16 66.59s（W=16 快 6.3%，峰值 RSS 9431 MB vs 4657 MB）。选择 **W=8**：吞吐膝点、内存约为 W=16 的一半；6.3% 偏离 5% 指南已记录在案。
- **正式 P0**：W=8，wall 338.44s；单回合 wall p50=30.89s、p95=36.15s、p99=36.98s（mean 26.00s，min 17.0s，max 37.5s）；有效吞吐约 17.7 任务/分钟。
- **结果**：

| 模式 | 计划 | 合格接触 | 完整安全成功 | 成功率 | 触后安全停 | 无合格接触 | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| torque | 50 | 50 | 0 | 0.0% | 50 | 0 | 全部接触后 joint5 安全停；Wilson 上限 7.1% |
| position | 50 | 27 | 27 | 54.0% | 0 | 22 | 22 个无物理接触、1 个拍速过低；Wilson 95% 40.4–67.0% |

- **口径说明**：本批 P0 数据生成于 `e98c4c7`，早于 `3d327de` 的“无接触回合不计触后安全停”修复；T3 提取已按 `contact_success` 过滤，修正后的 position 触后安全停为 0，成功率不受影响。后续 P1 必须使用修复后的代码身份重新物化。
- **gate 结论**：P0 通过（完整评价可跑、终态齐全、W=8 稳定、无基础设施失败）。P1 尚未启动。

### 8.4 T1 回归测试清单

`tests/test_r1d_v12_acceptance.py`、`tests/test_v12_episode_termination.py`、`tests/test_v12_episode_identity_fixes.py`、`tests/test_v12_shared_pipeline.py`、`tests/test_sim_components.py`、`tests/test_safety_contract.py`、`tests/test_episode_runner.py`、`tests/test_r1d_sim_pipeline.py`、`tests/test_multi_robot_safety.py`、`tests/test_profile_sim_bounce.py`、`tests/test_r1d_v12_damping.py`。

---

## 9. 预算、吞吐与时间

### 9.1 预算

| 阶段 | 计算 | 回合 |
|---|---|---:|
| P0 | 1 基线 × 50 case × 2 模式 | 100 |
| P1 | 48 配置 × 40 case × 2 模式 | 3,840 |
| P2 | 5 配置 × 200 case × 2 模式 | 2,000 |
| P3 | 2 配置 × 10 条件 × 50 case × 2 模式 | 2,000 |
| P4 | 2 配置 × 500 case × 2 模式 | 2,000 |
| **合计** | | **9,940** |

### 9.2 墙钟估算

- P0 实测（W=8，100 回合）：wall 338.44s；单回合 wall p50=30.89s、p95=36.15s、p99=36.98s；有效吞吐约 17.7 任务/分钟（0.295 任务/s）。
- 按该吞吐外推剩余 9,840 回合：约 9.3h 纯仿真；加 20% 启动/恢复/分析开销约 11h。P1–P4 不再按旧的 20–25h 估。
- 统一超时仍冻结为 **900s**：p99 仅 37s，900s 足以覆盖调度抖动；不在 P1 中途改。
- `run_r1d_paper_smoke.py` 历史上强制 `workers=1`（多进程 MuJoCo 段错误）；P0 的 W=8/16 实测 100+20 任务无新增崩溃，采用 W=8。
- 磁盘：单回合约 0.2–0.3MB，总计约 2–3GB；`/data` 656GB 可用，不是约束。
- 资源：24 物理核、62GB 内存；W=8 峰值 RSS 约 4.7GB，W=16 约 9.4GB；选 W=8 留出内存余量。

### 9.3 总工期（推荐顺序）

| 阶段 | 估算 |
|---|---:|
| 已完成：重构 F0 + T0/T2/T3 迁移 + T1 + T2 真实接线 + T4 + P0 | — |
| P1–P4 仿真（9,840 回合，W=8 实测吞吐外推） | 约 9–11h |
| 分析与报告 | 2–3 天 |
| **合计（从当前接续点起）** | **约 4 天** |

---

## 10. 风险登记

| 风险 | 触发 | 影响 | 对策 |
|---|---|---|---|
| 迁移冲突 | T0/T2/T3 基于 `399e568`，F0 已重构包路径 | 文档/路径冲突 | 已在 `13b95bf` 上 cherry-pick 并 44 passed；T1 冲突单独处理 |
| 物理覆盖泄漏到 planning | 覆盖函数作用域错误 | 科学结论失真 | execution-only；保存双环境快照/哈希；测试断言 planning 不变 |
| position kp/kd 未进规划 | 只改 execution 执行器 | 候选无效 | `configure_actuator_mode` 同时作用于 execution/planning；测试检查两者一致 |
| torque 随挥未触发 | 配置字段未生效 | 候选等价 | 断言 follow 步数 >0；检查 `follow_trigger` |
| 球初态被重新抽样 | 未注入 p0/v0 | case 不可比 | 预计算 case；注入后断言实际初始状态；禁止候选 RNG 参与发球 |
| 恢复保持未过滤 | 复用旧 20 步代码 | 安全指标虚高 | 逐步 `safety.filter`；测试安全 stop 后物理步数=0 |
| 超时/取消留进程 | 只 kill 父进程 | 资源泄漏/数据污染 | POSIX 进程组；Windows Job Object；取消测试 |
| 超时口径不一致 | batch_runner 60s / run_validation 1800s / smoke 900s | 误杀或挂死 | T0/T2 统一 900s；P0 实测 p99 后冻结 |
| 多 worker MuJoCo 崩溃 | W>1 出现新 segfault | 并发退回 W=1、吞吐下降 | P0 实测 W=1/2/4/8/16；新增崩溃先定位，不掩盖 |
| completion 损坏 | 半写/摘要不符 | 误判成功 | 临时文件 + 原子替换；主进程验证 schema/摘要；隔离报错 |
| CPU 竞争 | campaign 与测试/其他任务并行 | P0 W/超时不可信 | campaign 等 T1–T4 + P0；P0 独占测量窗口 |
| 统计过度声明 | 多重比较/可选停止 | 假阳性 | P4 预注册、Holm、报告区间；P1 不做结论 |
| 基线全 miss | torque 触后必停 | 无法估计成功率 | 报告 0 成功 + 二项区间；退化推断 null + all_miss |
| 只提高接触率 | 恢复控制不足 | 主指标不升 | 结论写“接触优化有效、恢复控制仍不足”，另开控制策略设计 |

---

## 11. 启动检查清单

- [x] D4=B 已确认（2026-11-20）；F0 已完成并合入 `13b95bf`。
- [x] T0/T2/T3 已迁移到 `sim-exp/tuning-integration`（`8ac37a0`/`4a7f484`/`83bae9d`/`efdca25`），44 项测试通过。
- [x] T1 评价/恢复已接入（`4283f73`/`43982a1`），T2 真实 1+1 接线、T3 真实提取、T4 文档完成；59 项调参测试通过。
- [x] P0 gate 已完成：100/100 终态，W=8，wall 338.44s；commit `e98c4c7`，campaign `r1d-t7-0f7f27ce3dd4`。
- [x] T1 代码完成并提交；T1 回归清单（termination/shared pipeline/acceptance）40 passed, 2 skipped。
- [x] 代码身份：P0 使用干净提交 `e98c4c7`；P1 启动前需在最终修复提交上重新冻结代码身份并重算 `campaign_id`。
- [x] 设计版本、评价协议哈希、候选列表哈希、case 生成器版本已冻结并写入 `config.yaml`。
- [x] T0–T4 测试全绿；T1 回归清单全绿（40 passed, 2 skipped）。
- [x] P0 dry-run 清单 = 100 回合；JSON schema 校验通过。
- [x] 磁盘 ≥100GB 可用；内存/CPU 满足 W 预算；无其他 campaign 持锁。
- [x] 关闭 viewer/绘图/async replanner；确认 `first_plan_flight=False`。
- [x] 记录 Python/MuJoCo/NumPy/BLAS 版本、CPU、物理核、内存、线程环境。
- [x] 用户确认启动 P0；P0 已通过。
- [ ] P1 启动需用户确认；阶段间不自动连跑。
- [x] 确认不修改 `experiment_data/exp*`、T7 冻结配置、paper。

---

## 12. 变更控制

- 任何对设计/协议/候选/物理条件/评价器的修改 → 升设计版本 + 重算协议哈希/候选哈希 → 新 `campaign_id`；不能在 campaign 中途改。
- P4 锁定后不再调参；看结果后不得换候选、不得改阈值。
- 阶段决策文件记录候选、排序、晋级/停止原因和决策时间；不凭记忆补记。
- 最终报告必须含：全部任务/尝试清单、有效配置、双环境物理快照、原始接触与恢复时序、失败原因、分模式表、成对比较、吞吐、总算力。

---

## 13. 附：本轮已确认/待确认

**已确认**

- D1：只出方案，暂不实现。
- D2：候选空间按设计冻结 48 组/模式。
- D3：评价协议按设计 v1 冻结。

**已确认（2026-11-20 追加）**

- D4：B 方案（前半段 T0/T2/T3 已完成并迁移到 F0 交付 `13b95bf`；后半段 T1/T4 直接接续）。
- D5：T0–T4 全量 + P0 gate（按 B 方案分两段）。

**待确认**

- 启动日期与执行人（主 Agent / 子 Agent 分工）。
