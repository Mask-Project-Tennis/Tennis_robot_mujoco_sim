# 目标/代价/求解器合同整改验证（objective-refactor-v1）

- 日期：2026-12-01（本地，Asia/Shanghai）
- 范围：T0–T9 单批计划的实现验收（B1 T0–T3、B2 T4–T7、B3 T8–T9）、R1 集中审查 28 项返修、R2 集中审查 8 项返修与本批 C++ 前向疑点查证
- 性质：离线 MuJoCo 仿真验证；不涉及硬件、DDS 外发或真机验收。本报告是单一“当前结论”版本，历史提交结果均显式标注提交身份；最终受测身份见 §1.1，最终全量/静态结果见 §2.6，稳定证据路径与完整 SHA256 见 §2.6/§7/§9 与证据索引。独立审查裁决以任务记录为准，本报告不代表用户验收通过。
- 证据索引：[docs/experiments/evidence/objective-refactor-v1/README.md](../evidence/objective-refactor-v1/README.md)（逐案例/证据行的 seed、代码身份、完整 SHA256、稳定位置与可用性）

## 0. 结论摘要（单一当前结论）

1. **A 类（数学/接口/配置/产物/硬安全）：实施返修回执与专项结果见附录 A/B、§2，最终全量/静态结果见 §2.6。** R1 集中审查 28 项与 R2 集中审查 8 项的修复已完成并留有专项测试/回执；独立审查裁决以任务记录为准，不由修复回执自动推出。A 类探针通过**不能**写成 B 类效果/完成度未退化。
2. **B 类（冻结数值/命中/完成度）：四案例物理命中/接触事实如下（历史身份 `be0437b` + R2 原始产物重建/同输入测量，§3.2）：**
   - RM65 torque：真实拍面接触，`physical_hit_type=active`，拍速 1.0014114508094116 m/s；
   - RM65 position：真实拍面接触，但 `physical_hit_type=passive`，拍速 0.2377755314361898 m/s（完成度退化风险）；
   - R1D torque：真实拍面接触（拍速 1.7645914393829167 m/s），命中后 `safety_filter_stop`（风险）；
   - R1D position：真实拍面接触（拍速 1.121734222241986 m/s），正常结束。
3. **硬安全（TCP 限/禁止接触/采样完整性）独立核验通过。** R2 在既有产物上逐帧重建：R1D torque max TCP 1.7926812198273347 ≤ 1.8 m/s、执行 267 物理步、禁止接触采样完整且观测 0 帧、safety_stop/emergency 各 1；R1D position max TCP 1.3711543026334945 ≤ 1.8 m/s、0 坏帧、stop 0；左右 stage3 各三次逐位一致（§2.5、§3.3、§3.4）。该结论只覆盖硬安全，不覆盖效果/完成度。
4. **全量 pytest 与 B 类失败：** 最终受测结果 `6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1`；历史身份 `be0437b` 与 R2 被审 `77a1e60` 均为 **6 failed**，全部是 B 类旧冻结差异（§3.1），本任务不调参、不改冻结命中/安全断言、不 skip/xfail，也不以“重新冻结期望/调整冻结口径”作为解决动作；B 类差异只作风险报告。
5. **C++ 前向疑点：** 确认是 Python 包装层非连续切片传参缺陷（`6875752` 引入、任务基点既有），修复 `07c1b84` 并加回归测试；残余 `core_ext.cpp` 绑定层未加 `c_style|forcecast`（§4）。
6. **范围限制：** 仅离线 MuJoCo 同平台/单次观测；未做 Windows、真机、实时性与 DDS 验证（§6）。原始日志/NPZ 不入库，稳定证据映射与可用性见 §7 与独立证据索引。

## 1. 被测身份与环境

### 1.1 最终受测身份与验证结果

| 项 | 值 |
|---|---|
| 最终受测代码提交（R3） | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a`（tree `ca35069ff989488128b35b79b64911efc81747aa`；父 `a843416f408d238d2d1fc68ac9ccba48465e8ca7`） |
| 最终全量 pytest | `6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1` |
| 最终 ruff（相对 `8f94562` 基线） | `8f94562 base 1969 → head 1920（按 (relative_file,code,message) 多重集 new-only=0，removed=49）` |
| 最终 mypy（相对 `8f94562` 基线） | `8f94562 base 224 → head 195（按 (relative_file,message) 多重集 new-only=0，removed=29；旧回执 removed=8 为去重类型数，已被精确比较纠正）` |
| 任务/分支 | `objective-refactor-v1` / `fix/objective-refactor-v1` |
| 实施 worktree | `/home/fxy/.codex/worktrees/objective-refactor-v1/Tennis_robot_mujoco_sim` |
| 任务基点 implementation_base | `8f9456218b804319424325c1fbce06c5af4edd7d`（tree `7153316ca91f097811434540a171277b6f3827eb`） |
| 旧算法对照基点 | `85914aa6b9d4cf0b5e5c8668d42bdaced1f10a3f`（tree `9ef8daeed89cc92bf82b821a56b769db7414d081`；独立 `git archive` 树自建 `.so`） |
| 评价 oracle（历史树） | `.worktrees/r1d-sim-integrity-history@e8416ef`（tree `fef010f1730d2393fe9beb722fdb199f9b685d34`，只读） |
| R2 历史核验提交（非当前最终受测） | `5153555086a4ef2acb69cb7d6eea102c8d49dc37`（tree `28353dd098bd817d935b8139f60616748f43fd2b`）；前置提交 `e157429`、`a1025b2`、`b1e8d8e`；其全量/静态数值见 §2.6 历史列与证据索引 §6 |
| R3 修复提交（最终受测，含 R3-M1/M2/E1，§3.5） | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a`（tree `ca35069ff989488128b35b79b64911efc81747aa`；父 `a843416f408d238d2d1fc68ac9ccba48465e8ca7`）；其上全量/静态结果见本表；reference episode 在该提交上确定性重跑（§3.5、证据索引 §4） |
| 文档基线提交（本轮 R3 文档修改前 HEAD；**不是运行提交**） | `49877703161d02fa512398d27148df414ef0585f`；本轮 R3 文档提交（docs HEAD）在代码提交后单独创建，其 SHA 记录于 `reports/R3-fix-handover.md` 与证据索引，晚于被测代码，不得与代码提交混用 |
| 提交身份 | author=committer=`Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`，无工具署名 |
| 平台 | Linux x86_64（`platform_tag=linux-x86_64`） |
| Python | `/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python`（3.11.16，numpy 2.4.6，scipy 1.17.1，mujoco 3.9.0） |
| 动态库 | 每棵树各自 `python setup.py build_ext --inplace --force`；MuJoCo `LD_LIBRARY_PATH` 指向环境包目录；未跨树复制/链接 `.so` |
| C++ 扩展 | `src/cpp/iLQR_Core.cpython-311-x86_64-linux-gnu.so`，344328 bytes（R1 后未改 `.cpp`/`.so`） |
| 历史评估变量 | `EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history`（指向 `e8416ef`，已核实） |

说明：上表 `a4a859c`（R3）的全量/静态数值是当前最终受测结论（R3 全量 `6 failed / 6526 passed / 9 skipped / 762.42s / EXIT=1`，ruff/mypy 在同一工作树内容上实跑）；`5153555` 的 R2 全量/静态数值作为已核验历史身份保留在 §2.6 历史列与证据索引 §6，两者不得混用；文档提交晚于被测代码，不冒充运行提交。

### 1.2 历史提交身份（不冒充最终受测）

| 用途 | 提交 / tree | 说明 |
|---|---|---|
| R2 被审输入 | `77a1e604c9c61456fb23993f51c5aafd914c637e` / `30dc265dc84c9ed979ca6fa0765abc22c7278346` | R2 的全量/静态/硬安全重建证据产物身份 |
| R1 最终被测（A/B 与硬安全原始产物历史身份） | `be0437bd60cd8500ce9bc0df63ac4150ef6fa4da` / `31c82a3c582f0864db4da63fddc704060cb6d2f6` | 四案例 A/B、R1 定向/全量、左右 stage3 产物；本批 R2 修复涉及求解器诊断/候选事实、正则化重试预算与停止条件、身份声明、V12 直连准备与 lint（会改变 regularization retry 的实际行为），不改权重/目标数学与冻结断言 |
| R1 首轮被审 | `77b283618ca1e47a746065fd0b2b3d5b46aa1aa8` / `eac61edbeb1ade7fab413040c6789f4066e05831` | R1 集中审查输入 |
| B3 审查输入 | `760c958` / `35395202ef6790a565f7685b62f4ebf4c0c3c887` | B3 回执时被审；其数值结论不作为当前结论 |

说明：上表历史提交上的定向/全量/静态/四案例结果都是**历史身份结果**；最终受测提交上的结论以 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a`/tree `ca35069ff989488128b35b79b64911efc81747aa`、`6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1`、`8f94562 base 1969 → head 1920（(file,code,message) new-only=0，removed=49）`、`8f94562 base 224 → head 195（按 (relative_file,message) 多重集 new-only=0，removed=29）` 为准。R2 身份 `5153555` 的 `6 failed / 6503 passed / 9 skipped / 892.93s / EXIT=1` 是已核验历史数值（§2.6 历史列），两者不得混用。本批没有在最终受测提交上重跑四案例闭环（只有全量冻结对照随最终全量核对），不声称新提交重跑过 A/B。

## 2. A 类：数学/接口/配置/产物/硬安全（当前通过及证据）

### 2.1 数学/求解器合同

- **共享状态机与诊断（M1–M6；R2-M1/M2/M3）**：Python/C++ 共享名义可行基线、候选接受与驻点状态机；`usable`=存在可用候选、`converged`=驻点、`success=usable`（初值已最优不误报失败）；C++ 不再用相对成本判收敛，`reduced_gradient_norm` 判驻点、仅 `fd` 可 converged；直接 Python solver 尊重 `needs_full_fd`；fixed 步长“首有效候选即接受”与真实成本；softmin/full 成本分解按 hit_term 身份替换分项并 `sum(breakdown)==evaluate`。R2 指出的 C++ 丢弃有限未下降候选成本/候选成本回填旧基线/无 limits 误报 `constraint_stalled`（R2-M1）、正则化重试消耗优化预算（R2-M2）、Python 无可用计划误报 `search_stalled`（R2-M3）已在本批修复，落点/回执见附录 B。其中 R2-M2 的修复改变 regularization retry 的真实行为（重试不消耗优化预算、停止条件与有限退出参数校验），不是单纯诊断文案变化；相关复跑日志/证据哈希更新属证据身份变化，权重与目标数学未变。
- **权重迁移（T4，唯一入口 `resolve_motion_weights`）**：
  - `W_velocity = Q_qdot · m_dot + Q_qddot · m_ddot / dt²`
  - `W_du = Q_du · m_du`（Q_du 独立阶段倍率，不再叠乘 `m_dot`/`m_ddot`）
  - `W_acc = Q_acc · m_acc`；生产默认 `Q_acceleration=0`，显式非零走 Python full-FD。
  - 阶段调度：`select_motion_phase` 按当前距离/时间选 far/mid/near；R 退火由 `DefaultObjectiveFactory` 构建期固化为 `ControlEffortTerm.R_schedule`，规划期不再 `set_R_schedule`。
- **离散加速度（T5）**：`a=(v_next−v)/dt`、`Gx=(S_v·A−S_v)/dt`、`Gu=S_v·B/dt`，GN 曲率；与 Qdu 同时使用不丢块（先物理维合并再增广）。
- **证据测试**：`tests/test_solver_numerical_contract.py`、`tests/test_solver_cpp_diagnostics.py`、`tests/test_replan_policy_contract.py`、`tests/test_planning_objective.py`（R1 定向 289 passed 历史证据；R2 定向 19 文件 445 passed / 11.80s / EXIT=0，受测代码 `5153555`）。

### 2.2 目标身份、报告与第二目标

- **实例身份与报告（E1–E3；R2-E1）**：`ObjectiveReport` 含参数/实例 hash、有效权重、梯度/Hessian 方法、曲率修正、requested/actual backend、真实初/末成本分项、下降检查、usable/converged/termination、`optimized/not_run/failed`、`cost_scope=solver_rollout`、fix_joint5 的 solver/installed hash 与 `control_origin`；`ObjectiveEvidenceRecorder` 记录 plan attempt/accepted/consumed/execution call，异步 `source_offset` 保留；`MPCStepResult.control_source ∈ accepted_plan/buffer_fallback/follow_through/hold`。R2 指出的实例身份漏 qdot 有效阈值（`ratio*qdot_max`）与公开 `ControlDifferencePenalty` 各向异性权重/已知导数方法（R2-E1）已在本批补入身份声明，回执见附录 B；报告嵌套值深冻结、外部映射可改副本。
- **第二目标 reference episode（E12）**：`tests/test_reference_episode_objective.py` 用真实 `run_v12_episode(config)` 跑有界短回合（RM65、`far_plan_policy=optimize`、line_search、绝对步 reference 窗口、`total_steps=300`、seed 42），验证结果层 objective evidence（`plan_attempts/accepted_plans/execution_calls`、execute completed、`physical_outcome=unknown`）、accepted report（`spec_id=tennis_joint_reference`、formula 2、`cost_scope=solver_rollout`、actual backend cpp、terms 含 reference 运行/终端项、policy optimize/line_search）、结果层 `input_snapshots` 与 `write_episode_artifacts`→`load_episode_artifacts` 读回字节/sha 一致、`safe_steps<=total_steps`、无紧急/安全停止。本回合为 passive 接触（step 238，`reference.window_start=220`），按计划允许未命中/被动，不承诺命中。
- **兼容字段 `cost_breakdown`（R2-V2 更正点）**：该字段已映射末分项，不再是空映射；`initial_cost_breakdown`/`final_cost_breakdown` 非空，且 `sum(final breakdown)==final_cost==evaluate`（E12/R1-E2 证据；§3.5）。

### 2.3 配置与接口

- **A-P1–A-P7**：生产 line_search 实际生效（按 solver_step_policy 传参）；工厂恢复 `Q_p/Q_v` 终端权重（V12 不二次倍乘）；调度用 `x_current` 与偏移 `p_hit_new`（`ObjectiveBuildContext.p_schedule`）；V12 接受 far/solver_step policy 配置并给默认来源；`select_one` 场景选择保留、工厂传基础模式 none；reference 共享只读 q_ref/窗口切片视图；`qddot_scale=0` 的 +Inf 仅按 `_finite_float(allow_nonfinite)` 放行且 NaN/负 inf 语义不变。
- **V12 直连 MPCController 的镜像覆盖（R2-A1）**：同一 `ResolvedV12Config` 下，episode prepare 用 Qp/Qv=100000/400，而 `_build_mpc_config→MPCController` 自 prepare 会得到 50000/200（工厂按旧 task 优先级取到未 ×2 的兼容镜像 `Q_p/Q_v`）。本批在 V12→MPCConfig 转换边界不再下传 `Q_p/Q_v` 兼容镜像（其语义已由 `configuration.resolution._finalize` ×2 吸收进派生基底 `Q_p_base/Q_v_base`），两条链路的终端权重不再分叉；正常 V12 episode 路径不受影响（回执见附录 B）。

### 2.4 产物/生命周期与异常落盘

- **E4–E10**：async degraded 按 solver_ok 选源、不再标错 JT hash；step 早退统一记 consumed；`fail_execute` 次级异常不覆盖 execute 原异常；prepare 失败落 failed attempt；`AsyncReplanner.diagnostic_snapshot` 与 recorder 诊断段；公开 `write_episode_artifacts` 从结果回落 `input_snapshots` 并写盘前校验；`ArtifactReadSession` 锁内单代物化 payload/NPZ/inputs。
- **T8 异常落盘闭环**：runner 检查点 consumed（安全/取消阻断记 `not_called`）→ begin_execute → execute 返回后立即 complete → 既有 `on_executed` hooks；`execute` 抛 `BaseException` 时记 `raised`/`physical_outcome=unknown` 后裸重抛；hook 抛错不改变 completed；recorder/日志/stop 失败不覆盖原异常。CLI 失败旁路集成验证 `execution_failure.json` 的 `execution_calls=[completed, completed, failed]`、error_type/message、consumed 全 called、`physical_outcome=unknown`、`target_identity_hash` 与 `accepted_plan_hashes`；同一原异常与 traceback、stop 恰一次、不 on_done、不正常评分；普通异常 `SystemExit(1) from exc`、`KeyboardInterrupt` 原样传递。相关测试：`test_execution_evidence_runner.py` 8 例、`test_cli_failure_lifecycle.py`、`test_rm65_cli_status_exit.py`、`test_on_executed_hooks.py`、`test_objective_payload.py`、`test_results_status_propagation.py`、`test_objective_reporting.py` 39 例等。
- **旧入口迁移/归档（E11/E13；R2-E2）**：见 §5（按实际迁移与标注记录，不再写成“非清单、未迁移”）。

### 2.5 硬安全与确定性（R2 独立重建，详见 §3.3）

R2 在既有产物上（非新闭环复跑）独立逐帧重建硬安全事实：R1D torque/position 的 max TCP 均在 1.8 m/s 限内、保护对 0 坏帧、采样完整性成立；RM65 两模式与 reference 回合 TCP 限内且 X 墙重建通过；左右 stage3 各 3 次真实 `run_r1d_episode` 逐位一致、max_tcp 在各自限值内、禁止接触 0 帧、failure_reason=null。分类为 `pure_frozen_numeric_change`（safety_limits_ok / forbidden_contact_ok / deterministic_3x 全 true）。**该核验只支持“硬安全成立”，不支持“效果/完成度未退化”。**

### 2.6 静态检查与全量测试

| 验证 | 最终受测（`a4a859c`，R3） | 历史身份结果 | 证据 |
|---|---|---|---|
| 全量 pytest | `6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1` | `5153555`（R2 历史）：6 failed / 6503 passed / 9 skipped / 1323 warnings / 892.93s / EXIT=1；`77a1e60`：6 failed / 6476 passed / 9 skipped / 1324 warnings / 937.34s / EXIT=1；`be0437b`：6 failed / 6476 passed / 9 skipped / 1323 warnings / 875.44s / EXIT=1；`620bc01`：7 failed（1 条已在 `3e8ab6e` 修复） | 稳定证据索引 §6 |
| 定向回归 | 由最终全量覆盖 | `be0437b` 12 文件 289 passed；R1 宽域 52 文件 1152 passed（`904805c` 时点）；R2 定向 19 文件 445 passed（受测 `5153555`） | 证据索引 §6 |
| ruff（相对 `8f94562`） | `8f94562 base 1969 → head 1920（(file,code,message) new-only=0，removed=49）` | `be0437b`：1969→1928，new-only=0，removed=41（历史粗口径回执，已被 R2/R3 精确多重集比较纠正，不作当前结论）；R2 在 `77a1e60` 上精确 3 条新增（`async_replanner.py:33` UP035、`test_multi_robot_mpc.py:1118/1152` PLR0402），已由 R2-V1 修复 | 证据索引 §6 |
| mypy（相对 `8f94562`） | `8f94562 base 224 → head 195（按 (relative_file,message) 多重集 new-only=0，removed=29）` | `be0437b`：224→195，new-only=0，removed=29；R2 `77a1e60` new-only=0 | 证据索引 §6 |

- 9 skipped 逐 ID 原因为环境/平台能力（SDK、GL、xelatex、旧 paper 统计 JSON、Windows 语义），与基点 `8f94562` 的 9 条谓词一致，非本任务新增 skip（§3.1 列 ID）。
- 全量中的 6 条 failed 属 B 类旧冻结差异（§3.1），不能表述为“全量通过”；A 类合同的实施证据由专项测试与 R2 修复回执支持（最终审查裁决以任务记录为准）。
- mypy 计数口径：`removed=29` 为 `(relative_file,message)` 多重集 occurrence 差（224−195）；旧回执写的 `removed=8` 是去重后的诊断类型数，不是 occurrence，已被 R2/R3 精确比较纠正，两者不得混用。
- **最终验证日志稳定位置与完整 SHA256**（稳定根 `/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/artifacts/objective-refactor-v1/`）：
  - `r2fix/final_logs/pytest_full_r2.txt`：`dbe4d57dfe4446ce0e27a8ac2edb4ad12e7f24c9ee092e16d043650af58b4ce6`
  - `r2fix/final_logs/pytest_lastfailed_r2.txt`：`d29a701eec6387befa104a5bbf7219879cb4aa1c4c20d48f0af186f8da6b95d6`
  - `r2fix/final_logs/ruff_final_all.json`：`2ea19836480b5b4489c4c7b3df40eff05b307b5c62b9b693f2e6263086b1f868`
  - `r2fix/final_logs/mypy_r2_final.txt`：`46f4c91dd6c1af8d695254ec7ba5cddcdf15eb5719cb63ad32dc362e78a54acd`
  - `r2fix/final_logs/build_ext_r2_final.txt`：`d2e57c7fe5ca8759ad9438e41bc324d0643bdde18d69aee7264f31af097459fb`
  - `r2fix/final_logs/targeted_r2_lead2.txt`：`c2b475e52e51473f86fbd7ebab3944e7f7f5fe314e3bccb6d17ec611707f70ed`
  上述为 R2 历史身份日志。**R3 最终受测（`a4a859c`）日志**（同稳定根）：
  - `r3fix/logs/pytest_full_r3.txt`：`bfefdbc8a664c113e415b6f70e4031bab5112875fac23fcb718d9f0518870bb0`（6 failed / 6526 passed / 9 skipped / 762.42s / EXIT=1）
  - `r3fix/logs/pytest_lastfailed_r3.txt`：`e9969dfe54c9f2ac805dbdefccc054123642de7531ca6c2537cced64acba9fdd`（6 failed / 108 deselected / 54.84s）
  - `r3fix/logs/targeted_r3.txt`：`d5aa22dd94988e60d4e5d3e62d64537fe2733d9bf8dac0cbdb097c1353b9d932`（225 passed / 4.21s）
  - `r3fix/logs/ruff_r3_head.json`：`2ea19836480b5b4489c4c7b3df40eff05b307b5c62b9b693f2e6263086b1f868`（new-only=0/removed=49）
  - `r3fix/logs/mypy_r3_head.txt`：`f02b95b8424a766d9343b3d72c19270d81b734fc96ea2dab7068df148f9cc8e7`（new-only=0/removed=29）
  - `r3fix/logs/red_probe_old.txt`：`c8f17cb1e27f944354e50cc436eadcb225b95761db058795b34c1fe6ad39bad4`（R3-M1/M2 RED 反例）
  - `r3fix/logs/red_pytest.log`：`83b74c9f72879e1910407fff39d1abc6ac4d93c0d385308022fc39ca4fe56673`（RED 3 failed / 5.36s）
  核验命令见 §9。

## 3. B 类：冻结数值/命中/完成度（风险，不消除）

> 本节的四案例与硬安全逐帧重建均标注为**历史身份 `be0437b`（R1 最终代码）+ R2 原始产物重建**；本批 R2 修复涉及求解器诊断/候选事实、正则化重试预算与停止条件、身份声明、V12 直连准备与 lint（会改变 regularization retry 的实际行为），不改权重/目标数学与冻结断言。最终受测代码上的全量冻结对照仍为相同 6 条 B 类差异（以 `6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1` 核对）；本节不声称在新 commit 重跑四案例。

### 3.1 全量失败 6 条逐 ID

最终受测：`6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1`。历史 `be0437b`（R1 最终）与 `77a1e60`（R2 被审）均为 6 failed，R2 独立全量复现同 6 条（`pytest tests/ -q -rs`，build EXIT=0，全量 EXIT=1）：

1. `tests/test_v12_shared_pipeline.py::test_rm65_torque_matches_t0_baseline`：旧 T0 逐位冻结基线；新 T2 求解/目标路径下控制序列 `u`（shape (320,6)）不等，未改冻结期望。
2. `tests/test_v12_shared_pipeline.py::test_rm65_position_matches_t0_baseline`：`q_desired` 形状 (320,6) vs 冻结 (321,6)，未改冻结期望。
3. `tests/test_r1d_v12_acceptance.py::test_frozen_seed42_real_active_face_contact[torque]`：期望 hit_step 259 / face 1.7893126535479662；R1 实测 259 / 1.7645914393829167（约 −1.4%），命中后 `safety_filter_stop`。
4. `tests/test_r1d_v12_acceptance.py::test_frozen_seed42_real_active_face_contact[position]`：期望 255 / 0.8411927735828576；实测 256 / 1.121734222241986。
5. `tests/test_r1d_closed_loop.py::test_right_fixed_case_safety_and_deterministic`：冻结命中步 209 vs 实际 210（拍速 1.4978239726890716）；硬安全/确定性独立成立（§3.4）。
6. `tests/test_r1d_closed_loop.py::test_left_fixed_case_safety_and_deterministic`：冻结命中步 93 vs 实际 92（拍速 0.7104595953322128）；硬安全/确定性独立成立（§3.4）。

R3 最终受测 `a4a859c` 上 `--lf -q -rf` 复现同 6 条（54.84s，108 deselected，与 R2 `5153555` 的 55.75s 同样 6 条，无新增非预期失败），实测数值与 `be0437b` 一致：right stage3 hit 210（冻结 209）、left 92（冻结 93）、R1D torque face 1.7645914393829167（冻结 1.7893126535479662）、R1D position hit 256（冻结 255）、T0 `u` 数值不等与 `q_desired` (320,6) vs 冻结 (321,6)。9 skipped ID（历史环境）：`test_r1d_sdk_serialization.py:35`（缺 unitree_sdk2py）、`test_inspect_robot_model.py:676`（offscreen gladLoadGL 不可用）、`test_paper_figs_tex_escape.py:214`（未安装 xelatex）、`test_paper_run_identity.py:614`（Windows 盘符路径语义）、`test_r1d_model.py:708`（2 条，Windows 多盘符临时目录）、`test_r1d_statistics.py:877`（仓库无旧 paper 统计 JSON）、`test_r1d_tuning_process_cleanup.py:4115`/`:4137`（2 条，Windows Job Object 语义）。

### 3.2 四案例 A/B（历史身份 `85914aa` → `be0437b`，seed 42，原权重，同平台）

旧算法用独立 `git archive 85914aa` 树自建 `.so`；新算法 RM65 两模式用本树 CLI（`--serve-box --ball-speed 7 --seed 42 --no-plot [--position-mode] --output ... --dump-trajectory ...`），R1D 两模式用验收同入口（`tests/test_r1d_v12_acceptance.py` 的 `_resolve_mode_config` + `run_v12_episode`，因新 R1D CLI 显式拒绝 RM65 专属参数）。四案例输入哈希旧/新逐项一致（RM65 4 键、R1D 8 键全量；完整 64 hex 见证据索引 §2）：RM65 为 assets/model/robot_profile/scene_snapshot，R1D 为 assets/effective_physics/model/racket/robot_profile/runtime/scene_snapshot/task；由此排除配置/模型/场景漂移。

| 案例 | 旧算法（`85914aa`） | R1 新算法（`be0437b`） | 差异（B 类） |
|---|---|---|---|
| RM65 torque | hit_step 234；face 1.4860053550252148；contact −0.026092675517468092；total 300；cpp | hit_step 236；face 1.0014114508094116；contact −0.037347911828199895；total 300；cpp；active；objective_schema 1 | 时刻 +2 步；拍速 −0.485 m/s；仍 active 物理命中 |
| RM65 position | hit_step 231；face 1.658692751219158；contact −0.0016400683062375299；total 300；cpp | hit_step 237；face 0.2377755314361898；contact −0.007720781852876699；total 301；cpp；**passive**；objective_schema 1 | 时刻 +6 步；拍速 −1.421 m/s；命中类型 active→passive（完成度退化风险） |
| R1D torque | hit_step 259；face 1.7893126535479662；contact −0.007511915739458842；total 270；python-fd；status ok、failure null、mpc_done false | hit_step 259；face 1.7645914393829167；contact −0.018490412440484293；total 267；python-fd；status error、failure_reason `safety_filter_stop`；mpc_done false；objective_schema 1 | 时刻一致；拍速 −1.4%；命中后安全滤波停止（风险项） |
| R1D position | hit_step 255；face 0.8411927735828576；contact −0.005436535392881758；total 318；python-fd | hit_step 256；face 1.121734222241986；contact −0.016146358884681775；total 318；python-fd；status ok；objective_schema 1 | 时刻 +1 步；拍速 +33.3%；仍 active 物理命中 |

说明：wall time 为同机单次离线观测，仅用于复现记录，不作性能结论；R1D 旧侧首规划墙钟包含旧算法冷启动，不据此宣称新算法加速。R1 新侧与 B3 新侧（`e3aac21`）**不可直接混比**：R1 恢复了 A-P1/A-P2/A-P3 的 line_search、`Q_p/Q_v` 终端权重与 `x_current/p_schedule` 调度语义，权重与求解策略已与 B3 不同。四案例输入哈希仍与旧侧逐项一致。

### 3.3 硬安全独立核验（R2 逐帧重建；历史产物）

R2 在 `be0437b` 既有产物上逐帧重建（非新闭环复跑；证据文件 `review-R2/evidence-probe.json`，索引 §3）：

| 产物 | 帧数 | max TCP（限值） | 几何/禁止接触 | 停止/状态 |
|---|---|---|---|---|
| R1D torque（`ab_new_r1fix/r1d/torque`） | 268 | 1.7926812198273347（≤1.8） | 8 保护对、坏帧 0；`sampling_complete=true`、executed 267、observed forbidden 0、initial false | `safety_filter_stop`；safety_stop 1 / emergency 1 |
| R1D position（`ab_new_r1fix/r1d/position`） | 339 | 1.3711543026334945（≤1.8） | 8 保护对、坏帧 0；executed 338、observed 0、initial false | failure null；safety_stop 0 / emergency 0 |
| RM65 torque（`ab_new_r1fix/rm65_torque`） | 321 | 1.394342282005289（≤1.8） | 最大 body world X=−0.22026557710702224 < −0.1（X 墙）；protected_pairs=0 | failure null |
| RM65 position（`ab_new_r1fix/rm65_position`） | 322 | 0.8253904650261833（≤1.8） | 同上 | failure null |
| 第二目标 reference episode（R2 probe 独立运行，临时产物） | 321 | 0.984262294927773（≤1.8） | 同上 | failure null |

- 左右 stage3 的硬安全见 §3.4（独立 3 次真实闭环，不是产物重放）。
- **可用性/局限**：R1D 两行有显式 `safety_evidence` 采样完整性字段；**RM65 两模式与 reference 回合没有 R1D 式的显式禁止接触采样**，因此上表对 RM65 只写 TCP 限与 X 墙重建结论，**不得写成“已观测零次禁止接触”**。reference 的 R2 原始产物（原 `/tmp/objective-r2-evidence-reference/.../episode/`，执行环境历史来源）在 Codex 执行环境复核时仍可读；Codex 已按用户批准的记录管理范围将 `episode/` 全部 31 个文件无覆盖复制到稳定根 `r3fix/reference_episode/r2_original/episode/`，`preservation-manifest.json` 逐文件登记 sha256/bytes，并记录 `source_preserved=true`（历史来源路径未删除；本 DSH 会话未直接访问该历史路径，以稳定落点为准）。本次 D1 文档收尾已用公开 `load_episode_artifacts` 受控读取该稳定副本成功（读出 1 个 input snapshot；工作区只读沙箱下读锁创建首次被拒，经一次性 danger-full-access 重试成功，锁已清理、证据内容未变），并复核 31/31 文件哈希与清单一致；稳定路径自此作为当前可用落点，原 `/tmp` 路径仅作历史来源记录。R2 读数另有 `review-R2/evidence-probe.json` 与 `evidence-probe.py` 佐证。R3 已在最终代码 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` 上以同一生产入口/同配置确定性重跑并登记到稳定根 `r3fix/reference_episode/bootstrap0/`（manifest 登记 33 个文件，目录共 34 个文件；`summary.json` sha256 `0a3549266c8994f37d3f4dcc2bfe647d9e176c30110018b2f7ca9f5493c19e7d`、`manifest.json` sha256 `1ed9e50c36b2b22a09909870fd4e73f18272bdcbd2e27ac1a86fe28cae234bb5`、参考文件与输入快照 sha256 `7e3bf8afd57cb7f7de410459bf53b62205488f0aeaebc60eaffb81fc5889c205`；逐文件哈希见证据索引 §4）。该重跑是最终代码上的新身份证据，与 R2 原始副本（执行身份 `77a1e60`）是不同代码身份的两份证据，不得混写；R2 原始副本已保全且受控可读（见上）。
- 该重建支持“硬安全成立”；R1D torque 的 `safety_filter_stop` 同时说明**完成度/效果风险**，两类结论分列（§0 第 2、3 条）。

### 3.4 左右 stage3 确定性（R1 review V2 独立复跑；历史身份 `be0437b`）

`_b3work/r1fix/v2_safety_check.py` 通过 `tests/test_r1d_closed_loop.py` 的 `_run_episode` 对左右案例各执行 3 次真实 `run_r1d_episode`（scenario seed 42），物理事实：

| 案例 | max_tcp（限值） | 禁止接触帧 | failure_reason | 3 次确定性 | 分类 |
|---|---|---|---|---|---|
| right stage3 | 1.794774460408799（<1.8） | 0（8 对 protect） | null | JSON+NPZ 逐位一致 | pure_frozen_numeric_change |
| left stage3 | 0.9535461999872811（<1.2） | 0 | null | 逐位一致 | pure_frozen_numeric_change |

结论：两条闭环测试失败为**纯冻结命中步/拍速数值差异**（right hit 210、face 1.4978239726890716；left hit 92、face 0.7104595953322128），无硬安全违规、无禁止机身接触、无安全机制移除；`max_tcp` 限值断言、禁止接触断言、3 次确定性断言均独立成立。R1 首轮审查在 `eac61edb` 树上观察到的右 stage3 `safety_filter_stop` 在 R1 返修后不再出现。**左右 stage3 六回合原始文件已被 runner 的 `TemporaryDirectory` 清理，标 unavailable（仅脚本+聚合 JSON 可查）**，证据索引 §5 明示。

### 3.5 第二目标 reference 回合事实（E12 证据）

- `tests/test_reference_episode_objective.py`：seed 42、RM65 torque、`far_plan_policy=optimize`、`solver_step_policy=line_search`；300 exec、13 accepted；first contact step 238、face_speed 0.28708008989842426 → `physical_hit_type=passive`（计划允许未命中/被动，不承诺命中）；total=safe=300、mpc_done=true、failure null、emergency 0；backend cpp。
- `final_cost=7356.493193124864`，`final_cost_breakdown` 总和与之相同（含 reference running/terminal 与 Tube 项）；兼容字段 `cost_breakdown` 已映射末分项、非空。`reference` 文件 sha256 `7e3bf8afd57cb7f7de410459bf53b62205488f0aeaebc60eaffb81fc5889c205`。
- 原始 episode 产物原位于 `/tmp/objective-r2-evidence-reference/.../episode/`（历史来源）；Codex 执行环境仍可读取，并已无覆盖复制到稳定根 `r3fix/reference_episode/r2_original/episode/`（31 文件，`preservation-manifest.json` 逐文件 SHA256/bytes，记录 `source_preserved=true`；本 DSH 会话未直接访问历史 `/tmp` 路径）。本次 D1 已用公开 `load_episode_artifacts` 受控读取成功（工作区沙箱首次因读锁创建被拒，经一次性 danger-full-access 重试成功）并复核 31/31 文件哈希；上列数值另有 `review-R2/evidence-probe.json` 与 `evidence-probe.py` 佐证（索引 §4）。原始副本身份为 R2 执行身份 `77a1e60`，不是最终受测代码产物。
- **R3 最终代码确定性重跑（与 R2 原始副本身份分开）**：在 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` 上以同一生产入口/`_SHORT_ARGV`/参考文件重跑，登记于稳定根 `r3fix/reference_episode/bootstrap0/`（`episode/` + 目录级 `summary.json` + `manifest.json`；manifest 登记 33 个文件，目录共 34 个文件）：`summary.json` sha256 `0a3549266c8994f37d3f4dcc2bfe647d9e176c30110018b2f7ca9f5493c19e7d`、`manifest.json` sha256 `1ed9e50c36b2b22a09909870fd4e73f18272bdcbd2e27ac1a86fe28cae234bb5`、`joint_reference.yaml` 与 `episode/snapshot/files/inputs/joint_reference.bin` sha256 均为 `7e3bf8afd57cb7f7de410459bf53b62205488f0aeaebc60eaffb81fc5889c205`（declared/raw/loaded/source 四方一致），manifest 33 项逐一复核 0 不一致。回合事实与 R2 probe 一致：`hit_type=passive`、`total_steps=safe_steps=300`、`plan_attempts=accepted_plans=13`、`backend_effective=cpp`、`objective_schema_version=1`、`execution_calls` 全 `completed`、`final_cost=7356.493193124864`；`parameter_identity_hash=8c79a6d67faad51ae6f33541c4556c1e7d6a7e7f5c37f6810c55f5e5a1435b50`，`instance_identity_hash=538910aaf4b6dcab78ef09d767e55800bafe54ebdc5a257b194030848578545f`（R3-E1 新增描述字段/身份，因定义变化更新；数学与成本数值未变），`all_reference_terms_declared=true`。重跑 `v12_episode.npz` sha256 `e99fcee6d8e54fd898533d529ac647f13ceabbba88b75c24e7505e44af733227` 与 R2 原记录逐字节一致；`v12_episode.json` sha256 因新增身份/描述字段为 `ed96fbcbf012f8ab53a9836ee93b30d69ee549194fc14dabb661dbeaf7616c0c`（与 R2 记录不同，属证据身份更新，非数学变化）。

### 3.6 归因与边界

1. R1D 闭环效果漂移最早出现在 **T2 求解器合同修复（`7f436a3`）**（增广控制差分、usable/驻点语义、可行 FD 与 PSD 能力门），属批准变更的数值效果差异；不是冻结期望被编辑或安全机制被移除。
2. R1 恢复 A-P1/A-P2/A-P3（line_search 实际生效、`Q_p/Q_v` 终端权重恢复、`x_current/p_schedule` 调度）本身改变闭环数值，因此 R1 新侧与 B3 新侧不可混比；四案例输入哈希一致，可排除配置/模型/场景漂移。
3. **B 类处理边界**：本任务不调参、不改冻结命中/安全断言、不 skip/xfail，也不把“重新冻结期望/调整冻结口径”作为解决动作；6 条 B 类差异与 passive/safety_stop 只作风险报告，供后续集中审查判断（§6）。

## 4. C++ 前向疑点查证

- **结论：包装层引入，非 C++ 内核错误。** `src/cpp/solver_cpp.py::_forward_pass_cpp` 把非 C 连续视图直接传给 pybind11：`env.model.actuator_ctrlrange[:NU,0]`、`[:NU,1]` 与 `env._torque_ctrlrange[:,1]` 的 `strides=(16,)`、`flags.c_contiguous=False`；`core_ext.cpp` 的 `forward_pass_single/forward_pass_linesearch/sim_step` 形参为普通 `py::array_t<double>`，内核按裸指针连续读取，导致 ctrl 上下界错位（关节 2/4 读成 +60、关节 6 读成 +30），clip 在 `lo>hi` 时返回 `lo`。
- 最小复现（三方树各自构建 `.so`；三树 `.so` 逐字节相同）：零增益 `Ks=ks=0`、N=20、U=0 时 C++ `U_new[0]=[0,60,0,60,0,30]`、Python 全 0；真实 Ks/ks 带 limits 时 C++ 全部 alpha 被拒、Python 通过。修复后目标模式成本序列 `[0.628625, 0.472524, 0.404762, 0.361880, 0.327718, 0.298135]` 与 Python 逐位一致；位置模式 X diff 2.176e-13。
- 引入提交：`6875752`（早于任务基点 `8f94562`，属基点既有缺陷）。修复：`07c1b84` 在包装层对三切片 `np.ascontiguousarray`，未改 C++ 内核/`.so`；新增 `tests/test_cpp_forward_contiguity.py`（2 passed，断言边界视图非连续 + C++/Python 前向 atol 1e-10 一致）。B2 报告将归因写成 `forward_pass.cpp` 属误归因，已在此更正。
- **残余风险**：`core_ext.cpp` 绑定层未加 `c_style | forcecast`，直接以非连续数组调用 pybind 的第三方仍不安全；当前生产包装已消除触发路径，绑定加固建议后续单独评估（会改 `.cpp` 与 `.so`）。
- T0 基线影响：修复后 `test_v12_shared_pipeline` 两例仍失败（torque 数值/position 维度 320 vs 321），说明 T0 失败非该前向缺陷主因，未改冻结期望。

## 5. 旧入口迁移与归档（E11/E13；R2-E2 更正）

- **四个活跃旧入口已迁移（不是“非清单、未迁移”）**：`scripts/rm65_evaluate.py:1581`、`scripts/rm65_mpc_ilqr_5_5.py:1256`、`scripts/sim/rm65_mpc_fast.py:1266`、`scripts/sim/rm65_mpc_ilqr_5_7_python.py:1258` —— 删除退役 `set_q_des_traj/set_midpoint_target` setter 与死构造；N+1 有效参考走 `tennis_joint_reference`；N 行旧数据明确拒绝（不补帧/插值）。证据：`tests/test_script_legacy_entries.py` 5 例。
- **两个视频入口（E11）**：`scripts/run_20hits_video.py`、`scripts/video/render_hits.py` 改为 `build_legacy_objective` + `ILQTSolver(objective=...)`，并如实标注移除历史无效在线目标。
- **归档指引（E13；R2-E2 更正）**：`scripts/archive/README.md` 的旧路径 `5a8a96b^/scripts/exp` 已更正为 `scripts/exp/{run_exp1_batch,run_exp7_batch}.py`。R2-E2 指出原 README 把实际会批量启动的命令（`run_exp1_batch` 11 球速×2 tube×10 seeds=220 任务；`run_exp7_batch` 10 球速×2 tube×50 seeds×5 噪声=5000 任务、`ProcessPoolExecutor` 并行）误述为“只验证路径”；本批已拆分为“只读路径/依赖检查”（`git cat-file -e`、`git ls-tree -r --name-only`，不检出工作树、不执行实验）与“真正重跑历史批量实验”（`git worktree add` + 两个 batch 脚本，标注计算量与写数据）两组，并如实标注影响。
- **边界**：四历史脚本未声称全面支持新参考配置；更深层外围旧调用未全面迁移（如实边界，见 §6）。

## 6. 风险与限制

1. **完成度/效果风险**：RM65 position 由 active 退化为 passive（拍速 0.2378 m/s）；R1D torque 命中后 `safety_filter_stop`（完成度风险，非安全违规）。两项均不调参掩盖。
2. **B 类冻结差异**：全量 6 条失败（T0 逐位 2、R1D acceptance 2、R1D closed-loop 2）保留原冻结期望，不 skip/xfail、不重冻结；只作风险报告。
3. **C++ 绑定残余风险**：`core_ext.cpp` 未加 `c_style|forcecast`（包装层已修复；直接 pybind 非连续数组仍是潜在风险）。
4. **旧外围调用**：四个活跃旧入口+两个视频入口已迁移/标注；更深层外围调用未全面迁移（E11 边界）。
5. **A 类待办级别建议**：A-S1（`cost.py` 与 `objectives/factory.py` 两处装配）为建议级 open，非硬违规，本批未改动。
6. **平台/范围**：仅 Linux x86_64 离线 MuJoCo；未做 Windows、真机、实时性、DDS 验证；wall time 为单次观察，不作性能结论；参考目标 `cost_breakdown` 语义已由 E12/R1-E2 澄清，但未做全量目标分项字段审计。
7. **证据限制**：原始日志/NPZ 不入库；左右 stage3 六回合原始文件被 `TemporaryDirectory` 清理（unavailable）；reference 原始副本已由 Codex 无覆盖保全到稳定根 `r3fix/reference_episode/r2_original/episode/`（31 文件逐文件 SHA256，清单记录 `source_preserved=true`；本次 D1 已用公开 `load_episode_artifacts` 受控读取成功并复核全部哈希）；其数值另有 probe JSON/脚本为据，R3 已在最终代码 `a4a859c` 上确定性重跑并登记于 `r3fix/reference_episode/bootstrap0/`（manifest 登记 33 个文件、逐项 SHA256，见 §3.5 与索引 §4）；RM65 无 R1D 式禁止接触采样——相应行在证据索引中标 unavailable 或限定结论范围；历史 `_b3work` 路径仅作原始记录说明。
8. **本任务不做的事**：不调参、不改冻结命中/安全断言、不以重新冻结作为解决动作；不声称合入 main/推送/Windows/真机；本报告不代表验收通过。

## 7. 证据、复现与稳定位置

- **构建**：`export LD_LIBRARY_PATH="$(python -c 'import mujoco,os;print(os.path.dirname(mujoco.__file__))'):$LD_LIBRARY_PATH"; python setup.py build_ext --inplace --force`（EXIT=0；各对照树独立构建，未跨树复制 `.so`）。
- **全量**：`EPISODE_ASSESSMENT_LEGACY_BASE=/data/fxy/research/Tennis_robot_mujoco_sim/.worktrees/r1d-sim-integrity-history python -m pytest tests/ -q -rs`（结果以 `6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1` 为准）。
- **定向（历史）**：12 文件定向回归（`test_production_terms.py`、`test_reference_episode_objective.py`、`test_solver_numerical_contract.py`、`test_solver_cpp_diagnostics.py`、`test_solver_backend_selection.py`、`test_control_difference_solver.py`、`test_replan_core.py`、`test_replan_policy_contract.py`、`test_objective_pipeline.py`、`test_objective_reporting.py`、`test_objective_factory.py`、`test_v12_config.py`）。
- **静态基线**：`git archive 8f94562 | tar -x -C <基线目录>` 后同环境实跑 ruff（src/tests/scripts）与 mypy（src/），按 `(relative_file, code, message)` / `(relative_file, message)` 多重集计 new-only/removed（按 occurrence 计数，不按去重类型）。
- **稳定证据根**（本批最终验证后已由 lead 从实施树 `_b3work` 迁移完成；迁移前原路径仅作历史原始记录）：`/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/artifacts/objective-refactor-v1/`，布局：
  - `r1fix/`：R1 返修证据（`final_logs/pytest_full_final2.txt`、`pytest_lastfailed_final.txt`、`mypy_final4.txt`、`v2_safety_check.json`、`v2_safety_check.py` 等）；
  - `ab_new_r1fix/`、`ab_old/`：四案例 A/B 产物（NPZ/JSON 不入库，稳定位置保留原始产物）；
  - `r2fix/`：本批 R2 修复日志/回执；
  - `r3fix/`：R3 最终代码补证（`reference_episode/bootstrap0/`：reference episode 重跑登记，`summary.json`/`manifest.json`/逐文件 SHA256 见 §3.5 与证据索引 §4）；
  - `review-R2/`：R2 审查证据只读副本（`evidence-probe.json`、`pytest-full.txt`、`verification.json`、`failures.json`、`math-probe.*`、静态对照等）；
  - `ab_runner/`：批次汇总 JSON（`old_summary.json`、`new_summary.json`；后者为 B3 时点结果，不能当作 R1 A/B 对照）；
  - `logs/`、`bisect_*`：构建/早期批次/bisect 日志（已整体迁移，保留稳定根相对路径）。
- **完整字段/哈希/可用性**：见 [证据索引](../evidence/objective-refactor-v1/README.md)；其中逐行列出 seed、被测 commit/tree、输入/输出关键 SHA256（完整 64 hex；无则 unavailable）、稳定位置与局限。原始日志/NPZ 不提交入库；任务记录目录（`reports/`、`reviews/`、`evidence/`）为只读批次记录，随任务归档，不作为交付物稳定证据根。
- **历史记录（迁移前）**：`_b3work/r1fix/`、`_b3work/ab_new_r1fix/`、`_b3work/ab_old/`、`_b3work/ab_runner/`、`_b3work/logs/` 等原为实施树内历史原始记录（gitignored）；本批验证后已整体迁至稳定证据根并保留同相对路径，实施树不再保留 `_b3work`。历史脚本内保留的原 `_b3work/...` 路径仅作原始记录；按这些脚本重跑前须先按本 §7 与证据索引 §8 的迁移映射把路径重定位到稳定根，不能直接声称迁移后的原脚本路径仍可运行。构建/早期批次日志仅作历史原始记录。

## 8. 未做项

- Windows 原生复核、真机、DDS 外发、实时性/吞吐基准。
- `core_ext.cpp` 绑定层加固（会改 `.cpp` 与 `.so`），以及更深层外围旧调用迁移。
- 全量目标 `cost_breakdown` 字段语义审计（E12/R1-E2 已澄清参考目标兼容字段语义）。
- 说明：**不包含**“重新冻结期望/调整冻结口径”作为待办或解决动作；B 类差异保持风险报告状态（§3.6）。

## 9. 稳定证据核验命令

最终验证日志、批次汇总与 reference 重跑登记均由稳定根逐项核验；以下命令只读校验文件存在性与 SHA256，不重跑测试、不写文件：

```bash
/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python - <<'EOF'
import hashlib
import json
from pathlib import Path

root = Path('/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/artifacts/objective-refactor-v1')
expect = {
    'r2fix/final_logs/pytest_full_r2.txt': 'dbe4d57dfe4446ce0e27a8ac2edb4ad12e7f24c9ee092e16d043650af58b4ce6',
    'r2fix/final_logs/pytest_lastfailed_r2.txt': 'd29a701eec6387befa104a5bbf7219879cb4aa1c4c20d48f0af186f8da6b95d6',
    'r2fix/final_logs/ruff_final_all.json': '2ea19836480b5b4489c4c7b3df40eff05b307b5c62b9b693f2e6263086b1f868',
    'r2fix/final_logs/mypy_r2_final.txt': '46f4c91dd6c1af8d695254ec7ba5cddcdf15eb5719cb63ad32dc362e78a54acd',
    'r2fix/final_logs/build_ext_r2_final.txt': 'd2e57c7fe5ca8759ad9438e41bc324d0643bdde18d69aee7264f31af097459fb',
    'r2fix/final_logs/targeted_r2_lead2.txt': 'c2b475e52e51473f86fbd7ebab3944e7f7f5fe314e3bccb6d17ec611707f70ed',
    'ab_runner/old_summary.json': '24ac9716c1c457ff5c3a6ec7f26696fe73a2dc5633a50d707f147d9130aa5899',
    'ab_runner/new_summary.json': '1008361959e87c20acecd1e117a497ac19e4155c81fbda121b57a3df75f5bdb7',
}
for rel, want in expect.items():
    got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    print(('OK  ' if got == want else 'FAIL'), rel, got)

ref_root = root / 'r3fix/reference_episode/bootstrap0'
ref_expect = {
    'summary.json': '0a3549266c8994f37d3f4dcc2bfe647d9e176c30110018b2f7ca9f5493c19e7d',
    'manifest.json': '1ed9e50c36b2b22a09909870fd4e73f18272bdcbd2e27ac1a86fe28cae234bb5',
}
for rel, want in ref_expect.items():
    got = hashlib.sha256((ref_root / rel).read_bytes()).hexdigest()
    print(('OK  ' if got == want else 'FAIL'), 'r3fix/reference_episode/bootstrap0/' + rel, got)

manifest = json.loads((ref_root / 'manifest.json').read_text(encoding='utf-8'))
bad = []
for ent in manifest['files']:
    p = ref_root / ent['path']
    if hashlib.sha256(p.read_bytes()).hexdigest() != ent['sha256'] or p.stat().st_size != ent['size_bytes']:
        bad.append(ent['path'])
print(('OK  ' if not bad else 'FAIL'), 'reference manifest files:', len(manifest['files']), 'mismatch:', bad)
EOF
```

说明：（1）上表六项为 R2 历史身份（`5153555`）验证日志；R3 最终受测 `a4a859c` 的稳定日志另见 §2.6 的 R3 列表与证据索引 §6（本命令只校验 R2 六项与 reference/bootstrap0；R3 日志用同法 `sha256sum` 核对）。全部输出 `OK` 才算核验通过，`FAIL` 行不得忽略。（2）`ab_runner/new_summary.json` 为 B3 时点结果，不能当作 R1 A/B 对照。（3）reference episode 的原始 `/tmp` 产物（R2 执行身份 `77a1e60`）已由 Codex 无覆盖保全到稳定根 `r3fix/reference_episode/r2_original/episode/`（31 文件逐文件 SHA256，清单记录 `source_preserved=true`；本命令校验 bootstrap0 摘要/清单，原始副本 `r2_original` 的 preservation-manifest 哈希与 31/31 文件逐项校验由 D1 收尾单独执行，结果见 `evidence/D1-docs-closeout-verification.json`；本次 D1 已用公开 `load_episode_artifacts` 受控读取成功）；R3 已在最终代码 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` 上以同一生产入口/同配置确定性重跑并登记于稳定根 `r3fix/reference_episode/bootstrap0/`（本命令校验其 `summary.json`/`manifest.json` 及 manifest 登记的 33 个文件；重跑 `v12_episode.npz` sha256 与 R2 原记录一致，成本/帧数/face 与 §3.5 的 R2 probe 读数对照一致）；该重跑是最终代码上的新身份证据，与 R2 原始副本是不同身份的两份证据，不得混写。

文档基线提交（本轮 R3 文档修改前 HEAD）为 `49877703161d02fa512398d27148df414ef0585f`；本轮 R3 文档提交（docs HEAD）在代码提交后单独创建，其 SHA 记录于 `reports/R3-fix-handover.md` 与证据索引，晚于被测代码，仅用于文档核验，**不得写成运行提交**。

## 附录 A：R1 集中审查 28 项返修（review_round=1；历史身份 `be0437b`）

R1 审查（`review.md`：A 未通过，28 项 open）统一返修完成于 R1 批次；实现/证据在 `_b3work/r1fix/` 与任务记录 `reports/R1-fix-handover.md`、`evidence/R1-fix/` 有落点。逐 ID 摘要（历史记录，不冒充最终受测）：

| ID | 问题 | 修复/落点 | 证据 |
|---|---|---|---|
| M1 | C++ 无名义可行基线/初值投影；零预算超盒可用；第 4 值与诊断矛盾 | `src/cpp/solver_cpp.py::_solve_objective_cpp`：盒投影、rollout 名义可行性、baseline/plan、返回 usable 与 diag 一致 | `test_solver_cpp_diagnostics.py` 新增 5 例；`test_solver_numerical_contract.py` |
| M2 | C++ 用相对成本判收敛（加常数伪造 stationarity；analytic 误称 converged） | 删除 `rel_improve<tol`；`reduced_gradient_norm` 判驻点，仅 `fd` 可 converged，否则 model_stationary | 加性常数 1e9 用例、cpp_analytical_never_claims_converged |
| M3 | 直接 Python solver 忽略 `needs_full_fd` | `_solve_objective` 强制 `linearize_trajectory` 且 `linearization="fd"` | `test_solver_numerical_contract.py` M3 |
| M4 | 合规 TransitionPenalty 因未声明 is_active 被拒 | `objectives/core.py::_transition_is_active` 保守默认生效 | `test_planning_objective.py` |
| M5 | Python fixed 分支强制严格下降 | `accept_any_valid`（fixed 首有效候选即接受）+ `fixed_step` 接受原因、真实成本 | `test_solver_numerical_contract.py` M5 |
| M6 | softmin/full 成本分解未替换普通 hit terminal | `tube_cost.py` 按 hit_term 身份替换分项、describe softmin 真实权重 | `test_replan_policy_contract.py` 四消融 sum==evaluate |
| A-P1 | 生产 line_search 实际 skip_linesearch=True | `replan_core.py` 按 solver_step_policy 传参（line_search→False） | `test_replan_policy_contract.py` 两 policy×三路径 spy |
| A-P2 | 工厂丢 Q_p/Q_v、R1D 50000/200 被改 | `factory.py::_terminal_base` 恢复 `Q_p→Q_p_base→eye`、V12 不二次倍乘 | `test_objective_factory.py`、`test_production_terms.py` |
| A-P3 | 调度用 env 残留 ee 与偏移 p_hit，非 x_current/p_hit_new | `ObjectiveBuildContext.p_schedule` + `_read_ee_pos_at_arm_state` + replan 传 p_schedule | `test_replan_policy_contract.py`（max‖arm-x_current‖=0） |
| A-P4 | V12 不收 far/solver_step policy | `configuration/validation.py/defaults.py` 注册并给默认来源 | `test_v12_config.py` 8 例 + `--task-overrides` 实测 |
| A-P5 | select_one 被四模式白名单拒 | 场景选择保留、向工厂传基础模式 none、need_candidates=False | `test_replan_policy_contract.py` |
| A-P6 | reference 每次全量 hash/扫描/复制 | `objectives/reference.py` 共享只读 q_ref、窗口切片视图 | `test_joint_reference_objective.py` |
| A-P7 | qddot_scale=0 的 +inf 被拒；NaN/负 inf 未分 | `_finite_float(allow_nonfinite)` 仅放行 +Inf | `test_v12_runtime_restore.py`、`test_joint_reference_objective.py` |
| E1 | 实例 hash 漏 horizon_full/有效 R 调度 | `reporting._CONTEXT_IDENTITY_FIELDS/_objective_identity` | `test_objective_reporting.py`（10 vs 20 成本不同、hash 不同） |
| E2 | 报告漏 transitions、生产项权重为空、GN 误标 | reporting `_build_terms`/`_transition_term_mapping`；cost_terms 声明 units/方法/权重；tube describe | `test_objective_reporting.py` |
| E3 | 报告嵌套 list 可改而 hash 不变 | `_deep_tuple/_freeze_array/_freeze_report_value` 递归不可变，外部映射可改副本 | `test_objective_reporting.py` |
| E4 | async degraded 装失败序列却标 JT hash | controller `_apply_async_result` 按 solver_ok 选源；replan degraded 字段语义收紧 | `test_async_plan_generation.py`、`test_replan_policy_contract.py` |
| E5 | step 早退丢 consumed | `episode_runner.py` 新增 `_record_step_consumption`，6 个退出边界各记一次 | `test_execution_evidence_runner.py` E5×9 |
| E6 | fail_execute 次级异常覆盖 execute 原异常 | runner protected cleanup；scripts `_record_execution_failure` 改 `except BaseException` | `test_cli_failure_lifecycle.py` 新增次级 KeyboardInterrupt 用例 |
| E7 | prepare 失败无 failed attempt | `sim/episode/execution.py::_record_prepare_failure_attempt` | `test_execution_prepare_stop.py` E7×3 |
| E8 | 缺 `AsyncReplanner.diagnostic_snapshot` | async/controller 新增 `diagnostic_snapshot`；recorder `record_diagnostic` + snapshot diagnostics 段 | `test_async_diagnostics.py` 10 例 |
| E9 | 公开 `write_episode_artifacts` 静默丢 input_snapshots | `snapshot.py` 从结果回落 `result.input_snapshots`，写盘前校验 | `test_artifact_read_session.py`、`test_episode_artifacts.py` |
| E10 | input_snapshots 锁外读取 A→B 混代误报 | `validation.py` 单 `ArtifactReadSession` 物化 payload/NPZ/inputs | `test_artifact_read_session.py` 3 例 |
| E11 | 4 个活跃脚本被错称非清单 | 六入口逐一迁移/标注：退役 setter 移除、N 行旧数据明确拒绝、视频脚本标注移除历史无效目标 | `test_script_legacy_entries.py` 5 例 |
| E12 | 第二目标仅两次 do_replan，无真实 episode | `tests/test_reference_episode_objective.py` 真实 run_v12_episode+artifact | 1 passed（§2.2/§3.5） |
| E13 | archive 指引 5a8a96b^ 路径错误 | `scripts/archive/README.md` 改 scripts/exp/{run_exp1,run_exp7}_batch.py 并 git 核验 | 只读路径/依赖核验 |
| V1 | lint/type 基线用中途提交 | 以 8f94562 重跑基线并清零 new-only | §2.6、`_b3work/r1fix/{implementation-base,ruff-base-8f94562.json,mypy-base-8f94562.txt}` |
| V2 | 右 stage3 事实误写、安全未独立核验 | §3.4 独立 3 次复跑（TCP/禁止接触/确定性/失败原因） | `v2_safety_check.py`、`v2_safety_check.json` |

## 附录 B：R2 集中审查 8 项修复（本批；回执见任务记录 `reports/R2-fix-handover.md`）

R2 审查（`review.md` R2 表）8 项 open：R2-M1/M2/M3/A1/E1/E2/V1/V2。本批修复涉及求解器诊断/候选事实、正则化重试预算与停止条件、身份声明、V12 直连准备、lint 与文档（会改变 regularization retry 的实际行为），不改权重/目标数学、不改冻结命中/安全断言、不 skip/xfail。逐项要求与回执落点：

| ID | 问题（R2） | 本批落点（回执） | 证据 |
|---|---|---|---|
| R2-M1 | C++ 丢弃有限未下降候选成本、`candidate_cost` 回填旧基线、无 limits 时误报 `constraint_stalled`（`src/cpp/solver_cpp.py:853–868/1143–1162/1190–1197/526–531/438–457`） | C++ 候选事实与诊断语义修复；回执见 `reports/R2-fix-handover.md` | `tests/test_solver_cpp_diagnostics.py`、`test_solver_numerical_contract.py` |
| R2-M2 | 正则化重试消耗优化预算（`src/cpp/solver_cpp.py:1097–1107`） | 预算记账/重试语义修复：重试不消耗优化预算、停止条件与有限退出参数校验；回执见 `reports/R2-fix-handover.md` | 同上专项测试 |
| R2-M3 | Python 无可用计划时 `budget3` 误报 `search_stalled`（`src/ilqt/solver.py:1106–1116/1177–1179`） | 终止原因语义修复；回执见 `reports/R2-fix-handover.md` | `test_solver_numerical_contract.py`、`test_solver_backend_selection.py` |
| R2-A1 | 同一 `ResolvedV12Config` 的 V12 直连 MPCController 用 50000/200（应 2× 镜像 100000/400；`src/sim/episode/assembly.py:107–117`） | V12→MPCConfig 转换边界不再下传 `Q_p/Q_v` 兼容镜像（已由 `resolution._finalize` ×2 吸收进 `Q_p_base/Q_v_base`），消除双链路终端权重分叉；正常 V12 episode 不受影响；回执见 `reports/R2-fix-handover.md` | `tests/test_r2_a1_terminal_weights.py`、`tests/test_v12_config.py` |
| R2-E1 | 实例身份漏 qdot 有效阈值（`ratio*qdot_max`）与公开 `ControlDifferencePenalty` 各向异性权重/已知导数方法 | 身份声明补齐；回执见 `reports/R2-fix-handover.md` | `tests/test_objective_reporting.py` |
| R2-E2 | `scripts/archive/README.md` 把会真实批量启动的命令误述为“只验证路径” | 归档 README 拆分为“只读路径/依赖检查”与“真正重跑批量实验（标注 220/5000 任务与 ProcessPoolExecutor）”两组；见 §5 | `tests/test_script_legacy_entries.py`、文档审查 |
| R2-V1 | ruff 相对 `8f94562` 新增 3 条（`src/ilqt/async_replanner.py:33` UP035、`tests/test_multi_robot_mpc.py:1118/1152` PLR0402） | 3 条 ruff 修复；最终数值 `8f94562 base 1969 → head 1920（(file,code,message) new-only=0，removed=49）` | §2.6、证据索引 §6 |
| R2-V2 | 正式报告互斥结论、旧脚本/`cost_breakdown` 错误、证据索引不足 | 本报告重写为单一当前结论（§0/§3）、E11 与 `cost_breakdown` 更正（§5/§2.2）、新建证据索引 `docs/experiments/evidence/objective-refactor-v1/README.md` | 本报告与证据索引 |

说明：附录 A/B 为实现与证据映射记录；A 类实施证据以最终受测 `a4a859c`（tree `ca35069`）的全量/静态结果为准（R2 历史身份 `5153555`/`28353dd0` 的数值另见 §2.6），独立审查裁决以任务记录为准。B 类 6 条旧冻结差异保持冻结期望不变，逐 ID 见 §3.1；R1 后 A/B 效果变化与 passive/safety_stop 风险见 §3.2/§3.6/§6。
