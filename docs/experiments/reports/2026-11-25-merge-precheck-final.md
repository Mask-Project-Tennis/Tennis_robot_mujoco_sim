# 合并预检最终修复包工程报告（merge-precheck-final-v1）

- 日期：2026-11-25（Asia/Shanghai；本报告只采用最终版本 Linux 日志中的数字）
- 任务：`merge-precheck-final-v1`（2026-11-24 合并预检遗留收口：六工作包 WP1–WP6，批次 B1=S0–S4、B2=S5–S9）
- 固定基点：`a53150e3e7fe301bbb82b10262e3e52edee6c3bf`（main 祖先）
- 分支与工作树：`merge-precheck-final-v1`；`.worktrees/merge-precheck-final-v1`
- 作者/提交者：`Nothing-ray <63157032+Nothing-ray@users.noreply.github.com>`
- 状态（2026-11-26）：**Linux 软件范围完成，已形成相对固定基点的单个候选提交；未合 main、未推送远端。原生 Windows：`user-deferred / pending-native`（未完成、未宣称跨平台通过）**——2026-11-25 用户明确答复“有，不过现在先不用管，我会自己找 Windows 完成测试。”计划 revision 4 与当晚队列规则据此允许 Linux 范围完成必要验证与全部既定审查后继续自动验收/本地合并，不再等待 Windows 机器；审查、合并与清理记录维护在任务工作流记录中，不写入本报告。
- 任务记录（不随仓库分发）：`/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/merge-precheck-final-v1/`；逐切片报告与 evidence 见 §7。

## 1. 结论摘要

- 六工作包在 Linux x86_64 + 真实 Python FD 仿真范围内完成：进程合同（WP1）、执行步/终止事实/产物一致性（WP2）、生命周期与加载错误（WP3）、右臂与左臂 current-geometry active 固定案例（WP4/WP5）、文档与全量验收准备（WP6）。
- 最终功能/测试内容（候选树的非文档部分）通过：
  - 全量 `pytest tests/ -q -ra`：**5501 passed, 9 skipped, 1322 warnings in 1037.71 s，exit 0**（无 fail/error；最终候选代码/测试/配置内容上复跑）；
  - T0 两个 node passed，四个 T0 NPZ 的 SHA256 与基点一致（未重生成）；
  - `ruff check src/ tests/ scripts/` 与 `mypy src/` 相对固定基点为 **0 新增诊断**（ruff 基点 2031 → 当前 2030：0 新增并净减少 1 条 F401（`tests/test_actuator_modes.py` 未使用导入；F841 属 GLM 轮中间候选比较口径，不是本项净差）；mypy `src/` 224 errors / 65 files 与基点一致）；
  - R1D 右/左 stage3 固定案例三次同进程逐位一致（NPZ 全数组、JSON 去计时字段、门禁报告）；
  - V12 torque/position active 冻结案例继续通过（3 passed）。
- 唯一未完成项是**原生 Windows 平台验证**，状态 `user-deferred / pending-native`：本轮未在原生 Windows 运行，未用 Wine/mock/替身冒充，不填 Linux 值到 Windows 冻结项，不为通过而添加 skip 或放宽判据。可执行清单见 §5 与 `.workflow/merge-precheck-final-v1/reports/S8-native-windows.md` §12。
- 未做（2026-11-26）：未合 main、未推送远端；实现侧未调用 GLM，未清理任务分支与工作树；审查/合并/清理记录维护在任务工作流记录中。

## 2. 范围与边界

### 2.1 本轮范围

- WP1 进程合同：Windows 作业对象/握手/清理契约、缺解释器两层失败关闭、超时/取消完成记录、协议常量守护、测试平台注入方式与注释口径。
- WP2 执行与产物：X 墙锁存与 post-hit 停止步记录、预取消零规划零步、记录帧数保存前校验、执行 hooks 收敛、结果/CLI/worker 的安全与终止事实传播、prepare 早退结构化失败、零步 prepare 超时的调度层分类。
- WP3 生命周期：真机脚本异常安全清理、MPCController 重启状态重置、MuJoCo `FatalError` 包装、C++ 专项缺失显式失败并保留纯 Python 回退、删除指定历史基线测试。
- WP4/WP5：右臂与左臂在**当前几何/底座/全尺寸拍**下重新建立 active 固定案例，冻结配置与断言，记录关节裕度事实。
- WP6：文档口径与 API 变化披露、T0 平台回放证据、历史数字勘误、全量验收与合并准备。

### 2.2 不在本轮范围（不得声称完成）

- 原生 Windows 平台验收（用户后验；见 §5）。
- 真机连接/上电/DDS、长时间 campaign、旧调参实验。
- 远端推送、改写既有问题提交历史、删除用户文件或事故资料。
- `assemble_episode` 对 `hit_info=None` 不完整准备对象的可选产品侧 fail-fast 守卫：未获新范围，**未实施**；生产入口 `src/sim/episode/execution.py` 已在装配前将该情形处理为不可达结果，测试侧已用固定种子 + `hit_info` 断言消除不确定性。

## 3. 功能与行为变更（按工作包）

### 3.1 WP1 进程合同（`scripts/exp/episode_process.py`、`scripts/exp/README.md`、两份进程测试）

- Windows 错误工厂保留 `code` 并在消息中含 API 名（`CreateJobObjectW`/`SetInformationJobObject`/`OpenProcess`/`AssignProcessToJobObject` 等）；Linux 注入证明透传，原生文案待验。
- 缺 `sys.executable` 时：内部 helper 抛 `OSError`，外层返回 `ProcessOutcome(exit_code=None, timed_out=False, interrupted=False)` 且不调用 `Popen`；移除防御分支上的 pragma。
- 协议契约守护：`GO=b"G"`、`NO_GO=125`、`SPAWN_FAILED=127`、确认窗口 `5.0 s`；改任一常量测试即红。
- README 重写 T2 合同：KILL_ON_JOB_CLOSE 只原生验证的边界、125 的四种条件、5 s 契约、两类清理语义分开、未验证边界明示。
- 测试消除全局 `os.name` monkeypatch，平台通过显式参数注入；真实 worker 公开路径验证原子握手发布。

### 3.2 WP2 执行、结果与 CLI/worker（`src/sim/episode/*`、`src/ilqt/episode_runner.py`、`src/ilqt/components/sim_component.py`、`src/real/trajectory_recorder.py`、`scripts/rm65_mpc_v12.py`、`scripts/exp/_run_r1d_tuning_episode.py`）

- 生产装配路径首步 X 墙锁存时“执行步=记录帧=1”；recorder 回旧槽的变异会红。
- post-hit 每步物理 step 后执行与执行组件同一 X 墙判定；锁存即停、停止步恰记一次、不推回不补步、`safety_stop_count` 不重复累加；R1D 无墙不触发。
- `mpc.start` 前检查取消/超时：零规划、零物理步，不新增异步中断机制。
- `build_result` 在 `recorder.save` 前校验记录帧数与 `total_steps + post_hit_steps`；不一致抛含 observed/expected 的 `ValueError`，不落半份 NPZ。
- prepare 早退重算 `failure_reason`，传播 `evaluation_skipped_reason`/`safety_stop_count`；取消+安全并存时安全原因优先；worker 超时完成记录保留 `execution_outcome`/`execution_stop_reason`/`safety_evidence`，`safe_complete_success=False`。
- 两个 CLI 在未形成合法轨迹的 prepare 取消/超时只写结构化 attempt 失败、非零退出、不调 v2 writer、不打印占位 `__RESULT__`；batch parser 不当 miss。
- 零步 prepare 超时：worker 写 `status="timeout"` 完成记录并以非零退出；调度层 `resolve_attempt_outcome` 对“有效 completion 且 status=timeout + 非零退出”分类为 `timeout/validated`，同时保留实际 `exit_code`。
- payload/最终磁盘产物：`build_episode_payload` 透传 `safety_stop_count`、`evaluation_skipped_reason`（存在才写、缺失不写、不伪造）；真实 `write_episode_artifacts` 落盘测试覆盖。

### 3.3 WP3 生命周期与加载错误

- `scripts/run_real_robot.py`：启动中途/循环异常的安全清理恰一次、不掩盖原始异常、正常 metrics 可输出、不改变重复 start 拒绝合同；仅 fake/mock，不连设备。
- `MPCController`：同一实例 `start→stop→start` 重置规划失败/错误/上次计划/refine/异步短前缀等回合状态；运行时重复 start 仍拒绝且不破坏当前回合。
- `src/utils/mujoco_loader.py`：`mujoco.FatalError` 链式转 `RuntimeError`，清缓存失败时后续加载不发生。
- C++ 专用测试：缺扩展由静默 skip 改为明确 fail（含 `python setup.py build_ext --inplace` 提示）；扩展存在时通过；纯 Python 回退用例保留。
- 删除指定 MC-42 RM65 seed42 历史基线测试及仅其使用的辅助/常量；四个 T0 NPZ 未动。

### 3.4 WP4/WP5 固定案例（右臂、左臂）

- 右臂：`configs/r1d_sim_right.yaml`、`configs/robots/r1d_sim_runtime_right.yaml`、`configs/scenarios/r1d_stage3_reachable.yaml`、`tests/test_r1d_closed_loop.py`、`src/sim/r1d_runner.py` 失败汇总顺序。冻结案例：真实 Python FD、active 物理接触、`hit.step=209`、`time_s=1.045`、`racket_face_speed=1.1019603124783244 m/s`（>0.3）、`total_steps=safe_steps=222`、`mpc_done=true`、`failure_reason=null`、`max_tcp_speed=1.7861668123099168≤1.8`、禁止接触 0 帧；三次同进程逐位一致（NPZ SHA256 `a882465a…b0050`）。最小关节裕度记录 2.9345089463856064°（right_wrist_pitch_joint，step 222，Linux x86_64，仅事实记录，不设通用保证）。
- 左臂：`configs/r1d_sim_left.yaml`、`configs/robots/r1d_sim_runtime_left.yaml`、新增 `configs/scenarios/r1d_stage3_left_reachable.yaml`、`tests/test_r1d_closed_loop.py`、`tests/test_multi_robot_mpc.py`（2 个 node 的授权最小修改）。冻结案例：active、`hit.step=93`、`time_s=0.465`、`racket_face_speed=0.6901880178604857 m/s`、`total_steps=safe_steps=101`、`mpc_done=true`、`failure_reason=null`、`max_tcp_speed=0.9549870018020631≤1.2`、禁止接触 0 帧；三次逐位一致（NPZ SHA256 `d372ed91…bd0f`）。最小关节裕度 21.251196955220866°（left_wrist_pitch_joint，step 0）。
- 两臂数值均为 **provisional 仿真值**，只在 Linux x86_64 + Python FD 本机成立；Windows 未复验，不得代填或外推。旧 step 89/0.574 m/s/1.21° 等记录为未核实历史口径，不构成当前保证。

### 3.5 WP6 文档与证据

- 更新 `AGENTS.md`、`src/README.md`、`src/real/README.md`、`src/sim/episode/README.md`、`scripts/README.md`、`docs/r1d_v12_usage.md`、`docs/experiments/README.md`、`docs/experiments/reports/2026-11-24-r1d-sim-integrity.md`、`tests/fixtures/t0_baselines/{README.md,manifest.json}`、`tests/test_episode_assessment_compat.py`。
- 披露行为/API 变化（如 `EpisodeAssembly.hooks` 删除、hooks 2→3 元组与第 6 槽、`check_x_wall_stop`、loader 对 `mujoco.FatalError` 链式转 `RuntimeError`、early-stop 接口、post-hit `tcp_pos` 的 T0 冻结时序语义）；修正 refine/JT 语义与本地合并状态；历史数字采用追加勘误。
- T0 README/manifest 增加 `linux-x86_64` 回放记录；明确历史来源路径不是复现前提。

## 4. 验收证据

> 本节及后文引用的 `evidence/...`、`reports/S*.md` 均指任务记录
> `/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/merge-precheck-final-v1/` 下的过程证据与分片报告
> （不随仓库分发）；仓库内长期文档见 §7。

### 4.1 环境

Linux `lasm-workstation` 6.8.0-138-generic x86_64（Ubuntu 22.04.1）；Python 3.11.16（miniforge `mujoco_tennis`）；mujoco 3.9.0；numpy 2.4.6；pytest 9.1.1；工作树内 `python setup.py build_ext --inplace` 构建 C++ 扩展；`LD_LIBRARY_PATH` 指向 mujoco 包目录；`EPISODE_ASSESSMENT_LEGACY_BASE=.worktrees/r1d-sim-integrity-history`（legacy `e8416ef0…`）。

### 4.2 最终验证矩阵（Linux 软件范围）

| 项 | 结果 | 证据 |
|---|---|---|
| 全量 `pytest tests/ -q -ra` | 5501 passed / 9 skipped / 1322 warnings / 1037.71 s / exit 0 | `evidence/c2-full-suite.log` |
| T0 两个 node + 四 NPZ SHA256 | 2 passed；position `9c92ef64…d91f9e`、torque `6f559444…e77e3826` 未变 | `evidence/S9-t0-sha-final.txt` |
| R1D closed-loop 与 runner summary | 9 passed（右/左固定案例三次一致） | `evidence/lead-S5-verify.log`、`evidence/lead-S6-verify.log` |
| V12 acceptance | 3 passed | `evidence/lead-S9-prep-v12.log` |
| 两份进程测试 | 96 passed / 2 skipped（2 skip 为原生 Windows Job 语义） | `evidence/lead-S8-verify.log` |
| 静态检查（相对基点） | ruff 2031→2030（0 新增，净减少 1 条 F401；非 F841）、mypy src/ 224/65=224/65、三文件 mypy 97→88 | `evidence/glm-fix-ruff.log`、`evidence/glm-fix-mypy.log`、`evidence/S9-mypy-3files-current.log` |
| MC-20 安全×取消/超时矩阵 | 17 组合证据，30 passed | `evidence/S9-mc20-matrix.md`、`evidence/S9-mc20-matrix.log` |
| 真实 payload 落盘 | schema `v12_episode_v2`，顶层键与 metrics 一致、缺失键不伪造 | `evidence/S9-real-payload-disk.log`、`evidence/S9-real-payload-disk-summary.json` |

### 4.3 测试增删与 skip

- 收集数量：基点 5427 → 最终候选 5509（新增 88 / 删除 6，净增 82；5427−6+88=5509）。6 个删除 node 均为计划内：MC-42 指定删除 1 条、MC-38 左弱断言替换 1 条、S1 更名/合并 2 条、握手用例迁移共享辅助 2 条；逐条见 `evidence/S9-nodes-removed.txt`。相对首版候选（5491），2026-11-26 审查修复批次新增 10 个 node（8 个真实端到端安全停止×取消/超时组合 + 2 个 R1D 摘要规划异常）；Codex 第 1 轮返修批次再新增 4 个 node（1 个真实恢复段取消端到端 + 3 个 worker prepare 早退→resolver 真实链路）；Codex 第 2 轮返修批次再新增 4 个 node（真实恢复段安全×取消/超时同边界端到端：滤波拒绝与执行侧安全停止各 2 例）。
- 9 个 skip 均为环境/平台原因并逐条登记（无 unitree_sdk2py、无 offscreen GL、无 xelatex、Windows 盘符/多盘、无旧 paper 统计 JSON、原生 Windows Job 语义 ×2）；无新增 skip/xfail，无放宽判据。
- 全量首轮曾出现 1 次偶发失败（`test_production_assembly_cancel_after_stop_step_records_one_frame`）：根因为生产默认 `seed=None` 下测试偶发抽到“无击打点”准备结果（`seed=130` 可确定复现，0 步回合）；产品路径无缺陷，测试改为固定种子并 `hit_info` fail-fast 后连续 3 次通过，最终全量通过。证据：`evidence/S9-rng-flake.log`、`evidence/S9-xwall-repeat.log`。

### 4.4 候选提交与 tree 映射

- 分支相对固定基点只保留**单个候选提交**（父提交 = 基点；不重写既有历史）。精确 SHA/tree/diff/身份与原始候选审计副本见任务记录 `reports/S9-integrated-delivery.md` §3.1 与 `evidence/S9-candidate-meta*.txt`。
- 全量测试与静态检查在候选的**代码/测试/配置内容**上执行（全量 5501 passed / 9 skipped / exit 0；收集 5509）；相对上一版复审树，代码/测试部分另含 2026-11-26 三轮审查修复的文件（GLM 轮：`src/sim/r1d_runner.py`、`tests/test_facade_cancellation.py`、`tests/test_r1d_runner_summary.py`、`tests/test_results_status_propagation.py`；Codex 第 1 轮：`src/sim/artifacts/serialization.py`、`scripts/rm65_mpc_v12.py`、`scripts/exp/_run_r1d_tuning_episode.py`、`tests/test_cli_failure_lifecycle.py`、`tests/test_episode_safety_evidence.py`、`tests/test_r1d_tuning_worker_numerical.py`、`tests/test_rm65_cli_status_exit.py` 及同批文档/配置注释；Codex 第 2 轮：`src/sim/episode/assessment/recovery.py`、`src/sim/episode/execution.py`、`tests/test_facade_cancellation.py` 的恢复段安全×取消/超时同边界 4 例，`AGENTS.md`、`src/robot/README.md`、`src/sim/episode/README.md` 口径同步），文档部分为正式报告与 README 索引行的数字/口径修订；最终候选提交的精确 SHA/tree 记录在任务工作流，不写入本报告。

## 5. 平台边界：原生 Windows（`user-deferred / pending-native`，不是完成）

- 事实：本实现环境为 Linux；`/mnt/c`、`wine`、`powershell` 均不存在，本轮未在原生 Windows 运行任何测试。按合同禁止用 Wine/mock/替身冒充原生。
- 用户后验：2026-11-25 用户答复“有，不过现在先不用管，我会自己找 Windows 完成测试。”计划 revision 4 与队列规则据此把 S8 记 `user-deferred / pending-native`，据此允许 Linux 范围完成后继续既定审查与合并流程（记录维护在任务工作流），不等待 Windows；自动验收仅针对本轮 Linux 软件范围，不表示 Windows 或实机验收通过。
- 本轮**不做**：不为通过添加 Windows skip、不放宽 `abs` 判据、不把 Linux 冻结值填到 Windows 平台记录、不实现新的 Windows 平台机制。

### 5.1 待用户执行的准确清单（原样保留，供原生复测与冻结）

完整命令、输入与回填要求见任务记录（不随仓库分发）`.workflow/merge-precheck-final-v1/reports/S8-native-windows.md` §12（含 PowerShell 片段）。要点：

**A. 进程/平台（MC-23/26/49/52）**

1. 两文件主验收：`python -m pytest tests/test_r1d_tuning_process_cleanup.py tests/test_r1d_tuning_process_lifecycle.py -q -ra`；静态预期 `62 passed, 36 skipped`（36 skip 必须全部来自平台 marker；任何其它理由或 fail 记录 node + traceback）。
2. 两条 native-only node：`python -m pytest tests/test_r1d_tuning_process_cleanup.py -q -k "native_windows"`，预期 2 passed（`test_native_windows_real_job_reaps_target_on_timeout`、`test_native_windows_real_job_cancel_before_go_never_starts_target`；行号以当前候选 collect 为准）。
3. MC-52 原生 `WinError` 文案：按 S8 §12.3 执行；期望 `str(exc)` 含 API 名与 `87`，并保留 `winerror` 属性。
4. 退出码矩阵 0/7/125/127/`0xC0000005`：按 S8 §12.4 执行，记录闸门返回值位模式，不用 Linux 推导值代替。
5. non-UTF-8 locale 下 `-I` stderr 编码（§12.5）、venv launcher（§12.6）。
6. MC-49 协调器强杀后 `KILL_ON_JOB_CLOSE` 释放整树：按 S8 §12.7 脚本与判据执行；仓库当前无可复现测试，必须原生。
7. T0 Windows 逐位基线：`windows-amd64` fixture 未入库，`pytest ... -k "matches_t0_baseline"` 预期 2 skipped。**skip ≠ 通过**；是否生成 Windows fixture 需另立任务与裁决。

**B. MC-08 Windows 固定案例冻结值**

- `python -m pytest tests/test_r1d_v12_acceptance.py -q -ra`：3 个 node 用 `configs/scenarios/r1d_v12_active.yaml` 的 `expected_by_platform.windows-amd64` 记录按 `abs=1e-12` 比对（torque：step 259/total 270/face 1.7893074935443316/contact_distance -0.007511913687315908；position：step 255/total 318/face 0.8411927736480601/contact_distance -0.00543653547638882）。
- 若 fail：记录实际 `face_speed/contact_distance/step/total_steps` 与 traceback；**不得修改 yaml 代填**，交维护者裁决。

**C. R1D 固定案例平台重标（`tests/test_r1d_closed_loop.py`，S5/S6 已预告）**

- `python -m pytest tests/test_r1d_closed_loop.py -q -ra`。该文件当前无平台门禁，含 Linux 冻结断言：
  - `test_right_fixed_case_safety_and_deterministic`：`hit.step=209`、`racket_face_speed=1.1019603124783244`、`total_steps=222`（1e-9 或更严）→ 原生预计 fail；
  - `test_left_fixed_case_safety_and_deterministic`：`hit.step=93`、`racket_face_speed=0.6901880178604857`、`total_steps=101`（1e-9）→ 原生预计 fail；
  - `test_fixed_scenario_contract`、`test_left_fixed_scenario_contract`、`test_left_production_short_episode_constructs_artifacts`：为配置/结构/链路检查，预期平台无关，但以原生实测为准。
- S8 报告在较早提交 `2604a62` 上曾静态预计 4 条严格 node fail；当前候选的实际冻结断言位于上述两个物理案例 node，最终以用户原生 `collect`/`run` 结果为准——本轮**不预写**原生结论、不替用户冻结新值。
- 用户原生复测后：把实测值、失败 node、平台/版本/编译环境回填 S8 报告或本报告附录，并由维护者决定平台门禁或 Windows 冻结值的更新归属。

## 6. 已知限制、风险与事实边界

1. 原生 Windows 全部项 `user-deferred / pending-native`；不得引用本报告称跨平台或实机通过。实机门槛、安全边界未被本流程降低。
2. 左右固定案例与关节裕度只在 Linux x86_64 + Python FD 本机成立，为 provisional 仿真事实，不得外推到 Windows/default/真机，也不构成通用关节裕度保证。
3. MC-20 的矩阵证据覆盖组合触发条件与结果/payload 单源；真实物理禁止接触 e2e 不自动证明所有超时/取消组合，边界已在任务记录中声明。
4. post-hit 的 `tcp_pos` 在停止步沿用前一物理步运动学（T0 冻结语义）是既有记录口径；停止判定使用刷新后运动学、停止步恰记一次、不推回不补步；诊断说明见任务记录 `evidence/S9-posthit-timing-note.md`，不为对齐旧数字重生成基线。
5. 历史数字（如 2026-11-18 的 step 89/0.574 m/s/1.21°、2026-11-16 的 step 90）为未核实历史口径，文档已追加勘误；不构成本次复测结论。
6. 本报告不内嵌候选提交 SHA（避免自引用）；以任务记录 `reports/S9-integrated-delivery.md` §3.1 与 `evidence/S9-candidate-meta*.txt` 为准，原始候选审计副本另存。

## 7. 证据与产物索引

- 任务记录（不随仓库分发）：`.workflow/merge-precheck-final-v1/`
  - 逐切片报告：`reports/S0-environment.md`、`B1-summary.md`、`S1-process-contract.md`、`S2-execution-contract.md`、`S3-result-contract.md`、`S4-lifecycle.md`、`S5-right-calibration.md`、`S6-left-calibration.md`、`S7-docs.md`、`S8-native-windows.md`、`S9-integrated-delivery.md`
  - 证据：`evidence/`（全量/定向测试日志、静态对照、固定案例三次确定性、门禁报告、payload 落盘、MC-20 矩阵、用户文件备份与哈希、候选 diff/元数据）
- 仓库内正式文档：本报告、`docs/experiments/README.md` 索引行、`AGENTS.md` 与模块/脚本 README、`docs/r1d_v12_usage.md`、`docs/experiments/reports/2026-11-24-r1d-sim-integrity.md` 勘误。
- 用户文件保全：主工作区 12 项用户未提交文件在本轮保持只读；与候选重叠的 4 个文件已字节备份并 `sha256sum -c` 校验（备份与哈希在任务记录 `evidence/S9-user-overlap-backup*`）。

## 8. 后续流程（已授权队列）

1. 后续审查、修复、本地合并与清理记录维护在任务工作流记录（`.workflow/merge-precheck-final-v1/`）中，不写入本报告或仓库文档；截至本报告日期仍为**未合 main、未推送远端**。
2. 原生 Windows 与真机范围保持 `user-deferred / pending-native`：本轮不宣称通过，待用户按任务工作流中的待验清单在原生环境执行并回填。
3. 用户原生 Windows 复测不阻塞上述 Linux 软件范围流程；复测结果按 §5 回填后，另行决定 Windows 冻结值与平台门禁归属。
