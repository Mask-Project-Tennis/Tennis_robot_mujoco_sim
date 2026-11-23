# RM-65 MPC+iLQR 核心机制详解

> 本文说明 **MPC 外循环 + iLQR 内循环 + Tube 鲁棒代价** 的核心机制，供修改算法、
> 阅读实验结论和撰写论文时引用。
>
> - **现行实现**：`src/ilqt/`（V12 生产管线，入口 `scripts/rm65_mpc_v12.py`）。
>   模块索引见 [src/ilqt/README.md](../src/ilqt/README.md)，端到端架构见
>   [架构与算法详解](architecture_and_algorithm.md)。
> - **历史参考**：`scripts/rm65_mpc_ilqr_5_5.py` 是 Tube/iLQR 基线工具脚本，
>   本文旧版曾以它为口径。凡旧脚本与 `src/` 不同的数值，本文以「旧 `5_5` 脚本」
>   标注，不作为现行默认值；现行默认值以源码与 `configs/*.yaml` 为准。
> - 本文的公式/参数均可在括号内的源码位置复核；实验数字必须引用带日期的报告。

---

## 一、三层框架

### 1.1 MPC 外循环

- 每个 `replan_interval` 步重规划一次。`--serve-box` 命令下 V12 自动参数为
  `replan_interval=20`、`fixed_horizon=120`、`max_iter_per_plan=10`、
  `first_plan_iters=30`、`near_plan_iters=5`（`scripts/rm65_mpc_v12.py` 的 serve-box
  自动参数段；否则 V12 字面量缺省为 30/40/5/15/20，见
  `src/sim/configuration/defaults.py`）。
- 阶段由 `src/ilqt/strategies/phase_schedule.py::DefaultPhaseSchedule` 划分：
  `k_hit > far_threshold(=50)` 为 `far`，`k_hit > near_threshold` 为 `mid`，否则 `near`。
  `near_threshold` 缺省为 `None`，由候选击打步派生后写回（`src/sim/episode/preparation.py`，
  `src/sim/configuration/resolution.py` 标记 `deferred(k_hit)`）。
- 远段（`k_hit > far_threshold` 且非首次规划）只做雅可比转置（JT）初始控制、不调用 iLQR；
  近段/中段启用 iLQR，迭代数按 `first_plan_iters / near_plan_iters / max_iter_per_plan`
  分派（`src/ilqt/replan_core.py` 的迭代策略段）。决策结果记录在 `PlanResult.iters_plan`。
- 每步输出 `MPCStepResult`（`src/ilqt/mpc_controller.py`），由 `EpisodeRunner` 交给
  安全检查与执行组件。

### 1.2 iLQR 内循环

- 后向传递：Riccati 递推，从终端时刻到初始时刻计算增益 `K_k, k_k`
  （`src/ilqt/utils.py` / C++ `backward_pass`）。
- 前向传递：用线搜索更新轨迹和控制序列（`forward_pass_with_linesearch`）；
  但 MPC 的 `solve_few_iters` 默认 `skip_linesearch=True`，此时固定
  `alpha=0.5` 走 `forward_pass_single`（`src/ilqt/solver.py`）。
- 线性二次子问题在 Gauss-Newton 近似下求解；约束检查失败时按硬约束拒绝并
  记录 `success=False`（连续失败会提前退出，见 `src/ilqt/solver.py`）。

### 1.3 Tube 鲁棒层

- 候选击球窗口以 `best_k` 为中心，半宽 `window_half_ms` 默认 50 ms
  （`TubeConfig`，`src/ilqt/tube_types.py`）。
- 空间走廊代价**不绑定时间-空间对应**：走廊内零代价，只惩罚垂直于球轨迹线的偏离。
  现行 v8 轻量版只保留位置 hinge（详见第三节）。
- 窗口内多个候选的终端代价用 softmin 聚合，速度/法向对齐由终端代价承担。

---

## 二、代价函数

### 2.1 终端代价（`TerminalHitTerm`，G-047）

源码：`src/ilqt/cost_terms.py::TerminalHitTerm`（docstring 与 `terminal_cost` 实现）。
数学形式与文档一致：

```
l_terminal(x) = ½·‖p_ee(x) - p_hit‖²_{Q_p}
              + ½·‖v_ee(x) - v_hit‖²_{Q_v}
              + ½·Q_n·‖n_racket - n_des‖²
```

- `p_ee` 为末端位置，`p_hit` 为期望击打点；`v_ee` 为末端速度，`v_hit` 为期望击打速度；
  `n_racket`/`n_des` 为拍面实际/期望法向量。
- `Q_n = normal_weight`，默认 **5×10⁵**（`MPCConfig.normal_weight`，由
  `src/sim/configuration/defaults.py` 的 `normal_weight=500000.0` 覆盖）；`Q_n=0`
  或 `n_des=None` 时法向项禁用（源码条件分支）。
- 一阶/二阶项用 Gauss-Newton 近似：位置/速度用末端位置雅可比 `J_p`（6×NQ 中取
  线速度 3 行），法向用 `J_n = skew(-n)·J_ω`（`J_ω` 为角速度雅可比）。
- 终端权重基底：`Q_p_base = 2 × cost.Q_p`、`Q_v_base = 2 × cost.Q_v`
  （`src/sim/configuration/resolution.py` 的 V12 语义），默认
  `Q_p_base = diag(1.0×10⁵, 1.0×10⁵, 1.0×10⁵)`、`Q_v_base = diag(400, 400, 400)`。
  实际传入 `TerminalHitTerm` 的 `Q_p/Q_v` 还要乘 sigmoid 调度 scale（见 2.3）。

### 2.2 运行代价

现行生产代价由 `src/ilqt/cost.py::build_production_cost` 组装（`cost.py:517-560`），
活跃项为：

| 代价项 | 作用 | 配置键 |
|--------|------|--------|
| `ControlEffortTerm` | 控制力矩二次型 ½uᵀRu | `R` |
| `SmoothnessTerm` | 关节平滑 ½(Q_qdot·‖qdot‖² + Q_qddot·‖qdot/dt‖² + Q_du·‖Δu‖²) | `Q_qdot_base` / `Q_qddot_base` / `Q_du_base` |
| `QdotLimitTerm` | 关节速度越限软惩罚 | `Q_qdot_limit` |
| `TcpSoftTerm` | TCP 速度软惩罚（默认权重 0 禁用） | `Q_tcp_soft` |
| `TerminalHitTerm` | 终端击打代价 | `Q_p/Q_v/normal_weight` |

注：`JointLimitTerm`（`src/ilqt/cost_terms.py:665`）是存在的普通代价类，但
`build_production_cost`（`cost.py:517-578`）**未装配**它；生产路径的关节位置
硬限位由 `RobotLimits` 在求解/执行侧独立执行，不应把 `JointLimitTerm` 当作活跃代价项。

- 关节加速度项用 `qddot ≈ qdot/dt` 近似（`SmoothnessTerm` docstring），默认权重
  `Q_qdot=0.001`、`Q_qddot=0.0005`、`Q_du=0.001`（`configs/default.yaml` 的 `cost` 节）。
- 平滑项按 `stage_weights` 再乘 far/mid/near 系数：far=1.0、mid=2.0、near=0.0
  （near 段不压制挥拍，`configs/default.yaml`）。
- 因此「运行代价 = 控制力矩 + 关节加速度 + 控制变化率」的旧表述方向正确，但完整
  生产代价还包括关节速度软平滑、TCP 软惩罚、关节速度越限项与终端代价。

### 2.3 权重调度与 R 退火

- 位置/速度终端权重按当前末端-击打点位置误差做 **sigmoid 调度**
  （`src/ilqt/replan_core.py::do_replan` 内的 sigmoid 权重调度，`Q_p_scale/Q_v_scale`）：

  ```
  s = 1 / (1 + exp(-(pos_err - 0.10) / 0.03))
  Q_p_scale = Q_p_near + (Q_p_far - Q_p_near) * s
  Q_v_scale = Q_v_near + (Q_v_far - Q_v_near) * s
  ```

  V12 默认 `Q_p_far=5, Q_v_far=3, Q_p_near=8, Q_v_near=120`
  （`MPCConfig` / `defaults.py`）。即误差大时用 far 权重、误差小时用 near 权重。
  旧 `5_5` 脚本/旧文档写的是「pos_err>0.10 → (5,3)，<0.05 → (5,50)，中间线性插值」，
  属历史口径。
- **R 退火**（`src/ilqt/mpc_helpers.py::compute_r_schedule`）：
  `decay_start = ⌊steps_remaining·(1-decay_ratio)⌋`，末段 `ramp = 1 - linspace(0,1,L)`；
  RM65 上除关节 1 外 `R_j = base_R·ramp`，关节 1 为 `base_R·ramp^10`
  （`joint1_extra_decay=10.0`，`uniform_decay=False`）；R1D 绑定环境用
  `uniform_decay=True`（所有关节同一比例，无关节 1 特殊衰减）。
  V12 默认 `use_r_decay=True`、`r_decay_ratio=0.40`（`defaults.py`）；位置模式被强制
  关闭（`src/sim/configuration/resolution.py` 的 `position_mode_rule`）。
  `MPCConfig` dataclass 的字段缺省是 `use_r_decay=False`、`r_decay_ratio=0.40`，
  V12 解析会覆盖为 True；旧 `5_5` 脚本的 `--r-decay 0.35` 是独立 CLI。
- 随挥偏移：`p_follow = p_hit + follow_through_length · d_hat`
  （`replan_core.py` 决策段）。V12 的 `--hit-shift` 映射到 `follow_through_length`
  （`src/sim/configuration/overrides.py`），默认 0.0 → `p_follow = p_hit`；
  `configs/v5_active_hit.yaml` 的 0.5 m 是 V5 配置口径，仅在相应配置合并时生效。
  `--no-follow-through` 会把长度/步数/终端速度全部清零。

### 2.4 Tube 走廊代价（v8 轻量版，G-048）

源码：`src/ilqt/tube_cost.py::TubeHittingCostWrapper._compute_tube_cost_at_k`。

```
tube_cost_k = ½ · s_k · Q_p_tube · max(0, ‖P_⊥(p_ee - p_ball,ref)‖ - r_corridor)²
```

- `p_ball,ref = p_ball[best_k]` 是窗口内共享的参考球心（`tube_cost.py:146-148` 的
  `_p_ball_ref`，各候选 k 复用同一参考点；见 `:405-425` 的逐项计算），不是逐候选
  k 的 `p_ball,k`。
- `r_corridor = config.corridor_radius`（`src/ilqt/tube_types.py:48` 默认 0.12 m，
  可按配置调整）；常量 `TubeHittingCostWrapper.RACKET_RADIUS`（`tube_cost.py:59`）保留为标称半径，
  但运行时实际半径读取 `config.corridor_radius`。
- 走廊内（垂直偏离 ≤ `r_corridor`）**零代价**，对应甜区物理松弛；沿球轨迹线方向的
  超前/滞后**不惩罚**（不绑定时间-空间对应）。
- v8 重新设计后**不再在走廊项惩罚速度/法向**（源码 docstring 明说这些交给终端代价）；
  `TubeConfig` 里的 `Q_v_tube` / `Q_n_tube` 字段仍保留，但走廊实现只使用
  `Q_p_tube`（`tube_cost.py:88-89` 仅存字段，无消费点）。
- 历史版本（`scripts/archive/` 的 v6/v7/v10/`tube_constraint*`）曾实现
  「位置 hinge + 速度项 + 法向项」的**三项走廊代价**；现行 `src/ilqt` 不是三项，
  引用旧论文/旧文档时必须区分（见第七节勘误）。

### 2.5 Softmin 终端聚合（G-049）

- `TubeConfig.softmin_beta` 默认 **5.0**（`src/ilqt/tube_types.py`），
  `use_softmin_terminal=True`。
- 候选 i 的终端代价 `c_i = ½[‖p_ee-p_ball,i‖²_Qp + ‖v_ee-v_des,i‖²_Qv
  + Q_n‖n_rack-n_des,i‖²]`，聚合为
  `cost = -log(Σ w_i·exp(-β·c_i)) / β`（`tube_cost.py::terminal_cost`）。
- 速度方向与法向对齐**由终端承担，不在走廊项内**；softmin 让规划器可容忍时间不确定性
  地「选择」候选击球时刻。
- 消融变体：`TubeOnlyCost`（关闭 softmin）与 `SoftminOnlyCost`（清空走廊步），
  由 `ablation_mode` 选择。

---

## 三、iLQR 求解器与正则化（G-046）

- 入口：`src/ilqt/solver.py::ILQTSolver`（Python 参考实现）与
  `src/cpp/solver_cpp.py`（C++ 同类实现，同接口）；工厂 `build_solver` 按
  `backend="auto"|"python"|"cpp"` 选择。C++ 入口为
  `src/cpp/core_ext.cpp` 的 `linearize_analytical_batch` / `backward_pass` /
  `forward_pass_single` / `forward_pass_linesearch`。
- 求解器超参来自 `configs/default.yaml` 的 `ilqt` 节：
  `max_iter=300`、`tol=1e-4`、`horizon=80`、`mu_min=1e-6`、`mu_max=1e10`、
  `mu_init=0.01`、`delta_0=1.6`、`alpha_list=[1.0,0.5,0.25,0.1,0.05,0.01]`、
  `lin_eps=1e-6`。`MPCConfig.solver_config` 可覆盖（R1D 必须透传，RM65 保持缺省）。
- MPC 调用：`solve_few_iters(env, cost_fn, x0, U_init, max_iter=iters_plan,
  skip_linesearch=True, limits=..., use_fast_lin=...)`（`do_replan` 的求解器调用，
  参数以源码为准）。
  `skip_linesearch=True` → `forward_pass_single(alpha=0.5)`。
- 正则化：Levenberg-Marquardt 风格，`mu` 在 `[mu_min, mu_max]` 内按 `delta_0` 调整；
  迭代被硬约束拒绝时增大正则并重试，连续失败置 `success=False`。
- 终端/运行代价结构见第二节；求解器本身只消费 `CompositeCost` 提供的
  `cost/derivatives` 与 `RunningCost/TerminalCost/SmoothnessMixin` Protocol
  （`src/ilqt/components/protocols.py`）。

---

## 四、动力学线性化（G-057）

- 两种路径（`src/dynamics/linearize.py`）：
  - **解析线性化**（MPC 默认）：`mj_fullM` 求质量矩阵 `M`，`mj_rne(flq_acc=0)` 多次求
    `h = C·qdot + g(q)` 及其中心差分偏导 `H_q, H_qdot`，再按执行器模式组装
    `A_c, B_c`。**不是**直接对 `mj_jac` 做动力学线性化；末端雅可比是代价/FK 侧另取的。
  - **有限差分**（`linearize_dynamics`，中心差分 `eps=1e-5`）：开发初期路径，较慢但更鲁棒；
    仅旧 `5_5` 脚本实际消费 `--fd`（`use_analytical = not args.fd`）。V12 CLI 虽仍解析
    `--fd`（`scripts/rm65_mpc_v12.py`），但未传入求解器，开启前后均走解析线性化，不能
    用于对照实验。
- 连续/离散形式（`linearize_analytical` 的 docstring 与实现，`src/dynamics/linearize.py`）：

  ```
  力矩模式:      A_c = [[0, I], [-M⁻¹H_q, -M⁻¹H_qdot]],  B_c = [0; M⁻¹]
  位置+前馈:     A_c = [[0, I], [-M⁻¹diag(Kp), -M⁻¹diag(Kd)]],  B_c = [0; M⁻¹diag(Kp)]
  位置无前馈:    A_c 额外含 -M⁻¹H_q, -M⁻¹H_qdot 与 -M⁻¹Kp, -M⁻¹Kd 项
  A = I + A_c·dt,  B = B_c·dt
  ```

  即 `x_{k+1} ≈ f(x_k,u_k)` 的一阶展开 `δx_{k+1} = A_kδx_k + B_kδu_k`。
- 维度/环境约束：解析路径含 RM65 前缀布局假设（`M_full[:nv,:nv]`、`data.qpos[:nv]`），
  仅适用于 `RM65Env`/`PlanningEnv`；R1D 等非前缀环境由 `build_solver` 强制走有限差分
  （`is_cpp_kernel_compatible` 同源规则），不得静默使用解析路径。
- 旧文档「通过 `mj_jac` 和 `mj_rne` 计算雅可比和动力学偏导」的表述不准确：线性化只用
  `mj_fullM`/`mj_rne`/`mj_forward`，`mj_jac` 用于末端雅可比（FK 探针）而非 A/B 组装。

---

## 五、现行 MPC 主循环

- `MPCController.start(ball_pos, ball_vel, arm_state)`：方向策略给出
  `d_hat / v_hit_desired / d_follow`，构建 `ReplanState(is_first_plan=True)`，
  首次同步 `do_replan`，日志
  `REPLAN step=0 k_hit=... iters=... horizon=... t=...ms`。
- `MPCController.step(...)`：按 `ReplanMode` 同步/异步重规划；同步返回
  `MPCStepResult`，异步由 `AsyncReplanner` 双缓冲提交并在执行层取用
  （V12 默认 `async_mode=False`；R1D 开启异步时需要 `async_mode=True` 且由
  `planning_env_factory` 注入规划环境，`assemble_episode`（`src/sim/episode/assembly.py`）
  已为 R1D 注入 bundle 工厂；未注入时 `MPCController.__init__`
  （`src/ilqt/mpc_controller.py`）显式 `ValueError`，见
  `tests/test_r1d_async_replanner.py`）。
- `do_replan` 决策顺序（`src/ilqt/replan_core.py`）：
  1. 由当前球态搜索击打点，更新 `k_hit_new / p_hit_new / v_ball_hit_new / n_des_new`；
  2. 计算 `horizon_full = k_hit_new`、`horizon_plan = min(horizon_full, fixed_horizon)`；
  3. 远段（`k_hit_new > far_threshold` 且非首次）→ `iters_plan=0`、只返回 JT 控制，
     并令 `U_buffer = u_jt[:replan_interval]`、`U_prev` 沿用请求值；
  4. 计算 sigmoid 权重 scale 与迭代策略（首次/near/其他），选 warm-start：
     `U_prev` 长度 ≥ `horizon_full // 3` 时按 `horizon_full` 重采样并取前
     `horizon_plan` 步；否则用 JT 初始化（gain=30）或后摆模式的后摆轨迹
     （`do_replan` 的 warm-start 分支，`_jt_init_dispatch(..., gain=30.0)`）；
  5. `build_production_cost` 组装代价、设置 R 退火、构建候选窗口与 Tube 代价；
  6. `solve_few_iters` 求解；
  7. 成功则 `fix_joint5` 后更新 `U_prev`：`len(U_mpc) > replan_interval` 取
     `U_mpc[replan_interval:]`，否则取 `U_mpc[1:]`（短序列，`do_replan` 的
     `result.U_prev = U_mpc[...]` 分支）；
     失败则 JT fallback（gain=40），`U_buffer = u_jt[:replan_interval]`、`U_prev` 置空
     （`do_replan` 的 `_jt_init_dispatch(..., gain=40.0)` 分支）。
- 控制序列缓存 `U_buffer` 交给执行层，按阶段与可用长度分档（`buffer_interval =
  replan_interval`）：`len(U_mpc) ≥ 6×interval` 取 6×；`≥ 4×` 取 4×；
  `k_hit_new ≤ 30` 且 `≥ 2×` 取 2×；否则取 `min(len(U_mpc), interval)`
  （`do_replan` 的 `buffer_interval` 分档）。远段 JT 分支固定取 `replan_interval` 步。
  `U_prev` 作为下一次 warm-start，见第 4、7 条。
- 终止：`mpc_done`（击打/随挥完成）、`max_steps`、`no_ball`、`unsafe`
  （`EpisodeRunner.run` 的 `stop_reason`）。
- 旧 `5_5` 脚本的单步 10 步流程、`k_hit≤10` 解析碰撞窗口属于 **历史脚本口径**；
  现行 V12 的命中判定由 MuJoCo 真实接触与 `ContactEvent`（`components/sim_component.py`
  的 `_collect_contact_events`/`_is_ball_racket_contact`）+ `src/sim/hit_detection.py`
  完成。
- 但**解析反弹响应仍然存在**：首次命中后 `SimComponent` 的接触恢复分支调用
  `compute_rebound_velocity(..., e=0.8)`（定义在 `src/sim/replay.py`）并 `set_ball_vel`，
  用于驱动命中后的球速变化；因此不能把 `e=0.8` 反弹整体说成“已废弃/不是解析反弹”。

---

## 六、安全滤波（G-051 / G-052 / G-054 / G-055）

现行实现：`src/ilqt/components/predictive_safety.py::PredictiveSafetyFilter`
（实现 `SafetyComponent`），约束定义在 `src/ilqt/robot_limits.py::RobotLimits`。

### 6.1 两层 beta 递降

1. **X 平面墙层**：臂不越过身体中线，取 `x_wall_limit = -0.1`；按
   `beta = [1.0, 0.6, 0.3, 0.0]` 递降寻找可行控制，仍越界则交下一层。X 墙 body 名由
   `X_WALL_BODY_NAMES` 共享常量（RM65 适配器写入 `V12RobotBundle.x_wall.body_names`）
   提供；规划侧 `PredictiveSafetyFilter` 构造时校验缺名并显式 `ValueError`，执行侧
   `assemble_episode._resolve_body_ids` 只做名称→ID 映射、不校验缺失（当前 RM65 常量
   齐全，且规划侧滤波器先构造，不会静默放行越界）。
2. **关节/制动约束层**：按 `beta = [0.8, 0.6, 0.4, 0.2, 0.0]` 递降
   （该层不含 1.0，因为层 1 已在 beta=1 检查过关节）。
   力矩模式 `u_try = beta·u`；位置模式 `u_try = q + beta·(u - q)`（beta=0 保持当前角度）。
   每个候选交给 `RobotLimits.strict_braking_check`（`robot_limits.py:599`），
   实际检查项按源码为：
   - 关节位置 `q`：`q_lower/q_upper` 硬拒绝（`robot_limits.py:633-637`）；
   - 控制/力矩 `u`：仅力矩模式检查 `u_min/u_max`；位置模式下 `|u-q|` 是位置误差，
     不在此处当速度硬限（源码注释：运动安全由 qdot 检查与 forcerange 覆盖，
     `robot_limits.py:639-647`）；
   - 关节速度 `qdot`：制动感知——未超速时不接受新进入超速，已超速时必须减速
     （`robot_limits.py:652-668`）；
   - TCP 线速度：传入 `env` 且 `max_tcp_speed` 有限时检查（`robot_limits.py:671-678`）。
   关节加速度（qddot）**不在**该层：它只由 iLQR 前向传递中的
   `check_step_feasibility` 记录（`robot_limits.py:552-584`；调用点
   `src/ilqt/utils.py:187` / `:304`）。`qddot_hard_reject` 默认 `False`
   （`robot_limits.py:44`），`configs/` 无开启覆盖（`configs/default.yaml:92`
   显式为 false），故当前超限只记 `[QDDOT_AUDIT]` / `[QDDOT_WARN]` 日志，
   **不是已启用的硬限制**（Phase1 语义）。
3. 注入 `contact_checker`（R1D）时，每个候选终态还要验证无禁止接触；无注入（RM65 旧语义）
   跳过该验证。

> 安全滤波按执行路径分两层：**规划侧** `PredictiveSafetyFilter` 为 beta 递降 +
> 紧急制动（本节 6.1–6.3）；**RM65 仿真执行组件** `SimComponent` 在 POST-step 只做
> 执行层锁存：`x_wall_enabled` 且 `hard_x_body_ids` 非空时，检查
> `env.data.xpos[bid, 0] > x_wall_limit`，越界只写
> `execution_stop_reason="x_wall_violation"`，由 runner 下一步停止；
> **不做 PD 推回、也不做隐藏补步**（一次 `execute` 只推进一个 `dt`，C-003/C-008）。
> 阈值/开关来自 `V12RobotBundle.x_wall`（RM65 为世界系 `limit=-0.1`），装配见
> `assemble_episode`（`src/sim/episode/assembly.py`）；R1D 两参数缺省、完全跳过 X 墙，
> 由禁止接触检查承担。旧 V11 实现曾做 PD 推回，旧文档据此写成“规划滤波含 PD 推回”，
> 已按当前实现更正。

### 6.2 TCP 速度限制与 exp16 证据（G-052）

- 仿真默认 `max_tcp_speed = 1.8 m/s`（`configs/default.yaml` 的 `robot_limits` 节）。
- 真机部署用 `--limits-config configs/real_robot.yaml`，TCP 上限 1.0 m/s。
- exp16 重跑（200 seeds/配置，7 m/s，serve-box；共 400 runs）：
  **TCP 1.8 → 命中率 85.4%、拍面速度 1.48 m/s、pos_error 99.2 mm；
  TCP 1.0 → 命中率 36.4%、拍面速度 0.87 m/s、pos_error 110.9 mm**
  （原文括号计数为 168/199 与 72/198，但计数与百分比口径不相容；
  报告表格中真机 TCP 1.0 行的主动击球计数为 71/198、正文为 72/198，
  **口径待核实**。此处按历史记录引用，不代表当前复测结果）。
  即 TCP 1.0 把挥拍速度压到 0.87 m/s，命中率显著下降。
  详见 [2026-09-10 exp16 报告](experiments/reports/2026-09-10_exp16_v12_limits_rerun.md)（历史报告，未重算）。

### 6.3 终段豁免与紧急制动（G-054 / G-055）

- 豁免条件：`RobotLimits.strict_braking_check` 读取安全滤波器的
  `k_hit_remaining`，当 `k_hit_remaining ≤ terminal_exempt_steps` 时跳过
  qdot/TCP 检查、仅保留 q/u 检查（`robot_limits.py:649-650`）。
- 两个默认值须分开看：
  - `terminal_exempt_steps` 默认 **20**（`RobotLimits`，`robot_limits.py:46`；
    `from_config` 默认同为 20，`robot_limits.py:134`）；
  - `k_hit_remaining` 是 `PredictiveSafetyFilter` 的属性，初始化默认 **99**
    （`predictive_safety.py:179`），类 docstring 说明“由上层每拍更新”
    （`predictive_safety.py:97-100`）。API 支持按击球剩余步更新，但默认 99
    等于全程不豁免。
- 当前 V12 主路径**默认不逐步更新** `k_hit_remaining`：`PredictiveSafetyFilter`
  初始化默认 99（`predictive_safety.py:179`），普通 `assemble_episode`/R1D 装配
  （`src/sim/episode/assembly.py`、`src/sim/r1d_runner.py`）都不写入。唯一显式写入点
  是评价模式：`run_v12_episode`（`src/sim/episode/execution.py`）在
  `evaluation_protocol is not None` 时把它设为协议值，并要求
  `k_hit_remaining > terminal_exempt_steps`（D-002，评价全程禁止终段豁免；否则直接
  `ValueError`）。因此终段豁免在普通 V12 运行不是实际生效行为，只是 API/评价模式
  条件能力；本轮不建议为复测开启。
- 所有 beta 均失败时：
  - 力矩模式：施加阻尼力矩 `u = -20·qdot`；
  - 位置模式：保持当前关节角度（hold）。
  - RM65 旧语义把制动视为安全（`is_safe=True`）；注入 `contact_checker` 的 R1D 路径对
    未验证制动返回 `is_safe=False` 并停止回合。
- `PredictiveSafetyFilter.emergency_stop_count` 记录触发次数，供诊断/产物使用。

---

## 七、双模式执行器（G-056）

- **力矩模式（默认）**：`u = tau`，MuJoCo `motor`/`general` 执行器直接输出力矩；
  B 矩阵下半块 `dt·M⁻¹`（见第四节）。
- **位置模式（`--position-mode`）**：`u = q_desired`，MuJoCo `general` 执行器内部 PD
  `tau = Kp·(u - q) - Kd·qdot`；B 矩阵下半块 `dt·M⁻¹·diag(Kp)`，A 矩阵额外含
  `-M⁻¹Kp`、`-M⁻¹Kd` 项；开启前馈（`mujoco_utils.h` 的 qfrc 管理 / `configure_feedforward`）
  时 A 不再含重力/科氏项。
- 参数：`configs/default.yaml` 的 `actuator` 节：`mode="torque"`、`kp=[25.0]×6`、
  `kd=[2.0]×6`、`feedforward=true`（注释写明 exp12 最优 Kp=25/Kd_ratio=0.08）。
- 切换 API：环境的 `configure_actuator_mode("position", kp, kd)`（`PlanningEnv`/
  `RM65Env` 同签名；`PlanningEnv` 另支持 `configure_actuator_mode("torque")` 还原）。
  V12 由 `src/sim/v12_robot_adapter.py` 在装配阶段调用，规划/执行/回放环境同源。
- beta 语义差异：力矩模式缩放控制量 `beta·u`；位置模式在 `q` 与 `u` 之间插值
  `q + beta·(u - q)`，`beta=0` 即保持当前角度（安全滤波/前向传递共用）。
- 随挥：位置模式用 `env.solve_ik(p_des_follow)`；力矩模式用
  `J_pᵀ·(Kp·Δp - Kd·v_ee)`（`src/ilqt/strategies/follow_through.py`，kp/kd 默认
  200/20，可由 `MPCConfig.follow_kp/follow_kd` 覆盖）。
- 位置模式的 TCP 速度检查用 `step_from_state` 预测 + 位置插值限速（替代力矩模式的直接
  缩放），见 `robot_limits.py` 与 `predictive_safety.py`。

> 旧文档标题「Stage -1，已集成至 V11」是阶段性表述；V12 起该能力经
> `MPCConfig.is_position_mode` 与 `config.actuator_mode` 一等公民化，不再是补丁。

---

## 八、优化策略（G-065）

- **JT warm-start**：`u_k = J_pᵀ·(p_hit - p_ee)·gain·min(‖err‖, 0.5) - 2.0·qdot`
  （`src/ilqt/mpc_helpers.py::compute_jacobian_init_control`；远段 gain=60，
  其他 fallback gain=30/40）。显著优于零/常数力矩初值。
- **分阶段迭代**：far 段仅 JT（`iters_plan=0`，零 iLQR 开销）；near 段
  `near_plan_iters`；其他段 `max_iter_per_plan`；首次规划 `first_plan_iters`。
- **R 退火**：见 2.3；V12 默认 `r_decay_ratio=0.40`、关节 1 额外 10 次幂衰减
  （RM65），位置模式关闭。
- **后摆 warm-start**：五次多项式后摆轨迹 + PD 跟踪（`generate_backswing_warm_start`，
  `backswing_offset=-0.6`、`backswing_ratio=0.35`），仅 RM65（NQ=6）可用，绑定环境显式拒绝。
- **随挥（V5 配置口径）**：`configs/v5_active_hit.yaml` 中 `follow_through_length=0.5 m`、
  `follow_through_steps=60`（300 ms）、`follow_through_v_terminal=0.3`；V12 的
  `--hit-shift`/`--no-follow-through` 可覆盖。随挥触发与 PD/IK 见第七节。
- **权重调度**：far `Q_p×5, Q_v×3`；near `Q_p×8, Q_v×120`（V12 默认，sigmoid 过渡，
  见 2.3）。
- **fix_joint5**（RM65 专属）：按固定角度 PD 保持关节 5，`mpc_helpers._fix_joint5_dispatch`。

---

## 九、历史口径与勘误（引用旧文档必读）

1. 旧 `5_5` 脚本口径（**不是现行默认**）：`hit_shift=0.01`、
   迭代数首次 50/near 15/其他 8、`k_hit≤10` 解析碰撞窗口与 `e=0.8` 反弹、
   `R 退火 k_decay=0.7N`、`pos_err` 分段权重。现行值见第二、五节，历史命令
   仍在 `scripts/rm65_mpc_ilqr_5_5.py` 的 `--help`。
2. 「历史文档曾描述**不确定性管道** `σ(t)=σ₀+σᵥt+σₐt²`」与「Tube **走廊三项代价**」：
   **当前 `src/ilqt` 均未实现**。证据：
   - `src/ilqt` 中没有任何 `σ(t)`/不确定性半径字段或使用点；`BallTrajectoryTube`
     只有 `positions/velocities/times`（`src/ilqt/tube_types.py`），其 docstring 的
     「带不确定性半径」是过时描述。
   - 现行走廊仅位置 hinge（`src/ilqt/tube_cost.py::_compute_tube_cost_at_k`）；
     三项代价只存在于 `scripts/archive/` 的 v6/v7/v10/`tube_constraint*` 旧脚本。
   - 旧文档指向的 `paper/discussion/2026-09-11 §9` 在版本库中不可达（`paper/` 被
     `.gitignore` 忽略，discussion 目录未被跟踪）；写作与文档引用不要使用该说法。
3. 「运行代价」旧表述「控制力矩 + 关节加速度 + 控制变化率」方向正确但**不完整**：
   现行生产代价见 2.2 表（另有 `Q_qdot` 速度平滑、`QdotLimit`、`TcpSoft` 与终端项），
   且平滑权重受 `stage_weights` 的 far/mid/near 系数缩放。
4. 旧文档把安全滤波只写成「X 墙 PD 推回」不完整且已过时：规划侧现行是 beta 递降 +
   紧急制动；RM65 执行组件现行只在 POST-step 锁存 `x_wall_violation`
   （无 PD 推回/补步，见第六节末注）；R1D 不触发 X 墙。

---

## 十、运行命令

现行 V12（推荐）：

```bash
# 力矩模式（默认）
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7
# 位置模式
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --position-mode
# 真机限位部署（TCP 1.0）
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --limits-config configs/real_robot.yaml
```

> 注：V12 的 `--fd` 仅为兼容参数，未接入求解器；有限差分对照请用下方旧 `5_5` 基线。

旧基线脚本（Tube/iLQR 工具脚本，数值口径见第九节）：

```bash
python scripts/rm65_mpc_ilqr_5_5.py --seed 42 --normal-flip --viewer
python scripts/rm65_mpc_ilqr_5_5.py --backswing 0.8 --bs-ratio 0.4 --r-decay 0.35 --hit-shift 0.02
python scripts/rm65_mpc_ilqr_5_5.py --no-backswing --no-r-decay --fd
```

---

## 十一、源码索引（本文事实核对点）

| 主题 | 源码 |
|------|------|
| 终端/运行代价 | `src/ilqt/cost.py`、`src/ilqt/cost_terms.py` |
| Tube 走廊与 softmin | `src/ilqt/tube_cost.py`、`src/ilqt/tube_types.py`、`src/ilqt/tube_builder.py` |
| 求解器/正则化 | `src/ilqt/solver.py`、`src/cpp/solver_cpp.py`、`src/ilqt/utils.py` |
| 重规划决策/权重调度 | `src/ilqt/replan_core.py` |
| MPC 控制器 | `src/ilqt/mpc_controller.py` |
| 线性化 | `src/dynamics/linearize.py`、`src/cpp/linearize.cpp` |
| 安全滤波/限位 | `src/ilqt/components/predictive_safety.py`、`src/ilqt/robot_limits.py` |
| 双模式执行器 | `src/ilqt/planning_env.py`、`src/sim/v12_robot_adapter.py`、`configs/default.yaml` |
| warm-start/后摆/R 退火 | `src/ilqt/mpc_helpers.py`、`src/ilqt/jt_init.py` |
| 策略/组件 Protocol | `src/ilqt/strategies/`、`src/ilqt/components/protocols.py` |
| V12 默认参数 | `src/sim/configuration/defaults.py`、`src/sim/configuration/resolution.py` |
| 配置事实来源 | `configs/default.yaml`、`configs/v5_active_hit.yaml`、`configs/mpc.yaml` |

验证：静态符号与数值均可用 `grep -n`/`read` 在上表文件中复核；不涉及真机/DDS/批量仿真。
