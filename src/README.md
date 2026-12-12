# src/ — 源代码模块

## 模块概览

| 模块 | 职责 | 关键文件 | 符号数 |
|------|------|---------|--------|
| `robot/` | 机器人模型定义（描述/参数/绑定/依赖闭包/装配 + MuJoCo XML + 运动学） | `model_assets/`, `model_building/`, `model_factory.py`, `robot_profile.py`, `racket_profile.py` | 10+ |
| `sim/` | MuJoCo 环境封装 + 轨迹回放 + 击打检测 + R1D 单臂仿真栈 + V12 配置/回合/产物（旧入口 facade） | `configuration/`, `episode/`, `artifacts/`, `rm65_env.py`, `env.py`, `viewer.py`, `replay.py`, `hit_detection.py`, `robot_adapters/`, `v12_robot_adapter.py` | 120+ |
| `dynamics/` | 动力学线性化（解析/有限差分） | `linearize.py` | 5 |
| `ilqt/` | iLQR 求解器 + MPCController + EpisodeRunner + 可插拔策略 + 可组合组件 + R1D 规划环境 | `solver.py`, `mpc_controller.py`, `episode_runner.py`, `profile_planning_env.py`, `strategies/`, `components/` | 160 |
| `cpp/` | C++ 加速模块（pybind11：线性化、前向传递、约束检查） | `solver_cpp.py`, `mujoco_utils.h`, `cost_params.h` | 91 |
| `perception/` | 球状态估计（6D 卡尔曼滤波 + 观测门控） | `ball_estimator.py`, `ball_obs_gate.py` | 31 |
| `tennis/` | 网球抛物线预测 + 击打点计算 + 球拍接触判断 | `ball.py`, `hitting.py` | 24 |
| `real/` | 真机边界层：按机体拆分为 `rm65/`、`r1d/` 子包 + 共享层 + 旧路径 facade（不含 MuJoCo 仿真；导航见 [real/README.md](real/README.md)） | `rm65/`, `r1d/`, `adaptive_timer.py`, `ball_sensor.py`, `robot_arm_protocol.py` 等 | —（B1 拆分子包后按子包 README 维护） |
| `joint_test/` | RM65 六关节跟踪实验（J1 整组波形预检 + J2a v2 指标契约：SINE 带常数项最小二乘频响、STEP 观测阶跃响应、六项指标状态/原因与缺失值传播；旧 Metrics 字段顺序与默认保持；J2b 运行产物：`manifest.json`/`config.json`/`results.csv` 与汇总图） | `types.py`, `analyzer.py`, `metric_semantics.py`, `experiment.py`, `plotter.py`, `safety.py`, `waveform.py`, `recorder.py`, `artifacts.py`, `run_artifacts/`, `batch_config.py` | — |
| `utils/` | 通用工具（跨平台模型加载、噪声注入、数学、MuJoCo 派生常量刷新） | `mujoco_loader.py`, `noise.py`, `math_utils.py`, `mujoco_model_state.py` | 33 |

### 各模块深入阅读（单一维护位置）

本文件只维护模块级索引；职责边界、依赖不变量、测试入口与最小用例以各模块 README 为准：

- 模型描述/装配/资产/关节布局：[robot/README.md](robot/README.md)；文件级依赖闭包与模型装配：[model_assets/README.md](robot/model_assets/README.md)、[model_building/README.md](robot/model_building/README.md)。
- 仿真环境/配置解析/回合编排/产物回放：[sim/README.md](sim/README.md)；子包 [configuration/](sim/configuration/README.md)、[episode/](sim/episode/README.md)、[artifacts/](sim/artifacts/README.md)、评价/恢复 [episode/assessment/](sim/episode/assessment/README.md)。
- 算法、MPC/iLQR/Tube、策略/组件、感知与噪声、PlanningEnv：[ilqt/README.md](ilqt/README.md)；机制细节 [docs/rm65_mpc_ilqr_core.md](../docs/rm65_mpc_ilqr_core.md)。
- 真机边界层安全红线与导航：[real/README.md](real/README.md)；RM-65B 路径 [real/rm65/README.md](real/rm65/README.md)、R1-A7-D 驱动 [real/r1d/README.md](real/r1d/README.md)、诊断数据层 [real/r1d/diagnostics/README.md](real/r1d/diagnostics/README.md)。
- 六关节跟踪实验（J1 整组预检 / J2a 指标语义 / SIM·FAKE·REAL 执行与运行产物 / 批量入口）：[joint_test/README.md](joint_test/README.md)；运行产物/RunContext 深子包 [run_artifacts/](joint_test/run_artifacts/README.md)。

## 依赖方向

```
scripts/（调用方，不属于 src/）
  │
  ├── ilqt/ ←── cpp/（C++ 加速：线性化 + 前向传递 + check_step）
  │    │           ↑
  │    ├── dynamics/（A/B 矩阵 + rollout）
  │    │    └── sim/（MuJoCo step + FK + 雅可比）
  │    │         └── robot/（XML 模型 + 运动学）
  │    ├── cost.py → sim/（set_arm_state + get_ee_*）
  │    └── robot_limits.py（约束参数 + 安全滤波）
  │
  ├── perception/ ←── utils/（噪声注入 + 数学工具）
  │    └── ball_estimator.py → sim/（集成到 RM65Env）
  │
  └── tennis/（纯数学，无 MuJoCo 依赖）
       ├── ball.py（抛物线预测）
       └── hitting.py（击打点 + 接触判断）
```

核心依赖链：`ilqt/ → dynamics/ → sim/ → robot/`，横向依赖 `perception/` 和 `tennis/`。

## 关键入口

```python
from src.sim.rm65_env import RM65Env          # 创建仿真环境
from src.cpp.solver_cpp import ILQTSolver     # C++ 加速 iLQR 求解器
from src.ilqt.cost import CompositeCost        # 组合代价聚合器（Flyweight + Protocol 委托）
from src.ilqt.robot_limits import RobotLimits # 关节约束参数
from src.perception.ball_estimator import BallEstimator  # 卡尔曼滤波器
from src.tennis.ball import predict_trajectory            # 抛物线预测
from src.utils.mujoco_loader import load_mujoco_model     # 跨平台模型加载
from src.robot.model_factory import load_robot_model      # 兼容 facade（新入口 model_building）
from src.robot.model_assets import collect_model_file_dependencies  # 模型文件依赖闭包
from src.robot.model_factory import collect_model_dependencies  # 兼容 facade（profile→条目）
from src.robot.model_building import RacketAssembly, RobotModelBundle  # 共享结果类型
from src.robot.racket_profile import load_racket_profile   # 球拍档案（几何/质量/COM/惯量/安装/来源，SI）
from src.robot.model_kinematics import ModelKinematics    # 名称映射运动学探针（TCP 位姿/雅可比）
from src.sim.sim_config import load_sim_task_config, validate_simulation_inputs  # R1D 场景/任务装配输入（共享配置层，非执行入口）
from src.sim.env_factory import build_r1d_environments     # R1D 执行/规划环境组装（阶段 3）
from src.sim.configuration import resolve_v12_config          # V12 配置解析（新入口）
from src.sim.robot_adapters import build_v12_robot        # V12RobotBundle/SimulationEnv 双机器人适配（新入口；旧路径 v12_robot_adapter 兼容）
from src.sim.episode import V12EpisodeResult  # 结果类型（轻量）
from src.sim.v12_episode import run_v12_episode  # 兼容 facade（实现已拆到 episode/）
from src.sim.episode.evaluation import EvaluationProtocol, evaluate_episode  # T1 评价/恢复
from src.sim.episode.physics import PhysicsOverride, apply_physics_override  # T1 执行侧物理覆盖
from src.sim.artifacts import write_episode_artifacts  # v2 产物/快照/回放（新入口）
from src.ilqt.profile_planning_env import ProfilePlanningEnv  # R1D 规划侧环境（虚拟球，阶段 3）
from src.real.r1d_factory import build_r1d_arm              # R1D 单臂驱动构造工厂（阶段 4，待实机验收）
```

## 模块详解

### robot/ — 机器人模型

- `constants.py`：共享常量单一事实来源（DT/INIT_Q/INIT_Q_REAL/INIT_Q_LEFT/SHOULDER_POS/WORKSPACE_RADIUS/KP/KD），仅依赖 numpy
- `robot_profile.py`：`RobotProfile` 机器人描述加载器（configs/robots/*.yaml → 身份/模型路径/关节语义名称，纯配置层，不加载 MuJoCo/SDK、不含数值参数；校验 model_path 存在性）
- `racket_profile.py`（T1）：`RacketProfile` 球拍档案加载器（`load_racket_profile(path)`；冻结 dataclass，几何/质量/COM/惯量/法兰安装/连接件/来源，SI 单位，柄底原点 +Z 长轴 +X 法向，TCP=拍面中心；非法输入 ValueError 不回落）
- `model_binding.py`：`ModelBinding` 模型名称绑定器（按名称解析关节/执行器/TCP 的 qpos/qvel 地址，只接受标量关节，校验执行器传动目标与描述维度/重名，只读不修改模型）
- `runtime_parameters.py`：`RobotRuntimeParameters`/`SceneParameters` 运行参数纯参数层（configs/robots/*_runtime.yaml 严格解析 + 维数/单位/能力校验；未知限值显式 null 不补值，不导入 MuJoCo/real/ilqt）
- `model_assets/`：模型文件级依赖扫描（`collect_model_file_dependencies`；引用角色/路径归一化/闭包/缺失清单；不依赖 MuJoCo/NumPy）
- `model_building/`：模型装配（`types.py` 定义 `RacketAssembly`/`RobotModelBundle`；`template.py`/`racket.py`/`scene.py`/`loading.py`；旧工厂 facade 同对象）
- `model_factory.py`：兼容 facade（`write_r1d_model_template`/`load_robot_model`/`collect_model_dependencies`；实现已拆到 `model_assets` + `model_building`）
- `model_kinematics.py`：`ModelKinematics` 名称映射运动学探针（按 binding 地址读写 [q, qdot] 状态，TCP 位姿/解析雅可比；每实例自有 MjData，无动力学 step/控制器/硬件生命周期）
- `rm65_model.xml`：MuJoCo XML 模型（双臂 12DOF + 球拍 + 球 freejoint），DOF 和关节顺序的唯一事实来源
- `r1d_arm_left.xml` / `r1d_arm_right.xml` / `r1d_env.xml` / `r1d_assets.xml`：R1-A7-D 官方整机 URDF 导出片段（`scripts/tools/build_r1d_model.py` 生成，勿手改；环境片段含 bake 的升降 q_L）
- `r1d_model_left.xml` / `r1d_model_right.xml`：R1D 双侧单臂场景模板（`model_factory.py` 生成，勿手改；nq=nv=nu=7）
- `d2_arm.xml` / `d2_assets.xml`：D2 历史资产片段（阶段 2 型号更正后保留，不作 R1-A7-D 验收依据）
- `kinematics.py`：正运动学 / 雅可比矩阵工具函数

### sim/ — 仿真环境

- `env.py`：`MujocoEnv` 基类（模型加载、状态读写、仿真步进）
- `rm65_env.py`：`RM65Env` 双臂环境（力矩/位置双模式、前馈补偿、雅可比缓存、球弹跳、碰撞控制、KF 集成）
- `viewer.py`：MuJoCo 可视化工具
- `hit_detection.py`：击打检测共享模块（`classify_hit_result` 主动/被动/未命中判定）；接触语义（球—拍 geom 对且 `contact.dist<=0`）与主动阈值 `ACTIVE_HIT_FACE_SPEED_THRESHOLD=0.3` 由 `src/ilqt/components/sim_component.py` 的 `classify_surface_kind` / `classify_contact_hit_type` 定义（阈值常量的单一实现在 `src/ilqt/components/execution_physics.py`）
- `sim_config.py`：`SimTaskConfig` + `load_sim_task_config(path, profile)` + `validate_simulation_inputs(profile, parameters, task)`（R1D 场景/环境装配输入与既有测试夹具；纯配置层，**不是执行入口**——生产配置走 `configuration/` 的 V12 解析）
- `tennis_scene.py`（阶段 3）：`TennisSceneBundle` + `build_tennis_scene(profile, parameters, task)`（球 freejoint/球—拍 pair/球拍与机身碰撞掩码/torso 场景装配）
- `bound_robot_env.py`（阶段 3）：`BoundRobotEnv` 名称绑定单臂环境（`NQ/NX/NU`、`control_range`、`set_arm_state/update_kinematics/get_ee_*`、`step_from_state` 私有 scratch 隔离、力矩裁剪到 `torque_max`）
- `profile_sim_env.py`（阶段 3）：`ProfileSimEnv` 带球执行环境（`step_full` + 球状态读写 + `set_arm_collision` 只切球—拍 pair_margin + `get_racket_face_speed`）
- `env_factory.py`（阶段 3）：`RobotEnvironments` + `build_r1d_environments(profile, parameters, task)`（执行/规划双环境组装、位置模式 PD 同步、球初态注入）
- `collision_checks.py`（阶段 3）：`has_forbidden_contact` + `ForbiddenContactChecker.from_env/has_contact_at_q`（禁止机身—臂接触检查，独立 MjData 零污染）
- `configuration/`（T3）：V12 配置解析（types/validation/selection/defaults/overrides/resolution）；`resolve_v12_config(args, explicit_options)` → `ResolvedV12Config`；RM65 默认→v5→mpc→CLI 顺序，R1D 显式注册表 + 稀疏覆盖
- `v12_config.py`（T3）：兼容 facade（`resolve_v12_config`/`R1D_V12_REGISTRY`；实现已拆到 `configuration/`）
- `robot_adapters/`（T4）：`SimulationEnv` Protocol + `V12RobotBundle`（execution/planning/limits/init_q/joint_names/几何/保护接触/X 墙/planning_env_factory/backend/racket）+ `build_v12_robot(config)`；拆为 types/rm65/r1d/factory；R1D 七维地址、异步工厂、estimated joint damping/armature 注入
- `v12_robot_adapter.py`（T4）：兼容 facade（`build_v12_robot`/`V12RobotBundle` 等同对象；实现已拆到 `robot_adapters/`）
- `episode/`（T5）：`V12EpisodeResult` + `run_v12_episode(config, ...)` 共享 V12 流程，拆为 preparation/assembly/hooks/post_hit/results/execution 阶段函数；按 bundle 名映射不硬编码 6/7
- `v12_episode.py`（T5）：兼容 facade（`run_v12_episode`/`V12EpisodeResult`；实现已拆到 `episode/`）
- `artifacts/`（T6）：`write_episode_artifacts/load_episode_artifacts/build_replay_bundle/replay_episode_artifacts`；`v12_episode_v2` JSON/NPZ、ContactEvent、源配置/模型快照、资源哈希与回放校验
- `episode_artifacts.py`（T6）：兼容 facade（产物/快照/回放入口；实现已拆到 `artifacts/`）

### dynamics/ — 动力学

- `linearize.py`：解析线性化（`linearize_analytical_trajectory`）+ 有限差分 + 快速模式（跳过 H_q/H_qdot）

### ilqt/ — iLQR 核心 + 管线架构

> 完整清单、调用链、感知/噪声输入、PlanningEnv 边界与限制见 [ilqt/README.md](ilqt/README.md)；本节只保留索引要点。

- `solver.py`：纯 Python iLQR 求解器（后向 Riccati + 前向线搜索）+ `build_solver` 工厂函数
- `cost.py`：`CompositeCost` 组合代价聚合器 + `FKContext` FK 缓存 + 旧代价 legacy 适配 `build_legacy_objective`（生产目标装配见 `objectives/` 目标工厂）
- `cost_terms.py`：8 个独立代价项（ControlEffort/Smoothness/QdotLimit/TcpSoft/TerminalHit/JointLimit/BodyAvoidance/XWall）
- `robot_limits.py`：`RobotLimits` 约束参数 + `check_step_feasibility`（制动感知 qdot + 滑窗 qddot）
- `utils.py`：前向传递（含 alpha 回退）+ 轨迹指标 + 控制量缩放
- `async_replanner.py`：异步重规划器（后台线程 iLQR + buffer 机制）
- `jt_init.py`：位置模式 JT 初始控制 + 后摆 warm-start
- `robot_env_protocol.py`：`RobotEnv` Protocol（@runtime_checkable，RM65Env/PlanningEnv 共同接口）
- `planning_env.py`：`PlanningEnv` MPC 规划计算环境（MuJoCo 纯计算，无球/无左臂/无碰撞，供真机管线 iLQR 规划用）
- `profile_planning_env.py`（阶段 3）：`ProfilePlanningEnv`（`BoundRobotEnv` 子类）R1D 规划侧环境——裸模型 + `BallPredictor` 纯内存虚拟球（`set_ball_state/predict_ball_trajectory` 等，不承担真实碰撞）
- `tube_types.py`：Tube 数据结构（TubeConfig/HitWindow/HittingTube/BallTrajectoryTube/ReplanState）
- `tube_builder.py`：Tube 构建函数（search_hit_window/build_hitting_tube）
- `tube_cost.py`：代价包装器（TubeHittingCostWrapper/TubeOnlyCost/SoftminOnlyCost）
- `mpc_helpers.py`：JT 初始控制 dispatch + fix_joint5 + R 退火调度
- `replan_core.py`：`do_replan` 完整重规划编排（含 Tube 构建 + iLQR 求解 + warm-start；类型化签名 `do_replan(request, env_plan, state, config, robot_limits, solver)`）
- `ball_predictor.py`：`BallPredictor` 解析抛物线预测（无 MuJoCo 依赖）
- `mpc_controller.py`：★ `MPCController` 可组合规划模块（封装完整规划生命周期，含策略注入）+ `MPCConfig` + `MPCStepResult`
- `episode_runner.py`：★ `EpisodeRunner` 通用管线编排器（4 组件：mpc/perception/safety/executor + 6 个可选 hook 槽，仿真/真机共用；`on_executed_hooks` 在 execute 完整返回后、执行侧停止/取消/超时判定之前运行，只做“每物理步一条记录”，`post_exec_hooks` 仅对完整通过判定的步运行）
- `step_context.py`：`StepContext` 步骤上下文（pre_plan/post_plan/post_exec/on_unsafe/on_done/on_executed hook 间数据传递容器）
- `strategy_config.py`：`StrategyConfig` 策略注入容器（聚合 follow_through/hit_refiner/phase_schedule/direction，None → 默认实现）
- `strategies/`：★ 可插拔策略模块
  - `follow_through.py`：`PlannedFollowThrough`（随挥策略，kp/kd 可通过 MPCConfig 配置）
  - `hit_point_refiner.py`：`HybridRefiner`（击球点后过滤，阈值可通过 MPCConfig 配置）
  - `replan_mode.py`：`ReplanMode`（Sync/Async 重规划模式）
  - `phase_schedule.py`：`DefaultPhaseSchedule`（far/mid/near 阶段调度）
  - `direction.py`：`ReflectDirection`（来球反方向计算）
- `components/`：★ 可组合管线组件
  - `protocols.py`：3 个 Protocol（Perception/Executor/Safety，`@runtime_checkable`；`get_metrics` 归入 ExecutorComponent）
  - `sim_component.py`：★ `SimComponent` 仿真执行+诊断一体化（共享模块，V11/V12 复用，实现 ExecutorComponent）
  - `sim_perception.py`：`SimPerception`（读 MuJoCo 球状态，可选 obs_gate 噪声/KF）
  - `predictive_safety.py`：`PredictiveSafetyFilter`（beta 递降 + X 墙，定义共享常量 `X_WALL_BODY_NAMES`）
  - `basic_safety.py`：`BasicSafetyFilter`（仅限位检查，无预测；构造时 emit `RuntimeWarning`）

### cpp/ — C++ 加速

- `solver_cpp.py`：Python 封装，自动检测 C++ 模块可用性，回退到纯 Python
- `core_ext.cpp`：pybind11 模块入口（Unity Build，#include 各 .cpp）
- `types.h`：常量 + 指针转换 + `set_arm_forward`
- `mujoco_utils.h`：`sim_step`（含 mj_forward + 位置裁剪 + FF + qfrc 管理）
- `cost_params.h`：`StepCheckParams` + `check_step`（q/qdot 制动/u/qddot 滑窗）
- `forward_pass.cpp`：前向传递（含碰撞禁用 + limits 检查 + qdot_hist 环形 buffer）
- `linearize.cpp`：解析动力学线性化（批量，含双模式 B 矩阵）

### perception/ — 感知

- `ball_estimator.py`：6D 线性卡尔曼滤波器（匀速 + 重力过程模型，全状态观测，per-axis R 矩阵，弹跳保护）
- `ball_obs_gate.py`：观测门控（频率控制 + 异常值剔除）

### tennis/ — 网球场景

- `ball.py`：抛物线轨迹预测（无空气阻力）+ serve_box 随机发球
- `hitting.py`：击打点/时刻计算 + 球拍-球接触判断

### real/ — 真机边界层（按机体子包）

纯真机接口模块，不含 MuJoCo 仿真；规划计算由 `ilqt/planning_env.py` 提供。**完整安全红线、
共享层、机体子包导航与兼容语义见 [real/README.md](real/README.md)**；本节只保留索引要点。
两条机体路径彼此独立，不得互相套用流程：RM-65B 真机路径（现役，`configs/real_robot.yaml`）
与 Unitree R1-A7-D 阶段 4 单臂驱动与分级验收路径（**软件层完成、G3/G4/G5 未启动，未实机
验收**）。

| 子包/入口 | 内容 | README |
|---|---|---|
| `real/rm65/` | RM-65B 位置控制、RealRunner、三层安全、轨迹重演 | [real/rm65/README.md](real/rm65/README.md) |
| `real/r1d/` | Unitree R1-A7-D 驱动、协议映射、只读诊断、分级验收、阶段 5 轨迹转换/重演 | [real/r1d/README.md](real/r1d/README.md) |
| `real/r1d/diagnostics/` | R1D 诊断纯数据层（证据快照/纯评估/写盘） | [real/r1d/diagnostics/README.md](real/r1d/diagnostics/README.md) |
| `real/` 共享层 | `adaptive_timer`/`ball_sensor`/`ball_perceiver`/`perception_adapter`/`resample_strategy`/`robot_arm_protocol` | [real/README.md](real/README.md) |
| 旧顶层路径 | 薄兼容 facade（同一对象转发，禁止第二份实现） | [real/README.md §兼容路径](real/README.md#兼容路径) |

- B1 迁移后旧 `src.real.<name>`、`src.real.r1d_*`、`src.real.unitree_r1d_interface`、
  `src.real.diagnostics` 全部是 facade；新代码优先 import 子包。
- R1D 验收工具链（`acceptance.py`/`sdk_probe.py`/`acceptance_config.py`/分项 CLI +
  `summarize_attempts`）已实现并通过离线/fake 测试，**未接真实 SDK/硬件**；现场使用说明见
  [docs/unitree_real_acceptance.md](../docs/unitree_real_acceptance.md)（**待现场执行**），
  工具约定见 [scripts/tools/test_unitree_robot/README.md](../scripts/tools/test_unitree_robot/README.md)。
- R1D 阶段 5（5A 离线转换 / 5B 限速重演）：`real/r1d/stage5_bundle.py`
  （`convert_v12_episode_to_bundle`/`write_r1d_replay_bundle`/`load_r1d_replay_bundle`，
  受控 V12 `position` 产物 → SHA256 自证 bundle，显式拒绝 `torque` 与未转换产物）、
  `real/r1d/trajectory_replay.py`（`plan_r1d_replay_trajectory` 连接前重采样/全轨迹预检、
  `run_r1d_trajectory_replay` 执行与写盘 `r1d_replay_summary.json`）、
  `real/r1d/diagnostics/replay_config.py`（模板加载 + 纯校验，控制周期唯一来源 hardware
  `timing.control_period_s`）、`real/r1d/diagnostics/replay_evaluation.py`（纯评估/摘要，
  零 I/O/零时钟/零驱动）、`configs/robots/r1d_replay_template.yaml`（硬件值与
  `side`/`joint_names` 全 `null`，**待 G4 冻结**，不是可上机默认配置）；CLI `08`/`09`
  见 [scripts/tools/test_unitree_robot/README.md](../scripts/tools/test_unitree_robot/README.md)。
  仅离线/fake 验证，**未实机验证**。
- 依赖方向：共享层不 import 机体子包；`rm65` 与 `r1d` 互不依赖；`src/` 不得 import
  `scripts/`；导入期不得加载 SDK/MuJoCo、建 DDS 通道或写文件。

### utils/ — 工具

- `mujoco_loader.py`：跨平台安全模型加载（Windows 中文路径自动复制到临时 ASCII 目录）；每次 `MjModel.from_xml_path` 前清空 MuJoCo 资产缓存，避免满容量缓存下 stale 命中；清缓存 API 存在但调用失败时抛 `RuntimeError` 拒绝本次加载（不静默继续、不回退旧资产，仅旧版 MuJoCo 无该 API 时 debug 跳过）；仅 `mujoco.FatalError`（MuJoCo C 层加载失败）被链式包装为 `RuntimeError`（保留 `__cause__`），其它加载异常按原类型传播（如文件缺失仍为 `ValueError`）。开销口径见 AGENTS.md 跨平台注意事项
- `mujoco_model_state.py`：MuJoCo 派生常量刷新唯一入口——`refresh_model_constants(model)` 用 scratch `MjData` 调 `mj_setConst`，重算 `dof_M0`/`dof_invweight0`/`body_subtreemass`/`body_invweight0` 等派生量；只改 model 派生字段，不重建模型、不推进物理步、不读改写 live `MjData`，幂等且 import 零副作用
- `noise.py`：噪声注入（观测/力矩/初始关节，per-axis std + Z clamp）
- `math_utils.py`：通用数学工具
