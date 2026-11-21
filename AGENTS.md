# AGENTS.md - Tennis Robot 项目规范

## 项目概述
本项目使用 **MPC + iLQR + Tube** 框架，解决 **RM-65B 双臂机械臂**挥拍击打网球的场景。
机器人模型为 **RM-65B（12自由度双臂工业机械臂）**，安装在垂直桩柱上方，
双末端各连接垂直网球拍（物理上仅右臂装拍，左臂保持零位），
在给定网球飞来轨迹的情况下，计算最优挥拍轨迹，使末端执行器（球拍面）在正确的时间和位置以期望的速度击中网球。

- 状态向量: x = [q(12), qdot(12)] ∈ R^24（双臂关节位置 + 关节速度）; 球自由关节另计
- 控制向量: u = tau(6) ∈ R^6（力矩模式，默认）；或 u = q_desired(6)（位置模式，--position-mode）
- 末端执行器: 球拍面中心点（racket_center site）
- 实际关节: r_joint1~r_joint6（右臂）+ l_joint1~l_joint6（左臂）
- MuJoCo 模型: nq=19(双臂 12+球 7), nv=18(双臂 12+球 6), nu=12(右臂 motor 6 + 左臂 motor 6)

## 语言与注释规范
- **所有代码使用 Python 编写**
- **所有代码注释、docstring 必须使用中文**
- **所有深度思考、设计决策说明使用中文**
- 变量名、函数名、类名使用英文（遵循 Python 命名规范）
- 类型提示（type hints）必须标注在所有函数签名上
- 公有函数必须有中文 docstring（Google 风格）

## 技术栈
- **语言**: Python 3.11+ (conda 环境 `mujoco_tennis`)
- **仿真**: MuJoCo 3.9+（mujoco Python 包）— 跨平台 Windows/Ubuntu
- **数值计算**: NumPy, SciPy
- **C++ 加速**: pybind11 — `src/cpp/` 下的 iLQR 核心循环（linearize_analytical_batch, forward_pass, backward_pass），累计 1.50× 加速
- **可视化**: MuJoCo 内置查看器 + matplotlib（轨迹绘图）
- **包管理**: conda + pip + requirements.txt
- **构建**: `setup.py build_ext --inplace` 编译 C++ 扩展

## 机器人模型定义
RM-65B 12 自由度（双臂各 6），关节分配如下：

### 右臂关节（驱动）
| 关节编号 | MuJoCo 关节名 | qpos 索引 | 说明 |
|----------|--------------|----------|------|
| 0 | r_joint1 | qpos[0] | 右肩偏航 |
| 1 | r_joint2 | qpos[1] | 右肩俯仰 |
| 2 | r_joint3 | qpos[2] | 右肘 |
| 3 | r_joint4 | qpos[3] | 右腕 1 |
| 4 | r_joint5 | qpos[4] | 右腕 2 |
| 5 | r_joint6 | qpos[5] | 右腕 3 |

### 左臂关节（不驱动，保持零位）
| 关节编号 | MuJoCo 关节名 | qpos 索引 |
|----------|--------------|----------|
| 6 | l_joint1 | qpos[6] |
| 7 | l_joint2 | qpos[7] |
| 8 | l_joint3 | qpos[8] |
| 9 | l_joint4 | qpos[9] |
| 10 | l_joint5 | qpos[10] |
| 11 | l_joint6 | qpos[11] |

### 球自由关节
- qpos[12:19]（7 维：位置 xyz 在前 [12:15]，四元数 wxyz 在后 [15:19] —— MuJoCo free joint 布局）
- qvel[12:18]（6 维：线速度 [12:15] + 角速度 [15:18]）

- MuJoCo 模型为 `src/robot/rm65_model.xml`，是 DOF 数和关节顺序的唯一事实来源
- 球拍: 连杆沿法兰局部方向延伸，球拍面在连杆末端（racket_center site）
- 臂展: 约 850mm（单臂）
- 终端执行器: `racket_center` site（右臂 r_flange → r_racket_body → r_racket → 球拍面）

## 资产目录
```
assets/rm_65/
├── urdf/                        # RM-65B URDF 源文件 + 网格
│   ├── meshes/*.STL, *.dae     # 机械臂视觉网格
│   ├── visual/*.STL            # 灵巧手 visual 网格
│   └── dh_robotics_ag95.urdf   # 灵巧手 URDF
├── realmanControlNode.py       # 真实机械臂控制节点
├── config.py                   # RM-65B 硬件参数
└── ...
```

## 项目目录结构
```
mujoco_sim/
├── AGENTS.md                          # 本文件 — 项目规范与 Agent 指令
├── setup.py                           # C++ 扩展构建脚本（pybind11）
├── requirements.txt                   # Python 依赖
├── skills/                            # Skill 定义（8 个，详见下方 Skills 表）
│   ├── framework_design.md            # 代码框架设计
│   ├── file_management.md             # 文件管理规范
│   ├── sim_run.md                     # 仿真运行流程
│   ├── experiment_design.md           # 实验设计与数据管理
│   ├── figure_generation.md           # 论文图表生成
│   ├── paper_writing.md               # 论文撰写
│   └── paper_review.md                # 论文审稿与迭代
├── src/
│   ├── __init__.py
│   ├── README.md                     # 源代码模块索引与依赖说明
│   ├── robot/                         # 机器人模型定义（多机器人描述/参数/绑定/模型工厂）
│   │   ├── __init__.py                # 纯类型/解析函数重导出（RobotProfile/RuntimeParameters eager + ModelBinding 延迟；import src.robot 不加载 mujoco）
│   │   ├── constants.py               # 共享常量（DT/INIT_Q/SHOULDER_POS/WORKSPACE_RADIUS/KP/KD，单一事实来源）
│   │   ├── model_assets/              # 模型文件级依赖扫描（references/dependencies/README；路径归一化+闭包+缺失清单）
│   │   ├── model_building/            # 模型装配（types/template/racket/scene/loading/README；RacketAssembly/RobotModelBundle 唯一类定义）
│   │   ├── robot_profile.py           # RobotProfile 机器人描述加载器（configs/robots/*.yaml，纯配置层，不含数值参数）
│   │   ├── racket_profile.py          # RacketProfile 独立球拍参数加载器（几何/质量/COM/惯量/安装/来源，SI；阶段 T1）
│   │   ├── model_binding.py           # ModelBinding 模型名称绑定器（名称→qpos/qvel/执行器地址，只接受标量关节）
│   │   ├── runtime_parameters.py      # RobotRuntimeParameters/SceneParameters 运行参数纯参数层（YAML 解析+维数/单位/能力校验，阶段 2）
│   │   ├── model_factory.py           # 兼容 facade：load_robot_model/collect_model_dependencies/write_r1d_model_template（实现已拆到 model_assets/model_building）
│   │   ├── model_kinematics.py        # ModelKinematics 名称映射运动学探针（TCP 位姿/雅可比，无动力学 step，阶段 2）
│   │   ├── rm65_model.xml             # MuJoCo XML 模型（双臂12DOF + 球拍 + 球）
│   │   ├── r1d_arm_left.xml / r1d_arm_right.xml / r1d_env.xml / r1d_assets.xml  # R1D 官方 URDF 导出片段（build_r1d_model.py 生成，勿手改，阶段 2）
│   │   ├── r1d_model_left.xml / r1d_model_right.xml  # R1D 双侧场景模板（model_factory 生成，勿手改，阶段 2）
│   │   ├── d2_arm.xml / d2_assets.xml # D2 历史资产片段（保留，不作 R1-A7-D 验收依据，阶段 2）
│   │   ├── model.xml                  # 旧版单臂模型（左臂装在右侧桩柱）
│   │   ├── tennis_rbt.xml             # 自制网球机器人模型
│   │   └── kinematics.py              # 正运动学 / 雅可比矩阵工具
│   ├── dynamics/                      # 动力学计算
│   │   ├── __init__.py
│   │   └── linearize.py               # 动力学线性化（fx, fu），供 iLQR 使用
│   ├── ilqt/                          # iLQR + MPC + 管线 + 策略 + 组件
│   │   ├── __init__.py
│   │   ├── solver.py                  # iLQR 后向-前向迭代主循环（solve / solve_few_iters）+ build_solver 工厂函数
│   │   ├── cost.py                    # CompositeCost 聚合器 + FKContext + build_production_cost 工厂
│   │   ├── cost_terms.py              # 独立惩罚项（ControlEffort/Smoothness/QdotLimit/TcpSoft/TerminalHit/JointLimit + 骨架）
│   │   ├── utils.py                   # 增益计算、线搜索、正则化辅助函数
│   │   ├── robot_limits.py            # 关节约束 + 安全滤波（RobotLimits, strict_braking_check）
│   │   ├── async_replanner.py         # 异步重规划器（后台线程 iLQR）
│   │   ├── jt_init.py                 # 位置模式 JT 初始控制 + 后摆 warm-start
│   │   ├── robot_env_protocol.py      # RobotEnv Protocol（@runtime_checkable，RM65Env/PlanningEnv 共同接口）
│   │   ├── planning_env.py            # MPC 规划计算环境（MuJoCo 纯计算，无球/无左臂/无碰撞）
│   │   ├── profile_planning_env.py    # R1D 规划侧环境（BoundRobotEnv + BallPredictor 虚拟球；阶段 3）
│   │   ├── mpc_controller.py          # ★ MPCController 可组合规划模块（策略注入）+ MPCConfig + MPCStepResult（robot_limits 必传参数）
│   │   ├── episode_runner.py          # ★ EpisodeRunner 通用管线（4 组件 + 5 hook 插入点）
│   │   ├── step_context.py            # StepContext 步骤上下文（hook 间数据传递容器）
│   │   ├── strategy_config.py         # StrategyConfig 策略注入容器（None → 默认实现）
│   │   ├── replan_core.py             # do_replan(request, env_plan, state, config, robot_limits, solver) 类型化签名
│   │   ├── ball_predictor.py          # BallPredictor 解析抛物线预测（无 MuJoCo 依赖）
│   │   ├── mpc_helpers.py             # JT 初始控制 + fix_joint5 + R 退火调度
│   │   ├── tube_types.py              # TubeConfig / HitWindow / HittingTube / BallTrajectoryTube / ReplanState 数据结构
│   │   ├── tube_builder.py            # Tube 走廊构建
│   │   ├── tube_cost.py               # Tube 走廊代价
│   │   ├── strategies/                # ★ 可插拔策略模块（5 个 Protocol）
│   │   │   ├── follow_through.py      # PlannedFollowThrough（kp/kd 可通过 MPCConfig 配置）
│   │   │   ├── hit_point_refiner.py   # HybridRefiner（阈值可通过 MPCConfig 配置）
│   │   │   ├── replan_mode.py         # Sync/Async 重规划模式
│   │   │   ├── phase_schedule.py      # DefaultPhaseSchedule far/mid/near 阶段调度
│   │   │   └── direction.py           # ReflectDirection 来球反方向
│   │   ├── components/                # ★ 可组合管线组件（3 个 Protocol）
│   │   │   ├── protocols.py           # Perception/Executor/Safety（@runtime_checkable，get_metrics 归入 Executor）
│   │   │   ├── sim_component.py       # ★ SimComponent 仿真执行+诊断一体化（V11/V12 共享）
│   │   │   ├── sim_perception.py      # SimPerception 读 MuJoCo 球状态
│   │   │   ├── predictive_safety.py   # PredictiveSafetyFilter（beta 递降 + X 墙，X_WALL_BODY_NAMES 共享常量）
│   │   │   └── basic_safety.py        # BasicSafetyFilter（仅限位检查，构造时 RuntimeWarning）
│   ├── cpp/                           # C++ 加速模块（pybind11）
│   │   ├── __init__.py
│   │   ├── solver_cpp.py              # Python 封装，桥接 C++ 和 Python（含 _backward_pass_numpy 参考实现）
│   │   ├── core_ext.cpp               # pybind11 模块入口（Unity Build: linearize + forward_pass + backward_pass）
│   │   ├── types.h                    # 常量 + 指针转换 + set_arm_forward
│   │   ├── mujoco_utils.h             # sim_step（含位置模式+FF+qfrc 管理）
│   │   ├── cost_params.h              # StepCheckParams + check_step 约束检查
│   │   ├── linearize.cpp              # 解析动力学线性化（批量）
│   │   ├── forward_pass.cpp           # 前向传递（含碰撞禁用+limits+check_step）
│   │   └── backward_pass.cpp          # 后向传递（纯代数 Riccati，栈上小矩阵高斯消元）
│   ├── sim/                           # MuJoCo 仿真封装 + 回放 + 击打检测
│   │   ├── __init__.py
│   │   ├── configuration/             # V12 配置解析（types/validation/selection/defaults/overrides/resolution）
│   │   ├── episode/                   # V12 回合阶段函数（types/preparation/assembly/hooks/post_hit/results/execution + T1 evaluation/physics）
│   │   ├── artifacts/                 # v2 产物/快照/回放（types/serialization/dependencies/snapshot/validation/materialization/replay）
│   │   ├── env.py                     # MujocoEnv 基类
│   │   ├── rm65_env.py                # RM65Env 双臂环境封装
│   │   ├── viewer.py                  # 可视化工具
│   │   ├── replay.py                  # 轨迹回放共享模块（replay_trajectory + 碰撞窗口 + 弹性反弹）
│   │   ├── hit_detection.py           # 击打检测共享模块（classify_hit_result + determine_hit_from_type）
│   │   ├── sim_config.py              # R1D 仿真任务配置 SimTaskConfig（加载/侧别与工件校验，阶段 3）
│   │   ├── tennis_scene.py            # R1D 球/球拍/机身场景装配（球—拍 pair + 碰撞掩码，阶段 3）
│   │   ├── bound_robot_env.py         # BoundRobotEnv 名称绑定单臂环境（14/13/7、step_from_state scratch，阶段 3）
│   │   ├── profile_sim_env.py         # ProfileSimEnv 带球执行环境（step_full/球状态/碰撞开关，阶段 3）
│   │   ├── env_factory.py             # build_r1d_environments 执行/规划双环境组装（阶段 3）
│   │   ├── collision_checks.py        # has_forbidden_contact / ForbiddenContactChecker（禁止机身接触，阶段 3）
│   │   ├── r1d_runner.py              # run_r1d_episode 旧 R1D 闭环入口（JSON/NPZ 产物，阶段 3；T5 后保留兼容）
│   │   ├── v12_config.py              # 兼容 facade：resolve_v12_config/R1D_V12_REGISTRY
│   │   ├── v12_robot_adapter.py       # build_v12_robot / V12RobotBundle / SimulationEnv：RM65/R1D 双环境适配（T4）
│   │   ├── v12_episode.py             # 兼容 facade：run_v12_episode / V12EpisodeResult
│   │   └── episode_artifacts.py       # 兼容 facade：产物/snapshot/replay 入口
│   ├── perception/                    # 感知模块（噪声+滤波）
│   │   ├── __init__.py
│   │   ├── ball_estimator.py          # 6D 卡尔曼滤波器（位置+速度，匀速+重力过程模型）
│   │   └── ball_obs_gate.py           # 观测门控（频率控制 + 异常值剔除）
│   ├── tennis/                        # 网球场景相关
│   │   ├── __init__.py
│   │   ├── ball.py                    # 网球抛物线轨迹预测
│   │   └── hitting.py                 # 击打点计算 & 球拍-球接触判断
│   ├── real/                          # 真机部署模块（纯真机接口，不含 MuJoCo 仿真）
│   │   ├── __init__.py
│   │   ├── config.py                  # RealRobotConfig（控制器安全参数/PD增益/感知配置，from_yaml）
│   │   ├── robot_interface.py         # Realman SDK 封装（rm_movej_follow 角度控制 + 连接时配置控制器安全）
│   │   ├── torque_to_position.py      # 力矩→位置积分器（备用，位置模式不用）
│   │   ├── adaptive_timer.py          # 在线自适应频率控制（EMA 平滑）
│   │   ├── safety_monitor.py          # 软件层安全检查（关节位置/速度/TCP 超限）
│   │   ├── ball_sensor.py             # BallSensor ABC + SimulatedBallSensor（动捕/相机抽象接口）
│   │   ├── ball_perceiver.py          # BallPerceiver（sensor → 有限差分速度 → KF 滤波 → pos/vel）
│   │   ├── robot_arm_protocol.py      # RobotArmInterface Protocol（@runtime_checkable，真机/Mock 共同接口）
│   │   ├── fake_robot.py              # FakeRobot Mock 实现（简单一阶动力学，测试用）
│   │   ├── real_runner.py             # RealRunner 真机主循环（start/step/stop 分步 + run_episode 编排）
│   │   ├── runner_factory.py          # 工厂函数（build_robot_limits + build_solver + build_real_robot_mpc_config + 共享常量）
│   │   ├── robot_executor.py          # RobotExecutor 适配器（RobotArmInterface → ExecutorComponent）
│   │   ├── perception_adapter.py      # PerceptionAdapter 适配器（BallPerceiver → PerceptionComponent）
│   │   ├── safety_adapter.py          # SafetyAdapter 适配器（SafetyMonitor → SafetyComponent）
│   │   ├── resample_strategy.py       # 轨迹重采样策略（时间轴拉伸 + 三次样条插值）
│   │   ├── trajectory_types.py        # 重演轨迹数据结构（ReplayTrajectory）
│   │   ├── trajectory_source.py       # 轨迹源接口（TrajectorySource Protocol）
│   │   ├── trajectory_sink.py         # 命令消费 Sink 链（TeeSink Composite + 责任链）
│   │   ├── trajectory_recorder.py     # 轨迹记录器（仿真侧记录，真机侧重演）
│   │   ├── r1d_types.py               # R1D 整机协议数据类型（frames/Status/Transport Protocol + 35 槽位常量，阶段 4）
│   │   ├── r1d_mapping.py             # R1D 七关节名称映射（q_sdk=sign*q_model+offset，模型序↔槽位 15-21/22-28，阶段 4）
│   │   ├── r1d_config.py              # R1D 硬件配置加载/校验（purpose 梯度 offline→read_only→motion，null 禁代填，阶段 4）
│   │   ├── r1d_command_policy.py      # R1D 全机命令构造与非目标部件冻结策略（首帧锚定/变化约束拒绝，阶段 4）
│   │   ├── r1d_state_buffer.py        # R1D 状态缓存（时效+会话隔离+序号保守语义，阶段 4）
│   │   ├── r1d_transport.py           # R1D SDK 传输适配（懒加载/fake 全覆盖/真实 IDL 序列化对照，阶段 4）
│   │   ├── unitree_r1d_interface.py   # R1D 驱动接口（生命周期状态机/单一发送器/五类看门狗/发布记录，阶段 4）
│   │   ├── r1d_factory.py             # R1D 独立构造工厂（build_r1d_arm，RM65 兼容边界，阶段 4）
│   │   └── r1d_diagnostics.py         # R1D 只读/低速诊断与可追踪指标（JSON verdict+provenance，阶段 4）
│   └── utils/
│       ├── __init__.py
│       ├── math_utils.py              # 通用数学工具
│       ├── mujoco_loader.py           # 跨平台安全模型加载器（处理中文路径）
│       └── noise.py                   # 噪声注入（观测/力矩/初始关节随机化，支持 per-axis std + Z clamp）
├── configs/
│   ├── default.yaml                   # 默认超参数（时间步长、iLQR 参数、关节约束）
│   ├── robots/rm65.yaml               # RM65 机器人描述（身份+模型路径+关节语义名称，无数值参数；阶段 1）
│   ├── robots/r1d_left.yaml / r1d_right.yaml                # R1-A7-D 双侧描述（侧别经路径显式表达，阶段 2）
│   ├── robots/r1d_runtime_left.yaml / r1d_runtime_right.yaml # R1D 双侧运行参数（未知限值显式 null，阶段 2）
│   ├── robots/r1d_sim_runtime_left.yaml / r1d_sim_runtime_right.yaml # R1D 仿真运行参数（仿真临时数值，全部 provisional，阶段 3）
│   ├── r1d_sim_left.yaml / r1d_sim_right.yaml # R1D 仿真任务配置（来球/工作区/MPC/代价，阶段 3；3.11 定稿参数见文件头）
│   ├── robots/r1d_protocol_manifest.yaml      # R1-A7-D 整机控制协议 manifest（G1 冻结值+null 待确认项，阶段 4；唯一协议事实来源）
│   ├── robots/r1d_hardware_left.yaml / r1d_hardware_right.yaml  # R1D 硬件配置模板（校准/限值/timing 全 null 待 G4 现场冻结，阶段 4）
│   ├── scenarios/r1d_stage3_reachable.yaml    # 阶段 3 固定可达来球案例（seed 42，expected_hit_type: active）
│   ├── r1d_v12.yaml                   # R1D×V12 任务覆盖（target 等稀疏差异，T3/T7）
│   ├── robots/r1d_v12_runtime_right.yaml  # R1D×V12 运行参数（init_q/PD/限位/底座/升降/躯干；provisional，T2/T7）
│   ├── rackets/rm65_legacy.yaml / blade100_v9_reference.yaml  # 球拍档案（旧拍 XML 导出 / Wilson Blade 100 V9 实测参考，T1）
│   ├── scenarios/r1d_v12_active.yaml  # R1D×V12 两模式固定案例冻结覆盖与复现命令（T7）
│   ├── robots/d2_runtime.yaml         # D2 运行参数（历史资产，不作 R1-A7-D 配置，阶段 2）
│   ├── mpc.yaml                       # MPC 专用参数
│   ├── v4_follow_through.yaml         # V4 随挥策略配置
│   ├── v5_active_hit.yaml             # V5 主动击球配置
│   └── real_robot.yaml                # 真实机器人配置（底座位姿、坐标系标定、控制频率）
├── scripts/
│   ├── rm65_mpc_v12.py                           # ★ V12 仿真主脚本（EpisodeRunner 管线架构 + MPCController 策略化；阶段 3 起兼 R1D 单臂仿真入口 --robot-config/--runtime-config/--sim-task-config）
│   ├── rm65_mpc_v11.py                           # V11 薄壳（29 行，委托到 V12 main）
│   ├── rm65_mpc_ilqr_5_5.py                      # Tube/iLQR 基线（工具脚本依赖）
│   ├── rm65_evaluate.py                          # 评估脚本
│   ├── run_20hits_video.py                       # 连续 20 次击打视频生成脚本
│   ├── run_real_robot.py                         # 真机入口
│   ├── replay_trajectory.py                      # 轨迹回放脚本（含 --speed 安全检查）
│   ├── sim/            # 独立仿真（fast/ilqt/train 等工具）
│   ├── exp/            # 实验设施（exp9-15 包装/批量/运行器；含 paper_smoke/ 子包、run_r1d_paper_smoke.py facade、R1D T7 调参 T0–T2：r1d_tuning_schema.py / r1d_tuning_cases.py / _run_r1d_tuning_episode.py / run_r1d_tuning.py / episode_process.py）
│   ├── extract/        # 结果提取（日志/产物→CSV/JSON；含 paired_analysis/ 子包与 paired_stats.py facade）
│   ├── plot/           # 论文图表（含 paper/ 子包与 paper_figs.py facade；plot_r1d_smoke_stats.py）
│   ├── tools/          # 独立工具 22 个（查看器·扫描·诊断·可视化·R1D 模型构建/预览/R1D 只读低速诊断/R1D 传输发布基准）
│   ├── test/           # 快速验证 10 个
│   ├── archive/        # ★ 已归档脚本（V6-V10 + tube + 旧实验，详见 archive/README.md）
│   └── README.md       # 完整清单与说明
├── tests/                             # 单元测试（全量 2600+；已知基线 14F+3E+7S，见 P0/F0 证据）
│   ├── test_kinematics.py
│   ├── test_linearize.py
│   ├── test_mpc.py
│   ├── test_ball.py
│   ├── test_noise.py
│   ├── test_ball_estimator.py              # BallEstimator 单元+集成测试（16 tests）
│   ├── test_estimator_pipeline.py          # 感知 pipeline 端到端测试（7 tests）
│   ├── test_actuator_modes.py              # 双模式执行器测试（46 tests）
│   ├── test_jacobian_cache.py              # 雅可比缓存回归测试（8 tests）
│   ├── test_cpp_forward_pass.py            # C++ 前向传递等效性测试（14 tests）
│   ├── test_cpp_backward_pass.py           # C++ 后向传递等效性测试（4 tests）
│   ├── test_replay.py                      # 轨迹回放碰撞管理测试（14 tests）
│   ├── test_hit_detection.py               # 击打检测判定测试（6 tests）
│   ├── test_safety_contract.py             # 安全契约回归测试（4 tests）
│   ├── test_episode_runner.py              # EpisodeRunner 管线 + hook + 策略 DI 测试（6 tests）
│   ├── test_sim_components.py              # 管线组件测试
│   ├── test_component_protocols.py         # Protocol 接口验证
│   ├── test_mpc_controller.py              # MPCController 测试
│   ├── test_strategies.py                  # 策略测试
│   ├── test_follow_through.py              # 随挥策略测试
│   ├── test_hit_point_refiner.py           # 击球点过滤策略测试
│   ├── test_replan_mode.py                 # 重规划模式测试
│   ├── test_task2_replan_config_elimination.py # ReplanConfig 消除验证（5 tests）
│   ├── test_real_runner.py                 # RealRunner Mock 闭环测试
│   ├── test_robot_interface.py             # RobotInterface SDK Mock 测试
│   ├── test_robot_profile.py               # RobotProfile 描述加载器测试（22 tests，阶段 1）
│   ├── test_model_binding.py               # ModelBinding 名称绑定器测试（14 tests，阶段 1）
│   ├── test_robot_factory.py               # 驱动工厂/运行能力校验测试（16 tests，阶段 1）
│   ├── test_robot_profile_entrypoint.py    # run_real_robot --robot-config 入口测试（8 tests，阶段 1 + 阶段 2 R1D 入口隔离）
│   ├── test_runtime_parameters.py          # RobotRuntimeParameters 参数结构测试（66 tests，阶段 2）
│   ├── test_rm65_runtime_parameters.py     # RM65 旧参数来源适配器测试（6 tests，阶段 2）
│   ├── test_d2_assets.py                   # D2 资产可复建测试（3 tests，阶段 2 历史资产）
│   ├── test_r1d_assets.py                  # R1D 官方资产/关节契约/bake 测试（5 tests，阶段 2）
│   ├── test_r1d_model.py                   # R1D 场景组装/限位回填/穿透诊断/跨盘 mesh 重定位导出测试（25 tests，阶段 2）
│   ├── test_model_kinematics.py            # ModelKinematics FK/雅可比独立 URDF 对照测试（12 tests，阶段 2）
│   ├── test_inspect_robot_model.py         # inspect_robot_model 预览导出测试（14 tests，含 SDK 对照按名跟随，阶段 2）
│   ├── test_robot_package_init.py          # src.robot 包导出纯度测试（4 tests，阶段 2）
│   ├── r1d_reference.py                    # R1D 独立 URDF FK 对照器（测试辅助模块，非测试文件，阶段 2）
│   ├── test_safety_monitor.py              # SafetyMonitor 测试
│   ├── test_fake_robot.py                  # FakeRobot Mock 测试
│   ├── test_torque_to_position.py          # 力矩→位置积分器测试
│   ├── test_planning_env.py                # PlanningEnv 测试
│   ├── test_sim_config.py                  # R1D 仿真任务配置解析/校验测试（阶段 3）
│   ├── test_tennis_scene.py                # R1D 球/球拍/机身场景装配测试（阶段 3）
│   ├── test_bound_robot_env.py             # BoundRobotEnv 绑定/scratch 隔离测试（阶段 3）
│   ├── test_multi_robot_env.py / test_multi_robot_linearize.py / test_multi_robot_cost.py / test_multi_robot_mpc.py / test_multi_robot_safety.py  # 七维 RM65↔R1D 能力/回归矩阵（阶段 3）
│   ├── test_solver_backend_selection.py    # solver 后端选择/兼容拒绝测试（阶段 3）
│   ├── test_r1d_sim_pipeline.py            # R1D 仿真闭环管线测试（阶段 3）
│   ├── test_multi_robot_sim_entrypoint.py  # V12 多机器人 CLI 分派/产物 schema 测试（阶段 3）
│   ├── test_r1d_closed_loop.py             # ★ R1D 固定可达案例闭环验收 + RM65 seed42 逐位回归（阶段 3.11）
│   ├── test_r1d_config.py                  # R1D 硬件配置加载/校验测试（54 tests，阶段 4.2）
│   ├── test_r1d_mapping.py                 # R1D 七关节映射 sign/offset 往返测试（38 tests，阶段 4.2）
│   ├── test_r1d_command_policy.py          # R1D 全机命令/非目标槽位策略测试（16 tests，阶段 4.3）
│   ├── test_r1d_state_buffer.py            # R1D 状态缓存时效/会话/序号测试（21 tests，阶段 4.4）
│   ├── test_r1d_transport.py               # R1D SDK 传输懒加载/fake 全覆盖测试（47 tests，阶段 4.5；P1-1 会话隔离/锁序）
│   ├── test_r1d_sdk_serialization.py       # R1D 真实 SDK 序列化/CRC 向量测试（8 tests，本机真跑 0 skip，阶段 4.5）
│   ├── test_unitree_r1d_interface.py       # ★ R1D 驱动生命周期/看门狗/并发测试（82 tests，阶段 4.6；含复审 R1 节奏/R2 发布许可/R3 退权急停/P1-2 停止收尾合并异步故障）
│   ├── test_r1d_factory.py                 # R1D 构造工厂/RM65 兼容边界测试（12 tests，阶段 4.7）
│   ├── test_r1d_diagnostics.py             # R1D 诊断 run/降级路径/验收阈值/配对与超期判据测试（77 tests，阶段 4.8；P1-3 波形/发布证据 + 受控时间推进）
│   ├── test_unitree_r1d_tool.py            # R1D 诊断 CLI 参数纪律测试（40 tests，阶段 4.8；P1-3 接管前拒绝短波）
│   ├── test_v12_config.py / test_v12_robot_adapter.py / test_v12_shared_pipeline.py  # V12 配置/适配/共享管线（T3–T5）
│   ├── test_episode_artifacts.py / test_multi_robot_replay.py / test_r1d_paper_pipeline.py  # v2 产物/回放/论文链路（T6/T8c）
│   ├── test_racket_profile.py / test_r1d_v12_scene.py / test_profile_sim_bounce.py / test_r1d_v12_damping.py / test_r1d_v12_acceptance.py  # R1D×V12 资产/物理/验收（T1/T2/T7）
│   └── ... （完整清单见 tests/ 目录）
├── experiment_data/                  # 实验数据（按 exp1~exp12 组织）
│   └── README.md                     # 数据存储规范
├── paper/                            # 论文 LaTeX 工程
│   ├── main.tex
│   ├── references.bib
│   ├── sections/                     # 英文各节 .tex
│   ├── sections_zh/                  # 中文草稿 .md
│   └── figures/                      # 图表
├── docs/                             # 项目文档
│   ├── README.md                     # 文档索引与阅读推荐
│   ├── experiments/                  # 实验设计与报告
│   │   ├── README.md                 # 实验索引（exp1~exp12）
│   │   ├── design/                   # 实验设计文档（目的/假设/参数）
│   │   └── reports/                  # 实验报告（日期前缀，结果/分析）
│   ├── architecture_and_algorithm.md # 系统架构与算法详解
│   ├── cpp_acceleration.md           # C++ 加速模块构建指南
│   ├── rm65_evaluate_usage.md        # 评估脚本使用说明
│   ├── rm65_mpc_ilqr_core.md         # MPC+iLQR 核心机制
│   ├── rm65_mpc_ilqr_pipeline.md     # MPC+iLQR Pipeline
│   ├── rm65_tennis_report.md         # 项目技术总览
│   ├── rm65_mpc_fast_group_report.md # 组会汇报材料
│   └── r1d_v12_usage.md              # R1D×V12 使用/复现/限制（T9）
├── results/                          # 输出目录（日志、轨迹、视频）
└── requirements.txt
```

### 可维护性子包（2026-11-21）

仿真/实验链路已拆为深子包，旧模块路径保留兼容 facade（同一对象，不复制实现）：

| 关注点 | 推荐入口 | 兼容路径 |
|---|---|---|
| 模型文件依赖闭包 | `src.robot.model_assets` | `src.robot.model_factory` |
| 模型装配 | `src.robot.model_building` | `src.robot.model_factory` |
| V12 配置解析 | `src.sim.configuration` | `src.sim.v12_config` |
| V12 回合编排 | `src.sim.episode` | `src.sim.v12_episode` |
| 产物/快照/回放 | `src.sim.artifacts` | `src.sim.episode_artifacts` |
| 论文 smoke | `scripts.exp.paper_smoke` | `scripts.exp.run_r1d_paper_smoke` |
| 配对统计 | `scripts.extract.paired_analysis` | `scripts.extract.paired_stats` |
| 论文图表 | `scripts.plot.paper` | `scripts.plot.paper_figs` |

- 新代码优先 import 新包；改兼容路径时必须转发到同一对象，禁止第二份实现。
- 依赖方向：`types ← 实现模块 ← facade`；`src/` 不得 import `scripts/`；`artifacts` 不反向依赖 `episode`；import 期不得加载模型/启动仿真/写文件。
- 设计/验收记录见 `docs/architecture/2026-11-20-sim-experiment-decomposition-result.md`。

## Skills 参考

项目包含 8 个 Skill，位于 `skills/` 目录。Agent 在对应场景下应加载相应 Skill：

| Skill | 文件 | 用途 | 触发条件 |
|-------|------|------|---------|
| 代码框架设计 | `skills/framework_design.md` | 设计代码架构、模块归属、接口定义 | 创建/重构模块时 |
| 文件管理 | `skills/file_management.md` | 文件创建/移动/命名规范、目录结构映射 | 添加/移动文件时 |
| 仿真运行 | `skills/sim_run.md` | iLQT 训练、MuJoCo 评估、轨迹回放 | 启动仿真/训练时 |
| 实验设计与数据管理 | `skills/experiment_design.md` | 批量运行脚本模板、CSV/NPZ 数据规范、三层架构（包装/运行/提取） | 运行批量实验时 |
| 论文图表生成 | `skills/figure_generation.md` | 8 张 IEEE RAL 论文图（系统/算法/关节/命中率/Tube/实时/诊断）| 生成论文图表时 |
| 论文撰写 | `skills/paper_writing.md` | IEEE RAL 结构、中文草稿→英文翻译、符号表 | 撰写论文时 |
| 论文审稿与迭代 | `skills/paper_review.md` | 6 维自审查单、审稿报告模板、迭代工作流 | 审查论文草稿时 |
| 实验记录 | `skills/experiment_log.md` | 实验后自动生成记录：读取CSV→聚合统计→Agent 数据观察结论+人工分析决策→更新索引 | 运行批量实验后 / "记录实验" |

### 实验数据目录
- 所有实验数据存放在 `experiment_data/` 目录
- 按 `exp1~exp12` 编号组织，每组含 `config.yaml` + `results.csv` + `raw/`
- 实验设计文档: `docs/experiments/design/expN_*.md`
- 实验报告: `docs/experiments/reports/YYYY-MM-DD_expN_*.md`
- 详见 `experiment_data/README.md` 和 `docs/experiments/README.md`

## 核心算法说明

### MPC + iLQR + Tube 三层框架

- **MPC 外循环**: 每 `replan_interval` 步重规划，分 far/mid/near 三阶段自适应迭代次数
- **iLQR 内循环**: 后向传递计算增益 K_k, k_k + 前向传递线搜索更新轨迹
- **Tube 鲁棒层**: 空间走廊式代价（不绑定时间-空间对应），候选击球窗口以 best_k 为中心

### iLQR（迭代线性二次调节器）
- **后向传递**: Riccati 递推，从终端时刻到初始时刻计算增益矩阵 K_k, k_k
- **前向传递**: 用线搜索更新轨迹和控制序列（MPC 模式跳过线搜索，固定 alpha=0.5）
- **终端代价**: 惩罚末端执行器偏离期望击打点（位置 + 速度 + 法向量）
- **运行代价**: 惩罚过大的控制力矩 + 关节加速度 + 控制变化率
- **正则化**: Levenberg-Marquardt 风格（mu_min=1e-6, mu_max=1e10, delta_0=1.6）
- 终端代价形式（`src/ilqt/cost_terms.py::TerminalHit`，实测对齐）：
  ```
  l_terminal(x) = ½||p_ee(x) - p_hit||²_Q_p + ½||v_ee(x) - v_hit||²_Q_v + ½·Q_n·||n_racket - n_des||²
  ```
  其中 p_ee 为末端位置，p_hit 为击打点位置，v_ee 为末端速度，v_hit 为期望击打速度，
  n_racket/n_des 为拍面实际/期望法向量（Q_n=0 时禁用，normal_weight=5e5）

### Tube-based Robust Hitting
- 候选击球窗口：以 best_k 为中心，window_half_ms 为半宽（默认 50ms）
- 空间走廊式代价（不绑定时间-空间对应，v8 轻量版）：
  仅保留**垂直偏离的 hinge loss**：`½·s_k·Q_p_tube·max(0, ‖P_⊥(p_ee - p_ball,k)‖ - r_racket)²`
  （`src/ilqt/tube_cost.py::_compute_tube_cost_at_k`）；走廊半宽 = 拍半径 0.12m，
  走廊内零代价（甜区物理松弛），沿球轨迹线方向的超前/滞后不惩罚
- Softmin 终端聚合：窗口内多候选终端代价取 softmin（β=5.0，`TubeConfig.softmin_beta`），
  候选代价含位置/速度/法向三项；速度方向与法向对齐**由终端承担，不在走廊项内**
- ⚠️ 历史文档曾描述"不确定性管道 σ(t)=σ₀+σᵥt+σₐt²"与"走廊三项代价"，
  **当前代码均未实现**，写作与文档引用时不要使用（详见 paper/discussion/2026-09-11 §9）

### 多层安全滤波
- **X 平面墙预判**：臂不越过身体中线（X≥-0.1），越界 PD 推回
- **关节约束**：位置/速度/加速度/力矩四重限制
- **TCP 速度硬限制**：max_tcp_speed = 1.8 m/s（仿真默认，default.yaml）。TCP 1.0 m/s 仅真机部署（`--limits-config`）；exp16 重跑（200 seeds）验证 TCP 1.0 使命中率降至 36.4%（vs 1.8 = 85.4%），挥拍速度被压到 0.87 m/s（详见 `docs/experiments/reports/2026-09-10_exp16_v12_limits_rerun.md`）
- **逐步安全滤波**：β = [0.8, 0.6, 0.4, 0.2, 0.0]，找到最大可行控制
- **终段豁免**：击球前 terminal_exempt_steps 步跳过速度检查（默认 20 步）
- **紧急制动**：所有 β 均失败时施加阻尼力矩 u = -20·qdot（力矩模式）；保持当前角度（位置模式）

### 双模式执行器（Stage -1，已集成至 V11）
- **力矩模式（默认）**：`u = tau`，MuJoCo `actuator` 直接输出力矩到关节。B 矩阵下半块 = `dt * M^{-1}`
- **位置模式（`--position-mode`）**：`u = q_desired`，MuJoCo `general` 执行器内部 PD 闭环 `tau = Kp*(u - q) - Kd*qdot`。B 矩阵下半块 = `dt * M^{-1} * diag(Kp)`，A 矩阵含额外 `-M^{-1}*Kp` 和 `-M^{-1}*Kd` 项
- `configs/default.yaml` 中 `actuator` 节管理 `kp`/`kd` 参数，V11 通过 `env.configure_actuator_mode("position", kp, kd)` 动态切换
- **beta 缩放→位置插值**：力矩模式 `beta * u` 缩放控制量 → 位置模式 `q + beta*(u - q)` 插值（beta=0 保持当前角度）
- **随挥 IK**：位置模式用 `env.solve_ik()` 替代力矩模式的 `J^T*F` PD 控制器
- **TCP 速度检查（位置模式）**：用 `step_from_state` 预测 + 位置插值限速（替代力矩模式的直接缩放）

### 动力学线性化
- 通过 MuJoCo 的 `mj_jac` 和 `mj_rne` 计算雅可比和动力学偏导
- 解析线性化（C++ `linearize_analytical_batch`）— MPC 默认
- 有限差分法数值线性化（开发初期，`--fd` 标志）— 较慢但更鲁棒
- 线性化结果：x_{k+1} ≈ f(x_k, u_k) = A_k δx + B_k δu + ...

### 网球轨迹预测
- 假设网球在重力作用下做抛物线运动（忽略空气阻力）
- 给定球的初始位置和速度，预测球在任意时刻的位置
- 计算击打时刻和击打点：球到达球拍可及范围内的时间点
- serve_box 模式：从 8m×0.2m×0.3m 范围内随机发球

### 噪声注入（`src/utils/noise.py`）
- **模块状态**：已开发，测试通过（17 tests），已通过 exp7（噪声×Tube 消融）和 exp8（KF 恢复）实验集成验证
- **三个纯函数**：
  - `add_observation_noise`：球位置/速度观测噪声，支持标量 std（向后兼容）和 per-axis std（各向异性，如深度方向误差更大），per-axis 优先；Z 坐标 clamp ≥ 0.01m 防止球在地下
  - `add_torque_noise`：力矩执行噪声（暂不在实验中使用）
  - `randomize_init_q`：初始关节角度随机化
- **接口设计**：
  ```python
  # 标量模式（向后兼容）
  add_observation_noise(pos, vel, rng, pos_std=0.05, vel_std=0.3)
  # per-axis 模式（Y 轴深度方向误差更大，模拟深度相机特性）
  add_observation_noise(pos, vel, rng, pos_std_xyz=(0.02, 0.05, 0.02))
  ```
- **噪声特性**：零均值高斯、独立同分布、seed 可复现、不修改输入数组
- **未建模的二阶效应**（经评估暂不修复）：位置/速度相关性、距离相关 std、速度裁剪
- **集成验证**：`scripts/test/test_noise_integration.py`（一次性工具，不进 git），σ_p=0.03/σ_v=0.3 下规划成功率下降 15%，p_hit 偏差均值 125mm

### 感知模块（`src/perception/ball_estimator.py`）
- **模块状态**：已开发，测试通过（16 单元+集成 tests + 7 端到端 pipeline tests），已永久集成到 `RM65Env`
- **架构**：6D 线性卡尔曼滤波器，状态 x = [px, py, pz, vx, vy, vz]，全状态观测
- **过程模型**：匀速 + 重力（g=9.81），F 矩阵考虑重力加速度对速度的衰减
- **观测模型**：全状态直接观测（位置+速度），H = I₆
- **弹跳保护**：观测 Z < 0.01m 时将位置 slam 为 min(z_obs, 0.01)，速度 Vz > 0 时保持（反弹），Vz ≤ 0 时置零（落地）
- **per-axis R 矩阵**：观测噪声协方差支持标量（各向同性）和 per-axis std（各向异性，精确匹配 exp8 五级噪声）
- **RM65Env 集成方式**（零侵入，默认关闭）：
  ```python
  env = RM65Env(estimator_config={"enabled": True, "obs_pos_std": 0.05, "obs_vel_std": 0.3})
  pos, vel = env.get_ball_state()   # 返回 KF 滤波后的估计值
  pos = env.get_ball_pos()          # 快捷方法
  vel = env.get_ball_vel()          # 快捷方法
  ```
  - `estimator_config=None`（默认）：直接读真值，零开销
  - `estimator_config` 启用时：`reset()` 自动清空 estimator，`get_ball_state()` 注入噪声→KF update→返回估计
- **dt 时序陷阱与修复**（exp8 墙钟时间 bug）：
  - 问题：`BallEstimator.update()` 用 `perf_counter()` 墙钟时间（~20ms）作为预测 dt，物理仅 5ms → 66mm 系统偏差
  - 修复：wrapper 中每次 `update` 前强制 `_last_update_time = perf_counter() - dt` → 偏差降至 7.5mm
  - 根本原因：KF 内部使用墙钟时间假设实时调用，但仿真中物理步长固定 5ms
- **exp8 核心结论**（10,000 runs, 2h27min）：
  - off+kf: 52.2-52.6%（性能税 -20~29pp，根因 7.5mm 残留偏差 + 每步 2 次 update）
  - lo+kf: 13.4-15.2%（绝对恢复 +12-14pp, 相对恢复 ~17%）
  - anis+kf: 8.0-10.8%（意外好，per-axis R 建模有效）
  - mid/hi+kf: 1.2-5.2%（恢复微弱）
  - Tube 无交互效应（与 exp7 一致）
- **三层感知架构**：仿真层真值 → 实验层噪声注入（`add_observation_noise`）→ 感知层滤波（`BallEstimator`）→ 规划层消费（`get_ball_state`）
- **测试文件**：
  - `tests/test_ball_estimator.py`：16 个单元+集成测试（初始化/预测/更新/弹跳/per-axis R/收敛性）
  - `tests/test_estimator_pipeline.py`：7 个端到端 pipeline 测试（噪声→KF→规划链路验证）

## 优化策略
- **雅可比转置初始控制（JT warm-start）**：使用 `J^T * (p_hit - p_ee)` 生成初始控制序列，远优于零/常数力矩初始猜测
- **分阶段迭代**：far 阶段仅 JT 控制（零 iLQR 开销），near 阶段减少迭代数 + 启用 hard_constraints
- **R 退火**：控制代价 R 从击球前逐步衰减（r_decay_ratio=0.40），关节1额外衰减 10×
- **后摆策略**：五次多项式后摆轨迹，增大挥拍行程达到更高末端速度
- **随挥（V5）**：击球后 60 步（300ms）内末端沿来球反方向加速，随挥长度 0.5m
- **权重调度**：far 阶段 Q_p×5, Q_v×3；near 阶段 Q_p×8, Q_v×120

## 构建与运行命令
- 创建 conda 环境: `conda create -n mujoco_tennis python=3.11 -y`
- 激活环境: `conda activate mujoco_tennis`
- 安装依赖: `pip install -r requirements.txt`
- 编译 C++ 扩展: `python setup.py build_ext --inplace`
- Linux 设置 MuJoCo 库路径: `export LD_LIBRARY_PATH="$(python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))'):$LD_LIBRARY_PATH"`
- 运行 MPC 仿真（力矩模式，默认）: `python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7`
- 位置模式仿真: `python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --position-mode`
- 离线测试: `python scripts/rm65_mpc_v12.py --serve-box --ball-speed 9`
- 真机限位部署: 追加 `--limits-config configs/real_robot.yaml`（TCP 1.0 m/s；默认仿真用 TCP 1.8）
- 真机入口机器人描述: 追加 `--robot-config configs/robots/rm65.yaml`（默认即此文件，显式与缺省行为一致；阶段 1 仅支持 RM65）
- TCP 软惩罚实验: 追加 `--Q-tcp-soft 5000`（默认 0 禁用）
- 关节安全扫描: `python scripts/scan_joint_safety.py`
- R1D 右臂闭环仿真（阶段 3，离线，双侧渲染）: `python scripts/rm65_mpc_v12.py --robot-config configs/robots/r1d_right.yaml --runtime-config configs/robots/r1d_sim_runtime_right.yaml --sim-task-config configs/r1d_sim_right.yaml --output results/r1d_episode_right --seed 42 --no-plot`（加 `--viewer` 在产物写完后 0.2× 慢放循环回放；R1D 路径只接受 --robot-config/--runtime-config/--sim-task-config/--output/--seed/--no-plot/--viewer/--log-level，其余旧参数退出码 2；左侧把 right 换成 left，仅作渲染/短回合验证）
- R1D 固定可达案例（阶段 3 验收，右臂）: `configs/scenarios/r1d_stage3_reachable.yaml`（右臂三路径、seed 42、expected_hit_type: active）
- R1D×V12 固定案例（2026-11-19 硬验收，右臂，两模式真实拍面 active）: 见 `docs/r1d_v12_usage.md` §4；torque/position 均需 `--robot-config configs/robots/r1d_right.yaml --seed 42 --no-plot --serve-box --ball-speed 7` 加 `--task-overrides`（h270/fixed260 等）
- R1D×V12 论文 smoke: `python scripts/exp/run_r1d_paper_smoke.py --manifest configs/experiments/r1d_paper_smoke.yaml --output experiment_data/r1d_v12_parity/paper_smoke`（详见 usage 文档 §8）
- R1D T7 调参（T0–T4，仿真参数研究；不替代 T7/paper 证据）:
  - 生成/校验阶段任务: `python scripts/exp/run_r1d_tuning.py --config configs/experiments/r1d_v12_tuning.yaml --phase P0 --workers 1 --dry-run`
  - 单机真实运行: `python scripts/exp/run_r1d_tuning.py --config configs/experiments/r1d_v12_tuning.yaml --phase P0 --workers 1 --limit 2`
  - 提取统计: `python scripts/extract/extract_r1d_tuning_results.py --catalog experiment_data/r1d_v12_tuning/<campaign_id>/catalog.json --phase P0`
  - 详见 `docs/experiments/design/r1d_v12_tuning_construction_plan.md`；P0 gate 前不要启动正式 campaign。
- 多机器人关节查看器: `python scripts/tools/rm65_joint_viewer.py`（默认 RM65；加 `--robot-config configs/robots/r1d_right.yaml --racket-config configs/rackets/blade100_v9_reference.yaml` 查看 R1D 7 滑条）
- 运行测试: `pytest tests/`
- 代码检查: `ruff check src/ tests/ scripts/`
- 类型检查: `mypy src/`
- 真机接口测试（逐个 API 验证）:
  - 连接测试: `python scripts/tools/test_real_robot/01_connect_disconnect.py`
  - 读关节: `python scripts/tools/test_real_robot/02_read_joints.py`
  - 回零位: `python scripts/tools/test_real_robot/04_send_zero_pose.py`
  - 完整清单: `scripts/tools/test_real_robot/README.md`

### R1-A7-D 双侧渲染 / 右臂控制（阶段 3）

- 入口：`scripts/rm65_mpc_v12.py` 在 R1D 模式（`--robot-config` 指向 `configs/robots/r1d_*.yaml`）经 `src/sim/r1d_runner.py::run_r1d_episode` 执行「预测 → MPC/iLQR 重规划 → 安全滤波 → 仿真执行 → 物理接触判定」闭环，产物 `r1d_episode.json`（schema `r1d_sim_episode_v1`）+ `r1d_episode.npz`（`X(N+1,14)`/`U(N,7)`/`ball_pos(N+1,3)`/`ball_vel(N+1,3)`/`t(N+1)`）。
- 模型：单侧主动臂 + 对侧**无关节静态渲染臂**（对侧臂烘入待机姿态后删除 joint/actuator，`nq/nv/nu=7` 不变）；地面/白线/落地支撑柱按 RM65 配置加入模板。右臂为固定案例主动臂，左臂只作渲染/短回合验证。
- 配置分层：描述 `configs/robots/r1d_{left,right}.yaml`（阶段 2，非临时数值）；运行参数 `configs/robots/r1d_sim_runtime_{left,right}.yaml`（仿真临时值，全部 provisional）；仿真任务 `configs/r1d_sim_{left,right}.yaml`（来球/工作区/MPC/代价）；固定可达案例 `configs/scenarios/r1d_stage3_reachable.yaml`（右臂三路径、seed 42、expected_hit_type: active）。
- 本机实测（2026-11-18，Windows/py3.11/CPU）：右固定案例 seed 42 真实命中 `hit_type=active`（step 89、拍面接触速度 0.574 m/s > 0.3、击球帧球心—拍心距离 3.09 cm、111 控制步、`mpc_done=true`、禁止机身接触 0 帧），同配置同 seed 连跑 3 次逐位一致；左侧改为渲染/短回合验证（允许未命中）。规划耗时属离线仿真量级（右固定案例首 plan ≈6.5–8 s、整回合 ≈8–10 s），**不得称实时**。
- 验收状态：阶段 3 初版于 2026-11-16 以左侧固定案例通过（历史证据见 `docs/experiments/reports/2026-11-16-unitree-stage3.md`）；2026-11-18 按“双侧渲染、右臂验收”重标定后，`tests/test_r1d_closed_loop.py` 4 passed（右固定案例 active + 3 次逐位一致、左短回合、RM65 回归），全量 `pytest tests/` **1271 passed, 0 skipped（148.67 s）**，`--viewer` 真实窗口标题 `MuJoCo : r1d_right_tennis_scene` 已验证；离屏渲染见 `results/r1d_episode_right/scene.png`。

### R1D × V12 Parity（阶段 4 / T0–T9，2026-11-19）

- 入口：同一 `scripts/rm65_mpc_v12.py`；`--robot-config configs/robots/r1d_right.yaml` 时经
  `src/sim/v12_config.py`（T3）→ `src/sim/v12_robot_adapter.py`（T4）→ `src/sim/v12_episode.py`（T5）→
  `src/sim/episode_artifacts.py`（T6）执行共享 V12 管线；`src/sim/r1d_runner.py` 旧 stage3 入口保留兼容。
- 模型/维度：右臂 7 主动 DOF + 自由球；执行环境 `nq=14/nv=13`，规划环境 `nq=nv=7`，`nu=7`；
  左臂固定姿态静态渲染。R1D 执行侧球弹跳在 `ProfileSimEnv.step()` 中与 RM65 解析规则逐式一致
  （`z<r & vz<0 → z=r、vz=-vz*0.75、vx/vy*0.95`，r=0.033）。
- 配置分层：描述 `configs/robots/r1d_right.yaml`；V12 runtime `configs/robots/r1d_v12_runtime_right.yaml`
  （provisional）；任务覆盖 `configs/r1d_v12.yaml`；球拍 `configs/rackets/blade100_v9_reference.yaml`
  （默认）/`rm65_legacy.yaml`（旧拍对照）；冻结案例 `configs/scenarios/r1d_v12_active.yaml`。
  优先级：原 V12 解析 → R1D 稀疏覆盖 → 显式 CLI/`--task-overrides`。
- 球拍：`RacketProfile` 为唯一物理来源（几何/质量/COM/惯量/安装/来源）；TCP=拍面几何中心；
  视觉/碰撞/惯量同源。旧拍从 `src/robot/rm65_model.xml` 导出（provenance=`legacy_model`）；成人拍
  参考 Wilson Blade 100 V9（穿线质量 0.316 kg，估计惯量/安装，T7 装配标定后改 measured）。
- 产物：`v12_episode_v2` JSON/NPZ（含 `robot_id/mode/racket_id/joint_names/config_sha256/input_sha256/
  seed/backend/hit.contact_events/failure_reason`）+ `snapshot/` 源配置/模型快照；旧 RM65 输出与旧
  R1D `r1d_sim_episode_v1` 兼容。ContactEvent 仅 `distance_m<=0` 记 physical；正距离 margin 只进
  proximity；失败回合也落盘。回放优先快照，模型哈希不符拒绝。
- 硬验收（seed 42，固定场景）：torque step259 face 1.7893 m/s、position step255 face 0.8412 m/s，
  两模式 `physical_hit_type=active`、`failure_reason=null`、禁止碰/紧急停止 0；`tests/test_r1d_v12_acceptance.py`
  3 passed。两模式 wall 约 59–95 s，首 plan 36–61 s（Python FD），**不得称实时**。
- 留出集（seeds 0–9 × 两模式，20/20 status=ok，无删行）：torque 10/10 active 但接触后 7–11 步
  safety_stop；position 3/10 active；如实报告，不设下限、不反向调参。
- 限制：R1D 关节阻尼/armature 在 V12 路径按 estimated 注入（R1D URDF 未声明，参考 RM65 同口径，
  不改 XML/URDF；替换官方值需重跑验收/留出）；R1D X 墙未启用（由命名保护接触对承担）；左臂仅渲染；
  未装 unitree_sdk2、未连真机。全量测试 12F+3E 为 T0 既有旧测试，逐 ID 见
  `docs/experiments/reports/2026-11-18-r1d-v12-parity.md` 与 T9 报告。
- 论文链路：`scripts/exp/run_r1d_paper_smoke.py`（manifest 驱动，19 组+3 额外依赖，每 cell ≥2 共同
  seed 100/101）→ extract physical/legacy → `paper_figs.py --data-root/--out/--fig table3` /
  `render_swing_hero.py`；本任务只做 smoke，未跑完整批量，不改 `paper/` 或旧 `experiment_data/exp*`。
- 完整使用/复现/限制：`docs/r1d_v12_usage.md`。

## 批量实验架构

新增实验采用**主 Agent 创建脚本 + experiment-runner subagent 启动**的分工模式。
脚本模板参考见 `skills/experiment_design.md` § 新建实验工作流。

### 三层架构

| 层 | 文件模板 | 谁负责 | 职责 |
|----|---------|--------|------|
| 包装 | `scripts/exp/_run_expN_*.py` | 主 Agent | monkey-patch 约束 → 构建 sys.argv → 调主脚本 |
| 运行 | `scripts/exp/run_expN_batch.py` | 主 Agent | 遍历参数矩阵 → subprocess → UTF-8 日志 |
| 提取 | `scripts/extract/extract_expN_results.py` | 主 Agent | regex 解析日志 → results.csv + 命中率汇总 |
| 启动 | tmux 后台 | experiment-runner subagent | mkdir → tmux new-session → 立即返回 |

### 参考实现（复制即改）

| 实验类型 | 包装参考 | 运行参考 | 提取参考 |
|---------|---------|---------|---------|
| 豁免约束 + 离线 | `_run_exp1_v3_exempt.py` | `run_exp1_v3_batch.py` | `extract_exp1_v3_results.py` |
| 严格约束 + 离线 | `_run_exp2_v3_strict.py` | `run_exp2_v3_batch.py` | `extract_exp2_v3_results.py` |
| V11 + 实时（有 `__RESULT__`） | 不需要 | `run_exp11_batch.py` | `extract_exp11_results.py` |

### 新建实验流程

1. **主 Agent 建目录 + 脚本**：创建 `experiment_data/expN_<name>/raw/` + `config.yaml`，编写设计文档 `docs/experiments/design/expN_<name>.md`，编写包装/运行器/提取脚本（参考 `skills/experiment_design.md` § 新建实验工作流）
2. **主 Agent dispatch subagent**：传入 `experiment_id`、`data_dir`、`raw_dir`、`batch_script`、`extract_script`、`workers` 6 个参数
3. **subagent 启动 tmux**：执行 4 个 bash 命令（预检→mkdir→断点检查→tmux），立即返回确认信息
4. **主 Agent 后续检查**：`test -f <DATA_DIR>/_.COMPLETE && echo DONE || echo RUNNING`

### 常见坑

| 坑 | 现象 | 原因 | 解决 |
|----|------|------|------|
| UTF-16LE 日志 | regex 匹配不到中文 | 旧 PowerShell `Tee-Object` 编码 | 已迁移到 Python `subprocess` + `encoding="utf-8"`（V11 batch 脚本） |
| 离线脚本无 `__RESULT__` | 提取脚本报 KeyError | 离线脚本只输出 step log | 用离线专用提取脚本（解析 `球拍击球!` 行） |
| monkey-patch 不生效 | 约束未改变 | import 顺序错误 | patch 必须在 `import main_mod` **之前** |
| 并行跑崩 | MuJoCo segfault | 多进程共享 GL context | 确保 `--no-plot` 关掉所有渲染 |

## 编码规范
- **所有代码注释、docstring 使用中文**
- 使用 `numpy` 进行数组运算，禁止对数组使用原生 Python 循环
- MuJoCo 模型定义在 `src/robot/rm65_model.xml`，是 DOF 数和关节顺序的唯一事实来源
- 可调参数放在 `configs/*.yaml` 中，不要硬编码
- 日志使用 Python `logging` 模块，不要用 `print`
  - **例外（CLI/TUI 工具）**: `scripts/` 下的交互式工具（如 `trajectory_studio.py`、`inspect_trajectory.py`、`replay_trajectory.py`）可用 `print()` 输出用户界面。
    理由: `logging` 走 stderr，会污染用户交互体验；CLI 工具的 stdout 是用户界面的一部分。
    约束: 仅限操作员面向的提示、菜单、报告输出；错误诊断/调试信息仍应用 `logging`。
- 测试文件与 `src/` 结构对应，放在 `tests/` 下
- 导入使用绝对路径：`from src.ilqt.solver import ILQTSolver`
- 文件路径使用 `pathlib.Path`，不拼接字符串

## 跨平台注意事项
- **Windows**: MuJoCo 查看器原生支持，使用 `mujoco.viewer.launch_passive()`
- **Ubuntu**: 同样 API；无头服务器上设置 `MUJOCO_GL=osmesa` 或 `egl`
- 不要使用 `glx` 或平台特定的渲染调用
- 文件路径使用 `pathlib.Path`，不要拼接字符串
- **中文路径问题**：Windows 上 MuJoCo C 层 (`mj_loadXML`) 无法打开含非 ASCII 字符的路径。
  所有 `mujoco.MjModel.from_xml_path()` 调用必须替换为 `load_mujoco_model()`（位于 `src/utils/mujoco_loader.py`），
  该函数在 Win32 + 非 ASCII 路径下自动复制模型到临时 ASCII 目录加载，Linux 上直接加载零开销。

## MuJoCo 关键注意事项
- **`range` 属性使用角度（degrees）**：MuJoCo 3.8+ 的 `range` 属性以度为单位，会自动转换为弧度。例如 `range="-180 180"` 对应 ±π，而非 `range="-3.14 3.14"`（后者仅给出 ±3.14°）
- **`ctrlrange` 与力矩裁剪**：前向传递和 `env.step()` 中必须使用 `model.actuator_ctrlrange` 裁剪控制，不要硬编码
- **自碰撞**：手臂和躯干的 geom 需设置 `contype="0" conaffinity="0"` 以避免碰撞约束阻止运动
- **积分器**：使用 `integrator="implicitfast"` 可提高大扭矩下的仿真稳定性
- **模型加载**：始终通过 `src/utils/mujoco_loader.py` 的 `load_mujoco_model()` 加载模型，而非直接调用 `mujoco.MjModel.from_xml_path()`

## 核心算法脚本参考

本项目的核心算法实现在以下脚本中：

| 脚本 | 用途 | 关键特性 |
|------|------|---------|
| `scripts/rm65_mpc_v12.py` | ★ 最新版本（V12） | EpisodeRunner 管线架构 + MPCController 策略化 + 可组合组件；7 m/s 命中率 85.4%、9 m/s 95.9%（200 seeds，exp13/15 重跑） |
| `scripts/rm65_mpc_v11.py` | V11 薄壳（29 行） | 委托到 V12 main()，行为一致 |
| `scripts/rm65_mpc_ilqr_5_5.py` | Tube/iLQR 基线 | 工具脚本依赖基类 |
| `scripts/sim/rm65_mpc_ilqt.py` | 简化 MPC+iLQR | 无 Tube，基础两阶段 iLQR |
| `scripts/sim/train_ilqt.py` | 离线训练入口 | 单次 iLQR 优化 + 保存轨迹 |
| `scripts/tools/rm65_joint_viewer.py` | 关节调节查看器 | position 执行器，拖动滑条控制关节角 |

> V6-V10 + tube 变体 + 旧实验脚本已归档至 `scripts/archive/`（详见 `archive/README.md`）

## 真实部署架构（Real Robot Deployment）

### 概述
将 MPC+iLQR+Tube 框架从 MuJoCo 仿真迁移到真实 RM-65B 双臂机械臂。
核心挑战：力矩→位置控制转换、动捕感知、坐标系标定、动力学差异。

- **控制模式**: 位置控制（角度指令），MPC 用 MuJoCo PD 执行器规划 q_desired 轨迹
- **感知**: 动捕/相机（待选定）追踪网球位置 → 卡尔曼滤波 → 抛物线轨迹预测
- **规划计算**: `PlanningEnv`（`src/ilqt/planning_env.py`）基于 MuJoCo 做 FK/Jacobian/前向仿真
- **坐标系**: 通过 `configs/real_robot.yaml` 标定真实底座位姿（位置+旋转）

### 模块结构
```
src/real/                              # 真机部署模块（纯真机接口，不含 MuJoCo 仿真）
├── __init__.py
├── config.py                          # RealRobotConfig（控制器安全参数/PD增益/感知配置，from_yaml）
├── robot_interface.py                 # Realman SDK 封装（rm_movej_follow 角度控制 + 连接时配置控制器安全）
├── torque_to_position.py             # 力矩→位置积分器（备用，位置模式不用）
├── adaptive_timer.py                 # 在线自适应频率控制（EMA 平滑）
├── safety_monitor.py                 # 软件层安全检查（关节位置/速度/TCP 超限）
├── ball_sensor.py                    # BallSensor ABC + SimulatedBallSensor（动捕/相机抽象接口）
├── ball_perceiver.py                  # BallPerceiver（sensor → 有限差分速度 → KF 滤波 → pos/vel）
├── robot_arm_protocol.py              # RobotArmInterface Protocol（@runtime_checkable，真机/Mock 共同接口）
├── fake_robot.py                      # FakeRobot Mock 实现（简单一阶动力学，测试用）
├── real_runner.py                     # RealRunner 真机主循环（start/step/stop 分步 + run_episode 编排）
├── runner_factory.py                  # 工厂函数（build_robot_limits + build_solver + build_real_robot_mpc_config + 共享常量）
├── robot_executor.py                  # RobotExecutor 适配器（RobotArmInterface → ExecutorComponent）
├── perception_adapter.py              # PerceptionAdapter 适配器（BallPerceiver → PerceptionComponent）
├── safety_adapter.py                  # SafetyAdapter 适配器（SafetyMonitor → SafetyComponent）
├── resample_strategy.py               # 轨迹重采样策略（时间轴拉伸 + 三次样条插值）
├── trajectory_types.py                # 重演轨迹数据结构（ReplayTrajectory）
├── trajectory_source.py               # 轨迹源接口（TrajectorySource Protocol）
├── trajectory_sink.py                 # 命令消费 Sink 链（TeeSink Composite + 责任链）
└── trajectory_recorder.py             # 轨迹记录器（仿真侧记录，真机侧重演）
src/ilqt/
└── planning_env.py                    # MPC 规划计算环境（MuJoCo 纯计算，不接触真机硬件）
configs/
└── real_robot.yaml                    # 真机配置（7节+丰富注释，实验时频繁调整）
```

### 各模块职责

#### `config.py` — RealRobotConfig
- 控制器安全参数：collision_stage / torque_limit / max_tcp_speed / max_line_acc
- 位置模式 PD：kp / kd / enable_feedforward
- 感知参数：sensor_type / pos_noise_std / vel_noise_std
- 关节零位偏移：仿真 vs 真实关节零位差异
- `from_yaml()` 支持 YAML 度→弧度自动转换（q_lower/q_upper）

#### `robot_interface.py` — RobotInterface
- 封装 Realman SDK：`rm_get_joint_degree()` 读角度，`rm_movej_follow()` / `rm_movej_canfd()` 写角度
- `connect()` 后自动配置控制器安全参数（碰撞灵敏度/自碰撞/力矩限制/TCP 速度）
- 内部处理弧度↔角度转换，对外统一弧度制
- 关节速度：数值微分（SDK 状态字典实测不可靠，错误码 165/-3）

#### `ball_sensor.py` — BallSensor(ABC) + SimulatedBallSensor
- ABC 接口：`start()` / `stop()` / `get_latest() → (pos, ts)` / `is_running`
- `SimulatedBallSensor`：push 模式（测试+MuJoCo 仿真用）
- 未来实现：`OptiTrackSensor` / `RealSenseSensor`

#### `ball_perceiver.py` — BallPerceiver
- Pipeline: `BallSensor.get_latest()` → 有限差分速度 → `BallEstimator` KF 滤波 → (pos, vel)
- 有限差分噪声自动缩放：σ_v = σ_p·√2/dt_obs
- 挂钟时间同步（修复 exp8 dt 陷阱）
- 过时数据短路（避免零速度注入 KF）

#### `safety_monitor.py` — SafetyMonitor
- 三重检查：关节位置超限 / 关节速度超限 / TCP 速度超限
- 失败时委托 `RobotInterface.slow_stop()` / `emergency_stop()`

#### `planning_env.py` — PlanningEnv（位于 `src/ilqt/`）
- MPC 规划计算环境，基于 MuJoCo 纯计算（不接触真机硬件）
- 实现 `RobotEnv` Protocol：FK / Jacobian / step_from_state / solve_ik
- 无球物理/无左臂PD/无碰撞（全禁用，碰撞由控制器固件负责）
- 支持力矩模式 + 位置模式（`configure_actuator_mode`）

#### `robot_arm_protocol.py` — RobotArmInterface Protocol
- `@runtime_checkable` Protocol，真机（RobotInterface）与 Mock（FakeRobot）的共同接口
- 方法：`connect()` / `disconnect()` / `send_joint_angles()` / `get_joint_state()` / `slow_stop()` / `emergency_stop()`

#### `fake_robot.py` — FakeRobot Mock
- `RobotArmInterface` 的 Mock 实现，简单一阶动力学（角度命令低通跟踪）
- 测试用，不接触真实硬件

#### `real_runner.py` — RealRunner
- 真机部署主循环，分步 API：`start()` / `step()` / `stop()`
- `run_episode()` 编排：初始化 → 感知循环 → MPC 规划 → 执行 → 安全检查
- 内部组装 EpisodeRunner 管线（PerceptionAdapter + RobotExecutor + SafetyAdapter）

#### `runner_factory.py` — 工厂函数
- `build_robot_limits()`：从 RealRobotConfig 构建 RobotLimits（关节限位/TCP/dt）
- `build_real_robot_mpc_config()`：构建真机专用 MPCConfig（从 YAML 读取可调参数）
- 重导出 `build_solver`（纯 ILQTSolver 工厂属于 ilqt 层）
- 共享常量：DT / INIT_Q / KP / KD / SHOULDER_POS / WORKSPACE_RADIUS（对齐 V11 真机配置）

#### 适配器三件套（Adapter Pattern）
- `robot_executor.py` — `RobotExecutor`：RobotArmInterface → ExecutorComponent（下发角度命令）
- `perception_adapter.py` — `PerceptionAdapter`：BallPerceiver → PerceptionComponent（读球状态）
- `safety_adapter.py` — `SafetyAdapter`：SafetyMonitor → SafetyComponent（安全检查）

#### 轨迹重演模块（仿真→真机桥接）
- `trajectory_types.py`：`ReplayTrajectory` 数据结构（保存/加载/回放）。
  **字段语义（2026-09-12 修正）**：`q_desired` 仅**位置模式**有值（弧度目标角）；
  `u` 为安全滤波后的控制指令（位置模式=目标角，力矩模式=力矩 Nm）；
  力矩模式轨迹 `q_desired` 为空 (0,6)，真机重演需位置模式轨迹或 `--use-actual`
- `trajectory_source.py`：`TrajectorySource` Protocol（装饰器链产出 q_desired 序列）
- `trajectory_sink.py`：命令消费 Sink 链（Composite + 责任链模式，下发/记录/过滤）
- `trajectory_recorder.py`：`TrajectoryRecorder`（仿真侧记录规划/执行轨迹，真机侧可重演）
- `resample_strategy.py`：轨迹重采样策略（时间轴拉伸 + 三次样条插值）

### 三层安全架构
```
Layer 1: 控制器固件（实时，连接时配置）
  rm_set_collision_state / rm_set_self_collision_enable / rm_set_controller_torque_limit / rm_set_arm_max_line_speed

Layer 2: SafetyMonitor（软件，每 tick 检查）
  关节位置/速度/TCP 速度超限 → slow_stop()

Layer 3: 紧急停止（兜底）
  rm_set_arm_stop()（不可恢复）/ rm_set_arm_slow_stop()（缓停）/ 硬件急停按钮
```

### 安全注意事项
1. **紧急停止**：`RobotInterface.emergency_stop()` 调用 `rm_set_arm_stop()`
2. **关节位置限制**：`SafetyMonitor` 检查 q_desired 在 `q_lower`/`q_upper` 范围内
3. **速度限制**：真机比仿真更保守（max_tcp_speed=1.0 m/s）
4. **首次运行**：必须先用 `SimulatedBallSensor` + MuJoCo 端到端验证
5. **渐进步进**：先低速（ball_speed=3）验证，再逐步提高到 7 m/s

### 实施进度
| 阶段 | 状态 | 模块 |
|------|------|------|
| Stage 0 | ✅ | `config.py`（12字段）+ `real_robot.yaml`（7节注释） |
| Stage 1 | ✅ | `robot_env_protocol.py`（Protocol） |
| Stage 2+3 | ✅ | `planning_env.py`（规划计算环境，MuJoCo 纯计算） |
| Stage 4 | ✅ | `robot_interface` + `torque_to_position` + `adaptive_timer` + `safety_monitor` |
| Stage 5 | ✅ | `ball_sensor` + `ball_perceiver` |
| Stage 6 | ✅ | MPCController + EpisodeRunner 管线解耦完成，V12 使用 EpisodeRunner 架构（命中率 4/4 > V11 的 2/4） |
| Stage 7 | ✅ | `real_runner.py`（start/step/stop 分步，8 tests Mock 闭环）+ `run_real_robot.py` 入口 |

### 待确认事项
- **真机 MuJoCo 模型**：当前使用占位模型（rm65_model.xml），真机模型开发中
- **动捕系统**：待选定，`BallSensor` 设计为抽象基类
- **球拍安装**：真机球拍安装方式需测量确认（与仿真中垂直安装是否一致）
- **底座位姿**：需要实际测量后填入 `real_robot.yaml`

### R1-A7-D 单臂驱动（阶段 4，待实机验收）

- **范围与状态**：Unitree R1-A7-D 整机接口下的单臂 7 关节驱动**软件层**（fake 全覆盖 + 本机真实 SDK 离线序列化/CRC 向量，387 tests / 12 文件）；G2 离线验收已通过（2026-11-17，SDK 序列化为 R4 条件通过——评审后序列化布局证据降级为"偏差已记录"，见 manifest `serialized_length_note`）。团队评审（2026-11-17，`2026-11-17-stage4-review.md`）0C/10I/36M → 同日修复轮全关（Important 修复带判别力红线验证）；复审（2026-11-18，`2026-11-18-stage4-acceptance-review.md`）2 P1 + 4 P2 → 同日全关（发布节奏限频/停止登记撤销未发布帧/退权窗口急停升级/验收阈值必填/同帧配对/受限速回程，均带红线验证）；第二轮复验 2 Blocking（超期判据与驱动节奏互斥、同一反馈帧重复计入）→ 同日全关（判据改"错过半拍以上"、帧身份去重，均带红线验证）。**G3 实机只读 / G4 运动前冻结 / G5 实机验收均未启动——未实机验证，不宣称实机能力**。
- **入口与工厂**：现场诊断工具 `python scripts/tools/test_unitree_r1d.py`（--mode read_only|tracking，四强制参数，tracking 需 G4 冻结配置否则如实失败）；程序构造 `src/real/r1d_factory.py::build_r1d_arm`（必填 `acquire_timeout_s`，诊断与驱动共享同一 `clock`；RM65 工厂 `build_robot_arm` 拒绝 R1D profile，`run_real_robot.py` 对 R1D 的拒绝未放开）。
- **协议事实来源**：`configs/robots/r1d_protocol_manifest.yaml`（G1 冻结：hg LowCmd_ 35 槽 rt/lowcmd、左 15-21/右 22-28、非标准 CRC32；实机行为层 null + Q1-Q11 问询清单，G3/G4 前禁代填）。硬件数值载体：`configs/robots/r1d_hardware_{left,right}.yaml`（校准/限值/timing 全 null，待 G4 现场冻结）。
- **位置语义**：`q_sdk = sign·q_model + offset`（逐关节，模型序 = `profile.active_joint_names`，单位 rad；速度仅变符号）；dq/tau 恒 0（除显式槽位策略），不搬仿真重力补偿。
- **停止与看门狗**：五类看门狗（命令过期/状态过期/周期超时/控制权丢失/未确认停止）；停止 = 有限停止帧序列 + 反馈确认，未确认 → FAULT 终态不主动退权（机载恢复未公开）；失联/超时无源即禁用并写 capability_notes。发布节奏 = 每控制周期至多一帧（期限自实际发布时刻顺延，不追赶）；停止登记后未发布的运动帧在发布锁内复查并撤销；退权窗口的急停升级并入终态（强制 FAULT 且保留锁存）。
- **红线重申**：G3 通过前不连接硬件/不上电/不外发 DDS；G4 全部确认项冻结前禁止 tracking 运动；阶段 3 NPZ（`simulation_only=true`）未经阶段 5 转换校验不得直接送真机；SDK 真实路径仅部署主机（官方 Ubuntu + `unitree_sdk2py@814556d1` + cyclonedds 0.10.2 锁定），本机 11.1.0 仅离线向量验证（R4）。
- **现场规程**：`docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md`（4.9/4.10 待命规程，不构成实机授权）。
- **验收状态**：**阶段 4 实现完成、验收评审已裁决并修复（待实机验收）**——三项 P1 修复（传输会话隔离、停止收尾合并异步故障、跟踪验收运动证据）后全量回归 **1675 passed + 3 skipped**（排除 2 个 C++ ABI 文件；诊断测试已改为受控时间推进，时序结论可复现；合并 main 后的全量结果以本次交付实跑为准，既有 V12 基线失败项不计入阶段 4 交付）；证据见 `docs/experiments/reports/2026-11-18-stage4-p1-fixes.md` + `2026-11-17-unitree-stage4.md`（评审勘误与修复轮节 + §6.6/§6.7/§6.8）+ `2026-11-17-stage4-review.md` 与 `2026-11-18-stage4-acceptance-review.md`（两轮裁决全文）。
