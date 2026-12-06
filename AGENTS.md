# AGENTS.md - Tennis Robot 项目规范

## 项目概述

项目以 **实现真机击球与科学正确性** 为目标，采用 **MPC + iLQR + Tube** 框架。
当前优先推进 **R1D 右臂**，RM65 保留必要支持；离线仿真、软件验证与实机验收分别报告。
RM65 为 12 自由度双臂模型，仅右臂装拍、左臂保持零位；R1D 使用单侧 7 自由度模型。
两者共享适用的规划流程，机体配置、状态映射和硬件生命周期按各自事实维护。

- 末端执行器：球拍面中心 `racket_center` site（RM65 右臂 `r_flange → r_racket_body → r_racket` 链；R1D 绑定见模型说明）
- 状态/控制维度、关节布局、球自由关节索引、球拍几何：见
  [src/robot/README.md §模型维数与关节布局](src/robot/README.md#模型维数与关节布局)
- R1-A7-D 单侧 7 自由度路径：见 [src/robot/README.md §R1D 模型与维度](src/robot/README.md#r1d-模型与维度)
- 第一个任务先读：[docs/README.md](docs/README.md) 与下方“快速导航”

## 语言与注释规范

- **所有代码使用 Python 编写**
- **所有代码注释、docstring 必须使用中文**
- **所有深度思考、设计决策说明使用中文**
- 变量名、函数名、类名使用英文（遵循 Python 命名规范）
- 类型提示（type hints）必须标注在所有函数签名上
- 公有函数必须有中文 docstring（Google 风格）

## 技术栈

- **语言**: Python 3.11+（conda 环境 `mujoco_tennis`）
- **仿真**: MuJoCo 3.9+（mujoco Python 包）— 跨平台 Windows/Ubuntu
- **数值计算**: NumPy, SciPy
- **C++ 加速**: pybind11 — `src/cpp/` 下的 iLQR 核心循环（linearize_analytical_batch, forward_pass, backward_pass），累计 1.50× 加速；构建/回退见 [docs/cpp_acceleration.md](docs/cpp_acceleration.md)
- **可视化**: MuJoCo 内置查看器 + matplotlib（轨迹绘图）
- **包管理**: conda + pip + requirements.txt
- **构建**: `setup.py build_ext --inplace` 编译 C++ 扩展

## 事实来源与边界（硬约束）

以下约束优先于任何文档摘要；局部实现细节在对应模块 README/专题文档维护，本文件只做全局约束与导航。

- **模型单一事实来源**：`src/robot/rm65_model.xml` 定义 DOF 数、执行器与关节顺序（R1D 单侧模板
  `r1d_model_{left,right}.xml` 由工厂生成，`nq=nv=nu=7`，勿手改）。`src/robot/model.xml` 是旧单臂模型，不是主模型。
- **配置分层**：机器人描述、运行参数、仿真任务配置分别维护；未知硬件值显式 `null`，禁止代填；
  仿真临时值（provisional）不得转述为真机权威数值。分层规则见
  [src/robot/README.md §配置分层与事实来源](src/robot/README.md#配置分层与事实来源) 与
  [docs/r1d_v12_usage.md §6 配置分层](docs/r1d_v12_usage.md#6-配置分层)。
- **R1-A7-D 阶段 4 安全/tracking 红线（仅 Unitree R1D 作用域）**：G3 实机只读通过前不连接硬件/不上电/不外发 DDS；
  G4 全部确认项冻结前禁止 tracking 运动；阶段 3 NPZ（`simulation_only=true`）未经阶段 5 转换校验不得直接送真机。
  RM65 真机按既有安全流程执行（`--limits-config configs/real_robot.yaml`、只读脚本前置等）；本文件不新增、不取消
  任何工作流授权；现场规程见 `docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md`。
- **击球支持范围**：R1D 右臂优先；左臂击球兼容验收已退出范围（2026-12-02 用户决策），左侧模型、配置、映射、硬件与通用安全保留，不再要求左臂击球结果兼容。
- **历史结果引用**：历史测试数量/命中率/性能数字必须附日期或指向 `docs/experiments/reports/` 下的报告；
  已失效/无法逐项复核的历史数字不新增、不扩展，引用时以可核实报告为准；确需保留的迁移历史必须显式标注
  “未核实/待确认”并说明不代表当前复测结果。
- **兼容 facade**：旧模块路径保留兼容入口时必须是同一对象转发（`is` 同一对象），禁止第二份实现。
- **未验收能力**：未实机验证的能力不得表述为“已验收/已具备”；离线仿真耗时不得称实时。

## 架构职责与治理约束

修改跨层接口、状态传递或停止流程时，先读[架构职责图](docs/architecture_and_algorithm.md#职责边界与治理方向)；图中治理方向不等于已完成实现，也不要求每个框独立建包。

- **编排**拥有观察、规划、安全准入、执行与停止的流程；算法和物理计算由各自模块实现。
- **规划**拥有计划与热启动状态；预测在专用计算工作区进行，不改写执行环境或设备反馈。
- **执行**维护实际执行事实，区分计划、发布、仿真步完成和硬件反馈；发布后收到反馈不自动等于设备确认了该指令。
- **记录与评价**消费带时间语义的执行事实，沿用唯一物理推进与控制入口；不为记录再推进物理或重算一套控制。
- **跨层数据**通过显式接口传递观测快照和命令，明确时刻、坐标系、单位与状态所有者；不集中成可任意改写的公共变量仓库。规划准入、执行检查与硬件保护各负其责。
- **替换与减法**随新实现退出被替代的重复责任；只对现行支持范围维护兼容。技术债治理不调整现有权重、不放宽安全阈值与原断言；新增控制参数研究按单独批准的范围开展。

## 快速导航（任务 → 先读文档）

| 任务/场景 | 先读 | 再深入 |
|-----------|------|--------|
| 项目总览、文档地图 | 本文件 → [docs/README.md](docs/README.md) | [docs/architecture_and_algorithm.md](docs/architecture_and_algorithm.md) / [R1D 适配介绍](docs/r1d_adaptation_overview.md) |
| 源码模块/依赖/公开入口 | [src/README.md](src/README.md) | 各模块 README（下表） |
| 模型描述、关节布局、资产、球拍 | [src/robot/README.md](src/robot/README.md) | [model_assets/README.md](src/robot/model_assets/README.md)、[model_building/README.md](src/robot/model_building/README.md) |
| 仿真环境/配置解析/回合编排/产物回放 | [src/sim/README.md](src/sim/README.md) | [configuration](src/sim/configuration/README.md)、[episode](src/sim/episode/README.md)、[artifacts](src/sim/artifacts/README.md) |
| 算法、MPC/iLQR/Tube、策略/组件、感知与噪声 | [src/ilqt/README.md](src/ilqt/README.md) | [docs/rm65_mpc_ilqr_core.md](docs/rm65_mpc_ilqr_core.md) |
| 当前管线架构、历史架构与勘误 | [docs/architecture_and_algorithm.md](docs/architecture_and_algorithm.md) | [docs/history/rm65_mpc_ilqr_pipeline.md](docs/history/rm65_mpc_ilqr_pipeline.md) |
| 真机边界层、轨迹重演、R1D 阶段 4 与分级验收 | [src/real/README.md](src/real/README.md) | 机体子包 [rm65](src/real/rm65/README.md) / [r1d](src/real/r1d/README.md)、[docs/unitree_real_acceptance.md](docs/unitree_real_acceptance.md)、[docs/r1d_v12_usage.md](docs/r1d_v12_usage.md) |
| 脚本索引、常用命令、核心算法脚本 | [scripts/README.md](scripts/README.md) | 各脚本子包 README |
| 实验设计/报告/数据 | [docs/experiments/README.md](docs/experiments/README.md) | [skills/experiment_design.md](skills/experiment_design.md) |
| C++ 加速 | [docs/cpp_acceleration.md](docs/cpp_acceleration.md) | [src/README.md](src/README.md) |
| 轨迹回放/回放哈希校验 | [src/sim/artifacts/README.md](src/sim/artifacts/README.md) | [src/real/README.md §轨迹重演](src/real/README.md#轨迹重演字段语义与真机重演) |

## 目录与模块索引

| 目录 | 内容 | 入口 |
|------|------|------|
| `src/` | 模型/动力学/算法/仿真/感知/真机/工具 | [src/README.md](src/README.md) |
| `scripts/` | 仿真入口、实验设施、提取、绘图、工具、归档 | [scripts/README.md](scripts/README.md) |
| `configs/` | 机器人描述/运行参数/任务配置/场景/球拍/实验 manifest | [src/robot/README.md §配置分层](src/robot/README.md#配置分层与事实来源)、[scripts/README.md](scripts/README.md) |
| `tests/` | 单元/回归测试（与 `src/` 结构对应） | [tests/](#测试与验证入口) |
| `docs/` | 文档索引、算法机制、使用/复现/限制、实验设计与报告 | [docs/README.md](docs/README.md)、[docs/experiments/README.md](docs/experiments/README.md) |
| `skills/` | Agent 工作流 Skill（8 个） | [Skills 参考](#skills-参考) |
| `experiment_data/` | 实验数据（按实验编号组织，不入库的原始产物见规范） | [docs/experiments/README.md](docs/experiments/README.md) |
| `paper/` | 论文工作区（独立仓库；主仓仅保留索引/图表，LaTeX 源不随主仓分发） | [paper/README.md](paper/README.md) |
| `assets/` | RM-65B URDF、网格、真机控制资产 | [src/robot/README.md §资产目录](src/robot/README.md#资产目录) |
| `results/` | 运行输出（不入库） | 产物格式见 [src/sim/artifacts/README.md](src/sim/artifacts/README.md) |

### 可维护性子包（2026-11-21）

仿真/实验链路已拆为深子包，旧模块路径保留兼容 facade（同一对象，不复制实现）：

| 关注点 | 推荐入口 | 兼容路径 |
|---|---|---|
| 模型文件依赖闭包 | `src.robot.model_assets` | `src.robot.model_factory` |
| 模型装配 | `src.robot.model_building` | `src.robot.model_factory` |
| V12 配置解析 | `src.sim.configuration` | `src.sim.v12_config` |
| V12 回合编排 | `src.sim.episode` | `src.sim.v12_episode` |
| 产物/快照/回放 | `src.sim.artifacts` | `src.sim.episode_artifacts` |
| 双机器人模型装配 | `src.sim.robot_adapters` | `src.sim.v12_robot_adapter` |
| T7 调参证据/结果行 | `scripts.exp.tuning_evidence` | `scripts.exp.r1d_tuning_evidence` |
| T7 调参门禁/阶段启动 | `scripts.exp.tuning_gates` | `scripts.exp.r1d_tuning_gates` |
| 运行产物/RunContext | `src.joint_test.run_artifacts` | `src.joint_test.artifacts` |
| 论文 smoke | `scripts.exp.paper_smoke` | `scripts.exp.run_r1d_paper_smoke` |
| 配对统计 | `scripts.extract.paired_analysis` | `scripts.extract.paired_stats` |
| 论文图表 | `scripts.plot.paper` | `scripts.plot.paper_figs` |
| RM65 / R1D 机体实现 | `src.real.rm65` / `src.real.r1d` | `src.real.<name>`、`src.real.r1d_*`（同对象 facade） |

- 新代码优先 import 新包；改兼容路径时必须转发到同一对象，禁止第二份实现。
- 依赖方向：`types ← 实现模块 ← facade`；`src/` 不得 import `scripts/`；`artifacts` 不反向依赖 `episode`；import 期不得加载模型/启动仿真/写文件。
- 模块职责与入口见 [源码索引](src/README.md) 和 [脚本索引](scripts/README.md)。
- `docs/architecture/` 仅保存本地工程过程资料，不纳入版本控制；长期有效的模块约束维护在本文件和对应模块 README 中。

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

## 核心算法

MPC 外循环（每 `replan_interval` 步重规划，far/mid/near 三阶段）+ iLQR 内循环（后向 Riccati + 前向线搜索）
+ Tube 鲁棒层（候选击球窗口内 softmin 终端聚合 + 走廊 hinge 代价）三层框架；
可组合管线（MPCController + EpisodeRunner + 可插拔策略/组件）是当前主路径。机制细节、代价形式、
权重调度与源码核对点统一维护在 [docs/rm65_mpc_ilqr_core.md](docs/rm65_mpc_ilqr_core.md)，
当前管线职责矩阵见 [docs/architecture_and_algorithm.md §0](docs/architecture_and_algorithm.md#0-v12-episoderunner-管线架构当前版本)。

- **安全滤波（按执行路径分两层）**：规划侧 `PredictiveSafetyFilter` 为前缀 beta 递降
  （`[0.8, 0.6, 0.4, 0.2, 0.0]`，全部失败后紧急制动）；RM65 仿真执行组件 `SimComponent` 在 POST-step
  只做执行层锁存——越界（RM65 世界系 `x_wall_limit=-0.1`，仅 `x_wall_enabled` 且
  `hard_x_body_ids` 非空时）写 `execution_stop_reason="x_wall_violation"`，由 runner 下一步停止；
  **不做 PD 推回、不补步**（C-003/C-008）。R1D 两参数缺省、不触发 X 墙，由禁止接触检查承担。
  TCP 速度硬限制：仿真默认 1.8 m/s，真机部署用 1.0 m/s（`--limits-config configs/real_robot.yaml`），
  终段豁免步数与 beta 细节见 [docs/rm65_mpc_ilqr_core.md](docs/rm65_mpc_ilqr_core.md) 第六节。
- **感知与噪声**：观测采样/噪声、显式时间 KF 与观测门控的合同以源码与
  [src/ilqt/README.md §感知与噪声](src/ilqt/README.md#感知与噪声规划层上游输入)、[src/perception/](src/perception/)
  为准：观测/查询必须显式携带时刻（`BallObservation.observed_at` / `state_at`），
  `RM65Env` 不内置估计器（旧 `estimator_config`/`preprocessor` 注入与 `observe()` 已退出，
  `get_ball_state()` 为纯真值）。不得照抄旧文档的失效示例。
- **历史勘误**：旧文档描述的“不确定性管道 σ(t)”“Tube 三项走廊代价”在当前代码中未实现，
  引用旧材料必读 [docs/architecture_and_algorithm.md §13](docs/architecture_and_algorithm.md#13-历史描述勘误未实现项)；
  旧的 `paper/discussion/2026-09-11` 链接不随仓库保留。
- **性能口径**：仿真规划/回合耗时是离线量级，**不得称实时**。

## 构建与环境

- 创建 conda 环境: `conda create -n mujoco_tennis python=3.11 -y`
- 激活环境: `conda activate mujoco_tennis`
- 安装依赖: `pip install -r requirements.txt`
- 编译 C++ 扩展: `python setup.py build_ext --inplace`
- Linux 设置 MuJoCo 库路径:
  `export LD_LIBRARY_PATH="$(python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))'):$LD_LIBRARY_PATH"`
  （全文件只维护这一处；下方“测试前置”只引用不重复命令）。

运行仿真、评估、R1D、真机限位、关节扫描等命令统一维护在
[scripts/README.md §常用命令](scripts/README.md#常用命令)；代码检查与测试入口见下方“测试与验证入口”。

### 测试与验证入口

测试前置（本机已核实的口径，Windows 除外）：

- C++ 扩展必须在**当前工作树**真实构建：`python setup.py build_ext --inplace`；
  禁止跨工作树共享/链接 `.so`。未构建时，`tests/test_cpp_*` 只对“确有 C++ 语义”的用例
  明确报错（不静默跳过），纯 Python 回退用例照常运行。
- 评价等价性/安全证据用例需要指向历史 checkout：
  `EPISODE_ASSESSMENT_LEGACY_BASE=/path/to/legacy/worktree python -m pytest tests/`；
  未设置时这些用例直接 fail 并给出修法，不 skip、不 xfail。
- Linux 建议先设置 MuJoCo 动态库路径，保证运行、模型加载与 C++ 扩展使用同一套
  MuJoCo 动态库（命令见上方 [构建与环境](#构建与环境)，此处只引用、不重复）。
  该设置是运行一致性与 C++ 扩展加载要求；本机 2026-11-26 复核未设置时
  `import mujoco` 与简单 `from_xml_string` 仍可成功，因此不宣称“普通导入必然失败”。

- 运行测试: `pytest tests/`
- 类型检查: `mypy src/`
- 代码检查: `ruff check src/ tests/ scripts/`
- 真机接口测试（逐个 API 验证；**G3 实机只读通过前不连接硬件仅属 R1-A7-D 阶段 4 红线**。
  RM65 真机按既有安全流程与现场规程执行，入口与完整清单见
  [scripts/tools/test_real_robot/README.md](scripts/tools/test_real_robot/README.md)；
  R1-A7-D 阶段 4 的现场待命流程见
  [docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md](docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)）：
  - 连接测试: `python scripts/tools/test_real_robot/01_connect_disconnect.py`
  - 读关节: `python scripts/tools/test_real_robot/02_read_joints.py`
  - 回零位: `python scripts/tools/test_real_robot/04_send_zero_pose.py`
  - 完整清单: [scripts/tools/test_real_robot/README.md](scripts/tools/test_real_robot/README.md)
- 测试文件与 `src/` 结构对应关系见 [skills/file_management.md §目录结构映射](skills/file_management.md#目录结构映射)

## 真机部署边界

真机部署架构、模块清单、RealRunner 生命周期、三层安全架构、轨迹重演字段语义与
R1-A7-D 阶段 4 单臂驱动的红线/协议事实来源，统一维护在 [src/real/README.md](src/real/README.md)
（机体子包 [rm65/](src/real/rm65/README.md) / [r1d/](src/real/r1d/README.md)）；R1D 分级验收的
分项顺序、前置、参数冻结与判据见 [docs/unitree_real_acceptance.md](docs/unitree_real_acceptance.md)
（工具已实现并通过离线/fake 测试，未接真实 SDK/硬件；**待现场执行**，不是已运行报告）；
R1D×V12 使用/复现/限制见 [docs/r1d_v12_usage.md](docs/r1d_v12_usage.md)。要点：

- 真机路径（RM65）为位置控制（角度指令），规划计算使用 `src/ilqt/planning_env.py`（MuJoCo 纯计算）。
- R1D 阶段 4 单臂驱动为**软件层完成、待实机验收**（G3 实机只读 / G4 运动前冻结 / G5 实机验收均未启动），
  未实机验证前不宣称实机能力；现场诊断入口与 G3/G4 前置见
  [docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md](docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)。
- 真机未知项（真机 MuJoCo 模型、动捕系统、球拍安装方式、底座位姿）继续以占位/`null` 保留，
  G4 现场冻结前不得代填。

## 批量实验

批量实验的三层架构（包装/运行/提取）、新建实验流程、脚本模板、数据存储规范与常见坑，统一维护在
[docs/experiments/README.md](docs/experiments/README.md) 与 [skills/experiment_design.md](skills/experiment_design.md)；
实验、统计、绘图脚本入口见 [scripts/README.md](scripts/README.md) 及子包
[exp/](scripts/exp/README.md)、[extract/](scripts/extract/README.md)、[plot/](scripts/plot/README.md)。

- 未运行的实验结论不得写成已完成结果，建议不等同于证据。
- 原工作区未提交的用户改动/实验数据只读；任务交付不得吸收未确认的用户改动。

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
  该函数在 Win32 + 非 ASCII 路径下自动复制模型到临时 ASCII 目录加载；Linux 直接加载，但所有 `from_xml_path` 分支在加载前都会清空 MuJoCo 资产缓存（3.9 缓存按路径+mtime 整秒命中，满容量后新资产被拒且不淘汰；2026-11-24 本机实测冷加载比命中路径 RM65 多约 2–10 ms、R1D 右臂多约 49–85 ms，**不是零开销**）。若清缓存 API 存在但调用失败（`TypeError`/`ValueError`/`RuntimeError`），函数**抛 `RuntimeError` 拒绝本次加载**（不静默继续、不回退旧资产）；只有旧版 MuJoCo 确实没有该 API 时才 debug 跳过。

## MuJoCo 关键注意事项

- **`range` 属性使用角度（degrees）**：MuJoCo 3.8+ 的 `range` 属性以度为单位，会自动转换为弧度。例如 `range="-180 180"` 对应 ±π，而非 `range="-3.14 3.14"`（后者仅给出 ±3.14°）
- **`ctrlrange` 与力矩裁剪**：前向传递和 `env.step()` 中必须使用 `model.actuator_ctrlrange` 裁剪控制，不要硬编码
- **自碰撞**：手臂和躯干的 geom 需设置 `contype="0" conaffinity="0"` 以避免碰撞约束阻止运动
- **积分器**：使用 `integrator="implicitfast"` 可提高大扭矩下的仿真稳定性
- **模型加载**：始终通过 `src/utils/mujoco_loader.py` 的 `load_mujoco_model()` 加载模型，而非直接调用 `mujoco.MjModel.from_xml_path()`

## 历史与验收状态记录

- 查实验或验收结论，从[工程报告索引](docs/experiments/README.md#工程阶段报告r1-a7-d)进入；固定案例与复现范围见[使用指南](docs/r1d_v12_usage.md)。历史命中、测试数量和平台结果不代表当前提交复测。
- 当前支持范围以本文件“事实来源与边界”为准；R1D 真机验收状态与现场流程见[真机部署边界](#真机部署边界)。
- 本文件原逐日期记录、未核实转述及出处勘误的恢复入口见[历史索引](docs/history/README.md#agents-旧验收记录)；不在根文档重复维护实验数值。
