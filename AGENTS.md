# AGENTS.md - Tennis Robot 项目规范

## 项目概述

项目以 **实现真机击球与科学正确性** 为目标，采用 **MPC + iLQR + Tube** 框架。
当前优先推进 **R1D 右臂真机击球与安全规划**，RM65 保留必要支持；离线仿真、软件验证与实机验收分别报告。
RM65 为 12 自由度双臂模型，仅右臂装拍、左臂保持零位；R1D 使用单侧 7 自由度模型。
两者共享适用的规划流程，机体配置、状态映射和硬件生命周期按各自事实维护。

- 末端执行器：球拍面中心 `racket_center` site（RM65 右臂 `r_flange → r_racket_body → r_racket` 链；R1D 绑定见模型说明）。
  状态/控制维度、关节布局、球自由关节索引、球拍几何见
  [src/robot/README.md §模型维数与关节布局](src/robot/README.md#模型维数与关节布局)；R1-A7-D 单侧 7 自由度路径见
  [§R1D 模型与维度](src/robot/README.md#r1d-模型与维度)。
- 第一个任务先读：[docs/README.md](docs/README.md) 与下方“快速导航”。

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
- **可视化**: MuJoCo 内置查看器 + matplotlib（轨迹绘图）；**包管理**: conda + pip + requirements.txt
- **构建**: `setup.py build_ext --inplace` 编译 C++ 扩展

## 事实来源与边界（硬约束）

以下约束优先于任何文档摘要；局部实现细节在对应模块 README/专题文档维护，本文件只做全局约束与导航。

- **模型单一事实来源**：`src/robot/rm65_model.xml` 定义 DOF 数、执行器与关节顺序（R1D 单侧模板
  `r1d_model_{left,right}.xml` 由工厂生成，`nq=nv=nu=7`，勿手改）。`src/robot/model.xml` 是旧单臂模型，不是主模型。
- **配置分层**：机器人描述、运行参数、仿真任务配置分别维护；未知硬件值显式 `null`，禁止代填；仿真临时值
  （provisional）不得转述为真机权威数值。分层规则见 [src/robot/README.md §配置分层与事实来源](src/robot/README.md#配置分层与事实来源)
  与 [docs/r1d_v12_usage.md §6 配置分层](docs/r1d_v12_usage.md#6-配置分层)。
- **R1-A7-D 阶段 4 安全/tracking 红线（仅 Unitree R1D 作用域）**：G3 实机只读通过前不连接硬件/不上电/不外发 DDS；
  G4 全部确认项冻结前禁止 tracking 运动；阶段 3 NPZ（`simulation_only=true`）未经阶段 5 转换校验不得直接送真机。
  RM65 真机按既有安全流程执行（`--limits-config configs/real_robot.yaml`、只读脚本前置等）；本文件不新增、不取消
  任何工作流授权；现场规程见 `docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md`。
- **击球支持范围**：R1D 右臂优先；左臂击球兼容验收已退出范围（2026-12-02 用户决策），左侧模型、配置、映射、硬件与通用安全保留，不再要求左臂击球结果兼容。
- **历史结果引用**：历史测试数量/命中率/性能数字必须附日期或指向 `docs/experiments/reports/` 下的报告；已失效/
  无法逐项复核的历史数字不新增、不扩展；确需保留的迁移历史必须显式标注“未核实/待确认”并说明不代表当前复测结果。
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
| 真机边界层、轨迹重演、R1D 阶段 4/5 与分级验收 | [src/real/README.md](src/real/README.md) | 机体子包 [rm65](src/real/rm65/README.md) / [r1d](src/real/r1d/README.md)、[docs/unitree_real_acceptance.md](docs/unitree_real_acceptance.md)、[docs/r1d_v12_usage.md](docs/r1d_v12_usage.md) |
| 脚本索引、常用命令、核心算法脚本 | [scripts/README.md](scripts/README.md) | 各脚本子包 README |
| 实验设计/报告/数据 | [docs/experiments/README.md](docs/experiments/README.md) | [skills/experiment_design.md](skills/experiment_design.md) |
| 轨迹回放/回放哈希校验 | [src/sim/artifacts/README.md](src/sim/artifacts/README.md) | [src/real/README.md §轨迹重演](src/real/README.md#轨迹重演字段语义与真机重演) |
| C++ 加速 | [docs/cpp_acceleration.md](docs/cpp_acceleration.md) | [src/README.md](src/README.md) |

## 目录与模块索引

| 目录 | 内容 | 入口 |
|------|------|------|
| `src/` | 模型/动力学/算法/仿真/感知/真机/工具 | [src/README.md](src/README.md) |
| `scripts/` | 仿真入口、实验设施、提取、绘图、工具、归档 | [scripts/README.md](scripts/README.md) |
| `configs/` | 机器人描述/运行参数/任务配置/场景/球拍/实验 manifest | [src/robot/README.md §配置分层](src/robot/README.md#配置分层与事实来源) |
| `tests/` | 单元/回归测试（与 `src/` 结构对应） | [测试与验证入口](#测试与验证入口) |
| `docs/` | 文档索引、算法机制、使用/复现/限制、实验设计与报告 | [docs/README.md](docs/README.md)、[docs/experiments/README.md](docs/experiments/README.md) |
| `experiment_data/` | 实验数据（按实验编号组织，原始产物见规范） | [docs/experiments/README.md](docs/experiments/README.md) |
| `paper/`、`assets/`、`results/` | 论文索引/图表；URDF/网格/真机资产；运行输出（不入库） | [paper/README.md](paper/README.md)、[src/robot/README.md §资产目录](src/robot/README.md#资产目录)、[src/sim/artifacts/README.md](src/sim/artifacts/README.md) |

## 可维护性与依赖方向

仿真/实验链路已拆为深子包，旧模块路径保留为同一对象的兼容 facade。完整「推荐入口 → 兼容路径」注册表、
模块职责与入口单一维护在 [src/README.md](src/README.md) 与 [scripts/README.md](scripts/README.md)，本文件不重复复制。

- 新代码优先 import 新包；改兼容路径必须转发到同一对象（非 `src.real` facade 组由
  `tests/test_repo_governance_sensors.py` 守护，`src.real` 由 `tests/test_real_package_contracts.py` 守护）。
- 依赖方向：`types ← 实现模块 ← facade`；`src/` 不得 import `scripts/`；`artifacts` 不反向依赖 `episode`；
  import 期不得加载模型/启动仿真/写文件。`docs/architecture/` 仅存本地过程资料，不入库。

## Skills 参考

`skills/` 下有 8 个 Skill，对应场景先加载对应文件：`framework_design`（架构/模块归属/接口设计）、
`file_management`（文件创建/移动/命名/目录结构映射）、`sim_run`（iLQT 训练/MuJoCo 评估/轨迹回放）、
`experiment_design`（批量实验与数据规范）、`figure_generation`（论文图表）、`paper_writing`（IEEE RAL 撰写）、
`paper_review`（审稿与迭代）、`experiment_log`（实验记录与索引更新）。

## 核心算法

MPC 外循环（每 `replan_interval` 步重规划，far/mid/near 三阶段）+ iLQR 内循环（后向 Riccati + 前向线搜索）
+ Tube 鲁棒层（候选击球窗口 softmin 终端聚合 + 走廊 hinge 代价）三层框架；可组合管线
（MPCController + EpisodeRunner + 可插拔策略/组件）是当前主路径。机制细节、代价形式、权重调度与源码核对点
统一维护在 [docs/rm65_mpc_ilqr_core.md](docs/rm65_mpc_ilqr_core.md)，当前管线职责矩阵见
[docs/architecture_and_algorithm.md §0](docs/architecture_and_algorithm.md#0-v12-episoderunner-管线架构当前版本)。

- **安全滤波（按执行路径分两层）**：规划侧 `PredictiveSafetyFilter` 前缀 beta 递降 `[0.8, 0.6, 0.4, 0.2, 0.0]`，
  全部失败后紧急制动；RM65 仿真执行组件 `SimComponent` 只在 POST-step 锁存越界（世界系 `x_wall_limit=-0.1`，
  仅 `x_wall_enabled` 且 `hard_x_body_ids` 非空时）写 `execution_stop_reason="x_wall_violation"`，由 runner 下一步停止，
  **不 PD 推回、不补步**（C-003/C-008）；R1D 缺省不触发 X 墙，由禁止接触检查承担。TCP 硬限制：仿真 1.8 m/s、真机 1.0 m/s。
- **感知与噪声**：观测/查询必须显式带物理时刻（`BallObservation.observed_at` / `state_at`），`RM65Env` 不内置估计器
  （`get_ball_state()` 纯真值）；合同见 [src/perception/](src/perception/) 与 [src/ilqt/README.md §感知与噪声](src/ilqt/README.md#感知与噪声规划层上游输入)，不照抄旧文档。
- **历史勘误**：旧文档“不确定性管道 σ(t)”“Tube 三项走廊代价”当前未实现，引用旧材料必读
  [docs/architecture_and_algorithm.md §13](docs/architecture_and_algorithm.md#13-历史描述勘误未实现项)。
- **性能口径**：仿真规划/回合耗时是离线量级，**不得称实时**。

## 构建与环境

- conda 环境 `mujoco_tennis`（`conda create -n mujoco_tennis python=3.11 -y` → `pip install -r requirements.txt`），
  C++ 扩展 `python setup.py build_ext --inplace`；MuJoCo 库路径全文件唯一维护处：
  `export LD_LIBRARY_PATH="$(python -c 'import mujoco, os; print(os.path.dirname(mujoco.__file__))'):$LD_LIBRARY_PATH"`
- 运行仿真/评估/R1D/真机限位/关节扫描等命令统一维护在 [scripts/README.md §常用命令](scripts/README.md#常用命令)。

### 测试与验证入口

测试前置（本机已核实的口径，Windows 除外）：

- C++ 扩展必须在**当前工作树**真实构建（禁止跨工作树共享/链接 `.so`）；未构建时 `tests/test_cpp_*` 只对确有
  C++ 语义的用例明确报错，不静默跳过，纯 Python 回退照常运行。
- 评价等价性/安全证据用例需要历史 checkout：`EPISODE_ASSESSMENT_LEGACY_BASE=/path/to/legacy/worktree python -m pytest tests/`；
  未设置时这些用例直接 fail 并给出修法，不 skip、不 xfail。
- 先按上方设置 MuJoCo 动态库路径，保证运行、模型加载与 C++ 扩展使用同一套动态库。

可执行校验入口（规则由工具链保证，不靠自然语言重复）：

- 代码检查：`ruff check src/ tests/ scripts/`。规则集（`T201` 禁 print、`TID252` 禁相对导入、`E4/E7/E9/F` 基础错误）、
  per-file 豁免与存量债记账固定在根 [pyproject.toml](pyproject.toml)；新增代码不得新增违规，存量 ignore 待后续批次消除。
- 仓库治理传感器：`pytest tests/test_repo_governance_sensors.py`。静态校验 MuJoCo 加载唯一入口、`src/` 不 import `scripts/`、
  包 `__init__.py`、facade 同对象、Markdown 链接/一级文档可达性、`.gitignore` 与 R1D 硬件配置 `null` 红线；不推进物理仿真。
- 运行测试：`pytest tests/`；类型检查：`mypy src/`。
- 真机接口测试（**G3 实机只读通过前不连接硬件仅属 R1-A7-D 阶段 4 红线**；RM65 按既有安全流程与现场规程执行）：
  清单见 [scripts/tools/test_real_robot/README.md](scripts/tools/test_real_robot/README.md)、
  [scripts/tools/test_unitree_robot/README.md](scripts/tools/test_unitree_robot/README.md)；R1D 阶段 4 现场待命流程见
  [2026-11-17-r1d-field-standby-protocol.md](docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)。
- 测试文件与 `src/` 结构对应关系见 [skills/file_management.md §目录结构映射](skills/file_management.md#目录结构映射)。

## 真机部署边界

真机部署架构、模块清单、RealRunner 生命周期、三层安全架构、轨迹重演字段语义与 R1-A7-D 阶段 4/5 红线事实来源，
统一维护在 [src/real/README.md](src/real/README.md)（机体子包 [rm65/](src/real/rm65/README.md) /
[r1d/](src/real/r1d/README.md)）；分级验收顺序/前置/参数冻结/判据见
[docs/unitree_real_acceptance.md](docs/unitree_real_acceptance.md)（工具已实现并通过离线/fake 测试，
未接真实 SDK/硬件；**待现场执行**，不是已运行报告）；R1D×V12 使用/复现/限制见 [docs/r1d_v12_usage.md](docs/r1d_v12_usage.md)。要点：

- 真机路径（RM65）为位置控制（角度指令），规划计算使用 `src/ilqt/planning_env.py`（MuJoCo 纯计算）。
- R1D 阶段 4 单臂驱动为**软件层完成、待实机验收**（G3/G4/G5 均未启动）。阶段 5 第一期（V12 `mode=="position"`
  离线轨迹转换 `08_convert_v12_trajectory.py` 与安全重演 `09_trajectory_replay.py`）**软件层完成、仅经离线/fake
  验证、未实机**；第二期（力矩/阻抗模式回放）**仍封锁**，待规划层刹停可行域收口后开放。未实机验证前不宣称实机能力；
  现场诊断入口与 G3/G4 前置见 [2026-11-17-r1d-field-standby-protocol.md](docs/experiments/reports/2026-11-17-r1d-field-standby-protocol.md)。
- 真机未知项（真机 MuJoCo 模型、动捕系统、球拍安装方式、底座位姿）继续以占位/`null` 保留，G4 现场冻结前不得代填。

## 批量实验

批量实验的三层架构（包装/运行/提取）、新建实验流程、脚本模板、数据存储规范与常见坑，统一维护在
[docs/experiments/README.md](docs/experiments/README.md) 与 [skills/experiment_design.md](skills/experiment_design.md)；
脚本入口见 [scripts/README.md](scripts/README.md) 及子包 [exp/](scripts/exp/README.md)、[extract/](scripts/extract/README.md)、
[plot/](scripts/plot/README.md)。未运行的实验结论不得写成已完成结果，建议不等同于证据；原工作区未提交的用户改动/
实验数据只读，任务交付不得吸收未确认的用户改动。

## 编码规范

- **所有代码注释、docstring 使用中文**
- 使用 `numpy` 进行数组运算，禁止对数组使用原生 Python 循环
- MuJoCo 模型定义在 `src/robot/rm65_model.xml`，是 DOF 数和关节顺序的唯一事实来源
- 可调参数放在 `configs/*.yaml` 中，不要硬编码
- 日志使用 Python `logging` 模块，不要用 `print`；`scripts/` 下操作员面向的 CLI/TUI 输出例外由
  [pyproject.toml](pyproject.toml) 的 per-file-ignores 固定，不在此重复展开
- 测试文件与 `src/` 结构对应，放在 `tests/` 下；导入使用绝对路径：`from src.ilqt.solver import ILQTSolver`；
  文件路径使用 `pathlib.Path`，不拼接字符串

## 跨平台与 MuJoCo 约束

- **Windows/Ubuntu**：查看器统一用 `mujoco.viewer.launch_passive()`；无头服务器设置 `MUJOCO_GL=osmesa` 或 `egl`；
  不使用 `glx` 或平台特定的渲染调用。
- **中文路径**：模型加载必须走 `src/utils/mujoco_loader.py` 的 `load_mujoco_model()`，不得直接
  `mujoco.MjModel.from_xml_path()`（唯一入口由治理传感器守护；缓存清理与失败拒绝加载语义见该模块 docstring）。
- **`range` 以度为单位**（MuJoCo 3.8+）：`range="-180 180"` 即 ±π；**`ctrlrange` 裁剪**：前向传递与 `env.step()`
  必须用 `model.actuator_ctrlrange` 裁剪，不硬编码。
- **自碰撞**：手臂和躯干 geom 需设 `contype="0" conaffinity="0"`，避免碰撞约束阻止运动。
- **积分器**：使用 `integrator="implicitfast"` 可提高大扭矩下的仿真稳定性。

## 历史与验收状态记录

- 查实验或验收结论，从[工程报告索引](docs/experiments/README.md#工程阶段报告r1-a7-d)进入；固定案例与复现范围见[使用指南](docs/r1d_v12_usage.md)。历史命中、测试数量和平台结果不代表当前提交复测。
- 当前支持范围以本文件“事实来源与边界”为准，R1D 真机验收状态与现场流程见[真机部署边界](#真机部署边界)；本文件原逐日期
  记录、未核实转述及出处勘误的恢复入口见[历史索引](docs/history/README.md#agents-旧验收记录)，不在根文档重复维护实验数值。
