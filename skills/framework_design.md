# Skill: 代码框架设计（framework_design）

## 目的
设计并搭建 tennis robot iLQT 项目的代码架构。
调用时机：创建新模块、定义类层次结构、重构代码时。

## 工作流程

### 1. 确认模块归属
模块级职责、稳定入口、依赖方向与依赖不变量以各模块 README 为单一维护位置：

| 模块 | 职责 | 深入阅读 |
|------|------|---------|
| `src/robot/` | 机器人描述/参数/绑定/依赖闭包/模型装配 + MuJoCo XML + 运动学 | [robot/README.md](../src/robot/README.md) |
| `src/dynamics/` | 动力学线性化（解析/有限差分 A、B 矩阵） | [src/README.md](../src/README.md) |
| `src/ilqt/` | iLQR 求解器、MPCController、EpisodeRunner、代价/策略/组件、PlanningEnv | [ilqt/README.md](../src/ilqt/README.md) |
| `src/sim/` | MuJoCo 环境封装、R1D 单臂仿真栈、V12 配置/回合/产物、回放/击打检测 | [sim/README.md](../src/sim/README.md) |
| `src/perception/` | 球状态估计（KF）与观测门控 | [ilqt/README.md §感知与噪声](../src/ilqt/README.md#感知与噪声规划层上游输入) |
| `src/tennis/` | 网球轨迹预测、击打点计算 | [src/README.md](../src/README.md) |
| `src/real/` | 真机边界层：按机体拆为 `rm65/`、`r1d/` 子包 + 共享层（不含 MuJoCo 仿真） | [real/README.md](../src/real/README.md)（子包 [rm65](../src/real/rm65/README.md)、[r1d](../src/real/r1d/README.md)） |
| `src/cpp/` | C++ 加速（可回退纯 Python） | [docs/cpp_acceleration.md](../docs/cpp_acceleration.md) |
| `src/utils/` | 通用数学工具、跨平台模型加载、噪声注入 | [src/README.md](../src/README.md) |

模块总索引与依赖方向见 [src/README.md](../src/README.md)。

真机/验收类新模块的归属：驱动与协议放 `src/real/r1d/`（RM65 放 `src/real/rm65/`），
诊断证据与纯判定放 `src/real/r1d/diagnostics/`，现场分项入口放
`scripts/tools/test_unitree_robot/`；验收设计按“离线探测 → 只读 → 控制/保持 → 运动”
分层，软件/fake 证据与实机证据分开，现场说明维护在
[docs/unitree_real_acceptance.md](../docs/unitree_real_acceptance.md)。

### 2. 检查现有代码
- 明确本次要解决的具体问题、受影响的调用方及需要保持的外部行为，优先复用现有能力。
- 遇到重复逻辑或特殊分支，先检查数据表示、状态归属和职责划分；区分人为造成的特殊情况与真实业务差异，再决定调整方式。
- 查看目标模块中已有的文件和接口
- 遵循已有的代码风格和命名约定
- 新模块参考相邻模块的风格；跨模块调用前先用 codegraph（若可用）或 grep 确认调用方/影响范围

### 3. 定义接口
- 接口应隐藏模块内部知识，让调用方用少量明确操作完成任务。新增抽象、配置项或模式开关，应有当前需求依据。
- 涉及模块或子包拆分时，先按下方“可维护性治理”判断边界，再定义接口；保持已有外部契约，行为变更按批准范围实施。
- 先写函数签名（含类型提示）和中文 docstring
- 复杂逻辑先用 `raise NotImplementedError` 占位
- 确保模块可被正确 import（import 期不得加载模型/启动仿真/写文件）

### 4. 实现骨架
- 按接口定义填充基本实现
- 核心算法部分添加中文注释说明思路
- 保持函数粒度适中，单一职责

### 5. 添加测试
- 先复用已有行为/依赖测试（模块可能已被现有测试间接覆盖，见 [file_management.md §目录结构映射](file_management.md#目录结构映射)）
- 只有真实行为缺口才新增测试文件；至少覆盖：构造函数、核心方法的输入输出形状

## 核心设计原则

### 模块依赖关系
```
scripts/（调用方，不属于 src/）
  │
  ├── ilqt/ ──► dynamics/ ──► sim/ ──► robot/（rm65_model.xml）
  │     ├── cpp/（C++ 加速；不可用时回退纯 Python）
  │     ├── perception/ ──► utils/（噪声/数学）
  │     └── tennis/（纯数学，无 MuJoCo 依赖）
  │
  └── 真机：real/ ──► ilqt/planning_env（规划计算）；real/ 不含 MuJoCo 仿真；
        real/rm65 与 real/r1d 互不依赖，共享层不 import 机体子包
```

**依赖方向必须从上到下，禁止反向依赖或循环依赖；`src/` 不得 import `scripts/`。**
已拆深子包保留兼容 facade（同一对象，不复制实现），新代码优先 import 新包，
见 [AGENTS.md §可维护性子包](../AGENTS.md#可维护性子包2026-11-21)。

### MuJoCo 作为唯一真值来源
- 机器人模型、执行器、DOF 数量与关节顺序由 `src/robot/rm65_model.xml` 定义（主模型）
- `src/robot/model.xml` 是旧单臂模型，不是主模型
- R1D 单侧场景模板（`r1d_model_{left,right}.xml`）由工厂生成，nq=nv=nu=7，勿手改
- 动力学计算通过 MuJoCo API 完成，不自行实现前向动力学
- 正运动学/雅可比通过 MuJoCo（`mj_jac` 系列）获取；名称映射探针见 `ModelKinematics`

### 状态与控制约定（按机器人/环境而定）
- RM65：执行/规划状态 `x = [q(6), qdot(6)]`（12 维，球另计），控制 `u = tau(6)`（力矩模式，默认）
  或 `u = q_desired(6)`（位置模式）；完整模型 `nq=19 / nv=18 / nu=12`
- R1D 单侧：执行环境 `nq=14 / nv=13`（含球），规划环境 `nq=nv=7`，`nu=7`
- 轨迹矩阵：`X` 形状 `(N+1, 2n)`，`U` 形状 `(N, n)`；时刻下标 `k = 0..N`
- 以上以 [src/robot/README.md §模型维数与关节布局](../src/robot/README.md#模型维数与关节布局) 为准

### iLQR 求解器接口设计
```python
class ILQTSolver:
    def __init__(self, dynamics: DynamicsFunc, cost: CostFunc, config: dict) -> None:
        """初始化 iLQR 求解器。"""

    def solve(self, x0: np.ndarray, X_init: np.ndarray, U_init: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """运行 iLQR 优化，返回最优轨迹和控制序列。"""

    def backward_pass(self, X: np.ndarray, U: np.ndarray) -> tuple[list, list]:
        """后向传递：计算增益矩阵 K_k, k_k。"""

    def forward_pass(self, X: np.ndarray, U: np.ndarray, K: list, k: list, alpha: float) -> tuple[np.ndarray, np.ndarray, float]:
        """前向传递：用线搜索更新轨迹。"""
```
实现入口与后端选择见 [src/ilqt/README.md](../src/ilqt/README.md) 与
[docs/rm65_mpc_ilqr_core.md §三](../docs/rm65_mpc_ilqr_core.md#三ilqr-求解器与正则化g-046)。

### 代价函数接口设计
```python
class CostFunc:
    def running_cost(self, x: np.ndarray, u: np.ndarray) -> float:
        """计算运行代价 l(x, u)。"""

    def terminal_cost(self, x: np.ndarray) -> float:
        """计算终端代价 l_N(x)。"""

    def running_derivatives(self, x: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回 (lx, lu, lxx, luu)。"""

    def terminal_derivatives(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 (lx_N, lxx_N)。"""
```
组合化实现（CompositeCost + 独立代价项 + Tube/softmin）见 [src/ilqt/README.md](../src/ilqt/README.md)
与 [docs/rm65_mpc_ilqr_core.md §二](../docs/rm65_mpc_ilqr_core.md#二代价函数)。

### 可维护性治理

新增抽象、拆分子包、迁移接口或判断治理措施是否值得引入时，先读
[Agent 可维护性治理](../docs/agent_maintainability_governance.md)。其中维护设计判断与收敛标准，
具体模块契约仍以对应 README 为准。

设计/重构时先判断“这次变更需要理解的实现知识与跨模块协调是否减少”，文件与文档数量仅作观察依据：

- **深接口优先**：模块接口小、隐藏实现知识；新增接口/子包必须有明确的“何时读”与
  职责边界。行数阈值（如 >500 行）只触发复查，**不自动拆分**。
- **按变更场景判断耦合**：频繁共同变更、共享同一块知识 → 放同一模块；只共享契约 →
  用窄接口；装配工厂、共享 schema、`types`/聚合入口属合理高耦合，不机械判“god module”。
- **导入/依赖检查**：依赖方向 `types ← 实现模块 ← facade`，`src/` 不得 import `scripts/`；
  复用 `tests/test_artifact_dependency_direction.py` 等现有导入契约检查；函数内延迟导入
  仅用于避免循环/导入期副作用，并注释理由；facade 必须同一对象转发并由测试锁定。
- **任务导航**：README/文档按“触发条件 → 先读文档 → 入口 → 测试”组织；局部细节放
  模块 README/docstring，根 AGENTS 只保留全局约束与路由。
- **单一事实来源**：模型 XML、配置分层、模块职责各只有一个维护位置；改代码同步改
  对应 README/docstring，引用源码用符号/模块而非易漂移行号。
- **持续收敛**：重构完成后复查文档入口与既有检查是否仍生效；过期说明删除或标注
  “历史记录/未核实”。

## 新增模块检查清单
- [ ] 文件位于正确的 `src/` 子目录
- [ ] `__init__.py` 已创建并导出公有接口
- [ ] 类型提示标注在所有函数签名上
- [ ] 中文 docstring 写在所有公有函数上
- [ ] 核心逻辑有中文注释
- [ ] 复用已有行为/依赖测试；只有实际行为缺口才新增测试（不强制每个源文件配镜像测试）
- [ ] 无循环依赖；import 期无模型加载/仿真/写文件副作用（复用现有导入契约检查）
- [ ] 模块职责/入口变化已同步对应模块 README 与本文件/AGENTS 导航

## 相关文档
- 源码总索引：[src/README.md](../src/README.md)
- 可维护性治理（文档分工/耦合判断/收敛标准）：[docs/agent_maintainability_governance.md](../docs/agent_maintainability_governance.md)
- 算法机制：[docs/rm65_mpc_ilqr_core.md](../docs/rm65_mpc_ilqr_core.md)
- 当前管线架构与历史勘误：[docs/architecture_and_algorithm.md](../docs/architecture_and_algorithm.md)
- 数据流：[当前共享架构](../docs/architecture_and_algorithm.md) / [旧基线 Pipeline（历史）](../docs/history/rm65_mpc_ilqr_pipeline.md)
