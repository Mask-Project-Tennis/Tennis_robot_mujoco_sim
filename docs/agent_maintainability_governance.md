# Agent 可维护性治理

> 用途：给维护本仓库的 Agent/人一份可执行的治理口径——文档分工、耦合判断、
> 导入/依赖检查与持续收敛标准。
> 触发条件：新增/重组模块、拆分文件、修改根 AGENTS/模块 README、迁移历史资料、
> 或需要判断“某个文档/检查是否值得加”时先读本文。
> 边界：本文不复制模块细节、算法机制与实验数字；这些以各领域文档为单一事实来源
> （见 §5 分工表）。本文只记录治理原则、来源证据与验收标准。
> 维护：来源表与项目观察每轮治理复审时更新；过期结论删除或标“已过时”。

## 1. 结论摘要

- 可维护性的目标是**减少完成局部修改所需理解的实现知识与跨模块协调**，同时让行为正确性
  由可执行检查持续约束；不能用文件数量、README 数量或行数替代验收。
- 文档分层的有效做法：根入口只放全局约束与路由，专题文档按任务检索，局部细节放
  模块 README 与 docstring；引用事实来源而不是复制。
- “加文档”本身不是收益：按任务检查每条文档是否提供**不可从代码推断的约束**、
  是否减少重复探索；否则删除或合并。
- 不要机械“超过 N 行必拆”：行数只触发复查；耦合应按**变更场景**判断（是否共享
  同一块知识、是否频繁共同变更）。
- 现有可执行检查（依赖方向/导入契约/facade 同一对象等）优先复用；只有真实行为
  缺口才补测试，文档治理不新增纯文案测试。

## 2. 一手来源与核对状态（访问日期 2026-11-23）

| 来源 | 可采用的要点 | 本次核对结果 |
|---|---|---|
| Ryan Lopopolo（OpenAI），*Harness engineering*，`https://openai.com/index/harness-engineering/`（原笔记记 2026-02-11） | 根 AGENTS 作简短地图；CI 检查结构/链接/文档一致性；单团队实践，非对照实验 | **题名/作者/日期（2026-02-11）已由 2026-11-23 独立访问确认**；正文要点未逐字复核；单团队实践，非对照实验 |
| Anthropic，*Effective context engineering for AI agents*，`https://www.anthropic.com/research/effective-context-engineering-for-ai-agents`（2025-09） | 轻量引用、按任务逐步检索，避免一次性塞满上下文 | **部分核对**：检索确认 URL/主题存在、时间 2025-09；精确日期与正文本次未逐字复核 |
| Birgitta Böckeler，*Harness engineering for coding agent users*，`https://martinfowler.com/articles/harness-engineering.html`（2026-04-02） | 文档指引 + 检查反馈（sensors）共同约束 Agent | **部分核对**：检索片段确认 URL、作者与 “02 April 2026 published full”；正文本次未读 |
| Birgitta Böckeler，*Maintainability sensors for coding agents*，`https://martinfowler.com/articles/sensors-for-coding-agents.html`（2026-05-27） | 依赖规则/测试/模块审查作为“传感器”发现漂移；单看耦合数字会误判装配工厂与共享契约；小型应用实践，非定量结论 | **已核对**（HTTP 200）：标题/作者/日期确认；正文含上述要点 |
| John Ousterhout，*Modular Design*（Stanford CS190 Winter 2018），`https://web.stanford.edu/~ouster/cgi-bin/cs190-winter18/lecture.php?topic=modularDesign` | 小接口隐藏实现知识；新增接口有理解成本；过度细分会产生浅模块 | **部分核对**：检索确认课程/标题/年份/作者；正文本次未读 |
| matklad，*ARCHITECTURE.md*，`https://matklad.github.io/2021/02/06/ARCHITECTURE.md.html`（2021-02-06） | 架构地图回答“功能在哪/模块负责什么”；只写不常变内容；**不要直接链接符号（链接会漂移），用符号搜索**；显式写不变量（含“不存在什么”）；细节放局部文档 | **已核对**（HTTP 200）：标题/日期/作者与上述要点确认 |
| Khononov，*Modularity Skills*，`https://github.com/vladikk/modularity` | 按共享知识深度、共同演化距离、变化概率分析耦合；Balanced Coupling 方法 | **已核对仓库描述**（HTTP 200，内容截断）：确认是 Claude Code 插件、基于 Balanced Coupling；**本仓库未安装/未验证** |
| HumanLayer（Kyle），*Writing a good CLAUDE.md*，`https://www.humanlayer.dev/blog/writing-a-good-claude-md`（2025-11-25） | 根上下文文件只放普遍适用约定；Progressive Disclosure；指针优于复制片段；行数示例（<300 行、根文件 <60 行）不是硬阈值 | **已核对**（HTTP 200）：标题/作者/日期与要点确认 |

术语对应：context engineering（上下文工程）、harness engineering（Agent 运行框架）、
progressive disclosure（渐进披露）、modularity（模块化）。这些是工程经验/设计原则，
**不构成“目录越细越好”或“文档行数越少越好”的统一规则**。

## 3. 实证研究现状与限制

| 研究 | 结论 | 限制（不可外推） |
|---|---|---|
| Gloaguen 等，*Evaluating AGENTS.md*，`https://arxiv.org/abs/2602.11988` | 提供仓库级 context files **一般不提升任务成功率**，平均推理成本增加 **20% 以上**；仓库概览类内容没有帮助；指令本身被较好遵循；对非标准编码实践可能有帮助但需严格评估 | 原笔记引 **v2（2026-06-23）**；本次访问时最新为 **v3（2026-09-29）**，摘要结论未变。任务级实验，不外推到长期可维护性。最新版本 **v3（2026-09-29）** 与日期已由 2026-11-23 独立访问确认，摘要结论未变 |
| Lulla 等，*On the Impact of AGENTS.md Files on the Efficiency of AI Coding Agents*，`https://arxiv.org/abs/2601.20404` | 10 仓库/124 PR 配对：有 AGENTS.md 时中位运行时间减少 **28.64%**、输出 token 减少 **16.58%**，任务完成行为 comparable | 只测效率，**未评估正确性/可维护性**；原笔记引 v1（2026-01-28），v2（2026-03-30）存在。v2（2026-03-30）版本/日期已由 2026-11-23 独立访问确认 |
| Khatri，*Do Context Files Help Coding Agents? A Two-Agent Ablation Study on Real Repositories*，`https://arxiv.org/abs/2607.27250` | Claude Code + Codex、3 仓库 17 任务 288 runs：context 注入策略对正确性**无可测变化**（equivalence 界 ≤10–15pp）；失败主要源于实现技能而非缺仓库知识；真实 AGENTS.md 未把 near-miss 转为 pass | 样本仅 3 仓库；不能证明“按需文档无效”；REALM 2026 pp.57–67（DOI 10.18653/2026.realm-1.5）。题名/日期已由 2026-11-23 独立访问确认 |

**可采用结论**：把文档当“按任务提供的不可推断约束 + 路由”，逐条检查收益；
不能把“加文档、压行数、特定文件名”当作正确率保证。收益需要在本仓库任务上验证
（例如修复一个真实缺口所需阅读的模块数是否下降、是否减少重复探索）。

## 4. 本项目历史观察：核实与处置状态

以下按当前实现（2026-11-26 工作区复核；2026-11-23 原始核实口径保留在行内）核对；过期的行数/结论已更新，不照抄旧笔记。

| 观察（2026-11-21 笔记） | 当前核实结果 | 处置 |
|---|---|---|
| 根 `AGENTS.md` 812 行、内容重复 | 现 293 行（2026-11-26 `wc -l` 实测；2026-11-23 口径 259 行为旧值）；已建“任务→先读文档”路由与模块索引 | **已处理**；历史验收记录块仍较长，按“已失效不扩展”原则保留 |
| 拆分为深子包后导航分散 | `src/README.md` + 各模块/子包 README + 12 组兼容 facade 已就位；2026-11-26 结构阶段将 `src/real` 按机体拆为 `src/real/rm65/`、`src/real/r1d/` 子包，并保留 `src/real/*` 的 28 条同对象 facade（`is` 同一对象转发，禁止第二份实现） | **已处理**：real 子包导航见 `src/real/README.md` 与各子包 README，契约由 `tests/test_real_package_contracts.py`、`tests/test_r1d_*` 守护；结构阶段的过程日志在 `.workflow`（不入库），不作为可追溯证据 |
| 兼容 facade 只是属性转发垫片 | `src/sim/episode_artifacts.py` 的 `_FacadeModule` 赋值广播（把旧模块属性写入同步到 11 个实现模块）已按用户批准于 2026-12-08 退休；旧导入保留为同一对象重导出（`is` 相同、`__module__` 指向定义模块），给旧 facade 赋值只重绑旧模块自己的名字，不传播、不报错、不告警、无兼容开关/代理；外部打桩须改真实查找点 | **已处理（广播退休）**：理由是隐式跨模块写入耦合、无生产消费者、减少维护知识；“同一对象转发、禁止第二份实现”现行要求不变，旧导入与事务合同保留，由 `tests/test_artifact_import_contracts.py` 等守护 |
| `serialization` 与 `dependencies` 逻辑双向依赖 | 现 `dependencies` 明确不反向依赖 `serialization`（模块注释 + 测试断言）；`serialization` 仍有函数内延迟导入 `dependencies._assets_section` | **已处理（A1 artifact 依赖方向）**；延迟导入保留以避免导入期环/副作用，由 `tests/test_artifact_dependency_direction.py` 守护 |
| `_DiagnosticCollector` 集中执行/证据/判定/写盘；测试构造私有对象 | 证据快照/纯评估/写盘已拆分（`1a70ee2`；B1 后位于 `src/real/r1d/diagnostics/`，契约见该子包 README）；集成边界仍为私有类（`src/real/r1d/r1d_diagnostics.py` 的 `_DiagnosticCollector`），`tests/test_r1d_diagnostics.py` 仍通过其私有状态构造 verdict | **部分处理/待验证**：拆分边界已文档化，集成边界是否重构待 S4–S6 验收判定落地后按风险决定；不为“看起来更模块化”做高风险拆分 |
| `joint_test` 技术债未审查 | 2026-11-21 记录的负幅值/STEP 绕过预检与 SINE/STEP 指标问题已修复：`4e7d1ac`（J1 整组波形预检，新增 `src/joint_test/parameters.py` 与 `tests/test_joint_tracking_preflight.py` 等）与 `871afbf`（J2a 指标语义，改 `analyzer.py`/`types.py`/`plotter.py`/`experiment.py`，新增 `tests/test_joint_tracking_metrics.py` 等）；`src/joint_test/safety.py` 的 `JointSafetyGuard.check_preconditions` 以真实跳变检查 STEP 幅值，`src/joint_test/parameters.py` 的 `resolve_waveform_config` 要求幅值有限且 ≥0 | **已针对描述项修复**；原始 2 P1 + 5 P2 清单来自未入库 `docs/architecture/` 笔记，**无法逐项复核→原始债务清单待核实**，不据此宣称全部清债 |
| 历史报告引用行号/目录易漂移 | 本轮修复 8 个失效历史报告链接（数据目录改名/相对深度/背景链日期）与 2 个未随仓库分发文档链接；核心文档行号引用改为符号/模块定位 | **已处理**：新增/修改引用优先符号定位与可解析链接，避免行号 |
| `docs/architecture/` 过程资料有长期价值 | 该目录不入库；长期有效的模块约束在根 AGENTS 与模块 README，本文承接可公开的治理结论 | **已处理**：过程归档不提交，正式资料落在 `docs/` |

## 5. 文档分工表（单一事实来源）

| 文档层级 | 只维护什么 | 不重复什么 |
|---|---|---|
| 根 [AGENTS.md](../AGENTS.md) | 全局硬约束、事实来源边界、任务→入口路由、验收口径、Skills 索引 | 模块细节、算法公式、完整脚本/资源清单 |
| [docs/README.md](README.md) | docs 地图与阅读路径 | 机制内容、实验数字 |
| [src/README.md](../src/README.md) 与各模块 README | 模块职责/依赖方向/公开入口/不变量/验证命令/“何时读” | 算法推导、实验结论 |
| [rm65_mpc_ilqr_core.md](rm65_mpc_ilqr_core.md) | MPC/iLQR/Tube 机制、代价与源码核对点（符号级） | 复现命令、验收数字 |
| [architecture_and_algorithm.md](architecture_and_algorithm.md) | 现行架构 §0 + 历史架构与勘误 | 机制细节（指向 core 文档） |
| [r1d_v12_usage.md](r1d_v12_usage.md) | 复现/验收命令、配置分层、产物字段、限制（带日期/平台） | 算法原理（指向 core/README） |
| `docs/experiments/` | 设计（做什么）→ 报告（结果如何，带日期/平台）→ 数据位置 | 代码机制 |
| 本文件 | 治理原则、来源证据、耦合/文档分工、收敛验收标准 | 项目事实细节（全部指向其他文档） |
| 局部 `AGENTS.md`（如需） | 仅该目录的特殊约束 | 全局规则复制 |
| docstring 与 tests | 接口语义与行为契约 | 跨模块导航 |

## 6. 设计与拆分判断

**从真实变更出发。** 说明当前需求或维护问题，以及最简单可行的处理方式。新增抽象、依赖、配置项或兼容路径，应对应具体需求或约束；重要权衡简述理由即可。

**先调整数据与状态表达。** 对重复逻辑和特殊分支，检查是否存在重复状态、含义混杂的数据或职责错位。能通过统一表示消除的特殊情况，优先在其来源处处理；真实业务差异、安全检查和错误处理应明确保留。

**按隐藏的知识划分子包。** 拆分前说明各部分负责什么、隐藏什么，以及调用方仍需知道什么。频繁共同变更、共享实现细节的代码宜保持在一起；具有独立职责、仅通过稳定契约协作的部分适合分开。拆分后如果调用方仍需协调多个内部步骤，或修改同一行为仍需跨多个文件同步，继续检查边界是否合理。

**保持已有外部契约。** 核对受影响的公开入口、默认行为、错误语义和产物格式；涉及兼容 facade 时，遵循项目已有的同对象转发要求。有意改变契约时，明确批准范围、调用方影响和迁移方式。

**让治理成本与收益相称。** 结构调整服务于当前任务。范围外的简化机会记录为建议；新增目录、接口、文档和检查应减少具体维护负担。可以保留现有结构，也可以在任务范围内合并过度细碎的实现。

## 7. 可执行检查与合理例外

优先复用已有检查，不重复造脚本：

- 依赖方向与无环：`tests/test_artifact_dependency_direction.py`（静态 AST 收集
  `src/sim/artifacts` 运行期导入边 + 子进程导入顺序）；`tests/test_model_asset_imports.py`、
  `tests/test_artifact_import_contracts.py`、`test_paired_analysis_imports.py` 等覆盖
  各深子包的导入契约与 facade 同一对象。
- façade/兼容路径：必须有“新包对象 `is` 同一对象”的测试；禁止第二份实现。
- 文档：Markdown 链接/锚点可解析；新增文档必须从 `docs/README.md` 或根 AGENTS 可达；
  引用源码用符号/模块定位，不用易漂移行号；历史数字带日期与平台，未核实显式标注。
- 导入期副作用：`import` 不得加载模型/启动仿真/写文件；函数内延迟导入只用于避免
  循环或导入期副作用，并必须注释理由。

**合理例外（不机械判“高耦合”即错误）**：依赖注入装配工厂、共享契约/schema、
`types`/聚合入口天然高耦合；为旧导入保留的同对象兼容 facade（只重导出、不复制
实现）同属兼容服务的合理形式；这类结构应检查“是否只有一份实现、是否有测试锁定
对象同一性”，而不是按耦合数字直接拆分。属性读写广播不因“兼容”自动归入该例外：
旧 facade 赋值隐式改写实现模块，会形成额外的跨模块写入耦合，只在具体批准范围内
保留（`episode_artifacts` 的广播已按用户批准于 2026-12-08 退休，见 §4）。

## 8. 持续收敛与验收标准

每个治理轮次（重构/文档迁移后）按下列标准自查，并记录证据：

1. 选取与本次变更相关的代表性维护场景，检查所需理解的实现知识、跨模块协调和重复探索是否减少。
   若新增边界带来额外阅读或跳转，说明它换取的职责隔离或契约收益；文件与文档数量仅作观察依据。
2. 行为正确性由既有测试/检查兜底；只有实际缺口才补测试，不为纯文档加测试。
3. 文档与实现一致：README/docstring 与代码同一提交更新；引用符号存在；链接可解析。
4. 过期资料及时删除或标注“历史记录/未核实”，不把计划写成结果、不把仿真临时值写成
   硬件权威值。
5. 治理本身可执行：每轮的检查命令、链接探针结果与来源核对状态可复现，并能指出
   “已处理/保留/待验证”的差异。
6. 行数、文件数、README 数量只作为复查触发条件，不作为验收指标。

## 9. 相关文档

- 全局约束与路由：[AGENTS.md](../AGENTS.md)
- 文档地图：[docs/README.md](README.md)
- 源码模块与依赖：[src/README.md](../src/README.md)
- 模块设计 Skill：[skills/framework_design.md](../skills/framework_design.md)、
  [skills/file_management.md](../skills/file_management.md)
