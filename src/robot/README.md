# src/robot — 机器人描述、模型资产与装配

## 何时读

- 改机器人配置、球拍档案、R1D 模型片段或 MuJoCo 装配逻辑时。
- 排查 mesh/XML 路径、依赖闭包、模型哈希、关节限位或 TCP 绑定时。
- 需要确认 RM65/R1D 的 DOF 数、qpos/qvel 索引、球拍末端链、资产目录或配置分层时。
- 只需要共享结果类型（`RacketAssembly` / `RobotModelBundle`）时。

## 职责

| 路径 | 职责 |
|------|------|
| `model_assets/` | 模型文件级依赖扫描：引用解析、路径归一化、闭包与缺失清单 |
| `model_building/` | 模型装配：R1D 模板、球拍、场景、加载与绑定 |
| `model_building/types.py` | `RacketAssembly` / `RobotModelBundle` 唯一类定义 |
| `robot_profile.py` | `RobotProfile`：`configs/robots/*.yaml` 的身份/路径/关节语义 |
| `racket_profile.py` | `RacketProfile`：球拍几何/质量/COM/惯量/安装/来源 |
| `runtime_parameters.py` | `RobotRuntimeParameters` / `SceneParameters`：运行参数纯参数层 |
| `model_binding.py` | `ModelBinding`：名称 → qpos/qvel/actuator 地址 |
| `model_factory.py` | 兼容 facade：`load_robot_model` / `collect_model_dependencies` / 模板生成 |
| `model_kinematics.py` | `ModelKinematics`：TCP 位姿/雅可比探针 |
| `rm65_model.xml`、`r1d_*.xml` | MuJoCo 模型与 R1D 片段（生成物勿手改） |

## 稳定入口

```python
from src.robot.model_factory import (
    collect_model_dependencies,
    load_robot_model,
    write_r1d_model_template,
)
from src.robot.model_building import RacketAssembly, RobotModelBundle
from src.robot.robot_profile import load_robot_profile
from src.robot.racket_profile import load_racket_profile
```

- `load_robot_model(profile, parameters, *, racket_profile=None) -> RobotModelBundle`
- `collect_model_dependencies(profile, parameters, *, arm_fragments=()) -> tuple[dict, ...]`
- 旧路径 `src.robot.model_factory` 与新包导出同一对象（`is` 相同，详见下文「深子包与兼容 facade」）；不要复制第二份实现。

## 允许依赖

- `model_assets` 只依赖标准库、`pathlib`、字符串/路径工具；不导入 MuJoCo、`src.sim`、`src.ilqt`。
- `model_building` 依赖 `model_assets`、`robot_profile`、`racket_profile`、`runtime_parameters`、`model_binding` 与 `src.utils.mujoco_loader`。
- `src.robot` 不得 import `src.sim` / `src.ilqt` / `scripts`；import 期不加载模型、不读 YAML。

## 模型维数与关节布局

RM65 双臂模型的 DOF 数与关节顺序以 `src/robot/rm65_model.xml` 为唯一事实来源；完整模型含 12 个铰链关节 + 球 freejoint + 12 个力矩 `motor`。

- MuJoCo 模型维数：`nq=19`（12 臂关节 + 球 7）、`nv=18`（12 臂关节 + 球 6）、`nu=12`（右臂 6 + 左臂 6）；XML 内只有力矩 `motor`，位置模式由运行时切换。
- 执行/规划状态（`RM65Env` / `PlanningEnv`）：`x = [q(6), qdot(6)] ∈ R^12`，只含右臂 6 个驱动关节；球自由关节单独计，不进入该状态（执行环境 `nv=18` 为双臂 + 球自由度）。
- 控制：`u = tau(6) ∈ R^6`（力矩模式，默认）或 `u = q_desired(6)`（位置模式，`--position-mode`）。
- 左臂 6 关节不进入状态/控制，保持在待机角；完整模型维度与执行状态维度不要混用。
- 末端执行器：球拍面中心点 `racket_center` site。

## RM-65B 12 自由度双臂

RM-65B 为双臂各 6 关节的工业机械臂，安装在垂直桩柱上方；物理上仅右臂装拍并作为主动臂，左臂不驱动、保持零位。下表 qpos 索引对应未拆分的 RM65 MuJoCo 模型（`src/robot/rm65_model.xml`）。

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

- `qpos[12:19]`（7 维：位置 xyz 在前 `[12:15]`，四元数 wxyz 在后 `[15:19]` —— MuJoCo free joint 布局）
- `qvel[12:18]`（6 维：线速度 `[12:15]` + 角速度 `[15:18]`）

## 球拍与末端执行器链

- 球拍连杆沿法兰局部方向延伸，球拍面在连杆末端；末端执行器为拍面中心 site `racket_center`。
- 装配链：`r_flange` → `r_racket_body`（内含 `r_racket_handle` / `r_racket_face` geoms）→ 拍面中心 `racket_center`（site 位于 `r_racket_body`，局部 `pos="0 0 0.25"`）。
- 臂展约 850 mm（单臂）为工程近似值；精确链路与尺寸以 `src/robot/rm65_model.xml` 各 body/site 为准。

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

## 配置分层与事实来源

`configs/` 按关注点分层（数值参数放 YAML，不在代码硬编码）：

| 路径 | 内容 |
|------|------|
| `configs/default.yaml` | 默认超参（dt、iLQR、关节约束、执行器 PD 等） |
| `configs/robots/rm65.yaml` | RM65 描述：身份 + 模型路径 + 关节语义名称（无数值参数） |
| `configs/robots/r1d_left.yaml`、`r1d_right.yaml` | R1D 双侧描述（侧别由路径表达，阶段 2，非临时数值） |
| `configs/robots/r1d_runtime_left.yaml`、`r1d_runtime_right.yaml` | R1D 运行参数；未知限值显式 `null`，禁止代填 |
| `configs/robots/r1d_sim_runtime_left.yaml`、`r1d_sim_runtime_right.yaml` | R1D 仿真运行参数（仿真临时值，全部 provisional） |
| `configs/robots/r1d_v12_runtime_right.yaml` | R1D×V12 运行参数（provisional）；含 `joint_dynamics`（估计阻尼/armature，单一来源） |
| `configs/robots/r1d_protocol_manifest.yaml` | R1D 整机控制协议 manifest（G1 冻结值 + null 待确认项，唯一协议事实来源） |
| `configs/robots/r1d_hardware_left.yaml`、`r1d_hardware_right.yaml` | R1D 硬件配置模板（校准/限值/timing 待现场冻结） |
| `configs/robots/d2_runtime.yaml` | D2 历史资产运行参数（不作 R1-A7-D 验收依据） |
| `configs/r1d_sim_left.yaml`、`r1d_sim_right.yaml` | R1D 仿真任务配置（来球/工作区/MPC/代价） |
| `configs/r1d_v12.yaml` | R1D×V12 任务覆盖（相对 V12 的稀疏差异）；含 `physics` 球物理与 `metadata.target` 来源标记 |
| `configs/rackets/rm65_legacy.yaml`、`blade100_v9_reference.yaml` | 球拍档案（旧拍 XML 导出 / Wilson Blade 100 V9 参考） |
| `configs/scenarios/r1d_stage3_reachable.yaml`、`configs/scenarios/r1d_stage3_left_reachable.yaml` | 阶段 3 右/左臂固定可达案例（各自三路径、seed 42；均 `expected_hit_type: active`，为 current-geometry active 命中硬验收：右侧对应 `tests/test_r1d_closed_loop.py::test_right_fixed_case_safety_and_deterministic`，左侧（2026-11-25 S6 新增）对应同文件的 `test_left_fixed_case_safety_and_deterministic`；Linux x86_64/Python FD provisional，详见 [docs/r1d_v12_usage.md](../../docs/r1d_v12_usage.md) §5.1.1 与 [2026-11-25 合并预检报告](../../docs/experiments/reports/2026-11-25-merge-precheck-final.md) §3.4） |
| `configs/scenarios/r1d_v12_active.yaml` | R1D×V12 两模式固定案例冻结覆盖与复现命令 |
| `configs/experiments/`、`configs/real_robot_test.yaml` | 实验 manifest 与真机测试辅助配置 |
| `configs/mpc.yaml`、`v4_follow_through.yaml`、`v5_active_hit.yaml`、`real_robot.yaml` | MPC 参数、随挥/主动击球策略、真机标定配置 |

事实来源规则：

- 模型结构/DOF/关节顺序：`src/robot/rm65_model.xml`；球拍物理参数：`RacketProfile` 与 `configs/rackets/*.yaml`；R1D 协议槽位/冻结值：`configs/robots/r1d_protocol_manifest.yaml`。
- 未知硬件参数保持显式 `null`，禁止用猜测值代填；仿真临时值标注 provisional，不得表述为真机实测。
- R1D 关节阻尼/armature 单一来源：runtime `joint_dynamics` 节（`source=estimated`、`provisional=true` 估计值），缺节时 `resolve_joint_dynamics` 回退 `src/robot/constants.py` 标称值并告警；执行/规划/规划工厂统一经同一注入入口，禁止各处另写数值。
- R1D 球物理（球半径/恢复系数/摩擦/质量）单一来源：task `physics` 节（`source=estimated_model`、`provisional=true`），缺节回退 constants 标称值并告警；数值写入 scene 并记录 sources。
- R1D 目标区域（`target.center`/`offset`/`workspace_radius`）当前为 provisional/unknown 仿真值，来源与临时性随解析结果进入 `target_metadata`（`source`/`kind`/`provisional`）并写入产物；不得把 provisional 值转述为真机权威值。
- R1D 有效物理身份由 `src/sim/episode/physics.py::effective_physics_identity`（`r1d_effective_physics_v1`）按构建后执行/规划模型的实际数组与 physics override scale 计算；可用时写入产物 `physics_identity` 与 `input_sha256["effective_physics"]`。旧产物缺该节按 unknown 读取，不回填。
- 历史实测数字引用时必须附日期与报告路径；输入快照与哈希规则见 [src/sim/artifacts/README.md](../sim/artifacts/README.md)。

## 深子包与兼容 facade

| 关注点 | 推荐入口 | 兼容路径（旧） | 兼容方式 |
|--------|----------|----------------|----------|
| 模型文件依赖闭包 | `src.robot.model_assets` | `src.robot.model_factory` | 同名对象重导出（`is` 相同） |
| 模型装配 | `src.robot.model_building` | `src.robot.model_factory` | 同名对象重导出（`is` 相同） |

- 新代码优先 import 推荐入口；兼容路径必须转发同一实现，禁止第二份实现。
- 依赖方向：`types ← 实现模块 ← facade`；`model_assets` 为底层（无 MuJoCo 依赖），`model_building` 依赖 `model_assets`、配置层与 `src.utils.mujoco_loader`。
- 兼容对象清单与签名由 `tests/test_model_asset_imports.py` 锁定（`test_public_api_is_reexported_identically` / `test_frozen_signatures_and_module_paths`）。

## R1D 单侧模型与渲染

- 模型：单侧主动臂（每个案例使用其自身一侧的主动臂）+ 对侧**无关节静态渲染臂**——对侧臂先烘入待机姿态，再删除全部 joint/freejoint 与法兰 site（对侧片段不添加 actuator），场景 `nq/nv/nu=7` 不变。
- 地面/白线/落地支撑柱按 RM65 配置加入模板；stage3 固定案例两侧均为 current-geometry active 硬验收：右侧 `configs/scenarios/r1d_stage3_reachable.yaml` 与左侧（2026-11-25 S6 新增）`configs/scenarios/r1d_stage3_left_reachable.yaml` 各由 `tests/test_r1d_closed_loop.py` 对应固定案例测试 node 守护；旧“左臂仅用于渲染/短回合验证（允许未命中）”的 stage3 口径已由左侧 active 固定案例取代。
- V12 共享管线仍为右臂主动、左臂静态渲染；`tests/test_r1d_v12_acceptance.py` 的两模式只覆盖右臂冻结案例，属独立冻结验收，不能把其结论推论到左臂。固定案例口径见 [docs/r1d_v12_usage.md](../../docs/r1d_v12_usage.md) §5.1.1 与 [2026-11-25 合并预检报告](../../docs/experiments/reports/2026-11-25-merge-precheck-final.md) §3.4（Linux x86_64/Python FD，provisional）。
- 模板由 `src.robot.model_building.template` 生成；`r1d_model_left.xml` / `r1d_model_right.xml` 为生成物，勿手改。

### 配置分层

- 描述 `configs/robots/r1d_{left,right}.yaml`（阶段 2，非临时数值）。
- 仿真运行参数 `configs/robots/r1d_sim_runtime_{left,right}.yaml`（仿真临时值，全部 provisional）。
- 仿真任务 `configs/r1d_sim_{left,right}.yaml`（来球/工作区/MPC/代价）。
- R1D×V12 任务覆盖 `configs/r1d_v12.yaml`（`physics` 球物理单源、`metadata.target` 来源标记；`target.*` 数值 provisional）。
- R1D×V12 运行参数 `configs/robots/r1d_v12_runtime_right.yaml`（provisional；`joint_dynamics` 为阻尼/armature 估计值单一来源）。
- 固定可达案例 `configs/scenarios/r1d_stage3_reachable.yaml`（右臂）与 `configs/scenarios/r1d_stage3_left_reachable.yaml`（左臂，2026-11-25 S6 新增）：各自三路径、seed 42、`expected_hit_type: active`，两侧均为 current-geometry active 命中硬验收（各自由 `tests/test_r1d_closed_loop.py` 的固定案例测试 node 守护）；V12 两模式（`tests/test_r1d_v12_acceptance.py`）只覆盖右臂，不构成左臂验收。详见 [docs/r1d_v12_usage.md](../../docs/r1d_v12_usage.md) §5.1.1。

## R1D 模型与维度

- 右臂 7 主动 DOF + 自由球；执行环境 `nq=14/nv=13`（7 臂 + 7 球 qpos / 7 臂 + 6 球 qvel），规划环境 `nq=nv=7`，`nu=7`；左臂固定姿态静态渲染。
- R1D 执行侧球弹跳在 `ProfileSimEnv.step()` 中与 RM65 解析规则逐式一致：`z<r 且 vz<0 → z=r、vz=-vz*0.75、vx/vy*0.95`；球半径/恢复系数/切向摩擦来自 task `physics` 节（`source=estimated_model`/provisional），缺节回退 constants（`BALL_RADIUS=0.033`、`BOUNCE_RESTITUTION=0.75`、`BOUNCE_TANGENTIAL_FRICTION=0.95`）。
- R1D×V12 路径的配置分层、球拍与产物规则见 [docs/r1d_v12_usage.md](../../docs/r1d_v12_usage.md) 与 [src/sim/artifacts/README.md](../sim/artifacts/README.md)。

## 测试

```bash
python -m pytest \
  tests/test_model_asset_imports.py \
  tests/test_model_building_migration.py \
  tests/test_r1d_model.py \
  tests/test_r1d_assets.py \
  tests/test_racket_profile.py \
  tests/test_refactor_shared_types.py -q
```

## 最小用例

```python
from src.robot.robot_profile import load_robot_profile
from src.robot.runtime_parameters import load_runtime_parameters
from src.robot.model_factory import load_robot_model

profile = load_robot_profile("configs/robots/r1d_right.yaml")
params = load_runtime_parameters("configs/robots/r1d_runtime_right.yaml", profile)
bundle = load_robot_model(profile, params)
print(bundle.model.nq, bundle.binding.tcp_site_id)
```

更多细节见 `model_assets/README.md` 与 `model_building/README.md`。
