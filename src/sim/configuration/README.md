# configuration — V12 配置层

B1 迁移完成后，V12 任务配置的**全部解析实现**都位于本包；旧模块
`src/sim/v12_config.py` 只保留同名对象重导出，保证旧导入路径、`__all__`、
对象身份（`is`）与行为不变。

## 模块布局

| 模块 | 职责 |
|------|------|
| `types.py` | `ResolvedV12Config` 唯一类定义、`_ConfigDict`、冻结/深拷贝/递归相等比较 |
| `validation.py` | `_v_*` 校验器、`_OVERRIDE_VALIDATORS` 白名单注册表、任务覆盖展开与校验 |
| `defaults.py` | CLI 缺省值表、机器人配置来源合并、基线值构建、服务箱自动值、`_set_value` |
| `selection.py` | 机器人选择（RM65/R1D）、`R1DConfigRegistry`、`R1D_V12_REGISTRY`、任务覆盖 YAML 校验 |
| `overrides.py` | `normalize_explicit_options`、任务覆盖应用、显式 CLI 覆盖、PD 增益解析 |
| `objectives.py` | 阶段运动权重唯一迁移实现：`MotionWeights` / `WeightMigrationReport`、`resolve_motion_weights`、`MPCConfig` 适配器、规范化快照；目标配置壳纯函数 `resolve_objective_spec` |
| `resolution.py` | 仓库根/配置目录常量、`_finalize` 收尾派生（含运动权重单次迁移与 `cost.objective` 严格解析）、唯一入口 `resolve_v12_config` |

## 依赖方向（严格单向）

```
types  ←  validation
types  ←  defaults
types  ←  selection  ←  validation, defaults
         overrides  ←  validation, defaults, selection
         resolution ← types, validation, defaults, selection, overrides, objectives

objectives: import 期只依赖标准库（不 import 本包任何模块）；
            objective 解析在函数内懒加载 src.ilqt.objectives.{factory,types}
```

- `types.py` 不 import 本包任何上层模块，也不 import 旧 facade；
- 下层不得反向 import `resolution`；`defaults.py` 仅以参数注入方式接收
  `configs_dir`，`overrides.py` 仅以参数注入方式接收 `repo_root`，避免环；
- 旧 facade 只做同名对象重导出，不包含第二份解析实现，也不 import MuJoCo/YAML 运行时依赖。

## 仓库根与配置目录

旧 `src/sim/v12_config.py` 的 `_REPO_ROOT = Path(__file__).resolve().parents[2]`
在迁入 `src/sim/configuration/resolution.py` 后改为
`Path(__file__).resolve().parents[3]`：

```
resolution.py → configuration → sim → src → 工作树根
```

`_CONFIGS_DIR = _REPO_ROOT / "configs"` 必须始终存在。`selection.py` 在
import 时就要为 `R1D_V12_REGISTRY` 构造绝对路径，因此单独派生同一份仓库根；
两处都会在 `tests/test_configuration_migration.py` 中被锁定（含从非仓库
cwd 解析的用例）。

## 阶段运动权重（B2/T4）

旧口径的关节平滑权重 `cost.Q_qdot` / `cost.Q_qddot` / `cost.Q_du` 与
`cost.stage_weights.{far,mid,near}.{Q_qdot_mult,Q_qddot_mult,Q_du_mult}`
**只在输入适配层兼容**：`resolution.py::_finalize` 在全部默认与覆盖合并、
`dt` 确定之后调用 `objectives.py::resolve_motion_weights` 一次性迁移为
冻结三阶段权重，写回规范化快照（`cost.motion_weights` +
`cost.motion_weights_version="motion-weights-v1"`）。旧键本批保留为兼容
镜像（既有 MPC 消费端仍读），新代码必须只读 `cost.motion_weights`。

新配置键（三阶段、每阶段三键必须完整）：

```yaml
cost:
  motion_weights:
    far:  {Q_velocity: 20.001, Q_control_difference: 0.001, Q_acceleration: 0.0}
    mid:  {Q_velocity: 40.002, Q_control_difference: 0.002, Q_acceleration: 0.0}
    near: {Q_velocity: 0.0,    Q_control_difference: 0.0,   Q_acceleration: 0.0}
```

- 公式（唯一实现）：`W_velocity = Q_qdot*m_dot + Q_qddot*m_ddot/dt**2`
  （旧 `Q_qddot` 实际惩罚 `qdot/dt`，故按 `dt**2` 折算为速度权重）；
  `W_control_difference = Q_du*m_du`；旧键迁移不推导离散加速度项
  （`W_acceleration = 0`），新定义可直接给出非负有限 `Q_acceleration`
  （本批生产默认仍为 0，是否可用由 objectives 工厂在 `prepare` 期声明）；
- 阶段划分规则唯一实现在 `objectives.py::select_motion_phase`：`k_hit > 50` 为 far、
  `k_hit > 20` 为 mid、其余为 near（与 `MPCConfig.near_threshold` 无关）；生产侧请用
  `MotionWeights.for_hit_step(k_hit)`，不要复制阈值；
- 显式同时提供旧键与新定义直接 `ValueError`（拒绝双源）；旧键的默认/基线
  来源（`default.yaml`/`v5_active_hit.yaml`/`mpc.yaml`/V12 字面量）不算显式
  冲突；未知键、NaN/Inf、负权重、`dt<=0` 均早失败；
- 规范化快照读取后不再迁移（幂等），权重 dataclass 冻结、构建后不可变；
- 直接 `MPCConfig` 调用者（真机 runner / 旧脚本）与目标工厂缺失 `motion_weights`
  时的回退路径复用同一公式：

```python
from src.sim.configuration.objectives import resolve_mpc_config_motion_weights

motion, report = resolve_mpc_config_motion_weights(config, cost_config, dt=env.dt)
phase_weights = motion.for_hit_step(k_hit)  # far/mid/near 三选一
```

`config` 可为 `MPCConfig`（读 `Q_qdot_base`/`Q_qddot_base`/`Q_du_base` 与
`smooth_far/mid/near`）；`cost_config` 中的旧覆盖键优先。若传入已含
`motion_weights_version` 的快照则直接读取、不再迁移。

## 目标配置壳 `cost.objective`（T6）

`cost.objective` 是目标（objective）的整体配置壳，默认 `None`（保持旧配置
语义：`ResolvedV12Config.objective_spec is None`）。显式提供时只允许三键：

```yaml
cost:
  objective:
    spec_version: 1                 # 可选，缺省 1；当前只支持 1
    id: tennis_joint_reference      # 必填：tennis_hit / tennis_joint_reference
    params:                         # 可选；按 ID 严格校验
      reference_path: experiments/reference/joint_reference.npz
      reference_weight: 1.0
      terminal_reference_weight: 0.0
```

- 内置 ID 只有 `tennis_hit` 与 `tennis_joint_reference`；`tennis_hit` 不接受
  `params`；`tennis_joint_reference` 只接受 `reference_path`（必填非空路径
  字符串）、`reference_weight`（>0，缺省 1.0）、`terminal_reference_weight`
  （>=0，缺省 0.0）；
- 严格 schema 由 `src.ilqt.objectives.factory.objective_spec_from_mapping`
  统一执行；`resolution.py::_finalize` 在 cost 合并与 `dt` 确定之后解析一次。
  任何结构/ID/参数/权重错误都在 `resolve_v12_config` 期抛 `ValueError`
  （消息带 `cost.objective` 前缀），不静默降级、不延后到回合编排；
- 解析结果写入 `ResolvedV12Config.objective_spec`（冻结
  `src.ilqt.objectives.types.ObjectiveSpec`；构造期校验只接受 None 或
  `ObjectiveSpec`，否则 `TypeError`，并参与 `__eq__`）；显式提供时记录
  `sources["cost.objective"] = "V12 配置"`，默认 `None` 不写来源；
- 纯函数入口：
  `src.sim.configuration.objectives.resolve_objective_spec(cost_config)`；
- 任务覆盖白名单只放行三键壳（`params` 子树不展开为叶子点路径），其他
  `cost.*` 未知键仍按“非法任务覆盖键”拒绝；`cost.motion_weights.*` 的
  `Q_acceleration` 允许显式非负有限值（见上节，生产默认 0）。

## 稳定入口

```python
from src.sim.configuration import (
    R1D_V12_REGISTRY,
    R1DConfigRegistry,
    ResolvedV12Config,
    normalize_explicit_options,
    resolve_v12_config,
)
```

旧路径继续可用且对象同一：

```python
from src.sim.v12_config import resolve_v12_config

assert resolve_v12_config is src.sim.configuration.resolve_v12_config
```

私有兼容名 `_OVERRIDE_VALIDATORS`、`_ConfigDict` 仍在旧 facade 重导出，
供 `scripts/exp/run_r1d_paper_smoke.py` 与测试使用。

## 行为红线（迁移期间保持不变）

- 来源顺序（低 → 高）：`default.yaml` → `v5_active_hit.yaml` → `mpc.yaml`
  合并 → V12 脚本字面量默认 → 服务箱自动值（仅未显式给出的时间字段）
  → R1D 注册表任务覆盖 `configs/r1d_v12.yaml`（仅 R1D；显式 `--task-config`
  时降为基础层，未声明字段回退到它）→ 显式 `--task-config` 原生任务文件
  （五顶层 overlay schema）→ 显式 `--task-overrides` → 显式 CLI 旗标；
- 覆盖实现入口：任务覆盖/显式覆盖由 `overrides.py::_apply_overrides` 应用，
  CLI 命名空间由 `overrides.py::_apply_cli` 处理，二者都由
  `resolution.py::resolve_v12_config` 调用；禁止在别处另写第二套覆盖逻辑；
- R1D 原生任务文件（`--task-config`）的 schema 恰为五顶层键
  `schema_version`/`robot_id`/`overrides`/`physics`/`metadata`；overrides
  是点路径白名单，`physics` 整节替换（缺省时回退注册表事实）、`metadata`
  按目标路径逐项合并（文件条目覆盖注册表条目）。显式任务文件仍需要
  `--runtime-config`（overlay 依赖 runtime 重建模型与限位，解析期即失败，
  不留到环境构造）；
- 固定来球：`serve.mode=fixed` 必须同时给出三维 `serve.initial_position`
  与 `serve.initial_velocity`，与采样类来球参数显式冲突时 fail-closed；
  R1D 任务模式只有 `r1d_overlay`（`task_mode` 枚举无第二值）；旧
  `--sim-task-config`/`r1d_fixed_ball_compat` 兼容入口已随 B2/S6 退休，
  不保留旧格式自动翻译；
- `False` / `0` / `None` 三分语义，显式值不被 truthiness 吞掉；
- `sources` 逐字段来源标签、`explicit_options` 仅记录显式项；
- 异常类型与消息口径不变（含 `_validate_overrides` 的历史路径提示文本）。

## 感知配置校验（S14/C-006）

- `resolution.py::_finalize` 在计算派生观测频率后统一校验：若
  `perception.obs_use_kf is True` 而有效观测频率 `obs_freq_effective <= 0`，
  直接抛 `ValueError`，消息说明可设置字段（`perception.obs_freq > 0` 或
  启用噪声观测 `perception.obs_noise_pos` / `obs_noise_vel` 使频率按 `1/dt`
  生效），不自动假设 `1/dt`、不静默让 KF 空转。
- 合法组合保持不变：`obs_freq>0` + KF；`obs_freq=0` 且噪声>0（有效频率
  `1/dt`）+ KF；KF 关闭时任意既有配置。
- 该校验只作用于新运行配置解析入口；直接构造 `perception` 字典绕过
  `resolve_v12_config` 的调用方不在保证范围内（不得据此宣称 KF 已生效）。

## 测试

```bash
python -m pytest tests/test_v12_config.py tests/test_configuration_migration.py \
    tests/test_configuration_objective_shell.py tests/test_runner_factory_config.py -q
python -m ruff check src/sim/configuration src/sim/v12_config.py \
    tests/test_configuration_migration.py tests/test_v12_config.py \
    tests/test_configuration_objective_shell.py tests/test_runner_factory_config.py
```

## 最小 import 用例

```python
from src.sim.configuration import ResolvedV12Config, resolve_v12_config

print(ResolvedV12Config.__module__)  # src.sim.configuration.types
print(resolve_v12_config.__module__)  # src.sim.configuration.resolution
```


## 何时读

改 V12 配置优先级、来源追踪、R1D 注册表或 CLI 显式覆盖时先读本文件；
只跑固定案例时直接看根目录 README / `docs/r1d_v12_usage.md`。
