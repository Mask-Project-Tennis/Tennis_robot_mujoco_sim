# R1D × V12 使用与复现指南

> 版本：2026-11-19（T9 交付）；2026-11-23 增补 §6.3（B5/S13 物理身份与评分版本）；
> 2026-11-25 增补 §5.1 左右臂 stage3 固定案例（B2 合并预检 S5/S6，Linux x86_64 / Python FD 本机口径）
> 适用范围：本仓库 `main` 分支上的 R1D 单臂 V12 共享管线、实物规格球拍、
> 两模式固定案例与论文实验 smoke 链路。T9 交付记录日期为 2026-11-19；当时分支名
> `feat/r1d-v12-parity` 已不存在，本文以当前工作区实测与带日期报告为准。
> 本文只描述**已经实现并被测试/产物验证**的命令；超出本文范围的参数组合
> 视为未验收。

> 2026-11-28 整理：入门见[适配介绍](r1d_adaptation_overview.md)，本轮调参结果见[调参指南](r1d_tuning_guide.md)。本文保留带日期历史案例；历史案例依赖各自冻结配置；改变 stage3 准备姿态后必须重新验证，不能直接沿用历史结果。

## 0. 快速导航

| 要做什么 | 去哪里 |
|---|---|
| 看共享管线入口与 RM65/R1D 分派 | §1「这是什么」 |
| 跑 R1D×V12 两模式固定案例（硬验收） | §4「R1D 固定案例」 |
| 跑 R1D 闭环仿真/旧 stage3 兼容入口 | §5「R1D 其他常用入口」§5.1「阶段 3（r1d_runner）兼容入口」 |
| 跑论文 smoke 链路（runner→统计→图表） | §8「论文实验 smoke 链路」 |
| 用多机器人关节查看器 | §7 末尾「多机器人关节查看器」 |
| 查配置分层、球拍来源、物理身份/评分版本 | §6「配置分层」§6.2「球拍（RacketProfile）与来源」§6.3「物理身份、provisional 标记与评分版本」 |
| 查留出集、非实时等限制 | §9「留出集与限制」 |
| 查可版本控制的证据索引 | §10「证据索引」 |

## 1. 这是什么

原 V12 任务（`scripts/rm65_mpc_v12.py`）已从 RM65 专用流程改造成
“机器人无关的共享管线”：

```
scripts/rm65_mpc_v12.py
  └── src/sim/configuration/        resolve_v12_config(args, explicit) -> ResolvedV12Config
  └── src/sim/robot_adapters/       build_v12_robot(config)           -> V12RobotBundle
  └── src/sim/episode/              run_v12_episode(config)           -> V12EpisodeResult
  └── src/sim/artifacts/            write_episode_artifacts(...)      -> v12_episode.json/.npz
```

同一入口按 `--robot-config` 分派：

- RM65：`configs/robots/rm65.yaml`（默认），力矩/位置模式、原有输出与
  `__RESULT__` 行保持；
- R1D：`configs/robots/r1d_right.yaml`（右臂主动，左臂静态渲染），
  7 主动关节 + 自由球，执行环境 `nq=14/nv=13`、规划环境 `nq=nv=7`、`nu=7`；
- R1D 的配置注册表显式映射到 V12 专用 runtime/task/racket：
  - `configs/robots/r1d_v12_runtime_right.yaml`
  - `configs/r1d_v12.yaml`
  - `configs/rackets/blade100_v9_reference.yaml`

## 2. 环境

```powershell
conda activate mujoco_tennis
# 本机验证版本：Python 3.11.15 / mujoco 3.9.0 / numpy 2.4.6 / scipy 1.17.1
python setup.py build_ext --inplace      # 若 C++ 扩展未编译；R1D 走 Python FD 后端
```

> Windows 控制台中文乱码时设置 `$env:PYTHONUTF8='1'; $env:PYTHONIOENCODING='utf-8'`。
> R1D 当前不强制/不使用 C++ 后端（`--solver-backend cpp` 会被明确拒绝），
> 产物 `backend.effective` 记录实际内核（通常 `python-fd`）。

## 3. 用户原命令（RM65，必须保持可用）

```bash
# 力矩模式（默认）
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --viewer

# 位置模式
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --viewer --position-mode

# 无渲染/离线，9 m/s
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 9 --no-plot
```

T0 基线证据（seed 42；2026-11-19 首冻于 Windows，2026-11-20 在 Linux 复现）：

- 逐位基线按平台存放：`results/r1d_v12_parity/baseline/platforms/<platform_tag>/`
  （`linux-x86_64` 为主平台，`windows-amd64` 保留源机证据；标签见
  `src/utils/platform_tag.py`）；
- 同平台重复运行 npz 逐键相同（两模式 `all_equal=true`，`max_abs_diff=0.0`）；
- 跨平台只差浮点末位：RM65 torque `u` 最大 1.3e-6、`ball_pos` 2.0e-8；
  position `q_desired` 9.2e-5、`ball_pos` 1.2e-5；证据
  `baseline/cross_platform_{torque,position}.json`；
- `__RESULT__`（Linux 实测，除 `first_plan_ms` 墙钟外与 Windows 一致）：
  torque `pos_error=0.118449, min_dist=0.108581, v_racket=1.486`；
  position `pos_error=0.149509, min_dist=0.149509, v_racket=1.659`；
- R1D 固定案例期望值按平台记录：
  `configs/scenarios/r1d_v12_active.yaml::modes.*.expected_by_platform`；
- manifest v2：`experiment_data/r1d_v12_parity/baseline/manifest.json`
  （`primary_platform=linux-x86_64`，含 `platforms`/`cross_platform` 与 T0 历史快照）。

## 4. R1D 固定案例（硬验收）

冻结场景：`configs/scenarios/r1d_v12_active.yaml`（同一成人拍/安装/目标区/
发球 7 m/s + bounce 0.75；两模式只在 MPC/执行器覆盖上不同）。

```bash
# torque：固定 seed42 真实拍面 active
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml --seed 42 --no-plot \
  --serve-box --ball-speed 7 --output results/r1d_active_torque \
  --task-overrides mpc.total_horizon=270 \
  --task-overrides mpc.fixed_horizon=260 \
  --task-overrides mpc.far_threshold=300 \
  --task-overrides mpc.racket_speed=3.0 \
  --task-overrides mpc.target_speed=3.0 \
  --task-overrides mpc.normal_weight=0 \
  --task-overrides mpc.no_follow_through=true

# position：固定 seed42 真实拍面 active
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml --seed 42 --no-plot \
  --serve-box --ball-speed 7 --position-mode --output results/r1d_active_position \
  --task-overrides mpc.total_horizon=270 \
  --task-overrides mpc.fixed_horizon=260 \
  --task-overrides mpc.racket_speed=1.5 \
  --task-overrides mpc.target_speed=1.5 \
  --task-overrides mpc.normal_weight=0
```

冻结结果（v2 产物，`experiment_data/r1d_v12_parity/baseline/` 不含此项，
逐回合产物在 `results/r1d_v12_parity/t7/` 与 `validation/`）：

| 模式 | seed | physical_hit_type | step | face_speed [m/s] | distance [m] | failure_reason | wall [s]（历史） |
|---|---|---|---|---|---|---|---|
| torque | 42 | active | 259 | 1.7893 | -0.007512 | null | ≈94.8 |
| position | 42 | active | 255 | 0.8412 | -0.005437 | null | ≈59.0 |

表中 wall 是 **2026-11-19 Windows 记录**（历史参考，不是当前平台实测）；平台迁移说明
见 parity 报告附录 C。**2026-11-23 Linux x86_64 基线实测**（`00-baseline`，K-001 修复前；
修复仅刷新派生常量，未重测耗时）：torque 首 plan ≈10.9 s / 整回合 ≈35.2 s，position
首 plan ≈19.5 s / 整回合 ≈20.6 s（详见 §9 限制 1）；两平台数值不可互相外推。

判据：`hit.physical_hit=true` 且 `physical_hit_type=active`，`contact_events` 中
`surface_kind=face`、`physical_contact=true`、`distance_m<=0`，同一物理步
`face_speed_m_s>0.3`。不得用 `pos_error`/回放合成反弹替代。R1D 上 legacy `hit_type`
与 `physical_hit_type` 同源（见 §7 同源说明）；不得把两者的结构冗余误读成两套独立判据。

验收测试：

```bash
python -m pytest tests/test_r1d_v12_acceptance.py -q
# 3 passed（2026-11-23 Linux x86_64 复测；真实跑两模式固定案例，约 1–4 分钟）
```

带日期证据：上述硬验收数字/耗时、判据与复现命令见
[2026-11-18 R1D×V12 parity 报告](experiments/reports/2026-11-18-r1d-v12-parity.md) §5.3
与附录 D（2026-11-23 复测勘误）；留出集（seeds 0–9 × 两模式）见同报告 §6。
测试入口是 `tests/test_r1d_v12_acceptance.py`；全量 `pytest tests/` 的 T0 既有失败口径见 §9 第 5 条。
历史数字引用必须带日期。

**2026-11-23 K-001 复测勘误（Linux x86_64）**：`7426776`（2026-11-22，“refresh MuJoCo
derived constants after overrides”）物理修复后，torque 固定案例 face_speed 由
`1.7893074867918355` 变为 `1.7893126535479662`（接触步 259、`contact_distance` 不变，
物理语义未变）；冻结场景值已按本机实测更新（`1e-12` 判据不变，未回退常量刷新）。
修复前 2026-11-23 两次独立实测为 1 failed / 2 passed；此前“3 passed”的历史值为修复前口径。
Windows/default 期望值（1.7893074935443316）未在本机复验，不得据 Linux 实测外推。

## 5. R1D 其他常用入口

```bash
# 通用短回合（默认 runtime + task overlay；不保证 active）
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml \
  --seed 7 --no-plot --serve-box --ball-speed 7 \
  --output results/r1d_short

# 显式旧球拍（RM65 parity / 回放对照）
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml \
  --racket-config configs/rackets/rm65_legacy.yaml \
  --seed 42 --no-plot --serve-box --ball-speed 7 \
  --output results/r1d_legacy_racket

# 旧 stage3 固定任务兼容入口（schema v1 仍写）
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml \
  --runtime-config configs/robots/r1d_sim_runtime_right.yaml \
  --sim-task-config configs/r1d_sim_right.yaml \
  --output results/r1d_stage3_legacy --seed 42 --no-plot
```

- `--racket-config` 缺省：R1D 注册表用 `blade100_v9_reference`；RM65 仍用 XML
  内建 legacy 拍，不需要该参数。
- `--task-overrides path=value` 只能覆盖 T3 白名单点路径；未知/非法值在加载
  模型前失败。
- R1D 命令不需要也不应再传 `--runtime-config`/`--sim-task-config`（注册表自动
  指向 V12 专用文件）；传旧三件套仍走旧兼容路径。
- 左臂配置（`r1d_left.yaml`）只保留渲染/基础资产用途；2026-12-02 起不再承担击球兼容验收（见 §5.1.1）。

### 5.1 阶段 3（r1d_runner）兼容入口

> 支持范围更新（2026-12-02 用户决策，2026-12-06 文档整理）：左臂击球兼容验收已退出范围；保留左侧模型、配置、映射、硬件与通用安全。下文左右臂固定案例及测试数量为 2026-11-25 历史记录，不作为当前左臂验收承诺。本次仅更新文档，不删除历史配置或测试。

旧 R1D 闭环（非 V12 共享管线）仍保留：`scripts/rm65_mpc_v12.py` 在旧三件套
（`--runtime-config`/`--sim-task-config`）下经 `src/sim/r1d_runner.py::run_r1d_episode`
执行「预测 → MPC/iLQR 重规划 → 安全滤波 → 仿真执行 → 物理接触判定」，产物为
`r1d_episode.json`（schema `r1d_sim_episode_v1`）+ `r1d_episode.npz`
（`X(N+1,14)`/`U(N,7)`/`ball_pos(N+1,3)`/`ball_vel(N+1,3)`/`t(N+1)`）。

- 模型：单侧主动臂 + 对侧无关节静态渲染臂（`nq/nv/nu=7`）；左右臂各自维护自己的
  profile/runtime/task（`r1d_left.yaml` 与 `r1d_right.yaml` 两套，分别 provisional），
  两侧事实不得互相代填。V12 共享管线（§4）为右臂主动、左臂渲染；stage3 兼容入口的
  击球兼容验收只覆盖右臂固定案例（见下）。左侧基础资产（模型/描述/渲染/坐标与关节
  映射/硬件边界/通用安全实现）继续保留，但不承诺左侧击球结果。
- 配置分层：`configs/robots/r1d_{left,right}.yaml`、
  `configs/robots/r1d_sim_runtime_{left,right}.yaml`（全部 provisional）、
  `configs/r1d_sim_{left,right}.yaml`、`configs/scenarios/r1d_stage3_reachable.yaml`
  （右臂三路径、seed 42、`expected_hit_type: active`）。原左臂 scenario
  `configs/scenarios/r1d_stage3_left_reachable.yaml` 已于 2026-12-02 随左臂击球兼容
  验收退出而删除。
- 历史证据：2026-11-16 阶段 3 初版以左侧固定案例通过（该报告记录的左臂是
  contact step 90 命中、右侧为短回合；本节的 step 89 记录出自 2026-11-18 对基点
  AGENTS.md 的转述，**两处出处不互换**），见
  [2026-11-16 unitree stage3 报告](experiments/reports/2026-11-16-unitree-stage3.md)
  （含规划耗时）。该历史记录保留，但不再代表当前验收范围。
- 规划耗时属离线仿真量级（首 plan 秒级、整回合约 8–10 s），**不得称实时**，也不得当作
  真机能力证据；R1D 真机未验收（见 §9 第 7 条）。

#### 5.1.1 右臂固定案例（2026-12-02 起仅右臂承担击球兼容验收）

**2026-12-02 范围决策**：用户明确要求退出左臂击球兼容验收，删除左臂固定案例
测试与场景，以缩小维护面和技术债。左臂基础模型/配置/渲染/映射/硬件/通用安全
实现保留，但不再承诺左臂击球结果兼容；恢复基点为 `72cdbda`（删除前的完整
左臂案例可从该基点查看）。该决策是退出支持范围，不是修复已知左臂行为。

2026-11-24 该右臂案例曾因远段 JT 抢跑触发 TCP 速度安全停止（`safety_filter_stop` /
`miss`），active 验收临时迁至 V12 两模式。2026-11-25 B2 合并预检按 lead 诊断重新标定：
S5 对齐右臂 runtime 准备姿态与 task mpc 参数到 V12 T7 已验证值（不改任何硬安全限、
不关安全滤波、不动 V12 冻结值），使该案例恢复 **active 物理命中硬验收**：

以下表格及三次确定性记录属于 **2026-11-25 历史标定**，不是当前代码复测结果。当前右臂原冻结断言仍为期望 209、实际 210；详见[目标行为修复报告](experiments/reports/2026-12-01-objective-behavior-repair.md)。本次取消左臂验收不改变右侧断言。

| 案例 | scenario | seed | hit step | hit time [s] | 拍面速度 [m/s] | total=safe steps | TCP 峰值 [m/s] | failure_reason |
|---|---|---|---|---|---|---|---|---|
| 右臂 | `configs/scenarios/r1d_stage3_reachable.yaml` | 42 | 209 | 1.045 | 1.1019603124783244 | 222 | 1.7861668（≤ 1.8） | null |

该案例 `mpc_done=true`、禁止机身接触 0 帧、同配置同 seed 连跑 3 次逐位一致
（NPZ sha256 `a882465ac1b4f0c15a7b8f5d9c72a9ee239c89cd7fe07ae89eec79122a5b0050`）。复现：

```bash
python -m pytest tests/test_r1d_closed_loop.py -q
# 右臂固定案例契约/硬验收/确定性 node（本机真实 run_r1d_episode，无 mock）
```

口径与限制：上表是 **Linux x86_64 + Python FD 本机仿真**记录，Windows/default
平台值未复验（pending-native），不得外推，也不得当作真机能力证据；`configs/**`
中的准备姿态/权重/阈值全部为 provisional 仿真值，不得转述为真机权威数值。旧右臂
step 89 / 拍面 0.574 m/s（2026-11-18 转述、未核实）与旧右臂最小关节裕度 1.21°
**不代表当前复测结果、不构成保证**；2026-11-25 标定实测最小裕度仅是该条轨迹的事实（右
`right_wrist_pitch_joint` 2.9345° @ step 222）。左臂历史标定记录保留在
`reports/S6-left-calibration.md`（本地过程资料，不入库），不再属于当前验收。

## 6. 配置分层

| 层 | 文件 | 职责 |
|---|---|---|
| 机器人描述 | `configs/robots/rm65.yaml`、`configs/robots/r1d_right.yaml` | robot_id / model_path / 主动关节名；无任务数值 |
| 运行参数 | `configs/robots/rm65.yaml` 对应 runtime、`r1d_v12_runtime_right.yaml` | init_q、PD、限位、底座/升降/躯干、球拍安装；R1D 值多为 provisional；`joint_dynamics` 为估计阻尼/armature 单一来源 |
| V12 任务 | `configs/default.yaml` → `v5_active_hit.yaml` → `mpc.yaml` → CLI | 所有机器人的共同解析基线 |
| R1D 覆盖 | `configs/r1d_v12.yaml` | 只放确有差异字段（`target.*`、`physics` 球物理、`metadata.target` 来源标记），不复制基线 |
| 球拍 | `configs/rackets/blade100_v9_reference.yaml`、`rm65_legacy.yaml` | 几何/质量/COM/惯量/安装/来源；TCP=拍面中心 |
| 场景冻结 | `configs/scenarios/r1d_v12_active.yaml` | 两模式覆盖、共同物理、seed、哈希、复现命令 |

优先级：`原 V12 解析 → R1D 稀疏覆盖 → 显式 CLI/--task-overrides`；
serve-box 自动推导值只作用于“未被显式指定”的字段。

### 6.1 球场白线 profile（V01）

R1D 模板磁盘字节固定以旧 RM65 白线生成；运行时由 `scene.court_profile`
选择渲染口径（只影响视觉 plane，不参与碰撞、不改物理与轨迹）：

| profile | 说明 |
|---|---|
| `legacy_v1`（默认） | 旧 RM65 的 10 条白线（0.10 m 线宽；整场十字中线/底线±6/发球线±3/边线），保持既有产物与对拍口径 |
| `itf_2026_v1` | ITF 2026 规则第 1 条标准 12 条线（双打 23.77×10.97、单打 8.23、发球线距网 6.40、中心标记 0.10；0.05 m 线宽，无横贯球网线） |

显式使用标准球场（不复制既有 runtime，仅叠加一个字段的变体文件）：

```bash
python scripts/rm65_mpc_v12.py \
  --robot-config configs/robots/r1d_right.yaml \
  --runtime-config configs/robots/r1d_v12_runtime_right_itf.yaml \
  --seed 42 --no-plot --serve-box --ball-speed 7 --output results/r1d_itf_demo
```

`configs/robots/r1d_v12_runtime_right_itf.yaml` 逐字段复制
`r1d_v12_runtime_right.yaml`，唯一差异是 `scene.court_profile: itf_2026_v1`
（`tests/test_court_scene_integration.py` 断言两者仅此字段不同，且同 seed
下两 profile 的 `X/U/ball_pos/ball_vel/hit` 逐位一致）。旧 runtime/YAML
缺该字段时按 `legacy_v1` 解释，磁盘模板不改写。为保持 T7 冻结产物的
`input_sha256["scene_snapshot"]` 不变，`legacy_v1`（既有默认）不向
`metrics.r1d_artifact.fixed_scene_params` 追加 court 字段；只有显式非 legacy
（如 `itf_2026_v1`）才记录 `court_profile/court_geometry_version/
court_line_count`，便于回放追溯视觉口径。

注意：ITF 产物的 `snapshot/files/...` 中 `model` 角色仍是磁盘上的 legacy 模板字节，
实际编译模型由 runtime 在内存中按 `court_profile` 重建白线。回放会依据
`runtime_path` 重建，因此球线布局一致；但若只审计快照里的 model 文件，会看到
legacy 布局——白线口径应以 `fixed_scene_params` 的 court 字段为准。

### 6.2 球拍（RacketProfile）与来源

`RacketProfile` 是球拍几何/质量/COM/惯量/安装/来源的唯一物理来源；TCP = 拍面几何中心，
视觉/碰撞/惯量同源。默认 R1D 使用 `configs/rackets/blade100_v9_reference.yaml`
（Wilson Blade 100 V9 参考：穿线质量 0.316 kg，惯量与安装为**估计值**，T7 装配标定后
`provenance` 由 `estimated` 改为 `measured`）；`rm65_legacy.yaml` 为旧球拍对照
（自 `src/robot/rm65_model.xml` 导出，`provenance=legacy_model`）。不改 XML/URDF；
替换球拍或标定安装需重跑 T7 验收与留出集。

### 6.3 物理身份、provisional 标记与评分版本（B5/S13）

B5/S13 起，R1D×V12 的物理参数各自只有**一个生效来源**，临时性/来源随产物
落盘，不再散落在代码常量或注释里：

- **关节阻尼/armature（runtime `joint_dynamics`）**：唯一来源是
  `configs/robots/r1d_v12_runtime_right.yaml` 的 `joint_dynamics` 节
  （`source: estimated`、`provisional: true`，
  `dof_damping=[2.0,2.0,1.0,0.5,0.3,0.2,0.1]`、
  `dof_armature=[0.2,0.2,0.1,0.05,0.03,0.02,0.01]`）。缺节时
  `resolve_joint_dynamics` 回退 `src/robot/constants.py` 标称估算值并告警；
  执行/规划/规划工厂统一经同一注入入口，数值逐项不变。该组仍为
  estimated/provisional，**不是真机权威值**。
- **球物理（task `physics`）**：唯一来源是 `configs/r1d_v12.yaml` 的
  `physics` 节（`source: estimated_model`、`provisional: true`；
  `ball_radius=0.033`、`bounce_restitution=0.75`、`bounce_friction=0.95`、
  `ball_mass=0.058`），写入 scene 并记录 sources；缺节回退 constants 标称值
  并告警。替换为实测值需显式更新该节并重跑固定案例/留出集。
- **目标区域来源（`metadata`）**：`configs/r1d_v12.yaml` 的
  `metadata.target.center` 记录 `source: configs/r1d_sim_right.yaml`、
  `kind: provisional`、`provisional: true` 与 note；`configs/r1d_sim_right.yaml`
  是 **R1D 阶段 3 仿真场景的目标配置**，因此这些 `target.*` 是**仿真临时值，
  不是硬件权威数值**，T4 真机确认前不得转述为真机期望/验收值。解析结果携带
  `target_metadata`，产物在 v2 payload **顶层条件写** `target_metadata`
  （每个目标路径为 `{value, source, kind, provisional}` 短键；运行时
  `metadata`/`metrics` 内亦保留同名节，见
  [src/sim/artifacts/README.md](../src/sim/artifacts/README.md)）；历史产物缺
  该字段按 `kind: unknown` 读取、**不回填、不造值**。未知来源标 `kind: unknown`。
- **有效物理身份 `r1d_effective_physics_v1`**：
  `src/sim/episode/physics.py::effective_physics_identity` 以**构建后**的
  执行/规划 `MjModel` 实际数组（dof_damping/armature/frictionloss、执行器
  数组、`opt`、球 geom/质量/摩擦、拍体质量惯量）与 physics override
  条件/scale 派生 canonical JSON 摘要；规划/执行不 parity 时先抛
  `ValueError`。可用时产物写 `physics_identity` 并把 hash 写入
  `input_sha256["effective_physics"]`；RM65/fake 不写。旧产物缺该节按
  unknown 读取、**不回填**。
- **评分合同版本**：R1D 评价默认
  `evaluation_contract_version="r1d_protocol_scoring_v3"`（B5/S12），写入
  产物顶层；历史 v2 重评分必须显式 `r1d_execution_safety_v2`，legacy 旧
  19 键输出不变。产物不伪造缺失版本。
- **哈希影响与 campaign**：修改上述 YAML（`physics`/`metadata`/
  `joint_dynamics` 或任何被哈希的配置）会改变相关 `input_sha256` 角色
  （`task`/`runtime`/`effective_physics` 等），因此固定案例冻结哈希需按
  A-020 归因。既有旧 campaign/旧产物不自动升级、不重写冻结哈希；需要新
  结论时应新建 revision/campaign 重新物化。旧产物仍按只读历史证据引用。

## 7. 产物与回放

每个回合输出（`--output DIR`）：

```
DIR/
  v12_episode.json        # schema v12_episode_v2（新）
  v12_episode.npz         # X(N+1,nq), U(N,nu), ball_pos/ball_vel/t, racket_pos
  snapshot/files/...      # robot/runtime/task/racket YAML + 模型 XML 快照
  r1d_episode.json/.npz   # 旧 R1D schema v1 兼容投影（仅 R1D）
```

v2 JSON 关键字段（以 `serialization.build_episode_payload` 实际输出为准）：
`schema/simulation_only/robot_id/mode/racket_id/joint_names/dt/seed/config/input_sha256/
scene_snapshot/assets/target/workspace_radius/ball_initial/backend/phase_timings/
wall_time_s/failure_reason/episode/hit/units/control/proximity/note`
（依赖闭包写入后追加 `dependencies`；无 `config_sha256`，配置整体在 `config` 字典中）。
R1D 回合还按可用性条件追加 `target_metadata` / `physics_identity` /
`evaluation_contract_version`，`input_sha256` 可含 `effective_physics` 角色（见
§6.3 与 [src/sim/artifacts/README.md](../src/sim/artifacts/README.md)）。
字段与回放校验规则见 [src/sim/artifacts/README.md](../src/sim/artifacts/README.md)。
`hit.contact_events[]` 为真实物理接触事件：

```
step, time_s, ball_geom_name, other_geom_name,
surface_kind(face/frame/handle/other), distance_m,
face_speed_m_s, physical_contact, hit_type
```

只有 `distance_m<=0` 才记为 `physical_contact`；正距离 margin 只进
`proximity`，不产生 hit。失败/安全停止回合也会落盘 `failure_reason`。

**R1D 上 legacy 与 physical 命中字段同源（诊断冗余，不是两套判据）**：
`hit_type`（legacy）与 `physical_hit_type` 在 R1D 上都来自同一 `SimComponent`
接触判定——同一 `_collect_contact_events` 的 `distance_m<=0` 谓词、同一
`racket_face` geom 对、同一 `face_speed_m_s>0.3` 阈值，因此
`legacy_vs_physical_divergence` 在 R1D 结构上不可达（恒为无差异）。保留双字段
是为了 RM65 兼容（RM65 的 legacy 为接触名子串匹配、physical 为 geom 对判定，
两者口径不同）与诊断冗余；**不要为制造差异而修改判据**。产物命中主字段取
legacy `hit_type`，`physical_*` 字段用于交叉核对。

回放：

```bash
python scripts/replay_trajectory.py --help
# 或使用 T6 的 episode_artifacts 回放 API：
#   load_episode_artifacts / build_replay_bundle / replay_episode_artifacts
```

回放优先用 `snapshot/` 快照；若模型文件被替换且 sha 与 `input_sha256.model`
不符，会抛 `ValueError` 拒绝回放。调试慢放必须显式传速度参数；默认按正常
速度、按关节名映射状态（不假设前六个槽）。

回放还会消费产物中保存的 `runtime_overrides`（`max_tcp`、
`terminal_exempt_steps`、`dq_max`、limits 文件快照等），不会重新落回
默认限值。R1D 新产物必须携带装配依赖清单（`dependency_manifest_source=
result`）；缺清单会拒绝写入，旧产物按 legacy 分支逐项校验 SHA 后回放。

多机器人关节查看器：

```bash
python scripts/tools/rm65_joint_viewer.py                     # 默认 RM65，12 滑条
python scripts/tools/rm65_joint_viewer.py \
  --robot-config configs/robots/r1d_right.yaml --racket-config configs/rackets/blade100_v9_reference.yaml
# R1D 7 滑条，初值来自 runtime，限位来自模型
```

## 8. 论文实验 smoke 链路

实现位置：

- 运行器：`scripts/exp/run_r1d_paper_smoke.py`（manifest 驱动）；
- manifest：`configs/experiments/r1d_paper_smoke.yaml`
  （19 组正文 + 3 个额外依赖；每比较 cell ≥2 共同 seed 100/101；
  torque 全遍历、position 代表链）；
- 批量：`scripts/exp/batch_runner.py`（身份列/resume/timeout/data-root）；
- 统计：`scripts/extract/extract_r1d_smoke_stats.py`（physical/legacy 双口径）
  与 `scripts/extract/paired_stats.py` 等；
- 绘图：`scripts/plot/paper_figs.py --data-root/--out/--fig table3`、
  `scripts/tools/render_swing_hero.py`；
- per-case smoke 图：`scripts/plot/plot_r1d_smoke_stats.py`。

最小可复现命令：

```bash
# 1) 运行 2 seed × 1 case（调试规模；正式 smoke 不加 --limit）
python scripts/exp/run_r1d_paper_smoke.py \
  --data-root experiment_data/r1d_v12_parity/paper_smoke/batch \
  --output experiment_data/r1d_v12_parity/paper_smoke \
  --limit 2 --seeds 100 101

# 2) 单 case 统计
python scripts/extract/extract_r1d_smoke_stats.py \
  --experiment exp15_speed_v2 --case speed7 \
  --data-root experiment_data/r1d_v12_parity/paper_smoke/batch \
  --output results/r1d_v12_parity/t9/smoke_case_stats

# 3) 单 case 图
python scripts/plot/plot_r1d_smoke_stats.py \
  --stats-root results/r1d_v12_parity/t9/smoke_case_stats \
  --experiment exp15_speed_v2 --case speed7 \
  --output results/r1d_v12_parity/t9/smoke_case_figures

# 4) 统计 JSON → 论文图/表（小样本预览，不是论文结论）
python scripts/extract/paired_stats.py \
  --data-root experiment_data/r1d_v12_parity/paper_smoke/batch \
  --output results/r1d_v12_parity/paper_smoke/stats
python scripts/plot/paper_figs.py \
  --data-root experiment_data/r1d_v12_parity/paper_smoke \
  --stats results/r1d_v12_parity/paper_smoke/stats/06-stats-active.json \
  --out results/r1d_v12_parity/paper_smoke/figures \
  --fig 5 6 table3
```

实测（2026-11-19）：`--limit 2 --seeds 100 101` 只跑 exp15_speed_v2/speed7
两个 torque seed，均为 miss（`safety_filter_stop`）；因此 Fig.5/6 因数据不足
**如实跳过**，table3 五格全部 `--`（不可估计）。这证明链路可运行，不构成
论文统计结论；不得把不可估计格补成 0，也不得用 RM65 旧数据顶替。

全量重跑（论文矩阵 19 组）请使用不带 `--limit` 的同一命令；本任务只交付
smoke 规模，未跑完整批量。

## 9. 留出集与限制（必须如实报告）

20 回合留出集（seeds 0–9 × 两模式；冻结后未再调参）：

- `torque`：10/10 `physical_hit_type=active`（face 1.728–1.805 m/s），但
  接触后 7–11 步出现 `safety_filter_stop`（腕 pitch 越限）；
- `position`：3/10 active（seed 0/8/9），其余在接触前安全停止；
- 全部 20 行为 `status=ok`，0 error/timeout，无删行/重试覆盖；
- 数据：`experiment_data/r1d_v12_parity/validation/{results.csv,results.jsonl,runs/,logs/,manifest.json}`。
- 带日期证据：逐 seed 结果、判据与 T7 验收数字见
  [2026-11-18 R1D×V12 parity 报告](experiments/reports/2026-11-18-r1d-v12-parity.md) §6；
  报告中的数据以该日期状态为准，后续参数变更需重跑。

限制：

1. **不是实时**：R1D 固定案例单回合 wall 在 2026-11-19 Windows 记录为约 59–95 s、
   首 plan 36–61 s（Python FD，历史记录）；2026-11-23 Linux x86_64 基线实测
   （`00-baseline`，K-001 修复前）torque 首 plan ≈10.9 s / 整回合 ≈35.2 s，position
   首 plan ≈19.5 s / 整回合 ≈20.6 s。均为离线量级，论文计时章节不得引用本机 R1D
   数值作为实时性能；两平台耗时不可互相外推。
2. **R1D 关节阻尼/armature 为估计值**：R1D 官方 URDF 未声明，B5/S13 起唯一
   来源是 runtime `joint_dynamics`（`dof_damping=(2,2,1,0.5,0.3,0.2,0.1)`、
   `dof_armature=(0.2,0.2,0.1,0.05,0.03,0.02,0.01)`，`source=estimated`、
   `provisional=true`；缺节回退 constants 并告警），执行/规划统一注入，不改
   XML/URDF。替换为官方/实测值需更新该节并重跑 T7 验收与留出集。该组数值现已
   进入有效物理身份（产物 `physics_identity` 与
   `input_sha256["effective_physics"]`）；旧产物无该节按 unknown 读取，仍按
   历史只读证据引用（详见 T7 报告 §3.2 与 §6.3）。
3. **左臂只渲染（仅 V12 共享管线）**：本指南 §4 的 V12 固定案例与论文口径中，左臂固定姿态、
   不参与控制，左侧不承担 V12 验收。stage3 兼容入口（§5.1.1）的击球兼容验收只覆盖右臂固定案例；
   左臂固定案例与 scenario 已于 2026-12-02 随左臂击球兼容验收退出而删除（恢复基点 `72cdbda`），
   左侧基础资产保留但不承诺击球结果，不得把两条路径或左右结论混用。
4. **R1D X 墙未启用**（`enabled=false`），中线保护由 T2 的命名保护接触对承担；
   不要把 RM65 的 `world_x/-0.1` 直接套到 R1D。
5. **旧测试遗留失败**：全量 `pytest tests/` 中 12 failed + 3 errors 为 T0 基线
   既有（RM65 时代/阶段 3 旧测试与新 R1D 配置的预期不一致），逐 ID 见
   `results/r1d_v12_parity/t9/full_final.log` 与 T7 报告 §7；本次迁移未新增失败。
   R1D 验收以 `tests/test_r1d_v12_acceptance.py` 为准。
6. 论文 `paper/` 与旧 `experiment_data/exp*` 未被修改；本任务全部输出在
   `experiment_data/r1d_v12_parity/` 与 `results/r1d_v12_parity/`。
7. 本次不安装 `unitree_sdk2`、不连真机、不验证真机驱动/2 ms 控制周期。

## 10. 证据索引

| 内容 | 路径 |
|---|---|
| 论文矩阵/验收矩阵（设计） | `docs/experiments/design/r1d_v12_parity_matrix.md` |
| T7 报告（验收数字、留出集、复现命令） | `docs/experiments/reports/2026-11-18-r1d-v12-parity.md` |
| 阶段 3 历史报告（旧 r1d_runner 口径） | `docs/experiments/reports/2026-11-16-unitree-stage3.md` |
| T0 基线 | `results/r1d_v12_parity/baseline/`（`platforms/<platform_tag>/` + `manifest.json`）、`experiment_data/r1d_v12_parity/baseline/manifest.json` |
| T7 留出集 | `experiment_data/r1d_v12_parity/validation/` |
| T8 smoke | `experiment_data/r1d_v12_parity/paper_smoke/`、`results/r1d_v12_parity/paper_smoke/` |
| T9 预检 | `results/r1d_v12_parity/t9/pretest_full.log` |
| 施工 ledger | 未跟踪：`.superpowers/` 不纳入版本控制，不作为可引用证据 |

> 表中 `results/`、`experiment_data/` 路径是 git-ignored 运行产物；可版本控制的证据以
> `docs/experiments/reports/` 下**带日期报告**为准，历史数字引用必须带日期。
> 原 `docs/superpowers/specs|plans/2026-11-18-r1d-v12-parity-*` 计划文件未随仓库保留，
> 验收与复现口径以 T7 报告和验收矩阵为准。
