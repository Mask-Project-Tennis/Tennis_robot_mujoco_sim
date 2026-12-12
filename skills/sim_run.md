# Skill: 仿真运行（sim_run）

## 目的
在 MuJoCo 仿真中运行和验证网球击打场景。
调用时机：启动 iLQT 训练、评估轨迹、调试仿真问题时。

## 前提条件
- MuJoCo 已安装：`pip install -r requirements.txt`（Python 3.11+，conda 环境 `mujoco_tennis`）
- 主机器人模型存在：`src/robot/rm65_model.xml`（DOF/关节顺序唯一事实来源；`src/robot/model.xml` 是旧单臂模型，勿误用）
- 配置文件存在：`configs/default.yaml`
- 常用命令与全部参数以 [scripts/README.md §常用命令](../scripts/README.md#常用命令) 为准

## 工作流程

### 步骤 1：运行 iLQT 优化（独立训练入口）
```bash
python scripts/sim/train_ilqt.py --seed 0
```
（可选 `--viewer` 打开 MuJoCo 交互查看器，`--single-phase` 只跑单阶段优化；脚本无 `--config` 参数）

**执行流程：**
1. 加载 MuJoCo 模型和配置参数
2. 预测网球抛物线轨迹，计算期望击打点（位置 + 速度）
3. 用初始轨迹（零控制或直线插值）启动 iLQR
4. 迭代执行后向传递 + 前向传递（含线搜索）
5. 用 matplotlib 输出结果图表；`--viewer` 时附加可交互回放

**产物：** 该脚本以图表/查看器为主，不落固定格式轨迹文件。需要可复现产物与 JSON/NPZ 记录时，
使用 V12 入口（下方步骤 3）；产物格式见 [src/sim/artifacts/README.md](../src/sim/artifacts/README.md)。

### 步骤 2：MuJoCo 评估（RM-65 评估脚本）
```bash
python scripts/rm65_evaluate.py --bounce
```
`rm65_evaluate.py` 是 `rm65_mpc_ilqr_5_5.py` 的超集（反弹球模式、格式化评估报告、matplotlib 图表）。
完整参数、指标口径与 CPU 性能统计见 [docs/rm65_evaluate_usage.md](../docs/rm65_evaluate_usage.md)。

**关键指标：**
- 末端位置误差：`||p_ee_final - p_hit||`
- 末端速度误差：`||v_ee_final - v_hit||`
- 轨迹跟踪误差：`mean(||x_sim - x_plan||)`
- 关节限位违反次数

### 步骤 3：主仿真入口（V12，推荐用于闭环验证）
```bash
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7
```
位置模式加 `--position-mode`；真机限位加 `--limits-config configs/real_robot.yaml`（TCP 1.0 m/s）。
产物为 `v12_episode_v2` JSON/NPZ + 快照（见 [docs/r1d_v12_usage.md §7](../docs/r1d_v12_usage.md#7-产物与回放)），
回放分两条路由：
- **仿真产物回放（离线）**：`src.sim.artifacts` 的 `load_episode_artifacts` → `build_replay_bundle` →
  `replay_episode_artifacts`（校验快照/模型哈希，见 [src/sim/artifacts/README.md](../src/sim/artifacts/README.md)）；
- **真机轨迹重演（需现场授权；默认连接真机）**：`scripts/replay_trajectory.py` **默认连接真机**
  （未加 `--mock` 时构造 `RobotInterface` 并 connect，向真机下发关节命令），`--mock` 才使用 FakeRobot；
  **离线验证/流程演练必须加 `--mock`**（无真机）。真机执行需**现场授权**并满足对应机体既有前置：
  R1D 阶段 4 须 G3 实机只读通过、G4 全部确认项冻结（G3/G4 仅约束 Unitree R1D，不适用于 RM65）；
  本 CLI 当前真机后端为 RM65 `RobotInterface`，按 RM65 既有安全流程执行（三层速度防御、`--speed`
  默认 0.1 且 >1.0 拒绝、`--max-tcp-speed` 可额外收紧；见
  [src/real/README.md §安全红线](../src/real/README.md#安全红线先读) 与
  [src/real/README.md §重演管线与三层速度防御](../src/real/README.md#重演管线与三层速度防御)）。
  参数语义以脚本 argparse 为准；本段仅为前置提示，不新增授权。字段语义见
  [src/real/README.md §轨迹重演字段语义与真机重演](../src/real/README.md#轨迹重演字段语义与真机重演)。
  输入是 V12 `--dump-trajectory`（`scripts/rm65_mpc_v12.py` 的参数；经 `run_v12_episode(dump_trajectory=...)`
  → `TrajectoryRecorder.save`，见 `src/sim/episode/results.py` 的 `build_result`）写出的 ReplayTrajectory NPZ
  （含 `q_desired`/`q_actual`/`u`/`timestamps` 等，`TrajectoryRecorder.save`；实现位于
  `src/real/rm65/trajectory_recorder.py`），或受支持的旧 pickle 格式
  （`TrajectoryRecorder.load` 的 pickle 回退）；不能直接使用 `v12_episode.npz` 回放产物。
  R1D 走同一 V12 管线，dump 能力与限制以源码为准（不实际运行硬件）。

论文图表用 `scripts/plot/`（见 [scripts/plot/README.md](../scripts/plot/README.md)）。

## MuJoCo 环境封装设计

三套环境类，用途不同：

| 类 | 位置 | 说明 |
|---|---|---|
| `MujocoEnv` | `src/sim/env.py` | 旧六关节环境（UR5e 关节名；测试显式加载 `src/robot/model.xml`，模型名 `ur5e_tennis_robot`；`NQ=6/NX=12/NU=6`），与独立 `RM65Env` 区分，也不是 R1D 基类 |
| `RM65Env` | `src/sim/rm65_env.py` | 独立 RM65 双臂执行环境（含左臂/估计器配置） |
| `ProfileSimEnv` / `ProfilePlanningEnv` | `src/sim/profile_sim_env.py` / `src/ilqt/profile_planning_env.py` | R1D 执行/规划环境（`BoundRobotEnv` + `BallPredictor`） |

`MujocoEnv` 实际签名（以源码为准）：

```python
class MujocoEnv:
    def __init__(self, model_path: Path | str, dt: float | None = None) -> None: ...
    def reset(self, q0: np.ndarray | None = None) -> np.ndarray: ...      # (12,)
    def get_arm_state(self) -> np.ndarray: ...                            # (12,)，非 tuple
    def set_arm_state(self, x: np.ndarray) -> None: ...                   # 单参数
    def update_kinematics(self) -> None: ...
    def step(self, u: np.ndarray) -> np.ndarray: ...                      # (12,)
    def step_from_state(self, x: np.ndarray, u: np.ndarray) -> np.ndarray: ...  # (12,)
    def get_ee_pos(self) -> np.ndarray: ...                               # (3,)
    def get_ee_vel(self) -> np.ndarray: ...                               # (3,)
    def get_ee_jacp(self) -> np.ndarray: ...                              # (3,6)
    def set_ball_state(self, pos: np.ndarray, vel: np.ndarray) -> None: ...
    def get_ball_state(self) -> tuple[np.ndarray, np.ndarray]: ...        # (pos, vel)
    def set_hit_target(self, pos: np.ndarray) -> None: ...                # 单参数
    def step_full(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...  # (x_arm, ball_pos, ball_vel)
    def get_ball_pos(self) -> np.ndarray: ...
    def get_ball_vel(self) -> np.ndarray: ...
    def predict_ball_trajectory(self, ball_pos, ball_vel, n_steps) -> tuple[np.ndarray, np.ndarray]: ...
```

> 查看器/绘图辅助在 `src/sim/viewer.py`；没有 `get_state/get_ee_pose/get_jacobian/render` 等旧 API 名称。
> 各方法与子类语义见 [src/sim/README.md](../src/sim/README.md)、[src/sim/README.md §稳定入口](../src/sim/README.md#稳定入口)
> 与 [src/ilqt/README.md §PlanningEnv](../src/ilqt/README.md)。

## 跨平台注意事项

### Windows
- MuJoCo 查看器原生支持
- 使用 `mujoco.viewer.launch_passive()` 启动查看器
- 无需额外配置

### Ubuntu / Linux
- 同样使用 `mujoco.viewer.launch_passive()`
- 无头服务器（无显示器）需设置环境变量：
  ```bash
  export MUJOCO_GL=osmesa   # 或 egl
  ```
- **禁止使用** `glx` 或平台特定的渲染调用

### 通用
- 文件路径使用 `pathlib.Path`，不拼接字符串
- 不使用 `os.system()` 调用外部程序
- 不依赖平台特定的 shell 命令

## 常见问题与解决

| 问题                      | 原因                       | 解决方法                                |
|---------------------------|----------------------------|-----------------------------------------|
| iLQR 代价不下降           | 步长过大或正则化不足       | 减小 `alpha`，增大 `mu`（正则化参数）   |
| iLQR 代价发散             | 初始轨迹远离可行域         | 用更合理的初始轨迹，增大初始正则化      |
| 末端未到达击打点          | 代价权重不合理或时间不够   | 增大终端代价权重，增大时间步数 N        |
| MuJoCo 查看器打不开       | 无头环境未配置             | 设置 `MUJOCO_GL=osmesa`                 |
| 关节超限                  | 模型中未设关节限位         | 在 `src/robot/rm65_model.xml` 中添加 `<limit>` 标签 |
| NaN 出现在轨迹中          | 数值不稳定                 | 增大正则化，检查初始状态是否合理        |
| 球拍-球未接触             | 击打点计算偏差             | 检查球轨迹预测，确认坐标系一致性        |
| 命令 `scripts/eval_sim.py`/`scripts/plot_results.py` 不存在 | 旧文档残留命令名 | 用 `scripts/rm65_evaluate.py`（评估）与 `scripts/plot/`（图表） |
| 训练入口路径报错          | 旧路径 `scripts/train_ilqt.py` | 实际为 `scripts/sim/train_ilqt.py` |

## 验证检查清单

### iLQT 优化阶段
- [ ] 代价函数单调下降（允许小幅波动）
- [ ] 最终终端代价满足精度要求
- [ ] 无 NaN 或 Inf 出现
- [ ] 正则化参数收敛到合理值

### 仿真评估阶段
- [ ] MuJoCo 回放轨迹与优化轨迹偏差小
- [ ] 末端执行器在击打时刻到达击打点附近
- [ ] 所有关节在限位范围内
- [ ] 控制力矩在合理范围内（无过大尖峰）
- [ ] 球拍-球在期望时刻接触

### 可视化阶段
- [ ] 关节轨迹平滑无跳变
- [ ] 末端执行器轨迹到达击打点
- [ ] 代价收敛曲线正常
- [ ] 图表保存到 `results/` 或指定 `--output` 目录

> 轨迹形状按机器人而定：RM65 执行/规划状态为 `(N+1,12)`、控制 `(N,6)`；R1D 单侧为 7 维
> （见 [src/robot/README.md §模型维数与关节布局](../src/robot/README.md#模型维数与关节布局)）。
