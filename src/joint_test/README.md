# src/joint_test — 单关节跟踪实验模块

在 RM65 六关节模型上生成单关节波形轨迹，经 SIM/FAKE/REAL 后端执行并记录跟踪性能；
提供配置解析、整组静态安全预检、运行时状态检查、指标分析、扫频与绘图。

生成与预检共用同一份规范化后的 `WaveformConfig`：整组（扫频全部点）非法输入在首次
homing/step/发送关节命令之前即被拒绝，而不是等到执行中途才发现。

## 组件与职责

| 文件 | 职责 |
|------|------|
| `types.py` | 数据模型：`WaveformType`、`BackendType`、`WaveformConfig`、`TrackingResult`、`Metrics`、`SweepResult`、`TestConfig` |
| `waveform.py` | `WaveformGenerator`：按 `WaveformConfig` 生成 `(N, 6)` 关节轨迹；构造函数内先做配置解析 |
| `parameters.py` | `resolve_waveform_config` / `build_sweep_plan`：配置规范化与整组扫频计划构建（生成与预检共用） |
| `safety.py` | `JointSafetyGuard`：构造输入校验、`check_preconditions(config, *, dt=DT)` 静态预检、`check_runtime_state` 运行时检查、`clip_command` 指令裁剪 |
| `experiment.py` | `TrackingExperiment`：`run_single` / `run_sweep` 编排（后端一致性、解析、guard 预检、记录、分析、绘图、FAKE 对比） |
| `recorder.py` | `TrackingRecorder`：逐时间步记录期望/实际关节位置与速度 |
| `analyzer.py` | `MetricsAnalyzer`：跟踪误差、幅值比、相位滞后、RMSE 等指标 |
| `plotter.py` | `ResultPlotter`：单次曲线与扫频 Bode 图输出 |
| `robot_adapter.py` | `RobotAdapter`：统一 SIM/FAKE/REAL 的 reset/step/状态读取，并调用 guard 的 `clip_command` |

## 五类波形与参数合法性

- `SINE` / `TRIANGLE` / `SQUARE`：周期波形；`frequency_hz > 0`，轨迹围绕 `offset_rad ± amplitude_rad`。
- `CHIRP`：`frequency_hz` 为起始频率 `f0 > 0`；`end_frequency_hz` 未填时按 `10 * f0` 规范化；
  显式填写时必须有限且 `> 0`。
- `STEP`：`offset_rad` 为起点，`step_target_rad` 为目标（未填时按 `offset_rad + amplitude_rad`
  规范化）；前 10% 时间（至少 1 步）保持起点，其余时间保持目标。`frequency_hz` 仅作为列表/记录
  标签，必须有限但不参与运动，也不承诺频响。
- 所有波形通用：`joint_idx` 为整数且非 bool、范围 `0..5`；`amplitude_rad` 有限且 `>= 0`；
  `offset_rad` 有限；`duration_s`、`dt` 有限且 `> 0`；样本数 `int(duration_s / dt) >= 2`。
- 与波形不相关的显式可选参数（例如非 CHIRP 填 `end_frequency_hz`、非 STEP 填 `step_target_rad`）
  会被明确拒绝，不会静默忽略。
- 非法配置统一抛出 `ValueError`（消息含字段名与实际值）；CLI 将其转为非零退出码。

## 解析与预检（J1 Joint Tracking Preflight）

- `resolve_waveform_config(config, dt) -> WaveformConfig`：纯函数、幂等，不修改入参，返回规范化后的
  frozen 副本；只补全 CHIRP 缺省终频与 STEP 缺省目标，其余字段保持不变。
- `build_sweep_plan(*, joint_idx, frequencies_hz, amplitude_rad, waveform, duration_s, offset_rad, dt,
  end_frequency_hz=None, step_target_rad=None) -> tuple[WaveformConfig, ...]`：一次解析整组配置，
  保留频率顺序与重复项；任一点非法则整体报错。
- `JointSafetyGuard.check_preconditions(config, *, dt=DT)`：先解析再检查，使用调用方实际 `dt`；
  非法配置返回非空原因列表，不会触发 `IndexError` 或除零。检查内容：
  - 幅值上限（含 `STEP` 的 `abs(step_target - offset)` 幅值）；
  - 目标关节是否越过关节上下限（`STEP` 按 `offset` 与 `target` 的真实范围）；
  - 运行速度上限（`STEP` 用 `abs(step_target - offset) / dt`；零跳变与等值边界允许）；
  - 周期波形频率上限（`CHIRP` 取 `max(f0, f1)`，其中 `f1` 为解析后的终频）。
- `TrackingExperiment.run_single`：在任何 `adapter.step` 之前完成 experiment/配置/adapter
  后端一致性检查 → 配置解析 → REAL 必须有 guard → guard 预检；记录与输出使用解析后的配置。
- `TrackingExperiment.run_sweep`：先 `build_sweep_plan` 并对全部点预检，随后才允许
  `pre_sweep_home` 与逐点 `run_single`；库层空频率列表返回空 `SweepResult` 且不调用回调。
- CLI（`scripts/tools/joint_tracking_test.py`）：在任何 `home_to_pose` 之前完成整组解析 + guard 预检；
  失败时非零退出且 `finally` 中按既有契约断开连接。real 后端必须显式 `--i-understand-real-risk`。

## 安全边界（重要限制）

- `check_preconditions` 是配置级静态预检，**不能替代**运行时 `clip_command`、速度/位置裁剪与
  真实阈值配置；J1 不保证覆盖一切物理风险。
- REAL 后端必须提供 `JointSafetyGuard`，否则 `run_single` / `run_sweep` 直接拒绝；
  三者后端（experiment、`TestConfig`、adapter）必须一致。
- 未修改既有停止策略、速度比例与真机阈值配置。
- real 路径**尚未真机验收**；相关测试全部 mock 连接/归位/断开/运动，不连接硬件、不发送 DDS。
- 本模块不作为 R1D 七关节诊断入口。

## 常用命令

```bash
PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python
MPLBACKEND=Agg MUJOCO_GL=egl $PY -m pytest -q \
    tests/test_joint_tracking.py \
    tests/test_joint_tracking_parameters.py \
    tests/test_joint_tracking_preflight.py \
    tests/test_joint_tracking_cli_preflight.py
```

仿真/假后端运行（不会接触硬件）：

```bash
$PY scripts/tools/joint_tracking_test.py --backend fake --waveform sine \
    --joint 2 --freq 1.0 --amplitude 0.1 --duration 1.0 --no-plot --no-metrics
$PY scripts/tools/joint_tracking_test.py --backend fake --waveform chirp \
    --sweep --sweep-freqs "0.5,1.0" --no-plot --no-metrics
```

## 测试入口

- `tests/test_joint_tracking.py`：既有基础行为（生成、guard、记录、指标、适配器、编排、CLI 子进程）。
- `tests/test_joint_tracking_parameters.py`：解析/扫频计划合同与表驱动非法输入。
- `tests/test_joint_tracking_preflight.py`：库层预检、执行顺序、后端一致性与跨 dt 安全性。
- `tests/test_joint_tracking_cli_preflight.py`：CLI real/fake 全 mock 预检（归位/发送/断开计数）。
