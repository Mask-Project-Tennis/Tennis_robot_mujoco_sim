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
| `analyzer.py` | `MetricsAnalyzer`：通用跟踪误差 + SINE 频响（最小二乘）/STEP 阶跃响应指标 + 逐指标状态语义（v2） |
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

## 指标分析（v2 时间域语义与限制）

`MetricsAnalyzer(config: AnalysisConfig | None = None)` 的 `analyze(result: TrackingResult) -> Metrics`
是纯计算、无副作用的只读分析入口（无参构造会惰性读取 `configs/joint_tracking_analysis.yaml`，
显式传入 `AnalysisConfig` 时不读文件）。v2 结果字段：

- `analysis_version="joint_tracking_v2"`；`analysis_method` 为 `sine_lstsq_offset`（SINE）、
  `step_observed_response`（STEP）或 `time_error_only`（其余波形/REAL）；
  `analysis_timebase` 为 `simulation_time`（SIM）/`synthetic_time`（FAKE）/`sample_paired_only`（REAL）。
- 六个可选指标 `amplitude_ratio`、`phase_lag_deg`、`rise_time_s`、`settling_time_s`、
  `overshoot_pct`、`steady_state_error_rad` 由 `metric_status` + `metric_reasons` 逐项说明：
  - `valid`：值有限且 `metric_reasons[name] == ""`；
  - `unavailable`：本次数据无法可靠估计，值为 `None`，原因见枚举（如 `insufficient_samples`、
    `poor_sine_fit`、`not_settled`）；
  - `not_applicable`：该波形本就不支持该指标（值 `None`，原因通常为空串；CHIRP/三角/方波的频响
    指标例外，原因分别为 `chirp_frequency_response_unsupported` / `waveform_not_supported`）。
  - `unavailable`/`not_applicable` 的指标值一律为 `None`；数值 0.0 只表示"确实测到 0"，不表示缺失。
- `rmse_rad` / `max_error_rad` / `mean_error_rad` 始终由 `q_desired - q_actual` 重算（不读取
  `TrackingResult.tracking_error` 缓存），覆盖全部 `N` 个样本配对；旧 `Metrics` 字段名、顺序与
  默认值保持不变，旧调用方无需修改。

通用输入验证（任一项失败抛 `ValueError`，消息含 `result.*` 字段名）：`time` 非空一维、有限、
严格递增；`q_desired` / `q_actual` / `qdot_actual` 为同形状 `(N, 6)` 且有限；`dt` 有限且 `> 0`；
`joint_idx ∈ 0..5`；其中只有 SINE 专用频响路径额外要求 `frequency_hz` 有限且 `> 0`（CHIRP 的
`frequency_hz` 本轮仅作元数据/记录、不估计频响，状态保持 `not_applicable`，不进入该验证分支）。
`N == 1` 允许计算通用误差，专用指标走各自的样本不足分支。

### SINE：带常数项目标频率最小二乘拟合

- 稳态窗口：`t - time[0] >= sine_discard_cycles / frequency_hz`（默认丢弃前 1 个周期），使用实际
  采样时刻，不补点、不整周期化。
- 门槛顺序：窗口样本数 `>= sine_min_samples`（默认 32）→
  `span >= (sine_min_cycles - time_atol_s * f) / f`（默认至少 3 个周期；`time_atol_s` 是秒容限，
  先乘 `f` 换算成周期再与周期数比较）→
  `max(Δt) <= 1 / (f * sine_min_samples_per_cycle) + time_atol_s`（默认每周期 10 点；允许的最大
  相邻采样间隔按秒计，再加 `time_atol_s` 秒端点容限，不做无量纲相对化）。依次对应
  `insufficient_samples` / `insufficient_cycles` / `undersampled`。
- 对输入、实际信号分别做 `[1, sin(2πft), cos(2πft)]` 最小二乘（`rcond=None`）；设计矩阵秩不足或
  条件数超 `fit_condition_max` → `degenerate_fit`。幅值 `A = hypot(c_sin, c_cos)`，相位
  `φ = atan2(c_cos, c_sin)`。
- 有效窗口内输入为常量（`max-min <= signal_atol_rad`）→ `constant_input`；输入拟合残差 RMS
  （`sqrt(mean(residual²))`）`> fit_residual_rtol * 拟合幅值 + signal_atol_rad`（默认 0.1）→
  `poor_sine_fit`。即目标频率单频拟合必须解释输入的主要幅值：残差 RMS 不超过拟合幅值的 10%
  加绝对容差；这是用于拒绝多频/失真信号的工程判据，不是统计显著性检验。
- 输入门槛通过后**先**判输出是否严格常量（窗口内 `max-min <= signal_atol_rad`）：是则
  `amplitude_ratio = 0.0`（valid）、`phase_lag_deg` = unavailable / `constant_output_phase_undefined`；
  该分支先于输出残差门槛，避免真实零增益被输出拟合的舍入误差挡住。不能用"目标频率投影为零"
  误判常量。
- 非恒定输出（`max-min > signal_atol_rad`）仍须通过输出拟合残差门槛（同上式，用输出拟合幅值），
  否则 `poor_sine_fit`；通过后若**输出拟合幅值** `A_actual <= signal_atol_rad`，按 plan SINE 第 5 条
  仍按零输出处理：`amplitude_ratio = 0.0`（valid）、`phase_lag_deg` = unavailable /
  `constant_output_phase_undefined`。该判据使用 lstsq 拟合幅值，不是 target 频率投影或单点值；
  残差失败优先于零输出，避免多频/失真信号被吞成零增益。
- 只有上述分支都未命中时才计算增益与相位。
- `amplitude_ratio = A_actual / A_desired`；`phase_lag_deg = wrap(φ_desired - φ_actual)`，折回
  `[-180, 180)`（180 规范为 -180），**正值表示实际滞后于期望**；不做群延迟展开。
- `analysis_window_s = (窗口首样本时间 - time[0], 窗口末样本时间 - time[0])`；窗口不足等前置失败时为
  `None`。

### STEP：从期望指令识别阶跃的时域响应

- 从 `q_desired` 的目标关节列识别跳变：相邻差绝对值 `> signal_atol_rad` 的位置恰好 1 个，且跳变
  前后平台相对各自首值波动 `<= signal_atol_rad`、`|step_size| > signal_atol_rad` 才视为单次有效阶跃；
  无可识别跳变时：整段相对平台首值波动 `<= signal_atol_rad` → 四项 unavailable / `no_step`；
  缓坡（每步低于容限但累计漂移超限）或多跳变/平台不平台 → `non_single_step_command`。
- `t0` = 跳变后首个指令样本时刻，只用 `t >= t0` 的样本；`z = (actual - initial) / (target - initial)`
  （支持负阶跃）。
- `rise_time_s`：首个 `z >= 0.1` 与首个 `z >= 0.9` 的**采样时刻差**（不插值）；任一阈值未达到 →
  unavailable / `threshold_not_reached`。理想瞬时跟踪为 0，阶跃前异常值不参与。
- `overshoot_pct = max(0, max(z) - 1) * 100`（已观察峰值，阶跃有效即为 valid）。
- `settling_time_s`：`|actual - target| <= step_settling_band_fraction * |step_size|`（默认 2%）判定
  入带；取记录末尾**连续入带后缀**，末样本不在带内 → unavailable / `not_settled`；后缀跨度
  `< step_confirmation_s`（默认 0.2 s）或样本数 `< step_confirmation_samples`（默认 5）→
  unavailable / `insufficient_confirmation`；否则 `settling_time_s = 后缀首样本时间 - t0`（全部后段
  都在带内时为 0.0）。
- `steady_state_error_rad`：仅当 settling 有效时给出，取记录末尾 0.2 s 闭区间内
  `mean(actual - target)`，**符号为 actual - target，与 `mean_error_rad`（desired - actual）相反**；
  settling 无效时该值 `None` 并沿用 settling 的不可用原因。默认 `offset_rad` 起点、前 10% 时间保持
  起点、其余保持目标（见上），故 `t0` 通常接近实验开始后 10% 时刻。

### 波形适用性与 REAL 限制

- `CHIRP`：`amplitude_ratio` / `phase_lag_deg` = not_applicable /
  `chirp_frequency_response_unsupported`；STEP 四项 not_applicable。CHIRP 的频率响应不在本轮范围内，
  扫频曲线请用逐频率 SINE 点。
- `TRIANGLE` / `SQUARE`：`amplitude_ratio` / `phase_lag_deg` = not_applicable /
  `waveform_not_supported`；STEP 四项 not_applicable。两者只给出通用误差。
- `REAL` 后端：命名时间基为 `sample_paired_only`，只计算配对通用误差；对"该波形本来支持"的响应
  指标（SINE 的幅值比/相位、STEP 的四项）标为 unavailable / `physical_timebase_unverified`，
  本来不适用的仍为 not_applicable；不读取 `wall_time`、不做时间换算、不推断物理带宽。
- 默认配置下 3 s、0.2 Hz 的 SINE 丢弃首周期后窗口为空，幅值比/相位为 unavailable /
  `insufficient_samples`；扫频低频点需要足够时长（至少 `(discard_cycles + min_cycles) / f` 秒）才能估计。
- 旧数据不重算：v2 语义只对新的 `analyze` 调用生效；已有的 NPZ/CSV 指标保持原样，不回溯改写。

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
- `tests/test_joint_tracking_metrics.py`：`AnalysisConfig` 契约、`Metrics` 新字段与 v2 分析语义
  （状态矩阵、SINE/STEP 数值 oracle、REAL 限制、旧调用兼容）。
- `tests/test_joint_tracking_metric_consumers.py`：指标消费者契约（扫频聚合缺失→`np.nan`、
  `metric_status`/`metric_reasons` 传递、绘图与 CSV 不把缺失写成 0）。
