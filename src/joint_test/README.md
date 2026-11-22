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
| `experiment.py` | `TrackingExperiment`：`run_single` / `run_sweep` 编排（后端一致性、解析、guard 预检、记录、分析、绘图、FAKE 对比、运行目录/清单记账） |
| `recorder.py` | `TrackingRecorder`：逐时间步记录期望/实际关节位置与速度；NPZ/CSV 使用排他创建，目标已存在时抛 `FileExistsError` |
| `analyzer.py` | `MetricsAnalyzer`：通用跟踪误差 + SINE 频响（最小二乘）/STEP 阶跃响应指标 + 逐指标状态语义（v2） |
| `metric_semantics.py` | 指标语义单一来源：`METRIC_NAMES`、状态/原因常量、`describe_metric` / `analysis_metadata` / `sweep_metric_array` / `sweep_timebase` / `sweep_analysis_versions`；只依赖 `types.py` 与 NumPy，plotter 以同对象重导出，不依赖 matplotlib/plotter/analyzer |
| `plotter.py` | `ResultPlotter`：单次曲线与扫频 Bode 图输出；`plot_single` / `plot_bode` 可通过可选 keyword-only `output_path` 指定保存路径；指标语义函数/常量从 `metric_semantics.py` 同对象重导出（兼容旧导入路径，不复制实现） |
| `run_artifacts/` | 运行产物深模块：metadata/计划规范化、代码来源、原子持久化、`RunContext` 状态机（点/扫频身份、产物登记、完成/失败收尾） |
| `artifacts.py` | 运行产物兼容 facade（`create_run`/`RunContext` 等同对象；实现已拆到 `run_artifacts/`） |
| `batch_config.py` | `load_batch_config`：批量实验 YAML 严格白名单加载与“默认 < 文件 < 显式 CLI”合并；波形解析委托 J1、分析参数校验委托 J2a |
| `robot_adapter.py` | `RobotAdapter`：统一 SIM/FAKE/REAL 的 reset/step/状态读取，并调用 guard 的 `clip_command` |

## 深子包与兼容 facade

运行产物与 `RunContext` 已拆为深子包，旧模块路径保留兼容 facade（同一对象，不复制实现）：

| 关注点 | 推荐入口 | 兼容路径 |
|---|---|---|
| 运行目录/产物/RunContext | `src.joint_test.run_artifacts` | `src.joint_test.artifacts` |

- 新代码优先 import `src.joint_test.run_artifacts`；改 `artifacts.py` 时必须转发到同一对象（10 个公开名 `is` 相同），禁止第二份 metadata/规范化/持久化实现。
- 依赖方向：`contracts/json_codec ← normalization/metadata/persistence/provenance ← context ← __init__`；`RunContext` 是唯一状态提交者（候选 manifest 先原子写成功、再提交内存状态；部分成功文件账本不丢）。
- 历史测试 monkeypatch `src.joint_test.artifacts` 的 `_write_json_atomic`（11 处）、`datetime`、`subprocess` 与 `RunContext.allocate_point`；本包在调用期从旧 facade 解析这些属性，patch 与拆分前同样生效。完整规则见 `run_artifacts/README.md`。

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
- `TrackingExperiment.run_sweep`：先 `build_sweep_plan` 并对全部点预检，随后才逐点
  `run_single`；`pre_sweep_home` 只在 REAL 后端且调用方提供回调时执行，顺序为“该点
  `allocate_point` 成功之后、开始运动之前”，SIM/FAKE 传入回调也不会被调用；库层空频率列表
  返回空 `SweepResult` 且不调用回调。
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

- 固定瞬态排除窗口（**不是稳态窗口**）：`t - time[0] >= sine_discard_cycles / frequency_hz`
  （默认丢弃前 1 个周期），使用实际采样时刻，不补点、不整周期化。该窗口只按固定周期数排除
  起始瞬态，不判定信号是否已进入稳态；窗内估计仍以最小二乘拟合为准。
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

## 运行产物与有效配置追溯（J2b）

每次顶层 `run_single` / `run_sweep`（未注入外部 `RunContext` 时）都会在 `plotter.output_dir`
（即“输出根”）下新建独立运行目录；注入共享 `RunContext` 时所有调用共用调用者创建的那一份运行，
由调用者负责 `finish`（批量入口即此模式）。运行目录排他创建，重复运行互不覆盖，也没有 overwrite 开关。

```
<output_root>/<run_id>/
├── manifest.json                 # 运行清单（schema joint_tracking_run_v1）
├── config.json                   # 首次运动前保存的有效配置与完整计划（之后不再改写）
├── points/000001/
│   ├── tracking.npz / tracking.csv / tracking.png
│   └── metrics.json              # J2a 指标（严格 JSON，None→null）
├── sweeps/000001/bode.png        # 扫频身份目录
└── figures/…                     # 批量入口的运行级汇总图
```

- `run_id` 自动为 UTC 时间戳 + `uuid4`（同秒并发也唯一）；也可显式传安全单级名字，冲突时拒绝。
  点/扫频编号按执行顺序递增（`points/000001`、`sweeps/000001`），与频率显示精度无关：接近频率、
  重复频点、同一关节重复扫频都各自拥有不同目录。
- `config.json`：运行模式、有效输出选项、J2a 分析配置与版本、完整执行点计划、`base_q`、批量配置
  来源与显式覆盖。单次/扫频在首次运动前写入完整计划；运行期间的状态更新只改 manifest，不改初始配置。
- `manifest.json`：`run_id`、`status`（running/completed/failed/aborted）、时间戳、`code_sha`、
  `code_dirty`、`code_source_error`、`points`、`artifacts`、`error`。每个点记录 `id`、`status`、
  `effective_config`、`backend`、`dt`、`speed_ratio`、`analysis_config`、`relative_files`、`error`。
  `code_sha`/`code_dirty` 来自实际任务工作树（包含未跟踪业务文件、忽略 `.workflow` 等已忽略项），
  读取失败时置 `null` 并给出原因，不会伪造 clean；不保存环境变量或凭据。
- `metrics.json`：J2a 全部指标与状态/原因/方法/时间轴；`None` 保存为 `null`，严格 JSON 禁止
  NaN/Infinity。NPZ 保留原数组键，CSV 保留原基础列。
- 清单更新使用同目录临时文件 + `os.replace` 原子替换；写盘失败会抛异常、CLI 非零，并尽力把状态
  写成 failed（若清单本身不可写，则保留最后状态并向 stderr 报告，不掩盖原始异常、不声称完成）。

### RunContext（库层直接使用）

```python
from dataclasses import asdict
from pathlib import Path

from src.joint_test import (
    AnalysisConfig,
    BackendType,
    MetricsAnalyzer,
    WaveformConfig,
)
# 新入口（旧路径 src.joint_test.artifacts 仍为同对象兼容 facade）
from src.joint_test.run_artifacts import build_point_plan_entry, create_run

analyzer = MetricsAnalyzer(AnalysisConfig.from_yaml())
config = WaveformConfig(...)  # 已由 J1 解析的规范化配置
entry = build_point_plan_entry(config, BackendType.SIM, dt, 1.0)
ctx = create_run(
    Path("results/joint_tracking"),
    {
        "mode": "single",
        "plan": [entry],
        "output_options": {
            "save_npz": True,
            "save_csv": False,
            "save_png": True,
            "print_metrics": True,
            "realtime_plot": False,
        },
        "base_q": [...],  # 长度 6
        "analysis_config": asdict(analyzer.config),
    },
)
point = ctx.allocate_point(config, BackendType.SIM, dt, 1.0)
# …执行并保存文件；files 必须显式列出已成功保存的文件（相对运行目录）
ctx.complete_point(point, metrics, {"npz": "points/000001/tracking.npz"})
ctx.finish(status="completed")
```

- 外部共享 context 创建时必须提供完整计划；`allocate_point` 逐项核对并消费计划，不能追加未声明配置，
  不匹配会在该点运动前拒绝。一个执行者内顺序分配，无跨线程共享管理器。
- `finish(completed)` 要求全部计划点终态且所有启用的汇总产物已成功登记，否则拒绝；
  `finish(failed/aborted)` 把当前 running 点标失败/中止、其余未执行计划点标 `not_run`，保留已完成点
  与原始错误。失败/中止绝不伪装成 completed。
- `TrackingExperiment(..., run_context=...)` 注入时只分配/完成点，不创建或结束运行；
  未注入时每次顶层 `run_single`/`run_sweep` 自动创建一份运行并 `finish`，`run_sweep` 内部各点共用
  同一 context。

### 保存开关与输出选项

- `run_sweep` keyword-only 默认：`save_npz=False`、`save_csv=False`、`save_png=True`；
  单次 CLI 总是显式传入自身默认（默认 NPZ 开、CSV 关、PNG 开）或用户关闭值。
- `save_png=False` 同时禁用单点 PNG 与扫频 Bode 图；`--no-plot` 只禁止弹窗（Agg），不关闭保存；
  `--no-metrics` 只抑制终端指标输出，不关闭 `metrics.json`。
- NPZ/CSV/PNG 全部关闭时仍保存 `config.json`、`manifest.json` 与每点 `metrics.json`。
- 旧 `ResultPlotter.plot_single/plot_bode` 直接调用位置与默认文件名保持不变；实验内部改传
  `output_path` 存到对应点/扫频目录。`TrackingRecorder.save_npz/save_csv` 直接写已存在文件现在抛
  `FileExistsError`（排他打开，行为变更已文档化）。

### 批量入口与配置（batch_config）

- `scripts/exp/run_rm65_joint_bandwidth.py` 是正式批量入口；`scripts/exp/run_exp17_joint_bandwidth.py`
  变为同实现兼容委托（保留既有函数名的同对象重导出，旧 `main()` 读取旧模块全局以保持 monkeypatch
  接缝），不再写 `experiment_data/`。旧入口与正式入口共用同一参数解析：`--experiment-config`
  指定的 YAML 同样生效，内置旧参数集与旧模块全局只是“默认层”，优先级仍为
  “内置默认 < 默认层 < YAML 文件 < 显式 CLI”；`config.json.batch_config_source` 记录真实 YAML
  路径与仅显式 CLI 的覆盖项。
- `configs/experiments/rm65_joint_bandwidth.yaml` 提供默认参数（sim、6 关节、8 个频率、0.1 rad、
  3 s、speed 1.0、输出 `results/rm65_joint_bandwidth`）；优先级为“内置默认 < YAML 文件 < 显式 CLI”，
  未知键拒绝，未提供的 CLI 选项不覆盖文件值。批量只接受 sim/fake；分析配置只来自 YAML，且先加载
  J2a `AnalysisConfig.from_yaml()` 再叠加显式字段并重新校验。
- 一次批量运行共用一份 `mode="batch"` 的 `RunContext`，计划为各关节 `build_sweep_plan` 串接；
  运行级产物 `results.csv` 总写，两张汇总图在 `save_png=True` 时写入 `figures/` 并登记。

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
MPLBACKEND=Agg MUJOCO_GL=egl MPLCONFIGDIR=/tmp/mpl_joint $PY -m pytest -q \
    tests/test_joint_tracking.py \
    tests/test_joint_tracking_parameters.py \
    tests/test_joint_tracking_preflight.py \
    tests/test_joint_tracking_cli_preflight.py \
    tests/test_joint_tracking_metrics.py \
    tests/test_joint_tracking_metric_consumers.py \
    tests/test_joint_tracking_artifacts.py \
    tests/test_joint_tracking_cli_artifacts.py \
    tests/test_joint_tracking_batch_config.py
```

仿真/假后端运行（不会接触硬件；运行目录在 `--output-dir` 下按 `run_id` 独立创建）：

```bash
$PY scripts/tools/joint_tracking_test.py --backend fake --waveform sine \
    --joint 2 --freq 1.0 --amplitude 0.1 --duration 1.0 --no-plot --no-metrics \
    --output-dir /tmp/jt_single_demo
$PY scripts/tools/joint_tracking_test.py --backend fake --waveform chirp \
    --sweep --sweep-freqs "0.5,1.0" --no-plot --no-metrics --output-dir /tmp/jt_sweep_demo
```

批量带宽实验（默认参数来自 `configs/experiments/rm65_joint_bandwidth.yaml`；只接受 sim/fake）：

```bash
$PY scripts/exp/run_rm65_joint_bandwidth.py --backend fake \
    --joints 0 --frequencies "0.5,1.0" --duration 0.5 \
    --output-dir /tmp/jt_batch_demo
# 旧 exp17 入口：同实现委托，输出 results/exp17_joint_bandwidth/<run_id>/
$PY scripts/exp/run_exp17_joint_bandwidth.py
```

## 测试入口

- `tests/test_joint_tracking_artifacts.py` / `tests/test_joint_tracking_run_context.py` / `tests/test_joint_tracking_cli_artifacts.py`：运行目录/RunContext 合同与 CLI 产物声明（经旧 facade 路径覆盖，与拆分前注入点一致）。
- `tests/test_joint_tracking.py`：既有基础行为（生成、guard、记录、指标、适配器、编排、CLI 子进程）。
- `tests/test_joint_tracking_parameters.py`：解析/扫频计划合同与表驱动非法输入。
- `tests/test_joint_tracking_preflight.py`：库层预检、执行顺序、后端一致性与跨 dt 安全性。
- `tests/test_joint_tracking_cli_preflight.py`：CLI real/fake 全 mock 预检（归位/发送/断开计数）。
- `tests/test_joint_tracking_metrics.py`：`AnalysisConfig` 契约、`Metrics` 新字段与 v2 分析语义
  （状态矩阵、SINE/STEP 数值 oracle、REAL 限制、旧调用兼容）。
- `tests/test_joint_tracking_metric_consumers.py`：指标消费者契约（扫频聚合缺失→`np.nan`、
  `metric_status`/`metric_reasons` 传递、绘图与 CSV 不把缺失写成 0）。
- `tests/test_joint_tracking_metric_semantics.py`：指标语义单一来源契约（常量/函数与 plotter 重导出
  `is` 同一对象、状态冲突遮罩矩阵、扫频来源版本、纯模块依赖方向）。
- `tests/test_joint_tracking_artifacts.py`：运行目录/清单合同（A1 同秒并发与递增身份、A3 严格 JSON
  与 NPZ/CSV 键列、A4 写盘失败/KeyboardInterrupt/来源失败与 failed/aborted 终态、A5 计划重建与
  初始配置不可改写、A6 共享 context/自定义分析配置/未登记汇总拒绝完成）。
- `tests/test_joint_tracking_cli_artifacts.py`：真实子进程 CLI 的 A2 八种保存开关组合（检查 NPZ 键、
  CSV 表头/行数、PNG 特征与 manifest `relative_files`）、A4 非法参数/SIGINT 非零与不伪装完成、
  A6 注入共享 context 与未登记汇总拒绝。
- `tests/test_joint_tracking_entry_cleanup.py`：批量入口收尾（`create_run` 后初始化被
  KeyboardInterrupt 打断仍写 aborted、初始化异常写 failed、`create_run` 自身失败不伪造收尾）。
- `tests/test_joint_tracking_figure_cleanup.py`：`ResultPlotter._save_figure` 失败路径
  （mkdir/savefig 抛错）关闭 Figure、正常保存后关闭且不误关其他 Figure。
- `tests/test_joint_tracking_batch_config.py`：A5 批量配置“默认 < YAML < 显式 CLI”优先级、未知键、
  SUPPRESS/None 不覆盖、分析配置叠加 J2a 默认、仅 sim/fake、计划重建与有效 YAML 缺失报错。
