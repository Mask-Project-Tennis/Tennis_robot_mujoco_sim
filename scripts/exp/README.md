# scripts/exp — 批量实验与论文 smoke 编排

## 何时读

- 新增/运行批量实验（参数矩阵、worker、断点续跑）时。
- 改 R1D 论文 smoke 的 manifest、任务身份、续跑或产物聚合时。
- 需要区分“包装脚本 / 运行器 / 提取器”三层职责时。

## 职责

| 路径 | 职责 |
|------|------|
| `paper_smoke/` | R1D 论文 smoke：manifest、task spec、身份指纹、续跑、产物、catalog、CLI |
| `run_r1d_paper_smoke.py` | paper smoke 兼容入口（委托 `paper_smoke.cli`） |
| `batch_runner.py` | 通用批量运行器（子进程、UTF-8 日志、断点） |
| `run_catalog.py` | 实验/运行目录登记（主代理维护） |
| `run_rm65_joint_bandwidth.py` | RM65 单关节带宽批量实验正式入口（J2b）：一份 `mode="batch"` 的 `RunContext`、运行目录/清单、`results.csv` 与汇总图 |
| `run_exp17_joint_bandwidth.py` | 旧批处理入口兼容 facade：既有名字同对象转发到 `run_rm65_joint_bandwidth`，`main()` 委托执行，不再写 `experiment_data/` |
| `_run_expN_*.py` | 单实验包装：monkey-patch 约束 → 构造 `sys.argv` → 调主脚本 |
| `run_expN_batch.py` | 参数矩阵遍历 + 子进程 + 日志 |
| 其余 `exp9`–`exp16` 脚本 | 既有实验设施，保留兼容 |

## 深子包与兼容 facade

R1D 论文 smoke 已拆为深子包，旧模块路径保留兼容 facade（同一对象，不复制实现）：

| 关注点 | 推荐入口 | 兼容路径 |
|---|---|---|
| 论文 smoke | `scripts.exp.paper_smoke` | `scripts.exp.run_r1d_paper_smoke` |

- 新代码优先 import `scripts.exp.paper_smoke`；改 `run_r1d_paper_smoke.py` 时必须转发到同一对象，禁止第二份 manifest 解析/任务身份实现。
- 依赖方向：`types ← 实现模块 ← facade`；`src/` 不得 import `scripts/`；import 期不得加载模型/启动仿真/写文件。
- 完整规则见根 `AGENTS.md`「可维护性子包」，模块职责见 `paper_smoke/README.md`。

## 稳定入口

```bash
# 旧入口（推荐给脚本/文档）
python scripts/exp/run_r1d_paper_smoke.py \
  --manifest configs/experiments/r1d_paper_smoke.yaml \
  --output experiment_data/r1d_v12_parity/paper_smoke

# 新入口（等价）
python -m scripts.exp.paper_smoke.cli --help
```

```python
from scripts.exp.paper_smoke import (
    ManifestError,
    build_specs_from_manifest,
    load_manifest,
    resolve_manifest,
    validate_manifest,
)
from scripts.exp.paper_smoke.cli import main
```

- 以上名字在旧/新入口为同一对象；不要复制第二份 manifest 解析。
- `batch_runner.py` / `run_catalog.py` 属主代理独占，改前先确认调用方。

## 单关节跟踪批量实验（J2b）

`run_rm65_joint_bandwidth.py` 是 RM65 单关节带宽批量实验的正式入口；`run_exp17_joint_bandwidth.py`
保留为兼容 facade（既有常量/`CutoffEstimate`/全部帮助函数的同对象重导出，旧 `main()` 读取自身模块
全局后委托新实现，monkeypatch 接缝不变）。两个入口共用同一参数解析，`--experiment-config` 在旧入口
同样生效：旧默认参数集与旧模块全局仅作为“默认层”，优先级“内置默认 < 默认层 < YAML 文件 < 显式 CLI”。

```bash
PY=/home/fxy/.local/miniforge3/envs/mujoco_tennis/bin/python
MPLBACKEND=Agg MUJOCO_GL=egl $PY scripts/exp/run_rm65_joint_bandwidth.py \
    --backend fake --joints 0 --frequencies "0.5,1.0" --duration 0.5 \
    --output-dir /tmp/jt_batch_demo
```

- 默认参数在 `configs/experiments/rm65_joint_bandwidth.yaml`（sim、关节 0–5、频率
  `0.2/0.5/1/2/3/5/8/12` Hz、幅值 0.1 rad、时长 3 s、`dt=DT`、speed 1.0、输出
  `results/rm65_joint_bandwidth`）；优先级“内置默认 < YAML < 显式 CLI”，未知键拒绝，
  `SUPPRESS`/`None` 的未提供项不覆盖文件值。批量只接受 sim/fake。
- 分析配置只来自 YAML：先加载 J2a `AnalysisConfig.from_yaml()` 的唯一默认，再叠加显式字段并重新
  校验；不复制第二套默认数字。波形合法性仍委托 J1 `build_sweep_plan`。
- 一次运行共用一份 `mode="batch"` 的 `RunContext`，运行根为
  `<output_root>/<run_id>/`，内含 `config.json`、`manifest.json`、`results.csv`、`figures/`
  （`all_joints_bode.png`、`bandwidth_summary.png`，仅 `save_png=True`）以及各点/扫频身份目录；
  历史 `experiment_data/exp17_joint_bandwidth` 与 V12 exp17a–i 不再写入。
- 清单严格记录有效配置、完整执行计划、`code_sha`/`code_dirty` 与失败/中止状态；保存开关与单次 CLI
  一致（NPZ/CSV/PNG 独立），全关仍保留配置/清单/指标 JSON。完整合同见
  [`src/joint_test/README.md` §运行产物与有效配置追溯](../../src/joint_test/README.md#运行产物与有效配置追溯j2b)。

## 允许依赖

- `scripts/exp/` 可依赖 `src` 的公开 API 与标准库；`src/` 不得反向 import `scripts/`。
- `paper_smoke` 不启动真实仿真（测试用 fake）；不在 import 期读 manifest/写文件。
- 不改 `experiment_data/` 原始数据；新产物写到独立 `--output`。

## 论文 smoke 链路

`configs/experiments/r1d_paper_smoke.yaml`（19 组正文 + 3 个额外依赖；每比较 cell ≥2 个共同 seed 100/101）驱动的 smoke 链路：

1. `scripts/exp/run_r1d_paper_smoke.py`（或 `python -m scripts.exp.paper_smoke.cli`）按 manifest 跑 smoke；
2. `scripts/extract/extract_r1d_smoke_stats.py`（单 case physical/legacy 双口径）与 `scripts/extract/paired_stats.py`（配对统计）；
3. `scripts/plot/paper_figs.py --data-root/--out/--fig table3`、`scripts/tools/render_swing_hero.py` 出论文图/表；单 case smoke 图用 `scripts/plot/plot_r1d_smoke_stats.py`。

- 只交付 smoke 规模：2026-11-19 实测 `--limit 2 --seeds 100 101` 两回合均为 miss（`safety_filter_stop`），Fig.5/6 因数据不足如实跳过、table3 全 `--`；不得把不可估计格补成 0，也不得用 RM65 旧数据顶替。
- 未跑完整批量；不改 `paper/` 与旧 `experiment_data/exp*`，新产物写独立 `--output`（`experiment_data/r1d_v12_parity/`、`results/r1d_v12_parity/` 为 git-ignored 运行产物）。
- 完整使用/复现/限制见 [`docs/r1d_v12_usage.md` §8](../../docs/r1d_v12_usage.md)。

## 测试

```bash
python -m pytest \
  tests/test_paper_smoke_import_contracts.py \
  tests/test_paper_smoke_data_root.py \
  tests/test_r1d_manifest_consistency.py -q
```

## 最小用例

```python
from scripts.exp.paper_smoke import load_manifest, resolve_manifest, build_specs_from_manifest

manifest = load_manifest("configs/experiments/r1d_paper_smoke.yaml")
specs = build_specs_from_manifest(None, seeds=[100, 101])
print(len(specs))
```

更多细节见 `paper_smoke/README.md`。
