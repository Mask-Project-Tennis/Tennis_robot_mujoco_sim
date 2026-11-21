# scripts/plot — 论文图表与诊断绘图

## 何时读

- 生成/复现论文图表、表格或 R1D per-case smoke 图时。
- 改字号、配色、TeX 转义或图名/输出路径时。
- 需要确认旧 `paper_figs.py` 与 `paper/` 子包边界时。

## 职责

| 路径 | 职责 |
|------|------|
| `paper/` | 论文图表子包：数据解析、样式、轨迹图、对比图、诊断图、表格、CLI |
| `paper_figs.py` | 兼容 facade（旧 `import paper_figs` / CLI 仍可用） |
| `plot_r1d_smoke_stats.py` | R1D smoke 统计图 |
| 其余 `plot_*.py` | 既有诊断/结果图 |

## 深子包与兼容 facade

论文图表已拆为深子包，旧模块路径保留兼容 facade（同一对象，不复制实现）：

| 关注点 | 推荐入口 | 兼容路径 |
|---|---|---|
| 论文图表 | `scripts.plot.paper` | `scripts.plot.paper_figs` |

- 新代码优先 import `scripts.plot.paper`；旧式 `sys.path` 注入后 `import paper_figs` 与 `python scripts/plot/paper_figs.py` 仍转发到同一对象。
- `paper/` 数据层不得 import matplotlib（只在绘图入口延迟导入）；import 期不得读文件/初始化 matplotlib/写文件。
- 依赖方向：`types ← 实现模块 ← facade`；`src/` 不得反向 import `scripts/`。
- 完整规则见根 `AGENTS.md`「可维护性子包」，模块职责见 `paper/README.md`。

## 稳定入口

```bash
# 新入口
python -m scripts.plot.paper.cli --help

# 旧入口（兼容）
python scripts/plot/paper_figs.py --help

# 只生成 table3
python scripts/plot/paper_figs.py --data-root results --out /tmp/figs --fig table3
```

```python
import sys
sys.path.insert(0, "scripts/plot")
import paper_figs  # 旧式导入仍可用

from scripts.plot.paper import main, tables
```

- 图名、TeX 转义、表格列与输出文件名属冻结契约；改动需对拍旧实现。
- `matplotlib` 只在绘图入口延迟导入；`paper.data` 等数据层不得 import matplotlib。

## 允许依赖

- `scripts/plot/` 可依赖 `src` 公开 API、numpy/pandas/matplotlib 与标准库；`src/` 不得反向 import `scripts/`。
- `scripts/plot/paper/data.py`（数据层 `paper.data`）用 `parents[3]` 定位仓库根；不要用 CWD。
- 不把大图/中间产物写入仓库；用 `--out` 指向临时/结果目录。

## 测试

```bash
MPLBACKEND=Agg python -m pytest \
  tests/test_paper_figs_paths.py \
  tests/test_paper_figs_tex_escape.py \
  tests/test_r1d_paper_pipeline.py \
  tests/test_paper_plot_import_contracts.py -q
```

## 最小用例

```bash
MPLBACKEND=Agg python scripts/plot/paper_figs.py \
  --data-root paper/planning --out /tmp/paper-figs --fig table3
```

更多细节见 `paper/README.md`。
