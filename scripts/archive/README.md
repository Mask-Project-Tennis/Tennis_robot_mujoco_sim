# archive/ — 已归档脚本

> 归档日期: 2026-06-22（首批）+ 2026-07-09（HittingCost 组合化重构）| 活跃版本: `scripts/rm65_mpc_v12.py`

## 结构

- `root/` — V6-V10 + tube 变体（原 `scripts/` 根目录，9 个）
- `sim/` — realtime v4/v5 + V8/V9 消融变体 + HittingCost 子类脚本 + 旧批量/实时脚本（原 `scripts/sim/`，12 个）
- `exp/` — 仅引用上述脚本的旧实验脚本 + 配套 batch（原 `scripts/exp/`，38 个）

## 为什么归档

V11 已重构为 V12 薄壳（29 行），V6-V10 行为已被 exp13 数据归档。
2026-07-09 追加归档：HittingCost 组合化重构（CompositeCost 替代继承式 HittingCost），
含 HittingCost 子类的脚本（ConstrainedHittingCost / JointLimitHittingCost /
WorkspaceHittingCost）与旧批量/实时脚本一并归档，保留供历史追溯
（`git log --follow`），不再维护。

## 如何重跑归档的实验

> 重要（HEAD 现状）：旧 `HittingCost` / `MidpointTerm` 已在 `47170e1`
> （C5 全路径迁移）删除，本目录脚本依赖这些历史类，**在 HEAD 上不可直接运行**。
> 本目录只做历史追溯（`git log --follow`），不迁移、不修复。

重跑归档实验需在归档提交 `5a8a96b`（“归档 53 个旧脚本”）之前的提交上检出独立
工作树（不要复用当前工作树）。注意该提交（`5a8a96b^` = `ea0ba79`）尚未执行
`5a8a96b` 的归档移动，旧实验脚本仍在 `scripts/exp/` 下，**路径不带 `archive/`
前缀**；入口依赖（`scripts/exp/_run_exp1_exempt.py`、
`scripts/exp/_run_exp7_noise.py`、`scripts/rm65_mpc_tube_constraint.py` 等）在该
提交中可定位。

只读检查（只验证路径与依赖是否存在，**不检出工作树、不启动实验**）：

```bash
# 在仓库根目录执行；任一命令非 0 退出即表示该路径/依赖缺失
git cat-file -e '5a8a96b^:scripts/exp/run_exp1_batch.py'
git cat-file -e '5a8a96b^:scripts/exp/run_exp7_batch.py'
git cat-file -e '5a8a96b^:scripts/exp/_run_exp1_exempt.py'
git cat-file -e '5a8a96b^:scripts/exp/_run_exp7_noise.py'
git cat-file -e '5a8a96b^:scripts/rm65_mpc_tube_constraint.py'
# 查看该提交 scripts/exp/ 下的脚本清单（不执行任何脚本）
git ls-tree -r --name-only '5a8a96b^' scripts/exp
```

> **以下命令真正重跑历史批量实验（会大量计算/写数据）**：默认不执行，仅在明确
> 需要历史复现时使用。

```bash
# 在仓库根目录执行；<tmp> 换成自己的临时路径
git worktree add <tmp> 5a8a96b^
cd <tmp>
# exp1：11 球速 × 2 tube × 10 seeds = 220 次 subprocess.run，
# 写 experiment_data/exp1_algorithm_capability/raw/ 下日志
python scripts/exp/run_exp1_batch.py
# exp7：10 球速 × 2 tube × 50 seeds × 5 噪声 = 5000 个任务，
# ProcessPoolExecutor 并行执行（--workers，缺省 4），
# 写 experiment_data/exp7_noise_tube_ablation/raw/ 下日志
python scripts/exp/run_exp7_batch.py
# 用完清理
git worktree remove <tmp>
```
