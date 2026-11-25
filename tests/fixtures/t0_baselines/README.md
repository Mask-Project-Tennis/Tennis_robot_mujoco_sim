# T0 逐位基线 fixture（RM65 共享管线）

本目录存放 RM65 共享闭环管线 **T0 逐位对照基线** 的 NPZ 原字节副本。
`tests/test_v12_shared_pipeline.py` 中的两个 T0 测试
（`test_rm65_torque_matches_t0_baseline` / `test_rm65_position_matches_t0_baseline`）
读取本目录的基线，在实际运行 CLI 后逐键 `np.array_equal` 比较。

## 为什么要入库

T0 基线原先只存在于 `results/r1d_v12_parity/baseline/`（`results/` 被 `.gitignore` 忽略），
干净 clone / worktree 里没有它们，两个 T0 测试只能 `skip`。按 acceptance-repair-v2 WP5
要求，把基线作为**测试参照数据**入库到 `tests/fixtures/t0_baselines/`，让 T0 逐位对照在干净
检出上也能执行。`tests/fixtures/` 已有入库先例（如 `tests/fixtures/r1d_review_contract/`），
NPZ 亦有入库先例（`experiment_data/`、`paper/video/assets/seed47_full.npz`）。

本目录内容是**原始字节副本**，不是用当前代码重造的产物（见下文“禁止重造”）。

## 文件清单（linux-x86_64）

| 文件 | 字节数 | sha256 |
|---|---:|---|
| `linux-x86_64/rm65_torque_a.npz` | 52,594 | `6f559444fce40139e303a47ac466ac6548c80881cc7da26e833db974e77e3826` |
| `linux-x86_64/rm65_torque_b.npz` | 52,594 | `6f559444fce40139e303a47ac466ac6548c80881cc7da26e833db974e77e3826` |
| `linux-x86_64/rm65_position_a.npz` | 67,950 | `9c92ef64de1d291740e7c0a09af9c9247be1b2725f84ac2a4704fadbc0d91f9e` |
| `linux-x86_64/rm65_position_b.npz` | 67,950 | `9c92ef64de1d291740e7c0a09af9c9247be1b2725f84ac2a4704fadbc0d91f9e` |

合计 241,088 B。a/b 是同命令两次独立运行；两两 **逐字节相同**（sha256 相同）。

- `rm65_torque_*`：torque 模式（`--serve-box --ball-speed 7 --seed 42 --no-plot`），
  `hit_step=234`，`metadata` dtype `'<U278'`，`pos_error=0.11844873130241024`。
- `rm65_position_*`：position 模式（同上 + `--position-mode`），
  `hit_step=231`，`metadata` dtype `'<U277'`，`pos_error=0.149509`。
- 两模式 NPZ 键（顺序）：`q_desired, u, q_actual, timestamps, tcp_pos, ball_pos,
  init_q, init_q_left, dt, hit_step, metadata`（共 11 键）。
- `manifest.json` 记录每个文件的字节数/sha256、源绝对路径、来源 manifest 关键字段
  （git head、生成时间、环境、C++ 后端、生成命令）与复制时间。

## 来源与生成环境

> 口径（2026-11-25 B2 合并预检 MC-37）：下面两条是**历史来源路径**，位于本机主工作区的
> 被忽略目录 `results/`（不随仓库分发）。它们只用于追溯基线出处，**不是复现或校验的前提**：
> 测试只读本 fixture 目录与 `manifest.json` 里记录的字节数/sha256，命令见下节“本机复跑”。
> 干净 clone / 纯 worktree 没有这些路径也能完整运行两条 T0 测试。

- 原始目录（主工作区，复制时仍存在；历史来源，不随仓库分发）：
  `/data/fxy/research/Tennis_robot_mujoco_sim/results/r1d_v12_parity/baseline/platforms/linux-x86_64/`
- 来源 manifest（历史来源，不随仓库分发）：
  `/data/fxy/research/Tennis_robot_mujoco_sim/results/r1d_v12_parity/baseline/manifest.json`
  （schema `r1d_v12_parity_t0_baseline_v2`）
- 生成时间：`2026-11-20T22:43:10.207157+08:00`；git head
  `52b39887f762852d59af0b3fd6b7cf782ea15e06`（branch `main`）。
- 环境：python 3.11.16 / mujoco 3.9.0 / numpy 2.4.6 / scipy 1.17.1 / pytest 9.1.1。
- **后端：C++**。生成时 `src/cpp/iLQR_Core.cpython-311-x86_64-linux-gnu.so`
  可直接 import（`direct_import="ok (from src/cpp: import iLQR_Core)"`，
  exports 含 `backward_pass/check_step/forward_pass_linesearch/forward_pass_single/
  linearize_analytical_batch/sim_step`，`missing_exports=[]`）。RM65 后端选择为
  `--solver-backend auto` → 兼容环境走 `src.cpp.solver_cpp.ILQTSolver`。
  因此这些基线**只对 C++ 后端有意义**：C++ 扩展不可用时两条 T0 测试**明确失败**
  （`pytest.fail`，提示先在当前工作树 `python setup.py build_ext --inplace`；2026-11-25 起
  不再静默 skip，属明确的环境前置失败），不能用 Python 后端结果与 C++ 基线对照。
- 生成命令（来源 manifest `commands`，两次运行 a/b）：

  ```bash
  python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 42 --no-plot \
      --dump-trajectory results/r1d_v12_parity/baseline/platforms/<platform_tag>/rm65_torque_{a,b}.npz

  python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 42 --no-plot --position-mode \
      --dump-trajectory results/r1d_v12_parity/baseline/platforms/<platform_tag>/rm65_position_{a,b}.npz
  ```

  来源 manifest 备注：`--output 仅 R1D 路径使用，RM65 基线不传`。
  T0 测试运行时为了**不污染 `results/`**，会显式追加
  `--output <tmp_path>/...`（只改产物目录，不影响数值）。

## 本机复跑（回归命令，2026-11-25 B2 合并预检实测）

两条 T0 测试在本机（Linux x86_64 / glibc 2.35；python 3.11.16 / mujoco 3.9.0 /
numpy 2.4.6 / scipy 1.17.1 / pytest 9.1.1；当前工作树已构建 C++ 扩展）实测 **2 passed（2.50 s，exit 0）**：

```bash
python -m pytest -q "tests/test_v12_shared_pipeline.py::test_rm65_torque_matches_t0_baseline"
python -m pytest -q "tests/test_v12_shared_pipeline.py::test_rm65_position_matches_t0_baseline"
```

测试内部实际执行的 CLI（与上面“生成命令”的差异只有 `--output` 指向临时目录，只改产物位置、
不影响数值；测试断言 NPZ 逐键 `np.array_equal`）：

```bash
python scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 42 --no-plot \
    --output <tmp_dir>/rm65_torque_out --dump-trajectory <tmp_dir>/rm65_torque_new.npz
# position：同一命令追加 --position-mode，输出名换 rm65_position_*
```

`manifest.json` 的 `platforms["linux-x86_64"]["replay"]` 记录本次复跑的平台、环境、后端、
命令与结果。复跑前后四份 NPZ 的 sha256 与入库值完全一致（未被修改），见上表。

## 确定性与逐位相等

- `determinism_{torque,position}.json`（来源侧）与 fixture 内 a/b 对照均为
  `keys_equal=true`、`all_equal=true`、`max_abs_diff=0.0`；两次运行文件
  sha256 完全相同。逐键明细见证据日志
  `.workflow/acceptance-repair-v2/evidence/wp5-determinism.log`（本地过程资料，不随仓库分发；
  记录的是 2026-11-24 复制时的确定性证据，不是复现前提）。
- 因此本 fixture 的判定语义是：同平台、C++ 后端、同命令/seed 下，新管线输出应与基线
  **逐字节/逐键完全一致**（不是容差比较）。

## 跨平台说明

逐位相等只保证**同一平台内**。来源 manifest 的 `cross_platform_*.json` 显示
linux 与 windows 基线不是逐位一致（例如 torque 的 `u` 最大绝对差约 1.3e-6），
所以 fixture 按 `platform_tag()` 分目录存放（目前仅入库 `linux-x86_64`）。
其它平台若无对应 fixture 且 `results/` 也没有本地产物，测试显式 skip，
不会拿 linux 基线在 Windows 上做逐位断言。

## 禁止重造（硬约束）

**不得**用当前代码重新跑一遍、把输出当“基线”来让测试变绿；也不得为了让测试通过而
修改本 fixture 的 numpy 内容。T0 基线的用途正是发现行为变化：如果当前代码与基线
不一致，应当如实失败/报告，而不是改基线。确需更新基线时，必须在独立验收中说明理由，
重新生成并记录完整 manifest（含 a/b 确定性、环境、后端、命令、跨平台差异），
不能以“让测试变绿”为动机（来源 manifest 与 WP5 计划均有此约束）。

## 测试侧校验

`tests/test_v12_shared_pipeline.py` 在读取基线前会：

1. 定位 fixture 目录 `tests/fixtures/t0_baselines/<platform_tag()>/`（`ROOT` 定位）；
2. 读取 `manifest.json`，校验当前平台每个文件的**存在性、字节数、sha256**，
   与 manifest 不一致 → 直接 fail（明确信息，不 skip）；
3. 校验 `src.cpp.is_available()`（C++ 扩展可用）；不可用 → `pytest.fail` 并给出
   `python setup.py build_ext --inplace` 构建提示（明确的环境前置失败，不静默 skip）。
