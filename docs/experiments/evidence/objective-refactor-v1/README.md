# objective-refactor-v1 证据索引（轻量、可入库）

- 关联报告：[docs/experiments/reports/2026-12-01-objective-refactor-validation.md](../../reports/2026-12-01-objective-refactor-validation.md)
- 日期：2026-12-01（本地，Asia/Shanghai）
- 范围：T0–T9 实现验收、R1 集中审查 28 项返修、R2 集中审查 8 项返修的证据落点；仅离线 MuJoCo 仿真
- 性质：轻量索引，**不收录原始日志/NPZ 文件本身**；只记录可复核的 seed、代码身份、关键 SHA256、稳定位置与可用性/局限

## 0. 使用约定与迁移状态

1. **哈希格式**：除特别注明外，SHA256 一律为完整 64 位十六进制小写。`unavailable` 表示该数据在证据生命周期内未保留/已被清理，不得代填、不得用相近值替代。
2. **两类哈希**：
   - `输入 payload` 哈希：episode 产物 `input_sha256` 字段中的内容哈希（assets/model/scene/profile/runtime/task/racket/effective_physics），用于证明旧/新两侧“同输入”；
   - `文件` 哈希：对产物文件本身计算的 SHA256（NPZ/JSON/traj/日志/证据 JSON），用于字节级复核。
3. **身份**：每个案例/证据行给出 seed 与“被测代码 commit/tree”。四案例与 R2 硬安全重建立于历史身份 `be0437b`（R1 最终代码）+ R2 原始产物重建；R2 审查证据产物身份 `77a1e60`；最终受测身份为 R3 提交 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` / tree `ca35069ff989488128b35b79b64911efc81747aa`（R3 全量/静态见本索引 §6；R3 reference 重跑见 §4）；R2 核验身份 `5153555086a4ef2acb69cb7d6eea102c8d49dc37` / tree `28353dd098bd817d935b8139f60616748f43fd2b` 作为历史行保留，不冒充最终受测。
4. **稳定位置与迁移**：计划稳定根为 `/data/fxy/research/Tennis_robot_mujoco_sim/.workflow/artifacts/objective-refactor-v1/`，布局 `r1fix/`（镜像 `_b3work/r1fix/`）、`ab_new_r1fix/`、`ab_old/`（保持 `_ab/` 子路径）、`ab_runner/`、`logs/`、`bisect_*`、`r2fix/`、`r3fix/`（R3 最终代码补证：`reference_episode/bootstrap0/`）、`review-R2/`（`evidence/R2` 只读副本）。**迁移已由 lead 在本批最终验证后执行完成**（实施树 `_b3work` 已整体迁至稳定证据根并保持相对路径；`_b3work` 原路径仅作历史原始记录说明，不指向会搬移的任务记录根；历史脚本内保留的 `_b3work/...` 路径仅为原始记录，按脚本重跑前须先按 §8 迁移映射把路径重定位到稳定根）。
5. **任务记录根**（`/data/.../objective-refactor-v1/{reports,reviews,evidence}/`）随任务归档搬移，仅作只读批次记录；本索引中的稳定证据不依赖它。
6. **可用性**：原始日志/NPZ 不入库；左右 stage3 六回合原始文件已被 `TemporaryDirectory` 清理（只有脚本+聚合 JSON）；reference episode 的原始 `/tmp` 产物（R2 执行身份 `77a1e60`）已由 Codex 无覆盖保全到稳定根 `r3fix/reference_episode/r2_original/episode/`（31 文件，`preservation-manifest.json` 逐文件 SHA256/bytes，清单记录 `source_preserved=true`；本 DSH 会话未直接访问历史 `/tmp` 路径）；本次 D1 已用公开 `load_episode_artifacts` 受控读取成功（工作区只读沙箱下读锁创建首次被拒，经一次性 danger-full-access 重试成功，锁已清理）并复核 31/31 文件哈希；R2 读数另有 `review-R2/evidence-probe.json`/脚本为据；R3 已在最终代码 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` 上确定性重跑并登记到 `r3fix/reference_episode/bootstrap0/`（33 个 manifest 登记文件、逐文件 SHA256，见 §4）；RM65 没有 R1D 式显式禁止接触采样，相关行不得写成“观测零次”。

## 1. 代码身份

| 用途 | commit | tree | 备注 |
|---|---|---|---|
| 最终受测（R3） | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` | `ca35069ff989488128b35b79b64911efc81747aa` | 本索引其余历史身份不冒充最终受测 |
| R2 历史核验身份 | `5153555086a4ef2acb69cb7d6eea102c8d49dc37` | `28353dd098bd817d935b8139f60616748f43fd2b` | 其全量/静态数值见 §6 历史行 |
| R3 修复提交（reference 重跑身份） | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` | `ca35069ff989488128b35b79b64911efc81747aa` | 含 R3-M1/M2/E1；§4 reference episode 重跑身份；R3 收口最终回执由 lead 校验后登记 |
| R2 被审输入 | `77a1e604c9c61456fb23993f51c5aafd914c637e` | `30dc265dc84c9ed979ca6fa0765abc22c7278346` | R2 全量/静态/硬安全重建/审查证据产物身份 |
| R1 最终被测（A/B 与 stage3 产物历史身份） | `be0437bd60cd8500ce9bc0df63ac4150ef6fa4da` | `31c82a3c582f0864db4da63fddc704060cb6d2f6` | 四案例 A/B 产物、左右 stage3 复跑、R1 全量/静态日志 |
| R1 首轮被审 | `77b283618ca1e47a746065fd0b2b3d5b46aa1aa8` | `eac61edbeb1ade7fab413040c6789f4066e05831` | R1 集中审查输入（历史） |
| 实施基点 | `8f9456218b804319424325c1fbce06c5af4edd7d` | `7153316ca91f097811434540a171277b6f3827eb` | ruff/mypy 基线 |
| 旧算法对照 | `85914aa6b9d4cf0b5e5c8668d42bdaced1f10a3f` | `9ef8daeed89cc92bf82b821a56b769db7414d081` | 独立 `git archive` 树自建 `.so` |
| 历史评价 oracle | `e8416ef05e24a6757bbf778615ed07c17c79134f` | `fef010f1730d2393fe9beb722fdb199f9b685d34` | 只读历史树 |
| B3 审查输入 | `760c958` | `35395202ef6790a565f7685b62f4ebf4c0c3c887` | 历史身份，不作当前结论 |

说明：文档基线提交（R2 文档阶段 HEAD）为 `49877703161d02fa512398d27148df414ef0585f`，它是 R2 被审 `77a1e60` 之后的子提交、且**早于** R3 被测代码 `a4a859c`（`git merge-base --is-ancestor 4987770 a4a859c` 成立），不可表述为晚于 `a4a859c`；晚于被测代码的是 R3 被测代码之后的 docs 基线 `ee74ec680202f290083787b357715a2a243a7178` 与本 D1 批新增 docs 提交，二者只用于文档核验，**不作为运行提交**。

## 2. 四案例 A/B（seed 42，原权重，同平台；旧 `85914aa` → 新 `be0437b`）

四案例均为 `objective_schema_version=1`、`simulation_only=true`、`seed=42`；输出产物位于稳定根 `ab_new_r1fix/`（新侧）与 `ab_old/_ab/`（旧侧）。

### 2.1 输入 payload 哈希（旧/新逐项一致）

| 键 | 旧算法 `85914aa` | 新算法 `be0437b` |
|---|---|---|
| RM65 assets | `175bcc4d1ab86cab9abe08eba287b624fc2e9f3d384d72d6d9056f915871692c` | 同左 |
| RM65 model | `263430ed359b6280fe9a9cad6390bcaceed7b29ee082f7dd6e1c6500d1b1315c` | 同左 |
| RM65 robot_profile | `d20d6f5ab079aa81db604035aa3820fceeec3429a655b127d69266b4e6c0c2c3` | 同左 |
| RM65 scene_snapshot | `6d3ffafc23900c184a7f2c8b256229daf46c771c4ec7a9f868c161d9479053dc` | 同左 |
| R1D assets | `636a6560b5133a08b3a8dc195ac3b6cfabd5485d161bc861a3ef258e56f47f82` | 同左 |
| R1D effective_physics（torque） | `c8fb338bb9d1f6b40861a09b0052a95711d6bdd5fbff0f1471d859747a5c3005` | 同左 |
| R1D effective_physics（position） | `6e91634c95d50d7eebefc61fd7d44ba4bae05a42358fabaabb589f9612433d0b` | 同左 |
| R1D model | `7a9116cfb1fbaf7863771d7ecd5e9f4219dfc67d7207321c829d95cd2171cec5` | 同左 |
| R1D racket | `ca90186dbf7579bd640e4d8407e114ba563f9d135887593c8ab05665ce7a4554` | 同左 |
| R1D robot_profile | `b72796f0cac0f0e3339538486f1eafb84b35bbbf23bda22c21e38e29b1626c42` | 同左 |
| R1D runtime | `e15fc79cdc84b32493e0559a0f2f69acb279953db3d1431071d5ebaf02718f89` | 同左 |
| R1D scene_snapshot | `6562820bd5a2681779472f5037d231e47c6d1cdc1b8d1ff34f90a39e890c0573` | 同左 |
| R1D task | `b33a5d868680bc389f484ff58509febb57c0b2ca903d08cf47c1471f36fa1e26` | 同左 |

说明：RM65 的 `runtime/task/racket` payload 键为空串（该机器人模式不适用），不是缺失。旧/新两侧完整输入哈希逐键相等，故排除配置/模型/场景漂移。

### 2.2 新侧产物（`be0437b`；稳定位置 `ab_new_r1fix/...`）

| 案例 | 文件 | SHA256 | 稳定位置 |
|---|---|---|---|
| RM65 torque | v12_episode.npz | `0bf42ec135d85cf8d81b383f5038f6e74ab767d8042bbe0d4c85c2e6b033d79b` | `ab_new_r1fix/rm65_torque/v12_episode.npz` |
| RM65 torque | v12_episode.json | `c36a67811ac0b61fd2bce467f35ac2edc4d42f33202c3ddd9a6e5c38612e8dac` | `ab_new_r1fix/rm65_torque/v12_episode.json` |
| RM65 torque | traj.npz | `9b3258cd47385583a78be8a87813bd3cbcb5d3156a7edbeef081ae1f71382ce2` | `ab_new_r1fix/rm65_torque/traj.npz` |
| RM65 position | v12_episode.npz | `3c5b230352ce59c3384f718dc2d6602e70cd5931526d3d3cf9b9134031108b90` | `ab_new_r1fix/rm65_position/v12_episode.npz` |
| RM65 position | v12_episode.json | `0eebdb15e21fccf0fa7fa72fb5447ee4659bc71279dd3f0a1a913aeb210c6df2` | `ab_new_r1fix/rm65_position/v12_episode.json` |
| RM65 position | traj.npz | `d421c8c9f1f4f57cdc62958cb61ed01c984d33a196618413a957392590a00a36` | `ab_new_r1fix/rm65_position/traj.npz` |
| R1D torque | v12_episode.npz | `327cf3308fc84a099f799665b136b039bbf7295eee5addd3298eb753466697c5` | `ab_new_r1fix/r1d/torque/v12_episode.npz` |
| R1D torque | v12_episode.json | `b754532161909006cbf29db1475fc0c8866673ae5fa6fbe4fd4a4a5be122616a` | `ab_new_r1fix/r1d/torque/v12_episode.json` |
| R1D position | v12_episode.npz | `85127218d7dfb64b70f5606cbd3bd9196f14e48c5817f4eccd6d43e08c00be38` | `ab_new_r1fix/r1d/position/v12_episode.npz` |
| R1D position | v12_episode.json | `37af022a18dd50afc2a7213051da17890aed44fdfdb13f80a479a8f3369d05e7` | `ab_new_r1fix/r1d/position/v12_episode.json` |
| RM65 torque | artifact_commit.json | `04272d311fc0b7b0cb136d8b1d15b8214ff6422806ad7241699e9e5aa7a2c3d9` | `ab_new_r1fix/rm65_torque/artifact_commit.json` |
| RM65 position | artifact_commit.json | `7c8eedb4010d67a31d3f7c2daa65e0e8f8281c71e7add7b2005a6ce7a8fa915b` | `ab_new_r1fix/rm65_position/artifact_commit.json` |
| R1D torque | artifact_commit.json | `60edcee4ccc4346bd4a3dc7f72f7afd0abab8ae40af73fde39906af4cbc99f5c` | `ab_new_r1fix/r1d/torque/artifact_commit.json` |
| R1D position | artifact_commit.json | `1378a79080afb6b1f2bf180e56e71d88389eb8d50de147f3e2ce30c718af105e` | `ab_new_r1fix/r1d/position/artifact_commit.json` |

新侧事实（seed 42，`be0437b`）：RM65 torque hit_step 236 / active / face 1.0014114508094116 / total 300 / status ok；RM65 position hit_step 237 / passive / face 0.2377755314361898 / total 301 / status ok；R1D torque hit_step 259 / active / face 1.7645914393829167 / total 267 / failure_reason `safety_filter_stop` / status error；R1D position hit_step 256 / active / face 1.121734222241986 / total 318 / status ok。四案例 `physical_hit=true` 均有真实拍面接触；passive 表示拍速低于 0.3 m/s 阈值（完成度风险，见报告 §3.2）。

### 2.3 旧侧产物（`85914aa`；稳定位置 `ab_old/_ab/...`）

| 案例 | 文件 | SHA256 | 稳定位置 |
|---|---|---|---|
| RM65 torque | v12_episode.npz | `38e0cde565d5593ff179d4bd31fd795cf835f8df0ceb24eb785f8f482a42145c` | `ab_old/_ab/old_rm65_torque/v12_episode.npz` |
| RM65 torque | v12_episode.json | `82cdddfd170b796cc969a640caf8ce6419e9542c98a9f16373fbd76c71231be2` | `ab_old/_ab/old_rm65_torque/v12_episode.json` |
| RM65 torque | traj.npz | `6f559444fce40139e303a47ac466ac6548c80881cc7da26e833db974e77e3826` | `ab_old/_ab/old_rm65_torque/traj.npz` |
| RM65 torque | run.log | `09ba6e1100587081744507b12dc69ec7eb147ac5581a2c6d5f9272ac923c7e8e` | `ab_old/_ab/old_rm65_torque/run.log` |
| RM65 torque | artifact_commit.json | `15dd044582f0d70bd5630cdf8407921120b6b8cf7b60004f7ab33e137c4cba43` | `ab_old/_ab/old_rm65_torque/artifact_commit.json` |
| RM65 position | v12_episode.npz | `b50c127a067098859172c0df3647f849c58786d62672bcf35b2223b14faf01e2` | `ab_old/_ab/old_rm65_position/v12_episode.npz` |
| RM65 position | v12_episode.json | `efa69c4d6db49046793d303f24063212d02935a7d588e232ed7d7c9b25fe13f1` | `ab_old/_ab/old_rm65_position/v12_episode.json` |
| RM65 position | traj.npz | `9c92ef64de1d291740e7c0a09af9c9247be1b2725f84ac2a4704fadbc0d91f9e` | `ab_old/_ab/old_rm65_position/traj.npz` |
| RM65 position | run.log | `d14595b1059ac560e84b2e1c29236d2ac3fdbde42bf64d7d6e612788a601ba40` | `ab_old/_ab/old_rm65_position/run.log` |
| RM65 position | artifact_commit.json | `7a04947cbb3ce6b197f1e3da79aca05e09cb8b2ecf1ebca0a7c5872fec71df36` | `ab_old/_ab/old_rm65_position/artifact_commit.json` |
| R1D torque | v12_episode.npz | `16b7feed2037ff6da4bb1734b0e03d75c9d04c6009e506517ee2c41138bd11ea` | `ab_old/_ab/old_r1d_torque/v12_episode.npz` |
| R1D torque | v12_episode.json | `83f0e672aa276b05ef219a01c219d1981153f0f28418786558069c634766fb16` | `ab_old/_ab/old_r1d_torque/v12_episode.json` |
| R1D torque | r1d_episode.npz | `cfe1d2618d8c8c6506494861d479f4ac719ae1a93eed77966cfeb01b11c4038b` | `ab_old/_ab/old_r1d_torque/r1d_episode.npz` |
| R1D torque | r1d_episode.json | `42d8637946964e6f27732f34921caadb319b9cdeb61f5e36400f43681d464f40` | `ab_old/_ab/old_r1d_torque/r1d_episode.json` |
| R1D torque | run.log | `021533007afc035270f230d1d856269dd44a6b209e6e0fafa81d6d666946d5d0` | `ab_old/_ab/old_r1d_torque/run.log` |
| R1D torque | artifact_commit.json | `318b73473bf10ad515f5307405df5a8fc04fcb7c5d69644aecb9cf4bf66cd3f6` | `ab_old/_ab/old_r1d_torque/artifact_commit.json` |
| R1D position | v12_episode.npz | `e1021a922042aeafe93e2f2492924b0d454764736aba47010480a54262221aa6` | `ab_old/_ab/old_r1d_position/v12_episode.npz` |
| R1D position | v12_episode.json | `c181e9cfe83ce5847edeef8961089ad2b9808b2ecbfd5ca319e71089dcaa6bba` | `ab_old/_ab/old_r1d_position/v12_episode.json` |
| R1D position | r1d_episode.npz | `9c5270f82441381e34a3a0a167b0f376c9d0af9a9ea497771a233989a2fab774` | `ab_old/_ab/old_r1d_position/r1d_episode.npz` |
| R1D position | r1d_episode.json | `8daccb69124cb9f900161cedb3298548283cc6fae0516146b454590355bdd67a` | `ab_old/_ab/old_r1d_position/r1d_episode.json` |
| R1D position | run.log | `cbe5ee903e05abd9c76a708880553153ab15260d35d908ac90d351862b9fc519` | `ab_old/_ab/old_r1d_position/run.log` |
| R1D position | artifact_commit.json | `8cfd089c679fa22f0e85199f1a99806c051d6012fe1f51579413185a519e5cd7` | `ab_old/_ab/old_r1d_position/artifact_commit.json` |

旧侧事实（seed 42，`85914aa`）：RM65 torque hit_step 234 / active / face 1.4860053550252148 / total 300；RM65 position hit_step 231 / active / face 1.658692751219158 / total 300；R1D torque hit_step 259 / active / face 1.7893126535479662 / total 270 / status ok、failure null、mpc_done false；R1D position hit_step 255 / active / face 0.8411927735828576 / total 318。旧侧无 `/tmp` 清理问题（产物均在产物目录内）。

### 2.4 可用性/局限

- 全部四案例的 NPZ/JSON/traj 产物均在（不入库，但稳定根保留文件）；`wall time` 为同机单次离线观测，不作性能结论。
- 批次汇总 JSON 在稳定根 `ab_runner/`：`old_summary.json`（sha256 `24ac9716c1c457ff5c3a6ec7f26696fe73a2dc5633a50d707f147d9130aa5899`）与 `new_summary.json`（`1008361959e87c20acecd1e117a497ac19e4155c81fbda121b57a3df75f5bdb7`）；**`new_summary.json` 是 B3 时点数据，不是 `be0437b` R1 新侧**，不可用于报告 A/B 数值（逐案例产物已覆盖其信息）。旧侧数值以逐案例产物为准（`old_summary.json` 仅为批次汇总，不作证据）。
- A/B 结论边界：R1 新侧与 B3 新侧不可混比（R1 恢复 line_search/`Q_p/Q_v`/`x_current-p_schedule` 语义）；四案例输入 payload 哈希逐键一致。

## 3. R2 硬安全逐帧重建（产物身份 `be0437b`；重建脚本/证据身份 `77a1e60`；seed 42）

- 证据文件：`review-R2/evidence-probe.json`（sha256 `ff455af9d71752926fab27a48e14a8021a4696e6404d36707d7bb7282ff6ca1e`），生成脚本 `review-R2/evidence-probe.py`（`30738b198db123d95d32ddbeb6ed1a33198125e68b7c05fa2c3a3005439ec5bf`）。
- 方法：读取 `be0437b` 既有 episode 产物逐帧重建 TCP/接触事实；**不是新闭环复跑**。

| 证据行 | 产物位置（稳定根） | frames | max TCP（限值） | 几何/禁止接触 | 停止/状态 | 可用性 |
|---|---|---|---|---|---|---|
| R1D torque | `ab_new_r1fix/r1d/torque` | 268 | 1.7926812198273347（≤1.8） | 8 保护对、坏帧 0；`sampling_complete=true`、executed 267、observed forbidden 0、initial false | `safety_filter_stop`；safety_stop 1/emergency 1 | 产物在；采样完整性来自产物 `safety_evidence` |
| R1D position | `ab_new_r1fix/r1d/position` | 339 | 1.3711543026334945（≤1.8） | 8 保护对、坏帧 0；sampling_complete=true、executed 338、observed 0、initial false | failure null；stop 0/emergency 0 | 产物在 |
| RM65 torque | `ab_new_r1fix/rm65_torque` | 321 | 1.394342282005289（≤1.8） | max body world X=−0.22026557710702224 < −0.1（X 墙）；protected_pairs=0 | failure null | 产物在；**无 R1D 式禁止接触采样** |
| RM65 position | `ab_new_r1fix/rm65_position` | 322 | 0.8253904650261833（≤1.8） | 同上 | failure null | 产物在；**无 R1D 式禁止接触采样** |
| reference episode（R2 probe 独立运行） | 原 `/tmp/objective-r2-evidence-reference/.../episode`（历史来源）；稳定副本 `r3fix/reference_episode/r2_original/episode/`；最终代码重跑登记 `r3fix/reference_episode/bootstrap0/episode` | 321 | 0.984262294927773（≤1.8） | max body world X=−0.22026557710702224；protected_pairs=0 | failure null | R2 原始副本已保全（31 文件逐文件 SHA256，`source_preserved=true`）；probe JSON 在；D1 受控读取成功；R3 重跑证据另登记于 `r3fix/reference_episode/bootstrap0/`（§4） |

局限：RM65 两模式与 reference 回合没有 R1D 显式禁止接触对观测，**只能写“TCP 限与 X 墙重建通过”，不得写成“已观测零次禁止接触”**。

## 4. 第二目标 reference episode（E12；R2 执行身份 `77a1e60`；R3 重跑身份 `a4a859c`；seed 42）

| 项 | 值/位置 | 可用性 |
|---|---|---|
| 回合配置 | RM65 torque、`far_plan_policy=optimize`、line_search、`total_steps=300`、seed 42 | 测试 `tests/test_reference_episode_objective.py`（仓库内） |
| 原始副本（R2 产物，身份 `77a1e60`） | 历史来源 `/tmp/objective-r2-evidence-reference/.../episode/`；稳定落点 `r3fix/reference_episode/r2_original/episode/` | 31 文件全部保全（`preservation-manifest.json` 逐文件 SHA256/bytes，清单记录 `source_preserved=true`；本 DSH 会话未直接访问历史 `/tmp` 路径）；D1 用公开 `load_episode_artifacts` 受控读取成功并复核 31/31 哈希；R2 读数另有 `review-R2/evidence-probe.json` 与脚本佐证 |
| 原始副本逐文件哈希（R3-E 复核记录） | `v12_episode.json` `cc95ff48599f789bfc2a644b8983b0afaa6dd1e773a15e18d59d5ef5934c54b4`；`v12_episode.npz` `e99fcee6d8e54fd898533d529ac647f13ceabbba88b75c24e7505e44af733227`；`artifact_commit.json` `a3ff9b319fa1d35217e1473c93e59b2974ddd74f5b19f5d865f7742c3c11da7f`；`snapshot/manifest.json` `88c46e087578fe2bd3e8270effc3739e10b8061e45c62174a33e8898e4f79bc0` | R3-E 复核哈希记录；副本已按用户批准记录管理保全且 D1 受控读取成功（见上/§9） |
| 最终代码确定性重跑（R3 补证，非 R2 临时副本） | 稳定根 `r3fix/reference_episode/bootstrap0/`（`episode/` + 目录级 `summary.json` + `manifest.json`；manifest 登记 33 个文件，目录共 34 个文件） | 在 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` 上以同一生产入口/同配置重跑：`summary.json` `0a3549266c8994f37d3f4dcc2bfe647d9e176c30110018b2f7ca9f5493c19e7d`、`manifest.json` `1ed9e50c36b2b22a09909870fd4e73f18272bdcbd2e27ac1a86fe28cae234bb5`、参考文件/输入快照 sha256 `7e3bf8afd57cb7f7de410459bf53b62205488f0aeaebc60eaffb81fc5889c205`（declared/raw/loaded/source 四方一致），manifest 33 项逐一校验 0 不一致。回合事实与 R2 probe 一致：300 exec/13 accepted、passive step 238、face 0.28708008989842426、failure null、final_cost=分项和=7356.493193124864；重跑 `v12_episode.npz` sha256 `e99fcee6d8e54fd898533d529ac647f13ceabbba88b75c24e7505e44af733227` 与 R2 原记录逐字节一致（数学未变），`v12_episode.json` sha256 `ed96fbcbf012f8ab53a9836ee93b30d69ee549194fc14dabb661dbeaf7616c0c`（R3-E1 新增描述字段/身份导致变化） |
| R3-E1 证据身份（重跑） | `parameter_identity_hash=8c79a6d67faad51ae6f33541c4556c1e7d6a7e7f5c37f6810c55f5e5a1435b50`；`instance_identity_hash=538910aaf4b6dcab78ef09d767e55800bafe54ebdc5a257b194030848578545f`；running 项 effective_definition：formula=`0.5*Qr*Σ||q_k−q_ref_k||²`、window_shape `[20,6]`、horizon 19、weight 5.0、window_sha256 `3dc463a76fc170607c07b104c3cb531362ce7d6e10c1a34e0c0f370aeae08ce8`、analytic/analytic；terminal 项同族（权重 2.0）；`all_reference_terms_declared=true` | R3-E1 仅新增/更新描述字段与身份声明，数学与成本数值未变（final_cost、帧数、accepted/passive 逐项与 R2 probe 相同；npz 字节一致） |
| 关键事实 | 300 exec / 13 accepted；first contact step 238、`physical_hit_type=passive`、face_speed 0.28708008989842426；total=safe=300、mpc_done=true、failure null、emergency 0；backend cpp；final_cost=7356.493193124864、final_breakdown_sum 同值 | probe JSON：`review-R2/evidence-probe.json`（sha256 同上） |
| reference 内容 | sha256 `7e3bf8afd57cb7f7de410459bf53b62205488f0aeaebc60eaffb81fc5889c205`；同一内容文件可查于 `r1fix/final_logs/r1_ref_probe.yaml`（sha256 相同，38534 bytes）及重跑登记的 `joint_reference.yaml`/`episode/snapshot/files/inputs/joint_reference.bin` | 内容可查；R2 原始副本已保全且受控读取成功（见上） |
| `cost_breakdown` | 兼容字段已映射末分项、非空；`initial/final_cost_breakdown` 非空且 `sum(final breakdown)==final_cost==evaluate` | E12/R1-E2 证据；冒烟测试 `tests/test_reference_optimize_smoke.py` |

**D1 文档收尾（2026-12-01）**：上述原始副本已由 Codex 执行环境无覆盖保全到稳定根 `r3fix/reference_episode/r2_original/episode/`（31 文件，`preservation-manifest.json` 逐文件 SHA256/bytes，清单记录 `source_preserved=true`；本 DSH 会话未直接访问历史 `/tmp` 路径），并用公开 `load_episode_artifacts` 受控读取成功、31/31 文件哈希复核一致（工作区只读沙箱下读锁创建首次被拒，经一次性 danger-full-access 重试成功，锁已清理）；原 `/tmp` 路径作为历史来源，稳定路径为当前可用落点。`bootstrap0`（身份 `a4a859c`）是最终代码上的另一份确定性重跑证据，与本原始副本分开登记、不得混写。

## 5. 左右 stage3 确定性（R1-V2；身份 `be0437b`；seed 42）

| 项 | 右 stage3 | 左 stage3 |
|---|---|---|
| scenario 配置 | `configs/scenarios/r1d_stage3_reachable.yaml` sha256 `19630a32bed68c1ff367664e2d71e6b8d0903eb781dc46d73940479b6518318e` | `configs/scenarios/r1d_stage3_left_reachable.yaml` sha256 `7eb68b98577124aebd3c350b426e90abd97a43facc63c816e8ecf009e4708020` |
| profile | `configs/robots/r1d_right.yaml` sha256 `b72796f0cac0f0e3339538486f1eafb84b35bbbf23bda22c21e38e29b1626c42` | `configs/robots/r1d_left.yaml` sha256 `1f8480107bb08c04ca8c3ace5cb2f2b0a6a315dd9c84fcaed71516c38ae6ce71` |
| runtime | `configs/robots/r1d_sim_runtime_right.yaml` sha256 `83618783580a71473d54d1725009c3783d98fa1b5a17297a19a48749b3b4536e` | `configs/robots/r1d_sim_runtime_left.yaml` sha256 `9c84b5ed0f0f88b461f8693070cfa92d5d0e25725096e90d9399614a8f23642a` |
| task | `configs/r1d_sim_right.yaml` sha256 `f934eac097cfdc4e3d7f08dfb4600dd790169486fed9268f8ac98a64e5c6aa70` | `configs/r1d_sim_left.yaml` sha256 `2c95ff1645e98a54c9b1f78a9ae4a51004ab97bce92961fb64a3761315df7268` |
| 3 次结果 | active hit 210、face 1.4978239726890716、total 222、max_tcp 1.794774460408799<1.8、8 保护对 0 帧、failure null、3 次 JSON+NPZ 逐位一致 | active hit 92、face 0.7104595953322128、total 101、max_tcp 0.9535461999872811<1.2、8 保护对 0 帧、failure null、3 次逐位一致 |
| 聚合证据 | `r1fix/final_logs/v2_safety_check.json` sha256 `07f1ee14b12d739a10eb328eeb2148691b960f8503b076b285b8987df19c23bd`；脚本 `r1fix/v2_safety_check.py` sha256 `d33e5cd58657c70805751fcb337a061ed073c5b58ae048d94426234b6ae9776b`；日志 `v2_safety_check.log` sha256 `0a809a0b89bd180d039485c6d0e000b1fc7049a55cc6cea0c7fd49c3b3d8eeaf` | 同左（同一聚合文件双侧） |
| 原始六回合文件 | `unavailable`（runner `TemporaryDirectory` 已清理）；运行期 input_sha256/输出 NPZ 未保留 | 同左 |

## 6. 全量/静态验证证据

| 证据 | 身份 | 结果 | SHA256 | 稳定位置 | 可用性 |
|---|---|---|---|---|---|
| R3 最终全量 pytest | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` | `6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1` | `bfefdbc8a664c113e415b6f70e4031bab5112875fac23fcb718d9f0518870bb0` | `r3fix/logs/pytest_full_r3.txt` | 在 |
| R3 最终 `--lf` 复现 | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` | `6 failed / 108 deselected / 54.84s / EXIT=1` | `e9969dfe54c9f2ac805dbdefccc054123642de7531ca6c2537cced64acba9fdd` | `r3fix/logs/pytest_lastfailed_r3.txt` | 在 |
| R3 最终 ruff | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` | `1969→1920（按 (relative_file,code,message) 多重集 new-only=0/removed=49）` | `2ea19836480b5b4489c4c7b3df40eff05b307b5c62b9b693f2e6263086b1f868` | `r3fix/logs/ruff_r3_head.json` | 在 |
| R3 最终 mypy | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` | `224→195（按 (relative_file,message) 多重集 new-only=0/removed=29）` | `f02b95b8424a766d9343b3d72c19270d81b734fc96ea2dab7068df148f9cc8e7` | `r3fix/logs/mypy_r3_head.txt` | 在 |
| R3 定向回归 | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` | `225 passed / 4.21s / EXIT=0` | `d5aa22dd94988e60d4e5d3e62d64537fe2733d9bf8dac0cbdb097c1353b9d932` | `r3fix/logs/targeted_r3.txt` | 在 |
| R3 RED 证据 | `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a`（旧实现临时回填） | M1/M2 反例复现 + 3 failed/5.36s | `c8f17cb1e27f944354e50cc436eadcb225b95761db058795b34c1fe6ad39bad4` / `83b74c9f72879e1910407fff39d1abc6ac4d93c0d385308022fc39ca4fe56673` | `r3fix/logs/red_probe_old.txt` / `red_pytest.log` | 在 |
| R2 历史全量 pytest | `5153555086a4ef2acb69cb7d6eea102c8d49dc37` | `6 failed / 6503 passed / 9 skipped / 1323 warnings / 892.93s / EXIT=1` | `dbe4d57dfe4446ce0e27a8ac2edb4ad12e7f24c9ee092e16d043650af58b4ce6` | `r2fix/final_logs/pytest_full_r2.txt` | 在 |
| R2 历史 `--lf` 复现 | `5153555086a4ef2acb69cb7d6eea102c8d49dc37` | `6 failed / 108 deselected / 55.75s / EXIT=1` | `d29a701eec6387befa104a5bbf7219879cb4aa1c4c20d48f0af186f8da6b95d6` | `r2fix/final_logs/pytest_lastfailed_r2.txt` | 在 |
| R2 历史 ruff | `5153555086a4ef2acb69cb7d6eea102c8d49dc37` | `1969→1920（按 (relative_file,code,message) 多重集 new-only=0/removed=49）` | `2ea19836480b5b4489c4c7b3df40eff05b307b5c62b9b693f2e6263086b1f868` | `r2fix/final_logs/ruff_final_all.json` | 在 |
| R2 历史 mypy | `5153555086a4ef2acb69cb7d6eea102c8d49dc37` | `224→195（按 (relative_file,message) 多重集 new-only=0/removed=29）` | `46f4c91dd6c1af8d695254ec7ba5cddcdf15eb5719cb63ad32dc362e78a54acd` | `r2fix/final_logs/mypy_r2_final.txt` | 在 |
| R2 历史构建 | `5153555086a4ef2acb69cb7d6eea102c8d49dc37` | `build_ext --inplace --force EXIT=0` | `d2e57c7fe5ca8759ad9438e41bc324d0643bdde18d69aee7264f31af097459fb` | `r2fix/final_logs/build_ext_r2_final.txt` | 在 |
| R2 历史定向回归 | `5153555086a4ef2acb69cb7d6eea102c8d49dc37` | `445 passed / 11.80s / EXIT=0` | `c2b475e52e51473f86fbd7ebab3944e7f7f5fe314e3bccb6d17ec611707f70ed` | `r2fix/final_logs/targeted_r2_lead2.txt` | 在 |
| R2 全量 pytest（`tests/ -q -rs`，EXIT=1） | `77a1e60` | 6 failed / 6476 passed / 9 skipped / 1324 warnings / 937.34s | `2f5e0b4f21d5972b8fbd62f8b948de468fdaaba45fb541b31b4e6ee5d87fcc16` | `review-R2/pytest-full.txt` | 在 |
| R2 运行元数据 | `77a1e60` | build EXIT=0；pytest EXIT=1；start 2026-11-30T19:17:06Z/end 19:32:44Z | `ea4774d932dee918ded27d6542f9372449071667b42ba8fa9e3450dbbdbd2f9a` | `review-R2/verification.json` | 在 |
| R2 失败清单 | `77a1e60` | 6 条 B 类逐 ID（同报告 §3.1） | `62e292140f9bb15752d4d49c8fded3ac66f67d409b172e9229f1909681bc4b78` | `review-R2/failures.json` | 在 |
| R1 全量（最终） | `be0437b` | 6 failed / 6476 passed / 9 skipped / 1323 warnings / 875.44s | `c7f089182fc33e6bf81c35d1b077c6d78d00bca480266c005edc4648726830ff` | `r1fix/final_logs/pytest_full_final2.txt` | 在 |
| R1 `--lf` 复现 | `be0437b` | 同 6 条（53.03s） | `77ae0943f3e1f1832d68eed7e4aa293b0fc8f581d0b4025ec46086012da68456` | `r1fix/final_logs/pytest_lastfailed_final.txt` | 在 |
| R1 全量（首跑，620bc01） | `620bc01` | 7 failed / 6474 passed / 9 skipped / 1323 warnings / 876.81s（1 条已修） | `c60f86fdff067b7d95b29a263259b5e839363d0b75b7e23ad023a0bf20067616` | `r1fix/final_logs/pytest_full_final.txt` | 在（历史） |
| R1 mypy 最终 | `be0437b` | 224→195，new-only=0，removed=29 | `6e379ca33479979c9b7770aa456194a6b58c8872b422ff998e78305880724cf5` | `r1fix/final_logs/mypy_final4.txt` | 在 |
| R2 mypy head | `77a1e60` | new-only=0 | `6e379ca33479979c9b7770aa456194a6b58c8872b422ff998e78305880724cf5` | `review-R2/mypy-head.txt` | 在（与 R1 同内容） |
| R2 ruff head | `77a1e60` | 相对 `8f94562` 新增 3 条（R2-V1 已修） | `701b2a06b30593957a8d8d983c8924c2665e1791483a87dd50e4175255083518` | `review-R2/ruff-head.json` | 在 |
| R2 静态对照 | `77a1e60` | 基线/最终 ruff+mypy 对照汇总 | `ddb942483a718ab258ed042c8102f36a34a840cce8478b4bd7242490804d8a2f` | `review-R2/static-comparison.json` | 在 |
| R2 基点 skip 对照 | `8f94562` | 9 skipped / 183 deselected / EXIT=0（逐 ID 与最终一致） | cmd `44ab9796d18ef9378fd720748865b848146096522a6f2fb840c201e1d15aa8b8`；结果 `491760d4cdbfc2cfce50b816ae8f839fe72a5c7d47294900db64f3ed108d068a` | `review-R2/baseline-skipped-command.json`、`review-R2/baseline-skipped.txt` | 在 |
| R2 保护检查 | `77a1e60` | 受保护路径核验通过（`protection-check.json`） | `fa9884260272871d1a93972fe90daac45e026ab34848303af53f1b4afb7b23fb` | `review-R2/protection-check.json` | 在 |

说明：最终受测全量实测为 `6 failed / 6526 passed / 9 skipped / 1323 warnings / 762.42s / EXIT=1`（R3 稳定日志 `r3fix/logs/pytest_full_r3.txt`）；R2 历史全量 `6 failed / 6503 passed / 9 skipped / 892.93s / EXIT=1`（`r2fix/final_logs/pytest_full_r2.txt`）；两者 6 条 failed 逐 ID 一致且均为 B 类旧冻结差异；9 skipped 是环境/平台能力（SDK、GL、xelatex、旧 paper 统计 JSON、Windows 语义），与基点对照一致。mypy 计数口径：`removed=29` 为 `(relative_file,message)` 多重集 occurrence 差（224−195）；旧回执 `removed=8` 是去重后的诊断类型数，已被 R2/R3 精确比较纠正，不得与 29 混用。最终验证日志存在性/SHA256 核验命令见报告 §9。

## 7. R2 审查证据与审查记录

### 7.1 只读证据副本（稳定根 `review-R2/`，来自 `/data/.../evidence/R2`）

| 文件 | SHA256 | 用途 |
|---|---|---|
| `evidence-probe.json` | `ff455af9d71752926fab27a48e14a8021a4696e6404d36707d7bb7282ff6ca1e` | 硬安全逐帧重建、reference episode 事实、实例身份反例（R2-E1） |
| `evidence-probe.py` | `30738b198db123d95d32ddbeb6ed1a33198125e68b7c05fa2c3a3005439ec5bf` | 生成脚本 |
| `pytest-full.txt` | `2f5e0b4f21d5972b8fbd62f8b948de468fdaaba45fb541b31b4e6ee5d87fcc16` | R2 全量日志 |
| `verification.json` | `ea4774d932dee918ded27d6542f9372449071667b42ba8fa9e3450dbbdbd2f9a` | 运行身份/时间/退出码 |
| `failures.json` | `62e292140f9bb15752d4d49c8fded3ac66f67d409b172e9229f1909681bc4b78` | 6 失败逐 ID |
| `math-probe.jsonl` | `94aa3e22b9ec32d96ae27bcca71a7392fc72841cdf502ff0e63a95f4b5cb8ee4` | R2-M1/M2/M3 数学反例/复核记录 |
| `math-probe.py` | `679dd4a6bf67d91484fd41facafcec2d3ed8175899da6a1cbcbfbfdb468be76a` | 数学探针脚本 |
| `static-comparison.json` | `ddb942483a718ab258ed042c8102f36a34a840cce8478b4bd7242490804d8a2f` | 静态对照 |
| `ruff-head.json` | `701b2a06b30593957a8d8d983c8924c2665e1791483a87dd50e4175255083518` | ruff 明细 |
| `mypy-head.txt` | `6e379ca33479979c9b7770aa456194a6b58c8872b422ff998e78305880724cf5` | mypy 明细 |
| `baseline-skipped-command.json` | `44ab9796d18ef9378fd720748865b848146096522a6f2fb840c201e1d15aa8b8` | 基点 skip 对照命令 |
| `baseline-skipped.txt` | `491760d4cdbfc2cfce50b816ae8f839fe72a5c7d47294900db64f3ed108d068a` | 基点 skip 结果 |
| `protection-check.json` | `fa9884260272871d1a93972fe90daac45e026ab34848303af53f1b4afb7b23fb` | 受保护路径检查 |
| `build.txt` | `c90a2798c263c7c1413cf369a07541ffb08da0165960a3bc05b8b2978d08bb82` | 构建记录 |

### 7.2 R2 实例身份反例（R2-E1，历史 `77a1e60`；本批已修复）

- qdot 有效阈值：`qdot_max=1.0` 与 `qdot_max=2.0` 的同一 `QdotLimitTerm`（qdot 阈值项）成本 120→30，但实例 hash 相同 `bac732e3eaf2a75a0f582417494dd3b135c97c96635e708dfd8d497f8558eff6`（漏 `ratio*qdot_max`）；证据 `review-R2/evidence-probe.json`。
- ControlDifference 各向异性权重：对角 `[1,2]` vs `[2,3]` 成本 8→10，但实例 hash 相同 `d3b7fb7bb1410ab98a324a0fda3e2a68d7d30584dec4a1afd8386abed7caaf9a`（漏权重/导数方法声明）；证据同上。
- 本批 R2-E1 修复后，实例身份应区分上述差异；实现/回执见任务记录 `reports/R2-fix-handover.md`，专项测试 `tests/test_objective_reporting.py`。

### 7.3 审查记录（任务记录根，只读；随归档搬移，非交付物稳定证据根）

| 文件 | SHA256 |
|---|---|
| `reviews/R2-main.md` | `d2b4686e489a91a75a963f6cdd9bd8eb5bb51fe1c74db552fac9498034d0b8a2` |
| `reviews/R2-evidence.md` | `61ca13cce0f15959f6cd9102b47c26054700aa7962157e9adf8513469f8bf453` |
| `reviews/R2-math.md` | `4cca3a3192e69cfaaf7f50586d0ca218812dc9a069b1ad2cfec3fcec30db2af9` |
| `reviews/R2-architecture.md` | `2cddae9277001efab1a60c29dcaf1f307e8105ac0fdc9956875ab0d66058576e` |
| `review.md` | `4d9ac60e5da983d1e2236719f604e1c55e64612918f70f2c5ffecf53983f12c0` |
| `dispatch-R2-fix.md` | `0887fe3d594f8c19a7244fdaa78c9a95c929df502c205130d3c4d256283430aa` |

## 8. 批次历史记录与迁移映射

| 历史原位置（迁移来源） | 稳定位置/去向 | 说明 |
|---|---|---|
| `_b3work/r1fix/` | `r1fix/`（同相对路径） | R1 返修证据（`final_logs/`、`v2_safety_check.py/json` 等） |
| `_b3work/ab_new_r1fix/` | `ab_new_r1fix/` | 四案例新侧产物 |
| `_b3work/ab_old/_ab/` | `ab_old/_ab/` | 四案例旧侧产物 |
| `_b3work/ab_runner/` | `ab_runner/`（同相对路径） | 批次汇总 JSON：`old_summary.json`（sha256 `24ac9716c1c457ff5c3a6ec7f26696fe73a2dc5633a50d707f147d9130aa5899`）、`new_summary.json`（`1008361959e87c20acecd1e117a497ac19e4155c81fbda121b57a3df75f5bdb7`）；后者为 B3 时点，不可作 R1 A/B 证据 |
| `_b3work/logs/`、`_b3work/bisect_*` | `logs/`、`bisect_*`（已整体迁移，同相对路径） | 构建/早期批次/bisect 日志；迁移后按稳定根相对路径可查 |
| `_b3work/cpp_probe/`、`_b3work/t9_inventory/`、`_b3work/t8_recon/` 等 | 未单独迁移（历史原始记录） | 只读历史记录；报告不以其为稳定证据；重跑指引须按本表迁移映射重定位路径 |
| `/data/.../evidence/R2/` | `review-R2/`（只读副本） | R2 审查证据（§7.1） |
| `/data/.../reports/*.md`、`reviews/*.md`、`review.md` | 任务记录根（随归档搬移） | 只读批次记录，非交付物稳定证据根 |
| `_b3work/r2fix/report/`（本报告 owner 日志） | `r2fix/report/` | 本批报告改写/索引核对日志（轻量） |

## 9. 已知 unavailable / 局限汇总

1. **左右 stage3 六回合原始文件**：runner `TemporaryDirectory` 已清理 → `unavailable`；只有 `v2_safety_check.py` 脚本与 `v2_safety_check.json` 聚合 JSON 可查。
2. **reference episode 原始产物**：原 `/tmp/objective-r2-evidence-reference/...` 为历史来源；Codex 已在执行环境将 `episode/` 全部 31 个文件无覆盖保全到稳定根 `r3fix/reference_episode/r2_original/episode/`（`preservation-manifest.json` 逐文件 SHA256/bytes，记录 `source_preserved=true`；本 DSH 会话未直接访问历史 `/tmp` 路径），本次 D1 用公开 `load_episode_artifacts` 受控读取成功并复核 31/31 文件哈希；R2 读数另有 `review-R2/evidence-probe.json` 与脚本佐证，reference 源内容哈希对应文件在 `r1fix/final_logs/r1_ref_probe.yaml`；R3 已在最终代码 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a` 上确定性重跑并登记到 `r3fix/reference_episode/bootstrap0/`（33 个 manifest 登记文件、`summary.json`/`manifest.json` 哈希与逐文件校验见 §4），不得与 R2 原始副本混写。
3. **RM65 禁止接触采样**：RM65 无 R1D 式显式 `safety_evidence` 采样 → 不写“观测零次禁止接触”；只写 TCP 限与 X 墙重建结论。
4. **任务记录根路径**：`/data/.../objective-refactor-v1/{reports,reviews,evidence}/` 随任务归档搬移，不作为长期稳定证据位置；报告与本索引不把数值结论指向该根。
5. **原始日志/NPZ 不入库**：本索引只记录哈希与稳定位置；文件本身保留在稳定 artefact 根（NPZ/JSON，以及已整体迁移的 `logs/`、`bisect_*`），不纳入 git。
6. **历史身份边界**：四案例 A/B、左右 stage3、R2 硬安全重建均属历史身份 `be0437b`（+`77a1e60` 重建）；本批未在最终受测提交上重跑四案例，不声称新提交重跑过 A/B。最终受测结论以 R3 `a4a859cc8dfaf93d8872f6b55dad5df3ee81801a/ca35069ff989488128b35b79b64911efc81747aa/6 failed / 6526 passed / 9 skipped / 762.42s / EXIT=1/ruff 1969→1920（new-only=0/removed=49）/mypy 224→195（new-only=0/removed=29）` 为准；R2 `5153555` 的 6 failed/6503 passed/892.93s 为历史核验数值。
