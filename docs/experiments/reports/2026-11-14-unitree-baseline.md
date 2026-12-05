# 阶段 0：RM65 基线与宇树资源核实

> 2026-11-28 迁入核验：历史提交及三个配置/模型 blob 的 SHA256 已与本地 Git 对象核对一致；原始 Windows 日志、NPZ 与环境证据未随仓库分发，下面测试数量、命中和一致性数字未在本次逐项复核，不代表当前复测。D2 资料属于早期型号核查，不能作为 R1-A7-D 当前硬件协议依据。
日期：2026-11-14（Asia/Shanghai）
状态：本地基线与公开资料核查完成；交付硬件兼容性仍待核实。阶段 1–3 可继续，真机阶段 4/6 尚不能视为具备全部前置条件。

## 执行边界与决策记录
- 只执行阶段 0。未修改业务源码、安装依赖、编译扩展或发送任何硬件命令。
- Ruling：沿用当前 checkout 记录基线，不创建工作树、不提交代码；本次是只读检查、现有测试与报告生成，不是功能实施。代价：后续运行须对照本报告提交和配置校验值。
- Ruling：不修复现有 C++/Python ABI 不匹配；使用系统自动选择的 Python 回退，保留真实环境基线。代价：本次耗时不能与 C++ 论文性能直接比较。
- Ruling：阶段 0 不做红绿测试或全量论文批量实验；运行相关现有测试和固定案例重复验证。代价：未覆盖测试与统计性能均不作保证。

## 代码与环境
- 根目录：F:\刀客塔\研究\网球机器人\工程\Code\Sim
- 分支 main，提交 99b975ed7726f7685bb388040d382f6e5a1f105a。
- 开始与测试结束的 git status 均仅见原有未跟踪文件“文献整理.lnk”，未改动它。
- 解释器：C:\Users\Nothing\.conda\envs\mujoco_tennis\python.exe
- Python 3.11.15，Windows 10 build 19045；NumPy 2.4.6，SciPy 1.17.1，MuJoCo 3.9.0，pytest 9.0.3。
- 现有 src/cpp/iLQR_Core.cp313-win_amd64.pyd 与 Python 3.11 不匹配；直接导入失败，仿真日志明确回退纯 Python。
- PowerShell 启动有 anaconda-cloud-auth / typing_extensions.Sentinel 警告；直接调用专用解释器可运行测试，不改环境。
- 阶段计划位于 git 忽略路径（git check-ignore 已确认）；报告与证据保存不等于已经纳入版本控制。
- 配置/模型 SHA256：
  - configs/default.yaml：1003732A5B7142FE86BCEBB8D33CC971B6FA51077A77550AE041D72816191659
  - configs/real_robot.yaml：3172E18BD2ED7EA87C9F6D3BC89E9A2C707DDE2AAA17210C8E3C1BBBA86014C8
  - src/robot/rm65_model.xml：263430ED359B6280FE9A9CAD6390BCACEED7B29EE082F7DD6E1C6500D1B1315C

## 测试结果
在仓库根目录运行（下文 $py 指上述解释器）：
```powershell
& $py -m pytest tests/test_robot_interface.py tests/test_real_runner.py tests/test_fake_robot.py tests/test_planning_env.py tests/test_replay.py tests/test_actuator_modes.py tests/test_kinematics.py -q
```
结果：93 passed, 2 skipped, 1 warning，20.27 s。
跳过与未编译/不可导入的 C++ 扩展有关；warning 为未注册 pytest.mark.slow。没有修复这些既有问题。真机接口测试使用 Mock/FakeRobot，不代表 RM65 实机验证。

## 固定种子仿真
```powershell
$env:PYTHONUTF8='1'
& $py scripts/rm65_mpc_v12.py --serve-box --ball-speed 7 --seed 42 --no-plot --dump-trajectory <输出路径>/rm65_seed42.npz
```
同命令运行两次（第二次使用不同输出文件名）。均采用默认力矩模式、ablation=full、无 viewer，非实时运行。有效运行日志给出 horizon=120、iter=10、first_plan_iters=30、replan_interval=20、near_plan_iters=5；仿真 dt=0.005 s、TCP 上限配置 1.8 m/s。

| 指标 | 第一次 | 第二次 |
|---|---:|---:|
| 击球类型 | active | active |
| 击球位置误差 m | 0.022551 | 0.022551 |
| 速度误差 m/s | 1.980156 | 1.980156 |
| 击球时间误差 ms | 15.0 | 15.0 |
| 拍面击球速度 m/s | 1.001 | 1.001 |
| 出球速度 m/s | 5.665 | 5.665 |
| 首次规划 ms | 2790.2 | 2712.6 |

第一次日志报告 MPC 墙钟 3.16 s，保存 320 步轨迹，规划跟踪误差 0.0472 m。这只是固定场景回归点，不是实时性能通过，也不是统计命中率。默认力矩轨迹不得直接当位置命令回放真机。

## 官方 D2 资源基线
固定仓库提交：8d505a8c511f2a8dd401bd4c410e37121b1bfd17（git ls-remote 获取）。
来源：https://github.com/unitreerobotics/D2-Arm/tree/8d505a8c511f2a8dd401bd4c410e37121b1bfd17
已读取并保存：README.md、sdk/examples/05_expert_mit.py、07_servoj.py、urdf/urdf/D2_URDF.urdf。
- README 描述 Linux manylinux2014 x86_64/aarch64 wheel，CPython 3.10–3.12，推荐 Ubuntu 22.04；未发现据此可直接使用 Windows 的依据。本机仅验证仿真，不安装该 SDK。
- 支持 UDP/USB 串口、显式使能、状态反馈、movej、ServoJ、MIT；一个控制客户端。
- ServoJ 示例明确段间不保证速度连续、新目标覆盖旧目标。MIT 示例建议 10–500 Hz，0..6 对应 J1..J7，第八通道是夹爪；不自动注入重力补偿。
- URDF 七个 revolute joint_1..joint_7，joint_8 固定。关节位置范围（rad）：
  J1 [-2.7227,2.7227]；J2 [0,3.4034]；J3 [-2.7925,2.7925]；J4 [-3.1416,0]；J5 [-1.7802,1.7802]；J6 [-1.5097,1.5097]；J7 [-1.5708,1.5708]。
- 七个关节 velocity/effort 全为 0；不能当真实速度/力矩能力使用，也不能擅自填成无限。实际约束需要交付资料或厂商确认。
- 以上是公开交付资源的事实，不是用户这台整机的实测结果。SDK 索引与 URDF 数字命名相符仍需逐关节实测方向、零位及侧别。
- GitHub API 遇到匿名限流；改用 git ls-remote 固定版本。README 所链接的 docs/D2 SDK API参考.md 在该提交的 raw 下载返回 404；sdk/README.md 也不存在。未将未读到的 API 文档作为已核实依据。SDK 具体 wheel 版本号、固件兼容性尚未冻结。

## 升降线索：比原计划更明确，但仍非真机验证
官方 unitree_ros 列出 R1-A7-D / r1d_description，不能自动等同于用户描述的 R1-A-D + D2。
官方 unitree_sim_isaaclab 的 tools/r1d_keyboard_teleop.py 提供仿真 R1-D 升降：rt/cmd_vel 的 linear.z 为归一化 [-1,1] 升降命令，rt/height_state 的 z 为 mm；另有 rt/height_alarm。它明确是 simulated R1-D 示例。
来源：https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/main/tools/r1d_keyboard_teleop.py
核查时 main SHA：af914d60961be84379fa7e3aee38f7046adba563；下载内容保存于证据目录（该文件通过 main 获取）。
结论：阶段 6 有可追踪候选接口；具体消息/权限、实机型号匹配、行程、停止及断流语义尚未核实，不直接照抄发命令。

## 未完成的外部依赖与影响
1. 交付型号、击球侧、固件和 D2 独立 SDK 是否适用：阻塞实际驱动定型，不阻塞配置与仿真准备。
2. 真实速度/力矩限制、控制频率、停止和失联行为：阻塞真机运动验收。
3. Linux 部署主机和 SDK wheel 版本：阻塞驱动安装验收。
4. 升降接口与实际高度标定：阻塞阶段 6 实机验收；已有候选公开接口。
5. 球拍尺寸/质量/安装变换及用户视觉：按已确认计划在后续阶段补齐。

## 论文对照
paper/sections/experiments.tex 记录 MuJoCo RM65、5 ms、7–15 m/s；results.tex 明确未声明硬件验证。本阶段没有新增论文实验结论或修改论文。

## 验收结论
本地基线可重复，相关测试未出现失败；公开资源已固定到提交并区分缺项。阶段 0 的可执行检查完成，交付硬件核实保留开放项，不能标成全硬件前置条件通过。建议下一步进入阶段 1；不提前修复 C++、迁移驱动或扩大为整机支持。

原始证据：本交付文件同级 stage0-evidence/（日志、两份轨迹、依赖列表、配置快照和资源摘取文件）。

本机证据绝对路径：C:\Users\Nothing\Documents\Codex\2026-11-14\new-chat\outputs\stage0-evidence（仓库报告副本不会自动包含该目录）。

补充验证：两份 NPZ 的全部非空数值数组（u、q_actual、timestamps、tcp_pos、ball_pos、init_q、init_q_left、dt、hit_step）最大绝对差均为 0；q_desired 在默认力矩模式为空，未据此声明位置回放可用。
