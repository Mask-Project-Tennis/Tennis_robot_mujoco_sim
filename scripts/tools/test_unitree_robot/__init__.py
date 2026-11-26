"""宇树 R1D 分级验收命令行工具包（scripts/tools/test_unitree_robot）。

本包内每个脚本对应一个分项验收，均可独立运行目录下的脚本文件：

- ``01_sdk_offline.py``：离线检查已安装 SDK 是否可用（不建 DDS 通道、不连硬件）。
- ``02_read_only.py``：只读验收（不取得控制权、不发布）。
- ``03_control_hold.py``：取得控制权后保持实测姿态（需显式使能与操作员确认）。
- ``04_point_to_point.py``：基于实测姿态 + 冻结增量的受限平滑点对点。
- ``05_stop_exit.py``：停止序列与退出路径的反馈确认。

驱动与生命周期逻辑不在包内实现，统一委托 ``src.real.r1d`` 库层；
公共参数/加载/目录/退出码见 ``_common.py``。本包不提供“一键跑全部硬件项”入口。
"""

from __future__ import annotations

__all__: list[str] = []
