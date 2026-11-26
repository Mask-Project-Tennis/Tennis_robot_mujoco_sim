"""真实部署模块（真机边界层）。

按机体划分子包，两套实现互不依赖，通用层不反向依赖任一机体包：

- :mod:`src.real.rm65`：RM-65B 双臂真机实现（配置、机器人接口、运行器、安全检查、
  轨迹录制/重放等）；
- :mod:`src.real.r1d`：R1-A7-D 单臂真机实现（配置、映射、传输、驱动与诊断），
  诊断实现位于 :mod:`src.real.r1d.diagnostics`；
- 顶层通用模块（``adaptive_timer``、``ball_sensor``、``ball_perceiver``、
  ``perception_adapter``、``resample_strategy``、``robot_arm_protocol``）由两个机体共用。

旧模块路径（``src.real.<name>``、``src.real.r1d_*``、``src.real.unitree_r1d_interface``、
``src.real.diagnostics``）保留为薄兼容 facade：只做同一对象转发（``is`` 相同），
不承载第二份实现；新代码请直接 import 对应子包。本包 ``__init__`` 不聚合导入任何
子包或实现模块，避免导入期加载实现、初始化 SDK 通道或产生其它副作用。
"""
