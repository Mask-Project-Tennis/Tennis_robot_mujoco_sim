"""R1-A7-D（Unitree R1D 单侧 7 自由度）机体子包。

本包收纳 R1D 真机边界层的全部实现：

- ``r1d_types``：帧/状态类型与取值校验；
- ``r1d_config``：硬件配置加载与校验；
- ``r1d_command_policy``：命令策略（模式/槽位/保持语义）；
- ``r1d_mapping``：关节映射；
- ``r1d_state_buffer``：状态缓冲（包序号/回绕/去重）；
- ``r1d_transport``：SDK 传输层（DDS 通道/组包/CRC）；
- ``r1d_factory``：真机接口装配工厂；
- ``r1d_diagnostics``：诊断集成流程（配置/执行器/采集/清理）；
- ``unitree_r1d_interface``：设备接口（生命周期/发布/调度）；
- ``diagnostics``：诊断纯数据子包（records / evaluation / writing）。

旧路径 ``src.real.r1d_*``、``src.real.unitree_r1d_interface`` 与
``src.real.diagnostics`` 保留为同对象兼容 facade；实现只在本包内，facade
不复制。本包 import 期不加载 SDK/MuJoCo、不启动线程、不建 DDS 通道、
不写文件。
"""
