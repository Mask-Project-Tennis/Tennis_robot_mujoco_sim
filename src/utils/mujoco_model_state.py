"""MuJoCo 模型派生常量刷新工具。

用途
----
MuJoCo 的 ``MjModel`` 中存在一类“派生常量”（``body_subtreemass``、
``dof_M0``、``body_invweight0``、``dof_invweight0`` 等），它们由
``body_mass``/``body_inertia``/``dof_armature`` 等模型参数在模型编译时
（或显式调用 ``mj_setConst`` 时）一次性计算得出。代码在运行时直接修改
上述参数（例如 P3 物理失配覆盖、armature/阻尼估计注入）后，派生常量不会
自动更新，导致 MuJoCo 实际动力学与“声明参数”不一致。本模块提供唯一入口
:func:`refresh_model_constants`，供参数修改完成后显式刷新派生常量。

契约
----
* **不动调用方 live data**：只接收 ``model``；函数内部自行创建一个独立的
  scratch ``MjData`` 交给 ``mj_setConst``。不接收、不读取、也不重置调用方
  的 live ``MjData``（``qpos``/``qvel``/``time``/``ctrl``/``qfrc_applied``/
  ``qacc_warmstart`` 等均保持原样）。
* **不推进物理步**：刷新只更新 ``MjModel`` 的派生常量，不执行
  ``mj_step``/``mj_forward``；``mj_setConst`` 使用并更新函数内部新建的独立
  scratch ``MjData``，不读取/不修改调用方的 live data，模型派生常量原地更新；
  live data 仍需通过常规的 reset/forward 在正常使用前更新。
* **幂等且无缓存**：重复调用结果不漂移；scratch ``MjData`` 即用即弃，
  模块不长期持有、不做模块级缓存，也不重建模型。
* **导入无副作用**：导入本模块不创建模型、不加载 XML、不启动仿真、
  不写文件。
"""

from __future__ import annotations

import mujoco

__all__ = ["refresh_model_constants"]


def refresh_model_constants(model: mujoco.MjModel) -> None:
    """刷新 ``MjModel`` 的派生常量，使其与当前模型参数一致。

    在直接修改 ``body_mass``/``body_inertia``/``dof_armature`` 等模型参数后
    调用本函数，MuJoCo 会按当前参数重新计算 ``body_subtreemass``/
    ``dof_M0``/``body_invweight0``/``dof_invweight0`` 等派生常量。

    实现上使用函数内部新建的独立 scratch ``MjData`` 调用 ``mj_setConst``：

    * 不接触调用方的 live data（不读、不写、不 reset，也不污染
      ``qacc_warmstart``）；
    * 不推进物理步；``mj_setConst`` 只更新函数内部新建的 scratch
      ``MjData``，不更新调用方的 live ``MjData``；
    * 不修改质量/惯量/armature 等可调参数，只原地写 ``model`` 的常量字段。

    Args:
        model: 需要刷新派生常量的 MuJoCo 模型。函数原地写 ``model`` 的
            派生常量字段并返回 ``None``。

    Returns:
        None: 刷新结果直接写回传入的 ``model``。

    Raises:
        mujoco.FatalError: 模型非法时由底层 ``mj_setConst`` 抛出；
            本函数不捕获、不吞掉底层异常。
    """
    scratch = mujoco.MjData(model)
    mujoco.mj_setConst(model, scratch)
