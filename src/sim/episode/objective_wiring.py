"""回合准备阶段与统一目标（T6）/产物输入快照（T7）之间的接线。

本模块是 episode 层消费 ``src.ilqt.objectives`` 与 ``src.sim.artifacts`` 的
唯一适配点，职责保持为纯数据/协议转换：

* :func:`prepare_episode_objective`：在回合准备阶段调用默认工厂 **恰一次**，
  把配置层目标外壳 + 有效 settings + 声明输入冻结成 ``ObjectiveInputs``；
* :func:`objective_inputs_to_artifact_snapshots`：把 ``ObjectiveInputs.sources``
  投影为产物层的中性输入快照（只保留 role/sha256/raw_bytes/relative_path，
  **绝不携带加载时的源路径**）；
* :func:`input_snapshots_by_role`：把快照元组投影成写盘入口要求的
  ``Mapping[str, ArtifactInputSnapshot]``。

设计约束：

* 本模块不读配置文件、不写盘、不重新读取输入文件；配置事实由
  :mod:`src.sim.episode.preparation` 传入，输入字节只在工厂 ``prepare``
  内读取一次，之后整回合只用冻结快照。
* 目标工厂/目标类型在函数内惰性导入，避免 episode 包在导入期加载完整
  iLQT 目标栈（与既有惰性导入约定一致）。
* 转换 helper 不依赖 artifacts 的写盘实现：``relative_path`` 是本层的中性
  相对路径（``inputs/<role>.bin``），产物层写入时按自身清单格式重算。
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from src.sim.artifacts.types import ArtifactInputSnapshot

__all__ = [
    "input_snapshots_by_role",
    "objective_inputs_to_artifact_snapshots",
    "prepare_episode_objective",
    "resolve_objective_base_dir",
]

#: 解析目标 ``params.reference_path`` 相对路径时依次尝试的配置来源。
#: 这些字段在 :class:`src.sim.configuration.types.ResolvedV12Config` 中都是
#: ``Path | None``，且语义为**配置文件名**，故取 ``parent`` 作为基准目录。
_BASE_DIR_SOURCE_FIELDS = (
    "task_path",
    "runtime_path",
    "racket_path",
    "robot_profile_path",
)

#: 产物层输入快照在本层的中性相对路径前缀（写盘层会重算为
#: ``files/inputs/<role>.bin``；此处只表达“角色文件”身份，不含任何源路径）。
_SNAPSHOT_INPUTS_PREFIX = "inputs"


def resolve_objective_base_dir(config: Any) -> Path:
    """解析目标声明输入相对路径的基准目录。

    优先级：``task_path`` → ``runtime_path`` → ``racket_path`` →
    ``robot_profile_path`` 的父目录；四者都未声明时回退到 ``Path.cwd()``。
    选择配置文件名所在的目录作为基准，使 ``params.reference_path`` 这类
    相对声明与“哪个配置文件声明了它”保持一致（R1D 语义）；RM65 默认配置
    四项皆空，回退当前工作目录，与 CLI 在仓库根运行的既有行为一致。

    Args:
        config: 已解析配置（``ResolvedV12Config`` 或等价对象）。

    Returns:
        用于解析相对输入路径的基准目录（不保证存在，不做 IO 校验）。
    """
    for field_name in _BASE_DIR_SOURCE_FIELDS:
        raw = getattr(config, field_name, None)
        if raw is None:
            continue
        return Path(raw).parent
    return Path.cwd()


def prepare_episode_objective(
    *,
    config: Any,
    mpc_config: Mapping[str, Any],
    cost_config: Mapping[str, Any],
    tube_config: Any,
    dt: float,
    joint_names: tuple[str, ...],
    actuator_mode: str,
) -> tuple[Any, Any]:
    """每回合准备阶段调用默认目标工厂一次，返回 ``(工厂, Inputs)``。

    调用方（:func:`src.sim.episode.preparation.prepare_episode`）把返回值
    原样存入 :class:`~src.sim.episode.preparation.EpisodePreparation` 的
    ``objective_factory`` / ``objective_inputs`` 字段；组装阶段只做对象透传，
    本回合内**不会**再次 ``prepare``（参考轨迹等声明输入只读取一次）。

    Args:
        config: 已解析配置；``objective_spec`` 为空时使用缺省目标规格。
        mpc_config: 本回合 ``mpc`` 配置映射（``ResolvedV12Config.mpc_config``，
            目标 settings 的 Q/R/phase 等键来源）。
        cost_config: 本回合 ``cost`` 配置映射；``motion_weights`` 从这里取
            （工厂要求显式传入，不跨配置节回退）。
        tube_config: 本回合 :class:`~src.ilqt.tube_types.TubeConfig` 快照
            （非 None；由准备阶段从 ``cost`` 配置派生）。
        dt: 规划离散步长（秒）。
        joint_names: 本回合 bundle 的关节名顺序（长度与 NQ 一致）。
        actuator_mode: ``"torque"`` / ``"position"``。

    Returns:
        ``(DEFAULT_OBJECTIVE_FACTORY, ObjectiveInputs)``；工厂为无状态共享
        实例，每次调用返回新冻结 Inputs。

    Raises:
        Exception: 工厂 ``prepare`` 的参数/输入校验失败时原样上抛（本层不
            吞错、不降级）；配置缺 ``objective_spec`` 且缺省规格不可用时同样
            上抛。
    """
    # 惰性导入：episode 包导入期不加载 iLQT 目标栈（含 scipy/solver 依赖）。
    from src.ilqt.objectives.factory import (
        DEFAULT_OBJECTIVE_FACTORY,
        default_objective_spec,
        objective_settings_from_config,
    )

    spec = getattr(config, "objective_spec", None)
    if spec is None:
        spec = default_objective_spec()
    settings = objective_settings_from_config(
        mpc_config,
        motion_weights=cost_config.get("motion_weights"),
        tube_config=tube_config,
    )
    inputs = DEFAULT_OBJECTIVE_FACTORY.prepare(
        spec,
        dt=float(dt),
        joint_names=tuple(str(name) for name in joint_names),
        actuator_mode=str(actuator_mode),
        settings=settings,
        base_dir=resolve_objective_base_dir(config),
    )
    return DEFAULT_OBJECTIVE_FACTORY, inputs


def objective_inputs_to_artifact_snapshots(
    objective_inputs: Any,
) -> tuple[ArtifactInputSnapshot, ...]:
    """把 ``ObjectiveInputs.sources`` 投影为产物层中性输入快照元组。

    转换只保留 ``role`` / ``sha256`` / ``raw_bytes`` 与中性相对路径：
    加载时的 ``source_path`` 不进入产物身份（源文件删除/改写的兼容性由
    ``raw_bytes`` 保证），产物层写入时也只会写快照目录内的字节。同一回合
    重复角色视为合同违规（``ObjectiveInputs`` 本身要求角色唯一），这里
    再 fail-closed 一次，避免把歧义数据交给写盘层。

    Args:
        objective_inputs: 工厂 ``prepare`` 产出的 ``ObjectiveInputs``；``None``
            或缺少 ``sources`` 的假对象按“无输入”处理（返回空元组）。

    Returns:
        按 ``sources`` 声明顺序排列的 :class:`ArtifactInputSnapshot` 元组。

    Raises:
        TypeError: 快照缺少 ``role``/``sha256``/``raw_bytes`` 或类型非法。
        ValueError: 角色重复、或声明 ``sha256`` 与 ``raw_bytes`` 实算不一致。
    """
    sources = getattr(objective_inputs, "sources", None)
    if not sources:
        return ()
    snapshots: list[ArtifactInputSnapshot] = []
    seen_roles: set[str] = set()
    for source in sources:
        role = getattr(source, "role", None)
        if not isinstance(role, str) or not role:
            raise TypeError(
                "目标输入快照的 role 必须是非空字符串，"
                f"实际 {type(role).__name__}: {role!r}"
            )
        if role in seen_roles:
            raise ValueError(f"目标输入快照角色重复: {role!r}")
        seen_roles.add(role)
        raw_bytes = getattr(source, "raw_bytes", None)
        if not isinstance(raw_bytes, bytes):
            raise TypeError(
                f"目标输入快照 {role!r} 的 raw_bytes 必须是 bytes，"
                f"实际 {type(raw_bytes).__name__}"
            )
        declared_sha = getattr(source, "sha256", None)
        if not isinstance(declared_sha, str):
            raise TypeError(
                f"目标输入快照 {role!r} 的 sha256 必须是字符串，"
                f"实际 {type(declared_sha).__name__}"
            )
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != declared_sha:
            raise ValueError(
                f"目标输入快照 {role!r} 的声明 sha256 与加载时字节不一致："
                f"{declared_sha!r} != {actual_sha!r}"
            )
        snapshots.append(
            ArtifactInputSnapshot(
                role=role,
                sha256=actual_sha,
                raw_bytes=raw_bytes,
                relative_path=f"{_SNAPSHOT_INPUTS_PREFIX}/{role}.bin",
            )
        )
    return tuple(snapshots)


def input_snapshots_by_role(
    snapshots: Iterable[ArtifactInputSnapshot],
) -> dict[str, ArtifactInputSnapshot]:
    """把快照元组投影为 ``role -> 快照`` 映射（写盘入口的输入形状）。

    Args:
        snapshots: :func:`objective_inputs_to_artifact_snapshots` 的输出或
            结果对象上的 ``input_snapshots`` 字段。

    Returns:
        角色到快照对象的映射；空输入返回空字典（``None`` 也按空处理）。
    """
    if not snapshots:
        return {}
    return {snapshot.role: snapshot for snapshot in snapshots}
