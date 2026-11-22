"""仓库根、机器人描述/模型路径与快照角色路径解析（S1）。

函数体从 :mod:`src.sim.artifacts.serialization` 原样迁入，行为、签名与
错误语义不变；``serialization`` 仍以同一对象重导出这些名称。本模块依赖
:mod:`src.sim.artifacts.config_codec` 的配置往返，并保留原有跨包延迟导入
（``default_rm65_profile_path`` / ``load_robot_profile`` /
``ResolvedV12Config``）的加载时机。路径红线：本文件与迁移前同为
``src/sim/artifacts/`` 下的同级文件，:func:`_repo_root` 仍用
``parents[3]`` 解析仓库根，禁止依赖 CWD。依赖图位置：
``types ← encoding ← config_codec ← source_paths``。
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.sim.artifacts.config_codec import config_from_dict

_LOGGER = logging.getLogger(__name__)

def _repo_root() -> Path:
    """返回仓库根目录（本文件为 ``<root>/src/sim/artifacts/source_paths.py``）。"""
    return Path(__file__).resolve().parents[3]
def _profile_path_for_config(config: Any) -> Path | None:
    """返回机器人描述文件路径（legacy RM65 缺省回退到 rm65.yaml）。"""
    path = getattr(config, "robot_profile_path", None)
    if path is not None:
        return Path(path)
    from src.sim.v12_robot_adapter import default_rm65_profile_path

    return Path(default_rm65_profile_path())
def _model_path_for_profile(profile_path: Path) -> Path:
    """解析机器人描述里 ``model_path`` 的绝对路径。"""
    from src.robot.robot_profile import load_robot_profile

    return Path(load_robot_profile(profile_path).model_path)
def _role_paths(config: Any) -> dict[str, Path | None]:
    """按快照角色解析配置源文件路径（未配置的角色为 None）。"""
    profile_path = _profile_path_for_config(config)
    try:
        model_path: Path | None = (
            _model_path_for_profile(profile_path) if profile_path else None
        )
    except (OSError, ValueError) as exc:  # pragma: no cover - 配置损坏时防御
        _LOGGER.warning("解析机器人模型路径失败：%s", exc)
        model_path = None
    return {
        "robot_profile": profile_path,
        "runtime": getattr(config, "runtime_path", None),
        "task": getattr(config, "task_path", None),
        "racket": getattr(config, "racket_path", None),
        "model": model_path,
    }
def _role_paths_from_payload(payload: Mapping[str, Any]) -> dict[str, Path | None]:
    """从 payload 的 config 快照重建角色路径（用于快照/回放校验）。"""
    from src.sim.configuration.types import ResolvedV12Config  # noqa: F401  (类型校验)

    config = config_from_dict(payload["config"])
    return _role_paths(config)
