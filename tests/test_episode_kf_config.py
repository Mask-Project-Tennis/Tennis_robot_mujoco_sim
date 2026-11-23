"""C-006：KF 开启但无正观测频率 → 配置解析入口拒绝。

覆盖合同 C-006：

1. ``perception.obs_use_kf=true`` 且有效观测频率 ``<=0``（``obs_freq=0``
   且无噪声观测）时，``resolve_v12_config`` 必须在构造运行配置前抛
   ``ValueError``，消息列出可操作字段；
2. 合法组合保持可用：``obs_freq>0`` + KF；``obs_freq=0`` + 噪声观测
   （按 ``1/dt`` 生效）+ KF；
3. ``obs_use_kf=False`` 的既有缺省配置解析结果不变。

测试全部纯 Python（不加载 MuJoCo），通过公共 facade
``src.sim.v12_config.resolve_v12_config`` 覆盖真实解析链路。
"""

from __future__ import annotations

import argparse

import pytest

from src.sim.v12_config import ResolvedV12Config, resolve_v12_config

#: C-006 拒绝消息必须明确列出的可操作字段（逐项断言，避免只匹配前缀）。
_ACTIONABLE_FIELDS: tuple[str, ...] = (
    "perception.obs_freq",
    "perception.obs_noise_pos",
    "perception.obs_noise_vel",
    "perception.obs_use_kf",
)


def _args(**overrides: object) -> argparse.Namespace:
    """构造只含所需字段的局部 ``argparse.Namespace``（其余走解析器缺省）。"""
    return argparse.Namespace(**overrides)


def _resolve_with_task_overrides(**overrides: object) -> ResolvedV12Config:
    """经 ``--task-overrides`` 入口解析配置（与真实 CLI 同一条路径）。"""
    return resolve_v12_config(
        _args(task_overrides=dict(overrides)),
        frozenset({"--task-overrides"}),
    )


def test_kf_without_positive_observation_frequency_is_rejected() -> None:
    """KF 开启但 obs_freq=0 且无噪声观测 → ValueError，消息给出可用字段。"""
    with pytest.raises(ValueError) as excinfo:
        _resolve_with_task_overrides(
            **{
                "perception.obs_use_kf": True,
                # 显式 0 频率 + 缺省噪声 0：有效频率为 0，KF 无输入可估计。
                "perception.obs_freq": 0.0,
            }
        )
    message = str(excinfo.value)
    assert "perception.obs_use_kf=true 需要正观测频率" in message
    assert "perception.obs_freq>0" in message
    assert "1/dt" in message
    for field_name in _ACTIONABLE_FIELDS:
        assert field_name in message, f"拒绝消息缺少可操作字段：{field_name}"


def test_cli_obs_use_kf_flag_without_frequency_is_rejected() -> None:
    """``--obs-use-kf`` CLI 入口同样被拒绝（不依赖 task overrides）。"""
    with pytest.raises(ValueError, match="需要正观测频率"):
        resolve_v12_config(
            _args(obs_use_kf=True),
            frozenset({"--obs-use-kf"}),
        )


def test_kf_with_positive_obs_freq_resolves() -> None:
    """obs_freq>0 + KF：合法，有效频率等于 obs_freq。"""
    resolved = _resolve_with_task_overrides(
        **{
            "perception.obs_use_kf": True,
            "perception.obs_freq": 200.0,
        }
    )
    perception = resolved.perception_config
    assert perception["obs_freq_effective"] == pytest.approx(200.0)
    assert perception["obs_use_kf"] is True
    assert perception["kf_enabled"] is True


def test_kf_with_noise_enables_effective_frequency_1_over_dt() -> None:
    """obs_freq=0 + 噪声观测 + KF：有效频率按 1/dt 生效，配置合法。"""
    resolved = _resolve_with_task_overrides(
        **{
            "perception.obs_use_kf": True,
            "perception.obs_freq": 0.0,
            "perception.obs_noise_pos": 0.02,
        }
    )
    perception = resolved.perception_config
    expected = 1.0 / resolved.dt
    assert perception["obs_freq_effective"] == pytest.approx(expected)
    assert perception["noise_enabled"] is True
    assert perception["kf_enabled"] is True


def test_kf_disabled_without_frequency_resolves_unchanged() -> None:
    """obs_use_kf=False 时既有缺省配置解析结果不变（不新增拒绝）。"""
    resolved = resolve_v12_config(_args(), frozenset())
    perception = resolved.perception_config
    assert perception["obs_use_kf"] is False
    assert perception["use_kf"] is False
    assert perception["kf_enabled"] is False
    assert perception["obs_freq_effective"] == pytest.approx(0.0)
    assert perception["obs_gate_enabled"] is False
