"""组件 Protocol 接口验证测试。

``PerceptionComponent`` 已迁移到观测快照合同：``observe(step, *, now)``
接纳样本、``get_ball_estimate(step, *, state_at)`` 只读查询、``reset()``
换代次；旧 ``get_ball_state`` 单一方法契约必须不再满足该 Protocol。
"""

from __future__ import annotations

import numpy as np

from src.ilqt.components.protocols import (
    ExecutorComponent,
    PerceptionComponent,
    SafetyComponent,
)
from src.perception.types import BallEstimate, BallObservation


class FakePerception:
    """满足新感知合同的假组件。"""

    def __init__(self) -> None:
        self._generation = 0

    def observe(self, step: int, *, now: float) -> None:
        del step, now

    def get_ball_estimate(self, step: int, *, state_at: float) -> BallEstimate | None:
        return BallEstimate(
            sample_id=(self._generation, step),
            observed_at=state_at,
            state_at=state_at,
            position=np.zeros(3),
            velocity=np.zeros(3),
            source="truth",
        )

    def reset(self) -> None:
        self._generation += 1


class LegacyPerception:
    """旧 API（仅 get_ball_state），不应再满足 PerceptionComponent。"""

    def get_ball_state(self) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(3), np.zeros(3)


class FakeExecutor:
    def get_arm_state(self):
        return np.zeros(12)

    def execute(self, u_cmd):
        pass

    def get_metrics(self):
        return {}


class FakeSafety:
    def filter(self, u_cmd, arm_state):
        return u_cmd, True


class TestPerceptionComponentContract:
    """感知合同：能力集合与调用顺序语义。"""

    def test_perception_protocol(self) -> None:
        assert isinstance(FakePerception(), PerceptionComponent)

    def test_legacy_perception_does_not_satisfy_protocol(self) -> None:
        """只有 get_ball_state 的旧组件不再被视为感知组件。"""
        assert not isinstance(LegacyPerception(), PerceptionComponent)

    def test_perception_component_roundtrip(self) -> None:
        """按合同调用：observe→get_ball_estimate→reset 可正常工作。"""
        perception = FakePerception()
        observation = BallObservation(
            sample_id=(0, 0),
            observed_at=0.0,
            position=np.zeros(3),
            velocity=np.zeros(3),
            velocity_source="measured",
        )
        perception.observe(observation.sample_id[1], now=observation.observed_at)
        estimate = perception.get_ball_estimate(step=0, state_at=0.0)
        assert estimate is not None
        assert estimate.sample_id == (0, 0)
        assert estimate.source == "truth"
        perception.reset()
        bumped = perception.get_ball_estimate(step=0, state_at=0.0)
        assert bumped is not None
        assert bumped.sample_id == (1, 0)


def test_executor_protocol() -> None:
    assert isinstance(FakeExecutor(), ExecutorComponent)


def test_safety_protocol() -> None:
    assert isinstance(FakeSafety(), SafetyComponent)
