"""离线轨迹重演管线（``ReplayConfig``/``run_replay``）（兼容 facade）。

实现已迁至 :mod:`src.real.rm65.replay_pipeline`。本模块只做同一对象重导出
（``X as X``）：旧导入路径拿到的仍是新模块中的同一对象，``is`` 相同、
``__module__`` 指向新模块；签名、默认值与行为均不变。
"""

from __future__ import annotations

from src.real.rm65.replay_pipeline import (
    _DEFAULT_CONFIG_PATH as _DEFAULT_CONFIG_PATH,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    QUINTIC_SMOOTHSTEP_PEAK_FACTOR as QUINTIC_SMOOTHSTEP_PEAK_FACTOR,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    AdaptiveTimer as AdaptiveTimer,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    CommandSink as CommandSink,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    FakeRobot as FakeRobot,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    FileSource as FileSource,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    InterpolatingResampler as InterpolatingResampler,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    PlanningEnv as PlanningEnv,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    RealRobotConfig as RealRobotConfig,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    RecorderSink as RecorderSink,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    ReplayConfig as ReplayConfig,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    ReplayResult as ReplayResult,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    ReplayTrajectory as ReplayTrajectory,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    ResampledSource as ResampledSource,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    RobotArmInterface as RobotArmInterface,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    RobotSink as RobotSink,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    SafetyMonitor as SafetyMonitor,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    StepState as StepState,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    TcpSpeedControllable as TcpSpeedControllable,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    TcpSpeedLimiter as TcpSpeedLimiter,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    TeeSink as TeeSink,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    TrajectoryRecorder as TrajectoryRecorder,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    TrajectorySource as TrajectorySource,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    build_robot_limits as build_robot_limits,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    check_joint_limits as check_joint_limits,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    logger as logger,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    pre_motion as pre_motion,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    quintic_smoothstep as quintic_smoothstep,  # noqa: PLC0414
)
from src.real.rm65.replay_pipeline import (
    run_replay as run_replay,  # noqa: PLC0414
)
