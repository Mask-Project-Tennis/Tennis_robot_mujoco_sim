"""单关节跟踪实验模块（生成与预检共用同一有效 WaveformConfig）。"""

from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    SweepResult,
    TestConfig,
    TrackingResult,
    WaveformConfig,
    WaveformType,
)
from src.joint_test.waveform import WaveformGenerator
from src.joint_test.parameters import build_sweep_plan, resolve_waveform_config
from src.joint_test.safety import JointSafetyGuard
from src.joint_test.recorder import TrackingRecorder
from src.joint_test.analyzer import MetricsAnalyzer
from src.joint_test.plotter import ResultPlotter
from src.joint_test.robot_adapter import RobotAdapter
from src.joint_test.experiment import TrackingExperiment

__all__ = [
    "BackendType",
    "WaveformType",
    "WaveformConfig",
    "TrackingResult",
    "Metrics",
    "SweepResult",
    "TestConfig",
    "AnalysisConfig",
    "WaveformGenerator",
    "build_sweep_plan",
    "resolve_waveform_config",
    "JointSafetyGuard",
    "TrackingRecorder",
    "MetricsAnalyzer",
    "ResultPlotter",
    "RobotAdapter",
    "TrackingExperiment",
]
