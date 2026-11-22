"""时序数据采集与持久化。"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from src.joint_test.types import (
    BackendType,
    TrackingResult,
    WaveformConfig,
)

logger = logging.getLogger(__name__)


class TrackingRecorder:
    """采集实验过程中的时序数据。

    预分配数组，逐步填充，结束时返回 TrackingResult。

    Args:
        config: 波形配置（用于构造 TrackingResult）。
        dt: 时间步长 (s)。
        backend: 后端类型（记录在 TrackingResult 中）。
    """

    def __init__(
        self,
        config: WaveformConfig,
        dt: float,
        backend: BackendType,
    ) -> None:
        """初始化记录器，预分配数组。"""
        self._cfg = config
        self._dt = dt
        self._backend = backend
        self._n = int(config.duration_s / dt)
        # 预分配（不预填，避免误导）
        self._time = np.zeros(self._n)
        self._q_des = np.zeros((self._n, 6))
        self._q_act = np.zeros((self._n, 6))
        self._qdot_act = np.zeros((self._n, 6))
        self._wall_time = np.zeros(self._n)
        self._k = 0  # 已记录的步数

    def record(
        self,
        t: float,
        q_des: np.ndarray,
        q_actual: np.ndarray,
        qdot_actual: np.ndarray,
        wall_ts: float | None = None,
    ) -> None:
        """记录单步数据。

        超容量时静默丢弃（不报错，不覆盖已有数据）。

        Args:
            t: 当前时间 (s)。
            q_des: 期望关节角度 (6,)。
            q_actual: 实际关节角度 (6,)。
            qdot_actual: 实际关节速度 (6,)。
            wall_ts: 墙钟时间戳 (s)，默认 None 回退为 t。
        """
        if self._k >= self._n:
            return  # 超容量，静默丢弃
        self._time[self._k] = t
        self._q_des[self._k] = q_des
        self._q_act[self._k] = q_actual
        self._qdot_act[self._k] = qdot_actual
        self._wall_time[self._k] = wall_ts if wall_ts is not None else t
        self._k += 1

    def finalize(self) -> TrackingResult:
        """收尾，截断未填满的部分（如有），返回 TrackingResult。

        Returns:
            包含已记录数据的 TrackingResult。
        """
        n = self._k
        return TrackingResult(
            config=self._cfg,
            backend=self._backend,
            dt=self._dt,
            time=self._time[:n].copy(),
            q_desired=self._q_des[:n].copy(),
            q_actual=self._q_act[:n].copy(),
            qdot_actual=self._qdot_act[:n].copy(),
            wall_time=self._wall_time[:n].copy(),
        )

    @staticmethod
    def save_npz(result: TrackingResult, path: Path) -> None:
        """保存为 NumPy 压缩格式 (.npz)。

        使用排他创建（``xb``）打开目标文件：目标文件已存在时抛
        ``FileExistsError``，绝不覆盖既有产物；写入中途失败时清理半成品。

        Args:
            result: 跟踪结果。
            path: 输出路径，父目录自动创建。

        Raises:
            FileExistsError: 目标文件已存在。
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        wall_time = (
            result.wall_time
            if result.wall_time is not None
            else np.array([])
        )
        try:
            with path.open("xb") as handle:
                np.savez_compressed(
                    handle,
                    time=result.time,
                    q_desired=result.q_desired,
                    q_actual=result.q_actual,
                    qdot_actual=result.qdot_actual,
                    tracking_error=result.tracking_error,
                    wall_time=wall_time,
                    dt=result.dt,
                    joint_idx=result.config.joint_idx,
                    waveform=result.config.waveform.value,
                    frequency_hz=result.config.frequency_hz,
                    amplitude_rad=result.config.amplitude_rad,
                    backend=result.backend.value,
                )
        except FileExistsError:
            raise
        except BaseException:
            # 写盘中途失败时不留下半截文件；清理失败只告警，绝不掩盖原异常
            _discard_partial_file(path)
            raise

    @staticmethod
    def save_csv(result: TrackingResult, path: Path) -> None:
        """保存为 CSV（时间 + 目标关节的 q_des/q_act/qdot/error）。

        使用排他创建（``x``）打开目标文件：目标文件已存在时抛
        ``FileExistsError``，绝不覆盖既有产物；写入中途失败时清理半成品。

        Args:
            result: 跟踪结果。
            path: 输出路径，父目录自动创建。

        Raises:
            FileExistsError: 目标文件已存在。
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        j = result.config.joint_idx
        wall_time_col = (
            result.wall_time
            if result.wall_time is not None
            else np.full(len(result.time), np.nan)
        )
        data = np.column_stack([
            result.time,
            result.q_desired[:, j],
            result.q_actual[:, j],
            result.qdot_actual[:, j],
            result.tracking_error,
            wall_time_col,
        ])
        header = (
            "time_s,q_desired_rad,q_actual_rad,qdot_actual_rad,"
            "tracking_error_rad,wall_time_s"
        )
        try:
            with path.open("x", encoding="utf-8", newline="") as handle:
                np.savetxt(
                    handle, data, delimiter=",", header=header, comments="",
                )
        except FileExistsError:
            raise
        except BaseException:
            # 写盘中途失败时不留下半截文件；清理失败只告警，绝不掩盖原异常
            _discard_partial_file(path)
            raise


def _discard_partial_file(path: Path) -> None:
    """尽力删除未完成写入的半成品文件。

    清理本身失败时只记录告警（含路径与清理错误），不得抛出——否则会掩盖
    真正导致保存失败的原始异常（例如磁盘写满/序列化失败）。

    Args:
        path: 需要清理的目标文件路径。
    """
    try:
        path.unlink(missing_ok=True)
    except OSError as cleanup_error:
        logger.warning(
            "清理未完成写入的产物失败，保留原始保存异常: %s (path=%s)",
            cleanup_error,
            path,
        )
