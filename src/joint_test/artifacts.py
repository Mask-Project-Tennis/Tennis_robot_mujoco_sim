"""J2b：运行目录、清单与有效配置追溯。

本模块为单次/扫频/批量实验提供小型运行目录管理：

- :func:`create_run` 在 ``<output_root>/<run_id>/`` 下排他创建一次运行，写入
  ``config.json``（首次运动前冻结的完整有效配置与执行点计划）和
  ``manifest.json``（运行状态、代码来源、逐点状态与产物索引）。
- :class:`RunContext` 由单一执行者顺序分配实验点与扫频：``allocate_point`` /
  ``allocate_sweep`` 返回带递增序号的排他目录，``complete_point`` /
  ``fail_point`` 记录点终态，``register_artifact`` 在汇总产物成功写入后登记，
  ``finish`` 只在全部计划点终态且必需产物已登记时允许 ``completed``。
- 所有 ``relative_files`` / 产物路径都是相对运行目录的 POSIX 路径，便于从清单
  直接核验，不依赖目录扫描猜测。

关键约束（与 J2b 计划一致）：

- ``run_id`` 自动生成为 UTC 时间 + uuid4，同秒并发不会碰撞；显式 ID 只允许单级
  安全名称，冲突时拒绝覆盖。
- 点/扫频目录都使用 ``mkdir(exist_ok=False)`` 排他创建，编号与频率显示精度无关。
- 清单更新使用同目录临时文件 + ``os.replace`` 原子替换；``config.json`` 在运行
  创建后不再改写，实验期间的状态更新不会改变初始有效配置。
- 状态迁移先在清单候选副本上完成，写盘成功后才提交内存状态：写盘失败时
  内存与磁盘都停留在上一状态，调用方可重试持久化 ``failed``，不会出现
  "内存已 completed、磁盘仍 running" 的不可回退状态。
- 点级成功文件事实另存于 :attr:`PointContext._confirmed_files`（由实际写入者
  登记）：与 manifest 终态写成功解耦，临时写失败时仍保留并被失败收尾/``finish``
  消费；绝不通过扫描目录猜测哪些产物成功。
- ``metrics.json`` 使用严格 JSON（禁止 NaN/Inf），``None`` 保存为 ``null``；
  非有限浮点属于非法指标，序列化边界直接拒绝（走失败路径），绝不静默转 null；
  NPZ/CSV 的原始数组键与基础列由 recorder 保持，不在本模块处理。
- :meth:`RunContext.validate_execution` 提供运动前的执行配置一致性校验，
  避免共享运行把未声明的分析配置/基础角/输出开关或计划点写进运行。
- :meth:`RunContext.allocate_sweep` 打开扫频作用域、:meth:`RunContext.end_sweep`
  关闭它：关闭后分配的单点不再继承旧 ``sweep_id``；关闭只是解除归属，不改变
  点状态与清单。
- :meth:`RunContext.validate_sweep_requirements` 在分配/回零/运动前核对本轮
  扫频的必需汇总产物声明，共享上下文也不得绕过冻结的 ``required_artifacts``。
- :func:`build_run_metadata` 是运行级元数据的单点构造入口（experiment 与 CLI
  共用），统一按运行模式推导必需产物，不创建目录、不查询 Git。
- 代码来源从实际任务工作树只读获取；读取失败时 SHA/dirty 置 ``null`` 并记录
  原因，绝不伪造 clean。不保存环境变量或凭据。
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from enum import Enum
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Final

import numpy as np

from src.joint_test.parameters import normalize_joint_idx
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    WaveformConfig,
    WaveformType,
)

__all__ = [
    "ANALYSIS_CONTRACT_VERSION",
    "CONFIG_FILE_NAME",
    "MANIFEST_FILE_NAME",
    "MANIFEST_SCHEMA",
    "METRICS_FILE_NAME",
    "PointContext",
    "RunContext",
    "build_point_plan_entry",
    "build_run_metadata",
    "create_run",
]

# ── 公开契约常量 ──

#: 运行清单 schema 标识（写入 manifest.json["schema"]）。
MANIFEST_SCHEMA: Final[str] = "joint_tracking_run_v1"
#: 运行期配置文件名（相对运行目录）。
CONFIG_FILE_NAME: Final[str] = "config.json"
#: 运行清单文件名（相对运行目录）。
MANIFEST_FILE_NAME: Final[str] = "manifest.json"
#: 单点指标文件名（相对点目录）。
METRICS_FILE_NAME: Final[str] = "metrics.json"
#: J2a 分析契约版本；运行级分析版本在 config.json 中显式记录。
ANALYSIS_CONTRACT_VERSION: Final[str] = "joint_tracking_v2"

# 运行模式：单次 / 扫频 / 批量。
_RUN_MODES: Final[frozenset[str]] = frozenset({"single", "sweep", "batch"})
# 运行状态（manifest.status）。
_RUN_STATUS_RUNNING: Final[str] = "running"
_RUN_STATUS_COMPLETED: Final[str] = "completed"
_RUN_STATUS_FAILED: Final[str] = "failed"
_RUN_STATUS_ABORTED: Final[str] = "aborted"
_FINISH_STATUSES: Final[frozenset[str]] = frozenset(
    {_RUN_STATUS_COMPLETED, _RUN_STATUS_FAILED, _RUN_STATUS_ABORTED}
)
# 汇总/扫频产物名（与既有 CLI/批量入口登记名一致；builder 据此声明必需产物）。
_BODE_ARTIFACT_NAME: Final[str] = "bode"
_RESULTS_CSV_ARTIFACT_NAME: Final[str] = "results_csv"
_ALL_JOINTS_BODE_ARTIFACT_NAME: Final[str] = "all_joints_bode"
_BANDWIDTH_SUMMARY_ARTIFACT_NAME: Final[str] = "bandwidth_summary"
# 点状态。
_POINT_STATUS_RUNNING: Final[str] = "running"
_POINT_STATUS_COMPLETED: Final[str] = "completed"
_POINT_STATUS_FAILED: Final[str] = "failed"
_POINT_STATUS_ABORTED: Final[str] = "aborted"
_POINT_STATUS_NOT_RUN: Final[str] = "not_run"

# 运行级有效输出选项的完整键集合（缺一不可，保证保存语义可追溯）。
_OUTPUT_OPTION_KEYS: Final[tuple[str, ...]] = (
    "save_npz",
    "save_csv",
    "save_png",
    "print_metrics",
    "realtime_plot",
)
# metadata 允许的顶层键（严格白名单，避免把环境变量/凭据写入运行目录）。
_METADATA_KEYS: Final[frozenset[str]] = frozenset(
    {
        "mode",
        "plan",
        "output_options",
        "base_q",
        "analysis_config",
        "analysis_version",
        "batch_config_source",
        "required_artifacts",
    }
)
# WaveformConfig 的完整字段集合，顺序与 dataclass 定义一致。
_WAVEFORM_FIELDS: Final[tuple[str, ...]] = (
    "waveform",
    "joint_idx",
    "frequency_hz",
    "amplitude_rad",
    "offset_rad",
    "duration_s",
    "end_frequency_hz",
    "step_target_rad",
)
# 计划条目必须显式给出的字段（声明语义完整，不允许缺省）。
_PLAN_ENTRY_KEYS: Final[frozenset[str]] = frozenset(
    {"effective_config", "backend", "dt", "speed_ratio"}
)
# AnalysisConfig 字段名由 dataclass 推导，避免在 Python 侧复制第二份字段清单。
_ANALYSIS_FIELD_NAMES: Final[tuple[str, ...]] = tuple(
    item.name for item in fields(AnalysisConfig)
)
# 运行 ID / 产物名只允许单级安全名称（拒绝路径穿越与控制字符）。
_SAFE_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$"
)
# git 只读探测超时（秒）。
_GIT_TIMEOUT_S: Final[float] = 10.0
# 自动运行 ID 的最大重试次数（uuid 碰撞概率可忽略，仅作防御）。
_RUN_ID_MAX_ATTEMPTS: Final[int] = 16


# ── 公开数据结构 ──


@dataclass
class PointContext:
    """已分配实验点的身份。

    Attributes:
        point_id: 递增点编号（``000001`` 起，按执行顺序）。
        path: 点目录绝对路径（``<run>/points/<point_id>``）。
        sweep_id: 所属扫频编号；不属于扫频时为 None。
        status: 点状态（``running``/``completed``/``failed``/``aborted``）。
    """

    point_id: str
    path: Path
    sweep_id: str | None = None
    status: str = _POINT_STATUS_RUNNING
    _run: RunContext | None = field(default=None, repr=False, compare=False)
    _plan_index: int = field(default=0, repr=False, compare=False)
    # 已成功写入磁盘的点级文件事实（逻辑名 → 相对运行目录路径）。由实际写入者
    # （complete_point 的 metrics.json、fail_point 的显式成功文件）登记；与
    # manifest 终态写成功解耦，manifest 临时写失败时仍保留，供后续失败收尾/
    # finish 消费。禁止扫描目录推断。
    _confirmed_files: dict[str, str] = field(
        default_factory=dict, repr=False, compare=False,
    )


class RunContext:
    """一次顶层运行的目录、清单与有效配置上下文。

    由 :func:`create_run` 创建；调用方（TrackingExperiment/批量脚本）在同一
    执行者线程内顺序分配点与扫频，不共享给并发线程。

    Attributes:
        path: 运行目录绝对路径。
        run_id: 运行身份（目录名）。
    """

    def __init__(
        self,
        *,
        path: Path,
        run_id: str,
        mode: str,
        plan: Sequence[Mapping[str, Any]],
        output_options: Mapping[str, bool],
        base_q: Sequence[float],
        analysis_config: Mapping[str, Any],
        analysis_version: str,
        batch_config_source: Mapping[str, Any] | None,
        required_artifacts: Sequence[Mapping[str, Any]],
        code_sha: str | None,
        code_dirty: bool | None,
        code_source_error: str | None,
        created_at_utc: str,
    ) -> None:
        """初始化运行上下文（仅由 :func:`create_run` 调用）。"""
        self._path = path
        self._run_id = run_id
        self._mode = mode
        self._plan: list[dict[str, Any]] = [
            _copy_plan_entry(entry) for entry in plan
        ]
        self._output_options = dict(output_options)
        self._analysis_config = dict(analysis_config)
        # base_q 保留规范化副本，供运动前执行一致性校验（R2）
        self._base_q: list[float] = [float(value) for value in base_q]
        self._analysis_version = analysis_version
        self._required_artifacts: list[dict[str, Any]] = [
            _copy_required_artifact(entry) for entry in required_artifacts
        ]
        self._points: list[PointContext] = []
        self._sweeps: list[str] = []
        self._current_sweep_id: str | None = None
        self._finished = False
        self._manifest_path = path / MANIFEST_FILE_NAME
        self._points_dir = path / "points"
        self._sweeps_dir = path / "sweeps"
        self._manifest: dict[str, Any] = {
            "schema": MANIFEST_SCHEMA,
            "run_id": run_id,
            "status": _RUN_STATUS_RUNNING,
            "created_at_utc": created_at_utc,
            "finished_at_utc": None,
            "code_sha": code_sha,
            "code_dirty": code_dirty,
            "code_source_error": code_source_error,
            "points": [],
            "sweeps": [],
            "artifacts": [],
            "error": None,
        }
        # config.json 是首次运动前冻结的有效配置快照；创建后不再改写。
        config_payload: dict[str, Any] = {
            "run_mode": mode,
            "created_at_utc": created_at_utc,
            "output_options": dict(output_options),
            "analysis_config": dict(analysis_config),
            "analysis_version": analysis_version,
            "plan": [dict(entry) for entry in self._plan],
            "base_q": [float(value) for value in base_q],
            "batch_config_source": (
                None
                if batch_config_source is None
                else dict(batch_config_source)
            ),
            # 完成门槛的同一份声明：初始快照保留 required_artifacts（含每个
            # sweep 的 bode 等已启用汇总产物），保存阶段不得临时降低要求。
            "required_artifacts": [
                dict(entry) for entry in self._required_artifacts
            ],
        }
        _write_json_atomic(path / CONFIG_FILE_NAME, config_payload)
        self._write_manifest()

    # ── 只读属性 ──

    @property
    def path(self) -> Path:
        """运行目录绝对路径。"""
        return self._path

    @property
    def run_id(self) -> str:
        """运行身份（目录名）。"""
        return self._run_id

    @property
    def status(self) -> str:
        """当前运行状态（manifest.status）。"""
        return str(self._manifest["status"])

    @property
    def current_sweep_id(self) -> str | None:
        """当前活动扫频作用域编号；``None`` 表示运行级/单点作用域。

        由 :meth:`allocate_sweep` 打开、:meth:`end_sweep` 关闭；调用方可用它
        在启动新一轮扫频前检测未关闭的旧作用域（拒绝嵌套），而不必依赖内部
        字段。
        """
        return self._current_sweep_id

    # ── 点与扫频分配 ──

    def allocate_point(
        self,
        config: WaveformConfig,
        backend: BackendType,
        dt: float,
        speed_ratio: float,
    ) -> PointContext:
        """消费预声明计划的下一项并排他创建点目录。

        必须在首次运动之前调用：本方法先核对有效配置/后端/dt/speed_ratio 与
        ``create_run`` 声明的完整计划逐项一致，不匹配立即拒绝，不允许任意追加
        未声明配置。

        Args:
            config: 已由 J1 解析（规范化）的波形配置。
            backend: 执行后端。
            dt: 实际控制周期（秒）。
            speed_ratio: 实际速度比例。

        Returns:
            点上下文（含递增 ``point_id`` 与排他点目录）。

        Raises:
            ValueError: 运行已结束、超出声明计划、配置/后端/dt/speed_ratio
                与声明不一致。
        """
        self._ensure_active()
        if not isinstance(config, WaveformConfig):
            raise TypeError(f"config 必须是 WaveformConfig，得到 {type(config)!r}")
        actual = _make_plan_entry(config, backend, dt, speed_ratio)
        index = len(self._points)
        if index >= len(self._plan):
            raise ValueError(
                "运行已消费完全部声明计划点，拒绝追加未声明配置："
                f"已分配 {index}，计划 {len(self._plan)}"
            )
        expected = self._plan[index]
        _require_plan_match(expected, actual, point_index=index + 1)

        point_id = f"{index + 1:06d}"
        point_path = self._points_dir / point_id
        point_path.mkdir(exist_ok=False)
        entry: dict[str, Any] = {
            "id": point_id,
            "status": _POINT_STATUS_RUNNING,
            "effective_config": dict(actual["effective_config"]),
            "backend": actual["backend"],
            "dt": actual["dt"],
            "speed_ratio": actual["speed_ratio"],
            "analysis_config": dict(self._analysis_config),
            "relative_files": {},
            "error": None,
            "sweep_id": self._current_sweep_id,
        }
        point = PointContext(
            point_id=point_id,
            path=point_path,
            sweep_id=self._current_sweep_id,
            status=_POINT_STATUS_RUNNING,
            _run=self,
            _plan_index=index,
        )
        # 先写盘、成功后再提交内存状态（写失败时内存不声称已分配该点）。
        candidate = _copy_manifest(self._manifest)
        candidate["points"].append(entry)
        self._write_manifest(candidate)
        self._manifest = candidate
        self._points.append(point)
        return point

    def allocate_sweep(self, joint_idx: int) -> tuple[str, Path]:
        """排他创建递增编号的扫频目录。

        同一关节的重复扫频也使用不同身份；之后分配的实验点记录当前 sweep_id，
        直到 :meth:`end_sweep` 关闭作用域或下一次 ``allocate_sweep`` 覆盖它。
        经验做法是每轮扫频结束后显式调用 ``end_sweep``：``run_sweep`` 在
        ``finally`` 中关闭作用域，避免后续单点继承旧 ``sweep_id``。

        Args:
            joint_idx: 扫频目标关节（J1 规则：0–5 的非 bool 整数）。

        Returns:
            ``(sweep_id, sweep_dir)``。

        Raises:
            ValueError: 运行已结束或关节索引非法。
        """
        self._ensure_active()
        normalized = normalize_joint_idx(joint_idx)
        sweep_id = f"{len(self._sweeps) + 1:06d}"
        sweep_dir = self._sweeps_dir / sweep_id
        sweep_dir.mkdir(exist_ok=False)
        # 先写盘、成功后再提交内存状态。
        candidate = _copy_manifest(self._manifest)
        candidate["sweeps"].append(
            {
                "id": sweep_id,
                "joint_idx": normalized,
                "relative_dir": f"sweeps/{sweep_id}",
            }
        )
        self._write_manifest(candidate)
        self._manifest = candidate
        self._sweeps.append(sweep_id)
        self._current_sweep_id = sweep_id
        return sweep_id, sweep_dir

    def end_sweep(self, sweep_id: str) -> None:
        """结束一次扫频作用域，之后的实验点不再归属该 sweep。

        只解除点分配对 ``sweep_id`` 的归属，属于纯内存状态迁移：不宣称产物
        完成、不修改任何点状态、不改写 manifest/config、不写盘。幂等：本次
        作用域已结束时再次传入同一 ``sweep_id`` 是 no-op（运行 ``finish`` 之后
        也允许清理调用），但传入未知编号或与当前活动作用域不一致的编号会被
        拒绝，防止调用方把两轮扫频的归属张冠李戴。

        Args:
            sweep_id: :meth:`allocate_sweep` 返回的扫频编号。

        Raises:
            TypeError: ``sweep_id`` 不是字符串。
            ValueError: 编号不是本运行已分配的扫频，或当前活动的是另一扫频
                （拒绝错序/跨作用域关闭）。
        """
        if not isinstance(sweep_id, str):
            raise TypeError(
                f"end_sweep 需要扫频编号字符串，得到 {type(sweep_id)!r}"
            )
        if sweep_id not in self._sweeps:
            raise ValueError(
                f"未知的 sweep_id {sweep_id!r}，不能结束扫频作用域"
            )
        current = self._current_sweep_id
        if current is None:
            return
        if current != sweep_id:
            raise ValueError(
                f"当前活动扫频作用域是 {current!r}，不能结束 {sweep_id!r}"
                "（拒绝错序关闭或跨作用域结算）"
            )
        self._current_sweep_id = None

    # ── 点终态 ──

    def complete_point(
        self,
        point: PointContext,
        metrics: Metrics,
        files: Mapping[str, str],
    ) -> None:
        """记录点成功完成：写 ``metrics.json`` 并登记已保存文件。

        Args:
            point: ``allocate_point`` 返回的点上下文。
            metrics: J2a 指标对象（波形/关节必须与点有效配置一致）。
            files: 已成功保存的文件映射（逻辑名 → 相对运行目录路径），由执行器
                逐文件成功后维护；本方法不扫描目录推断文件完整性。

        Raises:
            ValueError: 运行已结束、点不属于本运行/非 running、指标与配置不匹配、
                文件路径越界或不存在、重复完成。
        """
        self._ensure_active()
        index = self._require_running_point(point, "complete_point")
        entry = self._manifest["points"][index]
        _require_metrics_match(entry["effective_config"], metrics)
        normalized_files = _validate_files_mapping(
            files,
            run_path=self._path,
            label="complete_point files",
            scope_dir=point.path,
        )
        # 通过校验的显式成功文件先登记到同一 confirmed 账本，时间点必须在
        # 后续 metrics/manifest 可能失败之前（R1-final）：此后即使 metrics 或
        # 终态清单写失败，调用方 finish(failed) 仍能落盘这些已知成功文件，
        # 无需在 complete_point 抛错后重复喂同一文件账本。
        for key, value in normalized_files.items():
            point._confirmed_files[key] = value
        payload = _metrics_payload(metrics)
        _write_json_atomic(point.path / METRICS_FILE_NAME, payload)
        # metrics.json 已原子写成功：由实际写入者立即登记成功事实（R1/R3）。
        # 该账本与 manifest 终态写成功解耦，manifest 临时写失败时不丢失，
        # 后续 fail_point/finish 可消费同一份已知成功文件。
        point._confirmed_files["metrics"] = (
            f"points/{point.point_id}/{METRICS_FILE_NAME}"
        )
        # 显式传入的文件（npz/csv/png）优先，confirmed 补充其未包含的项。
        relative_files = dict(normalized_files)
        for key, value in point._confirmed_files.items():
            relative_files.setdefault(key, value)
        # 终态迁移先在候选清单上完成；manifest 写盘成功后才提交内存与点状态，
        # 写盘失败时点仍为 running，可继续走失败收尾或重试。
        candidate = _copy_manifest(self._manifest)
        candidate_entry = candidate["points"][index]
        candidate_entry["status"] = _POINT_STATUS_COMPLETED
        candidate_entry["relative_files"] = relative_files
        candidate_entry["error"] = None
        self._write_manifest(candidate)
        self._manifest = candidate
        point.status = _POINT_STATUS_COMPLETED

    def fail_point(
        self,
        point: PointContext,
        error: str,
        *,
        aborted: bool = False,
        files: Mapping[str, str] | None = None,
    ) -> None:
        """记录点失败或中止，保留已成功保存的文件。

        Args:
            point: ``allocate_point`` 返回的点上下文。
            error: 非空失败原因。
            aborted: True 表示用户中止（状态 ``aborted``），False 表示失败。
            files: 出错前已成功保存的文件映射；None 表示没有已保存文件。
                执行器须显式传入，禁止通过扫描目录猜测。

        Raises:
            ValueError: 运行已结束、点不属于本运行/非 running、原因非法、
                文件路径越界或不存在、重复结束。
        """
        self._ensure_active()
        index = self._require_running_point(point, "fail_point")
        error_text = _require_non_empty_str(error, "error")
        if not isinstance(aborted, bool):
            raise TypeError(f"aborted 必须是 bool，得到 {aborted!r}")
        normalized_files = _validate_files_mapping(
            files,
            run_path=self._path,
            label="fail_point files",
            scope_dir=point.path,
        )
        # 合并点内已确认成功文件：显式传入优先，confirmed 补充其未包含的项
        # （例如 complete_point 已写成功的 metrics.json）。
        merged_files = dict(normalized_files)
        for key, value in point._confirmed_files.items():
            merged_files.setdefault(key, value)
        # 显式传入的文件同样已被实际写入：登记为成功事实，即使本次 manifest
        # 写失败也保留，供后续 finish/_mark_unfinished_points 消费。
        for key, value in normalized_files.items():
            point._confirmed_files[key] = value
        status = (
            _POINT_STATUS_ABORTED if aborted else _POINT_STATUS_FAILED
        )
        # 与 complete_point 相同：写盘成功后才承诺点终态；失败保持 running
        # 以便调用方重试收尾或由运行级 finish 统一标记。
        candidate = _copy_manifest(self._manifest)
        candidate_entry = candidate["points"][index]
        candidate_entry["status"] = status
        candidate_entry["relative_files"] = merged_files
        candidate_entry["error"] = error_text
        self._write_manifest(candidate)
        self._manifest = candidate
        point.status = status

    # ── 产物登记与收尾 ──

    def register_artifact(
        self,
        name: str,
        relative_path: str,
        *,
        sweep_id: str | None = None,
    ) -> None:
        """成功写入后登记运行级或扫频级汇总产物。

        Args:
            name: 产物逻辑名（单级安全名称）；同一 name 只有不同 sweep_id 时
                才允许重复登记（例如每个 sweep 一张 Bode 图）。
            relative_path: 相对运行目录的产物路径，必须是运行目录内已存在的
                普通文件；扫频级产物还必须位于对应 sweep 目录内。
            sweep_id: 所属 sweep 编号；None 表示运行级产物。

        Raises:
            ValueError: 运行已结束、名称/路径非法、文件不存在、路径越界、
                重复登记。
        """
        self._ensure_active()
        if not isinstance(name, str) or not _SAFE_NAME_PATTERN.fullmatch(name):
            raise ValueError(
                f"产物名必须是单级安全名称（字母数字开头，允许 . _ -），得到 {name!r}"
            )
        if sweep_id is None:
            scope_dir = None
        else:
            if not isinstance(sweep_id, str) or sweep_id not in self._sweeps:
                raise ValueError(f"未分配的 sweep_id: {sweep_id!r}")
            scope_dir = self._sweeps_dir / sweep_id
        normalized_path, _ = _validate_relative_file(
            self._path,
            relative_path,
            label=f"artifact {name!r}",
            scope_dir=scope_dir,
        )
        for item in self._manifest["artifacts"]:
            if item["name"] == name and item["sweep_id"] == sweep_id:
                raise ValueError(
                    "产物重复登记（同名同 sweep）："
                    f"name={name!r}, sweep_id={sweep_id!r}"
                )
        # 先写盘、成功后再提交内存状态。
        candidate = _copy_manifest(self._manifest)
        candidate["artifacts"].append(
            {
                "name": name,
                "relative_path": normalized_path,
                "sweep_id": sweep_id,
            }
        )
        self._write_manifest(candidate)
        self._manifest = candidate

    def finish(self, *, status: str, error: str | None = None) -> None:
        """结束运行并写入终态。

        ``completed`` 要求全部声明计划点已分配且状态为 ``completed``，并且所有
        在 ``required_artifacts`` 中声明的已启用汇总产物都已登记；否则拒绝。
        ``failed``/``aborted`` 把仍在运行的点标为失败/中止，把其余未执行的计划点
        标为 ``not_run``，保留已完成点与原错误，绝不伪装完成。

        状态迁移先在清单候选副本上完成，``manifest.json`` 写盘成功后才提交
        内存状态；写盘失败时运行保持 running（可重试持久化 ``failed``），
        绝不出现"内存已 completed、磁盘仍 running"的不可回退状态。

        Args:
            status: ``completed`` / ``failed`` / ``aborted``。
            error: 失败/中止原因；``completed`` 时必须是 None。

        Raises:
            ValueError: 状态非法、重复结束、完成条件不满足。
            OSError: manifest.json 无法持久化；此时运行状态不变，可重试。
        """
        self._ensure_active()
        if not isinstance(status, str) or status not in _FINISH_STATUSES:
            raise ValueError(
                f"status 只能是 completed/failed/aborted，得到 {status!r}"
            )
        point_updates: list[tuple[PointContext, str]] = []
        error_text: str | None = None
        candidate = _copy_manifest(self._manifest)
        if status == _RUN_STATUS_COMPLETED:
            if error is not None:
                raise ValueError("completed 运行不能携带 error")
            self._require_completion_ready()
        else:
            error_text = (
                None
                if error is None
                else _require_non_empty_str(error, "error")
            )
            point_updates = self._mark_unfinished_points(
                candidate, status, error_text
            )
        candidate["status"] = status
        candidate["finished_at_utc"] = _utc_now_iso()
        candidate["error"] = error_text
        # 写盘失败时内存与磁盘都停留在 running，_finished 保持 False，
        # 调用方仍可重试 finish(failed) 把失败尽力持久化。
        self._write_manifest(candidate)
        self._manifest = candidate
        for point, point_status in point_updates:
            point.status = point_status
        self._finished = True

    def validate_execution(
        self,
        *,
        analysis_config: AnalysisConfig | Mapping[str, Any],
        base_q: Sequence[float] | np.ndarray,
        output_options: Mapping[str, bool],
        waveform: WaveformConfig | None = None,
        backend: BackendType | None = None,
        dt: float | None = None,
        speed_ratio: float | None = None,
        point_offset: int = 0,
    ) -> None:
        """在运动前校验实际执行配置与运行声明一致。

        共享运行上下文（``run_context``）中的分析配置、基础关节角与输出开关
        是运行级声明，任何点都不得在未声明的配置上运动；给出波形/后端/dt/
        速度比例时还会按 ``point_offset`` 校验对应的声明计划点。校验失败时
        调用方必须在任何 home/step 之前拒绝执行。

        Args:
            analysis_config: 实际执行的分析配置（``AnalysisConfig`` 或字段映射）。
            base_q: 实际使用的基础关节角（长度 6 的有限向量）。
            output_options: 实际输出开关映射（五个布尔键）。
            waveform: 本点有效波形配置；给出则必须与 backend/dt/speed_ratio
                一并给出，用于计划点校验。
            backend: 本点执行后端。
            dt: 本点控制周期（秒）。
            speed_ratio: 本点速度比例。
            point_offset: 相对当前已分配点数的计划偏移；扫频预检时为频点序号。

        Raises:
            ValueError: 运行已结束、配置与声明不一致、计划点不匹配或已超出计划。
            TypeError: 参数类型非法。
        """
        self._ensure_active()
        # 1) 分析配置：先规范化为与 config.json 相同的 11 字段映射再比较
        if isinstance(analysis_config, AnalysisConfig):
            actual_analysis: dict[str, Any] = {
                name: getattr(analysis_config, name)
                for name in _ANALYSIS_FIELD_NAMES
            }
        else:
            actual_analysis = _normalize_analysis_config(analysis_config)
        analysis_diffs = [
            name
            for name in _ANALYSIS_FIELD_NAMES
            if actual_analysis[name] != self._analysis_config[name]
        ]
        if analysis_diffs:
            raise ValueError(
                "实际执行的分析配置与运行声明不一致（差异字段 "
                f"{analysis_diffs}），拒绝在未声明配置上运动"
            )

        # 2) 基础关节角
        if isinstance(base_q, np.ndarray):
            actual_base_q = _normalize_base_q(base_q.tolist())
        else:
            actual_base_q = _normalize_base_q(base_q)
        if actual_base_q != self._base_q:
            raise ValueError(
                "实际使用的基础关节角与运行声明不一致："
                f"声明 {self._base_q}，实际 {actual_base_q}，"
                "拒绝在未声明配置上运动"
            )

        # 3) 输出开关
        actual_output_options = _normalize_output_options(output_options)
        output_diffs = [
            key
            for key in _OUTPUT_OPTION_KEYS
            if actual_output_options[key] != self._output_options[key]
        ]
        if output_diffs:
            raise ValueError(
                "实际输出开关与运行声明不一致（差异键 "
                f"{output_diffs}），拒绝在未声明配置上运动"
            )

        # 4) 可选：本点有效配置必须匹配对应声明计划点
        if (
            waveform is not None
            or backend is not None
            or dt is not None
            or speed_ratio is not None
        ):
            # 显式分支让类型检查器窄化四个参数（mypy 才能确认均非 None）。
            if (
                waveform is None
                or backend is None
                or dt is None
                or speed_ratio is None
            ):
                raise ValueError(
                    "计划点校验需要同时给出 waveform/backend/dt/speed_ratio，"
                    "不允许只校验部分字段"
                )
            if not isinstance(point_offset, int) or point_offset < 0:
                raise ValueError(
                    f"point_offset 必须是非负整数，得到 {point_offset!r}"
                )
            index = len(self._points) + point_offset
            if index >= len(self._plan):
                raise ValueError(
                    "已消费完全部声明计划点，不能执行第 "
                    f"{index + 1} 个点（计划 {len(self._plan)} 个）"
                )
            actual = _make_plan_entry(
                waveform,
                backend,
                dt,
                speed_ratio,
            )
            _require_plan_match(
                self._plan[index], actual, point_index=index + 1
            )

    def validate_sweep_requirements(
        self, *, point_count: int, save_png: bool,
    ) -> None:
        """运动前核对本轮扫频的必需汇总产物已在冻结清单中声明。

        仅做非对称校验：本轮将产出 Bode（``save_png=True`` 且点数 > 0）时，
        ``required_artifacts`` 必须已声明下一个 ``sweep_index`` 的 ``bode``；
        缺失或索引不匹配则在任何目录分配/回零/step 之前拒绝。``save_png=False``
        或零点扫频不要求 Bode（不要求不存在的产物），也不降低既有声明。
        本方法只读冻结的运行级声明，绝不运行后补写清单迁就实际产物。

        Args:
            point_count: 本轮扫频计划点数（非负整数）。
            save_png: 本轮是否保存 PNG（同时控制扫频 Bode）。

        Raises:
            TypeError: 参数类型非法。
            ValueError: 运行已结束、点数非法，或缺少本轮必需产物声明。
        """
        self._ensure_active()
        if isinstance(point_count, bool) or not isinstance(
            point_count, Integral
        ):
            raise TypeError(
                f"point_count 必须是非负整数，得到 {type(point_count)!r}"
            )
        points = int(point_count)
        if points < 0:
            raise ValueError(f"point_count 必须非负，得到 {points}")
        if not isinstance(save_png, (bool, np.bool_)):
            raise TypeError(
                f"save_png 必须是布尔值，得到 {type(save_png)!r}"
            )
        if not (bool(save_png) and points > 0):
            return
        next_index = len(self._sweeps) + 1
        declared = {
            (item["name"], item["sweep_index"])
            for item in self._required_artifacts
        }
        if (_BODE_ARTIFACT_NAME, next_index) in declared:
            return
        raise ValueError(
            "运动前必需产物校验未通过：本轮扫频将产出 bode，但运行级 "
            "required_artifacts 未声明 "
            f"(name='{_BODE_ARTIFACT_NAME}', sweep_index={next_index})；"
            "拒绝在未声明汇总产物的运行上开始运动"
        )

    # ── 内部校验与状态迁移 ──

    def _ensure_active(self) -> None:
        """拒绝已结束运行上的任何变更。"""
        if self._finished:
            raise ValueError(
                f"运行 {self._run_id} 已以 {self.status} 结束，不能再修改"
            )

    def _require_running_point(
        self, point: PointContext, method_name: str
    ) -> int:
        """校验点属于本运行且仍为 running，返回其计划索引。"""
        if not isinstance(point, PointContext):
            raise TypeError(
                f"{method_name} 需要 PointContext，得到 {type(point)!r}"
            )
        if point._run is not self:
            raise ValueError("PointContext 不属于当前运行（可能来自其他 RunContext）")
        index = point._plan_index
        if index < 0 or index >= len(self._points):
            raise ValueError(f"PointContext 索引非法: {index}")
        if self._points[index] is not point:
            raise ValueError("PointContext 与本运行记录不一致")
        if point.status != _POINT_STATUS_RUNNING:
            raise ValueError(
                f"点 {point.point_id} 当前状态为 {point.status}，不能重复结束"
            )
        return index

    def _require_completion_ready(self) -> None:
        """校验 completed 的完成条件（全部点终态且必需汇总产物已登记）。"""
        missing_points = len(self._plan) - len(self._points)
        if missing_points > 0:
            raise ValueError(
                "运行尚未执行完声明计划："
                f"缺少 {missing_points} 个点（计划 {len(self._plan)}，"
                f"已分配 {len(self._points)}）"
            )
        for point in self._points:
            if point.status != _POINT_STATUS_COMPLETED:
                raise ValueError(
                    f"点 {point.point_id} 状态为 {point.status}，"
                    "不能把运行标记为 completed"
                )
        for required in self._required_artifacts:
            name = required["name"]
            sweep_index = required["sweep_index"]
            if sweep_index is None:
                expected_sweep_id: str | None = None
            elif 1 <= sweep_index <= len(self._sweeps):
                expected_sweep_id = self._sweeps[sweep_index - 1]
            else:
                raise ValueError(
                    "已启用汇总产物要求第 "
                    f"{sweep_index} 个 sweep，但运行只分配了 "
                    f"{len(self._sweeps)} 个 sweep（产物 {name!r} 未登记）"
                )
            registered = any(
                item["name"] == name
                and item["sweep_id"] == expected_sweep_id
                for item in self._manifest["artifacts"]
            )
            if not registered:
                raise ValueError(
                    "已启用的汇总产物未登记，不能标记 completed："
                    f"name={name!r}, sweep_index={sweep_index}"
                )

    def _mark_unfinished_points(
        self,
        manifest: dict[str, Any],
        run_status: str,
        error: str | None,
    ) -> list[tuple[PointContext, str]]:
        """在候选清单上把 running 点标失败/中止，未执行计划点补为 not_run。

        只修改传入的候选清单，不触碰 ``self._manifest`` 与 ``PointContext``；
        返回待提交的 ``(point, status)`` 列表，由 ``finish`` 在清单写盘成功后
        才应用到点上下文。
        """
        point_status = (
            _POINT_STATUS_ABORTED
            if run_status == _RUN_STATUS_ABORTED
            else _POINT_STATUS_FAILED
        )
        default_reason = f"运行以 {run_status} 结束"
        point_updates: list[tuple[PointContext, str]] = []
        for point in self._points:
            if point.status != _POINT_STATUS_RUNNING:
                continue
            entry = manifest["points"][point._plan_index]
            # 先耗尽已知成功文件账本（原 relative_files 优先，confirmed 补充），
            # 保证 manifest 临时写失败后 finish 仍能落盘真实成功产物，不扫描目录。
            merged_files = dict(entry.get("relative_files") or {})
            for key, value in point._confirmed_files.items():
                merged_files.setdefault(key, value)
            entry["relative_files"] = merged_files
            entry["status"] = point_status
            entry["error"] = error if error is not None else default_reason
            point_updates.append((point, point_status))
        for index in range(len(self._points), len(self._plan)):
            declared = self._plan[index]
            manifest["points"].append(
                {
                    "id": f"{index + 1:06d}",
                    "status": _POINT_STATUS_NOT_RUN,
                    "effective_config": dict(declared["effective_config"]),
                    "backend": declared["backend"],
                    "dt": declared["dt"],
                    "speed_ratio": declared["speed_ratio"],
                    "analysis_config": dict(self._analysis_config),
                    "relative_files": {},
                    "error": None,
                    "sweep_id": None,
                }
            )
        return point_updates

    def _write_manifest(
        self, manifest: Mapping[str, Any] | None = None
    ) -> None:
        """原子写入 manifest.json（失败时异常向上抛出，不静默降级）。

        Args:
            manifest: 要写盘的清单内容；None 表示写当前内存清单。
        """
        payload = self._manifest if manifest is None else manifest
        _write_json_atomic(self._manifest_path, payload)


# ── 公开工具函数 ──


def build_point_plan_entry(
    config: WaveformConfig,
    backend: BackendType,
    dt: float,
    speed_ratio: float,
) -> dict[str, Any]:
    """构造与 :func:`create_run` 计划声明一致的条目。

    调用方应在首次运动前用同一有效配置构造完整计划；``allocate_point`` 会
    逐项核对，保证运行中记录的配置不漂移。

    Args:
        config: 已由 J1 解析的波形配置。
        backend: 执行后端。
        dt: 实际控制周期（秒）。
        speed_ratio: 实际速度比例。

    Returns:
        可直接放入 ``metadata["plan"]`` 的字典。

    Raises:
        ValueError: 配置/后端/dt/speed_ratio 非法。
    """
    return _make_plan_entry(config, backend, dt, speed_ratio)


def build_run_metadata(
    *,
    mode: str,
    plan: Sequence[Mapping[str, Any]],
    output_options: Mapping[str, bool],
    base_q: Sequence[float] | np.ndarray,
    analysis_config: AnalysisConfig | Mapping[str, Any],
    sweep_point_counts: Sequence[int] = (),
    batch_config_source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 :func:`create_run` 需要的运行级元数据（三处入口共用的单点实现）。

    本函数是纯构造：不创建目录、不查询 Git、不加载模型、不读取实际产物；
    只按 ``create_run`` 相同的口径规范化 plan/输出开关/base_q/分析配置，并按
    运行模式推导 ``required_artifacts``。``experiment.py``、单点 CLI 与批量
    入口必须共用本函数，不允许各自维护第二份必需产物声明（M01/R6-12）。

    必需产物规则：

    - ``single``：无汇总产物要求（空列表）。
    - ``sweep``：``save_png=True`` 且本轮点数 > 0 时要求该 sweep 的 ``bode``。
    - ``batch``：始终要求 ``results_csv``；启用 PNG 时要求 ``all_joints_bode``
      与 ``bandwidth_summary`` 两张汇总图；启用 PNG 且某 sweep 有点时再要求该
      sweep 的 ``bode``。``sweep_point_counts`` 按计划中 sweep 的顺序给出
      （0 点 sweep 不产生 Bode）；其和小于计划点数时，剩余点按独立单点计划
      处理，不要求 Bode。

    Args:
        mode: ``single`` / ``sweep`` / ``batch``。
        plan: ``build_point_plan_entry`` 条目序列，顺序即执行顺序。
        output_options: 五项保存/打印开关的完整布尔映射。
        base_q: 形状 (6,) 的有限基础关节角（接受 ndarray 或序列）。
        analysis_config: 分析器配置对象或其映射。
        sweep_point_counts: 各 sweep 的点数（batch 非空计划必填）。
        batch_config_source: 批量配置来源与显式 CLI 覆盖；仅 batch 模式允许。

    Returns:
        可直接传给 :func:`create_run` 的 metadata 映射；字段与次序保持既有
        ``experiment._build_run_metadata`` / CLI 手工构造结果的契约一致。

    Raises:
        TypeError: 参数类型非法。
        ValueError: mode/plan/开关/点数非法，或缺少 batch 的 sweep 点数声明。
    """
    normalized_mode = _require_non_empty_str(mode, "mode")
    if normalized_mode not in _RUN_MODES:
        raise ValueError(
            f"mode 只能是 single/sweep/batch，得到 {normalized_mode!r}"
        )
    if isinstance(plan, (str, bytes)) or not isinstance(plan, Sequence):
        raise TypeError(f"plan 必须是计划条目序列，得到 {type(plan)!r}")
    plan_entries = [_normalize_plan_entry(item) for item in plan]
    normalized_options = _normalize_output_options(output_options)
    base_q_values: object
    if isinstance(base_q, np.ndarray):
        base_q_values = base_q.reshape(-1).tolist()
    else:
        base_q_values = base_q
    normalized_base_q = _normalize_base_q(base_q_values)
    analysis_mapping: object = analysis_config
    if isinstance(analysis_config, AnalysisConfig):
        analysis_mapping = asdict(analysis_config)
    normalized_analysis = _normalize_analysis_config(analysis_mapping)
    if batch_config_source is not None and not isinstance(
        batch_config_source, Mapping
    ):
        raise TypeError(
            "batch_config_source 必须是映射或 None，得到 "
            f"{type(batch_config_source)!r}"
        )
    normalized_batch_source = _normalize_batch_config_source(
        batch_config_source
    )
    if normalized_mode != "batch" and normalized_batch_source is not None:
        raise ValueError("batch_config_source 只能用于 batch 模式")

    if isinstance(sweep_point_counts, (str, bytes)) or not isinstance(
        sweep_point_counts, Sequence
    ):
        raise TypeError(
            "sweep_point_counts 必须是整数序列，得到 "
            f"{type(sweep_point_counts)!r}"
        )
    counts: list[int] = []
    for item in sweep_point_counts:
        if isinstance(item, bool) or not isinstance(item, Integral):
            raise TypeError(
                f"sweep_point_counts 含非整数项 {type(item)!r}"
            )
        value = int(item)
        if value < 0:
            raise ValueError(f"sweep_point_counts 不允许负数，得到 {value}")
        counts.append(value)
    total_points = sum(counts)
    if total_points > len(plan_entries):
        raise ValueError(
            "sweep_point_counts 总数 "
            f"{total_points} 超过计划点数 {len(plan_entries)}"
        )
    if normalized_mode == "sweep" and not counts and plan_entries:
        # 单 sweep 运行未显式给出点数时，按整份计划属于同一 sweep 推断
        # （与 experiment.run_sweep 自建运行的历史声明一致）。
        counts = [len(plan_entries)]
    if normalized_mode == "batch" and plan_entries and not counts:
        raise ValueError(
            "batch 模式含非空计划时必须提供 sweep_point_counts，"
            "才能在运动前冻结每个 sweep 的 Bode 声明"
        )

    save_png = normalized_options["save_png"]
    required_artifacts: list[dict[str, Any]] = []
    if normalized_mode == "batch":
        required_artifacts.append(
            {"name": _RESULTS_CSV_ARTIFACT_NAME, "sweep_index": None}
        )
        if save_png:
            required_artifacts.extend(
                [
                    {
                        "name": _ALL_JOINTS_BODE_ARTIFACT_NAME,
                        "sweep_index": None,
                    },
                    {
                        "name": _BANDWIDTH_SUMMARY_ARTIFACT_NAME,
                        "sweep_index": None,
                    },
                ]
            )
            required_artifacts.extend(
                {
                    "name": _BODE_ARTIFACT_NAME,
                    "sweep_index": index + 1,
                }
                for index, count in enumerate(counts)
                if count > 0
            )
    elif normalized_mode == "sweep" and save_png and plan_entries:
        required_artifacts.append(
            {"name": _BODE_ARTIFACT_NAME, "sweep_index": 1}
        )

    metadata: dict[str, Any] = {
        "mode": normalized_mode,
        "plan": plan_entries,
        "output_options": normalized_options,
        "base_q": normalized_base_q,
        "analysis_config": normalized_analysis,
    }
    if normalized_mode == "batch":
        metadata["batch_config_source"] = normalized_batch_source
    metadata["required_artifacts"] = _normalize_required_artifacts(
        required_artifacts
    )
    return metadata


def create_run(
    output_root: Path,
    metadata: Mapping[str, Any],
    *,
    run_id: str | None = None,
) -> RunContext:
    """排他创建一次运行目录并冻结有效配置与完整执行计划。

    Args:
        output_root: 输出根目录（不存在时创建）；运行目录为
            ``<output_root>/<run_id>``。
        metadata: 运行级有效配置声明，严格白名单：

            - ``mode``: ``single`` / ``sweep`` / ``batch``；
            - ``plan``: 完整执行点计划（``build_point_plan_entry`` 列表），
              顺序即执行顺序；
            - ``output_options``: 五项保存/打印开关的完整布尔映射；
            - ``base_q``: 形状 (6,) 的有限基础关节角；
            - ``analysis_config``: 注入 ``MetricsAnalyzer.config`` 的 11 字段
              映射（本函数用 J2a ``AnalysisConfig`` 校验并规范化）；
            - ``analysis_version``: 分析契约版本（默认 J2a 版本）；
            - ``batch_config_source``: 批量配置来源与显式 CLI 覆盖
              （``{"path": str|None, "overrides": Mapping}``）；
            - ``required_artifacts``: 已启用汇总产物声明
              （``{"name": str, "sweep_index": int|None}`` 列表），
              ``finish(completed)`` 据此校验登记。
        run_id: 显式运行 ID（单级安全名称）；None 时自动生成 UTC 时间 +
            uuid4。显式 ID 冲突时拒绝，不覆盖。

    Returns:
        已初始化（config.json 与 manifest.json 已写入）的运行上下文；
        ``ctx.path`` 始终是绝对路径。

    Raises:
        ValueError: metadata 非法、plan 非法、run_id 非法。
        FileExistsError: 显式 run_id 已存在。
    """
    normalized = _normalize_metadata(metadata)
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    created_at = _utc_now_iso()
    if run_id is None:
        run_path, resolved_run_id = _create_auto_run_dir(root)
    else:
        resolved_run_id = _require_run_id(run_id)
        run_path = root / resolved_run_id
        try:
            run_path.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(
                f"运行目录已存在，拒绝覆盖: {run_path}"
            ) from exc
    (run_path / "points").mkdir(exist_ok=False)
    (run_path / "sweeps").mkdir(exist_ok=False)
    # 对外约定的运行目录始终是绝对路径（resolve 后不受 cwd 变化影响），
    # 与 _relative_artifact_path 等基于 resolve 的比较保持一致。
    run_path = run_path.resolve()
    code_sha, code_dirty, code_source_error = _collect_code_source()
    return RunContext(
        path=run_path,
        run_id=resolved_run_id,
        mode=normalized["mode"],
        plan=normalized["plan"],
        output_options=normalized["output_options"],
        base_q=normalized["base_q"],
        analysis_config=normalized["analysis_config"],
        analysis_version=normalized["analysis_version"],
        batch_config_source=normalized["batch_config_source"],
        required_artifacts=normalized["required_artifacts"],
        code_sha=code_sha,
        code_dirty=code_dirty,
        code_source_error=code_source_error,
        created_at_utc=created_at,
    )


# ── metadata / 计划规范化 ──


def _normalize_metadata(metadata: object) -> dict[str, Any]:
    """校验并规范化 create_run 的运行级元数据。"""
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata 必须是映射，得到 {type(metadata)!r}")
    unknown = sorted(
        str(key) for key in set(metadata) - _METADATA_KEYS
    )
    if unknown:
        raise ValueError(f"metadata 含未允许的键 {unknown}")
    required_keys = (
        "mode",
        "plan",
        "output_options",
        "base_q",
        "analysis_config",
    )
    missing = [name for name in required_keys if name not in metadata]
    if missing:
        raise ValueError(f"metadata 缺少必需键 {missing}")
    mode = _require_non_empty_str(metadata["mode"], "mode")
    if mode not in _RUN_MODES:
        raise ValueError(f"mode 只能是 single/sweep/batch，得到 {mode!r}")
    plan_raw = metadata["plan"]
    if isinstance(plan_raw, (str, bytes)) or not isinstance(
        plan_raw, Sequence
    ):
        raise TypeError(f"plan 必须是计划条目序列，得到 {type(plan_raw)!r}")
    plan = [_normalize_plan_entry(item) for item in plan_raw]
    output_options = _normalize_output_options(metadata["output_options"])
    base_q = _normalize_base_q(metadata["base_q"])
    analysis_config = _normalize_analysis_config(
        metadata["analysis_config"]
    )
    analysis_version = _require_non_empty_str(
        metadata.get("analysis_version", ANALYSIS_CONTRACT_VERSION),
        "analysis_version",
    )
    batch_config_source = _normalize_batch_config_source(
        metadata.get("batch_config_source")
    )
    required_artifacts = _normalize_required_artifacts(
        metadata.get("required_artifacts", [])
    )
    return {
        "mode": mode,
        "plan": plan,
        "output_options": output_options,
        "base_q": base_q,
        "analysis_config": analysis_config,
        "analysis_version": analysis_version,
        "batch_config_source": batch_config_source,
        "required_artifacts": required_artifacts,
    }


def _normalize_plan_entry(entry: object) -> dict[str, Any]:
    """校验单个执行点计划条目。"""
    if not isinstance(entry, Mapping):
        raise TypeError(f"计划条目必须是映射，得到 {type(entry)!r}")
    unknown = sorted(str(key) for key in set(entry) - _PLAN_ENTRY_KEYS)
    if unknown:
        raise ValueError(f"计划条目含未允许的键 {unknown}")
    missing = [
        name for name in _PLAN_ENTRY_KEYS if name not in entry
    ]
    if missing:
        raise ValueError(f"计划条目缺少字段 {missing}")
    effective = _normalize_effective_config(
        entry["effective_config"], label="计划条目 effective_config"
    )
    return _make_plan_entry(
        _mapping_to_waveform_config(effective),
        _require_backend(entry["backend"]),
        entry["dt"],
        entry["speed_ratio"],
    )


def _make_plan_entry(
    config: WaveformConfig,
    backend: object,
    dt: object,
    speed_ratio: object,
) -> dict[str, Any]:
    """把有效配置与运行参数规范化为计划条目。"""
    if not isinstance(config, WaveformConfig):
        raise TypeError(f"config 必须是 WaveformConfig，得到 {type(config)!r}")
    return {
        "effective_config": _config_to_mapping(config),
        "backend": _require_backend(backend).value,
        "dt": _require_positive_float(dt, "dt"),
        "speed_ratio": _require_speed_ratio(speed_ratio),
    }


def _normalize_effective_config(
    value: object, *, label: str
) -> dict[str, Any]:
    """校验并规范化有效波形配置映射（字段与 WaveformConfig 完全一致）。"""
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} 必须是映射，得到 {type(value)!r}")
    unknown = sorted(
        str(key) for key in set(value) - set(_WAVEFORM_FIELDS)
    )
    if unknown:
        raise ValueError(f"{label} 含未允许的字段 {unknown}")
    missing = [name for name in _WAVEFORM_FIELDS if name not in value]
    if missing:
        raise ValueError(f"{label} 缺少字段 {missing}")
    waveform = _require_waveform(value["waveform"])
    joint_idx = _require_joint_index(value["joint_idx"], f"{label}.joint_idx")
    frequency = _require_finite_float(
        value["frequency_hz"], f"{label}.frequency_hz"
    )
    amplitude = _require_finite_float(
        value["amplitude_rad"], f"{label}.amplitude_rad"
    )
    if amplitude < 0.0:
        raise ValueError(f"{label}.amplitude_rad 必须 ≥ 0，得到 {amplitude!r}")
    offset = _require_finite_float(
        value["offset_rad"], f"{label}.offset_rad"
    )
    duration = _require_positive_float(
        value["duration_s"], f"{label}.duration_s"
    )
    end_frequency = _optional_finite_float(
        value["end_frequency_hz"], f"{label}.end_frequency_hz"
    )
    step_target = _optional_finite_float(
        value["step_target_rad"], f"{label}.step_target_rad"
    )
    if waveform == WaveformType.CHIRP.value:
        if end_frequency is None or end_frequency <= 0.0:
            raise ValueError(
                f"{label} 为 CHIRP 时必须给出有限 > 0 的终频"
            )
    elif end_frequency is not None:
        raise ValueError(
            f"{label} 非 CHIRP 时 end_frequency_hz 必须为 None"
        )
    if waveform == WaveformType.STEP.value:
        if step_target is None:
            raise ValueError(f"{label} 为 STEP 时必须给出 step_target_rad")
    elif step_target is not None:
        raise ValueError(f"{label} 非 STEP 时 step_target_rad 必须为 None")
    return {
        "waveform": waveform,
        "joint_idx": joint_idx,
        "frequency_hz": frequency,
        "amplitude_rad": amplitude,
        "offset_rad": offset,
        "duration_s": duration,
        "end_frequency_hz": end_frequency,
        "step_target_rad": step_target,
    }


def _config_to_mapping(config: WaveformConfig) -> dict[str, Any]:
    """把 WaveformConfig 转为规范化有效配置映射。"""
    return _normalize_effective_config(
        {
            "waveform": config.waveform,
            "joint_idx": config.joint_idx,
            "frequency_hz": config.frequency_hz,
            "amplitude_rad": config.amplitude_rad,
            "offset_rad": config.offset_rad,
            "duration_s": config.duration_s,
            "end_frequency_hz": config.end_frequency_hz,
            "step_target_rad": config.step_target_rad,
        },
        label="WaveformConfig",
    )


def _mapping_to_waveform_config(
    effective: Mapping[str, Any],
) -> WaveformConfig:
    """把规范化有效配置映射还原为 WaveformConfig。"""
    return WaveformConfig(
        waveform=WaveformType(str(effective["waveform"])),
        joint_idx=int(effective["joint_idx"]),
        frequency_hz=float(effective["frequency_hz"]),
        amplitude_rad=float(effective["amplitude_rad"]),
        offset_rad=float(effective["offset_rad"]),
        duration_s=float(effective["duration_s"]),
        end_frequency_hz=effective["end_frequency_hz"],
        step_target_rad=effective["step_target_rad"],
    )


def _copy_plan_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """深拷贝一份计划条目（避免调用方后续修改影响清单）。"""
    return {
        "effective_config": dict(entry["effective_config"]),
        "backend": entry["backend"],
        "dt": entry["dt"],
        "speed_ratio": entry["speed_ratio"],
    }


def _copy_required_artifact(entry: Mapping[str, Any]) -> dict[str, Any]:
    """拷贝必需汇总产物声明。"""
    return {"name": entry["name"], "sweep_index": entry["sweep_index"]}


def _require_plan_match(
    expected: Mapping[str, Any],
    actual: Mapping[str, Any],
    *,
    point_index: int,
) -> None:
    """核对 allocate_point 实际参数与预声明计划一致。"""
    expected_cfg = expected["effective_config"]
    actual_cfg = actual["effective_config"]
    if expected_cfg != actual_cfg:
        diffs = [
            name
            for name in _WAVEFORM_FIELDS
            if expected_cfg[name] != actual_cfg[name]
        ]
        raise ValueError(
            f"第 {point_index} 个点的有效配置与声明计划不一致（差异字段 "
            f"{diffs}），拒绝在未声明配置上运动"
        )
    for name in ("backend", "dt", "speed_ratio"):
        if expected[name] != actual[name]:
            raise ValueError(
                f"第 {point_index} 个点的 {name} 与声明计划不一致："
                f"声明 {expected[name]!r}，实际 {actual[name]!r}"
            )


# ── 输出选项 / 分析配置 / 批量来源 ──


def _normalize_output_options(value: object) -> dict[str, bool]:
    """校验运行级有效输出选项（五项开关完整且为 bool）。"""
    if not isinstance(value, Mapping):
        raise TypeError(
            f"output_options 必须是映射，得到 {type(value)!r}"
        )
    unknown = sorted(
        str(key) for key in set(value) - set(_OUTPUT_OPTION_KEYS)
    )
    if unknown:
        raise ValueError(f"output_options 含未允许的键 {unknown}")
    result: dict[str, bool] = {}
    for name in _OUTPUT_OPTION_KEYS:
        if name not in value:
            raise ValueError(f"output_options 缺少键 {name!r}")
        option = value[name]
        if not isinstance(option, bool):
            raise TypeError(
                f"output_options[{name!r}] 必须是 bool，得到 {option!r}"
            )
        result[name] = option
    return result


def _normalize_analysis_config(value: object) -> dict[str, Any]:
    """用 J2a AnalysisConfig 校验分析配置并导出规范化映射。"""
    if not isinstance(value, Mapping):
        raise TypeError(
            f"analysis_config 必须是映射，得到 {type(value)!r}"
        )
    unknown = sorted(
        str(key) for key in set(value) - set(_ANALYSIS_FIELD_NAMES)
    )
    if unknown:
        raise ValueError(f"analysis_config 含未知字段 {unknown}")
    missing = [name for name in _ANALYSIS_FIELD_NAMES if name not in value]
    if missing:
        raise ValueError(f"analysis_config 缺少字段 {missing}")
    kwargs = {
        name: value[name] for name in _ANALYSIS_FIELD_NAMES
    }
    try:
        analysis_config = AnalysisConfig(**kwargs)
    except TypeError as exc:
        raise ValueError(
            f"analysis_config 字段与 J2a AnalysisConfig 不匹配: {exc}"
        ) from exc
    return {
        name: getattr(analysis_config, name)
        for name in _ANALYSIS_FIELD_NAMES
    }


def _normalize_batch_config_source(
    value: object,
) -> dict[str, Any] | None:
    """校验批量配置来源与显式覆盖（可选）。"""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise TypeError(
            f"batch_config_source 必须是映射或 None，得到 {type(value)!r}"
        )
    allowed = {"path", "overrides"}
    unknown = sorted(str(key) for key in set(value) - allowed)
    if unknown:
        raise ValueError(f"batch_config_source 含未允许的键 {unknown}")
    path_value = value.get("path")
    if path_value is not None:
        path_value = _require_non_empty_str(
            path_value, "batch_config_source.path"
        )
    overrides = value.get("overrides")
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, Mapping):
        raise TypeError(
            "batch_config_source.overrides 必须是映射，"
            f"得到 {type(overrides)!r}"
        )
    try:
        safe_overrides = _json_safe(dict(overrides))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"batch_config_source.overrides 必须是 JSON 可序列化映射: {exc}"
        ) from exc
    return {"path": path_value, "overrides": safe_overrides}


def _normalize_required_artifacts(value: object) -> list[dict[str, Any]]:
    """校验已启用汇总产物声明。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(
            f"required_artifacts 必须是序列，得到 {type(value)!r}"
        )
    result: list[dict[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise TypeError(
                f"required_artifacts[{index}] 必须是映射，"
                f"得到 {type(item)!r}"
            )
        unknown = sorted(
            str(key) for key in set(item) - {"name", "sweep_index"}
        )
        if unknown:
            raise ValueError(
                f"required_artifacts[{index}] 含未允许的键 {unknown}"
            )
        name = item.get("name")
        if not isinstance(name, str) or not _SAFE_NAME_PATTERN.fullmatch(
            name
        ):
            raise ValueError(
                f"required_artifacts[{index}].name 必须是单级安全名称，"
                f"得到 {name!r}"
            )
        sweep_index = item.get("sweep_index")
        if sweep_index is not None:
            if (
                isinstance(sweep_index, bool)
                or not isinstance(sweep_index, Integral)
            ):
                raise ValueError(
                    f"required_artifacts[{index}].sweep_index 必须是整数或 "
                    f"None，得到 {sweep_index!r}"
                )
            sweep_index = int(sweep_index)
            if sweep_index < 1:
                raise ValueError(
                    f"required_artifacts[{index}].sweep_index 必须 ≥ 1，"
                    f"得到 {sweep_index!r}"
                )
        result.append({"name": name, "sweep_index": sweep_index})
    return result


def _normalize_base_q(value: object) -> list[float]:
    """校验基础关节角为长度 6 的有限序列。"""
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise TypeError(f"base_q 必须是长度为 6 的序列，得到 {type(value)!r}")
    if len(value) != 6:
        raise ValueError(f"base_q 长度必须为 6，得到 {len(value)}")
    return [
        _require_finite_float(item, f"base_q[{index}]")
        for index, item in enumerate(value)
    ]


# ── 指标与文件索引 ──


def _copy_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """深拷贝内存清单，用于"先改候选、写盘成功再提交"的状态迁移。"""
    return copy.deepcopy(dict(manifest))


def _require_metrics_match(
    effective_config: Mapping[str, Any], metrics: object
) -> None:
    """校验 Metrics 的波形与目标关节和点有效配置一致。"""
    if not isinstance(metrics, Metrics):
        raise TypeError(f"metrics 必须是 Metrics，得到 {type(metrics)!r}")
    waveform = effective_config["waveform"]
    if metrics.waveform.value != waveform:
        raise ValueError(
            "metrics.waveform 与点有效配置不一致："
            f"{metrics.waveform.value!r} != {waveform!r}"
        )
    joint_idx = effective_config["joint_idx"]
    if metrics.target_joint != joint_idx:
        raise ValueError(
            "metrics.target_joint 与点有效配置不一致："
            f"{metrics.target_joint!r} != {joint_idx!r}"
        )


def _metrics_payload(metrics: Metrics) -> dict[str, Any]:
    """把 J2a Metrics 转为严格 JSON 指标载荷（None→null）。"""
    return {
        "waveform": metrics.waveform.value,
        "target_joint": metrics.target_joint,
        "rmse_rad": metrics.rmse_rad,
        "max_error_rad": metrics.max_error_rad,
        "mean_error_rad": metrics.mean_error_rad,
        "amplitude_ratio": metrics.amplitude_ratio,
        "phase_lag_deg": metrics.phase_lag_deg,
        "rise_time_s": metrics.rise_time_s,
        "settling_time_s": metrics.settling_time_s,
        "overshoot_pct": metrics.overshoot_pct,
        "steady_state_error_rad": metrics.steady_state_error_rad,
        "analysis_version": metrics.analysis_version,
        "analysis_method": metrics.analysis_method,
        "analysis_timebase": metrics.analysis_timebase,
        "analysis_window_s": (
            None
            if metrics.analysis_window_s is None
            else list(metrics.analysis_window_s)
        ),
        "metric_status": dict(metrics.metric_status),
        "metric_reasons": dict(metrics.metric_reasons),
    }


def _validate_files_mapping(
    files: Mapping[str, str] | None,
    *,
    run_path: Path,
    label: str,
    scope_dir: Path,
) -> dict[str, str]:
    """校验显式文件映射并把路径规范化为相对运行目录 POSIX 路径。"""
    if files is None:
        return {}
    if not isinstance(files, Mapping):
        raise TypeError(f"{label} 必须是映射或 None，得到 {type(files)!r}")
    result: dict[str, str] = {}
    for key, value in files.items():
        key_text = _require_non_empty_str(key, f"{label} 的键")
        if key_text == "metrics":
            raise ValueError(f"{label} 不允许使用保留键 'metrics'")
        if key_text in result:
            raise ValueError(f"{label} 含重复键 {key_text!r}")
        normalized_path, _ = _validate_relative_file(
            run_path,
            value,
            label=f"{label}[{key_text}]",
            scope_dir=scope_dir,
        )
        result[key_text] = normalized_path
    return result


def _validate_relative_file(
    run_path: Path,
    value: object,
    *,
    label: str,
    scope_dir: Path | None = None,
) -> tuple[str, Path]:
    """校验相对文件路径：单级相对、位于运行目录内、文件存在。"""
    text = _require_non_empty_str(value, label)
    if "\\" in text:
        raise ValueError(f"{label} 不接受反斜杠路径: {text!r}")
    raw = Path(text)
    if raw.is_absolute():
        raise ValueError(f"{label} 必须是相对路径: {text!r}")
    if any(part in ("..", "") for part in raw.parts):
        raise ValueError(f"{label} 不允许路径穿越: {text!r}")
    run_resolved = run_path.resolve()
    resolved = (run_resolved / raw).resolve()
    try:
        relative = resolved.relative_to(run_resolved)
    except ValueError as exc:
        raise ValueError(
            f"{label} 路径不在运行目录内: {text!r}"
        ) from exc
    if scope_dir is not None:
        scope_resolved = scope_dir.resolve()
        try:
            resolved.relative_to(scope_resolved)
        except ValueError as exc:
            raise ValueError(
                f"{label} 路径不在对应目录内: {text!r}"
            ) from exc
    if not resolved.is_file():
        raise ValueError(f"{label} 文件不存在或不是普通文件: {text!r}")
    return relative.as_posix(), resolved


# ── JSON 序列化与原子写 ──


def _json_safe(value: object) -> Any:
    """递归转为严格 JSON 可序列化值；非有限浮点直接拒绝。

    合法 ``None`` 保持为 ``null``；NaN/±Inf 是非法指标值，序列化边界必须
    显式拒绝并走失败路径，绝不静默转成 null（否则会写出"合法 null +
    metric_status=valid"的自相矛盾指标）。
    """
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (np.integer, Integral)):
        return int(value)
    if isinstance(value, (float, np.floating, Real)):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(
                f"JSON 序列化拒绝非有限浮点: {number!r}"
                "（非有限数值不能写入指标）"
            )
        return number
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"JSON 映射的键必须是字符串，得到 {key!r}")
            result[key] = _json_safe(item)
        return result
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise TypeError(f"JSON 不支持的类型: {type(value)!r}")


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """同目录临时文件 + os.replace 原子写入严格 JSON。"""
    safe_payload = _json_safe(payload)
    text = json.dumps(
        safe_payload, ensure_ascii=False, indent=2, allow_nan=False
    )
    temp_path = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


# ── 运行身份与代码来源 ──


def _utc_now_iso() -> str:
    """当前 UTC 时间 ISO-8601 字符串（秒精度，Z 后缀）。"""
    return (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )


def _require_run_id(value: object) -> str:
    """校验显式运行 ID 为单级安全名称。"""
    if not isinstance(value, str):
        raise TypeError(f"run_id 必须是字符串，得到 {type(value)!r}")
    if not _SAFE_NAME_PATTERN.fullmatch(value):
        raise ValueError(
            "run_id 只能是单级安全名称（字母数字开头，允许 . _ -，"
            f"不含路径分隔符），得到 {value!r}"
        )
    return value


def _create_auto_run_dir(output_root: Path) -> tuple[Path, str]:
    """自动生成 UTC 时间 + uuid4 的运行 ID，并排他创建目录。"""
    for _ in range(_RUN_ID_MAX_ATTEMPTS):
        candidate = (
            f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}Z-"
            f"{uuid.uuid4().hex}"
        )
        run_path = output_root / candidate
        try:
            run_path.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        return run_path, candidate
    raise RuntimeError(
        f"连续 {_RUN_ID_MAX_ATTEMPTS} 次生成运行 ID 均冲突，拒绝继续"
    )


def _collect_code_source() -> tuple[str | None, bool | None, str | None]:
    """从实际任务工作树只读获取 HEAD SHA 与 dirty 状态。

    Returns:
        ``(code_sha, code_dirty, code_source_error)``；读取失败时对应字段为
        None 并给出原因，绝不伪造 clean。
    """
    project_root = Path(__file__).resolve().parents[2]
    errors: list[str] = []
    code_sha = _git_rev_parse(project_root, errors)
    code_dirty = _git_status_dirty(project_root, errors)
    error_text = "；".join(errors) if errors else None
    return code_sha, code_dirty, error_text


def _run_git(
    project_root: Path, args: Sequence[str]
) -> subprocess.CompletedProcess[str]:
    """只读执行 git 子命令（不写仓库、不交互）。"""
    return subprocess.run(
        ["git", "-C", str(project_root), *args],
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_S,
        check=False,
    )


def _git_rev_parse(project_root: Path, errors: list[str]) -> str | None:
    """读取 git HEAD 完整 SHA。"""
    try:
        completed = _run_git(project_root, ["rev-parse", "HEAD"])
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"git rev-parse HEAD 执行异常: {exc}")
        return None
    if completed.returncode != 0:
        errors.append(
            "git rev-parse HEAD 失败（退出码 "
            f"{completed.returncode}）: {completed.stderr.strip()[:200]}"
        )
        return None
    candidate = completed.stdout.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40,64}", candidate):
        errors.append("git rev-parse HEAD 输出不是 40–64 位十六进制 SHA")
        return None
    return candidate


def _git_status_dirty(project_root: Path, errors: list[str]) -> bool | None:
    """读取工作树 dirty 状态（含未跟踪业务文件；忽略 .workflow 等忽略项）。"""
    try:
        completed = _run_git(
            project_root,
            ["status", "--porcelain", "--untracked-files=normal"],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"git status 执行异常: {exc}")
        return None
    if completed.returncode != 0:
        errors.append(
            "git status 失败（退出码 "
            f"{completed.returncode}）: {completed.stderr.strip()[:200]}"
        )
        return None
    return bool(
        [line for line in completed.stdout.splitlines() if line.strip()]
    )


# ── 基础类型校验 ──


def _require_non_empty_str(value: object, field_name: str) -> str:
    """校验非空字符串。"""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} 必须是非空字符串，得到 {value!r}")
    return value


def _require_finite_float(value: object, field_name: str) -> float:
    """校验非 bool 有限实数并返回 Python float。"""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field_name} 必须是实数，得到 {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{field_name} 必须是有限实数，得到 {value!r}")
    return result


def _require_positive_float(value: object, field_name: str) -> float:
    """校验有限正实数。"""
    result = _require_finite_float(value, field_name)
    if result <= 0.0:
        raise ValueError(f"{field_name} 必须是有限正数，得到 {result!r}")
    return result


def _optional_finite_float(
    value: object, field_name: str
) -> float | None:
    """校验可选有限实数（None 保持 None）。"""
    if value is None:
        return None
    return _require_finite_float(value, field_name)


def _require_speed_ratio(value: object) -> float:
    """校验速度比例在 (0, 1.0]。"""
    result = _require_finite_float(value, "speed_ratio")
    if not 0.0 < result <= 1.0:
        raise ValueError(
            f"speed_ratio 必须在 (0, 1.0]，得到 {result!r}"
        )
    return result


def _require_joint_index(value: object, field_name: str) -> int:
    """校验关节索引为 0–5 的非 bool 整数。"""
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{field_name} 必须是整数，得到 {value!r}")
    result = int(value)
    if not 0 <= result <= 5:
        raise ValueError(f"{field_name} 必须在 0–5 内，得到 {result!r}")
    return result


def _require_waveform(value: object) -> str:
    """校验波形为 WaveformType 或其字符串值，统一返回字符串值。"""
    if isinstance(value, WaveformType):
        return value.value
    if isinstance(value, str):
        try:
            return WaveformType(value).value
        except ValueError as exc:
            raise ValueError(f"未知波形类型: {value!r}") from exc
    raise ValueError(f"波形必须是 WaveformType 或字符串，得到 {value!r}")


def _require_backend(value: object) -> BackendType:
    """校验后端为 BackendType 或其字符串值。"""
    if isinstance(value, BackendType):
        return value
    if isinstance(value, str):
        try:
            return BackendType(value)
        except ValueError as exc:
            raise ValueError(f"未知后端类型: {value!r}") from exc
    raise ValueError(
        f"backend 必须是 BackendType 或字符串，得到 {value!r}"
    )
