"""运行上下文状态机：PointContext 之外的 RunContext 与 create_run。

RunContext 是运行目录/清单/有效配置的唯一状态提交者：候选清单先原子写成功，
再把内存状态切到候选；点级已确认文件账本（``_confirmed_files``）与未完成点
标记在拆分后保持原语义。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np

from src.joint_test.parameters import normalize_joint_idx
from src.joint_test.run_artifacts.contracts import (
    _ANALYSIS_FIELD_NAMES,
    _BODE_ARTIFACT_NAME,
    _FINISH_STATUSES,
    _OUTPUT_OPTION_KEYS,
    _POINT_STATUS_ABORTED,
    _POINT_STATUS_COMPLETED,
    _POINT_STATUS_FAILED,
    _POINT_STATUS_NOT_RUN,
    _POINT_STATUS_RUNNING,
    _RUN_STATUS_ABORTED,
    _RUN_STATUS_COMPLETED,
    _RUN_STATUS_RUNNING,
    _SAFE_NAME_PATTERN,
    CONFIG_FILE_NAME,
    MANIFEST_FILE_NAME,
    MANIFEST_SCHEMA,
    METRICS_FILE_NAME,
    PointContext,
)
from src.joint_test.run_artifacts.metadata import _metrics_payload
from src.joint_test.run_artifacts.normalization import (
    _copy_manifest,
    _copy_plan_entry,
    _copy_required_artifact,
    _make_plan_entry,
    _normalize_analysis_config,
    _normalize_base_q,
    _normalize_metadata,
    _normalize_output_options,
    _require_metrics_match,
    _require_non_empty_str,
    _require_plan_match,
)
from src.joint_test.run_artifacts.persistence import (
    _atomic_write,
    _create_auto_run_dir,
    _require_run_id,
    _utc_now_iso,
    _validate_files_mapping,
    _validate_relative_file,
)
from src.joint_test.run_artifacts.provenance import _collect_code_source
from src.joint_test.types import (
    AnalysisConfig,
    BackendType,
    Metrics,
    WaveformConfig,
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
        _atomic_write(path / CONFIG_FILE_NAME, config_payload)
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
        _atomic_write(point.path / METRICS_FILE_NAME, payload)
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
        _atomic_write(self._manifest_path, payload)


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
