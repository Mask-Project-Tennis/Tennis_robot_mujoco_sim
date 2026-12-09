# ruff: noqa: I001, PLC0414, BLE001
# D1 契约 §6 要求显式 `import X as X` 重导出；生成器保留原文件 typing
# 导入与分组风格。BLE001/TRY004/SIM102 为拆分前旧代码既有告警，
# 行为不变，仅在此保留（记入报告）。

"""产物回放（构建 bundle、按关节名重建状态、viewer 可视化）。

依赖图最上层：``... ← materialization ← replay``。MuJoCo / viewer 只在
函数内延迟导入，保证 ``import src.sim.artifacts`` 不触发重型依赖。

新协议（T3）跨代一致性：
* :func:`build_replay_bundle` 在**一次** :class:`ArtifactReadSession` 会话内
  完成“读取视图 → 来源校验 → 配置重建 → 模型校验 → 模型快照物化 →
  构建 bundle”，模型依赖物化到私有临时目录后才退出会话释放锁。
* 新协议 bundle 构建成功后，模块级注册表记录 ``(规范化产物目录,
  generation_id)``，并用 ``weakref.finalize`` 在 bundle 析构时清理；该绑定
  只能由受控构建入口产生，调用者无法仅凭字符串冒充“已校验”。
* :func:`replay_episode_artifacts` 在新协议下传入 ``bundle`` 时，必须已登记、
  目录（``resolve()`` 后）与产物目录一致、代与当前提交清单代一致，否则抛
  :class:`ArtifactIntegrityError`；``bundle=None`` 时在会话内构建并登记。
* 旧格式（legacy）不强制绑定，保持原有行为。

S5 起本模块还承载 :func:`replay_r1d_episode`：R1D 旧 stage3 runner 的内存数组
被动查看器回放（只可视化、不读写产物），从 ``src/sim/r1d_runner.py`` 归位。
"""

from __future__ import annotations

import logging
import time
import weakref
from pathlib import Path
from typing import Any, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - 仅类型检查
    from src.sim.v12_robot_adapter import V12RobotBundle

from src.sim.artifacts.types import (
    ARTIFACT_COMMIT_NAME as ARTIFACT_COMMIT_NAME,
    ArtifactIntegrityError as ArtifactIntegrityError,
    EpisodeArtifacts as EpisodeArtifacts,
    EpisodeReplayResult as EpisodeReplayResult,
)
from src.sim.artifacts.transaction import (
    ArtifactReadSession as ArtifactReadSession,
    canonical_target_dir as canonical_target_dir,
    read_commit_manifest as read_commit_manifest,
)
from src.sim.artifacts.validation import (
    _artifacts_from_view as _artifacts_from_view,
    _verify_and_resolve_sources as _verify_and_resolve_sources,
    _verify_loaded_model as _verify_loaded_model,
    load_episode_artifacts as load_episode_artifacts,
)
from src.sim.artifacts.materialization import (
    _build_replay_bundle_with_snapshot as _build_replay_bundle_with_snapshot,
    _replay_config as _replay_config,
)

_LOGGER = logging.getLogger(__name__)

#: 新协议 bundle 的受控代际绑定：``id(bundle) -> (规范化产物目录, generation)``。
#: 只允许 :func:`_register_bundle_generation` 写入；``weakref.finalize`` 在
#: bundle 析构时清理，避免注册表无界增长。
_BUNDLE_GENERATIONS: dict[int, tuple[Path, str]] = {}
def _forget_bundle_generation(key: int) -> None:
    """弱引用终结器：bundle 析构时移除其代际绑定。"""
    _BUNDLE_GENERATIONS.pop(key, None)
def _register_bundle_generation(
    bundle: V12RobotBundle,
    directory: Path,
    generation_id: str | None,
) -> None:
    """登记新协议 bundle 的 ``(规范化产物目录, generation)`` 绑定。

    绑定只能由受控构建入口（:func:`build_replay_bundle` /
    :func:`replay_episode_artifacts`）产生；旧格式（``generation_id`` 为
    None）不登记，保持旧行为。
    """
    if generation_id is None:
        return
    key = id(bundle)
    _BUNDLE_GENERATIONS[key] = (
        canonical_target_dir(directory),
        str(generation_id),
    )
    try:
        weakref.finalize(bundle, _forget_bundle_generation, key)
    except TypeError:  # pragma: no cover - 不可弱引用时退化为进程内驻留
        _LOGGER.warning(
            "bundle 不支持弱引用，代际绑定将在进程内保留：%s", type(bundle).__name__
        )
def _verify_bundle_generation(
    bundle: V12RobotBundle,
    directory: Path,
    generation_id: str | None,
) -> None:
    """校验新协议传入 bundle 的受控代际绑定（T3）。

    Raises:
        ArtifactIntegrityError: bundle 未登记、绑定目录不一致、绑定代与当前
            产物代不一致（产物已被新代覆盖），或无法读取当前提交清单。
    """
    key = id(bundle)
    binding = _BUNDLE_GENERATIONS.get(key)
    if binding is None:
        raise ArtifactIntegrityError(
            "回放传入的 bundle 不是受控构建入口产生的已登记实例，"
            "无法证明其与当前产物同代，拒绝复用（新协议）"
        )
    bound_directory, bound_generation = binding
    target_directory = canonical_target_dir(directory)
    if bound_directory != target_directory:
        raise ArtifactIntegrityError(
            "回放传入的 bundle 绑定目录与目标产物目录不一致，拒绝复用："
            f"{bound_directory} != {target_directory}"
        )
    manifest_path = target_directory / ARTIFACT_COMMIT_NAME
    try:
        manifest_generation = str(
            read_commit_manifest(manifest_path).get("generation_id")
        )
    except (OSError, ValueError) as exc:
        raise ArtifactIntegrityError(
            f"回放产物目录缺少可读提交清单，无法核对 bundle 代：{manifest_path}（{exc}）"
        ) from exc
    if bound_generation != manifest_generation:
        raise ArtifactIntegrityError(
            "回放传入的 bundle 与当前产物代不一致（产物已被新代覆盖，"
            f"拒绝拿旧数组/旧模型回放）：bundle={bound_generation}，"
            f"当前={manifest_generation}"
        )
def build_replay_bundle(output_dir: Path) -> V12RobotBundle:
    """读取产物并构建回放用机器人 bundle（不打开 viewer）。

    新协议（T3）在**单次**受控读取会话内完成：清单/哈希/数组物化 → 严格
    来源解析 → 配置重建 → 模型文件复核 → 快照模型物化（私有临时目录）→
    构建 bundle；退出会话后才释放产物锁。构建成功后登记 ``(产物目录,
    generation)`` 绑定，供 :func:`replay_episode_artifacts` 拒绝跨代复用。

    快照模型优先：``_resolved_model_path`` 选中模型快照时，先把快照 XML
    物化为临时 XML/profile 再构建（快照目录不含 mesh 资产），保证加载的
    几何来自快照而不是被改动/删除的外部模型（评审 R11）。旧格式只有快照
    模型缺失、回退到外部模型时才直接使用原配置。

    Raises:
        ArtifactIntegrityError: 新协议清单/快照/依赖闭包缺失或被篡改，
            或模型无法严格解析。
        ValueError: 旧格式快照/外部来源哈希不一致、实际加载模型被篡改，
            或快照模型物化失败。
    """
    directory = Path(output_dir)
    with ArtifactReadSession(directory) as session:
        view = session.load_view()
        artifacts = _artifacts_from_view(view, directory)
        payload = artifacts.payload
        sources = _verify_and_resolve_sources(
            payload, directory, strict=not view.legacy
        )
        config = _replay_config(payload, sources)
        model_path = _verify_loaded_model(payload, sources)
        bundle = _build_replay_bundle_with_snapshot(
            artifacts, sources, config, model_path
        )
        generation_id = view.generation_id
        legacy = view.legacy
    # 模型依赖已物化到私有临时目录（生命周期绑定 bundle），此处才释放锁。
    if not legacy:
        _register_bundle_generation(bundle, directory, generation_id)
    return bundle
def _replay_frames(
    execution: Any,
    bundle: V12RobotBundle,
    artifacts: EpisodeArtifacts,
    joint_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """逐帧按名写入状态并 FK，返回 (ball_positions, racket_positions)。"""
    from src.sim.v12_robot_adapter import ReplayState  # 延迟导入

    n = len(joint_names)
    X = artifacts.X
    ball_pos = artifacts.ball_pos
    ball_vel = artifacts.ball_vel
    frames = int(X.shape[0])
    racket_positions = np.zeros((frames, 3), dtype=float)
    for frame in range(frames):
        state = ReplayState(
            joint_positions={
                name: float(X[frame, index]) for index, name in enumerate(joint_names)
            },
            joint_velocities={
                name: float(X[frame, n + index])
                for index, name in enumerate(joint_names)
            },
            ball_position=np.asarray(ball_pos[frame], dtype=float),
            ball_velocity=np.asarray(ball_vel[frame], dtype=float),
        )
        bundle.set_replay_state(state)
        execution.update_kinematics()
        racket_positions[frame] = np.asarray(execution.get_ee_pos(), dtype=float)
    return np.asarray(ball_pos, dtype=float), racket_positions
def _visualize_replay(
    execution: Any,
    bundle: V12RobotBundle,
    artifacts: EpisodeArtifacts,
    joint_names: list[str],
    speed: float,
    dt: float,
) -> None:
    """用 passive viewer 按 ``speed`` 倍速循环播放已保存的轨迹。"""
    import mujoco
    import mujoco.viewer

    X = artifacts.X
    frames = int(X.shape[0])
    if frames <= 0:
        return
    playback = float(speed) if speed and speed > 0 else 1.0
    with mujoco.viewer.launch_passive(
        execution.model, execution.data
    ) as viewer:
        viewer.cam.distance = 2.8
        viewer.cam.elevation = -15.0
        viewer.cam.azimuth = 135.0
        viewer.cam.lookat[:] = [0.0, 0.0, 0.8]
        start = time.perf_counter()
        frame = 0
        while viewer.is_running():
            elapsed = time.perf_counter() - start
            idx = int(elapsed * playback / max(float(dt), 1e-9))
            if idx >= frames:
                start = time.perf_counter()
                idx = 0
            if idx != frame:
                frame = idx
                from src.sim.v12_robot_adapter import ReplayState

                n = len(joint_names)
                state = ReplayState(
                    joint_positions={
                        name: float(X[frame, i])
                        for i, name in enumerate(joint_names)
                    },
                    joint_velocities={
                        name: float(X[frame, n + i])
                        for i, name in enumerate(joint_names)
                    },
                    ball_position=np.asarray(artifacts.ball_pos[frame], dtype=float),
                    ball_velocity=np.asarray(artifacts.ball_vel[frame], dtype=float),
                )
                bundle.set_replay_state(state)
                execution.update_kinematics()
                mujoco.mj_forward(execution.model, execution.data)
                viewer.sync()
            time.sleep(min(float(dt) / playback, 0.02))
def replay_episode_artifacts(
    output_dir: Path,
    *,
    speed: float = 1.0,
    viewer: bool = True,
    bundle: V12RobotBundle | None = None,
) -> EpisodeReplayResult:
    """只读回放一个已保存的 v2 回合产物。

    回放按关节名写入状态（不依赖 qpos 布局），默认 1.0 倍速；慢放必须
    显式传入 ``speed < 1``。回放**不会**改写 JSON/NPZ、也不会重新判定
    命中或合成反弹。

    新协议（T3）在受控读取会话内重新核对 generation：传入的 ``bundle``
    必须由受控入口构建且登记为本目录/本代，否则明确拒绝；``bundle=None``
    时在会话内构建并登记。帧状态重建在锁内完成（数组已完整物化），
    viewer 播放放到锁外，避免长时间占用产物锁。

    Args:
        output_dir: 产物目录。
        speed: 播放倍速（默认 1.0；仅 viewer=True 时生效）。
        viewer: 是否打开被动查看器（False 时纯计算）。
        bundle: 可选的已构建 bundle（避免重复建模）；新协议下必须已登记
            且与当前产物同目录、同代。

    Returns:
        :class:`EpisodeReplayResult`（含 payload、球/拍位置历史与倍速）。

    Raises:
        ArtifactIntegrityError: 新协议清单/安全证据/来源校验失败，或传入
            bundle 未登记/跨目录/跨代。
        FileNotFoundError: 旧格式产物 JSON/NPZ 缺失。
        ValueError: 旧格式快照/外部来源哈希不一致，或缺 ``input_sha256``
            校验项。
    """
    directory = Path(output_dir)
    with ArtifactReadSession(directory) as session:
        view = session.load_view()
        artifacts = _artifacts_from_view(view, directory)
        payload = artifacts.payload
        sources = _verify_and_resolve_sources(
            payload, directory, strict=not view.legacy
        )
        config = _replay_config(payload, sources)
        model_path = _verify_loaded_model(payload, sources)
        if bundle is not None:
            if not view.legacy:
                _verify_bundle_generation(bundle, directory, view.generation_id)
        else:
            bundle = _build_replay_bundle_with_snapshot(
                artifacts, sources, config, model_path
            )
            if not view.legacy:
                _register_bundle_generation(bundle, directory, view.generation_id)
        execution = bundle.execution
        joint_names = [str(name) for name in payload["joint_names"]]
        ball_positions, racket_positions = _replay_frames(
            execution, bundle, artifacts, joint_names
        )
    viewer_opened = False
    if viewer:
        try:
            _visualize_replay(
                execution,
                bundle,
                artifacts,
                joint_names,
                speed=speed,
                dt=float(payload.get("dt", 0.005)),
            )
            viewer_opened = True
        except Exception as exc:  # pragma: no cover - 无显示环境时降级
            _LOGGER.warning("回放 viewer 不可用（降级为纯计算）：%s", exc)
    return EpisodeReplayResult(
        payload=payload,
        ball_positions=ball_positions,
        racket_positions=racket_positions,
        speed=float(speed),
        viewer_opened=viewer_opened,
        directory=directory,
    )


# ---------------------------------------------------------------------------
# R1D 内存数组被动查看器回放（S5：从 ``src/sim/r1d_runner.py`` 归位）
# ---------------------------------------------------------------------------


def replay_r1d_episode(
    execution: Any,
    X: np.ndarray,
    ball_pos: np.ndarray,
    ball_vel: np.ndarray,
    dt: float,
    *,
    speed: float = 0.2,
) -> None:
    """用 MuJoCo 被动查看器循环回放 R1D 回合（慢放，仅可视化）。

    与 :func:`replay_episode_artifacts` 不同，本入口直接消费调用方已持有的
    内存数组（旧 stage3 runner 的组件历史），不读取、不校验、也不改写任何
    已保存产物；viewer 不可用时只记警告并返回，不影响回合结果与产物。

    Args:
        execution: ``ProfileSimEnv`` 执行环境（提供 model/data 与
            ``set_arm_state``/``set_ball_state``）。
        X: 关节状态序列，形状 ``(N+1, 14)``。
        ball_pos: 球位置序列，形状 ``(N+1, 3)``。
        ball_vel: 球速度序列，形状 ``(N+1, 3)``。
        dt: 物理步长（秒）。
        speed: 播放倍率（默认 0.2，即 5 倍慢放；R1D 回合物理时长仅
            约 0.5 s，真实速度会一闪而过）。

    Returns:
        None。窗口关闭或无法启动查看器时返回（后者只记警告）。
    """
    try:
        import mujoco.viewer
    except ImportError as exc:  # pragma: no cover - 依赖缺失的防御分支
        _LOGGER.warning("无法导入 mujoco.viewer，跳过 R1D 回放: %s", exc)
        return

    n = min(len(X), len(ball_pos), len(ball_vel))
    if n <= 0:
        _LOGGER.warning("R1D 回放无有效帧，跳过")
        return

    playback_speed = max(float(speed), 1e-3)
    try:
        with mujoco.viewer.launch_passive(
            execution.model, execution.data
        ) as viewer:
            viewer.cam.distance = 2.8
            viewer.cam.elevation = -15.0
            viewer.cam.azimuth = 135.0
            viewer.cam.lookat[:] = (0.0, 0.0, 0.8)

            start = time.perf_counter()
            last_frame = -1
            while viewer.is_running():
                frame = int((time.perf_counter() - start) * playback_speed / dt)
                if frame >= n:
                    # 末帧停留约 0.8 s，然后从头循环，方便反复观察
                    if frame >= n + int(0.8 / dt):
                        start = time.perf_counter()
                        frame = 0
                    else:
                        frame = n - 1
                if frame != last_frame:
                    execution.set_arm_state(X[frame])
                    execution.set_ball_state(ball_pos[frame], ball_vel[frame])
                    viewer.sync()
                    last_frame = frame
                time.sleep(0.005)
    except Exception as exc:  # pragma: no cover - 无显示/驱动异常时不影响产物
        _LOGGER.warning("R1D 回放窗口启动失败（产物已正常写出）: %s", exc)
