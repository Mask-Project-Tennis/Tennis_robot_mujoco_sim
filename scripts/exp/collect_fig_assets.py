#!/usr/bin/env python3
"""collect_fig_assets —— 图资产收集（重规划计时统计 + 图资产 NPZ 扫描）。

T8a 扩展：数据根/输出目录/机器人配置/超时可注入，R1D 与旧 RM65 共用同一入口。

两部分均为前台快速任务，产物落盘后立即可用:

1. 计时（fig7 数据源）: 两条序列
   - sync（默认配置）: DEBUG 级 ``REPLAN step=N ... t=XXms``
   - async（--async-replan, 仅 RM65）: INFO 级 ``ASYNC_PLAN done: ... t=XXms``
   输出 ``<output>/timing.json``（含 by_iters 分解与首次规划）
2. NPZ 扫描（fig3/4/8 + 视频素材）: 4 类目标 run
   - RM65 路径：``--dump-trajectory`` 落盘 NPZ
   - R1D 路径：``--output <dir>`` 跑完后从 ``v12_episode.json`` 判定物理命中，
     复制该目录下的 episode NPZ 作为图资产
   命中目标类别且 episode 时长达标（wall >= min_wall_s）即保存
   → ``<output>/raw/*.npz``

R1D 图资产消费正常 V12 配置面（``--robot-config``/``--runtime-config``/
``--task-config``，按需 ``--racket-config``/``--task-overrides``），产物走
``--output``；不再转发旧固定任务命令（``--sim-task-config``），本脚本不提供
旧命令路由。

R1D 来球参数按生产解析器判定的 ``serve.mode`` 选择（``main`` 只解析一次配置面）：
默认（``target_box``/``serve_box`` 等）保留 ``--serve-box --ball-speed 9`` 的
随机采样行为；``serve.mode=fixed``（如 ``--task-config
configs/r1d_v12_fixed_right.yaml``）的来球初态完全由配置定义，脚本不注入这两个
采样参数，也不把 fixed 翻译成 serve-box 数值。

默认输出 ``experiment_data/exp18_fig_assets``（旧 RM65 默认不变）；
R1D 论文 smoke 建议 ``--output <run_root>/exp18_fig_assets``。

用法:
    python scripts/exp/collect_fig_assets.py                        # 全量（旧默认根）
    python scripts/exp/collect_fig_assets.py --timing-episodes 1 \
        --async-episodes 1 --scan-cap 2                             # 冒烟
    python scripts/exp/collect_fig_assets.py \
        --data-root experiment_data/r1d_v12_parity/paper_smoke/batch \
        --output experiment_data/r1d_v12_parity/paper_smoke/exp18_fig_assets \
        --robot-config configs/robots/r1d_right.yaml \
        --runtime-config configs/robots/r1d_v12_runtime_right.yaml \
        --racket-config configs/rackets/blade100_v9_reference.yaml
    # R1D 原生固定任务（fixed 来球；不传 --racket-config，球拍取 runtime 旧圆盘）
    python scripts/exp/collect_fig_assets.py \
        --output experiment_data/r1d_v12_parity/paper_smoke/exp18_fig_assets_fixed \
        --robot-config configs/robots/r1d_right.yaml \
        --runtime-config configs/robots/r1d_sim_runtime_right.yaml \
        --task-config configs/r1d_v12_fixed_right.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT))

from scripts.exp.batch_runner import parse_result_line
from src.sim.artifacts import (
    ARTIFACT_JSON_NAME,
    ArtifactBusyError,
    ArtifactIntegrityError,
    IncompleteArtifactError,
)
from src.sim.artifacts.consumer_io import open_consumer_artifacts
from src.sim.configuration.resolution import (
    _FIXED_SERVE_CLI_CONFLICT_FLAGS,
    resolve_v12_config,
)
from src.sim.hit_detection import determine_hit_from_type

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("collect_fig_assets")

V12 = PROJECT / "scripts" / "rm65_mpc_v12.py"
DEFAULT_DATA_ROOT = PROJECT / "experiment_data"
DEFAULT_OUTPUT_NAME = "exp18_fig_assets"

# 同步重规划（step=0 为 INFO, 稳态为 DEBUG）与异步求解日志
SYNC_RE = re.compile(
    r"REPLAN step=(\d+) k_hit=(-?\d+) iters=(\d+) horizon=(\d+) t=(\d+)ms")
ASYNC_RE = re.compile(
    r"ASYNC_PLAN done: step=(\d+) k_hit=(-?\d+) iters=(\d+) "
    r"horizon=(\d+) t=(\d+)ms")
RESULT_RE = re.compile(r"__RESULT__: (.+)")
STEP_RE = re.compile(r"__STEP_TIMING__: (.+)")
LAT_RE = re.compile(r"__STEP_LATENCIES__: (.+)")
RUN_TIMEOUT_S = 180

BASE_9MS: dict[str, Any] = {"--serve-box": None, "--ball-speed": 9, "--no-plot": None}

#: 脚本默认注入的发球采样参数（``BASE_9MS``）；fixed 来球模式不得注入它们，
#: 否则生产解析器会以“fixed 与显式发球采样 CLI 冲突”拒绝整条命令。
_DEFAULT_SERVE_SAMPLE_KEYS: tuple[str, ...] = ("--serve-box", "--ball-speed")

#: fixed 来球模式与显式发球采样 CLI 的冲突清单：直接复用生产解析器
#: ``src.sim.configuration.resolution._FIXED_SERVE_CLI_CONFLICT_FLAGS`` 的同一
#: 事实来源，避免消费者侧再维护第二份清单（两者漂移会导致“接受后忽略”）。
_FIXED_SERVE_CONFLICT_FLAGS: frozenset[str] = frozenset(
    flag for _dest, flag in _FIXED_SERVE_CLI_CONFLICT_FLAGS
)

# 图资产四类目标 run；min_wall_s 过滤早退 episode（噪声大时 0.2s 空采样早退）
TARGETS: list[dict[str, Any]] = [
    {
        "name": "a_hit_clean",
        "want": "hit", "min_wall_s": 1.0,
        "desc": "基线 9 m/s 干净命中（fig3 走廊示意 + fig4 基准 + 视频）",
        "params": dict(BASE_9MS),
    },
    {
        "name": "b_hit_space_perturb",
        "want": "hit", "min_wall_s": 1.0,
        "desc": "空间扰动 0.1m 命中（fig4 对照 + fig8 走廊激活）",
        "params": {**BASE_9MS, "--random-perturb": None, "--perturb-sign": "random",
                   "--space-perturb-m": 0.1, "--space-perturb-min-m": 0.0},
    },
    {
        "name": "c_miss_combined_perturb",
        "want": "miss", "min_wall_s": 1.0,
        "desc": "t=50ms + s=0.2m 组合扰动 miss（fig8 失败模式 + 视频）",
        "params": {**BASE_9MS, "--random-perturb": None, "--perturb-sign": "random",
                   "--time-perturb-ms": 50, "--time-perturb-min-ms": 0,
                   "--space-perturb-m": 0.2, "--space-perturb-min-m": 0.0},
    },
    {
        "name": "d_hit_noise_kf",
        "want": "hit", "min_wall_s": 1.0,
        "desc": "噪声 σp=0.02 + KF 命中（fig8 感知面板备选）",
        "params": {**BASE_9MS, "--obs-noise-pos": 0.02, "--obs-noise-vel": 0.2,
                   "--obs-use-kf": None},
    },
]

# R1D 版四类目标：R1D 共享 CLI 面不接受 RM65 专属 flag，
# 扰动/噪声改用 --task-overrides（固定幅度，与 RM65 random 幅度为近似等价）
_TARGETS_R1D: list[dict[str, Any]] = [
    {
        "name": "a_hit_clean",
        "want": "hit", "min_wall_s": 1.0,
        "desc": "R1D 基线 9 m/s 干净命中（fig3/fig4 + 视频）",
        "params": dict(BASE_9MS),
    },
    {
        "name": "b_hit_space_perturb",
        "want": "hit", "min_wall_s": 1.0,
        "desc": "R1D 空间扰动 0.1m 命中（fig4 对照 + fig8 走廊激活；固定幅度近似）",
        "params": {**BASE_9MS, "--task-overrides": [
            "mpc.space_perturb_m=0.1",
            "mpc.spatial_perturb_target=hitpoint",
        ]},
    },
    {
        "name": "c_miss_combined_perturb",
        "want": "miss", "min_wall_s": 1.0,
        "desc": "R1D t=50ms + s=0.2m 组合扰动 miss（fig8 失败模式）",
        "params": {**BASE_9MS, "--task-overrides": [
            "mpc.time_perturb_s=0.05",
            "mpc.space_perturb_m=0.2",
        ]},
    },
    {
        "name": "d_hit_noise_kf",
        "want": "hit", "min_wall_s": 1.0,
        "desc": "R1D 噪声 σp=0.02 + KF 命中（fig8 感知面板备选）",
        "params": {**BASE_9MS, "--task-overrides": [
            "perception.obs_noise_pos=0.02",
            "perception.obs_noise_vel=0.2",
            "perception.obs_use_kf=true",
        ]},
    },
]


@dataclass(frozen=True)
class FigAssetPaths:
    """图资产目录与超时（数据根/输出可注入，R1D 输出本次根）。"""

    out_dir: Path
    raw_dir: Path
    timing_log_dir: Path
    run_timeout_s: float = RUN_TIMEOUT_S


def resolve_paths(
    data_root: Path | str | None = None,
    output: Path | str | None = None,
    timeout_s: float | None = None,
) -> FigAssetPaths:
    """解析图资产目录：默认保持旧 RM65 根 ``experiment_data/exp18_fig_assets``。

    Args:
        data_root: 数据根（默认 <repo>/experiment_data）。
        output: 直接指定图资产输出目录（优先于 data_root/exp18_fig_assets）。
        timeout_s: 单 episode 超时秒数（默认 180）。

    Returns:
        目录与超时配置。
    """
    root = Path(data_root) if data_root is not None else DEFAULT_DATA_ROOT
    out_dir = (Path(output) if output is not None
               else root / DEFAULT_OUTPUT_NAME)
    raw_dir = out_dir / "raw"
    return FigAssetPaths(
        out_dir=out_dir,
        raw_dir=raw_dir,
        timing_log_dir=raw_dir / "timing_logs",
        run_timeout_s=float(timeout_s if timeout_s is not None else RUN_TIMEOUT_S),
    )


def build_robot_args(
    robot_config: str | Path | None = None,
    runtime_config: str | Path | None = None,
    racket_config: str | Path | None = None,
    position_mode: bool = False,
    task_config: str | Path | None = None,
) -> list[str]:
    """把机器人配置透传参数拼成 argv 片段（R1D/RM65 共用）。

    Args:
        robot_config: 机器人描述 YAML（``--robot-config``）。
        runtime_config: 运行参数 YAML（``--runtime-config``）。
        racket_config: 球拍配置 YAML（``--racket-config``）。
        position_mode: True 时追加 ``--position-mode``。
        task_config: 原生任务覆盖 YAML（``--task-config``，R1D 固定/覆盖配置）。

    Returns:
        透传参数 argv 片段（顺序：robot/runtime/task/racket/position-mode）。
    """
    args: list[str] = []
    for flag, value in (("--robot-config", robot_config),
                        ("--runtime-config", runtime_config),
                        ("--task-config", task_config),
                        ("--racket-config", racket_config)):
        if value:
            args += [flag, str(value)]
    if position_mode:
        args.append("--position-mode")
    return args


def is_r1d_robot(robot_config: str | Path | None) -> bool:
    """按 robot-config 文件名判定是否 R1D 入口（r1d_*.yaml）。"""
    return bool(robot_config) and Path(str(robot_config)).name.startswith("r1d")


def _repo_relative_path(path: str | Path | None) -> Path | None:
    """把配置路径解析为仓库根相对形式（与子进程 ``cwd=PROJECT`` 一致）。"""
    if path is None:
        return None
    candidate = Path(str(path)).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT / candidate
    return candidate


def resolve_serve_mode(
    robot_config: str | Path | None,
    runtime_config: str | Path | None,
    task_config: str | Path | None = None,
    racket_config: str | Path | None = None,
) -> str:
    """用生产 V12 解析入口判定来球模式（fixed/随机采样判定唯一入口）。

    只喂配置面（robot/runtime/task/racket），不喂目标自身的发球采样参数与
    ``--task-overrides``：fixed/非 fixed 判定必须只看配置面，不能被目标条件
    或扰动项影响。R1D 注册表缺省（runtime/task/racket）由生产解析器补齐，
    因此与 V12 CLI 的解析语义完全一致。

    Args:
        robot_config: ``--robot-config`` 机器人描述路径。
        runtime_config: ``--runtime-config`` 运行参数路径。
        task_config: ``--task-config`` 原生任务覆盖路径。
        racket_config: ``--racket-config`` 球拍配置路径。

    Returns:
        ``serve.mode``（如 ``"target_box"`` / ``"serve_box"`` / ``"fixed"``）。

    Raises:
        ValueError: 配置面非法（如 task_config 与机器人不匹配、fixed 缺初态）。
        FileNotFoundError: 显式给出的配置文件不存在。
        OSError: 配置文件读取失败。
    """
    namespace = argparse.Namespace(
        robot_config=_repo_relative_path(robot_config),
        runtime_config=_repo_relative_path(runtime_config),
        task_config=_repo_relative_path(task_config),
        racket_config=_repo_relative_path(racket_config),
    )
    explicit = frozenset(
        dest for dest, value in (
            ("robot_config", namespace.robot_config),
            ("runtime_config", namespace.runtime_config),
            ("task_config", namespace.task_config),
            ("racket_config", namespace.racket_config),
        ) if value is not None
    )
    config = resolve_v12_config(namespace, explicit)
    return str(config.serve_config.get("mode", ""))


def serve_params_for_mode(
    params: dict[str, Any],
    *,
    fixed_serve: bool,
) -> dict[str, Any]:
    """按生产解析出的来球模式选择 episode 参数（集中一处，避免重复）。

    * 非 fixed（默认）：原样返回，保持 ``BASE_9MS`` 随机采样行为逐字不变；
    * fixed：剔除脚本默认注入的 ``--serve-box`` / ``--ball-speed``——fixed 的
      来球位置/速度完全由配置定义，不做“翻译成 serve-box 数值”；其余显式
      发球采样参数属于非法混用，直接 ValueError（不静默修正）。

    Args:
        params: 目标/计时条件参数（``{"--flag": value, "--开关": None}``）。
        fixed_serve: 生产解析结果是否为 ``serve.mode=fixed``。

    Returns:
        按模式选择后的参数副本（不修改入参）。

    Raises:
        ValueError: fixed 模式仍显式给出其它发球采样参数。
    """
    selected = dict(params)
    if not fixed_serve:
        return selected
    for key in _DEFAULT_SERVE_SAMPLE_KEYS:
        selected.pop(key, None)
    conflicts = sorted(set(selected) & _FIXED_SERVE_CONFLICT_FLAGS)
    if conflicts:
        raise ValueError(
            "serve.mode=fixed 的来球初态由配置固定，目标参数不能显式给出"
            f"发球采样参数 {conflicts}（不能接受后忽略）"
        )
    return selected


def _append_params(cmd: list[str], params: dict[str, Any]) -> None:
    """把 CLI 参数字典追加到 argv；列表值展开为重复 flag。"""
    for key, val in params.items():
        if isinstance(val, (list, tuple)):
            for item in val:
                cmd += [str(key), str(item)]
            continue
        cmd.append(str(key))
        if val is not None:
            cmd.append(str(val))


def build_episode_cmd(
    params: dict[str, Any],
    *,
    dump_path: str | Path | None = None,
    robot_args: Sequence[str] = (),
    is_r1d: bool = False,
    output_dir: str | Path | None = None,
    fixed_serve: bool = False,
) -> list[str]:
    """构造单个 V12 episode 的命令（集中一处，便于测试）。

    Args:
        params: 条件 CLI 参数（{"--flag": value, "--开关": None}），全部是
            正常 V12 配置参数（发球模式/球速/``--task-overrides`` 等）。
        dump_path: RM65 的 ``--dump-trajectory`` 输出路径（R1D 忽略）。
        robot_args: 机器人配置透传参数（见 build_robot_args）。
        is_r1d: True 时使用 R1D 产物路径（``--output``），不传 dump 参数。
        output_dir: R1D 单 episode 输出目录。
        fixed_serve: 生产解析出的 ``serve.mode=fixed``；True 时由
            :func:`serve_params_for_mode` 剔除默认发球采样参数。

    Returns:
        完整 argv（首元素为当前 Python 解释器）。

    Raises:
        ValueError: ``fixed_serve=True`` 时 params 仍含其它发球采样参数。
    """
    cmd = [sys.executable, str(V12), *[str(a) for a in robot_args]]
    _append_params(cmd, serve_params_for_mode(params, fixed_serve=fixed_serve))
    if is_r1d:
        if output_dir is not None:
            cmd += ["--output", str(output_dir)]
    elif dump_path is not None:
        cmd += ["--dump-trajectory", str(dump_path)]
    return cmd


def _ensure_mujoco_libpath() -> str:
    """定位 mujoco 动态库目录并注入 LD_LIBRARY_PATH（不 import mujoco）。

    Returns:
        定位到的库目录字符串（未找到时为空串）。
    """
    try:
        out = subprocess.run(
            [sys.executable, "-c",
             "import site; print(site.getsitepackages()[0])"],
            capture_output=True, text=True, timeout=30, check=False,
        )
        libdir = Path(out.stdout.strip()) / "mujoco"
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""
    if not any(libdir.glob("libmujoco.so*")):
        return ""
    cur = os.environ.get("LD_LIBRARY_PATH", "")
    if str(libdir) not in cur.split(":"):
        os.environ["LD_LIBRARY_PATH"] = (
            f"{libdir}:{cur}" if cur else str(libdir))
    return str(libdir)


def run_episode(
    params: dict[str, Any],
    dump_path: str | Path | None = None,
    *,
    paths: FigAssetPaths | None = None,
    robot_args: Sequence[str] = (),
    is_r1d: bool = False,
    output_dir: str | Path | None = None,
    fixed_serve: bool = False,
) -> tuple[str, dict[str, Any], float]:
    """运行单个 V12 episode，返回（完整输出, 指标字段, 墙钟秒）。

    Args:
        params: CLI 参数字典（{"--flag": value, "--开关": None}）。
        dump_path: 非 None 时传给 RM65 的 --dump-trajectory。
        paths: 目录/超时配置（None 用旧默认根）。
        robot_args: 机器人配置透传参数。
        is_r1d: True 时走 R1D 产物路径（--output）。
        output_dir: R1D 单 episode 输出目录。
        fixed_serve: 生产解析出的 ``serve.mode=fixed``（来球由配置定义）。

    Returns:
        (stdout+stderr 合并文本, 解析后的指标字段, 墙钟秒)。
    """
    cfg = paths if paths is not None else resolve_paths()
    cmd = build_episode_cmd(
        params, dump_path=dump_path, robot_args=robot_args,
        is_r1d=is_r1d, output_dir=output_dir, fixed_serve=fixed_serve)
    t0 = time.perf_counter()
    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=cfg.run_timeout_s,
        cwd=str(PROJECT), encoding="utf-8", errors="replace", check=False,
    )
    wall = time.perf_counter() - t0
    text = result.stdout + result.stderr
    fields = parse_result_line(text)
    return text, fields, wall


def _stats(ms: list[int]) -> dict[str, Any]:
    """耗时样本的统计摘要（ms）。"""
    if not ms:
        return {"n": 0}
    ordered = sorted(ms)
    return {
        "n": len(ms),
        "mean_ms": round(statistics.fmean(ms), 1),
        "median_ms": round(statistics.median(ms), 1),
        "p95_ms": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
        "max_ms": max(ms),
        "min_ms": min(ms),
    }


def collect_series(
    episodes: int,
    async_mode: bool,
    tag: str,
    *,
    paths: FigAssetPaths | None = None,
    robot_args: Sequence[str] = (),
    is_r1d: bool = False,
    fixed_serve: bool = False,
) -> dict[str, Any]:
    """运行 N 个 episode，聚合重规划求解耗时（sync 或 async 序列）。

    Args:
        episodes: episode 数（seed 1..episodes）。
        async_mode: True 时加 --async-replan（仅 RM65）。
        tag: 日志文件名前缀（sync/async）。
        paths: 目录/超时配置。
        robot_args: 机器人配置透传参数。
        is_r1d: True 时用 R1D 共享 CLI 面（去掉 dump-step-* 与 async）。
        fixed_serve: 生产解析出的 ``serve.mode=fixed``；True 时计时序列同样
            不注入默认发球采样参数（来球由配置定义）。

    Returns:
        timing.json 中的一条序列记录。
    """
    cfg = paths if paths is not None else resolve_paths()
    params: dict[str, Any] = {**BASE_9MS, "--log-level": "DEBUG"}
    if not is_r1d:
        params["--dump-step-timing"] = None
        params["--dump-step-latencies"] = None
        if async_mode:
            params["--async-replan"] = None
    pattern = ASYNC_RE if async_mode and not is_r1d else SYNC_RE
    records: list[dict[str, int]] = []
    stall_rows: list[dict[str, Any]] = []
    raw_pool: list[float] = []
    per_episode: list[dict[str, Any]] = []
    for seed in range(1, episodes + 1):
        run_params = {**params, "--seed": seed}
        out_dir = None
        if is_r1d:
            out_dir = cfg.out_dir / ".tmp" / "timing" / f"{tag}_seed{seed:02d}"
        _text, fields, wall = run_episode(
            run_params,
            paths=cfg, robot_args=robot_args, is_r1d=is_r1d,
            output_dir=out_dir, fixed_serve=fixed_serve)
        hits = [dict(zip(("step", "k_hit", "iters", "horizon", "t_ms"),
                         (int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]))))
                for g in pattern.findall(_text)]
        records.extend(hits)
        m_step = STEP_RE.search(_text)
        if m_step:
            kv = dict(re.findall(r"(\S+)=(\S+)", m_step.group(1)))
            row: dict[str, Any] = {}
            for k, v in kv.items():
                if k == "n":
                    row[k] = float(v)
                elif k == "deciles":
                    row["deciles"] = [float(x) for x in v.split(",")]
                else:
                    row[k] = float(v)
            stall_rows.append(row)
        # 逐步原始耗时（真 per-step ECDF 数据源，--dump-step-latencies 输出）
        m_lat = LAT_RE.search(_text)
        if m_lat:
            raw_pool.extend(float(x) for x in m_lat.group(1).split(",") if x)
        per_episode.append({
            "seed": seed, "n_replans": len(hits), "wall_s": round(wall, 2),
            "mean_ms": (round(statistics.fmean([h["t_ms"] for h in hits]), 1)
                        if hits else None),
            "hit_type": fields.get("hit_type", fields.get("error", "?")),
        })
        cfg.timing_log_dir.mkdir(parents=True, exist_ok=True)
        (cfg.timing_log_dir / f"{tag}_seed{seed:02d}.log").write_text(
            _text, encoding="utf-8")
        logger.info("[timing:%s] seed=%d replans=%d hit=%s wall=%.1fs",
                    tag, seed, len(hits), fields.get("hit_type", "?"), wall)
        # R1D 计时 episode 只需日志/指标，产物目录用完即删，避免论文 smoke 输出膨胀
        if out_dir is not None:
            shutil.rmtree(out_dir, ignore_errors=True)

    if is_r1d:
        shutil.rmtree(cfg.out_dir / ".tmp" / "timing", ignore_errors=True)

    by_iters: dict[str, Any] = {}
    for rec in records:
        by_iters.setdefault(str(rec["iters"]), []).append(rec["t_ms"])
    # 首次规划只统计真实首解（iters>=30），不含 step=0 的 4ms JT 热身步
    n_first = sum(1 for r in records if r["step"] == 0 and r["iters"] >= 30)
    # 主循环停顿（每步墙钟）：同步 replan 阻塞步会拉长间隔, 异步保持平稳
    total_steps = int(sum(r["n"] for r in stall_rows))
    total_over = int(sum(r.get("n_over_period", 0) for r in stall_rows))
    stall: dict[str, Any] = {}
    if stall_rows:
        # 各 episode 的逐步耗时分位点池化 → 近似全样本 ECDF（实时图 (b) 面板数据源）
        pooled: list[float] = []
        for r in stall_rows:
            pooled.extend(r.get("deciles", []))
        stall = {
            "episodes": len(stall_rows),
            "total_steps": total_steps,
            "total_over_period": total_over,
            "over_ratio": round(total_over / total_steps, 5) if total_steps else 0,
            "p50_ms_mean": round(statistics.fmean(
                [r["p50"] for r in stall_rows]), 2),
            "p95_ms_mean": round(statistics.fmean(
                [r["p95"] for r in stall_rows]), 2),
            "p99_ms_max": max(r["p99"] for r in stall_rows),
            "max_ms_max": max(r["max"] for r in stall_rows),
            "deciles_pooled": sorted(pooled),
            # 逐步原始耗时池（fig8(b) 真 per-step ECDF；与 total_steps 同口径）
            "raw_pool": sorted(raw_pool),
        }
    return {
        "episodes": episodes,
        "async_mode": async_mode,
        "n_replans": len(records),
        "n_first_plan": n_first,
        "all": _stats([r["t_ms"] for r in records]),
        "first_plan": _stats([r["t_ms"] for r in records
                              if r["step"] == 0 and r["iters"] >= 30]),
        "steady_state": _stats([r["t_ms"] for r in records if r["step"] > 0]),
        "by_iters": {k: _stats(v) for k, v in sorted(
            by_iters.items(), key=lambda kv: int(kv[0]))},
        "stall": stall,
        "per_episode": per_episode,
    }


#: 新协议目录 episode NPZ 的候选受控文件：优先兼容投影，再回退主产物。
# R1D episode NPZ 选择顺序：优先规范主产物 ``v12_episode.npz``（含 racket_pos/
# X/U 等完整数组，R1D 渲染与绘图消费者需要），兼容投影 ``r1d_episode.npz`` 只在
# 旧目录缺少主产物时回退；旧 v1 文件本身与其 ``t`` 语义保持不变。
_R1D_NPZ_CANDIDATES = ("v12_episode.npz", "r1d_episode.npz")


def _r1d_hit_from_payload(payload: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """从 v12 payload 判定 hit/miss 并返回命中段（判定口径不变）。"""
    hit_payload = payload.get("hit")
    hit = hit_payload if isinstance(hit_payload, dict) else {}
    if hit.get("physical_hit"):
        return "hit", hit
    return "miss", hit


def _read_r1d_artifact(
    output_dir: Path,
) -> tuple[str, dict[str, Any], bytes | None, str]:
    """读取 R1D 产物目录的判定结果与 episode NPZ 字节。

    R1-ART-01：格式判定与读取必须在同一个 artifact 读锁范围内完成。新协议
    目录在读锁内完整物化 payload，再读清单登记的 NPZ 字节，未登记副本直接
    拒绝（T1/T3）；legacy 目录同样在锁内保持原裸读行为（``v12_episode.json``
    判定 + 优先 ``v12_episode.npz``、其次 ``r1d_episode.npz``、最后任意
    ``*.npz``）。

    Args:
        output_dir: 单次 R1D 运行的产物目录。

    Returns:
        ``(outcome, hit, npz_bytes, note)``：outcome 为 "hit"/"miss"/""（无产物
        或读取失败）；npz_bytes 为 None 表示未找到可用 NPZ；note 为失败原因
        （空字符串表示正常）。
    """
    try:
        with open_consumer_artifacts(
                output_dir, load_arrays=False, load_payload=False) as access:
            if access.legacy:
                artifact = output_dir / ARTIFACT_JSON_NAME
                if not artifact.is_file():
                    return "", {}, None, ""
                try:
                    payload = json.loads(artifact.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    return "", {}, None, ""
                outcome, hit = _r1d_hit_from_payload(payload)
                for preferred in (output_dir / "v12_episode.npz",
                                  output_dir / "r1d_episode.npz"):
                    if preferred.is_file():
                        candidates = [preferred]
                        break
                else:
                    candidates = sorted(output_dir.glob("*.npz"))
                if not candidates:
                    return outcome, hit, None, ""
                try:
                    return outcome, hit, candidates[0].read_bytes(), ""
                except OSError as exc:
                    return outcome, hit, None, f"NPZ 读取失败：{exc}"
            outcome, hit = _r1d_hit_from_payload(access.read_json())
            npz_bytes: bytes | None = None
            for name in _R1D_NPZ_CANDIDATES:
                try:
                    npz_bytes = access.read_bytes(name)
                    break
                except ArtifactIntegrityError:
                    continue
            return outcome, hit, npz_bytes, ""
    except IncompleteArtifactError as exc:
        return "", {}, None, f"产物目录存在发布中断标记，拒绝消费：{exc}"
    except ArtifactIntegrityError as exc:
        return "", {}, None, f"产物受控读取失败：{exc}"
    except ArtifactBusyError as exc:
        return "", {}, None, f"产物目录正被并发写入，拒绝消费：{exc}"
    except FileNotFoundError as exc:
        return "", {}, None, f"缺少受控产物：{exc}"
    except OSError as exc:
        return "", {}, None, f"产物读取失败：{exc}"


def scan_npz(
    scan_cap: int,
    seed_start: int,
    *,
    paths: FigAssetPaths | None = None,
    robot_args: Sequence[str] = (),
    is_r1d: bool = False,
    fixed_serve: bool = False,
) -> list[dict[str, Any]]:
    """逐 seed 扫描四类目标 run，达标即保存 NPZ。

    Args:
        scan_cap: 每个目标最多尝试的 seed 数。
        seed_start: 起始 seed。
        paths: 目录/超时配置。
        robot_args: 机器人配置透传参数。
        is_r1d: True 时用 R1D 产物路径（v12_episode.json + episode NPZ）。
        fixed_serve: 生产解析出的 ``serve.mode=fixed``；True 时目标命令不注入
            默认发球采样参数（fixed 来球初态由配置定义）。

    Returns:
        manifest 条目列表（未命中时 seed 为 None）。
    """
    cfg = paths if paths is not None else resolve_paths()
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    targets = _TARGETS_R1D if is_r1d else TARGETS
    manifest: list[dict[str, Any]] = []
    for target in targets:
        found: dict[str, Any] | None = None
        for seed in range(seed_start, seed_start + scan_cap):
            run_params = {**target["params"], "--seed": seed}
            if is_r1d:
                tmp_dir = cfg.out_dir / ".tmp" / f"{target['name']}_{seed}"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                _text, fields, wall = run_episode(
                    run_params, paths=cfg, robot_args=robot_args,
                    is_r1d=True, output_dir=tmp_dir, fixed_serve=fixed_serve)
                if "error" in fields:
                    logger.warning("[npz] %s seed=%d 运行异常: %s",
                                   target["name"], seed, fields["error"])
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    continue
                got, hit, npz_bytes, note = _read_r1d_artifact(tmp_dir)
                if note:
                    logger.warning("[npz] %s seed=%d 产物读取失败: %s",
                                   target["name"], seed, note)
                ok_time = wall >= target["min_wall_s"]
                logger.info("[npz] %s seed=%d -> %s wall=%.1fs%s",
                            target["name"], seed, got or "?", wall,
                            "" if ok_time else " (时长不足, 跳过)")
                if got == target["want"] and ok_time and npz_bytes is not None:
                    dst = cfg.raw_dir / f"{target['name']}.npz"
                    dst.write_bytes(npz_bytes)
                    found = {"name": target["name"], "desc": target["desc"],
                             "seed": seed, "outcome": got, "npz": dst.name,
                             "wall_s": round(wall, 2),
                             "hit_type": hit.get("physical_hit_type"),
                             "pos_error": hit.get("pos_error")}
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    break
                shutil.rmtree(tmp_dir, ignore_errors=True)
                if got == target["want"] and ok_time:
                    logger.warning("[npz] %s seed=%d 命中但未找到 NPZ 产物",
                                   target["name"], seed)
                continue
            tmp = cfg.out_dir / ".tmp" / f"{target['name']}_{seed}.npz"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            _text, fields, wall = run_episode(
                run_params, dump_path=str(tmp), paths=cfg,
                robot_args=robot_args)
            if "error" in fields:
                logger.warning("[npz] %s seed=%d 运行异常: %s",
                               target["name"], seed, fields["error"])
                tmp.unlink(missing_ok=True)
                continue
            hit = determine_hit_from_type(str(fields.get("hit_type", "miss")))
            got = "hit" if hit else "miss"
            ok_time = wall >= target["min_wall_s"]
            logger.info("[npz] %s seed=%d -> %s wall=%.1fs%s",
                        target["name"], seed, got, wall,
                        "" if ok_time else " (时长不足, 跳过)")
            if got == target["want"] and ok_time:
                dst = cfg.raw_dir / f"{target['name']}.npz"
                shutil.move(str(tmp), dst)
                found = {"name": target["name"], "desc": target["desc"],
                         "seed": seed, "outcome": got, "npz": dst.name,
                         "wall_s": round(wall, 2),
                         "hit_type": fields.get("hit_type"),
                         "pos_error": fields.get("pos_error")}
                break
            tmp.unlink(missing_ok=True)
        if found is None:
            logger.warning("[npz] %s: %d 个 seed 内未找到达标 %s",
                           target["name"], scan_cap, target["want"])
            manifest.append({"name": target["name"], "desc": target["desc"],
                             "seed": None, "outcome": None, "npz": None,
                             "scanned": scan_cap})
        else:
            manifest.append(found)
    return manifest


def _build_parser() -> argparse.ArgumentParser:
    """构造图资产收集 CLI 参数解析器（集中一处，便于测试断言参数面）。"""
    parser = argparse.ArgumentParser(description="图资产收集（计时 + NPZ 扫描）")
    parser.add_argument("--timing-episodes", type=int, default=30,
                        help="sync 计时 episode 数（默认 30）")
    parser.add_argument("--async-episodes", type=int, default=10,
                        help="async 计时 episode 数（默认 10；R1D 自动跳过）")
    parser.add_argument("--scan-cap", type=int, default=40,
                        help="NPZ 扫描每目标最大 seed 数（默认 40）")
    parser.add_argument("--seed-start", type=int, default=1)
    parser.add_argument("--skip-npz", action="store_true",
                        help="跳过 NPZ 扫描（只重跑计时/停顿序列时用）")
    parser.add_argument("--data-root", type=Path, default=None,
                        help="数据根目录（默认 <repo>/experiment_data）")
    parser.add_argument("--output", type=Path, default=None,
                        help="图资产输出目录（默认 <data-root>/exp18_fig_assets）")
    parser.add_argument("--timeout", type=float, default=None,
                        help=f"单 episode 超时秒数（默认 {RUN_TIMEOUT_S}）")
    parser.add_argument("--robot-config", default=None, help="机器人描述透传")
    parser.add_argument("--runtime-config", default=None, help="运行参数透传")
    parser.add_argument("--task-config", type=Path, default=None,
                        help="R1D 原生任务覆盖透传（如 "
                             "configs/r1d_v12_fixed_right.yaml；fixed 来球由配置定义）")
    parser.add_argument("--racket-config", default=None, help="球拍配置透传")
    parser.add_argument("--position-mode", action="store_true",
                        help="位置执行模式")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """入口: 双序列计时 + NPZ 扫描，产物写入 <output>（默认旧 exp18_fig_assets）。

    R1D 时先用生产解析路径解析一次配置面得到 ``serve.mode``：fixed 来球模式
    下目标/计时命令不再注入默认发球采样参数；其它模式保持原 ``BASE_9MS``
    随机采样行为。配置面非法（如 task_config 与机器人不匹配）时 fail-fast
    退出（退出码 2），不把错误留给子进程静默吞掉。
    """
    parser = _build_parser()
    args = parser.parse_args(argv)

    is_r1d = is_r1d_robot(args.robot_config)
    serve_mode: str | None = None
    # --task-config 只适用于 R1D；给非 R1D 配置时同样交给生产解析器拒绝，
    # 避免“接受后每个 seed 子进程都失败却继续扫”的吞错行为。
    if is_r1d or args.task_config is not None:
        try:
            serve_mode = resolve_serve_mode(
                args.robot_config, args.runtime_config,
                args.task_config, args.racket_config)
        except (ValueError, FileNotFoundError, OSError) as exc:
            parser.error(str(exc))
    fixed_serve = is_r1d and serve_mode == "fixed"
    robot_args = build_robot_args(
        args.robot_config, args.runtime_config, args.racket_config,
        args.position_mode, task_config=args.task_config)
    paths = resolve_paths(args.data_root, args.output, args.timeout)

    libdir = _ensure_mujoco_libpath()
    logger.info("mujoco 库目录: %s", libdir or "未找到（依赖调用方环境）")
    logger.info("图资产输出: %s | timeout=%.0fs | is_r1d=%s | serve_mode=%s",
                paths.out_dir, paths.run_timeout_s, is_r1d,
                serve_mode if serve_mode is not None else "-")
    paths.raw_dir.mkdir(parents=True, exist_ok=True)
    paths.timing_log_dir.mkdir(parents=True, exist_ok=True)

    logger.info("==== Part 1 计时: sync %d ep + async %d ep @ 9 m/s ====",
                args.timing_episodes, args.async_episodes)
    sync = collect_series(args.timing_episodes, False, "sync", paths=paths,
                          robot_args=robot_args, is_r1d=is_r1d,
                          fixed_serve=fixed_serve)
    logger.info("sync: %s", {k: v for k, v in sync.items()
                             if k in ("n_replans", "all", "first_plan",
                                      "steady_state", "by_iters", "stall")})
    async_series: dict[str, Any] = {}
    if args.async_episodes > 0 and not is_r1d:
        async_series = collect_series(args.async_episodes, True, "async",
                                      paths=paths, robot_args=robot_args,
                                      is_r1d=is_r1d,
                                      fixed_serve=fixed_serve)
        logger.info("async: %s", {k: v for k, v in async_series.items()
                                  if k in ("n_replans", "all", "first_plan",
                                           "steady_state", "by_iters",
                                           "stall")})
    elif args.async_episodes > 0:
        logger.warning("R1D 共享 CLI 面不接受 --async-replan，跳过 async 序列")
    timing = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
              "config": serve_params_for_mode(
                  dict(BASE_9MS), fixed_serve=fixed_serve),
              "serve_mode": serve_mode,
              "robot_args": list(robot_args),
              "is_r1d": is_r1d, "sync": sync, "async": async_series}
    (paths.out_dir / "timing.json").write_text(
        json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.skip_npz:
        logger.info("--skip-npz: 跳过 NPZ 扫描")
        return 0

    logger.info("==== Part 2 NPZ 扫描: 4 类目标, cap=%d ====", args.scan_cap)
    manifest = scan_npz(args.scan_cap, args.seed_start, paths=paths,
                        robot_args=robot_args, is_r1d=is_r1d,
                        fixed_serve=fixed_serve)
    (paths.out_dir / "manifest.json").write_text(
        json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "robot_args": list(robot_args), "serve_mode": serve_mode,
                    "is_r1d": is_r1d, "targets": manifest},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    for item in manifest:
        logger.info("manifest: %s seed=%s outcome=%s",
                    item["name"], item.get("seed"), item.get("outcome"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
