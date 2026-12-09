"""V12 配置解析：收尾派生与唯一入口。

从 ``src/sim/v12_config.py`` 迁入的仓库根/配置目录常量、``_finalize`` 与
``resolve_v12_config``。本模块是配置解析层的最上层，可 import 同包内其余
解析模块；反向依赖禁止。
"""

from __future__ import annotations

import argparse
import copy
import logging
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from src.sim.configuration.defaults import (
    _arg,
    _build_base_values,
    _is_explicit,
)
from src.sim.configuration.objectives import (
    MOTION_WEIGHTS_VERSION,
    resolve_motion_weights,
    resolve_objective_spec,
)
from src.sim.configuration.overrides import (
    _apply_cli,
    _apply_overrides,
    _resolve_gain,
    normalize_explicit_options,
)
from src.sim.configuration.selection import _RobotSelection, _select_robot
from src.sim.configuration.types import ResolvedV12Config, _ConfigDict
from src.sim.configuration.validation import (
    _TARGET_METADATA_PATHS,
    _v_vec3,
    _validate_overrides,
)

_LOGGER = logging.getLogger(__name__)

# 仓库根目录与配置目录：本文件位于 ``src/sim/configuration/``，向上三级才是
# 仓库根（``configuration -> sim -> src -> repo``）。旧 ``v12_config.py`` 位于
# ``src/sim/``，当时用 ``parents[2]``；迁入本包后必须修正为 ``parents[3]``，
# 否则会错误地落到 ``src/`` 并导致 ``configs/`` 路径失效。
_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIGS_DIR = _REPO_ROOT / "configs"


# ---------------------------------------------------------------------------
# 收尾：代价基底、执行器解析、派生量
# ---------------------------------------------------------------------------


#: fixed 来球模式与显式发球采样 CLI 的冲突清单（不得接受后静默忽略）。
_FIXED_SERVE_CLI_CONFLICT_FLAGS: tuple[tuple[str, str], ...] = (
    ("serve_box", "--serve-box"),
    ("ball_speed", "--ball-speed"),
    ("ball_distance", "--ball-distance"),
    ("approach_angle", "--approach-angle"),
    ("no_bounce", "--no-bounce"),
    ("serve_distance", "--serve-distance"),
    ("serve_height", "--serve-height"),
    ("serve_x_size", "--serve-x-size"),
    ("serve_y_size", "--serve-y-size"),
    ("serve_z_size", "--serve-z-size"),
)


def _reject_fixed_serve_cli_conflicts(
    fixed_mode_before_cli: bool,
    args: argparse.Namespace,
    explicit: frozenset[str],
) -> None:
    """fixed 来球模式拒绝与之冲突的显式发球采样 CLI（S1/A1）。

    显式专用 CLI 的优先级不变，但 fixed 来球初态来自配置：若再显式给出
    发球采样参数，接受后会被静默忽略，因此必须在解析期拒绝。

    Args:
        fixed_mode_before_cli: 应用 CLI 之前配置是否已是 ``serve.mode=fixed``。
        args: CLI 参数命名空间（判定显式性用）。
        explicit: 用户显式给出的选项集合。

    Raises:
        ValueError: fixed 模式下出现任一冲突的显式发球采样旗标。
    """
    if not fixed_mode_before_cli:
        return
    for dest, flag in _FIXED_SERVE_CLI_CONFLICT_FLAGS:
        if _is_explicit(args, dest, explicit):
            raise ValueError(
                f"serve.mode=fixed 的来球初态由配置固定，显式 {flag} 与之"
                "冲突，不能接受后忽略"
            )


def _finalize_fixed_serve(
    serve: dict[str, Any],
    sources: dict[str, str],
) -> None:
    """fixed 来球交叉字段校验（S1/A1）：模式与两个初态向量必须一致。

    - ``serve.mode="fixed"`` 必须同时给出 ``serve.initial_position`` 与
      ``serve.initial_velocity`` 两个有限三维向量（缺一/NaN/Inf/错长度拒绝）；
    - 非 fixed 模式出现任一固定向量时拒绝（看键是否存在，不比较值），
      避免“接受后静默忽略”。

    Args:
        serve: 已合并全部覆盖与命令行后的 serve 配置草稿（就地规范化）。
        sources: 逐字段来源标签（本函数不新增/改写来源，保持与覆盖链一致）。

    Raises:
        ValueError: 模式与固定向量不一致、向量缺失或非法。
    """
    del sources  # 来源标签由 overrides 阶段写入；此函数只做一致性校验
    mode = str(serve.get("mode", ""))
    fixed_keys = ("initial_position", "initial_velocity")
    present = [key for key in fixed_keys if key in serve]
    if mode == "fixed":
        missing = [key for key in fixed_keys if key not in serve]
        if missing:
            raise ValueError(
                "serve.mode=fixed 要求同时提供 serve.initial_position 与 "
                f"serve.initial_velocity，缺少 {['serve.' + k for k in missing]}"
            )
        serve["initial_position"] = _v_vec3(serve["initial_position"])
        serve["initial_velocity"] = _v_vec3(serve["initial_velocity"])
        return
    if present:
        raise ValueError(
            "serve.mode 非 fixed 时不接受固定来球输入 "
            f"{['serve.' + key for key in present]}：固定初态字段不能在其它"
            "来球模式下被接受后忽略（必须显式 serve.mode=fixed）"
        )



def _finalize(
    v: dict[str, Any],
    sources: dict[str, str],
    selection: _RobotSelection,
) -> None:
    """计算派生量并解析执行器/增益/门控最终值。"""
    mpc: dict[str, Any] = v["mpc"]
    cost: dict[str, Any] = v["cost"]
    serve: dict[str, Any] = v["serve"]
    perception: dict[str, Any] = v["perception"]

    # 代价向量与基底（V12 语义：Q_p_base = 2 × Q_p，Q_v_base = 2 × Q_v）。
    cost["Q_p"] = [float(item) for item in cost["Q_p"]]
    cost["Q_v"] = [float(item) for item in cost["Q_v"]]
    if len(cost["Q_p"]) != 3 or len(cost["Q_v"]) != 3:
        raise ValueError("cost.Q_p/cost.Q_v 必须为 3 维")
    for key in ("R", "Q_qdot", "Q_qddot", "Q_du"):
        cost[key] = float(cost[key])
    # B2/T4：旧平滑权重单次迁移为冻结三阶段运动权重。此处的 cost 已合并全部
    # 默认与覆盖、dt 已确定，是整条解析链唯一迁移点；快照写回 cost_config，
    # 旧键本批保留为兼容镜像（既有 MPC 消费端仍读），新代码只读 motion_weights。
    motion_weights, migration_report = resolve_motion_weights(
        cost, sources, float(v["dt"])
    )
    cost["motion_weights"] = motion_weights.to_dict()
    cost["motion_weights_version"] = MOTION_WEIGHTS_VERSION
    sources["cost.motion_weights"] = "V12 迁移"
    sources["cost.motion_weights_version"] = "V12 迁移"
    _LOGGER.debug(
        "V12 运动权重迁移：already_normalized=%s W_velocity(far/mid/near)=%s",
        migration_report.already_normalized,
        [cost["motion_weights"][phase]["Q_velocity"] for phase in ("far", "mid", "near")],
    )
    mpc["Q_p_base"] = np.array(cost["Q_p"], dtype=np.float64) * 2.0
    sources["mpc.Q_p_base"] = sources.get("cost.Q_p", "default.yaml")
    mpc["Q_v_base"] = np.array(cost["Q_v"], dtype=np.float64) * 2.0
    sources["mpc.Q_v_base"] = sources.get("cost.Q_v", "default.yaml")
    mpc["R"] = float(cost["R"])
    sources["mpc.R"] = sources.get("cost.R", "default.yaml")
    mpc["Q_qdot_base"] = float(cost["Q_qdot"])
    mpc["Q_qddot_base"] = float(cost["Q_qddot"])
    mpc["Q_du_base"] = float(cost["Q_du"])
    sources["mpc.Q_qdot_base"] = sources.get("cost.Q_qdot", "default.yaml")
    sources["mpc.Q_qddot_base"] = sources.get("cost.Q_qddot", "default.yaml")
    sources["mpc.Q_du_base"] = sources.get("cost.Q_du", "default.yaml")
    mpc["smooth_far"] = copy.deepcopy(cost["stage_weights"]["far"])
    mpc["smooth_mid"] = copy.deepcopy(cost["stage_weights"]["mid"])
    mpc["smooth_near"] = copy.deepcopy(cost["stage_weights"]["near"])
    for stage in ("far", "mid", "near"):
        sources[f"mpc.smooth_{stage}"] = sources.get(
            f"cost.stage_weights.{stage}.Q_qdot_mult", "V12 字面量"
        )

    # softmin_beta 双源收敛：唯一真实消费者是 TubeConfig.softmin_beta
    # （cost_config["tube"]），mpc_config 的同名字段只是镜像，二者必须同值。
    tube_beta_source = sources.get("cost.tube.softmin_beta", "V12 字面量")
    mpc_beta_source = sources.get("mpc.softmin_beta", "V12 字面量")
    if tube_beta_source != "V12 字面量":
        softmin_beta = float(cost["tube"]["softmin_beta"])
        softmin_beta_source = tube_beta_source
    elif mpc_beta_source != "V12 字面量":
        softmin_beta = float(mpc["softmin_beta"])
        softmin_beta_source = mpc_beta_source
    else:
        softmin_beta = 5.0
        softmin_beta_source = "V12 字面量"
    cost["tube"]["softmin_beta"] = softmin_beta
    mpc["softmin_beta"] = softmin_beta
    sources["cost.tube.softmin_beta"] = softmin_beta_source
    sources["mpc.softmin_beta"] = softmin_beta_source

    # 时间步与来源
    mpc["dt"] = float(v["dt"])
    sources["mpc.dt"] = "default.yaml"

    # T6 目标配置壳：cost 已合并、dt 已确定，此处是唯一解析点。严格 schema
    # （内置 ID/参数白名单/权重范围）失败必须在 resolve 期暴露，不延后到
    # 回合编排/工厂 prepare；default.yaml 的默认 None 不写来源标签。
    objective_spec = resolve_objective_spec(cost)
    v["objective_spec"] = objective_spec
    if objective_spec is not None:
        sources["cost.objective"] = "V12 配置"

    # 执行器：torque 下不得把 RM65 六维 PD 增益泄漏给 R1D；position 下
    # 解析 kp/kd（R1D 优先 runtime，RM65 用 default.yaml），并强制关闭 R 退火。
    mode = str(v["actuator_mode"])
    if mode not in ("torque", "position"):
        raise ValueError(f"执行器模式非法: {mode!r}")
    ndof = selection.ndof
    if mode == "position":
        if selection.robot_id == "unitree_r1d":
            if selection.runtime_params is not None:
                base_kp = selection.runtime_params.kp
                base_kd = selection.runtime_params.kd
                base_source = f"runtime:{selection.runtime_path.name}"
            else:
                base_kp = None
                base_kd = None
                base_source = "deferred(T5 从 runtime 派生)"
        else:
            base_kp = v["actuator_kp_cfg"]
            base_kd = v["actuator_kd_cfg"]
            base_source = sources.get("actuator.kp", "default.yaml")
        v["kp"] = _resolve_gain(
            "kp", base_kp, base_source, v["kp_override"], ndof, sources
        )
        v["kd"] = _resolve_gain(
            "kd", base_kd, base_source, v["kd_override"], ndof, sources
        )
        feedforward = (
            v["feedforward_override"]
            if v["feedforward_override"] is not None
            else bool(v["actuator_feedforward_cfg"])
        )
        v["feedforward"] = bool(feedforward)
        sources.setdefault(
            "feedforward", sources.get("actuator.feedforward", "default.yaml")
        )
        mpc["use_r_decay"] = False
        sources["mpc.use_r_decay"] = "position_mode_rule"
        mpc["is_position_mode"] = True
    else:
        v["kp"] = None
        v["kd"] = None
        v["feedforward"] = None
        sources["kp"] = "not_consumed(torque)"
        sources["kd"] = "not_consumed(torque)"
        sources["feedforward"] = "not_consumed(torque)"
        mpc["is_position_mode"] = False

    # 消融/求解器/随挥零值等派生字段
    mpc["ablation_mode"] = str(v["ablation_mode"])
    mpc["solver_backend"] = str(v["solver"]["backend"])
    sources["mpc.ablation_mode"] = sources.get("ablation_mode", "派生")
    sources["mpc.solver_backend"] = sources.get(
        "solver.backend", "V12 字面量"
    )
    if mpc["near_threshold"] is None:
        sources["mpc.near_threshold"] = "deferred(k_hit)"
    if mpc["fix_joint5_angle"] is not None:
        mpc["fix_joint5_angle"] = float(mpc["fix_joint5_angle"])
    if bool(mpc["no_follow_through"]):
        mpc["follow_through_length"] = 0.0
        mpc["follow_through_steps"] = 0
        mpc["follow_through_v_terminal"] = 0.0

    # 击球字段双源收敛：权威来源是 mpc_config；hitting_config 只是镜像，
    # 防止 --hit-shift / --task-overrides mpc.* 只改一处而 T5 读到旧值。
    hitting = v["hitting_config"]
    hitting["racket_speed"] = float(mpc["racket_speed"])
    hitting["follow_through_length"] = float(mpc["follow_through_length"])
    hitting["follow_through_steps"] = int(mpc["follow_through_steps"])
    hitting["follow_through_v_terminal"] = float(
        mpc["follow_through_v_terminal"]
    )
    for key in (
        "racket_speed",
        "follow_through_length",
        "follow_through_steps",
        "follow_through_v_terminal",
    ):
        sources[f"hitting.{key}"] = sources.get(
            f"mpc.{key}", "V12 字面量"
        )

    # S1/A1：fixed 来球交叉字段校验（模式 ↔ 两个初态向量）。必须在发球箱
    # 派生几何之前完成，保证固定初态来源与旧快照键集同时成立。
    _finalize_fixed_serve(serve, sources)

    # 发球箱派生几何（供 T5 直接传给 generate_ball_from_serve_box）。
    # 来源标签必须反映实际参与派生的分量来源，不能无条件写“V12 字面量”
    # （例如 --serve-distance 6 后 center 变了，标签也要随之改变）。
    serve_distance = float(serve["serve_distance"])
    serve_height = float(serve["serve_height"])
    serve["serve_box_center"] = np.array(
        [0.0, -serve_distance, serve_height], dtype=np.float64
    )
    serve["serve_box_halfsize"] = np.array(
        [
            float(serve["serve_x_size"]) / 2.0,
            float(serve["serve_y_size"]) / 2.0,
            float(serve["serve_z_size"]) / 2.0,
        ],
        dtype=np.float64,
    )
    center_sources = (
        sources.get("serve.serve_distance", "V12 字面量"),
        sources.get("serve.serve_height", "V12 字面量"),
    )
    halfsize_sources = (
        sources.get("serve.serve_x_size", "V12 字面量"),
        sources.get("serve.serve_y_size", "V12 字面量"),
        sources.get("serve.serve_z_size", "V12 字面量"),
    )
    sources["serve.serve_box_center"] = (
        "V12 字面量"
        if all(src == "V12 字面量" for src in center_sources)
        else (
            "派生(serve_distance="
            f"{center_sources[0]}, serve_height={center_sources[1]})"
        )
    )
    sources["serve.serve_box_halfsize"] = (
        "V12 字面量"
        if all(src == "V12 字面量" for src in halfsize_sources)
        else (
            "派生(serve_x_size="
            f"{halfsize_sources[0]}, serve_y_size={halfsize_sources[1]}, "
            f"serve_z_size={halfsize_sources[2]})"
        )
    )

    # 观测门控有效频率（V12 原逻辑）
    obs_freq = float(perception["obs_freq"])
    noise_pos = float(perception["obs_noise_pos"])
    noise_vel = float(perception["obs_noise_vel"])
    dt = float(v["dt"])
    effective = (
        obs_freq
        if obs_freq > 0.0
        else (1.0 / dt if (noise_pos > 0.0 or noise_vel > 0.0) else 0.0)
    )
    # C-006：KF 开启必须有正的有效观测频率，否则 KF 没有观测输入可估计，
    # 会在运行期退化为无意义的“开了 KF 但从不更新”。该拒绝只覆盖
    # “obs_use_kf=true 且 effective<=0”这一非法组合，不改变其它配置解析结果。
    if perception["obs_use_kf"] is True and effective <= 0.0:
        raise ValueError(
            "perception.obs_use_kf=true 需要正观测频率：请设置 "
            "perception.obs_freq>0，或启用噪声观测"
            "（perception.obs_noise_pos/perception.obs_noise_vel 使其按 "
            "1/dt 生效）；可用字段：perception.obs_freq、"
            "perception.obs_noise_pos、perception.obs_noise_vel、"
            "perception.obs_use_kf"
        )
    perception["obs_freq_effective"] = effective
    perception["noise_enabled"] = bool(noise_pos > 0.0 or noise_vel > 0.0)
    perception["use_kf"] = bool(perception["obs_use_kf"])
    perception["kf_enabled"] = bool(perception["obs_use_kf"] and effective > 0.0)
    perception["obs_gate_enabled"] = bool(effective > 0.0)

    # 目标区域与场景标量校验
    v["target_center"] = np.asarray(v["target_center"], dtype=np.float64)
    if v["target_center"].shape != (3,):
        raise ValueError("target.center 必须为 3 维")
    if v["shoulder_pos"] is not None:
        shoulder = np.asarray(v["shoulder_pos"], dtype=np.float64)
        if shoulder.shape != (3,):
            raise ValueError("target.shoulder_pos 必须为 3 维")
        v["shoulder_pos"] = shoulder
    v["target_offset"] = float(v["target_offset"])
    v["workspace_radius"] = float(v["workspace_radius"])
    if v["workspace_radius"] <= 0.0:
        raise ValueError("target.workspace_radius 必须大于 0")
    v["scene"]["shoulder_pos"] = v["shoulder_pos"]


# ---------------------------------------------------------------------------
# A-101/A-102/A-004/F-007：任务 physics 节与目标区域元数据接线
# ---------------------------------------------------------------------------


def _task_overlay_label(selection: _RobotSelection, suffix: str) -> str:
    """返回任务覆盖层来源标签（``<文件名>:<节名>``）。"""
    origin = selection.overlay_origin or "r1d_v12.yaml"
    return f"{origin}:{suffix}"


def _apply_task_physics(
    values: dict[str, Any],
    sources: dict[str, str],
    selection: _RobotSelection,
) -> None:
    """把任务配置 ``physics`` 节写入 scene 草稿并登记来源。

    该节是 R1D 球物理参数的**唯一来源**（A-101）；写在这里而不是
    ``default.yaml``，是为了让球半径/质量/恢复/摩擦的解析值可追溯到任务
    配置，并与后续 ``BallPhysicsConfig`` 构造使用同一份数值。
    """
    physics = selection.task_physics
    if physics is None:
        return
    label = _task_overlay_label(selection, "physics")
    scene = values["scene"]
    for key in (
        "ball_radius",
        "bounce_restitution",
        "bounce_friction",
        "ball_mass",
    ):
        scene[key] = float(physics[key])
        sources[f"scene.{key}"] = label
    sources["physics.source"] = label
    sources["physics.provisional"] = label


def _build_ball_physics(
    values: dict[str, Any],
    selection: _RobotSelection,
) -> Any | None:
    """用**最终生效**的 scene 数值构造 ``BallPhysicsConfig``。

    必须放在全部覆盖与 CLI 应用之后：若用户显式覆盖了恢复系数等，任务
    物理配置需与 scene 保持一致，避免环境侧与产物记录两套数值。
    ``src.sim.sim_config`` 会拉入 MuJoCo 相关依赖，因此只在确有 physics
    节时局部 import（RM65/旧 R1D 路径不受影响）。
    """
    physics = selection.task_physics
    if physics is None:
        return None
    from src.sim.sim_config import BallPhysicsConfig

    scene = values["scene"]
    return BallPhysicsConfig(
        ball_radius=float(scene["ball_radius"]),
        bounce_restitution=float(scene["bounce_restitution"]),
        bounce_friction=float(scene["bounce_friction"]),
        ball_mass=float(scene["ball_mass"]),
        source=str(physics["source"]),
        provisional=bool(physics["provisional"]),
    )


def _build_target_metadata(
    sources: dict[str, str],
    selection: _RobotSelection,
) -> dict[str, dict[str, Any]] | None:
    """合并目标区域元数据：已声明条目保留，未声明条目记为 unknown。

    只处理 ``target.*`` 三个已解析字段；旧构建（无 metadata 节）返回
    None，产物侧据此保持旧字段语义、不回填猜测值。
    """
    metadata = selection.overlay_metadata
    if metadata is None:
        return None
    label = _task_overlay_label(selection, "metadata")
    result: dict[str, dict[str, Any]] = {}
    for path in sorted(_TARGET_METADATA_PATHS):
        declared = metadata.get(path)
        if declared is not None:
            result[path] = dict(declared)
            sources[f"{path}.metadata"] = label
        else:
            result[path] = {
                "source": sources.get(path, "unknown"),
                "kind": "unknown",
                "provisional": False,
            }
    return result


# ---------------------------------------------------------------------------
# 唯一入口
# ---------------------------------------------------------------------------



def resolve_v12_config(
    args: argparse.Namespace | None = None,
    explicit_options: Iterable[str] | None = None,
) -> ResolvedV12Config:
    """解析 V12 唯一任务配置。

    优先级（低 → 高）：

    1. ``default.yaml`` → ``v5_active_hit.yaml`` → ``mpc.yaml`` 合并；
    2. V12 脚本字面量默认（horizon/iter/阈值/目标区域等）；
    3. 服务箱自动值（仅未显式给出的时间字段）；
    4. R1D 机器人专用覆盖（``configs/r1d_v12.yaml``）；
    5. 显式任务覆盖（``--task-overrides`` 映射）；
    6. 显式 CLI 专用旗标（``--horizon`` / ``--position-mode`` 等）。

    Args:
        args: CLI 参数命名空间；缺失字段按 V12 parser 缺省处理。
        explicit_options: 用户显式给出的选项（``--flag`` 或 dest 均可；
            解析器会归一为小写 dest 集合）。

    Returns:
        深拷贝隔离的 :class:`ResolvedV12Config`（数组只读、dict 为副本）。

    Raises:
        ValueError: 未知 robot、错配 runtime、非法覆盖、6/7 维向量冲突、
            ``perception.obs_use_kf=true`` 但有效观测频率非正（C-006）等。
        FileNotFoundError: 显式给出的配置/profile 文件不存在。
    """
    namespace = argparse.Namespace() if args is None else args
    explicit = normalize_explicit_options(explicit_options)

    selection = _select_robot(namespace, explicit)
    values, sources = _build_base_values(
        selection, namespace, explicit, _CONFIGS_DIR
    )
    sources.update(selection.path_sources)
    # A-101/A-102：任务 physics 节是球物理参数唯一来源，先写入 scene 草稿；
    # 后续文件覆盖/CLI 显式值仍可覆盖，最终 BallPhysicsConfig 取最终值。
    _apply_task_physics(values, sources, selection)

    # S1/A1：显式 --task-config 是最高任务层，但注册表任务覆盖仍是基础层
    # （文件未声明字段继续取注册表机器人专用事实）。
    if selection.base_overlay:
        _apply_overrides(
            values,
            sources,
            selection.base_overlay,
            selection.base_overlay_origin or "r1d_v12.yaml",
        )
    if selection.overlay:
        _apply_overrides(
            values,
            sources,
            selection.overlay,
            selection.overlay_origin or "r1d_v12.yaml",
        )

    raw_overrides = _arg(namespace, "task_overrides")
    overrides = (
        _validate_overrides(raw_overrides, origin="task_overrides")
        if raw_overrides is not None
        else {}
    )
    if overrides:
        _apply_overrides(values, sources, overrides, "task_overrides")

    # S1/A1：fixed 来源在应用 CLI 前判定；显式发球采样 CLI 与 fixed 冲突时
    # 拒绝（不得先被 CLI 覆盖成别的 mode 再静默吞掉固定初态字段）。
    fixed_serve_from_config = str(values["serve"].get("mode", "")) == "fixed"
    _apply_cli(values, sources, namespace, explicit, selection, _REPO_ROOT)
    _reject_fixed_serve_cli_conflicts(
        fixed_serve_from_config, namespace, explicit
    )
    _finalize(values, sources, selection)
    # A-004/F-007：目标区域来源元数据（覆盖层声明 + 未声明 unknown）
    target_metadata = _build_target_metadata(sources, selection)
    # A-101/A-102：球物理配置（用最终生效 scene 数值，保证任务与环境一致）
    ball_physics = _build_ball_physics(values, selection)

    # S2/A2：显式 execution.max_steps 是独立执行上限，只作为 runtime_overrides
    # 的可选请求值保存（不新增 ResolvedV12Config 字段）；缺省 None 不写键，
    # 旧快照的 runtime_overrides 仍是空字典。
    requested_execution_cap = (values.get("execution") or {}).get("max_steps")
    runtime_overrides: dict[str, Any] = (
        {} if requested_execution_cap is None
        else {"max_steps": int(requested_execution_cap)}
    )

    return ResolvedV12Config(
        robot_id=str(values["robot_id"]),
        task_mode=str(values["task_mode"]),
        robot_profile_path=selection.profile_path,
        runtime_path=selection.runtime_path,
        racket_path=selection.racket_path,
        task_path=selection.task_path,
        dt=float(values["dt"]),
        seed=values["seed"],
        actuator_mode=str(values["actuator_mode"]),
        feedforward=values["feedforward"],
        kp=values["kp"],
        kd=values["kd"],
        ablation_mode=str(values["ablation_mode"]),
        solver_backend=str(values["solver"]["backend"]),
        solver_config=_ConfigDict(values["solver"]),
        mpc_config=_ConfigDict(values["mpc"]),
        cost_config=values["cost"],
        objective_spec=values.get("objective_spec"),
        perception_config=values["perception"],
        hitting_config=values["hitting_config"],
        scene_config=values["scene"],
        serve_config=values["serve"],
        target_center=values["target_center"],
        target_offset=float(values["target_offset"]),
        workspace_radius=float(values["workspace_radius"]),
        output_dir=Path(values["output_dir"]),
        viewer=bool(values["viewer"]),
        no_plot=bool(values["no_plot"]),
        sources=dict(sources),
        explicit_options=explicit,
        runtime_overrides=runtime_overrides,
        target_metadata=target_metadata,
        ball_physics=ball_physics,
    )
