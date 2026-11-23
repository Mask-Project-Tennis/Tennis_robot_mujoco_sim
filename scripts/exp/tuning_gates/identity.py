"""冻结身份：Q0 固定输入清单、候选清单、冻结记录写/读、worker 输入核验。

本模块是“冻结身份”深模块：构建/落盘/校验固定输入与候选清单、写冻结记录、
``verify_current=True`` 时核对当前 checkout、以及 worker 单任务输入漂移核验。
可被旧 facade monkeypatch 的实现内全局名（``installed_environment`` /
``build_candidate_manifest`` / schema 的 ``collect_code_identity``）经
:mod:`scripts.exp.tuning_gates.seams` 调用，模块末尾回填 seams；
模型依赖闭包与候选生成仍在函数内延迟导入，保持原依赖方向。
"""

from __future__ import annotations

import importlib.metadata
import platform
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    MODES,
    SCORING_CONTRACT_VERSION,
    TASK_SCHEMA_VERSION_V3,
    TaskSpec,
    atomic_write_json,
    code_identity_digest,
    compute_physics_model_hash,
    load_json,
    read_tasks,
    sha256_file,
    sha256_payload,
)
from scripts.exp.tuning_gates import seams
from scripts.exp.tuning_gates.constants import (
    _ARGV_ROLE_TO_REPO_ROLE,
    _DEFAULT_REPO_ROOT,
    _ENVIRONMENT_FIELDS,
    _FIXED_CAMPAIGN_FILES,
    _FIXED_INPUT_EXCLUDED,
    _FIXED_REPO_FILE_FIELDS,
    _FREEZE_DIGEST_FIELDS,
    _FREEZE_MANIFEST_NAMES,
    _INPUT_MANIFEST_SCHEMA,
    _LAUNCH_CONFIG_FILES,
    CANDIDATE_MANIFEST_SCHEMA,
    FIXED_INPUT_MANIFEST_SCHEMA,
    FREEZE_CHECKS,
    FREEZE_REQUIRED_FIELDS,
    FREEZE_SCHEMA,
    FREEZE_VOLATILE_FIELDS,
)
from scripts.exp.tuning_gates.digests import (
    _existing_same,
    _is_sha256,
    _json_ready,
    _jsonable,
    _payload_digest,
    _require_non_empty_str,
    _require_positive_int,
    _require_positive_number,
    _require_sha256,
    _utc_now,
)
from scripts.exp.tuning_gates.errors import (
    FreezeError,
    GateError,
)

# ---------------------------------------------------------------------------
# 3) Q0 固定输入 / 候选清单
# ---------------------------------------------------------------------------

def _package_version(name: str) -> str:
    """返回已安装 Python 包版本；未安装时返回 ``"not-installed"``。"""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover
        return "not-installed"

def installed_environment() -> dict[str, str]:
    """采集冻结所需的解释器环境（不 import MuJoCo）。

    Returns:
        ``{"python_version","numpy_version","platform","mujoco_version"}``。
    """
    return {
        "python_version": platform.python_version(),
        "numpy_version": _package_version("numpy"),
        "platform": platform.platform(),
        "mujoco_version": _package_version("mujoco"),
    }

def _repo_relative_path(raw: Any, *, field: str) -> PurePosixPath:
    """把仓库相对路径规范化为 ``PurePosixPath`` 并禁止绝对/越界。"""
    if not isinstance(raw, str) or not raw.strip():
        raise FreezeError(f"{field} 必须是非空仓库相对路径：{raw!r}")
    posix = PurePosixPath(raw.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise FreezeError(
            f"{field} 必须是仓库内相对路径（不允许绝对/..）：{raw!r}"
        )
    return posix

def _repo_file_entry(
    role: str, relative: PurePosixPath, *, repo_root: Path
) -> dict[str, Any]:
    """构造仓库文件条目（role/path/sha256/size）。"""
    path = Path(repo_root) / Path(*relative.parts)
    if not path.is_file():
        raise FreezeError(f"固定输入文件不存在（{role}）：{path}")
    return {
        "role": role,
        "path": relative.as_posix(),
        "sha256": sha256_file(path),
        "size": path.stat().st_size,
    }

def _campaign_physics_files(
    campaign: Any, *, repo_root: Path
) -> dict[str, Path]:
    """按 ``cases._physics_files`` 同一口径返回六项物理输入文件路径。"""
    paths: dict[str, Path] = {}
    for role, field in _FIXED_REPO_FILE_FIELDS:
        raw = getattr(campaign, field, None)
        relative = _repo_relative_path(raw, field=f"campaign.{field}")
        paths[role] = Path(repo_root) / Path(*relative.parts)
    return paths

#: ``physics_estimates`` 键 → 生效物理来源（来源名, 字段名）。
#: 关节动力学来自 runtime ``joint_dynamics`` 节，球物理来自 task
#: ``physics`` 节；两者分别由 C 侧唯一解析入口回退 constants 标称值。
_PHYSICS_ESTIMATE_FIELDS: dict[str, tuple[str, str]] = {
    "dof_damping": ("joint_dynamics", "dof_damping"),
    "dof_armature": ("joint_dynamics", "dof_armature"),
    "ball_radius": ("ball_physics", "ball_radius"),
    "bounce_restitution": ("ball_physics", "bounce_restitution"),
    "bounce_friction": ("ball_physics", "bounce_friction"),
    "ball_mass": ("ball_physics", "ball_mass"),
}


def validate_physics_source_copies(config: Any) -> dict[str, Any]:
    """校验 campaign 冻结的 ``physics_estimates`` 与生效物理来源逐项一致。

    用生产解析链读取“实际会进入仿真”的物理副本：

    - :func:`src.sim.configuration.resolution.resolve_v12_config`：
      按 worker 同一 ``resolve_v12_config`` 入口解析 R1D overlay 任务配置，
      得到最终生效的 ``ball_physics``（``BallPhysicsConfig``）；
    - :func:`src.robot.runtime_parameters.resolve_joint_dynamics`：
      runtime 参数 → 生效 ``dof_damping``/``dof_armature``。

    注意：campaign 的 ``task_config_path`` 是 R1D overlay 文件
    （``overrides``/``metadata`` 结构），不能交给 legacy
    ``load_sim_task_config``；后者只接受旧版 SimTaskConfig 文件。因此这里
    复用 :func:`resolve_v12_config`——与 R1D 执行链路同一解析路径，避免第二
    份物理解析实现。

    任一 estimate 与生效值不等即拒绝启动，并一次性列出全部差异；这样训练
    任务不会在“物化时声称的物理参数”与“执行时真正注入的物理参数”不一致
    的情况下运行。

    Args:
        config: 真实 ``CampaignConfig``；需要 ``robot_profile_path``、
            ``runtime_path``、``task_config_path`` 与 ``physics_estimates``。

    Returns:
        记录生效来源与版本信息的字典：``evaluation_contract_version``、
        ``resolved_physics``、``joint_dynamics_source``、``ball_physics_source``；
        campaign 提供 ``effective_physics_hash`` 时一并返回。

    Raises:
        GateError: 路径非法/文件缺失/解析失败、``physics_estimates`` 键不受
            支持，或任一 estimate 与生效值不一致（消息列出差异）。
    """
    import argparse

    from src.robot.robot_profile import load_robot_profile
    from src.robot.runtime_parameters import (
        load_runtime_parameters,
        resolve_joint_dynamics,
    )
    from src.sim.configuration.resolution import resolve_v12_config

    estimates = getattr(config, "physics_estimates", None)
    if not isinstance(estimates, Mapping):
        raise GateError("campaign.physics_estimates 必须是映射")
    unsupported = sorted(set(estimates) - set(_PHYSICS_ESTIMATE_FIELDS))
    if unsupported:
        raise GateError(f"physics_estimates 含不支持的键：{unsupported}")

    repo_root = Path(_DEFAULT_REPO_ROOT)
    profile_relative = _repo_relative_path(
        getattr(config, "robot_profile_path", None),
        field="campaign.robot_profile_path",
    )
    runtime_relative = _repo_relative_path(
        getattr(config, "runtime_path", None), field="campaign.runtime_path"
    )
    racket_relative = _repo_relative_path(
        getattr(config, "racket_path", None), field="campaign.racket_path"
    )
    profile_path = repo_root / Path(*profile_relative.parts)
    runtime_path = repo_root / Path(*runtime_relative.parts)
    racket_path = repo_root / Path(*racket_relative.parts)
    # 与 worker ``_build_namespace`` 同口径：只传 campaign 固定的文件路径与
    # 不影响物理副本的默认运行参数，走同一 ``resolve_v12_config`` 解析链。
    namespace = argparse.Namespace(
        robot_config=str(profile_path),
        runtime_config=str(runtime_path),
        racket_config=str(racket_path),
        task_overrides={},
        position_mode=False,
        seed=42,
        output=str(repo_root / "results" / "_gates_physics_check"),
        serve_box=True,
        no_plot=True,
        ball_speed=7.0,
    )
    try:
        resolved_config = resolve_v12_config(
            namespace,
            [
                "robot_config",
                "runtime_config",
                "racket_config",
                "task_overrides",
                "position_mode",
                "seed",
                "output",
                "serve_box",
                "ball_speed",
            ],
        )
        profile = load_robot_profile(
            Path(resolved_config.robot_profile_path)
        )
        parameters = load_runtime_parameters(
            Path(resolved_config.runtime_path), profile
        )
        joint_dynamics = resolve_joint_dynamics(parameters)
        ball_physics = resolved_config.ball_physics
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise GateError(f"物理来源解析失败：{exc}") from exc
    if ball_physics is None:
        raise GateError(
            "生效球物理为空：task 配置缺少 physics 节，无法校验物理副本"
        )

    resolved: dict[str, Any] = {
        "dof_damping": [float(value) for value in joint_dynamics.dof_damping],
        "dof_armature": [
            float(value) for value in joint_dynamics.dof_armature
        ],
        "ball_radius": float(ball_physics.ball_radius),
        "bounce_restitution": float(ball_physics.bounce_restitution),
        "bounce_friction": float(ball_physics.bounce_friction),
        "ball_mass": float(ball_physics.ball_mass),
    }
    differences: list[str] = []
    for name, expected in estimates.items():
        actual = resolved[name]
        if _json_ready(expected) != actual:
            differences.append(
                f"{name}: physics_estimates={expected!r} != 生效值={actual!r}"
            )
    if differences:
        raise GateError(
            "物理副本与 campaign.physics_estimates 不一致（物化声称的物理"
            "参数与执行时注入的生效参数必须逐项相等）：" + "；".join(differences)
        )
    result: dict[str, Any] = {
        "evaluation_contract_version": SCORING_CONTRACT_VERSION,
        "resolved_physics": {
            name: resolved[name] for name in estimates
        },
        "joint_dynamics_source": str(joint_dynamics.source),
        "ball_physics_source": str(ball_physics.source),
    }
    effective_physics_hash = getattr(config, "effective_physics_hash", None)
    if effective_physics_hash is not None:
        result["effective_physics_hash"] = str(effective_physics_hash)
    return result


def _collect_model_dependency(
    campaign: Any, *, repo_root: Path
) -> list[dict[str, Any]]:
    """收集模型完整依赖闭包（include/mesh/texture），排序去重。"""
    from src.robot.model_assets.dependencies import (
        collect_model_file_dependencies,
    )

    raw_model = getattr(campaign, "robot_model_path", None)
    relative = _repo_relative_path(
        raw_model, field="campaign.robot_model_path"
    )
    model_path = Path(repo_root) / Path(*relative.parts)
    if not model_path.is_file():
        raise FreezeError(f"模型文件不存在：{model_path}")
    try:
        entries, missing = collect_model_file_dependencies(model_path)
    except (OSError, ValueError, TypeError) as exc:
        raise FreezeError(f"收集模型依赖失败：{exc}") from exc
    if missing:
        raise FreezeError(
            "模型依赖存在缺失项，禁止冻结不完整闭包："
            f"{list(missing)[:10]}（共 {len(missing)} 项）"
        )
    dependencies: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise FreezeError("模型依赖条目必须是映射")
        role = str(entry.get("role") or "")
        relative_path = str(entry.get("relative_path") or "")
        digest = entry.get("sha256")
        size = entry.get("size")
        if not role or not relative_path:
            raise FreezeError(f"模型依赖条目缺少 role/relative_path：{entry!r}")
        if not _is_sha256(digest):
            raise FreezeError(
                f"模型依赖摘要非法：{relative_path}：{digest!r}"
            )
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise FreezeError(f"模型依赖 size 非法：{relative_path}：{size!r}")
        key = (role, relative_path)
        if key in seen:
            continue
        seen.add(key)
        dependencies.append(
            {
                "role": role,
                "relative_path": relative_path,
                "sha256": str(digest).lower(),
                "size": size,
            }
        )
    dependencies.sort(key=lambda item: (item["relative_path"], item["role"]))
    return dependencies

def _campaign_files(campaign_root: Path | None) -> list[dict[str, Any]]:
    """构造 campaign 物化固定文件条目（protocol.json/config.yaml）。"""
    if campaign_root is None:
        raise FreezeError(
            "构建固定输入清单需要 campaign_root 以哈希 protocol.json/"
            "config.yaml"
        )
    root = Path(campaign_root)
    entries: list[dict[str, Any]] = []
    for role, name in _FIXED_CAMPAIGN_FILES:
        path = root / name
        if not path.is_file():
            raise FreezeError(f"campaign 固定文件缺失：{path}")
        entries.append(
            {
                "role": role,
                "path": name,
                "sha256": sha256_file(path),
                "size": path.stat().st_size,
            }
        )
    return entries

def _manifest_entry(
    entry: Mapping[str, Any],
    *,
    field: str,
    path_key: str,
) -> dict[str, Any]:
    """校验并规范化单个清单条目（role/path|relative_path/sha256/size）。"""
    expected_keys = {"role", path_key, "sha256", "size"}
    if set(entry) != expected_keys:
        raise FreezeError(
            f"{field} 条目字段必须恰好为 {sorted(expected_keys)}："
            f"{sorted(entry)}"
        )
    role = entry.get("role")
    if not isinstance(role, str) or not role:
        raise FreezeError(f"{field} 条目缺少 role：{entry!r}")
    raw_path = entry.get(path_key)
    if not isinstance(raw_path, str) or not raw_path:
        raise FreezeError(f"{field} 条目缺少 {path_key}：{entry!r}")
    digest = _require_sha256(
        entry.get("sha256"),
        field=f"{field}.sha256",
        error_type=FreezeError,
    )
    size = entry.get("size")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        raise FreezeError(f"{field} 条目 size 非法：{entry!r}")
    return {
        "role": role,
        path_key: raw_path,
        "sha256": digest.lower(),
        "size": size,
    }

def _validate_fixed_manifest(manifest: Any) -> None:
    """校验固定输入清单结构与排除项（不核当前仓库，只核形状）。"""
    if not isinstance(manifest, Mapping):
        raise FreezeError("固定输入清单必须是映射")
    body = {key: value for key, value in manifest.items()
            if key != "content_sha256"}
    if body.get("schema") != FIXED_INPUT_MANIFEST_SCHEMA:
        raise FreezeError(
            f"固定输入清单 schema 不受支持：{body.get('schema')!r}"
        )
    _require_non_empty_str(
        body.get("campaign_id"), field="fixed_input_manifest.campaign_id"
    )
    _require_sha256(
        body.get("design_hash"),
        field="fixed_input_manifest.design_hash",
        error_type=FreezeError,
    )
    _require_sha256(
        body.get("evaluation_protocol_hash"),
        field="fixed_input_manifest.evaluation_protocol_hash",
        error_type=FreezeError,
    )
    _require_sha256(
        body.get("physics_model_hash"),
        field="fixed_input_manifest.physics_model_hash",
        error_type=FreezeError,
    )
    if not isinstance(body.get("physics_estimates"), Mapping):
        raise FreezeError("固定输入清单 physics_estimates 必须是映射")
    excluded = body.get("excluded")
    if not isinstance(excluded, list) or excluded != list(
        _FIXED_INPUT_EXCLUDED
    ):
        raise FreezeError(
            "固定输入清单 excluded 与冻结排除项不一致：" f"{excluded!r}"
        )
    for field, path_key in (
        ("repo_files", "path"),
        ("campaign_files", "path"),
        ("model_dependency", "relative_path"),
    ):
        entries = body.get(field)
        if not isinstance(entries, list):
            raise FreezeError(f"固定输入清单 {field} 必须是列表")
        seen: set[tuple[str, str]] = set()
        for entry in entries:
            if not isinstance(entry, Mapping):
                raise FreezeError(f"固定输入清单 {field} 条目必须是映射")
            normalized = _manifest_entry(
                entry, field=field, path_key=path_key
            )
            key = (
                normalized["role"],
                normalized[path_key],
            )
            if key in seen:
                raise FreezeError(
                    f"固定输入清单 {field} 出现重复条目：{key}"
                )
            seen.add(key)

def build_fixed_input_manifest(
    campaign: Any,
    *,
    repo_root: Path = _DEFAULT_REPO_ROOT,
    campaign_root: Path | None = None,
) -> dict[str, Any]:
    """构建 Q0 固定输入清单（不含任何运行/结果产物）。

    内容：

    - ``repo_files``：campaign 六项固定输入（scenario/robot_profile/
      runtime/racket/task_config/robot_model）+ 启动固定配置源
      ``configs/default.yaml``/``configs/mpc.yaml``；
    - ``model_dependency``：:func:`collect_model_file_dependencies` 的完整
      include/mesh/texture 闭包（排序去重）；
    - ``physics_estimates`` / ``physics_model_hash``：与
      :func:`compute_physics_model_hash` 同口径（六项顶层文件，不包含
      模型 include/mesh 闭包，后者由 ``model_dependency`` 逐条承载）；
    - ``campaign_files``：物化写入的 ``protocol.json`` / ``config.yaml``；
    - ``excluded``：由任务/候选/运行产物承载的路径，避免清单自我引用。

    Args:
        campaign: 真实 ``CampaignConfig``。
        repo_root: 仓库根目录（worktree 根）。
        campaign_root: campaign 根目录；哈希 campaign 固定文件时需要。

    Returns:
        规范 JSON 可序列化的固定输入清单。

    Raises:
        FreezeError: 任一固定文件缺失、模型闭包不完整或路径越界。
    """
    repo = Path(repo_root)
    campaign_id = _require_non_empty_str(
        getattr(campaign, "campaign_id", None),
        field="campaign.campaign_id",
    )
    design_hash = _require_sha256(
        getattr(campaign, "design_hash", None),
        field="campaign.design_hash",
        error_type=FreezeError,
    )
    protocol = getattr(campaign, "evaluation_protocol", None)
    protocol_hash = getattr(protocol, "hash", None)
    if not _is_sha256(protocol_hash):
        raise FreezeError("campaign.evaluation_protocol 缺少合法 hash")
    repo_files: list[dict[str, Any]] = []
    for role, field in _FIXED_REPO_FILE_FIELDS:
        raw = getattr(campaign, field, None)
        relative = _repo_relative_path(raw, field=f"campaign.{field}")
        repo_files.append(
            _repo_file_entry(role, relative, repo_root=repo)
        )
    for role, raw_path in _LAUNCH_CONFIG_FILES:
        relative = _repo_relative_path(
            raw_path, field=f"启动配置源 {raw_path}"
        )
        repo_files.append(
            _repo_file_entry(role, relative, repo_root=repo)
        )
    physics_files = _campaign_physics_files(campaign, repo_root=repo)
    missing = [
        role for role, path in physics_files.items() if not path.is_file()
    ]
    if missing:
        raise FreezeError(f"物理输入文件缺失：{missing}")
    estimates = _json_ready(getattr(campaign, "physics_estimates", None))
    if not isinstance(estimates, dict):
        raise FreezeError("campaign.physics_estimates 必须是映射")
    try:
        physics_model_hash = compute_physics_model_hash(
            file_paths=physics_files, estimates=estimates
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise FreezeError(f"计算 physics_model_hash 失败：{exc}") from exc
    manifest = {
        "schema": FIXED_INPUT_MANIFEST_SCHEMA,
        "campaign_id": campaign_id,
        "design_hash": str(design_hash).lower(),
        "evaluation_protocol_hash": str(protocol_hash).lower(),
        "repo_files": repo_files,
        "model_dependency": _collect_model_dependency(
            campaign, repo_root=repo
        ),
        "physics_estimates": estimates,
        "physics_model_hash": physics_model_hash,
        "campaign_files": _campaign_files(campaign_root),
        "excluded": list(_FIXED_INPUT_EXCLUDED),
    }
    # v3 campaign 的固定输入清单额外记录评分合同版本与执行侧有效物理身份；
    # 只追加新键，v2 清单键集合与摘要保持逐字节不变。
    if getattr(campaign, "task_schema_version", None) == TASK_SCHEMA_VERSION_V3:
        effective_physics_hash = (
            getattr(campaign, "effective_physics_hash", None)
            or physics_model_hash
        )
        manifest["evaluation_contract_version"] = SCORING_CONTRACT_VERSION
        manifest["effective_physics_hash"] = str(
            effective_physics_hash
        ).lower()
    _validate_fixed_manifest(manifest)
    _jsonable(manifest, field="fixed_input_manifest")
    return manifest

def _manifest_body(
    manifest: Any, *, schema: str, field: str
) -> dict[str, Any]:
    """校验清单 schema 并返回去掉 ``content_sha256`` 的普通副本。"""
    if not isinstance(manifest, Mapping):
        raise FreezeError(f"{field} 必须是映射")
    body = {
        key: value for key, value in manifest.items()
        if key != "content_sha256"
    }
    if body.get("schema") != schema:
        raise FreezeError(
            f"{field} schema 不受支持：{body.get('schema')!r}"
        )
    _jsonable(body, field=field)
    return dict(body)

def _save_manifest(
    path: Path,
    manifest: Any,
    *,
    schema: str,
    field: str,
) -> dict[str, Any]:
    """原子写清单文件；同内容幂等、不同内容拒绝，返回带摘要副本。"""
    body = _manifest_body(manifest, schema=schema, field=field)
    path = Path(path)
    if path.exists():
        try:
            existing = load_json(path)
        except (OSError, ValueError, TypeError) as exc:
            raise FreezeError(f"{field} 文件损坏，不能覆盖：{path}") from exc
        if not isinstance(existing, Mapping):
            raise FreezeError(f"{field} 文件顶层不是对象：{path}")
        if sha256_payload(dict(existing)) != sha256_payload(body):
            raise FreezeError(
                f"{field} 文件已存在且内容不同，拒绝覆盖不可变历史：{path}"
            )
        return {**dict(existing), "content_sha256": sha256_payload(body)}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, body)
    return {**body, "content_sha256": sha256_payload(body)}

def save_fixed_input_manifest(path: Path, manifest: Any) -> dict[str, Any]:
    """保存固定输入清单（原子写、同内容幂等），返回带摘要副本。"""
    return _save_manifest(
        path,
        manifest,
        schema=FIXED_INPUT_MANIFEST_SCHEMA,
        field="fixed_input_manifest",
    )

def save_candidate_manifest(path: Path, manifest: Any) -> dict[str, Any]:
    """保存候选清单（原子写、同内容幂等），返回带摘要副本。"""
    return _save_manifest(
        path,
        manifest,
        schema=CANDIDATE_MANIFEST_SCHEMA,
        field="candidate_manifest",
    )

def _candidate_manifest_modes(
    manifest: Any, *, campaign: Any = None
) -> dict[str, list[dict[str, Any]]]:
    """校验候选清单结构并返回 ``mode → 规范化条目列表``。

    校验：schema/campaign_id、两模式键、每模式候选唯一、条目字段恰好
    ``candidate_id/ordinal/is_baseline/payload_sha256``、恰好一个 baseline
    （ordinal==0）、``count_per_mode`` 与条目数一致、以及 campaign 声明的
    每模式候选数一致、``candidates_sha256`` 自洽。
    """
    body = _manifest_body(
        manifest,
        schema=CANDIDATE_MANIFEST_SCHEMA,
        field="candidate_manifest",
    )
    _require_non_empty_str(
        body.get("campaign_id"),
        field="candidate_manifest.campaign_id",
    )
    generator_version = body.get("generator_version")
    if not isinstance(generator_version, str) or not generator_version:
        raise FreezeError("candidate_manifest.generator_version 必须是字符串")
    modes_payload = body.get("modes")
    if not isinstance(modes_payload, Mapping) or set(modes_payload) != set(
        MODES
    ):
        raise FreezeError(
            "候选清单 modes 键必须恰好是两个模式："
            f"{sorted(modes_payload)}"
        )
    counts = body.get("count_per_mode")
    if not isinstance(counts, Mapping) or set(counts) != set(MODES):
        raise FreezeError("候选清单 count_per_mode 键必须恰好是两个模式")
    if campaign is not None:
        generator = getattr(campaign, "candidate_generator", None) or {}
        expected = int(generator.get("count_per_mode", 48))
    else:
        expected = None
    normalized: dict[str, list[dict[str, Any]]] = {}
    flat: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for mode in MODES:
        entries = modes_payload[mode]
        if isinstance(entries, str) or not isinstance(entries, Sequence):
            raise FreezeError(f"候选清单 modes[{mode!r}] 必须是列表")
        normalized_mode: list[dict[str, Any]] = []
        baselines = 0
        for position, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise FreezeError(
                    f"候选清单 modes[{mode!r}][{position}] 必须是映射"
                )
            expected_keys = {
                "candidate_id",
                "ordinal",
                "is_baseline",
                "payload_sha256",
            }
            if set(entry) != expected_keys:
                raise FreezeError(
                    f"候选清单条目字段必须恰好为 {sorted(expected_keys)}："
                    f"{sorted(entry)}"
                )
            candidate_id = entry.get("candidate_id")
            if not isinstance(candidate_id, str) or not candidate_id:
                raise FreezeError("候选清单条目缺少合法 candidate_id")
            if candidate_id in seen_ids:
                raise FreezeError(f"候选清单出现重复 candidate_id：{candidate_id}")
            seen_ids.add(candidate_id)
            ordinal = entry.get("ordinal")
            if isinstance(ordinal, bool) or not isinstance(ordinal, int):
                raise FreezeError(f"候选序号必须是整数：{entry!r}")
            if ordinal < 0:
                raise FreezeError(f"候选序号不能为负：{entry!r}")
            is_baseline = entry.get("is_baseline")
            if not isinstance(is_baseline, bool):
                raise FreezeError(f"候选 is_baseline 必须是布尔：{entry!r}")
            payload_sha = _require_sha256(
                entry.get("payload_sha256"),
                field=f"candidate_manifest.{candidate_id}.payload_sha256",
                error_type=FreezeError,
            )
            if is_baseline:
                baselines += 1
                if ordinal != 0:
                    raise FreezeError(
                        f"baseline 候选序号必须为 0：{candidate_id}"
                    )
            normalized_mode.append(
                {
                    "candidate_id": candidate_id,
                    "ordinal": ordinal,
                    "is_baseline": is_baseline,
                    "payload_sha256": str(payload_sha).lower(),
                }
            )
        if baselines != 1:
            raise FreezeError(
                f"候选清单 {mode!r} 必须恰好一个 baseline，实际 {baselines}"
            )
        if expected is not None and len(normalized_mode) != expected:
            raise FreezeError(
                f"候选清单 {mode!r} 应有 {expected} 个候选，"
                f"实际 {len(normalized_mode)} 个"
            )
        count_value = counts[mode]
        if isinstance(count_value, bool) or not isinstance(count_value, int):
            raise FreezeError(f"候选清单 count_per_mode[{mode!r}] 必须是整数")
        if count_value != len(normalized_mode):
            raise FreezeError(
                f"候选清单 count_per_mode[{mode!r}] 与条目数不一致："
                f"{count_value} != {len(normalized_mode)}"
            )
        normalized[mode] = normalized_mode
        flat.extend({"mode": mode, **item} for item in normalized_mode)
    recorded = _require_sha256(
        body.get("candidates_sha256"),
        field="candidate_manifest.candidates_sha256",
        error_type=FreezeError,
    )
    if str(recorded).lower() != sha256_payload(flat):
        raise FreezeError(
            "候选清单 candidates_sha256 与排序后条目不一致（可能被篡改）"
        )
    return normalized

def build_candidate_manifest(campaign: Any) -> dict[str, Any]:
    """构建候选清单：每模式 48 个候选按 ``candidate_id`` 排序。

    本函数延迟导入 ``scripts.exp.r1d_tuning_candidates``（候选生成器的
    唯一实现；``cases`` 只保留同对象 facade），使用真实
    ``generate_candidates`` 生成候选，保证清单与运行器实际展开的候选
    完全一致。延迟导入只用于避免 import 期依赖环，不掩盖真实依赖方向：
    冻结校验消费候选生成器，方向为 ``gates → candidates``。

    Args:
        campaign: 真实 ``CampaignConfig``。

    Returns:
        含 ``schema``/``campaign_id``/``generator_version``/
        ``count_per_mode``/``modes``/``candidates_sha256`` 的候选清单。

    Raises:
        FreezeError: 候选生成失败或清单自检失败。
    """
    from scripts.exp.r1d_tuning_candidates import (
        CANDIDATE_GENERATOR_VERSION,
        generate_candidates,
    )

    campaign_id = _require_non_empty_str(
        getattr(campaign, "campaign_id", None),
        field="campaign.campaign_id",
    )
    try:
        generated = generate_candidates(campaign)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise FreezeError(f"生成候选失败：{exc}") from exc
    modes: dict[str, list[dict[str, Any]]] = {}
    counts: dict[str, int] = {}
    for mode in MODES:
        candidates = list(generated.get(mode, ()))
        entries = [
            {
                "candidate_id": str(candidate.candidate_id),
                "ordinal": int(candidate.ordinal),
                "is_baseline": bool(candidate.is_baseline),
                "payload_sha256": sha256_payload(candidate.to_dict()),
            }
            for candidate in candidates
        ]
        entries.sort(key=lambda item: item["candidate_id"])
        modes[mode] = entries
        counts[mode] = len(entries)
    flat = [{"mode": mode, **item} for mode in MODES for item in modes[mode]]
    manifest = {
        "schema": CANDIDATE_MANIFEST_SCHEMA,
        "campaign_id": campaign_id,
        "generator_version": CANDIDATE_GENERATOR_VERSION,
        "count_per_mode": counts,
        "modes": modes,
        "candidates_sha256": sha256_payload(flat),
    }
    _candidate_manifest_modes(manifest, campaign=campaign)
    _jsonable(manifest, field="candidate_manifest")
    return manifest

def _entries_by_key(
    manifest: Mapping[str, Any], *, field: str, key: str
) -> dict[str, dict[str, Any]]:
    """把清单列表按唯一键转映射，重复键视为不合法。"""
    entries = manifest.get(field)
    if not isinstance(entries, list):
        raise FreezeError(f"固定输入清单 {field} 必须是列表")
    result: dict[str, dict[str, Any]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise FreezeError(f"固定输入清单 {field} 条目必须是映射")
        value = entry.get(key)
        if not isinstance(value, str) or not value:
            raise FreezeError(f"固定输入清单 {field} 条目缺少 {key}")
        if value in result:
            raise FreezeError(f"固定输入清单 {field} 重复 {key}：{value}")
        result[value] = dict(entry)
    return result

def _compare_entry_sets(
    loaded: Mapping[str, Any],
    rebuilt: Mapping[str, Any],
    *,
    field: str,
    key: str,
    compared_fields: Sequence[str],
) -> list[str]:
    """比较两组清单条目的缺失/多余/漂移，返回中文问题列表。"""
    problems: list[str] = []
    try:
        loaded_map = _entries_by_key(loaded, field=field, key=key)
        rebuilt_map = _entries_by_key(rebuilt, field=field, key=key)
    except FreezeError as exc:
        return [str(exc)]
    missing = sorted(set(rebuilt_map) - set(loaded_map))
    extra = sorted(set(loaded_map) - set(rebuilt_map))
    if missing:
        problems.append(f"{field} 缺少条目：{missing}")
    if extra:
        problems.append(f"{field} 多出条目：{extra}")
    for entry_key in sorted(set(loaded_map) & set(rebuilt_map)):
        loaded_entry = loaded_map[entry_key]
        rebuilt_entry = rebuilt_map[entry_key]
        for name in compared_fields:
            if loaded_entry.get(name) != rebuilt_entry.get(name):
                problems.append(
                    f"{field}[{entry_key}].{name} 漂移："
                    f"{loaded_entry.get(name)!r} != "
                    f"{rebuilt_entry.get(name)!r}"
                )
    return problems

def _compare_fixed_manifests(
    loaded: Mapping[str, Any], rebuilt: Mapping[str, Any]
) -> None:
    """逐项比较固定输入清单；任何漂移都抛 ``FreezeError``。"""
    problems: list[str] = []
    for name in (
        "schema",
        "campaign_id",
        "design_hash",
        "evaluation_protocol_hash",
        "physics_model_hash",
    ):
        if loaded.get(name) != rebuilt.get(name):
            problems.append(
                f"fixed_input_manifest.{name} 漂移："
                f"{loaded.get(name)!r} != {rebuilt.get(name)!r}"
            )
    # v3 清单额外记录的两个字段只在任一方存在时比较；v2 清单缺键时不比较，
    # 保持旧冻结记录可读且不因新增字段误报漂移。
    for name in (
        "evaluation_contract_version",
        "effective_physics_hash",
    ):
        if (name in loaded or name in rebuilt) and loaded.get(
            name
        ) != rebuilt.get(name):
            problems.append(
                f"fixed_input_manifest.{name} 漂移："
                f"{loaded.get(name)!r} != {rebuilt.get(name)!r}"
            )
    if _json_ready(loaded.get("physics_estimates")) != _json_ready(
        rebuilt.get("physics_estimates")
    ):
        problems.append(
            "fixed_input_manifest.physics_estimates 漂移："
            f"{loaded.get('physics_estimates')!r} != "
            f"{rebuilt.get('physics_estimates')!r}"
        )
    if list(loaded.get("excluded") or []) != list(
        rebuilt.get("excluded") or []
    ):
        problems.append(
            "fixed_input_manifest.excluded 与当前冻结排除项不一致"
        )
    problems.extend(
        _compare_entry_sets(
            loaded,
            rebuilt,
            field="repo_files",
            key="path",
            compared_fields=("role", "sha256", "size"),
        )
    )
    problems.extend(
        _compare_entry_sets(
            loaded,
            rebuilt,
            field="model_dependency",
            key="relative_path",
            compared_fields=("role", "sha256", "size"),
        )
    )
    problems.extend(
        _compare_entry_sets(
            loaded,
            rebuilt,
            field="campaign_files",
            key="path",
            compared_fields=("role", "sha256", "size"),
        )
    )
    if problems:
        raise FreezeError(
            "固定输入清单与当前仓库逐项重算结果不一致（漂移）："
            + "；".join(problems)
        )

def _compare_candidate_manifests(
    loaded: Mapping[str, Any],
    rebuilt: Mapping[str, Any],
    *,
    loaded_modes: Mapping[str, Sequence[Mapping[str, Any]]],
    rebuilt_modes: Mapping[str, Sequence[Mapping[str, Any]]],
) -> None:
    """比较候选清单：候选缺失/多出/payload 漂移都拒绝。"""
    if sha256_payload(_json_ready(loaded)) == sha256_payload(
        _json_ready(rebuilt)
    ):
        return
    problems: list[str] = []
    for name in (
        "schema",
        "campaign_id",
        "generator_version",
        "count_per_mode",
        "candidates_sha256",
    ):
        if _json_ready(loaded.get(name)) != _json_ready(rebuilt.get(name)):
            problems.append(
                f"candidate_manifest.{name} 漂移："
                f"{loaded.get(name)!r} != {rebuilt.get(name)!r}"
            )
    for mode in MODES:
        loaded_map = {
            str(item.get("candidate_id")): dict(item)
            for item in loaded_modes.get(mode, ())
        }
        rebuilt_map = {
            str(item.get("candidate_id")): dict(item)
            for item in rebuilt_modes.get(mode, ())
        }
        missing = sorted(set(rebuilt_map) - set(loaded_map))
        extra = sorted(set(loaded_map) - set(rebuilt_map))
        if missing:
            problems.append(f"候选清单 {mode} 缺少候选：{missing}")
        if extra:
            problems.append(f"候选清单 {mode} 多出候选：{extra}")
        for candidate_id in sorted(set(loaded_map) & set(rebuilt_map)):
            if loaded_map[candidate_id] != rebuilt_map[candidate_id]:
                problems.append(
                    f"候选清单 {mode}/{candidate_id} 条目漂移："
                    f"{loaded_map[candidate_id]!r} != "
                    f"{rebuilt_map[candidate_id]!r}"
                )
    raise FreezeError(
        "候选清单与当前生成器重算结果不一致（漂移）：" + "；".join(problems)
    )



# ---------------------------------------------------------------------------
# 4) Q0 冻结记录
# ---------------------------------------------------------------------------

def _resolve_evidence_path(freeze_path: Path, raw: str) -> Path:
    """把冻结证据路径解析为真实文件路径。

    约定冻结记录位于 ``<campaign_root>/reports/freeze.json``，因此相对
    路径先按 campaign root（``freeze_path.parent.parent``）解析；同时兼容
    相对 reports 目录的写法。绝对路径原样使用（测试/特殊部署）。
    """
    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate
    root_relative = freeze_path.parent.parent / candidate
    if root_relative.is_file():
        return root_relative
    reports_relative = freeze_path.parent / candidate
    if reports_relative.is_file():
        return reports_relative
    return root_relative

def _validate_checks(
    checks: Any,
    *,
    freeze_path: Path,
    error_type: type[GateError],
) -> dict[str, dict[str, Any]]:
    """校验 7 项 checklist：键集合、passed is True、证据路径/摘要真实。"""
    if not isinstance(checks, Mapping):
        raise error_type("freeze.checks 必须是映射")
    actual = set(checks)
    expected = set(FREEZE_CHECKS)
    if actual != expected:
        raise error_type(
            "freeze.checks 键集合与冻结清单不一致："
            f"缺少 {sorted(expected - actual)}，多出 {sorted(actual - expected)}"
        )
    normalized: dict[str, dict[str, Any]] = {}
    for name in FREEZE_CHECKS:
        entry = checks[name]
        if not isinstance(entry, Mapping):
            raise error_type(f"freeze.checks[{name!r}] 必须是映射")
        allowed_keys = {"passed", "evidence", "details"}
        unknown = set(entry) - allowed_keys
        if unknown:
            raise error_type(
                f"freeze.checks[{name!r}] 含未知字段：{sorted(unknown)}"
            )
        if entry.get("passed") is not True:
            raise error_type(
                f"freeze.checks[{name!r}].passed 必须为 True："
                f"{entry.get('passed')!r}"
            )
        evidence = entry.get("evidence")
        if not isinstance(evidence, list):
            raise error_type(f"freeze.checks[{name!r}].evidence 必须是列表")
        if not evidence:
            raise error_type(
                f"freeze.checks[{name!r}] 没有任何证据，禁止伪造成通过"
            )
        validated_evidence: list[dict[str, str]] = []
        for position, item in enumerate(evidence):
            if not isinstance(item, Mapping):
                raise error_type(
                    f"freeze.checks[{name!r}].evidence[{position}] 必须是映射"
                )
            if set(item) != {"path", "sha256"}:
                raise error_type(
                    f"freeze.checks[{name!r}].evidence[{position}] 必须恰好"
                    f"包含 path/sha256：{sorted(item)}"
                )
            raw_path = item.get("path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                raise error_type(
                    f"freeze.checks[{name!r}].evidence[{position}].path 非法"
                )
            expected_sha = _require_sha256(
                item.get("sha256"),
                field=(
                    f"freeze.checks[{name!r}].evidence[{position}].sha256"
                ),
                error_type=error_type,
            )
            resolved = _resolve_evidence_path(freeze_path, raw_path)
            if not resolved.is_file():
                raise error_type(
                    f"冻结证据文件不存在：{raw_path}（解析为 {resolved}）"
                )
            actual_sha = sha256_file(resolved)
            if actual_sha != expected_sha.lower():
                raise error_type(
                    f"冻结证据摘要不符：{raw_path}："
                    f"{actual_sha} != {expected_sha.lower()}"
                )
            validated_evidence.append(
                {"path": raw_path, "sha256": expected_sha.lower()}
            )
        normalized[name] = {
            "passed": True,
            "evidence": validated_evidence,
        }
        if "details" in entry:
            normalized[name]["details"] = entry["details"]
    return normalized

def _validate_run_parameters(run_parameters: Any) -> dict[str, Any]:
    """校验冻结运行参数含正数 workers/timeout_s。"""
    if not isinstance(run_parameters, Mapping):
        raise FreezeError("freeze.run_parameters 必须是映射")
    try:
        workers = _require_positive_int(
            run_parameters.get("workers"),
            field="freeze.run_parameters.workers",
        )
        timeout = _require_positive_number(
            run_parameters.get("timeout_s"),
            field="freeze.run_parameters.timeout_s",
        )
    except GateError as exc:
        # 冻结记录内的一切不合法都归为 FreezeError，调用方只需捕获一种异常。
        raise FreezeError(str(exc)) from exc
    normalized = {
        "workers": workers,
        "timeout_s": float(timeout),
    }
    for key, value in run_parameters.items():
        if key in normalized:
            continue
        _jsonable(value, field=f"freeze.run_parameters[{key!r}]")
        normalized[str(key)] = value
    return normalized

def _freeze_path_and_root(
    path: Path, campaign_root: Path | None
) -> tuple[Path, Path]:
    """规范化冻结路径与 campaign root，并要求冻结位于 ``reports/freeze.json``。"""
    path = Path(path)
    if campaign_root is None:
        root = path.parent.parent
    else:
        root = Path(campaign_root)
    resolved_path = path if path.is_absolute() else (Path.cwd() / path)
    resolved_path = resolved_path.resolve()
    resolved_root = root.resolve()
    if resolved_path.parent.parent != resolved_root:
        raise FreezeError(
            "冻结记录必须位于 <campaign_root>/reports/freeze.json："
            f"{resolved_path} 不属于 {resolved_root}"
        )
    return resolved_path, resolved_root

def _require_freeze_fields(payload: Mapping[str, Any]) -> None:
    """校验冻结记录 16 项必需字段全部存在。"""
    missing = [
        name for name in FREEZE_REQUIRED_FIELDS if name not in payload
    ]
    if missing:
        raise FreezeError(f"冻结记录缺少必需字段：{missing}")

def _validate_environment(payload: Mapping[str, Any]) -> dict[str, str]:
    """校验冻结 environment 字段齐全且与当前解释器环境完全一致。"""
    environment = payload.get("environment")
    if not isinstance(environment, Mapping):
        raise FreezeError("freeze.environment 必须是映射")
    expected = seams.installed_environment()
    actual_keys = set(environment)
    expected_keys = set(_ENVIRONMENT_FIELDS)
    if actual_keys != expected_keys:
        raise FreezeError(
            "freeze.environment 字段集合不合法："
            f"缺少 {sorted(expected_keys - actual_keys)}，"
            f"多出 {sorted(actual_keys - expected_keys)}"
        )
    for name in _ENVIRONMENT_FIELDS:
        value = environment.get(name)
        if not isinstance(value, str) or not value:
            raise FreezeError(f"freeze.environment.{name} 必须是非空字符串")
        if value != expected[name]:
            raise FreezeError(
                f"freeze.environment.{name} 与当前解释器环境不一致："
                f"{value!r} != {expected[name]!r}"
            )
    return dict(environment)

def _campaign_relative_file(
    raw: Any, *, campaign_root: Path, field: str
) -> Path:
    """把路径解析为 campaign root 内已存在且非空的文件。"""
    root = Path(campaign_root).resolve()
    candidate = Path(raw)
    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (root / candidate).resolve()
    )
    if not resolved.is_relative_to(root):
        raise FreezeError(f"{field} 必须位于 campaign root 内：{raw}")
    if not resolved.is_file():
        raise FreezeError(f"{field} 不存在：{resolved}")
    if resolved.stat().st_size <= 0:
        raise FreezeError(f"{field} 是空文件，不能作为冻结依据：{resolved}")
    return resolved

def _campaign_relative_posix(path: Path, *, campaign_root: Path) -> str:
    """返回 campaign 相对 POSIX 路径。"""
    root = Path(campaign_root).resolve()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError as exc:  # pragma: no cover - 已提前校验
        raise FreezeError(f"路径不在 campaign root 内：{resolved}") from exc

def _resolve_freeze_manifests(
    payload: Mapping[str, Any], *, campaign_root: Path
) -> tuple[dict[str, dict[str, str]], dict[str, Path]]:
    """解析并校验四条 manifest 引用（campaign 相对路径 + 文件摘要）。"""
    root = Path(campaign_root).resolve()
    manifests = payload.get("manifests")
    if not isinstance(manifests, Mapping):
        raise FreezeError("freeze.manifests 必须是映射")
    actual = set(manifests)
    expected = set(_FREEZE_MANIFEST_NAMES)
    if actual != expected:
        raise FreezeError(
            "freeze.manifests 引用名不合法："
            f"缺少 {sorted(expected - actual)}，多出 {sorted(actual - expected)}"
        )
    summary: dict[str, dict[str, str]] = {}
    resolved: dict[str, Path] = {}
    for name in _FREEZE_MANIFEST_NAMES:
        reference = manifests[name]
        if not isinstance(reference, Mapping):
            raise FreezeError(f"freeze.manifests[{name!r}] 必须是映射")
        if set(reference) != {"path", "sha256"}:
            raise FreezeError(
                f"freeze.manifests[{name!r}] 必须恰好包含 path/sha256"
            )
        raw_path = reference.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise FreezeError(
                f"freeze.manifests[{name!r}].path 必须是非空字符串"
            )
        posix = PurePosixPath(raw_path.replace("\\", "/"))
        if posix.is_absolute() or ".." in posix.parts:
            raise FreezeError(
                f"freeze.manifests[{name!r}].path 必须是 campaign 相对路径"
                f"（不允许绝对/..）：{raw_path!r}"
            )
        target = (root / Path(*posix.parts)).resolve()
        if not target.is_relative_to(root):
            raise FreezeError(
                f"freeze.manifests[{name!r}].path 越出 campaign root："
                f"{raw_path!r}"
            )
        if not target.is_file():
            raise FreezeError(
                f"冻结引用的文件不存在：{name} → {target}"
            )
        expected_sha = _require_sha256(
            reference.get("sha256"),
            field=f"freeze.manifests[{name!r}].sha256",
            error_type=FreezeError,
        )
        actual_sha = sha256_file(target)
        if actual_sha != str(expected_sha).lower():
            raise FreezeError(
                f"冻结引用的文件摘要不符：{name} → {target}："
                f"{actual_sha} != {expected_sha}"
            )
        summary[name] = {
            "path": posix.as_posix(),
            "sha256": actual_sha,
            "resolved_path": str(target),
        }
        resolved[name] = target
    return summary, resolved

def _load_manifest_json(path: Path, *, field: str) -> dict[str, Any]:
    """读取 manifest JSON 并校验顶层为对象。"""
    try:
        payload = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise FreezeError(f"{field} 字段损坏：{path}：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise FreezeError(f"{field} 顶层必须是对象：{path}")
    return dict(payload)

def _load_freeze_document(path: Path) -> dict[str, Any]:
    """读取冻结 JSON 文档（只做存在/JSON/顶层类型检查）。"""
    path = Path(path)
    if not path.is_file():
        raise FreezeError(f"Q0 冻结记录不存在：{path}")
    try:
        payload = load_json(path)
    except (OSError, ValueError, TypeError) as exc:
        raise FreezeError(f"Q0 冻结记录损坏：{path}：{exc}") from exc
    if not isinstance(payload, Mapping):
        raise FreezeError(f"Q0 冻结记录顶层必须是对象：{path}")
    return dict(payload)

def _collect_current_identity(repo_root: Path) -> dict[str, Any]:
    """采集当前 checkout 代码身份，失败统一转为 ``FreezeError``。"""
    try:
        identity = seams.collect_code_identity(Path(repo_root))
    except Exception as exc:
        raise FreezeError(f"采集当前代码身份失败：{exc}") from exc
    if not isinstance(identity, Mapping):
        raise FreezeError("collect_code_identity 返回的不是映射")
    return dict(identity)

def _verify_current_code_identity(
    payload: Mapping[str, Any], *, repo_root: Path
) -> None:
    """核对当前 checkout：必须干净且 commit/内容摘要与冻结记录一致。"""
    current = _collect_current_identity(repo_root)
    if current.get("dirty") is not False:
        raise FreezeError(
            "当前 checkout 存在未提交改动（dirty=True），禁止冻结/校验："
            f"{current.get('status_porcelain')!r}"
        )
    current_commit = current.get("git_commit")
    if not isinstance(current_commit, str) or not current_commit:
        raise FreezeError("无法读取当前 checkout 的 git_commit")
    if payload.get("code_commit") != current_commit:
        raise FreezeError(
            "冻结记录的 code_commit 与当前 checkout 不一致："
            f"{payload.get('code_commit')!r} != {current_commit!r}"
        )
    current_digest = code_identity_digest(current)
    frozen_digest = str(payload.get("code_identity_hash") or "").lower()
    if current_digest != frozen_digest:
        raise FreezeError(
            "冻结记录的 code_identity_hash 与当前代码身份摘要不一致："
            f"{frozen_digest} != {current_digest}"
        )

def _verify_campaign_rebuild(
    payload: Mapping[str, Any],
    *,
    campaign: Any,
    campaign_root: Path,
    repo_root: Path,
    loaded_fixed: Mapping[str, Any],
    loaded_candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """把冻结清单与当前仓库重算结果逐项比对（R1-01 核心）。"""
    protocol = getattr(campaign, "evaluation_protocol", None)
    protocol_hash = getattr(protocol, "hash", None)
    if str(payload.get("protocol_hash") or "").lower() != str(
        protocol_hash or ""
    ).lower():
        raise FreezeError(
            "冻结记录 protocol_hash 与 campaign 评价协议不一致："
            f"{payload.get('protocol_hash')!r} != {protocol_hash!r}"
        )
    rebuilt_fixed = build_fixed_input_manifest(
        campaign, repo_root=repo_root, campaign_root=campaign_root
    )
    _compare_fixed_manifests(loaded_fixed, rebuilt_fixed)
    if str(payload.get("input_manifest_hash") or "").lower() != (
        sha256_payload(rebuilt_fixed)
    ):
        raise FreezeError(
            "冻结记录 input_manifest_hash 与重算固定输入清单不一致"
        )
    rebuilt_candidate = seams.build_candidate_manifest(campaign)
    loaded_modes = _candidate_manifest_modes(
        loaded_candidate, campaign=campaign
    )
    rebuilt_modes = _candidate_manifest_modes(
        rebuilt_candidate, campaign=campaign
    )
    _compare_candidate_manifests(
        loaded_candidate,
        rebuilt_candidate,
        loaded_modes=loaded_modes,
        rebuilt_modes=rebuilt_modes,
    )
    if str(payload.get("candidate_manifest_hash") or "").lower() != (
        sha256_payload(rebuilt_candidate)
    ):
        raise FreezeError(
            "冻结记录 candidate_manifest_hash 与重算候选清单不一致"
        )
    return rebuilt_fixed

def _validate_freeze_payload(
    payload: Mapping[str, Any],
    *,
    path: Path,
    campaign_id: str | None,
    campaign: Any,
    campaign_root: Path | None,
    repo_root: Path,
    verify_current: bool,
) -> dict[str, Any]:
    """校验一份冻结 payload（可来自磁盘或写入前的内存构造）。"""
    resolved_path, resolved_root = _freeze_path_and_root(
        path, campaign_root
    )
    _require_freeze_fields(payload)
    if payload.get("schema") != FREEZE_SCHEMA:
        raise FreezeError(
            f"冻结记录 schema 不受支持：{payload.get('schema')!r}"
        )
    frozen_campaign = _require_non_empty_str(
        payload.get("campaign_id"), field="freeze.campaign_id"
    )
    if campaign_id is not None and frozen_campaign != campaign_id:
        raise FreezeError(
            f"冻结记录 campaign_id 不一致：{frozen_campaign!r} != "
            f"{campaign_id!r}"
        )
    if payload.get("status") != "passed":
        raise FreezeError(
            f"冻结记录 status 必须为 'passed'：{payload.get('status')!r}"
        )
    if not isinstance(payload.get("created_utc"), str) or not payload.get(
        "created_utc"
    ):
        raise FreezeError("冻结记录 created_utc 必须是非空字符串")
    code_commit = payload.get("code_commit")
    if not isinstance(code_commit, str) or not code_commit.strip():
        raise FreezeError("冻结记录 code_commit 必须是非空字符串")
    for field_name in _FREEZE_DIGEST_FIELDS:
        _require_sha256(
            payload.get(field_name),
            field=f"freeze.{field_name}",
            error_type=FreezeError,
        )
    _validate_checks(
        payload.get("checks"),
        freeze_path=resolved_path,
        error_type=FreezeError,
    )
    _validate_run_parameters(payload.get("run_parameters"))
    _validate_environment(payload)
    recorded = _require_sha256(
        payload.get("record_sha256"),
        field="freeze.record_sha256",
        error_type=FreezeError,
    )
    try:
        computed = _payload_digest(payload, field="record_sha256")
    except GateError as exc:
        raise FreezeError(str(exc)) from exc
    if recorded != computed:
        raise FreezeError(
            "冻结记录 record_sha256 与内容不一致（可能被篡改）"
        )
    summary, resolved = _resolve_freeze_manifests(
        payload, campaign_root=resolved_root
    )
    loaded_fixed = _load_manifest_json(
        resolved["fixed_input_manifest"], field="fixed_input_manifest"
    )
    loaded_candidate = _load_manifest_json(
        resolved["candidate_manifest"], field="candidate_manifest"
    )
    _validate_fixed_manifest(loaded_fixed)
    if str(payload.get("input_manifest_hash") or "").lower() != (
        sha256_payload(loaded_fixed)
    ):
        raise FreezeError(
            "冻结记录 input_manifest_hash 与 input_manifest.json 内容不一致"
        )
    if str(payload.get("candidate_manifest_hash") or "").lower() != (
        sha256_payload(loaded_candidate)
    ):
        raise FreezeError(
            "冻结记录 candidate_manifest_hash 与 candidate_manifest.json "
            "内容不一致"
        )
    p0_tasks_path = resolved["p0_tasks"]
    p0_summary_path = resolved["p0_summary"]
    if sha256_file(p0_tasks_path) != str(
        payload.get("p0_tasks_sha256") or ""
    ).lower():
        raise FreezeError("冻结记录 p0_tasks_sha256 与 P0 任务清单不一致")
    if sha256_file(p0_summary_path) != str(
        payload.get("p0_summary_sha256") or ""
    ).lower():
        raise FreezeError("冻结记录 p0_summary_sha256 与 P0 摘要不一致")
    result: dict[str, Any] = {
        "manifests": summary,
        "resolved_manifests": {
            name: str(target) for name, target in resolved.items()
        },
    }
    if verify_current:
        if campaign is None:
            raise FreezeError(
                "verify_current=True 需要提供 campaign 以重建固定输入/候选"
                "清单；只读校验请传 verify_current=False"
            )
        _verify_current_code_identity(payload, repo_root=repo_root)
        _verify_campaign_rebuild(
            payload,
            campaign=campaign,
            campaign_root=resolved_root,
            repo_root=Path(repo_root),
            loaded_fixed=loaded_fixed,
            loaded_candidate=loaded_candidate,
        )
        try:
            p0_tasks = read_tasks(p0_tasks_path)
        except (OSError, ValueError, TypeError) as exc:
            raise FreezeError(f"读取 P0 任务清单失败：{exc}") from exc
        if not p0_tasks:
            raise FreezeError("P0 任务清单为空，冻结记录缺少 P0 证据")
        first_hash = str(p0_tasks[0].code_identity_hash or "").lower()
        if first_hash != str(payload.get("code_identity_hash") or "").lower():
            raise FreezeError(
                "P0 首个任务的 code_identity_hash 与冻结记录不一致："
                f"{first_hash} != {payload.get('code_identity_hash')}"
            )
    return result

def write_freeze(
    path: Path,
    *,
    campaign_id: str,
    campaign: Any,
    code_identity: Mapping[str, Any],
    fixed_input_manifest: Mapping[str, Any],
    candidate_manifest: Mapping[str, Any],
    p0_tasks_path: Path,
    p0_summary_path: Path,
    checks: Mapping[str, Any],
    run_parameters: Mapping[str, Any],
    evidence: Mapping[str, Any] | None = None,
    campaign_root: Path,
    repo_root: Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """写 Q0 冻结记录 ``reports/freeze.json``（含四份 manifest 引用）。

    本函数不会生成或伪造任何生产数据：``checks``/``run_parameters`` 必须
    由 Q0 真实验证流程提供，证据文件必须真实存在且摘要匹配；``campaign``
    与 ``code_identity`` 必须来自当前 checkout 的真实采集（``dirty`` 必须
    为 ``False``，``code_identity_hash`` 必须等于
    :func:`code_identity_digest` 的结果）。

    Args:
        path: 冻结文件路径（约定 ``<campaign_root>/reports/freeze.json``）。
        campaign_id: 被冻结的 campaign id，必须与 campaign 一致。
        campaign: 真实 ``CampaignConfig``（重建清单与协议摘要）。
        code_identity: :func:`collect_code_identity` 的返回。
        fixed_input_manifest: :func:`build_fixed_input_manifest` 的返回。
        candidate_manifest: :func:`build_candidate_manifest` 的返回。
        p0_tasks_path: campaign root 内的 P0 任务清单（非空文件）。
        p0_summary_path: campaign root 内的 P0 摘要（非空文件）。
        checks: 7 项 checklist；每项 ``{"passed": True, "evidence": [
            "path","sha256"]}``，可带 ``details``。
        run_parameters: 至少含正数 ``workers``/``timeout_s``。
        evidence: 可选附加冻结事实字段，会合并到记录顶层并参与
            ``record_sha256``；禁止与必需字段冲突。
        campaign_root: campaign 根目录。
        repo_root: 仓库根目录（worktree 根）。

    Returns:
        写入（或幂等复用）的冻结记录，含 ``freeze_sha256`` 与解析后的
        ``manifests`` 摘要。

    Raises:
        FreezeError: 检查缺失/false/证据不可验证/参数非法/身份漂移/内容冲突。
    """
    frozen_campaign = _require_non_empty_str(
        campaign_id, field="campaign_id"
    )
    if campaign is None:
        raise FreezeError("write_freeze 需要 campaign 配置对象")
    config_campaign = _require_non_empty_str(
        getattr(campaign, "campaign_id", None),
        field="campaign.campaign_id",
    )
    if config_campaign != frozen_campaign:
        raise FreezeError(
            f"campaign_id 与 campaign 配置不一致：{frozen_campaign!r} != "
            f"{config_campaign!r}"
        )
    resolved_path, resolved_root = _freeze_path_and_root(
        path, campaign_root
    )
    normalized_checks = _validate_checks(
        checks, freeze_path=resolved_path, error_type=FreezeError
    )
    normalized_run = _validate_run_parameters(run_parameters)
    if not isinstance(code_identity, Mapping):
        raise FreezeError("code_identity 必须是映射")
    identity = dict(code_identity)
    commit = identity.get("git_commit")
    if not isinstance(commit, str) or not commit.strip():
        raise FreezeError("code_identity.git_commit 必须是非空字符串")
    if identity.get("dirty") is not False:
        raise FreezeError(
            "code_identity.dirty 必须为 False（禁止冻结未提交改动）："
            f"{identity.get('dirty')!r}"
        )
    frozen_digest = code_identity_digest(identity)
    fixed = _manifest_body(
        fixed_input_manifest,
        schema=FIXED_INPUT_MANIFEST_SCHEMA,
        field="fixed_input_manifest",
    )
    candidate = _manifest_body(
        candidate_manifest,
        schema=CANDIDATE_MANIFEST_SCHEMA,
        field="candidate_manifest",
    )
    if fixed.get("campaign_id") != frozen_campaign:
        raise FreezeError("fixed_input_manifest.campaign_id 与冻结不符")
    if candidate.get("campaign_id") != frozen_campaign:
        raise FreezeError("candidate_manifest.campaign_id 与冻结不符")
    _validate_fixed_manifest(fixed)
    _candidate_manifest_modes(candidate, campaign=campaign)
    protocol = getattr(campaign, "evaluation_protocol", None)
    protocol_hash = getattr(protocol, "hash", None)
    if not _is_sha256(protocol_hash):
        raise FreezeError("campaign.evaluation_protocol 缺少合法 hash")
    report_dir = resolved_path.parent
    report_dir.mkdir(parents=True, exist_ok=True)
    input_manifest_path = report_dir / "input_manifest.json"
    candidate_manifest_path = report_dir / "candidate_manifest.json"
    save_fixed_input_manifest(input_manifest_path, fixed)
    save_candidate_manifest(candidate_manifest_path, candidate)
    p0_tasks_file = _campaign_relative_file(
        p0_tasks_path, campaign_root=resolved_root, field="p0_tasks_path"
    )
    p0_summary_file = _campaign_relative_file(
        p0_summary_path,
        campaign_root=resolved_root,
        field="p0_summary_path",
    )
    manifests = {
        "fixed_input_manifest": {
            "path": _campaign_relative_posix(
                input_manifest_path, campaign_root=resolved_root
            ),
            "sha256": sha256_file(input_manifest_path),
        },
        "candidate_manifest": {
            "path": _campaign_relative_posix(
                candidate_manifest_path, campaign_root=resolved_root
            ),
            "sha256": sha256_file(candidate_manifest_path),
        },
        "p0_tasks": {
            "path": _campaign_relative_posix(
                p0_tasks_file, campaign_root=resolved_root
            ),
            "sha256": sha256_file(p0_tasks_file),
        },
        "p0_summary": {
            "path": _campaign_relative_posix(
                p0_summary_file, campaign_root=resolved_root
            ),
            "sha256": sha256_file(p0_summary_file),
        },
    }
    payload: dict[str, Any] = {
        "schema": FREEZE_SCHEMA,
        "campaign_id": frozen_campaign,
        "status": "passed",
        "created_utc": _utc_now(),
        "code_commit": commit,
        "code_identity_hash": frozen_digest,
        "protocol_hash": str(protocol_hash).lower(),
        "candidate_manifest_hash": sha256_payload(candidate),
        "input_manifest_hash": sha256_payload(fixed),
        "p0_tasks_sha256": sha256_file(p0_tasks_file),
        "p0_summary_sha256": sha256_file(p0_summary_file),
        "manifests": manifests,
        "environment": seams.installed_environment(),
        "run_parameters": normalized_run,
        "checks": normalized_checks,
    }
    if evidence is not None:
        if not isinstance(evidence, Mapping):
            raise FreezeError("freeze.evidence 必须是映射")
        for key, value in evidence.items():
            name = str(key)
            if name in FREEZE_REQUIRED_FIELDS:
                raise FreezeError(f"冻结证据字段与必需字段冲突：{name!r}")
            _jsonable(value, field=f"freeze.evidence[{name!r}]")
            payload[name] = value
    _jsonable(payload, field="freeze")
    payload["record_sha256"] = _payload_digest(
        payload, field="record_sha256"
    )
    info = _validate_freeze_payload(
        payload,
        path=resolved_path,
        campaign_id=frozen_campaign,
        campaign=campaign,
        campaign_root=resolved_root,
        repo_root=Path(repo_root),
        verify_current=True,
    )
    if resolved_path.exists():
        if _existing_same(
            resolved_path,
            payload,
            volatile=frozenset(FREEZE_VOLATILE_FIELDS),
        ):
            existing = _load_freeze_document(resolved_path)
            existing["freeze_sha256"] = sha256_file(resolved_path)
            existing["manifests"] = info["manifests"]
            return existing
        raise FreezeError(
            f"冻结记录已存在且内容不同，拒绝覆盖：{resolved_path}"
        )
    atomic_write_json(resolved_path, payload)
    return {
        **payload,
        "freeze_sha256": sha256_file(resolved_path),
        "manifests": info["manifests"],
    }

def validate_freeze(
    path: Path,
    *,
    campaign_id: str | None = None,
    campaign: Any = None,
    campaign_root: Path | None = None,
    repo_root: Path = _DEFAULT_REPO_ROOT,
    verify_current: bool = True,
) -> dict[str, Any]:
    """真实校验 Q0 冻结记录及其四份 manifest 引用。

    ``verify_current=True``（默认）时额外核对当前 checkout：代码身份必须
    干净且 commit/摘要一致；固定输入清单（六项配置 + 启动配置源 + 模型
    include/mesh/texture 闭包 + 物理估计 + campaign 固定文件）与候选清单
    必须能由当前仓库/生成器逐项重算一致；P0 任务清单与摘要摘要必须一致，
    且 P0 首个任务的代码身份必须等于冻结值。只读环境（如跨机复核）应显式
    传 ``verify_current=False``。

    Args:
        path: 冻结文件路径。
        campaign_id: 可选期望 campaign id。
        campaign: 真实 ``CampaignConfig``；``verify_current=True`` 时必需。
        campaign_root: campaign 根目录；缺省按冻结路径约定推导。
        repo_root: 仓库根目录。
        verify_current: 是否核当前 checkout 与重算清单。

    Returns:
        校验通过的冻结记录（含 ``freeze_sha256`` 与解析后的 manifests
        摘要）。

    Raises:
        FreezeError: 记录缺失/损坏/字段缺失/schema 不符/检查缺失或 false/
            证据缺失或摘要不符/环境或代码身份漂移/清单漂移/记录不自洽。
    """
    path = Path(path)
    payload = _load_freeze_document(path)
    info = _validate_freeze_payload(
        payload,
        path=path,
        campaign_id=campaign_id,
        campaign=campaign,
        campaign_root=campaign_root,
        repo_root=Path(repo_root),
        verify_current=verify_current,
    )
    return {
        **payload,
        "freeze_sha256": sha256_file(path),
        "manifests": info["manifests"],
    }

def load_freeze_manifests(
    path: Path, *, campaign_root: Path
) -> dict[str, Any]:
    """读取冻结记录与四份 manifest（只核引用/摘要/schema，不核当前环境）。

    供运行器 worker 在 P1+ 使用：worker 不做全仓 hash 与
    ``collect_code_identity``，只需按本函数取得冻结身份与清单，再用
    :func:`verify_task_inputs_against_freeze` 做单任务输入漂移检查。

    Args:
        path: 冻结文件路径（``<campaign_root>/reports/freeze.json``）。
        campaign_root: campaign 根目录。

    Returns:
        ``freeze_path``/``freeze_sha256``/``freeze``/``manifests``/
        ``fixed_input_manifest``/``candidate_manifest``/``p0_summary``/
        ``p0_tasks_path``/``campaign_id``/``protocol_hash``/
        ``code_identity_hash``/``p0_tasks_sha256``/``p0_summary_sha256``/
        ``environment``/``run_parameters`` 的字典。

    Raises:
        FreezeError: 记录缺失/损坏、必需字段缺失、引用越界或摘要不符。
    """
    path = Path(path)
    payload = _load_freeze_document(path)
    _require_freeze_fields(payload)
    if payload.get("schema") != FREEZE_SCHEMA:
        raise FreezeError(
            f"冻结记录 schema 不受支持：{payload.get('schema')!r}"
        )
    frozen_campaign = _require_non_empty_str(
        payload.get("campaign_id"), field="freeze.campaign_id"
    )
    summary, resolved = _resolve_freeze_manifests(
        payload, campaign_root=Path(campaign_root)
    )
    fixed = _load_manifest_json(
        resolved["fixed_input_manifest"], field="fixed_input_manifest"
    )
    candidate = _load_manifest_json(
        resolved["candidate_manifest"], field="candidate_manifest"
    )
    _validate_fixed_manifest(fixed)
    _candidate_manifest_modes(candidate)
    p0_summary = _load_manifest_json(
        resolved["p0_summary"], field="p0_summary"
    )
    environment = payload.get("environment")
    run_parameters = payload.get("run_parameters")
    return {
        "freeze_path": path,
        "freeze_sha256": sha256_file(path),
        "freeze": payload,
        "manifests": summary,
        "fixed_input_manifest": fixed,
        "candidate_manifest": candidate,
        "p0_summary": p0_summary,
        "p0_tasks_path": str(resolved["p0_tasks"]),
        "campaign_id": frozen_campaign,
        "protocol_hash": str(payload.get("protocol_hash") or ""),
        "code_identity_hash": str(
            payload.get("code_identity_hash") or ""
        ),
        "p0_tasks_sha256": str(payload.get("p0_tasks_sha256") or ""),
        "p0_summary_sha256": str(
            payload.get("p0_summary_sha256") or ""
        ),
        "environment": dict(environment)
        if isinstance(environment, Mapping)
        else {},
        "run_parameters": dict(run_parameters)
        if isinstance(run_parameters, Mapping)
        else {},
    }

def _candidate_entry(
    candidate_manifest: Mapping[str, Any],
    *,
    mode: str,
    candidate_id: str,
) -> dict[str, Any] | None:
    """在候选清单中查找并校验候选条目。"""
    modes = candidate_manifest.get("modes")
    if not isinstance(modes, Mapping):
        raise FreezeError("candidate_manifest.modes 必须是映射")
    entries = modes.get(mode)
    if entries is None:
        raise FreezeError(f"候选清单缺少 mode：{mode!r}")
    if isinstance(entries, str) or not isinstance(entries, Sequence):
        raise FreezeError(f"候选清单 modes[{mode!r}] 必须是列表")
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise FreezeError(f"候选清单 modes[{mode!r}] 条目必须是映射")
        if entry.get("candidate_id") == candidate_id:
            return dict(entry)
    return None

def _verify_repo_file_entry(
    entry: Mapping[str, Any], *, repo_root: Path, field: str
) -> None:
    """按仓库根目录重新哈希一个固定输入文件。"""
    raw_path = entry.get("path")
    if not isinstance(raw_path, str) or not raw_path:
        raise FreezeError(f"{field} 条目缺少 path")
    posix = PurePosixPath(raw_path.replace("\\", "/"))
    if posix.is_absolute() or ".." in posix.parts:
        raise FreezeError(f"{field} 条目路径不合法：{raw_path!r}")
    path = Path(repo_root) / Path(*posix.parts)
    if not path.is_file():
        raise FreezeError(f"{field} 文件不存在：{path}")
    actual = sha256_file(path)
    expected = str(entry.get("sha256") or "").lower()
    if actual != expected:
        raise FreezeError(
            f"{field} 文件摘要漂移：{raw_path}：{actual} != {expected}"
        )
    size = entry.get("size")
    if (
        isinstance(size, int)
        and not isinstance(size, bool)
        and path.stat().st_size != size
    ):
        raise FreezeError(
            f"{field} 文件大小漂移：{raw_path}："
            f"{path.stat().st_size} != {size}"
        )

def verify_task_inputs_against_freeze(
    frozen: Mapping[str, Any],
    *,
    task: TaskSpec,
    input_manifest: Mapping[str, Any],
    candidate_payload: Mapping[str, Any],
    protocol_hash: str,
    code_identity_hash: str,
    physics_model_hash: str,
    repo_root: Path = _DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """worker 侧单任务输入漂移检查（P1+ 每任务调用，不做全仓身份采集）。

    校验链：

    - campaign/代码身份/协议/物理模型摘要必须与冻结记录及任务身份三方一致；
    - 任务候选的 payload 必须存在于冻结候选清单且摘要一致；
    - worker 实际生成的任务输入清单必须与冻结的 ``protocol.json``/
      ``config.yaml`` 一致，``candidates/<id>.json`` 路径与任务候选一致；
    - argv 引用的 robot/runtime/racket 配置摘要必须等于冻结的仓库文件；
    - 用仓库根目录重新哈希冻结的六项配置、启动配置源与模型 include/mesh/
      texture 闭包，任何文件漂移立即拒绝。

    Args:
        frozen: :func:`load_freeze_manifests` 的返回。
        task: 本任务 ``TaskSpec``。
        input_manifest: worker ``_build_input_manifest`` 生成的映射。
        candidate_payload: 任务候选 JSON（``candidate.to_dict()``）。
        protocol_hash: 任务/协议摘要。
        code_identity_hash: 任务/冻结代码身份摘要。
        physics_model_hash: 任务/冻结物理模型摘要。
        repo_root: 仓库根目录。

    Returns:
        通过摘要的校验结果（含候选与文件计数）。

    Raises:
        FreezeError: 任何身份/路径/摘要不一致或文件漂移。
    """
    if not isinstance(frozen, Mapping):
        raise FreezeError("frozen 必须是 load_freeze_manifests 的返回映射")
    freeze = frozen.get("freeze")
    fixed = frozen.get("fixed_input_manifest")
    candidate_manifest = frozen.get("candidate_manifest")
    if not isinstance(freeze, Mapping):
        raise FreezeError("frozen 缺少 freeze 文档")
    if not isinstance(fixed, Mapping):
        raise FreezeError("frozen 缺少 fixed_input_manifest")
    if not isinstance(candidate_manifest, Mapping):
        raise FreezeError("frozen 缺少 candidate_manifest")
    campaign = _require_non_empty_str(
        freeze.get("campaign_id"), field="freeze.campaign_id"
    )
    if task.campaign_id != campaign:
        raise FreezeError(
            f"任务 campaign_id 与冻结记录不一致：{task.campaign_id!r} != "
            f"{campaign!r}"
        )
    frozen_code = _require_sha256(
        freeze.get("code_identity_hash"),
        field="freeze.code_identity_hash",
        error_type=FreezeError,
    )
    if str(code_identity_hash).lower() != str(frozen_code).lower():
        raise FreezeError(
            "任务代码身份与冻结记录不一致："
            f"{code_identity_hash!r} != {frozen_code!r}"
        )
    if str(task.code_identity_hash or "").lower() != str(
        frozen_code
    ).lower():
        raise FreezeError(
            "任务身份 code_identity_hash 与冻结记录不一致："
            f"{task.code_identity_hash!r} != {frozen_code!r}"
        )
    frozen_protocol = _require_sha256(
        freeze.get("protocol_hash"),
        field="freeze.protocol_hash",
        error_type=FreezeError,
    )
    if str(protocol_hash).lower() != str(frozen_protocol).lower():
        raise FreezeError(
            "协议摘要与冻结记录不一致："
            f"{protocol_hash!r} != {frozen_protocol!r}"
        )
    if str(task.evaluation_protocol_hash or "").lower() != str(
        frozen_protocol
    ).lower():
        raise FreezeError("任务身份 evaluation_protocol_hash 与冻结不一致")
    frozen_physics = _require_sha256(
        fixed.get("physics_model_hash"),
        field="fixed_input_manifest.physics_model_hash",
        error_type=FreezeError,
    )
    if str(physics_model_hash).lower() != str(frozen_physics).lower():
        raise FreezeError(
            "物理模型摘要与冻结记录不一致："
            f"{physics_model_hash!r} != {frozen_physics!r}"
        )
    if str(task.physics_model_hash or "").lower() != str(
        frozen_physics
    ).lower():
        raise FreezeError("任务身份 physics_model_hash 与冻结不一致")
    if not isinstance(candidate_payload, Mapping):
        raise FreezeError("candidate_payload 必须是映射")
    if candidate_payload.get("candidate_id") != task.candidate_id:
        raise FreezeError(
            "候选文件 candidate_id 与任务不一致："
            f"{candidate_payload.get('candidate_id')!r} != "
            f"{task.candidate_id!r}"
        )
    if candidate_payload.get("mode") != task.mode:
        raise FreezeError(
            "候选文件 mode 与任务不一致："
            f"{candidate_payload.get('mode')!r} != {task.mode!r}"
        )
    entry = _candidate_entry(
        candidate_manifest,
        mode=task.mode,
        candidate_id=task.candidate_id,
    )
    if entry is None:
        raise FreezeError(
            f"任务候选不在冻结候选清单中：{task.mode}/{task.candidate_id}"
        )
    candidate_sha = sha256_payload(candidate_payload)
    if candidate_sha != str(
        entry.get("payload_sha256") or ""
    ).lower():
        raise FreezeError(
            "候选 payload 摘要与冻结候选清单不一致："
            f"{candidate_sha} != {entry.get('payload_sha256')}"
        )
    if not isinstance(input_manifest, Mapping):
        raise FreezeError("input_manifest 必须是映射")
    if input_manifest.get("schema") != _INPUT_MANIFEST_SCHEMA:
        raise FreezeError(
            "input_manifest.schema 不受支持："
            f"{input_manifest.get('schema')!r}"
        )
    if input_manifest.get("campaign_id") != campaign:
        raise FreezeError("input_manifest.campaign_id 与冻结不一致")
    if input_manifest.get("task_id") != task.task_id:
        raise FreezeError("input_manifest.task_id 与任务不一致")
    files = input_manifest.get("files")
    if not isinstance(files, Mapping) or not files:
        raise FreezeError("input_manifest.files 必须是非空映射")
    campaign_files_raw = fixed.get("campaign_files")
    if not isinstance(campaign_files_raw, list):
        raise FreezeError("fixed_input_manifest.campaign_files 必须是列表")
    campaign_files = {
        str(entry.get("role")): dict(entry)
        for entry in campaign_files_raw
        if isinstance(entry, Mapping)
    }
    for role, frozen_role in (
        ("config", "config"),
        ("evaluation", "protocol"),
    ):
        actual = files.get(role)
        if not isinstance(actual, Mapping):
            raise FreezeError(f"input_manifest.files 缺少 {role} 文件")
        frozen_entry = campaign_files.get(frozen_role)
        if frozen_entry is None:
            raise FreezeError(f"冻结固定输入清单缺少 {frozen_role} 文件")
        if str(actual.get("path")) != str(frozen_entry.get("path")):
            raise FreezeError(
                f"输入清单 {role} 路径与冻结不一致："
                f"{actual.get('path')!r} != {frozen_entry.get('path')!r}"
            )
        if str(actual.get("sha256") or "").lower() != str(
            frozen_entry.get("sha256") or ""
        ).lower():
            raise FreezeError(
                f"输入清单 {role} 摘要与冻结不一致：{task.task_id}"
            )
    candidate_file = files.get("candidate")
    if not isinstance(candidate_file, Mapping):
        raise FreezeError("input_manifest.files 缺少 candidate 文件")
    expected_candidate_path = f"candidates/{task.candidate_id}.json"
    if PurePosixPath(
        str(candidate_file.get("path") or "").replace("\\", "/")
    ) != PurePosixPath(expected_candidate_path):
        raise FreezeError(
            "输入清单 candidate 路径与任务候选不一致："
            f"{candidate_file.get('path')!r} != "
            f"{expected_candidate_path!r}"
        )
    argv_files = input_manifest.get("argv_files")
    if not isinstance(argv_files, Mapping):
        raise FreezeError("input_manifest.argv_files 必须是映射")
    repo_files_raw = fixed.get("repo_files")
    if not isinstance(repo_files_raw, list):
        raise FreezeError("fixed_input_manifest.repo_files 必须是列表")
    repo_files = {
        str(entry.get("role")): dict(entry)
        for entry in repo_files_raw
        if isinstance(entry, Mapping)
    }
    for argv_role, repo_role in _ARGV_ROLE_TO_REPO_ROLE.items():
        actual_sha = argv_files.get(argv_role)
        frozen_entry = repo_files.get(repo_role)
        if frozen_entry is None:
            raise FreezeError(f"冻结固定输入清单缺少 {repo_role} 文件")
        if actual_sha is None:
            raise FreezeError(f"input_manifest.argv_files 缺少 {argv_role}")
        if str(actual_sha).lower() != str(
            frozen_entry.get("sha256") or ""
        ).lower():
            raise FreezeError(
                f"argv {argv_role} 配置摘要与冻结不一致：{task.task_id}"
            )
    resolved_repo = Path(repo_root)
    for entry in repo_files_raw:
        if isinstance(entry, Mapping):
            _verify_repo_file_entry(
                entry,
                repo_root=resolved_repo,
                field="repo_files",
            )
    model_dependency_raw = fixed.get("model_dependency")
    if not isinstance(model_dependency_raw, list):
        raise FreezeError("fixed_input_manifest.model_dependency 必须是列表")
    for entry in model_dependency_raw:
        if not isinstance(entry, Mapping):
            raise FreezeError("model_dependency 条目必须是映射")
        relative = entry.get("relative_path")
        if not isinstance(relative, str) or not relative:
            raise FreezeError("model_dependency 条目缺少 relative_path")
        path = resolved_repo / Path(*PurePosixPath(relative).parts)
        if not path.is_file():
            raise FreezeError(f"模型依赖文件不存在：{path}")
        actual_sha = sha256_file(path)
        expected_sha = str(entry.get("sha256") or "").lower()
        if actual_sha != expected_sha:
            raise FreezeError(
                f"模型依赖文件摘要漂移：{relative}："
                f"{actual_sha} != {expected_sha}"
            )
    return {
        "ok": True,
        "campaign_id": campaign,
        "task_id": task.task_id,
        "candidate_id": task.candidate_id,
        "candidate_payload_sha256": candidate_sha,
        "code_identity_hash": str(frozen_code).lower(),
        "protocol_hash": str(frozen_protocol).lower(),
        "physics_model_hash": str(frozen_physics).lower(),
        "verified_repo_files": len(repo_files),
        "verified_model_dependencies": len(model_dependency_raw),
        "verified_campaign_files": len(campaign_files),
    }

def _config_path(config: Any, key: str, default: str) -> Path:
    """从 CampaignConfig.paths 解析子目录（缺失时用约定默认值）。"""
    paths = getattr(config, "paths", None)
    value: Any = default
    if isinstance(paths, Mapping):
        value = paths.get(key, default)
    return Path(str(value))

# seam 回填：identity 模块定义完成后，把可被旧 facade patch 的实现名同步到 seams。
seams.installed_environment = installed_environment
seams.build_candidate_manifest = build_candidate_manifest
