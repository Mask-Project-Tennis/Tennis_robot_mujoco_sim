"""R1D JT/stop 时序对照实验的冻结合同（工具层纯函数，供 3 个脚本共用）。

本模块是 R1 返修后新增的**唯一身份与校验实现**：协调器（清单展开/串行调度）、
worker（单回合执行）与提取器（只读提取）都从这里取科学条件派生、身份哈希、
输入/工具/科学代码闭包、case 文档构建与校验，避免三处各写一套 schema 产生漂移。

设计约束
--------
- **不加载仿真**：只依赖标准库与 ``scripts.exp.r1d_tuning_schema``（后者只做
  规范 JSON/哈希/原子写），导入本模块不得导入 MuJoCo。
- **单一派生**：case 身份、pair 身份、case_key、pair_key、case 文档的冗余字段
  全部由 ``scientific_condition`` 派生；调用方不得独立填写。
- **身份只含科学输入**：条件不含输出目录、时间戳、主机名、attempt 路径与
  任何绝对路径；``resolved_config`` 为完整配置快照（路径仓库相对）。
- **只增不改**：schema 与工具版本变化必须升级 ``TOOL_VERSION``；旧版本工件由
  提取器以 legacy 模式只读识别（身份闭包不可证明，只能标记 unknown）。

本模块的公开函数分为四组：

1. 常量：schema/tool 版本、输入角色、科学代码闭包根、工具文件清单、线程变量名。
2. 派生：``build_condition``/``condition_identity``/``case_key``/``pair_key``/
   ``pair_condition``/``case_document``。
3. 校验：``validate_condition``/``validate_case_document``/
   ``validate_legacy_case``。
4. 运行期证据：``science_code_payload``/``tool_code_payload``/
   ``build_input_records``/``verify_execution_identity``/
   ``verify_resolved_config``/``resolved_config_payload``/
   ``config_summary_from_resolved``/``collect_thread_env``。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import subprocess
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import (
    atomic_write_json,
    canonical_json,
    sha256_text,
)

# --------------------------------------------------------------------------- #
# 版本与冻结清单
# --------------------------------------------------------------------------- #

#: 工具版本：任何影响提取语义/身份派生的改动都必须升级版本。
TOOL_VERSION = "r1d_timing_comparison_v5"
#: 第 1 轮候选曾被 Codex 审查的旧工具版本（仅提取器 legacy 只读识别用）。
LEGACY_TOOL_VERSION = "r1d_timing_comparison_v1"

CONDITION_SCHEMA = "r1d_timing_condition_v2"
CASE_SCHEMA = "r1d_timing_case_v2"
EXPANSION_SCHEMA = "r1d_timing_expansion_v2"
RUN_SCHEMA = "r1d_timing_run_v2"
COMPLETION_SCHEMA = "r1d_timing_completion_v2"
ATTEMPT_ERROR_SCHEMA = "r1d_timing_attempt_error_v2"
IDENTITY_EVIDENCE_SCHEMA = "r1d_timing_identity_evidence_v2"

LEGACY_CONDITION_SCHEMA = "r1d_timing_condition_v1"
LEGACY_CASE_SCHEMA = "r1d_timing_case_v1"
LEGACY_EXPANSION_SCHEMA = "r1d_timing_expansion_v1"
LEGACY_COMPLETION_SCHEMA = "r1d_timing_completion_v1"

#: 评价协议在 campaign YAML 中的小节名（冻结，不可配置）。
PROTOCOL_KEY = "evaluation_protocol"
#: 四类任务输入文件角色（进入 ``scientific_condition.inputs``）。
INPUT_ROLES = ("robot_profile", "runtime", "racket", "task")
#: 科学代码闭包根：这些仓库路径下的**已跟踪文件**共同构成科学代码身份。
CLOSURE_ROOTS = ("src", "configs", "assets", "requirements.txt", "setup.py")
#: 本任务自有工具文件：协调器/worker/提取器/本模块自身的字节内容进入工具身份。
TOOL_FILES = (
    "scripts/exp/r1d_timing_contract.py",
    "scripts/exp/r1d_timing_evidence.py",
    "scripts/exp/run_r1d_timing_comparison.py",
    "scripts/exp/_run_r1d_timing_episode.py",
    "scripts/extract/extract_r1d_timing_comparison.py",
)
#: 工具执行实际依赖的既有脚本（R2-05）：这些文件的本地变更会改变进程时钟、
#: 清理、序列化或清单校验语义，却没有进入科学代码闭包（``scripts`` 不在
#: ``CLOSURE_ROOTS`` 中），因此必须与 4 个自有工具文件一起进入工具身份。
TOOL_DEPENDENCY_FILES = (
    "scripts/exp/episode_process.py",
    "scripts/exp/r1d_tuning_schema.py",
)
#: 工具身份的真实文件清单：自有工具 + 既有依赖（逐字节 sha256）。
TOOL_IDENTITY_FILES = TOOL_FILES + TOOL_DEPENDENCY_FILES
#: 线程相关环境变量：执行回合必须继承父环境并记录实际取值，不得强制覆盖。
THREAD_ENV_NAMES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
#: 允许的模式/策略/延迟剖面（与冻结 manifest 一致）。
ALLOWED_MODES = ("torque", "position")
ALLOWED_POLICIES = ("jt", "stop")
ALLOWED_DELAY_PROFILES = ("burst", "overrun")
#: 期望后端三层事实（tools 不重写后端，只记录并核对）。
EXPECTED_BACKEND = {
    "solver_backend": "auto",
    "requested": "python",
    "effective": "python-fd",
    "finite_difference": True,
}
#: 条件顶层键的精确集合（未知键拒绝，缺失键拒绝）。
CONDITION_KEYS = frozenset(
    {
        "schema",
        "tool_version",
        "comparison_id",
        "phase",
        "subset",
        "replicate_id",
        "mode",
        "policy",
        "delay_profile",
        "seed",
        "scenario",
        "inputs",
        "config_inputs",
        "resolved_config",
        "config_summary",
        "timing",
        "derivation",
        "protocol",
        "expected_backend",
        "science_code",
        "tool_code",
    }
)
#: 配置快照中必须存在的顶层键（证明保存的是完整 resolved 配置，而非精选字段）。
REQUIRED_RESOLVED_KEYS = frozenset(
    {
        "robot_id",
        "actuator_mode",
        "dt",
        "seed",
        "mpc_config",
        "cost_config",
        "hitting_config",
        "perception_config",
        "serve_config",
        "scene_config",
        "solver_config",
        "solver_backend",
        "ball_physics",
        "target_center",
        "target_offset",
        "workspace_radius",
        "robot_profile_path",
        "runtime_path",
        "racket_path",
        "task_path",
        "sources",
    }
)
#: 配置快照中允许出现的科学条件键（``resolved_config`` 的派生摘要字段）。
CONFIG_SUMMARY_KEYS = (
    "robot_id",
    "actuator_mode",
    "candidate_mode",
    "dt",
    "replan_interval",
    "total_horizon",
    "fixed_horizon",
    "follow_through_steps",
    "no_follow_through",
    "far_threshold",
    "racket_speed",
    "target_speed",
    "normal_weight",
    "solver_backend",
    "kp",
    "kd",
)


class ContractError(ValueError):
    """冻结合同校验失败（消息含具体字段与原因，供 CLI 映射退出码）。"""


# --------------------------------------------------------------------------- #
# 基础类型/路径/JSON 辅助
# --------------------------------------------------------------------------- #


def _reject(label: str, message: str) -> None:
    """统一抛出 ``ContractError``（中文原因）。"""
    raise ContractError(f"{label}：{message}")


def require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    """要求 value 是映射（dict/OrderedDict 等）。"""
    if not isinstance(value, Mapping):
        _reject(label, f"必须是对象，实际类型 {type(value).__name__}")
    return value


def require_str(value: Any, label: str) -> str:
    """要求 value 是非空字符串。"""
    if not isinstance(value, str) or not value.strip():
        _reject(label, f"必须是非空字符串，实际 {value!r}")
    return value


def require_int(value: Any, label: str) -> int:
    """要求 value 是整数（bool 不算整数）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        _reject(label, f"必须是整数，实际 {value!r}")
    return int(value)


def require_number(value: Any, label: str) -> float:
    """要求 value 是有限数值（bool 不算数值）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _reject(label, f"必须是数值，实际 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        _reject(label, f"必须是有限数值，实际 {value!r}")
    return number


def require_sha256(value: Any, label: str) -> str:
    """要求 value 是 64 位小写十六进制 SHA256 摘要。"""
    text = require_str(value, label)
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        _reject(label, f"必须是 64 位小写十六进制 SHA256，实际 {text!r}")
    return text


def repo_relative(path: Path | str, project_root: Path | str) -> str:
    """把仓库内路径转成 POSIX 仓库相对路径；仓库外路径拒绝。"""
    root = Path(project_root).resolve()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = (root / candidate).resolve()
    else:
        candidate = candidate.resolve()
    try:
        return candidate.relative_to(root).as_posix()
    except ValueError:
        _reject("路径", f"不在仓库根内：{path}（root={root}）")


def repo_path(relative: str, project_root: Path | str) -> Path:
    """把仓库相对路径拼成绝对路径；拒绝绝对路径与 ``..`` 越界。"""
    text = require_str(relative, "相对路径")
    candidate = Path(text)
    if candidate.is_absolute():
        _reject("相对路径", f"不允许绝对路径：{text}")
    try:
        return (Path(project_root).resolve() / candidate).resolve()
    except OSError as exc:  # pragma: no cover - 平台差异
        raise ContractError(f"相对路径解析失败：{text}（{exc}）") from exc


def _is_absolute_like(text: str) -> bool:
    """判断字符串是否像绝对路径（POSIX 或 Windows 盘符）。"""
    if text.startswith("/"):
        return True
    return len(text) >= 3 and text[1] == ":" and text[2] in {"/", "\\"}


def _guard_identity_strings(value: Any, label: str) -> None:
    """递归拒绝条件中的绝对路径、时间戳与 attempt 路径（身份不得依赖执行现场）。"""
    if isinstance(value, Mapping):
        for key, item in value.items():
            _guard_identity_strings(item, f"{label}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _guard_identity_strings(item, f"{label}[{index}]")
        return
    if isinstance(value, str):
        if _is_absolute_like(value):
            _reject(label, f"科学条件不得含绝对路径：{value!r}")
        for token in ("attempt-", "started_utc", "finished_utc", "generated_utc"):
            if token in value:
                _reject(label, f"科学条件不得含执行现场标记 {token!r}：{value!r}")
        return


def _json_native(value: Any, label: str = "值") -> Any:
    """把常见 Python 对象递归转成 JSON 原生值（拒绝未知类型）。"""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            _reject(label, f"不允许 NaN/Inf：{value!r}")
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_native(item, f"{label}.{key}") for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if is_dataclass(value) and not isinstance(value, type):
        return _json_native(asdict(value), label)
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_native(tolist(), label)
    if hasattr(value, "item") and callable(value.item):  # numpy 标量
        return _json_native(value.item(), label)
    _reject(label, f"不是 JSON 原生值，类型 {type(value).__name__}")


def json_native(value: Any) -> Any:
    """公开的 JSON 原生化封装（供 3 个脚本复用）。"""
    return _json_native(value)


def deep_equal(left: Any, right: Any) -> bool:
    """按规范 JSON 语义比较两值是否逐字节等价。"""
    try:
        return canonical_json(left) == canonical_json(right)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"值无法规范化为 JSON：{exc}") from exc


def read_json(path: Path | str, *, label: str | None = None) -> Any:
    """读取 UTF-8 JSON 文件（错误信息带字段标签）。"""
    target = Path(path)
    text = label or target.as_posix()
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ContractError(f"无法读取 {text}：{exc}") from exc
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ContractError(f"{text} 不是合法 JSON：{exc}") from exc


def write_json(path: Path | str, payload: Any) -> None:
    """原子写 JSON（委托 ``r1d_tuning_schema.atomic_write_json``）。"""
    atomic_write_json(Path(path), payload)


def sha256_bytes(payload: bytes) -> str:
    """字节内容的 SHA256 十六进制摘要。"""
    return hashlib.sha256(payload).hexdigest()


# --------------------------------------------------------------------------- #
# 科学代码 / 工具代码闭包
# --------------------------------------------------------------------------- #


def _git(project_root: Path | str, *args: str) -> str:
    """执行只读 git 命令并返回 stdout（失败抛 ContractError）。"""
    command = ["git", *args]
    try:
        completed = subprocess.run(
            command,
            cwd=str(Path(project_root)),
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise ContractError(f"无法执行 git：{exc}") from exc
    if completed.returncode != 0:
        raise ContractError(
            "git 命令失败：" + " ".join(command) + f"；stderr={completed.stderr.strip()}"
        )
    return completed.stdout


def _parse_porcelain_paths(output: str) -> list[str]:
    """解析 ``git status --porcelain -z`` 输出中的路径（含重命名旧路径）。"""
    paths: list[str] = []
    fields = output.split("\0")
    index = 0
    while index < len(fields):
        entry = fields[index]
        index += 1
        if not entry:
            continue
        if len(entry) < 4:
            continue
        status = entry[:2]
        path = entry[3:]
        paths.append(path)
        if ("R" in status or "C" in status) and index < len(fields) and fields[index]:
            # 重命名/复制记录的下一个 NUL 字段是旧路径
            paths.append(fields[index])
            index += 1
    return paths


def science_code_payload(project_root: Path | str) -> dict[str, Any]:
    """计算科学代码身份：HEAD commit/tree + 闭包文件 git blob 摘要 + 工作树脏路径。

    Returns:
        含 ``schema/repo_commit/repo_tree/roots/dirty/dirty_paths/file_count/
        closure_algorithm/closure_sha256`` 的字典（无时间戳，可复现）。

    Raises:
        ContractError: git 不可用或仓库状态非法。
    """
    root = Path(project_root).resolve()
    commit = _git(root, "rev-parse", "HEAD").strip()
    tree = _git(root, "rev-parse", "HEAD^{tree}").strip()
    if not commit or not tree:
        raise ContractError("科学代码身份：无法读取 HEAD commit/tree")
    ls_tree = _git(root, "ls-tree", "-r", "--full-tree", "HEAD", "--", *CLOSURE_ROOTS)
    entries: list[list[str]] = []
    for line in ls_tree.splitlines():
        if not line.strip():
            continue
        meta, _, path = line.partition("\t")
        parts = meta.split()
        if len(parts) != 3 or parts[1] != "blob":
            continue
        entries.append([path, parts[2]])
    entries.sort(key=lambda item: item[0])
    closure = sha256_text(
        canonical_json(
            {
                "algorithm": "git_blob_v1",
                "roots": list(CLOSURE_ROOTS),
                "files": entries,
            }
        )
    )
    status = _git(root, "status", "--porcelain", "-z", "--", *CLOSURE_ROOTS)
    dirty_paths = sorted(set(_parse_porcelain_paths(status)))
    return {
        "schema": "r1d_science_code_v2",
        "repo_commit": commit,
        "repo_tree": tree,
        "roots": list(CLOSURE_ROOTS),
        "dirty": bool(dirty_paths),
        "dirty_paths": dirty_paths,
        "file_count": len(entries),
        "closure_algorithm": "git_blob_v1",
        "closure_sha256": closure,
    }


def tool_code_payload(project_root: Path | str) -> dict[str, Any]:
    """计算工具代码身份：本任务工具脚本的字节摘要清单（仓库相对路径）。"""
    root = Path(project_root).resolve()
    files: list[list[Any]] = []
    for relative in TOOL_IDENTITY_FILES:
        path = repo_path(relative, root)
        if not path.is_file():
            raise ContractError(f"工具文件缺失：{relative}（{path}）")
        data = path.read_bytes()
        files.append([relative, sha256_bytes(data), len(data)])
    files.sort(key=lambda item: item[0])
    closure = sha256_text(
        canonical_json({"algorithm": "tool_sha256_v1", "files": files})
    )
    return {
        "schema": "r1d_tool_code_v2",
        "tool_version": TOOL_VERSION,
        "files": files,
        "closure_algorithm": "tool_sha256_v1",
        "closure_sha256": closure,
    }


def collect_thread_env(environ: Mapping[str, str] | None = None) -> dict[str, str | None]:
    """采集线程相关环境变量的当前取值（None 表示未设置）。"""
    source = environ if environ is not None else os_environ()
    return {name: source.get(name) for name in THREAD_ENV_NAMES}


def os_environ() -> Mapping[str, str]:
    """返回进程环境（单独封装便于测试注入）。"""
    import os

    return os.environ


# --------------------------------------------------------------------------- #
# 条件构建与身份派生
# --------------------------------------------------------------------------- #


def config_summary_from_resolved(
    resolved_config: Mapping[str, Any], mode: str
) -> dict[str, Any]:
    """从完整 resolved 配置快照派生进入身份的精选摘要（单一实现）。"""
    resolved = require_mapping(_json_native(resolved_config, "resolved_config"), "resolved_config")
    mpc = require_mapping(resolved.get("mpc_config"), "resolved_config.mpc_config")

    def _mpc_int(key: str) -> int:
        value = mpc.get(key)
        number = require_number(value, f"resolved_config.mpc_config.{key}")
        if not number.is_integer():
            _reject(f"resolved_config.mpc_config.{key}", f"必须是整数，实际 {value!r}")
        return int(number)

    def _mpc_float(key: str) -> float:
        return require_number(mpc.get(key), f"resolved_config.mpc_config.{key}")

    def _mpc_optional_int(key: str) -> int | None:
        value = mpc.get(key)
        if value is None:
            return None
        return _mpc_int(key)

    def _gains(key: str) -> list[float] | None:
        value = resolved.get(key)
        if value is None:
            return None
        if not isinstance(value, (list, tuple)) or len(value) != 7:
            _reject(f"resolved_config.{key}", f"必须是 7 维数组或 null，实际 {value!r}")
        return [require_number(item, f"resolved_config.{key}[{index}]") for index, item in enumerate(value)]

    summary = {
        "robot_id": require_str(resolved.get("robot_id"), "resolved_config.robot_id"),
        "actuator_mode": require_str(
            resolved.get("actuator_mode"), "resolved_config.actuator_mode"
        ),
        "candidate_mode": mode,
        "dt": require_number(resolved.get("dt"), "resolved_config.dt"),
        "replan_interval": _mpc_int("replan_interval"),
        "total_horizon": _mpc_int("total_horizon"),
        "fixed_horizon": _mpc_optional_int("fixed_horizon"),
        "follow_through_steps": _mpc_optional_int("follow_through_steps"),
        "no_follow_through": bool(mpc.get("no_follow_through")),
        "far_threshold": _mpc_float("far_threshold"),
        "racket_speed": _mpc_float("racket_speed"),
        "target_speed": _mpc_float("target_speed"),
        "normal_weight": _mpc_float("normal_weight"),
        "solver_backend": require_str(
            resolved.get("solver_backend"), "resolved_config.solver_backend"
        ),
        "kp": _gains("kp"),
        "kd": _gains("kd"),
    }
    summary["no_follow_through"] = bool(mpc.get("no_follow_through"))
    return _json_native(summary, "config_summary")


def resolved_config_payload(
    config_mapping: Mapping[str, Any], project_root: Path | str
) -> dict[str, Any]:
    """把 ``config_to_dict`` 输出规范化为路径中性的完整配置快照。

    删除执行输出/CLI 字段（``output_dir``/``viewer``/``no_plot``/
    ``explicit_options``），其余完整保留；所有仓库内绝对路径改为相对路径。
    """
    payload = _json_native(require_mapping(config_mapping, "config_to_dict"), "resolved_config")
    for key in ("output_dir", "viewer", "no_plot", "explicit_options"):
        payload.pop(key, None)
    payload = _neutralize_paths(payload, project_root, "resolved_config")
    return payload


def _neutralize_paths(value: Any, project_root: Path | str, label: str) -> Any:
    """递归把绝对路径改写成仓库相对路径（仓库外绝对路径拒绝）。"""
    if isinstance(value, Mapping):
        return {
            str(key): _neutralize_paths(item, project_root, f"{label}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _neutralize_paths(item, project_root, f"{label}[{index}]")
            for index, item in enumerate(value)
        ]
    if isinstance(value, str) and _is_absolute_like(value):
        return repo_relative(value, project_root)
    return value


def build_input_records(
    role_paths: Mapping[str, str],
    project_root: Path | str,
    *,
    frozen_sha256: Mapping[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """构建四类输入文件记录（相对路径 + 实际字节摘要），可核对冻结哈希。"""
    root = Path(project_root).resolve()
    unknown = set(role_paths) - set(INPUT_ROLES)
    missing = set(INPUT_ROLES) - set(role_paths)
    if unknown:
        _reject("inputs", f"存在未知角色：{sorted(unknown)}")
    if missing:
        _reject("inputs", f"缺少角色：{sorted(missing)}")
    frozen = frozen_sha256 or {}
    records: dict[str, dict[str, str]] = {}
    for role in INPUT_ROLES:
        relative = repo_relative(require_str(role_paths[role], f"inputs.{role}"), root)
        path = root / relative
        if not path.is_file():
            _reject(f"inputs.{role}", f"输入文件不存在：{relative}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        frozen_value = frozen.get(role)
        if frozen_value is not None and require_sha256(
            frozen_value, f"scenario.input_sha256.{role}"
        ) != digest:
            _reject(
                f"inputs.{role}",
                f"文件摘要与场景冻结值不一致：expected={frozen_value!r} actual={digest!r}",
            )
        records[role] = {"path": relative, "sha256": digest}
    return records


def build_condition(
    *,
    project_root: Path | str,
    comparison_id: str,
    phase: str,
    subset: str,
    replicate_id: str,
    mode: str,
    policy: str,
    delay_profile: str,
    seed: int,
    scenario_path: str,
    scenario_sha256: str,
    inputs: Mapping[str, Mapping[str, str]],
    config_inputs: Mapping[str, Any],
    resolved_config: Mapping[str, Any],
    timing: Mapping[str, Any],
    derivation: Mapping[str, Any],
    protocol: Mapping[str, Any],
    expected_backend: Mapping[str, Any],
    science_code: Mapping[str, Any],
    tool_code: Mapping[str, Any],
) -> dict[str, Any]:
    """构建单一规范科学条件（所有字段显式传入，内部完成规范化与校验）。"""
    condition = {
        "schema": CONDITION_SCHEMA,
        "tool_version": TOOL_VERSION,
        "comparison_id": require_str(comparison_id, "comparison_id"),
        "phase": require_str(phase, "phase"),
        "subset": require_str(subset, "subset"),
        "replicate_id": require_str(replicate_id, "replicate_id"),
        "mode": require_str(mode, "mode"),
        "policy": require_str(policy, "policy"),
        "delay_profile": require_str(delay_profile, "delay_profile"),
        "seed": require_int(seed, "seed"),
        "scenario": {
            "path": repo_relative(require_str(scenario_path, "scenario_path"), project_root),
            "sha256": require_sha256(scenario_sha256, "scenario_sha256"),
        },
        "inputs": {
            role: {
                "path": require_str(entry.get("path"), f"inputs.{role}.path"),
                "sha256": require_sha256(entry.get("sha256"), f"inputs.{role}.sha256"),
            }
            for role, entry in require_mapping(inputs, "inputs").items()
        },
        "config_inputs": _json_native(config_inputs, "config_inputs"),
        "resolved_config": _json_native(resolved_config, "resolved_config"),
        "config_summary": config_summary_from_resolved(resolved_config, mode),
        "timing": _json_native(timing, "timing"),
        "derivation": _json_native(derivation, "derivation"),
        "protocol": _json_native(protocol, "protocol"),
        "expected_backend": _json_native(expected_backend, "expected_backend"),
        "science_code": _json_native(science_code, "science_code"),
        "tool_code": _json_native(tool_code, "tool_code"),
    }
    validate_condition(condition)
    return condition


def condition_identity(condition: Mapping[str, Any]) -> str:
    """重算科学条件身份（规范 JSON 的 SHA256）。"""
    return sha256_text(canonical_json(_json_native(condition, "scientific_condition")))


def case_key(condition: Mapping[str, Any]) -> str:
    """由科学身份派生 case_key（包含 phase/replicate_id/工具版本）。"""
    return "case:" + condition_identity(condition)


def pair_condition(condition: Mapping[str, Any]) -> dict[str, Any]:
    """派生 pair 科学条件：去掉策略及策略派生的 exhaustion_policy。"""
    pair = _json_native(condition, "scientific_condition")
    pair.pop("policy", None)
    timing = pair.get("timing")
    if isinstance(timing, dict):
        timing.pop("exhaustion_policy", None)
    return pair


def pair_key(condition: Mapping[str, Any]) -> str:
    """由 pair 科学条件派生 pair_key（策略两侧共享）。"""
    return "pair:" + sha256_text(canonical_json(pair_condition(condition)))


def case_document(condition: Mapping[str, Any], *, case_id: str) -> dict[str, Any]:
    """由一个科学条件生成完整 case 文档（冗余字段全部派生，禁止手填）。"""
    validate_condition(condition)
    identity = condition_identity(condition)
    mode = condition["mode"]
    flat = {
        "schema": CASE_SCHEMA,
        "case_id": require_str(case_id, "case_id"),
        "case_key": case_key(condition),
        "pair_key": pair_key(condition),
        "identity_sha256": identity,
        "mode": mode,
        "delay_profile": condition["delay_profile"],
        "exhaustion_policy": condition["policy"],
        "seed": condition["seed"],
        "scenario_path": condition["scenario"]["path"],
        "scenario_sha256": condition["scenario"]["sha256"],
        "config_inputs": copy.deepcopy(condition["config_inputs"]),
        "input_files": copy.deepcopy(condition["inputs"]),
        "config_summary": copy.deepcopy(condition["config_summary"]),
        "protocol": copy.deepcopy(condition["protocol"]),
        "timing": copy.deepcopy(condition["timing"]),
        "derivation": copy.deepcopy(condition["derivation"]),
        "expected_backend": copy.deepcopy(condition["expected_backend"]),
        "science_code": copy.deepcopy(condition["science_code"]),
        "tool_code": copy.deepcopy(condition["tool_code"]),
        "scientific_condition": copy.deepcopy(condition),
    }
    validate_case_document(flat)
    return flat


# --------------------------------------------------------------------------- #
# 条件 / case 文档校验
# --------------------------------------------------------------------------- #


def validate_condition(condition: Mapping[str, Any]) -> None:
    """严格校验科学条件：schema/键集合/类型/枚举/相对路径/无现场标记。"""
    data = require_mapping(condition, "scientific_condition")
    unknown = set(data) - CONDITION_KEYS
    missing = CONDITION_KEYS - set(data)
    if unknown:
        _reject("scientific_condition", f"含未知键：{sorted(unknown)}")
    if missing:
        _reject("scientific_condition", f"缺少键：{sorted(missing)}")
    if data["schema"] != CONDITION_SCHEMA:
        _reject("scientific_condition.schema", f"必须是 {CONDITION_SCHEMA}，实际 {data['schema']!r}")
    if data["tool_version"] != TOOL_VERSION:
        _reject(
            "scientific_condition.tool_version",
            f"必须是 {TOOL_VERSION}，实际 {data['tool_version']!r}",
        )
    for key in ("comparison_id", "phase", "subset", "replicate_id"):
        require_str(data[key], f"scientific_condition.{key}")
    mode = require_str(data["mode"], "scientific_condition.mode")
    policy = require_str(data["policy"], "scientific_condition.policy")
    profile = require_str(data["delay_profile"], "scientific_condition.delay_profile")
    if mode not in ALLOWED_MODES:
        _reject("scientific_condition.mode", f"必须是 {ALLOWED_MODES} 之一，实际 {mode!r}")
    if policy not in ALLOWED_POLICIES:
        _reject("scientific_condition.policy", f"必须是 {ALLOWED_POLICIES} 之一，实际 {policy!r}")
    if profile not in ALLOWED_DELAY_PROFILES:
        _reject(
            "scientific_condition.delay_profile",
            f"必须是 {ALLOWED_DELAY_PROFILES} 之一，实际 {profile!r}",
        )
    require_int(data["seed"], "scientific_condition.seed")
    scenario = require_mapping(data["scenario"], "scientific_condition.scenario")
    require_str(scenario.get("path"), "scientific_condition.scenario.path")
    require_sha256(scenario.get("sha256"), "scientific_condition.scenario.sha256")
    inputs = require_mapping(data["inputs"], "scientific_condition.inputs")
    if set(inputs) != set(INPUT_ROLES):
        _reject("scientific_condition.inputs", f"角色必须恰为 {list(INPUT_ROLES)}，实际 {sorted(inputs)}")
    for role in INPUT_ROLES:
        entry = require_mapping(inputs[role], f"scientific_condition.inputs.{role}")
        require_str(entry.get("path"), f"scientific_condition.inputs.{role}.path")
        require_sha256(entry.get("sha256"), f"scientific_condition.inputs.{role}.sha256")
    config_inputs = require_mapping(data["config_inputs"], "scientific_condition.config_inputs")
    for key in ("robot_config", "runtime_config", "racket_config"):
        require_str(config_inputs.get(key), f"scientific_condition.config_inputs.{key}")
        if config_inputs[key] != inputs[
            {"robot_config": "robot_profile", "runtime_config": "runtime", "racket_config": "racket"}[key]
        ]["path"]:
            _reject(
                f"scientific_condition.config_inputs.{key}",
                "必须与 inputs 对应角色路径一致（执行参数不得独立漂移）",
            )
    if not isinstance(config_inputs.get("position_mode"), bool):
        _reject("scientific_condition.config_inputs.position_mode", "必须是布尔值")
    if config_inputs.get("serve_box") is not True:
        _reject("scientific_condition.config_inputs.serve_box", "必须为 true")
    require_number(config_inputs.get("ball_speed"), "scientific_condition.config_inputs.ball_speed")
    require_mapping(config_inputs.get("mode_overrides"), "scientific_condition.config_inputs.mode_overrides")
    resolved = require_mapping(data["resolved_config"], "scientific_condition.resolved_config")
    missing_resolved = REQUIRED_RESOLVED_KEYS - set(resolved)
    if missing_resolved:
        _reject(
            "scientific_condition.resolved_config",
            f"不是完整 resolved 配置，缺少键：{sorted(missing_resolved)}",
        )
    if not isinstance(resolved.get("ball_physics"), Mapping) or not resolved["ball_physics"]:
        _reject(
            "scientific_condition.resolved_config.ball_physics",
            "必须是完整的球物理配置对象（不得为 null/空）",
        )
    summary = require_mapping(data["config_summary"], "scientific_condition.config_summary")
    expected_summary = config_summary_from_resolved(resolved, mode)
    if not deep_equal(summary, expected_summary):
        _reject(
            "scientific_condition.config_summary",
            "必须由 resolved_config 派生且逐字段一致（禁止独立填写）",
        )
    if summary.get("actuator_mode") != mode:
        _reject("scientific_condition.config_summary.actuator_mode", f"必须等于 mode {mode!r}")
    timing = require_mapping(data["timing"], "scientific_condition.timing")
    timing_unknown = set(timing) - {
        "prepare_wait_s",
        "first_response_delay_s",
        "replan_delay_cycle_s",
        "exhaustion_policy",
    }
    timing_missing = {
        "prepare_wait_s",
        "first_response_delay_s",
        "replan_delay_cycle_s",
        "exhaustion_policy",
    } - set(timing)
    if timing_unknown or timing_missing:
        _reject(
            "scientific_condition.timing",
            f"键集合非法：未知={sorted(timing_unknown)} 缺失={sorted(timing_missing)}",
        )
    for key in ("prepare_wait_s", "first_response_delay_s"):
        value = timing[key]
        if value is not None:
            require_number(value, f"scientific_condition.timing.{key}")
    if timing["prepare_wait_s"] is None and timing["first_response_delay_s"] is None:
        _reject("scientific_condition.timing", "不允许无限等待（两个等待字段同时为 null）")
    cycle = timing["replan_delay_cycle_s"]
    if not isinstance(cycle, list) or not cycle:
        _reject("scientific_condition.timing.replan_delay_cycle_s", "必须是非空数组")
    for index, item in enumerate(cycle):
        require_number(item, f"scientific_condition.timing.replan_delay_cycle_s[{index}]")
    if timing["exhaustion_policy"] != policy:
        _reject(
            "scientific_condition.timing.exhaustion_policy",
            f"必须等于 policy {policy!r}，实际 {timing['exhaustion_policy']!r}",
        )
    derivation = require_mapping(data["derivation"], "scientific_condition.derivation")
    for key in ("dt_s", "replan_interval_s", "horizon_s", "first_response_delay_s"):
        require_number(derivation.get(key), f"scientific_condition.derivation.{key}")
    for key in ("replan_interval_steps", "total_horizon_steps"):
        require_int(derivation.get(key), f"scientific_condition.derivation.{key}")
    protocol = require_mapping(data["protocol"], "scientific_condition.protocol")
    require_str(protocol.get("source_path"), "scientific_condition.protocol.source_path")
    require_str(protocol.get("key"), "scientific_condition.protocol.key")
    require_sha256(protocol.get("sha256"), "scientific_condition.protocol.sha256")
    expected_backend = require_mapping(data["expected_backend"], "scientific_condition.expected_backend")
    if not deep_equal(expected_backend, EXPECTED_BACKEND):
        _reject(
            "scientific_condition.expected_backend",
            f"必须是冻结值 {EXPECTED_BACKEND!r}，实际 {expected_backend!r}",
        )
    science = require_mapping(data["science_code"], "scientific_condition.science_code")
    if science.get("schema") != "r1d_science_code_v2":
        _reject("scientific_condition.science_code.schema", "必须是 r1d_science_code_v2")
    require_str(science.get("repo_commit"), "scientific_condition.science_code.repo_commit")
    require_str(science.get("repo_tree"), "scientific_condition.science_code.repo_tree")
    require_sha256(science.get("closure_sha256"), "scientific_condition.science_code.closure_sha256")
    if not isinstance(science.get("dirty"), bool):
        _reject("scientific_condition.science_code.dirty", "必须是布尔值")
    tool = require_mapping(data["tool_code"], "scientific_condition.tool_code")
    if tool.get("schema") != "r1d_tool_code_v2":
        _reject("scientific_condition.tool_code.schema", "必须是 r1d_tool_code_v2")
    if tool.get("tool_version") != TOOL_VERSION:
        _reject("scientific_condition.tool_code.tool_version", f"必须是 {TOOL_VERSION}")
    require_sha256(tool.get("closure_sha256"), "scientific_condition.tool_code.closure_sha256")
    files = tool.get("files")
    if not isinstance(files, list) or not files:
        _reject("scientific_condition.tool_code.files", "必须是非空数组")
    for index, entry in enumerate(files):
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            _reject(f"scientific_condition.tool_code.files[{index}]", "必须是 [path, sha256, size]")
        require_str(entry[0], f"scientific_condition.tool_code.files[{index}].path")
        require_sha256(entry[1], f"scientific_condition.tool_code.files[{index}].sha256")
        require_int(entry[2], f"scientific_condition.tool_code.files[{index}].size")
    _guard_identity_strings(data, "scientific_condition")


def validate_case_document(case: Mapping[str, Any]) -> Mapping[str, Any]:
    """严格校验 case 文档：冗余字段必须与科学条件完全一致。"""
    document = require_mapping(case, "case")
    schema = document.get("schema")
    if schema != CASE_SCHEMA:
        _reject("case.schema", f"必须是 {CASE_SCHEMA}，实际 {schema!r}")
    condition = require_mapping(document.get("scientific_condition"), "case.scientific_condition")
    validate_condition(condition)
    identity = condition_identity(condition)
    stored_identity = require_sha256(document.get("identity_sha256"), "case.identity_sha256")
    if stored_identity != identity:
        _reject("case.identity_sha256", f"与 scientific_condition 身份不一致：{stored_identity!r} != {identity!r}")
    case_id = require_str(document.get("case_id"), "case.case_id")
    if case_id != f"{condition['mode']}-{condition['delay_profile']}-{condition['policy']}":
        _reject(
            "case.case_id",
            "必须由 mode-delay_profile-policy 派生："
            f"expected={condition['mode']}-{condition['delay_profile']}-{condition['policy']!r} "
            f"actual={case_id!r}",
        )
    if document.get("case_key") != case_key(condition):
        _reject("case.case_key", "必须由科学身份派生（含 phase/replicate_id/工具版本）")
    if document.get("pair_key") != pair_key(condition):
        _reject("case.pair_key", "必须由去掉策略的 pair 科学条件派生")
    expected_pairs = {
        "mode": condition["mode"],
        "delay_profile": condition["delay_profile"],
        "exhaustion_policy": condition["policy"],
        "seed": condition["seed"],
        "scenario_path": condition["scenario"]["path"],
        "scenario_sha256": condition["scenario"]["sha256"],
        "config_inputs": condition["config_inputs"],
        "input_files": condition["inputs"],
        "config_summary": condition["config_summary"],
        "protocol": condition["protocol"],
        "timing": condition["timing"],
        "derivation": condition["derivation"],
        "expected_backend": condition["expected_backend"],
        "science_code": condition["science_code"],
        "tool_code": condition["tool_code"],
    }
    for key, expected in expected_pairs.items():
        if not deep_equal(document.get(key), expected):
            _reject(f"case.{key}", "与 scientific_condition 对应字段不一致（执行参数不得独立漂移）")
    return condition


def validate_legacy_case(case: Mapping[str, Any]) -> Mapping[str, Any]:
    """只读校验第 1 轮 v1 case 文档（身份闭包不可证明，仅供历史数据提取）。

    Raises:
        ContractError: 结构缺失或身份哈希不一致（历史工件被篡改时）。
    """
    document = require_mapping(case, "case")
    if document.get("schema") != LEGACY_CASE_SCHEMA:
        _reject("case.schema", f"legacy 校验要求 {LEGACY_CASE_SCHEMA}，实际 {document.get('schema')!r}")
    condition = require_mapping(document.get("scientific_condition"), "case.scientific_condition")
    if condition.get("case_id") != document.get("case_id"):
        _reject("case.case_id", "与 legacy scientific_condition.case_id 不一致")
    recomputed = sha256_text(canonical_json(_json_native(condition, "legacy_condition")))
    if recomputed != document.get("identity_sha256"):
        _reject("case.identity_sha256", "与 legacy scientific_condition 重算不一致（历史工件被篡改）")
    for key in ("mode", "delay_profile", "seed", "timing", "inputs", "protocol"):
        if key not in condition:
            _reject("case.scientific_condition", f"legacy 条件缺少键 {key!r}")
    return condition


# --------------------------------------------------------------------------- #
# 运行期身份核对
# --------------------------------------------------------------------------- #


def verify_execution_identity(
    condition: Mapping[str, Any],
    *,
    project_root: Path | str,
) -> dict[str, Any]:
    """执行前核对工具/科学代码闭包、四类输入文件与场景文件字节。

    该函数是 worker 的“脏科学代码拒绝运行”门禁：条件记录的闭包必须与当前
    工作树一致，且当前工作树的科学代码必须干净（``dirty=False``）。

    Returns:
        核对证据字典（不含时间戳，供 completion.metadata 记录）。

    Raises:
        ContractError: 闭包/输入摘要不一致，或科学代码存在未提交改动。
    """
    root = Path(project_root).resolve()
    validate_condition(condition)
    tool_now = tool_code_payload(root)
    if not deep_equal(tool_now, condition["tool_code"]):
        _reject(
            "tool_code",
            "当前工具文件字节与科学条件记录不一致（工具已变化，必须升级 TOOL_VERSION 并重新展开）",
        )
    science_now = science_code_payload(root)
    if science_now["dirty"]:
        _reject(
            "science_code",
            f"科学代码存在未提交改动，拒绝运行：{science_now['dirty_paths']}",
        )
    recorded = condition["science_code"]
    if recorded.get("dirty") is True:
        _reject("science_code", "科学条件本身记录于脏工作树（dirty=true），拒绝运行")
    if science_now["closure_sha256"] != recorded["closure_sha256"]:
        _reject(
            "science_code",
            "科学代码闭包与条件记录不一致："
            f"expected={recorded['closure_sha256']!r} actual={science_now['closure_sha256']!r}",
        )
    scenario = condition["scenario"]
    scenario_abs = repo_path(scenario["path"], root)
    if not scenario_abs.is_file():
        _reject("scenario", f"场景文件不存在：{scenario['path']}")
    if hashlib.sha256(scenario_abs.read_bytes()).hexdigest() != scenario["sha256"]:
        _reject("scenario", f"场景文件字节与条件记录不一致：{scenario['path']}")
    input_evidence: dict[str, str] = {}
    for role in INPUT_ROLES:
        entry = condition["inputs"][role]
        path = repo_path(entry["path"], root)
        if not path.is_file():
            _reject(f"inputs.{role}", f"输入文件不存在：{entry['path']}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            _reject(
                f"inputs.{role}",
                f"输入文件字节与条件记录不一致：expected={entry['sha256']!r} actual={digest!r}",
            )
        input_evidence[role] = digest
    return {
        "schema": IDENTITY_EVIDENCE_SCHEMA,
        "tool_closure_sha256": tool_now["closure_sha256"],
        "science_closure_sha256": science_now["closure_sha256"],
        "science_repo_commit": science_now["repo_commit"],
        "science_repo_tree": science_now["repo_tree"],
        "science_dirty": science_now["dirty"],
        "scenario_sha256": scenario["sha256"],
        "input_sha256": input_evidence,
    }


def verify_resolved_config(
    condition: Mapping[str, Any],
    config_mapping: Mapping[str, Any],
    *,
    project_root: Path | str,
) -> dict[str, Any]:
    """核对 worker 实际解析出的完整 resolved 配置与条件记录逐字节一致。"""
    payload = resolved_config_payload(config_mapping, project_root)
    if not deep_equal(payload, condition["resolved_config"]):
        differing = sorted(
            key
            for key in set(payload) | set(condition["resolved_config"])
            if not deep_equal(payload.get(key), condition["resolved_config"].get(key))
        )
        _reject(
            "resolved_config",
            f"实际解析的完整配置与科学条件记录不一致（首个差异键：{differing[:5]}）",
        )
    if payload.get("actuator_mode") != condition["mode"]:
        _reject("resolved_config.actuator_mode", f"必须等于 mode {condition['mode']!r}")
    resolved_seed = payload.get("seed")
    if isinstance(resolved_seed, bool) or not isinstance(resolved_seed, int):
        _reject("resolved_config.seed", f"必须是整数，实际 {resolved_seed!r}")
    if int(resolved_seed) != int(condition["seed"]):
        _reject("resolved_config.seed", "必须等于科学条件的 seed")
    summary = config_summary_from_resolved(payload, condition["mode"])
    if not deep_equal(summary, condition["config_summary"]):
        _reject("config_summary", "实际配置派生摘要与条件记录不一致")
    ball_physics = payload.get("ball_physics")
    if not isinstance(ball_physics, Mapping) or not ball_physics:
        _reject("resolved_config.ball_physics", "实际解析结果缺少完整球物理配置")
    return payload


def verify_condition_closures(
    condition: Mapping[str, Any], *, project_root: Path | str
) -> dict[str, Any]:
    """提取器用只读核对：条件记录的工具/科学闭包与当前仓库内容是否一致。

    与 :func:`verify_execution_identity` 的区别：提取历史工件时当前工作树可能
    有文档等非科学改动，因此这里只比较闭包哈希（以及工具文件清单），不要求
    工作树干净；若条件本身记录 dirty=true 则标记为不可证明。

    Returns:
        ``{"tool_match": bool, "science_match": bool, "science_code_dirty": bool,
        "tool_closure_sha256": str, "science_closure_sha256": str}``。
    """
    root = Path(project_root).resolve()
    validate_condition(condition)
    tool_now = tool_code_payload(root)
    science_now = science_code_payload(root)
    recorded_science = condition["science_code"]
    return {
        "tool_match": deep_equal(tool_now, condition["tool_code"]),
        "science_match": (
            science_now["closure_sha256"] == recorded_science["closure_sha256"]
        ),
        "science_code_dirty": bool(recorded_science.get("dirty")),
        "tool_closure_sha256": tool_now["closure_sha256"],
        "science_closure_sha256": science_now["closure_sha256"],
    }


def execution_config_inputs(
    condition: Mapping[str, Any], *, project_root: Path | str
) -> dict[str, Any]:
    """从科学条件派生 worker 解析配置所需的输入（绝对路径 + 9 键命名空间参数）。"""
    root = Path(project_root).resolve()
    validate_condition(condition)
    inputs = condition["config_inputs"]
    return {
        "robot_config": str(repo_path(inputs["robot_config"], root)),
        "runtime_config": str(repo_path(inputs["runtime_config"], root)),
        "racket_config": str(repo_path(inputs["racket_config"], root)),
        "mode_overrides": dict(inputs["mode_overrides"]),
        "position_mode": bool(inputs["position_mode"]),
        "serve_box": True,
        "ball_speed": float(inputs["ball_speed"]),
        "seed": int(condition["seed"]),
    }


# --------------------------------------------------------------------------- #
# 工件条目 / legacy 识别
# --------------------------------------------------------------------------- #


def artifact_entry(
    path: Path | str, *, project_root: Path | str, role: str
) -> dict[str, Any]:
    """构建 completion.artifacts 条目（相对路径 + 摘要 + 大小）。"""
    root = Path(project_root).resolve()
    absolute = Path(path).resolve()
    relative = absolute.relative_to(root).as_posix()
    if not absolute.is_file():
        _reject("artifact", f"工件文件不存在：{relative}")
    data = absolute.read_bytes()
    return {
        "role": require_str(role, "artifact.role"),
        "path": relative,
        "sha256": sha256_bytes(data),
        "size_bytes": len(data),
    }


def is_legacy_expansion(expansion: Mapping[str, Any]) -> bool:
    """判断 expansion 是否为 R1 返修前的 v1 工件（只读 legacy 提取）。"""
    data = require_mapping(expansion, "expansion")
    return (
        data.get("schema") == LEGACY_EXPANSION_SCHEMA
        or data.get("tool_version") == LEGACY_TOOL_VERSION
    )


# --------------------------------------------------------------------------- #
# 运行期 payload 事实核验（R3-04：复用已冻结的摘要/物理规则，不重跑模型）
# --------------------------------------------------------------------------- #

#: ``v12_episode_v2`` payload 的 schema 名。
PAYLOAD_SCHEMA_V12 = "v12_episode_v2"

#: 有效物理身份版本（与 ``src/sim/episode/physics.py`` 一致）。
PHYSICS_IDENTITY_VERSION = "r1d_effective_physics_v1"

#: 物理身份 ``inputs`` 必需键：执行/规划两模型分区摘要 + 球物理 + 覆盖条件。
PHYSICS_INPUT_KEYS = (
    "execution",
    "planning",
    "ball_physics",
    "override",
    "applied_restitution",
)

#: 执行/规划两模型都必须包含的物理分区。
PHYSICS_SHARED_SECTIONS = ("joints", "actuators", "opt", "racket")

#: payload ``input_sha256`` 中必须与快照 manifest 逐角色一致的输入角色。
SNAPSHOT_INPUT_ROLES = ("robot_profile", "runtime", "task", "racket", "model")

#: 球物理解析值中与 ``resolved_config.scene_config`` 直接对应的键。
BALL_PHYSICS_BOUND_KEYS = (
    "ball_mass",
    "ball_radius",
    "bounce_friction",
    "bounce_restitution",
)

#: 球初态水平速度与 serve 配置 ``ball_speed`` 的允许相对误差。
BALL_SPEED_REL_TOL = 1e-9


def _finite_scalar(value: Any) -> bool:
    """判断值是否为有限数值（排除 bool，避免 True/1 混淆）。"""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _finite_vector3(value: Any) -> bool:
    """判断值是否为长度 3 的有限数值数组。"""
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(_finite_scalar(item) for item in value)
    )


def _digest_text(value: Any) -> bool:
    """判断值是否为 64 位小写十六进制摘要。"""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _fact(status: str, detail: str) -> dict[str, str]:
    """构造单条事实核验结果（``match``/``mismatch``/``missing``）。"""
    if status not in ("match", "mismatch", "missing"):
        raise ValueError(f"非法事实状态：{status!r}")
    return {"status": status, "detail": detail}


def compute_assets_digest(entries: Any) -> str | None:
    """按仓库既有规则重算依赖资产聚合摘要。

    规则与 ``src/sim/artifacts/encoding.py::_assets_digest`` 一致：只保留
    ``relative_path``/``sha256`` 两键、按 ``relative_path`` 排序后用规范 JSON
    求 SHA-256。本函数是该冻结规则在工具合同层的复用入口，不引入第二套算法。

    Args:
        entries: ``payload.assets.files`` 条目列表。

    Returns:
        聚合摘要；条目结构不合法时返回 ``None``。
    """
    if not isinstance(entries, (list, tuple)) or not entries:
        return None
    canonical: list[dict[str, str]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            return None
        relative = entry.get("relative_path")
        digest = entry.get("sha256")
        if not isinstance(relative, str) or not relative or not _digest_text(digest):
            return None
        canonical.append({"relative_path": relative, "sha256": str(digest)})
    canonical.sort(key=lambda item: item["relative_path"])
    return sha256_text(canonical_json(canonical))


def _scene_snapshot_digest_fact(
    payload: Mapping[str, Any], input_sha256: Mapping[str, Any]
) -> dict[str, str]:
    """核验 ``scene_snapshot`` 自摘要与 ``input_sha256.scene_snapshot`` 一致。"""
    scene = payload.get("scene_snapshot")
    stored = input_sha256.get("scene_snapshot")
    if not isinstance(scene, Mapping) or not _digest_text(stored):
        return _fact("missing", "缺少 scene_snapshot 或 input_sha256.scene_snapshot")
    recomputed = sha256_text(canonical_json(scene))
    if recomputed != stored:
        return _fact(
            "mismatch",
            f"scene_snapshot 重算 {recomputed} != 记录 {stored}",
        )
    return _fact("match", f"scene_snapshot 重算摘要一致（{stored}）")


def _assets_digest_fact(
    payload: Mapping[str, Any], input_sha256: Mapping[str, Any]
) -> dict[str, str]:
    """核验资产条目可复算、``assets.digest`` 与 ``input_sha256.assets`` 一致。"""
    assets = payload.get("assets")
    if not isinstance(assets, Mapping):
        return _fact("missing", "缺少 payload.assets")
    files = assets.get("files")
    recomputed = compute_assets_digest(files)
    stored = assets.get("digest")
    expected = input_sha256.get("assets")
    if recomputed is None or not _digest_text(stored) or not _digest_text(expected):
        return _fact("missing", "assets.files/digest 或 input_sha256.assets 不完整")
    if stored != expected:
        return _fact(
            "mismatch",
            f"assets.digest {stored} != input_sha256.assets {expected}",
        )
    if recomputed != stored:
        return _fact(
            "mismatch",
            f"assets.files 重算 {recomputed} != assets.digest {stored}",
        )
    count = assets.get("count")
    if count is not None and (not isinstance(count, int) or count != len(files)):
        return _fact(
            "mismatch",
            f"assets.count {count!r} != len(assets.files) {len(files)}",
        )
    status = assets.get("status")
    if status is not None and status != "ok":
        return _fact("mismatch", f"assets.status={status!r}（必须为 'ok'）")
    return _fact("match", f"资产条目可复算且摘要一致（{len(files)} 个文件）")


def _physics_structure_fact(
    payload: Mapping[str, Any], input_sha256: Mapping[str, Any]
) -> dict[str, str]:
    """核验有效物理身份的结构、版本与摘要绑定（不重算顶层 hash）。"""
    identity = payload.get("physics_identity")
    if not isinstance(identity, Mapping):
        return _fact("missing", "缺少 payload.physics_identity")
    version = identity.get("version")
    if version != PHYSICS_IDENTITY_VERSION:
        return _fact(
            "mismatch",
            f"physics_identity.version={version!r} != {PHYSICS_IDENTITY_VERSION!r}",
        )
    if identity.get("available") is not True:
        return _fact("mismatch", "physics_identity.available 非 true")
    digest = identity.get("hash")
    if not _digest_text(digest):
        return _fact("missing", "physics_identity.hash 非法或缺失")
    expected = input_sha256.get("effective_physics")
    if not _digest_text(expected):
        return _fact("missing", "input_sha256.effective_physics 缺失")
    if digest != expected:
        return _fact(
            "mismatch",
            f"physics_identity.hash {digest} != effective_physics {expected}",
        )
    inputs = identity.get("inputs")
    if not isinstance(inputs, Mapping):
        return _fact("missing", "缺少 physics_identity.inputs")
    missing_keys = [key for key in PHYSICS_INPUT_KEYS if key not in inputs]
    if missing_keys:
        return _fact("missing", f"physics_identity.inputs 缺键：{missing_keys}")
    for section in ("execution", "planning"):
        block = inputs.get(section)
        if not isinstance(block, Mapping):
            return _fact("missing", f"physics_identity.inputs.{section} 非映射")
        for shared in PHYSICS_SHARED_SECTIONS:
            if not _digest_text(block.get(shared)):
                return _fact(
                    "missing",
                    f"physics_identity.inputs.{section}.{shared} 非法或缺失",
                )
        if section == "execution" and not _digest_text(block.get("ball")):
            return _fact("missing", "physics_identity.inputs.execution.ball 缺失")
    execution = inputs["execution"]
    planning = inputs["planning"]
    differing = [
        shared
        for shared in PHYSICS_SHARED_SECTIONS
        if execution.get(shared) != planning.get(shared)
    ]
    if differing:
        return _fact(
            "mismatch",
            f"执行/规划共享物理分区摘要不一致：{differing}",
        )
    ball_physics = inputs.get("ball_physics")
    if not isinstance(ball_physics, Mapping) or not ball_physics:
        return _fact("missing", "physics_identity.inputs.ball_physics 非映射或为空")
    if not isinstance(identity.get("parity"), Mapping) or not identity.get("parity"):
        return _fact("mismatch", "physics_identity.parity 缺失或为空")
    return _fact("match", "物理身份结构完整、摘要互相绑定且执行/规划共享分区一致")


def _resolved_scene_config(
    condition: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """从科学条件中取出 ``resolved_config``（v1 legacy 条件为 None）。"""
    if not isinstance(condition, Mapping):
        return None
    resolved = condition.get("resolved_config")
    if not isinstance(resolved, Mapping):
        return None
    return resolved


def _physics_ball_physics_fact(
    payload: Mapping[str, Any], condition: Mapping[str, Any] | None
) -> dict[str, str]:
    """核验球物理解析值与条件 ``scene_config`` 的冻结取值一致。"""
    identity = payload.get("physics_identity")
    resolved = _resolved_scene_config(condition)
    if not isinstance(identity, Mapping) or resolved is None:
        return _fact("missing", "缺少 physics_identity 或条件 resolved_config")
    inputs = identity.get("inputs")
    ball_physics = inputs.get("ball_physics") if isinstance(inputs, Mapping) else None
    scene = resolved.get("scene_config")
    if not isinstance(ball_physics, Mapping) or not isinstance(scene, Mapping):
        return _fact("missing", "缺少 inputs.ball_physics 或 scene_config")
    for key in BALL_PHYSICS_BOUND_KEYS:
        observed = ball_physics.get(key)
        expected_value = scene.get(key)
        if not _finite_scalar(observed) or not _finite_scalar(expected_value):
            return _fact("missing", f"球物理键 {key} 缺失或非数值")
        tolerance = 1e-12 * max(1.0, abs(float(expected_value)))
        if abs(float(observed) - float(expected_value)) > tolerance:
            return _fact(
                "mismatch",
                f"球物理 {key}={observed!r} != scene_config {expected_value!r}",
            )
    return _fact("match", "球物理解析值与条件 scene_config 一致")


def _scene_snapshot_condition_fact(
    payload: Mapping[str, Any], condition: Mapping[str, Any] | None
) -> dict[str, str]:
    """核验 scene_snapshot 与条件 resolved_config 的固定场景事实一致。"""
    scene = payload.get("scene_snapshot")
    resolved = _resolved_scene_config(condition)
    if not isinstance(scene, Mapping) or resolved is None:
        return _fact("missing", "缺少 scene_snapshot 或条件 resolved_config")
    source = scene.get("source")
    if not isinstance(source, str) or not source:
        return _fact("missing", "scene_snapshot.source 缺失")
    comparisons = (
        ("dt", scene.get("dt"), resolved.get("dt")),
        ("seed", scene.get("seed"), resolved.get("seed")),
        (
            "target_center",
            scene.get("target_center"),
            resolved.get("target_center"),
        ),
        (
            "workspace_radius",
            scene.get("workspace_radius"),
            resolved.get("workspace_radius"),
        ),
    )
    for name, observed, expected_value in comparisons:
        if observed is None or expected_value is None:
            return _fact("missing", f"scene_snapshot.{name} 或条件字段缺失")
        if not deep_equal(observed, expected_value):
            return _fact(
                "mismatch",
                f"scene_snapshot.{name}={observed!r} != 条件 {expected_value!r}",
            )
    proximity = scene.get("proximity")
    scene_config = resolved.get("scene_config")
    if isinstance(proximity, Mapping) and isinstance(scene_config, Mapping):
        radius = proximity.get("ball_radius")
        expected_radius = scene_config.get("ball_radius")
        if (
            _finite_scalar(radius)
            and _finite_scalar(expected_radius)
            and abs(float(radius) - float(expected_radius)) > 1e-12
        ):
            return _fact(
                "mismatch",
                f"scene_snapshot.proximity.ball_radius={radius!r} != "
                f"scene_config.ball_radius={expected_radius!r}",
            )
    return _fact("match", "scene_snapshot 与条件固定场景事实一致")


def _ball_initial_fact(
    payload: Mapping[str, Any], condition: Mapping[str, Any] | None
) -> dict[str, str]:
    """核验球初值与 scene_snapshot/条件 serve 配置的一致性。

    可复算的部分只有两条：``payload.ball_initial`` 必须与
    ``scene_snapshot.ball_initial`` 逐值相等；serve-box 生成式保证水平速度
    模长等于 ``serve_config.ball_speed``（RNG 抽样细节无法在不重跑模型的前提下
    复算，因此该部分明确记为 ``missing`` 而不是伪造相等）。
    """
    ball_initial = payload.get("ball_initial")
    scene = payload.get("scene_snapshot")
    if not isinstance(ball_initial, Mapping) or not isinstance(scene, Mapping):
        return _fact("missing", "缺少 payload.ball_initial 或 scene_snapshot")
    position = ball_initial.get("position")
    velocity = ball_initial.get("velocity")
    if not _finite_vector3(position) or not _finite_vector3(velocity):
        return _fact("mismatch", "payload.ball_initial 含非有限值或维度不是 3")
    snapshot_ball = scene.get("ball_initial")
    if not isinstance(snapshot_ball, Mapping):
        return _fact("missing", "scene_snapshot.ball_initial 缺失")
    if not deep_equal(snapshot_ball.get("position"), position) or not deep_equal(
        snapshot_ball.get("velocity"), velocity
    ):
        return _fact(
            "mismatch",
            "payload.ball_initial 与 scene_snapshot.ball_initial 不一致",
        )
    resolved = _resolved_scene_config(condition)
    serve = resolved.get("serve_config") if resolved is not None else None
    if not isinstance(serve, Mapping):
        return _fact("missing", "条件缺少 serve_config，无法核验发球生成口径")
    ball_speed = serve.get("ball_speed")
    mode = serve.get("mode")
    if not _finite_scalar(ball_speed) or float(ball_speed) <= 0.0:
        return _fact("missing", "serve_config.ball_speed 缺失或非正数")
    if mode != "serve_box":
        return _fact("missing", f"serve_config.mode={mode!r} 非 serve_box")
    horizontal = math.hypot(float(velocity[0]), float(velocity[1]))
    tolerance = BALL_SPEED_REL_TOL * float(ball_speed)
    if abs(horizontal - float(ball_speed)) > tolerance:
        return _fact(
            "mismatch",
            f"球初态水平速度 {horizontal!r} != serve_config.ball_speed {ball_speed!r}",
        )
    return _fact("match", f"球初态与快照一致且水平速度=serve ball_speed（{ball_speed}）")


def _snapshot_manifest_fact(
    payload: Mapping[str, Any], snapshot_manifest: Mapping[str, Any] | None
) -> dict[str, str]:
    """核验快照 manifest 与 payload 所称输入/资产事实逐角色一致。"""
    if not isinstance(snapshot_manifest, Mapping):
        return _fact("missing", "缺少快照 manifest")
    snapshot_files = snapshot_manifest.get("files")
    input_sha256 = payload.get("input_sha256")
    assets = payload.get("assets")
    if not isinstance(snapshot_files, (list, tuple)) or not isinstance(
        input_sha256, Mapping
    ):
        return _fact("missing", "快照 files 或 payload.input_sha256 不完整")
    by_role: dict[str, Mapping[str, Any]] = {}
    for entry in snapshot_files:
        if not isinstance(entry, Mapping):
            return _fact("missing", "快照 files 条目结构非法")
        role = entry.get("role")
        if isinstance(role, str):
            if role in by_role:
                return _fact("mismatch", f"快照 files 角色重复：{role!r}")
            by_role[role] = entry
    missing_roles = [role for role in SNAPSHOT_INPUT_ROLES if role not in by_role]
    if missing_roles:
        return _fact("missing", f"快照 files 缺少角色：{missing_roles}")
    for role in SNAPSHOT_INPUT_ROLES:
        stored = by_role[role].get("sha256")
        recorded = input_sha256.get(role)
        if not _digest_text(stored) or not _digest_text(recorded):
            return _fact("missing", f"角色 {role} 摘要缺失或非法")
        if stored != recorded:
            return _fact(
                "mismatch",
                f"角色 {role} 快照摘要 {stored} != payload {recorded}",
            )
    manifest_assets = snapshot_manifest.get("assets")
    if isinstance(manifest_assets, Mapping) and isinstance(assets, Mapping):
        expected_digest = assets.get("digest")
        if manifest_assets.get("digest") != expected_digest:
            return _fact(
                "mismatch",
                "快照 assets.digest 与 payload.assets.digest 不一致",
            )
        manifest_count = manifest_assets.get("count")
        payload_count = assets.get("count")
        if (
            manifest_count is not None
            and payload_count is not None
            and manifest_count != payload_count
        ):
            return _fact(
                "mismatch",
                f"快照 assets.count {manifest_count!r} != payload "
                f"{payload_count!r}",
            )
    return _fact("match", "快照 manifest 与 payload 输入/资产事实逐角色一致")


def payload_fact_evidence(
    payload: Mapping[str, Any],
    *,
    condition: Mapping[str, Any] | None = None,
    snapshot_manifest: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, str]]:
    """核验 payload 中可从既有证据重算/绑定的事实（R3-04）。

    只复用既有冻结规则：``scene_snapshot``/``assets`` 用仓库相同的规范 JSON
    摘要规则重算；球物理与 ``scene_snapshot`` 固定事实绑定条件
    ``resolved_config``；快照 manifest 与 payload 输入/资产事实逐角色比对。
    物理身份顶层 hash 由执行/规划模型数组生成，payload 只保存分区摘要，
    **不重跑模型、不伪造重算**——签名条件 + 分区结构 + 球物理/场景绑定可证，
    无法从既有证据复算的部分由调用方按 unknown 处理。

    Args:
        payload: ``v12_episode_v2`` payload 映射。
        condition: 科学条件（v1 legacy 可为 None 或缺少 resolved_config）。
        snapshot_manifest: 可选快照 manifest。

    Returns:
        事实名到 ``{"status": match|mismatch|missing, "detail": str}`` 的映射。
    """
    data = payload if isinstance(payload, Mapping) else {}
    input_sha256 = data.get("input_sha256")
    input_mapping = input_sha256 if isinstance(input_sha256, Mapping) else {}
    return {
        "scene_snapshot_digest": _scene_snapshot_digest_fact(data, input_mapping),
        "assets_digest": _assets_digest_fact(data, input_mapping),
        "physics_structure": _physics_structure_fact(data, input_mapping),
        "ball_physics_scene_config": _physics_ball_physics_fact(data, condition),
        "scene_snapshot_condition": _scene_snapshot_condition_fact(data, condition),
        "ball_initial": _ball_initial_fact(data, condition),
        "snapshot_manifest": _snapshot_manifest_fact(data, snapshot_manifest),
    }


# --------------------------------------------------------------------------- #
# 运行期证据共享常量（Z1：协调器与提取器使用同一份证据规则来源）
# --------------------------------------------------------------------------- #

#: payload（v12 回合产物）的 schema 名。
PAYLOAD_SCHEMA = PAYLOAD_SCHEMA_V12

#: payload ``timing_report.schema`` 的冻结取值（真实 producer 输出）。
TIMING_REPORT_SCHEMA = "r1d_timing_v1"

#: process.json 的 schema 与唯一允许的父进程终态。
PROCESS_SCHEMA = "r1d_tuning_process_v1"
PROCESS_FINISHED_STATE = "finished"

#: completion.artifacts 允许的角色与其唯一规范相对路径（R2-02 角色/路径绑定）。
ARTIFACT_ROLES: Mapping[str, str] = {
    "payload": "v12_episode/v12_episode.json",
    "trajectory": "v12_episode/v12_episode.npz",
    "snapshot": "v12_episode/snapshot/manifest.json",
}

#: ``completed`` 终态必须齐备的产物角色集合（timeout/error 允许部分）。
COMPLETED_ARTIFACT_ROLES: frozenset[str] = frozenset(ARTIFACT_ROLES)

#: payload ``input_sha256`` 必需角色（八类）。
PAYLOAD_INPUT_ROLES: frozenset[str] = frozenset(
    {
        "robot_profile",
        "runtime",
        "task",
        "racket",
        "model",
        "assets",
        "scene_snapshot",
        "effective_physics",
    }
)

#: completion 与 payload 输入摘要必须互证的执行输入角色（四类）。
EXECUTION_INPUT_ROLES: tuple[str, ...] = tuple(INPUT_ROLES)

#: payload ``timing_report.spec`` 与科学条件 ``timing`` 必须逐字段一致的键。
TIMING_SPEC_KEYS: tuple[str, ...] = (
    "prepare_wait_s",
    "first_response_delay_s",
    "replan_delay_cycle_s",
    "exhaustion_policy",
)

#: completion 与 payload 后端配置的共享键（四键必须能互证）。
BACKEND_SHARED_KEYS: tuple[str, ...] = (
    "requested",
    "effective",
    "solver_backend",
    "finite_difference",
)

#: completion.json 允许的 status 取值。
COMPLETION_STATUSES: frozenset[str] = frozenset(
    {"completed", "timeout", "error", "interrupted"}
)

#: 明确失败类状态（计入分母；overall_attempt_success 记 0）。
FAILED_ATTEMPT_STATUSES: frozenset[str] = frozenset(
    {"timeout", "error", "interrupted"}
)

#: 证据缺失类状态（overall_attempt_success 记空，不当作失败）。
MISSING_ATTEMPT_STATUSES: frozenset[str] = frozenset(
    {"unconfirmed", "missing_completion"}
)

#: run.json 中“跳过已核验终态”的追加状态：不带执行时钟/资源事实。
RUN_SKIPPED_STATUS = "skipped_resumed"

#: 同一 (case_id, attempt_id) 存在多条执行记录时必须相互一致的核对字段。
RUN_ATTEMPT_EVIDENCE_KEYS: tuple[str, ...] = (
    "status",
    "completion_sha256",
    "worker_exit_code",
    "resource_complete",
)

#: pair 实际执行事实比较的 payload 事实键（固定顺序便于缺失名可读）。
PAIR_ACTUAL_FACT_KEYS: tuple[str, ...] = (
    "physics_identity_hash",
    "assets_digest",
    "model_sha256",
    "scene_snapshot_sha256",
    "ball_initial_position_sha256",
    "ball_initial_velocity_sha256",
)

#: JT 效应可观测门禁允许的主分析终态。
PAIR_EFFECT_STATUSES: frozenset[str] = frozenset({"completed", "timeout", "error"})

#: 合同事实核验的七项物理/资产/初始球事实名（顺序与合同输出一致）。
PAYLOAD_FACT_NAMES: tuple[str, ...] = (
    "scene_snapshot_digest",
    "assets_digest",
    "physics_structure",
    "ball_physics_scene_config",
    "scene_snapshot_condition",
    "ball_initial",
    "snapshot_manifest",
)

#: pair 两侧主分析 attempt 都必须逐侧 match 的合同事实。
PAIR_REQUIRED_PAYLOAD_FACTS: tuple[str, ...] = (
    "physics_structure",
    "assets_digest",
    "scene_snapshot_digest",
    "ball_initial",
)
