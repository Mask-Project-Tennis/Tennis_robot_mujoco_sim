"""R1D JT/延迟对照实验协调器（R1 集中审查返修版 v2）。

职责（本模块只做三件事，不执行仿真）：

1. **展开科学条件**：读取冻结 manifest 与场景，每个执行模式只解析一次
   ``resolve_v12_config``，再用共享冻结模块
   :mod:`scripts.exp.r1d_timing_contract` 生成科学身份（tool/science 代码闭包、
   四类输入字节摘要、配置摘要、协议、计时派生），派生 case 文档与 pair 记录。
   协调器自身**不手写** ``case_key``/``pair_key``/``identity``，也不做任何
   runtime monkeypatch；``src/sim/sim_config.py`` 已修复为惰性导入，配置解析
   不再加载 MuJoCo（本模块在展开后显式断言 ``mujoco`` 未进入 ``sys.modules``）。
2. **只读预检 + 幂等写 expansion**：``--plan-only`` 只允许写
   ``expansion.json``；若目标已存在，必须与当前展开逐字节一致，否则报错退出，
   绝不无条件覆盖。
3. **串行调度 worker 并保留恢复证据**：``--run`` 先做只读恢复预检（校验既有
   ``expansion.json``/``run.json`` 的 schema、工具版本、manifest/expansion 摘要、
   仓库来源与全部历史 attempt 身份），通过后才写文件；已有 ``run.json`` 的
   ``started_utc`` 与 ``cases`` 历史原样保留，只追加新记录与 ``resume_count``。
   终态 attempt（``completed``，以及可核验的 ``timeout``/``error``）在恢复时
   跳过并记录 ``skipped_resumed``；未知/损坏/摘要不符的历史一律阻止启动。

关键设计约束（对应审查 ID）：

- R1-01：科学身份 = ``contract.build_condition`` 唯一派生，case 文档由
  ``contract.case_document`` 生成，pair_key 由 ``contract.pair_key`` 派生
  （去掉 policy 与 exhaustion_policy）。
- R1-05：恢复语义与冻结证据见 :func:`_preflight_output`、:func:`run_cases`；
  ``--retry-case`` 只能追加新 attempt（编号 = 历史最大 + 1）并记录
  ``attempt_note{reason, retry_of, utc}``，绝不覆盖旧 attempt 文件。
- R1-06：worker 环境 = 原样 ``os.environ`` 拷贝（不设置任何线程变量覆盖），
  仅当 PYTHONPATH 缺少工作树根时把它插到最前并记录 ``pythonpath``；父进程
  线程变量用 ``contract.collect_thread_env`` 采集，写入 run.json（顶层与每个
  case）。
- R1-07：资源时钟在协调器侧测量（``wrapper_wall_s``/``wrapper_finished_utc``/
  ``resource_complete``/``budget_s``）；单调 ``deadline`` 只存在内存里，不进入
  可复现身份；超过 deadline 的完成记录仍然保留，不丢弃。

命令行（保持冻结）：

    python scripts/exp/run_r1d_timing_comparison.py \\
        [--manifest PATH] [--output-dir PATH] [--phase {pilot,smoke}] \\
        [--plan-only | --run] [--retry-case CASE_ID --retry-reason TEXT]

内部 API（供测试/其他脚本直接调用，参数顺序保持向后兼容）：

- :func:`load_manifest` / :func:`load_protocol`
- :func:`build_cases` / :func:`build_pairs`
- :func:`case_identity_sha256` / :func:`check_case_identity`
- :func:`build_run_record` / :func:`write_expansion` / :func:`run_cases`
- :class:`ComparisonError`

退出码：0 成功；2 输入/身份/清单/协议/恢复冲突；3 运行失败（worker 失败或
工程异常）；1 未捕获异常。
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

# 允许直接以脚本方式运行（``python scripts/exp/run_r1d_timing_comparison.py``）：
# 直接运行时 sys.path[0] 是 ``scripts/exp`` 而非仓库根，这里补充仓库根，使
# ``from scripts.exp`` 与模块入口（``python -m scripts.exp.run_r1d_timing_comparison``）
# 语义一致；以模块方式入口时 ``__package__`` 非空，不插入任何路径。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.exp import r1d_timing_contract as contract
from scripts.exp import r1d_timing_evidence as evidence
from scripts.exp.r1d_tuning_schema import (
    atomic_write_json,
    canonical_json,
    load_json,
    sha256_file,
    sha256_text,
)
from src.sim.artifacts.config_codec import config_to_dict
from src.sim.configuration import resolve_v12_config
from src.sim.episode.evaluation_protocol import (
    EvaluationProtocol,
    parse_protocol_strict,
)

#: 仓库根目录（本文件位于 ``<root>/scripts/exp/`` 下）。
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

#: manifest schema 版本号（R1 返修不改 manifest 原值）。
MANIFEST_SCHEMA = "r1d_timing_comparison_v1"

#: 协调器/产物 schema 版本号统一由共享冻结模块给出（expansion 升 v2）。
TOOL_VERSION = contract.TOOL_VERSION
CASE_SCHEMA = contract.CASE_SCHEMA
RUN_SCHEMA = contract.RUN_SCHEMA
EXPANSION_SCHEMA = contract.EXPANSION_SCHEMA
COMPLETION_SCHEMA = contract.COMPLETION_SCHEMA
ATTEMPT_ERROR_SCHEMA = contract.ATTEMPT_ERROR_SCHEMA

#: 冻结清单与协议路径（仓库相对）。
DEFAULT_MANIFEST_PATH = "configs/experiments/r1d_timing_comparison.yaml"
DEFAULT_OUTPUT_ROOT = "results/r1d_timing_comparison_v1"
PROTOCOL_KEY = contract.PROTOCOL_KEY

#: 预期后端的冻结描述（必须与 worker 实际使用的 Python FD 后端一致）。
EXPECTED_BACKEND: dict[str, Any] = dict(contract.EXPECTED_BACKEND)

#: 冻结的枚举与顺序（case 展开顺序 modes → delay_profiles → policies）。
FROZEN_MODES: tuple[str, ...] = contract.ALLOWED_MODES
FROZEN_DELAY_PROFILES: tuple[str, ...] = contract.ALLOWED_DELAY_PROFILES
FROZEN_POLICIES: tuple[str, ...] = contract.ALLOWED_POLICIES

#: manifest 允许的顶层键（未知键必须报错，避免拼写错误被静默忽略）。
TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "comparison_id",
        "phase",
        "subset",
        "replicate_id",
        "design_source",
        "seed",
        "scenario",
        "protocol",
        "output_root",
        "worker_script",
        "modes",
        "policies",
        "delay_profiles",
        "delay_derivation",
        "case_order",
    }
)

#: ``delay_derivation`` 的冻结字段集合。
DERIVATION_KEYS: frozenset[str] = frozenset(
    {
        "dt_s",
        "replan_interval_steps",
        "total_horizon_steps",
        "replan_interval_s",
        "horizon_s",
        "first_response_delay_s",
        "burst_replan_cycle_s",
        "overrun_replan_cycle_s",
        "rules",
    }
)

#: ``delay_derivation.rules`` 的冻结字段集合。
DERIVATION_RULE_KEYS: frozenset[str] = frozenset(
    {"first_response", "burst_cycle", "overrun_cycle"}
)

#: 恢复时可安全跳过（不启动 worker）的终态集合；``interrupted`` 不在其中。
TERMINAL_SKIPPABLE_STATUSES: frozenset[str] = frozenset({"completed", "timeout", "error"})

#: ``skipped_resumed`` 记录不得携带的执行时钟/资源证据键（R2-01）。
#: 默认写 ``None`` 也算"出现过该键"，会被提取器误读为执行证据，因此必须整键删除。
SKIPPED_RESUME_RESOURCE_KEYS: tuple[str, ...] = (
    "started_utc",
    "finished_utc",
    "wrapper_wall_s",
    "wrapper_finished_utc",
    "resource_complete",
    "worker_exit_code",
    "worker_timed_out",
    "worker_interrupted",
)

#: attempt 目录名格式（``attempt-0000``，至少 4 位数字）。
_ATTEMPT_RE = re.compile(r"attempt-(\d{4,})")

#: 运行记录允许的状态值。
_RUN_STATUSES: frozenset[str] = frozenset(
    {"running", "completed", "failed", "interrupted"}
)

#: main 兜底捕获的"未预期异常"集合；用元组别名表达，语义仍是 Exception。
#: 合同要求：未预期异常返回 1（不吞 KeyboardInterrupt/SystemExit）。
_UNEXPECTED_EXCEPTIONS: tuple[type[BaseException], ...] = (Exception,)

__all__ = [
    "ATTEMPT_ERROR_SCHEMA",
    "CASE_SCHEMA",
    "COMPLETION_SCHEMA",
    "DEFAULT_MANIFEST_PATH",
    "DEFAULT_OUTPUT_ROOT",
    "EXPANSION_SCHEMA",
    "EXPECTED_BACKEND",
    "MANIFEST_SCHEMA",
    "PROJECT_ROOT",
    "RUN_SCHEMA",
    "TERMINAL_SKIPPABLE_STATUSES",
    "TOOL_VERSION",
    "ComparisonError",
    "build_cases",
    "build_pairs",
    "build_run_record",
    "case_identity_sha256",
    "check_case_identity",
    "load_manifest",
    "load_protocol",
    "main",
    "run_cases",
    "write_expansion",
]


class ComparisonError(RuntimeError, ValueError):
    """对照实验可判定的冲突/失败。

    ``exit_code`` 约定 main 的返回码：身份/输入/复用冲突为 2，工程/产物
    校验失败为 3；默认 2。测试只依赖异常类型与关键消息片段。

    同时继承 ``ValueError``：manifest/输入合同中的非法字段按共享合同应抛
    ``ValueError``，而冻结测试按 ``ComparisonError`` 捕获，双继承让两种
    调用方都能正确判定。
    """

    def __init__(self, message: str, *, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    """返回当前 UTC 时间（ISO 8601，秒级，带时区）。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utc_from_epoch(seconds: float) -> str:
    """把 ``time.time()`` 的 epoch 秒转成 UTC ISO 8601 字符串（秒级）。"""
    return datetime.fromtimestamp(float(seconds), tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def _require_mapping(value: Any, *, name: str) -> Mapping[str, Any]:
    """要求 value 是映射，否则抛中文 ``ComparisonError``。"""
    if not isinstance(value, Mapping):
        raise ComparisonError(f"{name} 必须是映射（mapping），实际为 {type(value).__name__}")
    return value


def _require_str(value: Any, *, name: str) -> str:
    """要求 value 是非空字符串。"""
    if not isinstance(value, str) or not value:
        raise ComparisonError(f"{name} 必须是非空字符串，实际为 {value!r}")
    return value


def _require_int(value: Any, *, name: str) -> int:
    """要求 value 是整数（拒绝 bool）。"""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ComparisonError(f"{name} 必须是整数，实际为 {value!r}")
    return value


def _require_bool(value: Any, *, name: str) -> bool:
    """要求 value 是 bool（拒绝 0/1 等整数伪装）。"""
    if not isinstance(value, bool):
        raise ComparisonError(f"{name} 必须是布尔值，实际为 {value!r}")
    return value


def _require_vector3(value: Any, *, name: str) -> list[float]:
    """要求 value 是长度为 3 的有限数值数组。"""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ComparisonError(
            f"{name} 必须是长度为 3 的数值数组，实际为 {value!r}"
        )
    return [
        _require_float(item, name=f"{name}[{index}]")
        for index, item in enumerate(value)
    ]


def _require_float(value: Any, *, name: str) -> float:
    """要求 value 是有限数值（拒绝 bool）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonError(f"{name} 必须是数值，实际为 {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ComparisonError(f"{name} 必须是有限数值，实际为 {value!r}")
    return number


def _require_int_like(value: Any, *, name: str) -> int:
    """要求 value 是数值且其浮点表示恰为整数，返回 int。"""
    number = _require_float(value, name=name)
    if not number.is_integer():
        raise ComparisonError(f"{name} 必须是整数，实际为 {value!r}")
    return int(number)


def _require_str_list(
    value: Any,
    *,
    name: str,
    allowed: frozenset[str] | None = None,
    unique: bool = True,
) -> list[str]:
    """要求 value 是非空、元素均为非空字符串的列表。

    Args:
        value: 待校验值。
        name: 报错时使用的字段名。
        allowed: 可选允许值集合。
        unique: 是否要求元素互不重复（延迟循环规则允许重复元素）。
    """
    if not isinstance(value, list) or not value:
        raise ComparisonError(f"{name} 必须是非空列表，实际为 {value!r}")
    items: list[str] = []
    for index, item in enumerate(value):
        if not isinstance(item, str) or not item:
            raise ComparisonError(f"{name}[{index}] 必须是非空字符串，实际为 {item!r}")
        items.append(item)
    if unique and len(set(items)) != len(items):
        raise ComparisonError(f"{name} 不允许重复：{value!r}")
    if allowed is not None:
        unknown = [item for item in items if item not in allowed]
        if unknown:
            raise ComparisonError(f"{name} 含非法值：{unknown!r}")
    return items


def _require_sha256(value: Any, *, name: str) -> str:
    """要求 value 是 64 位小写十六进制 sha256。"""
    text = _require_str(value, name=name)
    if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
        raise ComparisonError(f"{name} 必须是 64 位小写十六进制 sha256：{text!r}")
    return text


def _as_project_path(path: str | Path, project_root: Path) -> Path:
    """把仓库相对路径解析为项目内绝对路径；绝对路径原样返回。"""
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return Path(project_root) / candidate


def _relative_posix(path: str | Path, project_root: Path) -> str:
    """把路径转成仓库相对的 POSIX 字符串；仓库外路径报错。"""
    root = Path(project_root).resolve()
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            relative = candidate.resolve().relative_to(root)
        except ValueError as exc:
            raise ComparisonError(f"路径不在仓库内，无法写成仓库相对形式：{path}") from exc
        return relative.as_posix()
    if any(part == ".." for part in candidate.parts):
        raise ComparisonError(f"路径不允许包含上跳（..）：{path}")
    return candidate.as_posix()


def _load_yaml(path: Path) -> Any:
    """读取 YAML 文件；读取/解析失败时抛中文 ``ComparisonError``。"""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ComparisonError(f"无法读取 YAML 文件：{path}：{exc}") from exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ComparisonError(f"YAML 解析失败：{path}：{exc}") from exc


def _load_mapping_file(path: Path, *, label: str) -> dict[str, Any]:
    """读取 JSON 文件并要求顶层是对象；失败统一抛 ``ComparisonError``。"""
    try:
        payload = contract.read_json(path, label=label)
    except contract.ContractError as exc:
        raise ComparisonError(f"{label} 不可读：{exc}", exit_code=2) from exc
    return dict(_require_mapping(payload, name=label))


@functools.lru_cache(maxsize=8)
def _repo_commit_cached(project_root: str) -> str | None:
    """读取指定仓库的 ``HEAD`` 提交号（失败返回 None，保持确定性）。"""
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_root,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if completed.returncode != 0:
        return None
    commit = completed.stdout.strip()
    return commit or None


def _repo_commit(project_root: Path = PROJECT_ROOT) -> str | None:
    """读取仓库 ``HEAD`` 提交号（带缓存）。"""
    return _repo_commit_cached(str(Path(project_root).resolve()))


def _deep_json_copy(value: Any) -> Any:
    """通过规范 JSON 往返做 JSON 原生深拷贝。"""
    return json.loads(canonical_json(value))


def _public_manifest(manifest: Mapping[str, Any]) -> dict[str, Any]:
    """去掉内部注入键（``_manifest_*``），得到可做严格校验的 manifest 主体。"""
    return {
        str(key): value
        for key, value in manifest.items()
        if not str(key).startswith("_")
    }


# ---------------------------------------------------------------------------
# manifest 加载与严格校验
# ---------------------------------------------------------------------------


def _validate_manifest_payload(payload: Any) -> dict[str, Any]:
    """严格校验 manifest 顶层与各节字段；非法即抛中文 ``ComparisonError``。"""
    raw = dict(_require_mapping(payload, name="manifest"))
    unknown = set(raw) - TOP_LEVEL_KEYS
    missing = TOP_LEVEL_KEYS - set(raw)
    if unknown:
        raise ComparisonError(f"manifest 含未知顶层键：{sorted(unknown)}")
    if missing:
        raise ComparisonError(f"manifest 缺少顶层键：{sorted(missing)}")

    if _require_str(raw["schema_version"], name="manifest.schema_version") != MANIFEST_SCHEMA:
        raise ComparisonError(
            f"manifest.schema_version 非法：expected={MANIFEST_SCHEMA!r} "
            f"actual={raw['schema_version']!r}"
        )
    for key in (
        "comparison_id",
        "phase",
        "subset",
        "replicate_id",
        "design_source",
        "scenario",
        "output_root",
        "worker_script",
    ):
        _require_str(raw[key], name=f"manifest.{key}")
    _require_int(raw["seed"], name="manifest.seed")

    protocol = _require_mapping(raw["protocol"], name="manifest.protocol")
    protocol_keys = set(protocol)
    if protocol_keys != {"source", "key", "sha256"}:
        raise ComparisonError(
            f"manifest.protocol 键集合非法：expected={{'source','key','sha256'}} "
            f"actual={sorted(protocol_keys)}"
        )
    _require_str(protocol["source"], name="manifest.protocol.source")
    if _require_str(protocol["key"], name="manifest.protocol.key") != PROTOCOL_KEY:
        raise ComparisonError(f"manifest.protocol.key 必须是 {PROTOCOL_KEY!r}")
    _require_sha256(protocol["sha256"], name="manifest.protocol.sha256")

    modes = _require_str_list(raw["modes"], name="manifest.modes", allowed=frozenset(FROZEN_MODES))
    if tuple(modes) != FROZEN_MODES:
        raise ComparisonError(f"manifest.modes 顺序必须冻结为 {list(FROZEN_MODES)!r}，实际 {modes!r}")
    profiles = _require_str_list(
        raw["delay_profiles"],
        name="manifest.delay_profiles",
        allowed=frozenset(FROZEN_DELAY_PROFILES),
    )
    if tuple(profiles) != FROZEN_DELAY_PROFILES:
        raise ComparisonError(
            f"manifest.delay_profiles 顺序必须冻结为 {list(FROZEN_DELAY_PROFILES)!r}，实际 {profiles!r}"
        )
    policies = _require_str_list(
        raw["policies"],
        name="manifest.policies",
        allowed=frozenset(FROZEN_POLICIES),
    )
    if tuple(policies) != FROZEN_POLICIES:
        raise ComparisonError(
            f"manifest.policies 顺序必须冻结为 {list(FROZEN_POLICIES)!r}，实际 {policies!r}"
        )

    derivation = _require_mapping(raw["delay_derivation"], name="manifest.delay_derivation")
    derivation_unknown = set(derivation) - DERIVATION_KEYS
    derivation_missing = DERIVATION_KEYS - set(derivation)
    if derivation_unknown:
        raise ComparisonError(f"manifest.delay_derivation 含未知键：{sorted(derivation_unknown)}")
    if derivation_missing:
        raise ComparisonError(f"manifest.delay_derivation 缺少键：{sorted(derivation_missing)}")
    _require_float(derivation["dt_s"], name="manifest.delay_derivation.dt_s")
    _require_int(
        derivation["replan_interval_steps"],
        name="manifest.delay_derivation.replan_interval_steps",
    )
    _require_int(
        derivation["total_horizon_steps"],
        name="manifest.delay_derivation.total_horizon_steps",
    )
    _require_float(
        derivation["replan_interval_s"],
        name="manifest.delay_derivation.replan_interval_s",
    )
    _require_float(derivation["horizon_s"], name="manifest.delay_derivation.horizon_s")
    _require_float(
        derivation["first_response_delay_s"],
        name="manifest.delay_derivation.first_response_delay_s",
    )
    for key in ("burst_replan_cycle_s", "overrun_replan_cycle_s"):
        cycle = derivation[key]
        if not isinstance(cycle, list) or not cycle:
            raise ComparisonError(f"manifest.delay_derivation.{key} 必须是非空列表：{cycle!r}")
        for index, item in enumerate(cycle):
            _require_float(item, name=f"manifest.delay_derivation.{key}[{index}]")
    rules = _require_mapping(derivation["rules"], name="manifest.delay_derivation.rules")
    rules_unknown = set(rules) - DERIVATION_RULE_KEYS
    rules_missing = DERIVATION_RULE_KEYS - set(rules)
    if rules_unknown:
        raise ComparisonError(f"manifest.delay_derivation.rules 含未知键：{sorted(rules_unknown)}")
    if rules_missing:
        raise ComparisonError(f"manifest.delay_derivation.rules 缺少键：{sorted(rules_missing)}")
    _require_str(rules["first_response"], name="manifest.delay_derivation.rules.first_response")
    _require_str_list(
        rules["burst_cycle"],
        name="manifest.delay_derivation.rules.burst_cycle",
        unique=False,
    )
    _require_str_list(
        rules["overrun_cycle"],
        name="manifest.delay_derivation.rules.overrun_cycle",
        unique=False,
    )

    case_order = _require_str_list(raw["case_order"], name="manifest.case_order")
    expected_order = _frozen_case_order(modes, profiles, policies)
    if case_order != expected_order:
        raise ComparisonError(
            f"manifest.case_order 与 modes→delay_profiles→policies 展开顺序不一致："
            f"expected={expected_order!r} actual={case_order!r}"
        )
    return raw


def _frozen_case_order(
    modes: Sequence[str],
    delay_profiles: Sequence[str],
    policies: Sequence[str],
) -> list[str]:
    """按 modes → delay_profiles → policies 的顺序生成冻结 case_id 列表。"""
    return [
        f"{mode}-{profile}-{policy}"
        for mode in modes
        for profile in delay_profiles
        for policy in policies
    ]


def load_manifest(path: Path) -> dict[str, Any]:
    """加载并严格校验冻结 manifest。

    Args:
        path: manifest YAML 路径。

    Returns:
        校验通过的 manifest 字典（保持 YAML 原始值）。

    Raises:
        ComparisonError: 文件不可读、YAML 非法、未知/缺失/类型错误字段。
    """
    payload = _load_yaml(Path(path))
    return _validate_manifest_payload(payload)


# ---------------------------------------------------------------------------
# 评价协议
# ---------------------------------------------------------------------------


def load_protocol(
    manifest: Mapping[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> EvaluationProtocol:
    """加载并校验 manifest 指向的评价协议。

    协议节由 ``manifest.protocol.source`` / ``key`` 定位，使用
    ``parse_protocol_strict`` 解析（未知键拒绝），并校验其规范哈希等于
    manifest 冻结值。协议本身只提供 ``timeout_s`` 等运行参数；科学条件里
    只记录 ``source_path/key/sha256`` 三元组。

    Args:
        manifest: 已加载的 manifest（允许带内部注入键）。
        project_root: 仓库根目录。

    Returns:
        校验通过的 :class:`EvaluationProtocol`。

    Raises:
        ComparisonError: 源文件/小节缺失、解析失败或哈希不一致。
    """
    protocol_meta = _require_mapping(manifest["protocol"], name="manifest.protocol")
    source = _require_str(protocol_meta["source"], name="manifest.protocol.source")
    key = _require_str(protocol_meta["key"], name="manifest.protocol.key")
    expected_hash = _require_sha256(protocol_meta["sha256"], name="manifest.protocol.sha256")
    source_path = _as_project_path(source, Path(project_root))
    payload = _load_yaml(source_path)
    document = _require_mapping(payload, name=f"协议文件 {source}")
    if key not in document:
        raise ComparisonError(f"协议文件缺少小节：{key}（{source}）")
    section = _require_mapping(document[key], name=f"{source}#{key}")
    try:
        protocol = parse_protocol_strict(section)
    except (ValueError, TypeError) as exc:
        raise ComparisonError(f"评价协议解析失败：{source}#{key}：{exc}") from exc
    if protocol.hash != expected_hash:
        raise ComparisonError(
            f"评价协议哈希不一致：expected={expected_hash!r} actual={protocol.hash!r}"
        )
    return protocol


# ---------------------------------------------------------------------------
# case 构建：解析配置 → 派生计时 → 生成科学条件
# ---------------------------------------------------------------------------


def _mode_overrides(scenario: Mapping[str, Any], mode: str) -> dict[str, Any]:
    """读取并深拷贝 scenario 中某模式的 ``overrides``。"""
    modes = _require_mapping(scenario.get("modes"), name="scenario.modes")
    entry = _require_mapping(modes.get(mode), name=f"scenario.modes.{mode}")
    actuator_mode = _require_str(
        entry.get("actuator_mode"),
        name=f"scenario.modes.{mode}.actuator_mode",
    )
    if actuator_mode != mode:
        raise ComparisonError(
            f"scenario.modes.{mode}.actuator_mode 必须等于 {mode!r}，实际 {actuator_mode!r}"
        )
    overrides = _require_mapping(
        entry.get("overrides"),
        name=f"scenario.modes.{mode}.overrides",
    )
    return _deep_json_copy(dict(overrides))


def _module_snapshot() -> frozenset[str]:
    """记录当前已导入模块集合，用于检测本阶段是否新增导入。"""

    return frozenset(sys.modules)


def _assert_no_new_mujoco(before: frozenset[str], stage: str) -> None:
    """断言本阶段没有新增导入 MuJoCo（plan-only/身份展开契约）。

    只检测“本阶段新增”而不是“全局已存在”：调用方（例如测试进程）可能
    已经为其它用途导入过 MuJoCo，此时仍应允许纯配置解析与身份展开；命令行
    plan-only 的全局无 MuJoCo 断言由子进程测试单独覆盖。
    """

    if "mujoco" in sys.modules and "mujoco" not in before:
        raise ComparisonError(
            f"{stage} 阶段新增导入了 MuJoCo（plan-only/身份展开契约要求），"
            "但检测到 mujoco 进入了 sys.modules",
            exit_code=3,
        )


def _resolve_mode_config(
    manifest: Mapping[str, Any],
    common: Mapping[str, Any],
    overrides: Mapping[str, Any],
    mode: str,
    project_root: Path,
):
    """解析某执行模式的 V12 配置（不 patch 任何运行时解析器）。

    直接调用 ``resolve_v12_config``；``src/sim/sim_config.py`` 已改为惰性导入
    机器人模型，因此纯配置解析不会加载 MuJoCo。解析后立即断言 MuJoCo 未加载。

    Raises:
        ComparisonError: 解析失败、模式不符或意外加载了 MuJoCo。
    """
    robot_profile = _require_str(
        common.get("robot_profile"), name="scenario.common_physical.robot_profile"
    )
    runtime_config = _require_str(
        common.get("runtime_config"), name="scenario.common_physical.runtime_config"
    )
    racket_config = _require_str(
        common.get("racket_config"), name="scenario.common_physical.racket_config"
    )
    serve = _require_mapping(
        common.get("serve"), name="scenario.common_physical.serve"
    )
    ball_speed = _require_float(
        serve.get("ball_speed"), name="scenario.common_physical.serve.ball_speed"
    )
    output_root = _require_str(manifest["output_root"], name="manifest.output_root")
    namespace = argparse.Namespace(
        robot_config=str(_as_project_path(robot_profile, project_root)),
        runtime_config=str(_as_project_path(runtime_config, project_root)),
        racket_config=str(_as_project_path(racket_config, project_root)),
        task_overrides=dict(overrides),
        position_mode=(mode == "position"),
        seed=_require_int(manifest["seed"], name="manifest.seed"),
        output=str(Path(project_root) / output_root),
        serve_box=True,
        ball_speed=ball_speed,
    )
    explicit = [
        "robot_config",
        "runtime_config",
        "racket_config",
        "task_overrides",
        "position_mode",
        "seed",
        "output",
        "serve_box",
        "ball_speed",
    ]
    modules_before = _module_snapshot()
    try:
        resolved = resolve_v12_config(namespace, explicit)
    except (ValueError, OSError, TypeError, ImportError) as exc:
        raise ComparisonError(
            f"解析 mode={mode!r} 的 V12 配置失败：{exc}",
            exit_code=2,
        ) from exc
    _assert_no_new_mujoco(modules_before, f"配置解析（mode={mode}）")
    if getattr(resolved, "actuator_mode", None) != mode:
        raise ComparisonError(
            f"解析结果的 actuator_mode 与请求模式不一致："
            f"expected={mode!r} actual={getattr(resolved, 'actuator_mode', None)!r}"
        )
    return resolved


def _derive_timing(resolved: Any, *, mode: str) -> dict[str, Any]:
    """从 resolved 配置派生计时参数（唯一来源，避免在条件里复制字段）。"""
    mpc = _require_mapping(
        getattr(resolved, "mpc_config", None),
        name=f"resolved(mode={mode}).mpc_config",
    )
    if "replan_interval" not in mpc:
        raise ComparisonError(f"resolved(mode={mode}).mpc_config 缺少 replan_interval")
    if "total_horizon" not in mpc:
        raise ComparisonError(f"resolved(mode={mode}).mpc_config 缺少 total_horizon")
    dt_s = _require_float(getattr(resolved, "dt", None), name=f"resolved(mode={mode}).dt")
    replan_interval_steps = _require_int_like(
        mpc["replan_interval"],
        name=f"resolved(mode={mode}).mpc_config.replan_interval",
    )
    total_horizon_steps = _require_int_like(
        mpc["total_horizon"],
        name=f"resolved(mode={mode}).mpc_config.total_horizon",
    )
    replan_interval_s = replan_interval_steps * dt_s
    horizon_s = total_horizon_steps * dt_s
    return {
        "dt_s": dt_s,
        "replan_interval_steps": replan_interval_steps,
        "total_horizon_steps": total_horizon_steps,
        "replan_interval_s": replan_interval_s,
        "horizon_s": horizon_s,
        "first_response_delay_s": 2.0 * replan_interval_s,
        "burst_replan_cycle_s": [
            0.5 * replan_interval_s,
            0.5 * replan_interval_s,
            4.0 * replan_interval_s,
        ],
        "overrun_replan_cycle_s": [2.0 * horizon_s],
    }


def _check_derivation(
    manifest_derivation: Mapping[str, Any],
    derived: Mapping[str, Any],
    *,
    mode: str,
) -> None:
    """逐项核对 manifest 冻结派生值与 resolved 配置派生值是否一致。"""
    scalar_keys = (
        "dt_s",
        "replan_interval_s",
        "horizon_s",
        "first_response_delay_s",
    )
    for key in scalar_keys:
        expected = _require_float(
            manifest_derivation[key], name=f"manifest.delay_derivation.{key}"
        )
        actual = _require_float(derived[key], name=f"derived(mode={mode}).{key}")
        if not math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12):
            raise ComparisonError(
                f"mode={mode!r} 的派生计时与 manifest 冻结值不一致："
                f"{key} expected={expected!r} actual={actual!r}"
            )
    for key in ("replan_interval_steps", "total_horizon_steps"):
        expected_steps = _require_int(
            manifest_derivation[key], name=f"manifest.delay_derivation.{key}"
        )
        actual_steps = _require_int(derived[key], name=f"derived(mode={mode}).{key}")
        if expected_steps != actual_steps:
            raise ComparisonError(
                f"mode={mode!r} 的派生步数与 manifest 冻结值不一致："
                f"{key} expected={expected_steps!r} actual={actual_steps!r}"
            )
    for key in ("burst_replan_cycle_s", "overrun_replan_cycle_s"):
        expected_cycle = manifest_derivation[key]
        actual_cycle = derived[key]
        if not isinstance(expected_cycle, list) or not isinstance(actual_cycle, list):
            raise ComparisonError(f"派生计时 {key} 必须是列表")
        if len(expected_cycle) != len(actual_cycle):
            raise ComparisonError(
                f"mode={mode!r} 的 {key} 长度与 manifest 冻结值不一致："
                f"expected={len(expected_cycle)} actual={len(actual_cycle)}"
            )
        for index, (expected_item, actual_item) in enumerate(
            zip(expected_cycle, actual_cycle)
        ):
            expected_value = _require_float(
                expected_item, name=f"manifest.delay_derivation.{key}[{index}]"
            )
            actual_value = _require_float(actual_item, name=f"derived(mode={mode}).{key}[{index}]")
            if not math.isclose(expected_value, actual_value, rel_tol=1e-12, abs_tol=1e-12):
                raise ComparisonError(
                    f"mode={mode!r} 的 {key}[{index}] 与 manifest 冻结值不一致："
                    f"expected={expected_value!r} actual={actual_value!r}"
                )


def _select_delay_cycle(derived: Mapping[str, Any], delay_profile: str) -> list[float]:
    """按延迟 profile 从派生计时中取出对应的重规划循环。"""
    key_by_profile = {
        "burst": "burst_replan_cycle_s",
        "overrun": "overrun_replan_cycle_s",
    }
    key = key_by_profile.get(delay_profile)
    if key is None:
        raise ComparisonError(f"未知的延迟 profile：{delay_profile!r}")
    cycle = derived[key]
    if not isinstance(cycle, list) or not cycle:
        raise ComparisonError(f"派生计时 {key} 必须是非空列表")
    return [float(item) for item in cycle]


def build_cases(
    manifest: Mapping[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> list[dict[str, Any]]:
    """按冻结 manifest 展开 8 个科学 case（身份唯一、纯只读）。

    每个执行模式只解析一次 resolved 配置，随后用共享合同派生：输入字节记录、
    工具/科学代码闭包、完整 resolved 配置快照、配置摘要、协议三元组、计时与
    派生参数；最终由 ``contract.build_condition`` 生成唯一科学条件、由
    ``contract.case_document`` 生成 case 文档。

    Args:
        manifest: 已加载的 manifest（允许带内部注入键）。
        project_root: 仓库根目录。

    Returns:
        顺序与 ``manifest.case_order`` 完全一致的 8 个 case 文档。

    Raises:
        ComparisonError: 清单/场景/协议/配置解析或身份派生失败。
    """
    modules_before_cases = _module_snapshot()

    body = _public_manifest(manifest)
    _validate_manifest_payload(body)
    root = Path(project_root).resolve()
    # 协议校验（只读）：确保审计协议与 manifest 冻结哈希一致。
    load_protocol(body, project_root=root)
    scenario_path = _require_str(body["scenario"], name="manifest.scenario")
    scenario_abs = _as_project_path(scenario_path, root)
    if not scenario_abs.is_file():
        raise ComparisonError(f"scenario 文件不存在：{scenario_path}", exit_code=2)
    scenario_sha256 = sha256_file(scenario_abs)
    scenario = _require_mapping(_load_yaml(scenario_abs), name="scenario")
    robot_id = _require_str(scenario.get("robot_id"), name="scenario.robot_id")
    common = _require_mapping(
        scenario.get("common_physical"), name="scenario.common_physical"
    )
    serve = _require_mapping(
        common.get("serve"), name="scenario.common_physical.serve"
    )
    serve_mode = _require_str(
        serve.get("mode"), name="scenario.common_physical.serve.mode"
    )
    if serve_mode != "serve_box":
        raise ComparisonError(
            f"scenario.common_physical.serve.mode 必须为 'serve_box'（冻结发球几何），"
            f"实际 {serve_mode!r}"
        )
    ball_speed = _require_float(
        serve.get("ball_speed"), name="scenario.common_physical.serve.ball_speed"
    )
    if ball_speed <= 0:
        raise ComparisonError(
            f"scenario.common_physical.serve.ball_speed 必须为正，实际 {ball_speed!r}"
        )

    role_paths = {
        "robot_profile": _require_str(
            common.get("robot_profile"), name="scenario.common_physical.robot_profile"
        ),
        "runtime": _require_str(
            common.get("runtime_config"), name="scenario.common_physical.runtime_config"
        ),
        "racket": _require_str(
            common.get("racket_config"), name="scenario.common_physical.racket_config"
        ),
        "task": _require_str(
            common.get("task_config"), name="scenario.common_physical.task_config"
        ),
    }
    frozen_hashes: dict[str, str] | None = None
    raw_frozen = common.get("input_sha256")
    if raw_frozen is not None:
        frozen_map = _require_mapping(
            raw_frozen, name="scenario.common_physical.input_sha256"
        )
        frozen_hashes = {
            str(role): _require_sha256(
                digest, name=f"scenario.common_physical.input_sha256.{role}"
            )
            for role, digest in frozen_map.items()
        }

    try:
        inputs = contract.build_input_records(
            role_paths, root, frozen_sha256=frozen_hashes
        )
        science_code = contract.science_code_payload(root)
        tool_code = contract.tool_code_payload(root)
    except contract.ContractError as exc:
        raise ComparisonError(f"科学身份闭包构建失败：{exc}", exit_code=2) from exc

    protocol_record = {
        "source_path": _require_str(
            _require_mapping(body["protocol"], name="manifest.protocol")["source"],
            name="manifest.protocol.source",
        ),
        "key": _require_str(
            _require_mapping(body["protocol"], name="manifest.protocol")["key"],
            name="manifest.protocol.key",
        ),
        "sha256": _require_sha256(
            _require_mapping(body["protocol"], name="manifest.protocol")["sha256"],
            name="manifest.protocol.sha256",
        ),
    }

    cases: list[dict[str, Any]] = []
    for mode in FROZEN_MODES:
        overrides = _mode_overrides(scenario, mode)
        resolved = _resolve_mode_config(body, common, overrides, mode, root)
        if getattr(resolved, "robot_id", None) != robot_id:
            raise ComparisonError(
                f"resolved(mode={mode!r}).robot_id 与 scenario.robot_id 不一致："
                f"{getattr(resolved, 'robot_id', None)!r} != {robot_id!r}"
            )
        try:
            resolved_payload = contract.resolved_config_payload(
                config_to_dict(resolved), root
            )
            config_summary = contract.config_summary_from_resolved(
                resolved_payload, mode
            )
        except contract.ContractError as exc:
            raise ComparisonError(
                f"mode={mode!r} 的 resolved 配置快照/摘要派生失败：{exc}",
                exit_code=2,
            ) from exc
        derived = _derive_timing(resolved, mode=mode)
        _check_derivation(body["delay_derivation"], derived, mode=mode)
        config_inputs = {
            "robot_config": inputs["robot_profile"]["path"],
            "runtime_config": inputs["runtime"]["path"],
            "racket_config": inputs["racket"]["path"],
            "mode_overrides": dict(overrides),
            "position_mode": mode == "position",
            "serve_box": True,
            "ball_speed": ball_speed,
        }
        for delay_profile in FROZEN_DELAY_PROFILES:
            cycle = _select_delay_cycle(derived, delay_profile)
            first_response_delay_s = float(derived["first_response_delay_s"])
            derivation_payload = {
                "dt_s": float(derived["dt_s"]),
                "replan_interval_steps": int(derived["replan_interval_steps"]),
                "total_horizon_steps": int(derived["total_horizon_steps"]),
                "replan_interval_s": float(derived["replan_interval_s"]),
                "horizon_s": float(derived["horizon_s"]),
                "first_response_delay_s": first_response_delay_s,
                "replan_delay_cycle_s": list(cycle),
            }
            for policy in FROZEN_POLICIES:
                case_id = f"{mode}-{delay_profile}-{policy}"
                timing = {
                    "prepare_wait_s": 0.0,
                    "first_response_delay_s": first_response_delay_s,
                    "replan_delay_cycle_s": list(cycle),
                    "exhaustion_policy": policy,
                }
                try:
                    condition = contract.build_condition(
                        project_root=root,
                        comparison_id=_require_str(
                            body["comparison_id"], name="manifest.comparison_id"
                        ),
                        phase=_require_str(body["phase"], name="manifest.phase"),
                        subset=_require_str(body["subset"], name="manifest.subset"),
                        replicate_id=_require_str(
                            body["replicate_id"], name="manifest.replicate_id"
                        ),
                        mode=mode,
                        policy=policy,
                        delay_profile=delay_profile,
                        seed=_require_int(body["seed"], name="manifest.seed"),
                        scenario_path=scenario_path,
                        scenario_sha256=scenario_sha256,
                        inputs=inputs,
                        config_inputs=config_inputs,
                        resolved_config=resolved_payload,
                        timing=timing,
                        derivation=derivation_payload,
                        protocol=protocol_record,
                        expected_backend=EXPECTED_BACKEND,
                        science_code=science_code,
                        tool_code=tool_code,
                    )
                    case_document = contract.case_document(
                        condition, case_id=case_id
                    )
                except contract.ContractError as exc:
                    raise ComparisonError(
                        f"case {case_id!r} 的科学条件/文档构建失败：{exc}",
                        exit_code=2,
                    ) from exc
                if not contract.deep_equal(
                    case_document["config_summary"], config_summary
                ):
                    raise ComparisonError(
                        f"case {case_id!r} 的 config_summary 与独立派生结果不一致"
                    )
                cases.append(dict(case_document))

    expected_order = _frozen_case_order(
        FROZEN_MODES, FROZEN_DELAY_PROFILES, FROZEN_POLICIES
    )
    actual_order = [case["case_id"] for case in cases]
    if actual_order != expected_order:
        raise ComparisonError(
            f"case 展开顺序与冻结 case_order 不一致：expected={expected_order!r} "
            f"actual={actual_order!r}"
        )
    _assert_no_new_mujoco(modules_before_cases, "case 展开完成后")
    return cases


def build_pairs(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """按科学 ``pair_key`` 分组 jt/stop 两侧，并校验 pair 条件完全一致。

    ``pair_key`` 必须来自 ``contract.pair_key``（去掉 policy 与
    exhaustion_policy），禁止把简单字符串标签当作配对依据。
    """
    if not cases:
        raise ComparisonError("build_pairs 至少需要一个 case")
    grouped: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for raw_case in cases:
        try:
            condition = contract.validate_case_document(raw_case)
        except contract.ContractError as exc:
            raise ComparisonError(f"case 文档无效：{exc}", exit_code=2) from exc
        case = dict(raw_case)
        pair_key_value = _require_str(case.get("pair_key"), name="case.pair_key")
        expected_pair_key = contract.pair_key(condition)
        if pair_key_value != expected_pair_key:
            raise ComparisonError(
                f"case {case.get('case_id')!r} 的 pair_key 必须由去掉策略的 pair "
                "科学条件派生"
            )
        if pair_key_value not in grouped:
            grouped[pair_key_value] = []
            order.append(pair_key_value)
        grouped[pair_key_value].append(case)

    pairs: list[dict[str, Any]] = []
    for pair_key_value in order:
        members = grouped[pair_key_value]
        if len(members) != len(FROZEN_POLICIES):
            raise ComparisonError(
                f"pair {pair_key_value!r} 的 case 数量必须为 {len(FROZEN_POLICIES)}，"
                f"实际 {len(members)}"
            )
        by_policy: dict[str, dict[str, Any]] = {}
        for member in members:
            policy = _require_str(
                member["scientific_condition"].get("policy"),
                name="case.scientific_condition.policy",
            )
            if policy in by_policy:
                raise ComparisonError(
                    f"pair {pair_key_value!r} 出现重复 policy：{policy!r}"
                )
            by_policy[policy] = member
        if set(by_policy) != set(FROZEN_POLICIES):
            raise ComparisonError(
                f"pair {pair_key_value!r} 缺少策略：{sorted(set(FROZEN_POLICIES) - set(by_policy))}"
            )
        jt_case = by_policy["jt"]
        stop_case = by_policy["stop"]
        jt_condition = jt_case["scientific_condition"]
        stop_condition = stop_case["scientific_condition"]
        if not contract.deep_equal(
            contract.pair_condition(jt_condition),
            contract.pair_condition(stop_condition),
        ):
            raise ComparisonError(
                f"pair {pair_key_value!r} 的两侧 pair 科学条件不一致"
            )
        mode = _require_str(jt_condition.get("mode"), name="case.scientific_condition.mode")
        delay_profile = _require_str(
            jt_condition.get("delay_profile"),
            name="case.scientific_condition.delay_profile",
        )
        pairs.append(
            {
                "pair_key": pair_key_value,
                "mode": mode,
                "delay_profile": delay_profile,
                "jt_case_id": _require_str(jt_case.get("case_id"), name="case.case_id"),
                "stop_case_id": _require_str(
                    stop_case.get("case_id"), name="case.case_id"
                ),
            }
        )

    expected_pairs = [
        (mode, delay_profile)
        for mode in FROZEN_MODES
        for delay_profile in FROZEN_DELAY_PROFILES
    ]
    actual_pairs = [(pair["mode"], pair["delay_profile"]) for pair in pairs]
    if actual_pairs != expected_pairs:
        raise ComparisonError(
            f"pair 展开顺序与冻结顺序不一致：expected={expected_pairs!r} "
            f"actual={actual_pairs!r}"
        )
    return pairs


def case_identity_sha256(case: Mapping[str, Any]) -> str:
    """重新计算 case 的科学身份摘要（sha256 of canonical scientific_condition）。"""
    condition = _require_mapping(
        case.get("scientific_condition"), name="case.scientific_condition"
    )
    try:
        return contract.condition_identity(condition)
    except contract.ContractError as exc:
        raise ComparisonError(f"科学条件无法规范化：{exc}", exit_code=2) from exc


def check_case_identity(
    case: Mapping[str, Any],
    manifest: Mapping[str, Any],
    *,
    project_root: Path = PROJECT_ROOT,
) -> str:
    """校验 case 文档身份自洽且与 case_id 派生规则一致。

    Returns:
        文档中记录的 ``identity_sha256``。

    Raises:
        ComparisonError: manifest 非法、case 文档字段漂移或身份不可复算。
    """
    del project_root  # 身份校验本身只依赖共享合同（保留参数以兼容旧调用方）
    _validate_manifest_payload(_public_manifest(manifest))
    try:
        condition = contract.validate_case_document(case)
    except contract.ContractError as exc:
        raise ComparisonError(f"case 文档校验失败：{exc}", exit_code=2) from exc
    stored = _require_sha256(case.get("identity_sha256"), name="case.identity_sha256")
    recomputed = contract.condition_identity(condition)
    if stored != recomputed:
        raise ComparisonError(
            f"case identity_sha256 与 scientific_condition 不一致："
            f"stored={stored!r} recomputed={recomputed!r}",
            exit_code=2,
        )
    expected_case_id = f"{condition['mode']}-{condition['delay_profile']}-{condition['policy']}"
    if case.get("case_id") != expected_case_id:
        raise ComparisonError(
            f"case_id 必须由 mode-delay_profile-policy 派生：expected={expected_case_id!r} "
            f"actual={case.get('case_id')!r}"
        )
    return stored


# ---------------------------------------------------------------------------
# 运行记录 / expansion 写入（幂等，禁止无条件覆盖）
# ---------------------------------------------------------------------------


def _manifest_source(manifest: Mapping[str, Any]) -> tuple[str, str]:
    """确定 manifest 的仓库相对路径与字节摘要（优先内部注入值）。"""
    injected_path = manifest.get("_manifest_path")
    injected_sha = manifest.get("_manifest_sha256")
    if (
        isinstance(injected_path, str)
        and injected_path
        and isinstance(injected_sha, str)
        and injected_sha
    ):
        return (
            _relative_posix(injected_path, PROJECT_ROOT),
            _require_sha256(injected_sha, name="_manifest_sha256"),
        )
    default_path = _as_project_path(DEFAULT_MANIFEST_PATH, PROJECT_ROOT)
    try:
        default_payload = load_manifest(default_path)
    except ComparisonError:
        return "", ""
    if default_payload == _public_manifest(manifest):
        return DEFAULT_MANIFEST_PATH, sha256_file(default_path)
    return "", ""


def build_run_record(
    manifest: Mapping[str, Any],
    *,
    expansion_sha256: str,
    repo_commit: str | None = None,
) -> dict[str, Any]:
    """构建新的 run.json 记录（不写盘；恢复时必须复用旧记录）。"""
    body = _public_manifest(manifest)
    _validate_manifest_payload(body)
    protocol = load_protocol(body, project_root=PROJECT_ROOT)
    manifest_path, manifest_sha256 = _manifest_source(manifest)
    return {
        "schema": RUN_SCHEMA,
        "tool_version": TOOL_VERSION,
        "phase": body["phase"],
        "subset": body["subset"],
        "comparison_id": body["comparison_id"],
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha256,
        "expansion_sha256": _require_sha256(
            expansion_sha256, name="expansion_sha256"
        ),
        "repo_commit": (
            repo_commit if repo_commit is not None else _repo_commit(PROJECT_ROOT)
        ),
        "protocol_sha256": body["protocol"]["sha256"],
        "started_utc": _utc_now(),
        "finished_utc": None,
        "status": "running",
        "budget_s": float(protocol.timeout_s),
        "python_executable": sys.executable,
        "parent_thread_env": None,
        "pythonpath": None,
        "resume_count": 0,
        "resumed_utc": None,
        "counts": {"completed": 0, "skipped_resumed": 0, "failed": 0},
        "cases": [],
    }


def _expansion_sha256(expansion: Mapping[str, Any]) -> str:
    """计算 expansion 的规范摘要（用于绑定到 run.json）。"""
    return sha256_text(canonical_json(expansion))


def _write_run_record(output_dir: Path, run_record: Mapping[str, Any]) -> None:
    """原子写 run.json。"""
    atomic_write_json(Path(output_dir) / "run.json", run_record)


def write_expansion(
    root: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """写出（或复用）expansion.json，绝不无条件覆盖既有展开。

    - 目标不存在：原子写入并返回新 payload；
    - 目标已存在且与当前展开逐字节一致：不写，返回既有 payload；
    - 目标已存在但内容不同：抛 ``ComparisonError``（exit 2）。

    为让重复 plan-only 幂等，已存在时会复用旧 ``generated_utc`` 再比较文本。
    """
    if not cases:
        raise ComparisonError("write_expansion 至少需要一个 case")
    output = Path(root)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path, manifest_sha256 = _manifest_source(manifest)
    payload: dict[str, Any] = {
        "schema": EXPANSION_SCHEMA,
        "tool_version": TOOL_VERSION,
        "phase": _require_str(manifest["phase"], name="manifest.phase"),
        "subset": _require_str(manifest["subset"], name="manifest.subset"),
        "comparison_id": _require_str(
            manifest["comparison_id"], name="manifest.comparison_id"
        ),
        "seed": _require_int(manifest["seed"], name="manifest.seed"),
        "replicate_id": _require_str(
            manifest["replicate_id"], name="manifest.replicate_id"
        ),
        "protocol": dict(_require_mapping(manifest["protocol"], name="manifest.protocol")),
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha256,
        "repo_commit": _repo_commit(PROJECT_ROOT),
        "generated_utc": _utc_now(),
        "tool_code": _deep_json_copy(cases[0]["tool_code"]),
        "science_code": _deep_json_copy(cases[0]["science_code"]),
        "cases": [_deep_json_copy(case) for case in cases],
        "pairs": [_deep_json_copy(pair) for pair in pairs],
    }
    target = output / "expansion.json"
    if target.exists():
        try:
            existing = load_json(target)
            existing_text = target.read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:
            raise ComparisonError(
                f"无法读取既有 expansion.json，禁止覆盖：{exc}", exit_code=2
            ) from exc
        if not isinstance(existing, dict):
            raise ComparisonError("既有 expansion.json 不是 JSON 对象，禁止覆盖", exit_code=2)
        payload["generated_utc"] = existing.get(
            "generated_utc", payload["generated_utc"]
        )
        if existing_text != canonical_json(payload) + "\n":
            raise ComparisonError(
                "expansion.json 已存在且与当前展开内容不一致（禁止覆盖）；"
                "请检查科学身份/输入/工具版本是否变化，或改用新的输出目录",
                exit_code=2,
            )
        return existing
    atomic_write_json(target, payload)
    return payload


def _validate_existing_expansion(
    expansion: Mapping[str, Any],
    *,
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    manifest_path: str,
    manifest_sha256: str,
) -> None:
    """只读校验既有 expansion.json 与当前展开完全一致（含仓库来源）。"""
    data = _require_mapping(expansion, name="expansion.json")
    if data.get("schema") != EXPANSION_SCHEMA:
        raise ComparisonError(
            f"既有 expansion.json schema 不兼容：expected={EXPANSION_SCHEMA!r} "
            f"actual={data.get('schema')!r}（旧版工件不能续跑）",
            exit_code=2,
        )
    if data.get("tool_version") != TOOL_VERSION:
        raise ComparisonError(
            f"既有 expansion.json tool_version 不兼容：expected={TOOL_VERSION!r} "
            f"actual={data.get('tool_version')!r}",
            exit_code=2,
        )
    if data.get("manifest_path") != manifest_path:
        raise ComparisonError(
            f"既有 expansion.json 的 manifest_path 与当前不一致："
            f"recorded={data.get('manifest_path')!r} current={manifest_path!r}",
            exit_code=2,
        )
    if data.get("manifest_sha256") != manifest_sha256:
        raise ComparisonError(
            "manifest 文件内容已变化（sha256 不一致），拒绝在旧展开上续跑",
            exit_code=2,
        )
    current_commit = _repo_commit(PROJECT_ROOT)
    if data.get("repo_commit") != current_commit:
        raise ComparisonError(
            f"既有 expansion.json 的仓库来源与当前工作树不一致："
            f"recorded={data.get('repo_commit')!r} current={current_commit!r}",
            exit_code=2,
        )
    for key in ("phase", "subset", "comparison_id", "seed", "replicate_id"):
        if not contract.deep_equal(data.get(key), manifest[key]):
            raise ComparisonError(
                f"既有 expansion.json 的 {key} 与当前 manifest 不一致："
                f"recorded={data.get(key)!r} current={manifest[key]!r}",
                exit_code=2,
            )
    if not contract.deep_equal(
        data.get("protocol"), dict(_require_mapping(manifest["protocol"], name="manifest.protocol"))
    ):
        raise ComparisonError(
            "既有 expansion.json 的 protocol 与当前 manifest 不一致", exit_code=2
        )
    if not cases:
        raise ComparisonError("校验既有 expansion 时 cases 不能为空", exit_code=2)
    if not contract.deep_equal(data.get("tool_code"), cases[0]["tool_code"]):
        raise ComparisonError(
            "工具代码闭包已变化（tool_code 不一致），拒绝在旧展开上续跑",
            exit_code=2,
        )
    if not contract.deep_equal(data.get("science_code"), cases[0]["science_code"]):
        raise ComparisonError(
            "科学代码闭包已变化（science_code 不一致），拒绝在旧展开上续跑",
            exit_code=2,
        )
    stored_cases = data.get("cases")
    if not isinstance(stored_cases, list) or len(stored_cases) != len(cases):
        raise ComparisonError(
            f"既有 expansion.json 的 case 数量异常："
            f"recorded={len(stored_cases) if isinstance(stored_cases, list) else 'n/a'} "
            f"expected={len(cases)}",
            exit_code=2,
        )
    expected_by_id = {str(case["case_id"]): case for case in cases}
    stored_order: list[str] = []
    for stored in stored_cases:
        stored_mapping = _require_mapping(stored, name="expansion.cases[]")
        case_id = _require_str(
            stored_mapping.get("case_id"), name="expansion.cases[].case_id"
        )
        stored_order.append(case_id)
        expected = expected_by_id.get(case_id)
        if expected is None:
            raise ComparisonError(
                f"既有 expansion.json 含未知 case：{case_id!r}", exit_code=2
            )
        try:
            contract.validate_case_document(stored_mapping)
        except contract.ContractError as exc:
            raise ComparisonError(
                f"既有 expansion.json 的 case {case_id!r} 文档损坏：{exc}",
                exit_code=2,
            ) from exc
        if not contract.deep_equal(stored_mapping, expected):
            raise ComparisonError(
                f"case {case_id!r} 的展开条件与当前科学身份不一致"
                "（输入/代码/配置已变化），拒绝在旧展开上续跑",
                exit_code=2,
            )
    expected_order = [str(case["case_id"]) for case in cases]
    if stored_order != expected_order:
        raise ComparisonError(
            f"既有 expansion.json 的 case 顺序与当前展开不一致："
            f"recorded={stored_order!r} expected={expected_order!r}",
            exit_code=2,
        )
    if not contract.deep_equal(data.get("pairs"), list(pairs)):
        raise ComparisonError(
            "既有 expansion.json 的 pair 展开与当前不一致", exit_code=2
        )


def _validate_existing_run(
    run_record: Mapping[str, Any],
    *,
    expansion: Mapping[str, Any] | None,
    manifest: Mapping[str, Any],
    manifest_path: str,
    manifest_sha256: str,
) -> None:
    """只读校验既有 run.json 的 schema/工具版本/摘要绑定与仓库来源。"""
    data = _require_mapping(run_record, name="run.json")
    if data.get("schema") != RUN_SCHEMA:
        raise ComparisonError(
            f"既有 run.json schema 不兼容：expected={RUN_SCHEMA!r} "
            f"actual={data.get('schema')!r}（旧版工件不能续跑）",
            exit_code=2,
        )
    if data.get("tool_version") != TOOL_VERSION:
        raise ComparisonError(
            f"既有 run.json tool_version 不兼容：expected={TOOL_VERSION!r} "
            f"actual={data.get('tool_version')!r}",
            exit_code=2,
        )
    if data.get("manifest_path") != manifest_path:
        raise ComparisonError(
            f"既有 run.json 的 manifest_path 与当前不一致："
            f"recorded={data.get('manifest_path')!r} current={manifest_path!r}",
            exit_code=2,
        )
    if data.get("manifest_sha256") != manifest_sha256:
        raise ComparisonError(
            "manifest 文件内容已变化（sha256 不一致），拒绝在旧运行记录上续跑",
            exit_code=2,
        )
    if data.get("protocol_sha256") != manifest["protocol"]["sha256"]:
        raise ComparisonError(
            "既有 run.json 的 protocol_sha256 与当前 manifest 不一致",
            exit_code=2,
        )
    current_commit = _repo_commit(PROJECT_ROOT)
    if data.get("repo_commit") != current_commit:
        raise ComparisonError(
            f"既有 run.json 的仓库来源与当前工作树不一致："
            f"recorded={data.get('repo_commit')!r} current={current_commit!r}",
            exit_code=2,
        )
    if expansion is None:
        raise ComparisonError(
            "既有 run.json 缺少对应 expansion.json，无法复核展开摘要", exit_code=2
        )
    if data.get("expansion_sha256") != _expansion_sha256(expansion):
        raise ComparisonError(
            "既有 run.json 的 expansion_sha256 与磁盘 expansion.json 不一致"
            "（展开工件被改写或损坏）",
            exit_code=2,
        )
    for key in ("phase", "subset", "comparison_id"):
        if not contract.deep_equal(data.get(key), manifest[key]):
            raise ComparisonError(
                f"既有 run.json 的 {key} 与当前 manifest 不一致", exit_code=2
            )
    _require_float(data.get("budget_s"), name="run.json.budget_s")
    status = _require_str(data.get("status"), name="run.json.status")
    if status not in _RUN_STATUSES:
        raise ComparisonError(
            f"既有 run.json 的 status 非法：{status!r}（允许 {sorted(_RUN_STATUSES)}）",
            exit_code=2,
        )
    _require_str(data.get("started_utc"), name="run.json.started_utc")
    stored_cases = data.get("cases")
    if not isinstance(stored_cases, list):
        raise ComparisonError("既有 run.json 的 cases 必须是列表", exit_code=2)
    for index, entry in enumerate(stored_cases):
        entry_mapping = _require_mapping(entry, name=f"run.json.cases[{index}]")
        _require_str(
            entry_mapping.get("case_id"), name=f"run.json.cases[{index}].case_id"
        )
        _require_str(
            entry_mapping.get("status"), name=f"run.json.cases[{index}].status"
        )


def _existing_attempts(case_dir: Path) -> list[Path]:
    """列出 case 目录下按编号升序排列的 attempt 目录。"""
    directory = Path(case_dir)
    if not directory.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for child in directory.iterdir():
        match = _ATTEMPT_RE.fullmatch(child.name)
        if match is None or not child.is_dir():
            continue
        found.append((int(match.group(1)), child))
    found.sort(key=lambda item: item[0])
    numbers = [number for number, _ in found]
    if len(set(numbers)) != len(numbers):
        raise ComparisonError(f"attempt 编号重复：{directory}", exit_code=2)
    return [path for _, path in found]


def _attempt_number(attempt_dir: Path) -> int:
    """解析 attempt 目录名中的编号。"""
    match = _ATTEMPT_RE.fullmatch(Path(attempt_dir).name)
    if match is None:
        raise ComparisonError(f"attempt 目录名非法：{attempt_dir}", exit_code=2)
    return int(match.group(1))


def _read_process_record(attempt_dir: Path) -> dict[str, Any] | None:
    """读取 process.json；缺失或损坏返回 None（由进程阻断检查兜底）。"""
    path = Path(attempt_dir) / "process.json"
    try:
        payload = load_json(path)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, Mapping):
        return None
    return dict(payload)


def _read_completion(attempt_dir: Path) -> dict[str, Any] | None:
    """读取 completion.json；不存在返回 None，损坏抛 ``ComparisonError``。"""
    path = Path(attempt_dir) / "completion.json"
    if not path.is_file():
        return None
    try:
        payload = contract.read_json(path, label="completion.json")
    except contract.ContractError as exc:
        raise ComparisonError(
            f"completion.json 损坏（{attempt_dir}）：{exc}", exit_code=2
        ) from exc
    return dict(_require_mapping(payload, name=f"completion.json({attempt_dir.name})"))


def _read_attempt_error(attempt_dir: Path) -> dict[str, Any] | None:
    """读取 attempt_error.json；不存在返回 None，损坏抛 ``ComparisonError``。"""
    path = Path(attempt_dir) / "attempt_error.json"
    if not path.is_file():
        return None
    try:
        payload = contract.read_json(path, label="attempt_error.json")
    except contract.ContractError as exc:
        raise ComparisonError(
            f"attempt_error.json 损坏（{attempt_dir}）：{exc}", exit_code=2
        ) from exc
    return dict(_require_mapping(payload, name=f"attempt_error.json({attempt_dir.name})"))


def _case_expectation(case: Mapping[str, Any]) -> evidence.CaseExpectation:
    """由展开后的 case 文档构造权威证据期望（执行/恢复与提取同源）。"""
    condition = _require_mapping(
        case.get("scientific_condition"), name="case.scientific_condition"
    )
    return evidence.CaseExpectation(
        kind="v2",
        condition=_deep_json_copy(condition),
        identity_sha256=_require_str(
            case.get("identity_sha256"), name="case.identity_sha256"
        ),
        case_key=_require_str(case.get("case_key"), name="case.case_key"),
        scenario_sha256=_require_str(
            case.get("scenario_sha256"), name="case.scenario_sha256"
        ),
        timing=dict(_require_mapping(condition.get("timing"), name="case.timing")),
        validation_state="ok",
    )


def _evaluate_attempt_evidence(
    attempt_dir: Path,
    expected_case: Mapping[str, Any],
    *,
    run_evidence: evidence.RunAttemptEvidence | None = None,
) -> evidence.EvidenceReport:
    """执行单个 attempt 的统一证据评估（不重复判定字段规则）。

    ``run_evidence`` 是 run.json/即将写入的执行事实；提供时证据模块会做
    “资源完整性 = 父进程/超时/截止事实”的互证，执行与恢复共用同一条规则。
    """
    case_id = _require_str(expected_case.get("case_id"), name="case.case_id")
    return evidence.evaluate_attempt_evidence(
        Path(attempt_dir),
        attempt_id=_attempt_number(attempt_dir),
        case_id=case_id,
        expectation=_case_expectation(expected_case),
        run_evidence=run_evidence,
        verify_closures=False,
    )


def _attempt_run_evidence(
    *,
    case_id: str,
    attempt_id: int,
    outcome: Any,
    budget_s: float,
    resource_complete: bool | None,
    wrapper_wall_s: float,
    wrapper_finished_utc: str,
) -> evidence.RunAttemptEvidence:
    """构造本次执行将写入 run.json 的执行事实（门禁与记录共用同一份）。"""
    run_evidence = evidence.RunAttemptEvidence(
        case_id=case_id,
        attempt_id=attempt_id,
        started_utc=str(getattr(outcome, "started_utc", None) or ""),
        finished_utc=str(getattr(outcome, "finished_utc", None) or ""),
        worker_exit_code=getattr(outcome, "exit_code", None),
        worker_timed_out=getattr(outcome, "timed_out", None),
        worker_interrupted=getattr(outcome, "interrupted", None),
        budget_s=budget_s,
        resource_complete=resource_complete,
        wrapper_wall_s=str(wrapper_wall_s),
        wrapper_finished_utc=wrapper_finished_utc,
    )
    run_evidence.resource_expected = evidence.expected_resource_complete(run_evidence)
    if run_evidence.resource_expected is not None and resource_complete is not None:
        run_evidence.resource_consistent = (
            resource_complete is run_evidence.resource_expected
        )
    return run_evidence


def _validate_attempt_evidence(
    attempt_dir: Path,
    expected_case: Mapping[str, Any],
    *,
    exit_code: int = 3,
    run_evidence: evidence.RunAttemptEvidence | None = None,
) -> dict[str, Any]:
    """校验 attempt 证据门禁并返回 completion 映射。

    全新 attempt 的证据缺陷属于工程异常（exit 3，停批）；恢复/预检阶段调用时
    由调用方传 ``exit_code=2``（身份/证据冲突，零写入拒绝）。
    """
    report = _evaluate_attempt_evidence(
        attempt_dir, expected_case, run_evidence=run_evidence
    )
    problems = evidence.completion_gate_problems(report)
    if problems:
        raise ComparisonError(
            "attempt 证据不可核验：" + "；".join(problems[:8]), exit_code=exit_code
        )
    completion = _require_mapping(
        report.completion, name=f"completion.json({Path(attempt_dir).name})"
    )
    return dict(completion)


def _validate_attempt_error(
    attempt_error: Mapping[str, Any],
    *,
    expected_case: Mapping[str, Any],
    attempt_dir: Path,
) -> None:
    """校验 attempt_error.json 的 schema/case/attempt/error 字段。"""
    data = _require_mapping(attempt_error, name="attempt_error.json")
    if data.get("schema") != ATTEMPT_ERROR_SCHEMA:
        raise ComparisonError(
            f"attempt_error schema 不兼容：expected={ATTEMPT_ERROR_SCHEMA!r} "
            f"actual={data.get('schema')!r}",
            exit_code=2,
        )
    if data.get("case_id") != expected_case.get("case_id"):
        raise ComparisonError(
            f"attempt_error case_id 与期望不一致：{data.get('case_id')!r}",
            exit_code=2,
        )
    stored_attempt_id = data.get("attempt_id")
    if isinstance(stored_attempt_id, bool) or not isinstance(
        stored_attempt_id, (int, str)
    ):
        raise ComparisonError(
            f"attempt_error attempt_id 类型非法：{stored_attempt_id!r}", exit_code=2
        )
    try:
        normalized = int(stored_attempt_id)
    except (TypeError, ValueError) as exc:
        raise ComparisonError(
            f"attempt_error attempt_id 非法：{stored_attempt_id!r}", exit_code=2
        ) from exc
    if normalized != _attempt_number(attempt_dir):
        raise ComparisonError(
            f"attempt_error attempt_id 与目录编号不一致："
            f"{normalized} != {_attempt_number(attempt_dir)}",
            exit_code=2,
        )
    error_text = data.get("error")
    if not isinstance(error_text, str) or not error_text:
        raise ComparisonError("attempt_error.error 必须是非空字符串", exit_code=2)


def _verify_attempt_identity(
    report: evidence.EvidenceReport,
    attempt_dir: Path,
) -> None:
    """只读校验历史 attempt 的 case.json 与当前科学身份完全一致。"""
    problem = evidence.case_identity_problem(report)
    if problem is not None:
        raise ComparisonError(
            f"identity mismatch：attempt {Path(attempt_dir).name} {problem}",
            exit_code=2,
        )


def _classify_attempt(
    attempt_dir: Path,
    expected_case: Mapping[str, Any],
    *,
    report: evidence.EvidenceReport | None = None,
) -> dict[str, Any]:
    """把历史 attempt 分类为可校验终态；未知/损坏/中断一律阻止启动。"""
    attempt_id = _attempt_number(attempt_dir)
    if report is None:
        report = _evaluate_attempt_evidence(attempt_dir, expected_case)
    has_completion = report.completion_state == "ok" and isinstance(
        report.completion, Mapping
    )
    if has_completion:
        # 与全新 attempt 共用同一证据门禁：completion 证据 + process 严格终态。
        problems = evidence.completion_gate_problems(report)
        if problems:
            raise ComparisonError(
                f"attempt {Path(attempt_dir).name} 证据不可核验："
                + "；".join(problems[:8]),
                exit_code=2,
            )
        status = report.status
        if status not in TERMINAL_SKIPPABLE_STATUSES:
            raise ComparisonError(
                f"attempt {Path(attempt_dir).name} 终态为 {status!r}，"
                "不属于可跳过集合（completed/timeout/error），需人工核查或 --retry-case",
                exit_code=2,
            )
        completion_path = Path(attempt_dir) / "completion.json"
        return {
            "attempt_id": attempt_id,
            "status": status,
            "completion_sha256": sha256_file(completion_path),
        }
    attempt_error = _read_attempt_error(attempt_dir)
    if attempt_error is None:
        raise ComparisonError(
            f"attempt {Path(attempt_dir).name} 既无 completion 也无 attempt_error，"
            f"不能静默跳过：{attempt_dir}",
            exit_code=2,
        )
    _validate_attempt_error(
        attempt_error, expected_case=expected_case, attempt_dir=attempt_dir
    )
    process_problems = evidence.process_gate_problems(report)
    if process_problems:
        raise ComparisonError(
            f"attempt {Path(attempt_dir).name} process.json 终态不可核验："
            + "；".join(process_problems[:8]),
            exit_code=2,
        )
    return {
        "attempt_id": attempt_id,
        "status": "error",
        "completion_sha256": None,
    }


def _load_episode_process():
    """惰性导入 ``scripts.exp.episode_process``（只在需要进程管理时导入）。"""
    from scripts.exp import episode_process

    return episode_process


def _scan_attempt(
    attempt_dir: Path,
    expected_case: Mapping[str, Any],
    *,
    run_evidence: evidence.RunAttemptEvidence | None = None,
) -> dict[str, Any]:
    """扫描单个历史 attempt：进程阻断 → 身份一致 → 终态可核验。

    恢复与执行共用同一证据入口；``run_evidence`` 存在时资源完整性由共享
    模块与父进程/超时/截止事实互证（矛盾即拒绝恢复）。
    """
    episode_process = _load_episode_process()
    block_reason = episode_process.attempt_process_block_reason(attempt_dir)
    if block_reason is not None:
        raise ComparisonError(
            f"attempt 进程未确认清理（{attempt_dir}）：{block_reason}", exit_code=2
        )
    report = _evaluate_attempt_evidence(
        attempt_dir, expected_case, run_evidence=run_evidence
    )
    _verify_attempt_identity(report, attempt_dir)
    return _classify_attempt(attempt_dir, expected_case, report=report)


def _attempt_dirs_under(output_dir: Path) -> list[Path]:
    """列出输出根 ``cases/*/attempt-*`` 下的全部 attempt 目录（只读）。

    用于在 expansion/run 缺失时发现孤立 attempt；同一 case 下编号重复抛
    ``ComparisonError``（exit 2），保证预检阶段零写入地拒绝不完整证据链。

    Args:
        output_dir: 实验输出根。

    Returns:
        按 case 目录名与 attempt 编号排序的 attempt 目录列表。
    """
    cases_root = Path(output_dir) / "cases"
    if not cases_root.is_dir():
        return []
    found: list[Path] = []
    for case_dir in sorted(cases_root.iterdir(), key=lambda item: item.name):
        if case_dir.is_dir():
            found.extend(_existing_attempts(case_dir))
    return found


def _preflight_output(
    output_dir: Path,
    *,
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
    manifest_path: str,
    manifest_sha256: str,
) -> dict[str, dict[str, Any] | None]:
    """恢复前的只读预检：绝不写文件，任何冲突都直接退出（exit 2）。

    R2-03：必须在"expansion/run 都不存在就直接返回"之前检查是否存在孤立
    attempt 目录——只有 attempt 而无 expansion/run 说明历史证据链不完整，
    必须零写入拒绝，不能当作全新目录继续。

    Returns:
        ``{"expansion": 现有展开或 None, "run": 现有运行记录或 None}``。

    Raises:
        ComparisonError: schema/工具版本/manifest/expansion 摘要/仓库来源/
            孤立 attempt/attempt 身份/进程清理/终态证据任一不成立。
    """
    output = Path(output_dir)
    expansion_path = output / "expansion.json"
    run_path = output / "run.json"
    result: dict[str, dict[str, Any] | None] = {"expansion": None, "run": None}
    # 先只读枚举 attempt，避免孤立 attempt 被"两者都不存在就返回"静默放过。
    all_attempts = _attempt_dirs_under(output)
    has_attempts = bool(all_attempts)
    if not expansion_path.exists() and not run_path.exists():
        if has_attempts:
            raise ComparisonError(
                "输出根存在 attempt 目录但缺少 expansion.json/run.json，"
                "历史证据链不完整，拒绝续跑（零写入）",
                exit_code=2,
            )
        return result
    if run_path.exists() and not expansion_path.exists():
        raise ComparisonError(
            "输出根存在 run.json 但缺少 expansion.json，无法复核展开摘要，"
            "拒绝续跑（零写入）",
            exit_code=2,
        )
    if expansion_path.exists():
        expansion = _load_mapping_file(expansion_path, label="expansion.json")
        _validate_existing_expansion(
            expansion,
            cases=cases,
            pairs=pairs,
            manifest=manifest,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
        )
        result["expansion"] = expansion
    if run_path.exists():
        run_record = _load_mapping_file(run_path, label="run.json")
        _validate_existing_run(
            run_record,
            expansion=result["expansion"],
            manifest=manifest,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
        )
        result["run"] = run_record

    run_evidence_map = evidence.evaluate_run_record_evidence(result["run"])
    for case in cases:
        case_id_text = str(case["case_id"])
        attempts = _existing_attempts(output / "cases" / case_id_text)
        for attempt_dir in attempts:
            _scan_attempt(
                attempt_dir,
                case,
                run_evidence=run_evidence_map.get(
                    (case_id_text, _attempt_number(attempt_dir))
                ),
            )
    if result["run"] is None and has_attempts:
        raise ComparisonError(
            "输出根存在 attempt 目录但缺少 run.json，拒绝续跑（避免丢失运行历史）",
            exit_code=2,
        )
    return result


# ---------------------------------------------------------------------------
# worker 环境 / 命令
# ---------------------------------------------------------------------------


def _build_worker_environment(
    project_root: Path,
) -> tuple[dict[str, str], dict[str, str | None], str | None]:
    """构造 worker 环境：原样继承，绝不覆盖线程变量（R1-06）。

    仅当 PYTHONPATH 缺少工作树根时，把工作树根插到最前（保留原值），并返回
    实际写入的 PYTHONPATH 以便记录；被修改时 run.json 记录 ``pythonpath``。

    Returns:
        ``(env, thread_env, pythonpath)``；``pythonpath`` 为 None 表示未修改。
    """
    env = dict(os.environ)
    thread_env = dict(contract.collect_thread_env(env))
    root_text = str(Path(project_root).resolve())
    raw_pythonpath = env.get("PYTHONPATH")
    entries = raw_pythonpath.split(os.pathsep) if raw_pythonpath else []
    pythonpath: str | None = None
    if root_text not in entries:
        entries.insert(0, root_text)
        env["PYTHONPATH"] = os.pathsep.join(entries)
        pythonpath = env["PYTHONPATH"]
    return env, thread_env, pythonpath


def _worker_command(
    worker_script: Path,
    case_path: Path,
    attempt_dir: Path,
    deadline: float,
) -> list[str]:
    """构造 worker 子进程命令（deadline 使用协调器单调时钟）。"""
    worker_path = Path(worker_script)
    if not worker_path.is_absolute():
        worker_path = PROJECT_ROOT / worker_path
    return [
        sys.executable,
        str(worker_path),
        "--case",
        str(case_path),
        "--output-dir",
        str(attempt_dir),
        "--deadline-monotonic",
        f"{deadline:.6f}",
    ]


def _new_run_failure_reason(
    outcome: Any,
    process_record: Mapping[str, Any] | None,
    *,
    budget_s: float,
) -> str | None:
    """由 worker 进程结果与严格 process 终态判断运行失败原因；成功返回 None。

    ``exit 0`` 只说明父进程链路看似正常，还必须能严格核验 process.json 的
    终态合同（schema/state/exit_code/timed_out/interrupted/error/finished_utc
    与 cleanup_error），否则按工程异常返回失败原因。父进程 outcome 的
    interrupted/timed_out/exit_code 缺失或非 0 优先级高于 process 记录。
    """
    if getattr(outcome, "interrupted", False):
        return "worker 被主动中断（KeyboardInterrupt/取消），未完成"
    if getattr(outcome, "timed_out", False):
        return f"worker 超时（预算 {budget_s}s），未完成"
    exit_code = getattr(outcome, "exit_code", None)
    if exit_code is None:
        return f"worker 未正常退出（exit_code=None）：{getattr(outcome, 'error', None)!r}"
    if exit_code != 0:
        return f"worker 退出码异常：{exit_code}（{getattr(outcome, 'error', None)!r}）"
    if process_record is None:
        return "缺少 process.json，无法核验父进程终态"
    problem = evidence.process_terminal_problem(process_record)
    if problem is not None:
        return f"process.json 终态不可核验：{problem}"
    process_exit_code = process_record.get("exit_code")
    if process_exit_code != 0:
        return f"process.json exit_code 非 0：{process_exit_code!r}"
    return None


def _write_attempt_error(
    attempt_dir: Path,
    *,
    case_id: str,
    attempt_id: int,
    error: str,
    process_record: Mapping[str, Any] | None,
) -> None:
    """写 attempt_error.json（仅在 worker 未留下可核验 completion 时使用）。"""
    atomic_write_json(
        Path(attempt_dir) / "attempt_error.json",
        {
            "schema": ATTEMPT_ERROR_SCHEMA,
            "case_id": case_id,
            "attempt_id": attempt_id,
            "error": error,
            "process": dict(process_record) if process_record is not None else None,
        },
    )


def _case_document_for_write(case: Mapping[str, Any]) -> dict[str, Any]:
    """写 case.json 前去掉仅内存使用的私有键（``_retry_note`` 等）。"""
    return {
        str(key): _deep_json_copy(value)
        for key, value in case.items()
        if not str(key).startswith("_")
    }


def _validate_retry_note(note: Any) -> dict[str, Any]:
    """校验 ``_retry_note`` 私有结构（reason/retry_of/utc）。"""
    data = _require_mapping(note, name="case._retry_note")
    return {
        "reason": _require_str(data.get("reason"), name="_retry_note.reason"),
        "retry_of": _require_int(data.get("retry_of"), name="_retry_note.retry_of"),
        "utc": _require_str(data.get("utc"), name="_retry_note.utc"),
    }


def _case_record(
    *,
    case_id: str,
    attempt_id: int,
    attempt_dir: Path,
    status: str,
    started_utc: str | None = None,
    finished_utc: str | None = None,
    wrapper_wall_s: float | None = None,
    wrapper_finished_utc: str | None = None,
    resource_complete: bool | None = None,
    budget_s: float | None = None,
    worker_exit_code: int | None = None,
    worker_timed_out: bool | None = None,
    worker_interrupted: bool | None = None,
    completion_sha256: str | None = None,
    parent_thread_env: Mapping[str, str | None] | None = None,
    python_executable: str | None = None,
    previous_status: str | None = None,
    failure_reason: str | None = None,
    attempt_note: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """构造 run.json 中单次 case 尝试的记录（追加式，不覆盖历史）。

    ``skipped_resumed`` 记录只描述"恢复时跳过"这一调度事实：不得携带执行
    时钟/资源证据键（``started_utc``/``finished_utc``/``wrapper_wall_s``/
    ``wrapper_finished_utc``/``resource_complete``/``worker_*``），默认写
    ``None`` 也算"键存在"，会被下游提取器误读为一次真实执行，因此整键删除，
    并显式写 ``skipped: true``。
    """
    record: dict[str, Any] = {
        "case_id": case_id,
        "attempt_id": attempt_id,
        "attempt_dir": f"cases/{case_id}/{Path(attempt_dir).name}",
        "status": status,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "wrapper_wall_s": wrapper_wall_s,
        "wrapper_finished_utc": wrapper_finished_utc,
        "resource_complete": resource_complete,
        "budget_s": budget_s,
        "worker_exit_code": worker_exit_code,
        "worker_timed_out": worker_timed_out,
        "worker_interrupted": worker_interrupted,
        "completion_sha256": completion_sha256,
        "parent_thread_env": (
            dict(parent_thread_env) if parent_thread_env is not None else None
        ),
        "python_executable": python_executable,
    }
    if status == "skipped_resumed":
        for key in SKIPPED_RESUME_RESOURCE_KEYS:
            record.pop(key, None)
        record["skipped"] = True
    if previous_status is not None:
        record["previous_status"] = previous_status
    if failure_reason is not None:
        record["failure_reason"] = failure_reason
    if attempt_note is not None:
        record["attempt_note"] = _deep_json_copy(attempt_note)
    return record


def _ensure_run_record_defaults(
    run_record: dict[str, Any],
    *,
    thread_env: Mapping[str, str | None],
    pythonpath: str | None,
) -> None:
    """补齐 run.json 顶层字段并切回 running（保留 started_utc 与历史 cases）。"""
    if run_record.get("schema") != RUN_SCHEMA:
        raise ComparisonError(
            f"run_record.schema 不兼容：expected={RUN_SCHEMA!r} "
            f"actual={run_record.get('schema')!r}",
            exit_code=2,
        )
    if run_record.get("tool_version") != TOOL_VERSION:
        raise ComparisonError(
            f"run_record.tool_version 不兼容：expected={TOOL_VERSION!r} "
            f"actual={run_record.get('tool_version')!r}",
            exit_code=2,
        )
    _require_str(run_record.get("started_utc"), name="run_record.started_utc")
    run_record.setdefault("python_executable", sys.executable)
    if run_record.get("parent_thread_env") is None:
        run_record["parent_thread_env"] = dict(thread_env)
    if pythonpath is not None and not run_record.get("pythonpath"):
        run_record["pythonpath"] = pythonpath
    counts = run_record.get("counts")
    if not isinstance(counts, dict):
        counts = {}
        run_record["counts"] = counts
    for key in ("completed", "skipped_resumed", "failed"):
        counts.setdefault(key, 0)
    run_record.setdefault("resume_count", 0)
    run_record.setdefault("resumed_utc", None)
    if not isinstance(run_record.get("cases"), list):
        run_record["cases"] = []
    run_record["status"] = "running"
    run_record["finished_utc"] = None
    run_record.pop("failed_case", None)
    run_record.pop("failed_cases", None)
    run_record.pop("failure_reason", None)


# ---------------------------------------------------------------------------
# 串行调度与恢复
# ---------------------------------------------------------------------------


def run_cases(
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    *,
    output_dir: Path,
    worker_script: Path,
    run_record: dict[str, Any],
    cancel_event: Any | None = None,
) -> dict[str, Any]:
    """串行运行/恢复给定的 case 列表，返回更新后的 run.json 记录。

    恢复语义（R1-05）：

    - 每个 case 的历史 attempt 先做进程阻断检查、身份一致检查与终态分类；
    - 已有可核验终态（completed/timeout/error）的 case 不再启动 worker，
      追加 ``skipped_resumed`` 记录；
    - ``--retry-case`` 通过 case 文档上的内部私有键 ``_retry_note`` 传入，
      只追加 ``max(attempt_id)+1`` 的新 attempt，绝不覆盖旧文件；
    - 未知/损坏/摘要不符的历史一律抛 ``ComparisonError``（exit 2）。

    资源时钟（R1-07）在协调器侧测量：``wrapper_wall_s`` 从 spawn 前到
    ``run_episode_subprocess`` 返回后的单调时钟差；``resource_complete`` 只在
    未超时/未中断/退出码 0 且完成时刻不晚于 deadline 时为 True；即使超出
    deadline，completion 与 case 记录仍然保留。

    Args:
        manifest: 已加载 manifest（允许带内部注入键）。
        cases: 要处理的 case 文档（可含 ``_retry_note`` 私有键）。
        output_dir: 实验输出根目录。
        worker_script: worker 入口脚本路径。
        run_record: run.json 记录（新建或从磁盘恢复的副本）。
        cancel_event: 可选外部取消事件；缺省使用进程注册表的取消事件。

    Returns:
        更新后的 run 记录（状态为 completed/failed/interrupted）。
    """
    body = _public_manifest(manifest)
    if not cases:
        raise ComparisonError("run_cases 至少需要一个 case", exit_code=2)
    episode_process = _load_episode_process()
    protocol = load_protocol(body, project_root=PROJECT_ROOT)
    budget_s = float(protocol.timeout_s)
    output = Path(output_dir)
    worker_path = Path(worker_script)
    env, thread_env, pythonpath = _build_worker_environment(PROJECT_ROOT)
    registry = episode_process.ProcessRegistry()
    effective_cancel = (
        cancel_event if cancel_event is not None else registry.cancel_event
    )
    _ensure_run_record_defaults(
        run_record, thread_env=thread_env, pythonpath=pythonpath
    )
    output.mkdir(parents=True, exist_ok=True)
    counts = run_record["counts"]

    try:
        for case in cases:
            case_id = _require_str(case.get("case_id"), name="case.case_id")
            try:
                contract.validate_case_document(case)
            except contract.ContractError as exc:
                raise ComparisonError(
                    f"case 文档无效（{case_id}）：{exc}", exit_code=2
                ) from exc
            retry_note_raw = case.get("_retry_note")
            retry_note = (
                _validate_retry_note(retry_note_raw)
                if retry_note_raw is not None
                else None
            )
            case_dir = output / "cases" / case_id
            attempts = _existing_attempts(case_dir)
            run_evidence_map = evidence.evaluate_run_record_evidence(run_record)
            summaries = [
                _scan_attempt(
                    attempt_dir,
                    case,
                    run_evidence=run_evidence_map.get(
                        (case_id, _attempt_number(attempt_dir))
                    ),
                )
                for attempt_dir in attempts
            ]

            if retry_note is not None:
                if not attempts:
                    raise ComparisonError(
                        f"case {case_id!r} 没有历史 attempt，不能重试", exit_code=2
                    )
                latest_attempt_id = max(
                    summary["attempt_id"] for summary in summaries
                )
                if retry_note["retry_of"] != latest_attempt_id:
                    raise ComparisonError(
                        f"--retry-case 的 retry_of={retry_note['retry_of']} 与历史"
                        f"最大 attempt_id={latest_attempt_id} 不一致",
                        exit_code=2,
                    )
                next_attempt_id = latest_attempt_id + 1
            elif summaries:
                latest = summaries[-1]
                run_record["cases"].append(
                    _case_record(
                        case_id=case_id,
                        attempt_id=latest["attempt_id"],
                        attempt_dir=attempts[-1],
                        status="skipped_resumed",
                        previous_status=str(latest["status"]),
                        completion_sha256=latest.get("completion_sha256"),
                        budget_s=budget_s,
                        parent_thread_env=thread_env,
                        python_executable=sys.executable,
                    )
                )
                counts["skipped_resumed"] = int(counts["skipped_resumed"]) + 1
                _write_run_record(output, run_record)
                continue
            else:
                next_attempt_id = 0

            attempt_dir = case_dir / f"attempt-{next_attempt_id:04d}"
            if attempt_dir.exists():
                raise ComparisonError(
                    f"attempt 目录已存在，拒绝覆盖：{attempt_dir}", exit_code=2
                )
            attempt_dir.mkdir(parents=True)
            atomic_write_json(
                attempt_dir / "case.json", _case_document_for_write(case)
            )

            t0 = time.monotonic()
            deadline = t0 + budget_s
            command = _worker_command(
                worker_path, attempt_dir / "case.json", attempt_dir, deadline
            )
            outcome = episode_process.run_episode_subprocess(
                command,
                cwd=PROJECT_ROOT,
                env=env,
                timeout_s=budget_s,
                stdout_path=attempt_dir / "stdout.log",
                stderr_path=attempt_dir / "stderr.log",
                registry=registry,
                attempt_dir=attempt_dir,
                cancel_event=effective_cancel,
            )
            wrapper_finished = time.monotonic()
            wrapper_wall_s = wrapper_finished - t0
            wrapper_finished_utc = _utc_from_epoch(time.time())
            resource_complete = (
                (not outcome.timed_out)
                and (not outcome.interrupted)
                and outcome.exit_code == 0
                and wrapper_finished <= deadline
            )
            process_record = _read_process_record(attempt_dir)
            failure_reason = _new_run_failure_reason(
                outcome, process_record, budget_s=budget_s
            )
            run_evidence = _attempt_run_evidence(
                case_id=case_id,
                attempt_id=next_attempt_id,
                outcome=outcome,
                budget_s=budget_s,
                resource_complete=resource_complete,
                wrapper_wall_s=wrapper_wall_s,
                wrapper_finished_utc=wrapper_finished_utc,
            )
            completion_path = attempt_dir / "completion.json"
            completion: dict[str, Any] | None = None
            completion_error: ComparisonError | None = None
            engineering_error: ComparisonError | None = None
            if completion_path.is_file():
                # 无论父进程退出码如何，只要 worker 留下了 completion，就核验
                # completion 证据与父进程严格终态，并保留其终态
                # （timeout/error/interrupted 不得丢弃；证据缺陷才 exit 3）。
                try:
                    completion = _validate_attempt_evidence(
                        attempt_dir, case, run_evidence=run_evidence
                    )
                except ComparisonError as exc:
                    completion_error = exc
                    if failure_reason is None:
                        failure_reason = str(exc)
                else:
                    if failure_reason is None and completion["status"] != "completed":
                        failure_reason = (
                            f"worker 终态为 {completion['status']!r}："
                            f"{completion.get('error') or completion.get('failure_reason') or '无详情'}"
                        )
            elif failure_reason is None:
                # R2-03：父进程链路看似正常（exit 0、未超时、未中断）却没有
                # completion.json，属于工程异常——绝不能记 completed。必须先
                # 落盘 attempt_error 与 failed 记录（保留 process 证据），再抛出
                # exit 3 停止调度，不启动后续 case。
                failure_reason = "worker 未写 completion.json（exit 0，属工程异常）"
                engineering_error = ComparisonError(
                    f"worker 未写 completion.json：{attempt_dir}（exit 0，属工程异常）",
                    exit_code=3,
                )
            completion_sha256 = (
                sha256_file(completion_path) if completion_path.is_file() else None
            )
            attempt_note = _deep_json_copy(retry_note) if retry_note is not None else None

            if failure_reason is None:
                run_record["cases"].append(
                    _case_record(
                        case_id=case_id,
                        attempt_id=next_attempt_id,
                        attempt_dir=attempt_dir,
                        status="completed",
                        started_utc=outcome.started_utc,
                        finished_utc=outcome.finished_utc,
                        wrapper_wall_s=wrapper_wall_s,
                        wrapper_finished_utc=wrapper_finished_utc,
                        resource_complete=resource_complete,
                        budget_s=budget_s,
                        worker_exit_code=outcome.exit_code,
                        worker_timed_out=outcome.timed_out,
                        worker_interrupted=outcome.interrupted,
                        completion_sha256=completion_sha256,
                        parent_thread_env=thread_env,
                        python_executable=sys.executable,
                        attempt_note=attempt_note,
                    )
                )
                counts["completed"] = int(counts["completed"]) + 1
                _write_run_record(output, run_record)
                continue

            if completion is None:
                # 无有效 completion（文件缺失或校验失败）时写 attempt_error，
                # 保留 process 证据；校验失败时 error 记录校验错误本身。
                _write_attempt_error(
                    attempt_dir,
                    case_id=case_id,
                    attempt_id=next_attempt_id,
                    error=str(
                        completion_error or engineering_error or failure_reason
                    ),
                    process_record=process_record,
                )
            failure_status = (
                completion["status"]
                if completion is not None
                and completion["status"] in TERMINAL_SKIPPABLE_STATUSES
                else "failed"
            )
            run_record["cases"].append(
                _case_record(
                    case_id=case_id,
                    attempt_id=next_attempt_id,
                    attempt_dir=attempt_dir,
                    status=str(failure_status),
                    started_utc=getattr(outcome, "started_utc", None),
                    finished_utc=getattr(outcome, "finished_utc", None),
                    wrapper_wall_s=wrapper_wall_s,
                    wrapper_finished_utc=wrapper_finished_utc,
                    resource_complete=resource_complete,
                    budget_s=budget_s,
                    worker_exit_code=getattr(outcome, "exit_code", None),
                    worker_timed_out=getattr(outcome, "timed_out", None),
                    worker_interrupted=getattr(outcome, "interrupted", None),
                    completion_sha256=completion_sha256,
                    parent_thread_env=thread_env,
                    python_executable=sys.executable,
                    failure_reason=str(failure_reason),
                    attempt_note=attempt_note,
                )
            )
            counts["failed"] = int(counts["failed"]) + 1
            run_record["status"] = "failed"
            run_record["failed_case"] = case_id
            run_record["failure_reason"] = str(failure_reason)
            run_record["finished_utc"] = _utc_now()
            _write_run_record(output, run_record)
            if completion_error is not None:
                # 全新 attempt 的 completion 证据损坏属于工程异常（exit 3）；
                # 历史 attempt 的身份/摘要冲突在恢复预检阶段已按 exit 2 处理。
                # 失败记录与 attempt_error 已在上方落盘，随后立即停止调度。
                raise ComparisonError(
                    f"worker completion 证据不可核验：{completion_error}",
                    exit_code=3,
                ) from completion_error
            if engineering_error is not None:
                # exit 0 却没有 completion.json 同属工程异常：证据已落盘，
                # 立即以 exit 3 停止，不启动后续 case。
                raise engineering_error
            return run_record
    except KeyboardInterrupt:
        registry.cancel()
        registry.terminate_all()
        run_record["status"] = "interrupted"
        run_record["finished_utc"] = _utc_now()
        _write_run_record(output, run_record)
        raise

    # 汇总本次处理过的 case 的最新有效终态，决定整体状态。
    latest_status: dict[str, str] = {}
    for entry in run_record["cases"]:
        entry_status = str(entry.get("status"))
        if entry_status == "skipped_resumed":
            entry_status = str(entry.get("previous_status") or "error")
        latest_status[str(entry["case_id"])] = entry_status
    processed_ids = [str(case["case_id"]) for case in cases]
    failed_cases = [
        case_id for case_id in processed_ids if latest_status.get(case_id) != "completed"
    ]
    if failed_cases:
        run_record["status"] = "failed"
        run_record["failed_case"] = failed_cases[0]
        run_record["failed_cases"] = failed_cases
        run_record["failure_reason"] = (
            f"存在非 completed 终态的 case：{failed_cases}"
        )
    else:
        run_record["status"] = "completed"
        run_record.pop("failed_case", None)
        run_record.pop("failed_cases", None)
        run_record.pop("failure_reason", None)
    run_record["finished_utc"] = _utc_now()
    _write_run_record(output, run_record)
    return run_record


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """构造命令行解析器（保持冻结 CLI）。"""
    parser = argparse.ArgumentParser(
        description="R1D timing 对照 pilot（B1）协调器：展开冻结清单并串行调度 worker。",
    )
    parser.add_argument(
        "--manifest",
        default=DEFAULT_MANIFEST_PATH,
        help=f"冻结 manifest 路径（默认 {DEFAULT_MANIFEST_PATH}）",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=f"输出根目录（默认 PROJECT_ROOT/{DEFAULT_OUTPUT_ROOT}）",
    )
    parser.add_argument(
        "--phase",
        default="pilot",
        choices=("pilot", "smoke"),
        help="实验阶段；当前只支持 pilot",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--plan-only", action="store_true", help="只展开清单并写 expansion.json"
    )
    mode_group.add_argument(
        "--run", action="store_true", help="实际串行运行/恢复 8 个 case"
    )
    parser.add_argument(
        "--retry-case", default=None, metavar="CASE_ID", help="只重试指定 case（追加新 attempt）"
    )
    parser.add_argument("--retry-reason", default=None, help="重试原因（与 --retry-case 同时给出）")
    return parser


def _resolve_manifest_path(raw: str | None) -> Path:
    """解析 manifest 路径：相对路径按仓库根解析。"""
    text = DEFAULT_MANIFEST_PATH if raw is None else raw
    return _as_project_path(text, PROJECT_ROOT)


def _resolve_output_dir(raw: str | None, manifest: Mapping[str, Any]) -> Path:
    """解析输出根目录：显式值优先，否则 PROJECT_ROOT + manifest.output_root。"""
    if raw is not None and raw != "":
        candidate = Path(raw)
        return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate
    return PROJECT_ROOT / _require_str(manifest["output_root"], name="manifest.output_root")


def _select_case(cases: Sequence[Mapping[str, Any]], case_id: str) -> dict[str, Any]:
    """按 case_id 选择唯一 case（返回副本，避免调用方意外改动展开结果）。"""
    for case in cases:
        if case.get("case_id") == case_id:
            return dict(case)
    raise ComparisonError(f"--retry-case 指定的 case 不存在：{case_id}")


def _main(args: argparse.Namespace) -> int:
    """执行 plan-only 或 --run 主流程（先只读预检，后写文件）。"""
    if args.phase != "pilot":
        raise ComparisonError(f"当前仅支持 --phase pilot，收到：{args.phase!r}")
    manifest_path = _resolve_manifest_path(args.manifest)
    manifest = load_manifest(manifest_path)
    if manifest["phase"] != "pilot":
        raise ComparisonError(f"manifest.phase 必须为 pilot，实际为 {manifest['phase']!r}")
    if manifest["phase"] != args.phase:
        raise ComparisonError(
            f"--phase 与 manifest.phase 不一致：cli={args.phase!r} manifest={manifest['phase']!r}"
        )
    manifest_relative = _relative_posix(manifest_path, PROJECT_ROOT)
    manifest_sha256 = sha256_file(manifest_path)
    enriched = dict(manifest)
    enriched["_manifest_path"] = manifest_relative
    enriched["_manifest_sha256"] = manifest_sha256

    # 只读构建：协议校验 + 科学身份展开 + pair 分组。
    cases = build_cases(manifest, project_root=PROJECT_ROOT)
    pairs = build_pairs(cases)
    output_dir = _resolve_output_dir(args.output_dir, manifest)
    repo_commit = _repo_commit(PROJECT_ROOT)

    # 恢复预检必须在任何写操作之前完成（冲突时零写入退出）。
    preflight = _preflight_output(
        output_dir,
        cases=cases,
        pairs=pairs,
        manifest=manifest,
        manifest_path=manifest_relative,
        manifest_sha256=manifest_sha256,
    )

    # 重试参数校验同样只读（在写 expansion 之前）。
    retry_case: dict[str, Any] | None = None
    if not args.run and (args.retry_case is not None or args.retry_reason is not None):
        raise ComparisonError("--retry-case/--retry-reason 只能与 --run 一起使用")
    if args.run:
        if args.retry_reason is not None and args.retry_case is None:
            raise ComparisonError("--retry-reason 只能与 --retry-case 一起使用")
        if args.retry_case is not None:
            retry_reason = (args.retry_reason or "").strip()
            if not retry_reason:
                raise ComparisonError("--retry-case 必须同时给出非空的 --retry-reason")
            retry_case = _select_case(cases, str(args.retry_case))
            attempts = _existing_attempts(output_dir / "cases" / retry_case["case_id"])
            if not attempts:
                raise ComparisonError(
                    f"--retry-case 指定的 case 尚无 attempt：{retry_case['case_id']}"
                )
            retry_case["_retry_note"] = {
                "reason": retry_reason,
                "retry_of": max(_attempt_number(path) for path in attempts),
                "utc": _utc_now(),
            }

    expansion = write_expansion(output_dir, enriched, cases, pairs)

    if not args.run:
        print(
            json.dumps(
                {
                    "ok": True,
                    "status": "plan_only",
                    "case_count": len(cases),
                    "pair_count": len(pairs),
                    "case_ids": [case["case_id"] for case in cases],
                    "output_root": str(output_dir),
                },
                ensure_ascii=False,
            )
        )
        return 0

    expansion_sha256 = _expansion_sha256(expansion)
    if preflight["run"] is not None:
        # 恢复：保留首次 started_utc 与全部 case 历史，只追加 resume 元信息。
        run_record = dict(_deep_json_copy(preflight["run"]))
        run_record["resume_count"] = int(run_record.get("resume_count") or 0) + 1
        run_record["resumed_utc"] = _utc_now()
    else:
        run_record = build_run_record(
            enriched,
            expansion_sha256=expansion_sha256,
            repo_commit=repo_commit,
        )
        run_record["manifest_path"] = manifest_relative
        run_record["manifest_sha256"] = manifest_sha256

    if retry_case is not None:
        run_cases_list: list[Mapping[str, Any]] = [retry_case]
    else:
        run_cases_list = list(cases)

    worker_script = _as_project_path(
        _require_str(manifest["worker_script"], name="manifest.worker_script"),
        PROJECT_ROOT,
    )
    record = run_cases(
        enriched,
        run_cases_list,
        output_dir=output_dir,
        worker_script=worker_script,
        run_record=run_record,
    )
    if record.get("status") == "completed":
        return 0
    return 3


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口；返回 0 成功、2 输入/身份冲突、3 工程/产物失败、1 未预期异常。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        return _main(args)
    except ComparisonError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        raise
    except _UNEXPECTED_EXCEPTIONS as exc:  # 未预期异常统一返回 1
        print(f"未预期异常：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
