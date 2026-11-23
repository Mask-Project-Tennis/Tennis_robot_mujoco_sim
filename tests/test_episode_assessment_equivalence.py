"""H2：当前分支 legacy_v1 纯评分 oracle（对照冻结 e8416ef 实现）。

本文件是 B1/S2 历史验证迁移后的 **H2 层**测试（plan §8）：不再比较“整回合
逐位等价”，也不再跑真实 MuJoCo 回合；改为用**固定、序列化的原始评分证据**
输入，在两个只读 root 的子进程里分别调用同一组纯评分入口：

- 历史 root：``EPISODE_ASSESSMENT_LEGACY_BASE`` 指向
  ``.worktrees/r1d-sim-integrity-history``，其 ``HEAD`` 必须精确等于
  ``e8416ef05e24a6757bbf778615ed07c17c79134f``（冻结旧实现）。
- 当前 root：本 worktree（最终分支当前实现；S2 阶段两者同源，B3/B5 之后
  才真正拉开差分）。

比较策略（contracts.md S6）：

- **共享 legacy 字段严格逐字段比较**：``evaluate_evidence`` / ``contact_success``
  / ``evaluate_unreachable`` 的全部输出（含 ``safety`` 每个键、异常类型与消息）
  逐位对照；float 用 IEEE-754 位模式，bool/int/float 不互认，绝不忽略整个
  ``safety`` 字典。
- **新增版本元数据只能显式逐路径登记**：当前实现多出的字段必须命中
  ``_ADDITIVE_NEW_METADATA``（S2 为空；B5 才可能按合同登记）并逐个校验值；
  未登记的额外路径直接 fail。
- **缺环境 / 错基点 / 模块解析错误一律 fail，不 skip**：环境缺失、空白、
  不存在、缺仓库标记、与当前 worktree 相同、HEAD/status/源码 SHA 不符、
  子进程 import 到其他副本，全部 ``pytest.fail``。

H1（历史完整回合 oracle，原 8+1 真实回合合同）不再由本文件承担，而是由
history checkout 内的**原封不动**文件执行，命令（cwd 必须是 history）：

    EPISODE_ASSESSMENT_PHASE=E3 \\
    EPISODE_ASSESSMENT_BASE=<ROOT>/.worktrees/r1d-sim-integrity-base-e3 \\
    <PY> -m pytest -q \\
        tests/test_episode_assessment_equivalence.py \\
        tests/test_episode_assessment_baseline_contract.py

旧 nodeid → H1/H2/H3 归属表（本文件历史版本的 4 个测试函数）：

- ``test_missing_base_env_fails_not_skips`` → H2
  ``test_missing_legacy_base_env_fails_not_skips``（新环境变量；旧
  ``EPISODE_ASSESSMENT_BASE`` 明确不认，负例见
  ``test_old_base_env_var_is_not_accepted``）。
- ``test_fixture_parent_vs_new`` → H2 主测试
  ``test_legacy_scoring_parent_vs_new``（纯评分 eval 5 组 + facade 补充输出 +
  R1-01 边界语义）；旧 recovery 3 组的差分职责由 H3
  ``tests/test_episode_assessment_current_behavior.py`` 承接（当前行为语义与
  确定性），evaluate_episode 包装层由 H1 原文件与既有
  ``tests/test_episode_assessment_evidence.py`` 承接。
- ``test_fixture_runner_deterministic_on_new_root`` → H3
  ``test_current_scoring_is_deterministic_across_children``（当前 root 两次子进程逐位一致）。
- ``test_real_round_parent_vs_new`` → **仅 H1**：原 8+1 真实回合合同保留在
  history checkout 原文件中执行，当前分支按 plan §8 删除该整回合等价合同。

运行（cwd=实现 worktree，``$PY`` 为 conda 环境解释器）：

    EPISODE_ASSESSMENT_LEGACY_BASE=<ROOT>/.worktrees/r1d-sim-integrity-history \\
    PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -q \\
        tests/test_episode_assessment_equivalence.py \\
        tests/test_episode_assessment_baseline_contract.py

本文件同时是子进程脚本（``--run-legacy-scoring``），子进程 ``cwd=root``、
``PYTHONPATH=root``（覆盖而非追加），保证 ``src`` 解析到目标 checkout；
运行前后校验 ``git status --porcelain --untracked-files=all`` 与 ``HEAD``
不变（历史 checkout 只读）。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import struct
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# 常量（内嵌；主进程不导入 src/，root 只由子进程解析）
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TEST_FILE = Path(__file__).resolve()

# H2 环境变量：只认显式 legacy 基点；旧 EPISODE_ASSESSMENT_BASE 已废弃。
_LEGACY_BASE_ENV_VAR = "EPISODE_ASSESSMENT_LEGACY_BASE"
_OLD_BASE_ENV_VAR = "EPISODE_ASSESSMENT_BASE"
_REPO_MARKER = "src/sim/v12_episode.py"

# 冻结旧实现身份：HEAD 与两个评分路径关键源码 SHA256（B1 报告基线核验值）。
_LEGACY_HEAD = "e8416ef05e24a6757bbf778615ed07c17c79134f"
_LEGACY_EXECUTION_SHA = (
    "ea42c9d816c030f7b2fee409e72df901d698b3abc11c855267399f90b49ea3ab"
)
_LEGACY_EVALUATION_SHA = (
    "4fe09548811d829c365d6519f8cb51638aa76f1d858dcbe45f0134f2fd4653c9"
)
_LEGACY_REL_FILES: dict[str, str] = {
    "execution": "src/sim/episode/execution.py",
    "evaluation": "src/sim/episode/evaluation.py",
}

# 子进程内必须来自目标 root 的模块（防安装副本 / 错误 root 假通过）。
_LEGACY_SCORING_MODULES: tuple[str, ...] = (
    "src.sim.episode.evaluation",
    "src.sim.episode.evaluation_protocol",
    "src.sim.episode.assessment.records",
    "src.sim.episode.assessment.scoring",
    "src.sim.episode.assessment.evidence",
)

# 显式展开未跟踪文件：只写 status --porcelain 会被仓库级
# status.showUntrackedFiles 配置隐藏未跟踪源码。
_GIT_STATUS_ARGS: tuple[str, ...] = (
    "status",
    "--porcelain",
    "--untracked-files=all",
)

_SCORING_OUTPUT_SCHEMA = "s2_legacy_scoring_output_v1"

# 纯评分 fixture 组（eval 5 组；recovery 3 组由 H3 复用同一构造器）。
_SCORING_FIXTURE_KEYS: tuple[str, ...] = (
    "eval_success_full",
    "eval_no_contact",
    "eval_main_safety_stop",
    "eval_nonfinite",
    "eval_contact_boundaries",
)
_RECOVERY_FIXTURE_KEYS: tuple[str, ...] = (
    "recovery_safety_reject",
    "recovery_execute_exception",
    "recovery_torque_hold",
)
_EVAL_NONFINITE_CASES: tuple[str, ...] = ("tcp_nan", "tau_overflow")

# R1-01 边界 fixture：contact_events 显式 None / 缺失键 / NaN / Inf 的逐 case 名称。
_BOUNDARY_CASE_NAMES: tuple[str, ...] = (
    "none_time_nonphysical",
    "none_time_physical_nonface",
    "none_time_physical_face",
    "none_face_speed_physical_face",
    "missing_fields_physical_face",
    "missing_time_physical_face",
    "nan_time_physical_face",
    "inf_time_physical_face",
    "inf_face_speed_physical_face",
    "nan_distance_physical_face",
    "none_distance_physical_face",
    "none_nonphysical_then_valid",
)

# fixture 输入数组维度（R1D 单臂 7 DOF）。
NQ = 7
NU = 7
DT = 0.005

# 非有限值的 fixture 传输 token（与 s0 goldens 编码约定一致）。
_NONFINITE_TOKENS: dict[str, float] = {
    "NaN": math.nan,
    "Infinity": math.inf,
    "-Infinity": -math.inf,
}

# 默认评价协议 13 字段（与 EvaluationProtocol() 默认值一致）。
_DEFAULT_PROTOCOL: dict[str, Any] = {
    "protocol_version": "v1",
    "total_steps": 500,
    "min_post_contact_steps": 100,
    "contact_deadline_step": 400,
    "settle_window_steps": 20,
    "qdot_limit_rad_s": 0.5,
    "qdot_ratio_limit": 0.1,
    "tcp_limit_m_s": 0.1,
    "k_hit_remaining": 99,
    "timeout_s": 900.0,
    "contact_min_face_speed_m_s": 0.3,
    "recovery_hold": True,
    "legacy_post_hit_hold_steps": 20,
}

_MAX_COLLECTED_DIFFS = 200
_MAX_REPORTED_DIFFS = 20
_SCORING_TIMEOUT_S = 600

# 固定 fixture 输入字节的 SHA256（由 _serialize_fixtures(_build_scoring_fixtures())
# 生成；实现期钉死。任何 fixture 内容变化都必须显式更新此常量并说明理由）。
_SCORING_FIXTURE_SHA256 = (
    "919b2eb87bfc6f4d19da80726591df7884eb929161a9b6e4312ec487508b1acc"
)

# B5 新增版本元数据的显式白名单：路径 → 值校验器。S2 阶段必须为空；
# 只允许按“逐路径 + 显式校验”放行，禁止忽略整个 safety 字典。
_ADDITIVE_NEW_METADATA: dict[str, Callable[[Any], bool]] = {}


# ---------------------------------------------------------------------------
# 环境门禁：EPISODE_ASSESSMENT_LEGACY_BASE 缺失/无效一律 fail，不 skip
# ---------------------------------------------------------------------------


def _require_legacy_base_root() -> Path:
    """读取并校验冻结历史 checkout 的绝对路径；任何无效都 pytest.fail。

    只认 ``EPISODE_ASSESSMENT_LEGACY_BASE``。旧变量
    ``EPISODE_ASSESSMENT_BASE`` 曾用于 H1 父基点，H2 不再接受（避免把
    E3 父基点误当 legacy oracle）。

    Returns:
        已解析的历史 checkout 绝对路径。

    Raises:
        pytest.fail.Exception: 未设置、空白、不存在、缺仓库标记或与当前
            worktree 相同。异常类型即 ``pytest.fail``，测试绝不会被跳过。
    """
    raw = os.environ.get(_LEGACY_BASE_ENV_VAR)
    old_raw = os.environ.get(_OLD_BASE_ENV_VAR)
    if raw is None or not raw.strip():
        if old_raw is not None and old_raw.strip():
            pytest.fail(
                f"{_OLD_BASE_ENV_VAR}={old_raw!r} 是 H1 父基点旧变量，H2 legacy "
                f"纯评分 oracle 只认 {_LEGACY_BASE_ENV_VAR}；请设置 "
                f"{_LEGACY_BASE_ENV_VAR}=<history checkout>。本测试不得 skip。",
                pytrace=False,
            )
        pytest.fail(
            f"必须设置环境变量 {_LEGACY_BASE_ENV_VAR} 为冻结历史 checkout 的绝对"
            "路径（例如 <ROOT>/.worktrees/r1d-sim-integrity-history）；"
            "本测试不得 skip。",
            pytrace=False,
        )
    candidate = Path(raw.strip()).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError as exc:  # pragma: no cover - 仅在极端文件系统下触发
        pytest.fail(
            f"{_LEGACY_BASE_ENV_VAR}={raw!r} 无法解析为路径：{exc}；"
            "本测试不得 skip。",
            pytrace=False,
        )
    if not resolved.is_dir():
        pytest.fail(
            f"{_LEGACY_BASE_ENV_VAR}={raw!r} 不是已存在目录；本测试不得 skip。",
            pytrace=False,
        )
    if not (resolved / _REPO_MARKER).is_file():
        pytest.fail(
            f"{_LEGACY_BASE_ENV_VAR}={raw!r} 缺少仓库标记 {_REPO_MARKER}，"
            "不是有效的 checkout；本测试不得 skip。",
            pytrace=False,
        )
    if resolved == _REPO_ROOT.resolve():
        pytest.fail(
            f"{_LEGACY_BASE_ENV_VAR} 与当前 worktree 相同（{resolved}），"
            "legacy 差分无意义；请指向冻结历史 checkout。",
            pytrace=False,
        )
    return resolved


# ---------------------------------------------------------------------------
# git 只读守卫与冻结身份校验
# ---------------------------------------------------------------------------


def _git(root: Path, *args: str) -> str | None:
    """执行只读 git 命令并返回去尾 blank 的 stdout；失败返回 None。"""
    completed = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        return None
    return completed.stdout.strip()


def _git_snapshot(root: Path) -> tuple[str | None, str | None]:
    """返回 (HEAD, 完整展开未跟踪文件的 status) 快照；失败为 None。"""
    return (_git(root, "rev-parse", "HEAD"), _git(root, *_GIT_STATUS_ARGS))


def _assert_clean_root_status(root: Path, label: str) -> None:
    """断言 root 工作区干净（必须用 --untracked-files=all 完整展开）。"""
    status = _git(root, *_GIT_STATUS_ARGS)
    if status is None:
        pytest.fail(
            f"{label} 无法读取 {root} 的 git 状态"
            f"（git status --porcelain --untracked-files=all）；"
            "本测试不得 skip。",
            pytrace=False,
        )
    if status:
        shown = "\n".join(status.splitlines()[:20])
        pytest.fail(
            f"{label} 必须为干净基线：{root} 的工作区有未提交改动：\n{shown}\n"
            "（检查命令：git status --porcelain --untracked-files=all；"
            "即使仓库配置 status.showUntrackedFiles=no 也不得隐藏未跟踪文件）\n"
            "历史 checkout 只读；禁止在其上写盘。",
            pytrace=False,
        )


def _assert_legacy_base_identity(root: Path) -> None:
    """校验历史基线身份：干净 status、钉死 HEAD 与 execution/evaluation SHA。

    Args:
        root: ``_require_legacy_base_root()`` 返回的历史 checkout。

    Raises:
        pytest.fail.Exception: 缺仓库标记、status 不可读/不干净、HEAD 不符、
            execution.py 或 evaluation.py SHA 不符。全部 fail，绝不 skip。
    """
    root = root.resolve()
    if not (root / _REPO_MARKER).is_file():
        pytest.fail(
            f"历史基点 {root} 缺少仓库标记 {_REPO_MARKER}；本测试不得 skip。",
            pytrace=False,
        )
    _assert_clean_root_status(root, "历史基点 checkout")
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        pytest.fail(
            f"历史基点 {root} 无法读取 HEAD；本测试不得 skip。", pytrace=False
        )
    if head != _LEGACY_HEAD:
        pytest.fail(
            f"历史基点 HEAD 不符：期望 {_LEGACY_HEAD}（冻结 e8416ef），"
            f"实际 {head}；EPISODE_ASSESSMENT_LEGACY_BASE 必须指向 "
            ".worktrees/r1d-sim-integrity-history。",
            pytrace=False,
        )
    execution_sha = _sha256_file(root / _LEGACY_REL_FILES["execution"])
    if execution_sha != _LEGACY_EXECUTION_SHA:
        pytest.fail(
            "历史基点 execution.py SHA 不符：期望 "
            f"{_LEGACY_EXECUTION_SHA}，实际 {execution_sha}；历史 checkout "
            "源码被改动或基点错误。",
            pytrace=False,
        )
    evaluation_sha = _sha256_file(root / _LEGACY_REL_FILES["evaluation"])
    if evaluation_sha != _LEGACY_EVALUATION_SHA:
        pytest.fail(
            "历史基点 evaluation.py SHA 不符：期望 "
            f"{_LEGACY_EVALUATION_SHA}，实际 {evaluation_sha}；历史 checkout "
            "源码被改动或基点错误。",
            pytrace=False,
        )


def _assert_git_snapshot_unchanged(
    root: Path,
    snapshot: tuple[str | None, str | None],
    label: str,
) -> None:
    """断言 root 的 HEAD 与工作区状态自快照以来未变化。"""
    after = _git_snapshot(root)
    if after != snapshot:
        pytest.fail(
            f"{label} 的 git 状态在测试期间发生变化（禁止写盘）："
            f"之前={snapshot!r} 之后={after!r}",
            pytrace=False,
        )


# ---------------------------------------------------------------------------
# SHA256 / 模块来源守卫
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    """返回字节串的 SHA256 十六进制摘要。"""
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    """返回 UTF-8 文本的 SHA256 十六进制摘要。"""
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str | None:
    """返回文件 SHA256；文件不存在或不可读时返回 None。"""
    try:
        return _sha256_bytes(path.read_bytes())
    except OSError:
        return None


def _module_records(
    root: Path,
    module_names: Sequence[str],
) -> dict[str, dict[str, str]]:
    """导入模块并记录文件相对路径与 SHA256；来源必须在 root 内。

    Args:
        root: 目标 checkout 根目录。
        module_names: 需审计的模块名序列。

    Returns:
        模块名 → {"file": root 相对路径, "sha256": 摘要}。

    Raises:
        RuntimeError: 模块文件不在 root 下（解析到了其他副本）或不可读。
    """
    root = root.resolve()
    records: dict[str, dict[str, str]] = {}
    for name in module_names:
        module = importlib.import_module(name)
        module_file = Path(str(getattr(module, "__file__", ""))).resolve()
        if not module_file.is_file() or not module_file.is_relative_to(root):
            raise RuntimeError(
                f"模块 {name} 来自 {module_file}，不在目标 root {root} 下"
            )
        module_sha = _sha256_file(module_file)
        if module_sha is None:  # pragma: no cover - 已确认文件存在
            raise RuntimeError(f"模块 {name} 文件不可读：{module_file}")
        records[name] = {
            "file": module_file.relative_to(root).as_posix(),
            "sha256": module_sha,
        }
    return records


def _validate_module_records(
    root: Path,
    records: Any,
    expected_names: Sequence[str],
    label: str,
) -> None:
    """校验子进程记录的模块来源与 SHA256（防安装副本/错误 root 假通过）。"""
    root = root.resolve()
    if not isinstance(records, dict) or set(records) != set(expected_names):
        pytest.fail(
            f"{label} 模块记录非法：期望 {sorted(expected_names)}，"
            f"实际 {sorted(records) if isinstance(records, dict) else records!r}",
            pytrace=False,
        )
    for name in expected_names:
        record = records[name]
        relative = Path(str(record.get("file", "")))
        file_path = (root / relative).resolve()
        if not file_path.is_relative_to(root) or not file_path.is_file():
            pytest.fail(
                f"{label} 模块 {name} 文件不来自 root：{file_path}",
                pytrace=False,
            )
        actual = _sha256_file(file_path)
        if actual != record.get("sha256"):
            pytest.fail(
                f"{label} 模块 {name} SHA256 记录自相矛盾：记录="
                f"{record.get('sha256')} 实际={actual}",
                pytrace=False,
            )


# ---------------------------------------------------------------------------
# JSON / 非有限值 / 严格比较工具
# ---------------------------------------------------------------------------


def _jsonable(value: Any) -> Any:
    """把结果对象递归转换为可 JSON 传输的纯 Python 值。"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    return str(value)


def _strict_json_record(payload: Any) -> dict[str, Any]:
    """尝试严格 JSON 序列化（allow_nan=False），返回成功/失败记录。"""
    try:
        json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": True, "error": None}


def _nonfinite_paths(payload: Any, prefix: str = "") -> list[str]:
    """递归收集 NaN/Inf 的路径列表（用于防假通过与失败定位）。"""
    paths: list[str] = []

    def _walk(value: Any, path: str) -> None:
        if isinstance(value, dict):
            for key, item in value.items():
                _walk(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                _walk(item, f"{path}[{index}]")
        elif isinstance(value, float) and not math.isfinite(value):
            paths.append(path or "<root>")

    _walk(payload, prefix)
    return paths


def _float_bits(value: float) -> bytes:
    """返回 float 的 IEEE-754 big-endian 位模式（区分 -0.0 与 NaN 载荷）。"""
    return struct.pack("!d", float(value))


def _describe_value(value: Any) -> str:
    """把值压缩成用于失败信息的短描述。"""
    if isinstance(value, float):
        return f"float({value!r}, bits={_float_bits(value).hex()})"
    if isinstance(value, (str, bytes)):
        text = repr(value)
        return text if len(text) <= 80 else text[:77] + "..."
    if isinstance(value, (bool, int)) or value is None:
        return repr(value)
    return f"<{type(value).__name__}>"


def _append_diff(
    diffs: list[str],
    path: str,
    left: Any,
    right: Any,
    reason: str,
) -> None:
    """记录一条差异直到达到收集上限。"""
    if len(diffs) >= _MAX_COLLECTED_DIFFS:
        return
    location = path or "<root>"
    diffs.append(
        f"{location}: {reason}；历史={_describe_value(left)} "
        f"当前={_describe_value(right)}"
    )


def _collect_shared_diffs(
    history: Any,
    current: Any,
    path: str,
    diffs: list[str],
) -> None:
    """递归比较“历史里存在”的字段；额外字段由 _collect_extra_paths 处理。"""
    if type(history) is not type(current):
        _append_diff(diffs, path, history, current, "类型不同")
        return
    if isinstance(history, float):
        if _float_bits(history) != _float_bits(current):
            _append_diff(diffs, path, history, current, "float 位模式不同")
        return
    if isinstance(history, dict):
        for key in sorted(history):
            child = f"{path}.{key}" if path else str(key)
            if key not in current:
                _append_diff(
                    diffs, child, history[key], "<缺失>", "当前实现缺少 legacy 字段"
                )
                continue
            _collect_shared_diffs(history[key], current[key], child, diffs)
        return
    if isinstance(history, (list, tuple)):
        if len(history) != len(current):
            _append_diff(
                diffs,
                path,
                history,
                current,
                f"长度不同（{len(history)} vs {len(current)}）",
            )
        for index in range(min(len(history), len(current))):
            _collect_shared_diffs(
                history[index], current[index], f"{path}[{index}]", diffs
            )
        return
    if history != current:
        _append_diff(diffs, path, history, current, "值不同")


def _collect_extra_paths(
    history: Any,
    current: Any,
    path: str,
    extras: list[str],
) -> None:
    """递归收集当前实现多出、历史里不存在的叶子路径。"""
    if not isinstance(history, dict) or not isinstance(current, dict):
        return
    for key in sorted(current):
        child = f"{path}.{key}" if path else str(key)
        if key not in history:
            extras.append(child)
            continue
        _collect_extra_paths(history[key], current[key], child, extras)


def _lookup_dotted(payload: Any, dotted: str) -> Any:
    """按点路径取字典值；路径缺失返回 ``_MISSING`` 哨兵。"""
    node = payload
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return _MISSING
        node = node[part]
    return node


class _Missing:
    """内部缺失值哨兵（区分“字段缺失”与显式 None）。"""

    def __repr__(self) -> str:
        return "<缺失>"


_MISSING = _Missing()


def _assert_legacy_fields_equal(history: Any, current: Any, label: str) -> None:
    """严格逐字段比较历史/当前输出；新字段仅可按显式白名单放行。

    Args:
        history: 冻结实现输出（JSON 原生 payload）。
        current: 当前实现输出。
        label: 失败信息前缀。

    Raises:
        pytest.fail.Exception: 共享字段存在任何差异（含类型/位模式/字典键缺失）、
            或当前出现了未登记白名单的额外字段、或白名单校验器拒绝该值。
    """
    diffs: list[str] = []
    _collect_shared_diffs(history, current, "", diffs)
    extras: list[str] = []
    _collect_extra_paths(history, current, "", extras)
    if diffs:
        shown = diffs[:_MAX_REPORTED_DIFFS]
        suffix = ""
        if len(diffs) > _MAX_REPORTED_DIFFS:
            suffix = (
                f"\n...（共收集 {len(diffs)} 条差异，仅显示前 "
                f"{_MAX_REPORTED_DIFFS} 条）"
            )
        pytest.fail(
            f"{label} 共享 legacy 字段与冻结实现不一致：\n"
            + "\n".join(shown)
            + suffix,
            pytrace=False,
        )
    unlisted = [path for path in extras if path not in _ADDITIVE_NEW_METADATA]
    if unlisted:
        shown = "\n".join(unlisted[:_MAX_REPORTED_DIFFS])
        suffix = ""
        if len(unlisted) > _MAX_REPORTED_DIFFS:
            suffix = f"\n...（共 {len(unlisted)} 条）"
        pytest.fail(
            f"{label} 出现未列入白名单的新字段（H2 禁止整体忽略 safety/未知字段）：\n"
            + shown
            + suffix,
            pytrace=False,
        )
    for path in extras:
        validator = _ADDITIVE_NEW_METADATA[path]
        value = _lookup_dotted(current, path)
        if not callable(validator):
            pytest.fail(
                f"{label} 白名单字段 {path} 的校验器不可调用：{validator!r}",
                pytrace=False,
            )
        try:
            accepted = bool(validator(value))
        except (TypeError, ValueError) as exc:
            pytest.fail(
                f"{label} 白名单字段 {path} 校验器抛错：{type(exc).__name__}: {exc}",
                pytrace=False,
            )
            return
        if not accepted:
            pytest.fail(
                f"{label} 白名单字段 {path} 值不符合显式校验："
                f"{_describe_value(value)}",
                pytrace=False,
            )


# ---------------------------------------------------------------------------
# fixture 输入编码（纯 NumPy；确定性公式逐字沿用 s0 goldens 构造）
# ---------------------------------------------------------------------------


def _encode_scalar_loose(value: Any) -> Any:
    """把标量编码为严格 JSON 安全形式（NaN/Inf 用字符串 token）。"""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    raise TypeError(f"loose 编码不支持的标量类型：{type(value)!r}")


def _encode_nested(value: Any) -> Any:
    """递归编码嵌套列表中的标量。"""
    if isinstance(value, list):
        return [_encode_nested(item) for item in value]
    return _encode_scalar_loose(value)


def _encode_loose_tree(value: Any) -> Any:
    """递归编码字典/列表里的非有限 float（输出严格 JSON 记录用）。"""
    if isinstance(value, dict):
        return {key: _encode_loose_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode_loose_tree(item) for item in value]
    if isinstance(value, float):
        return _encode_scalar_loose(value)
    return value


def _encode_array(values: Any) -> dict[str, Any]:
    """按 s0 goldens 约定编码 float64 数组：{shape, dtype, data}。"""
    array = np.ascontiguousarray(np.asarray(values, dtype=np.float64))
    return {
        "shape": list(array.shape),
        "dtype": "float64",
        "data": _encode_nested(array.tolist()),
    }


def _decode_scalar(value: Any) -> Any:
    """解码 loose 标量 token 为 float；其余原样返回。"""
    if isinstance(value, str) and value in _NONFINITE_TOKENS:
        return _NONFINITE_TOKENS[value]
    return value


def _decode_loose_tree(value: Any) -> Any:
    """递归解码 loose 编码的字典/列表/标量。"""
    if isinstance(value, list):
        return [_decode_loose_tree(item) for item in value]
    if isinstance(value, dict):
        return {key: _decode_loose_tree(item) for key, item in value.items()}
    return _decode_scalar(value)


def _decode_array(encoded: dict[str, Any]) -> np.ndarray:
    """解码 s0 goldens 约定的 float64 数组。"""
    if encoded.get("dtype") != "float64":
        raise ValueError(
            f"fixture 数组 dtype 必须为 float64：{encoded.get('dtype')!r}"
        )
    shape = tuple(int(size) for size in encoded["shape"])
    data = _decode_loose_tree(encoded["data"])
    array = np.asarray(data, dtype=np.float64)
    return array.reshape(shape)


def _build_history_arrays(n_steps: int) -> dict[str, np.ndarray]:
    """构造确定性历史数组（公式逐字复制 s0/generate_goldens.py）。"""
    if n_steps < 1:
        raise ValueError(f"n_steps 必须为正数：{n_steps}")
    frame_count = n_steps + 1
    x = np.zeros((frame_count, NQ + NQ), dtype=np.float64)
    for frame in range(frame_count):
        for joint in range(NQ):
            x[frame, joint] = 0.05 - 0.0005 * frame + 0.01 * joint
            x[frame, NQ + joint] = 0.002 * joint - 0.0001 * frame
    ball_pos = np.zeros((frame_count, 3), dtype=np.float64)
    ball_vel = np.zeros((frame_count, 3), dtype=np.float64)
    for frame in range(frame_count):
        ball_pos[frame] = (
            0.6 + 0.01 * frame,
            0.15 + 0.001 * frame,
            0.9 - 0.002 * frame,
        )
        ball_vel[frame] = (-0.05, 0.02, -0.3)
    u = np.zeros((n_steps, NU), dtype=np.float64)
    tau = np.zeros((n_steps, NU), dtype=np.float64)
    tcp_speed = np.zeros((n_steps,), dtype=np.float64)
    offsets = np.arange(NU, dtype=np.float64)
    for step in range(n_steps):
        u[step] = 0.01 * step - 0.002 * offsets
        tau[step] = 0.05 - 0.001 * step + 0.002 * offsets
        tcp_speed[step] = 0.001 * (step + 1)
    return {
        "x": x,
        "u": u,
        "tau": tau,
        "tcp": tcp_speed,
        "ball_pos": ball_pos,
        "ball_vel": ball_vel,
    }


def _q_limits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回 fixture 用的关节位置上下限与 qdot 上限。"""
    return (
        np.full((NQ,), -2.0, dtype=np.float64),
        np.full((NQ,), 2.0, dtype=np.float64),
        np.full((NQ,), 10.0, dtype=np.float64),
    )


def _fixture_protocol(**overrides: Any) -> dict[str, Any]:
    """默认协议 13 字段上覆盖若干字段，返回协议 payload。"""
    payload = dict(_DEFAULT_PROTOCOL)
    payload.update(overrides)
    return payload


def _contact_event(
    step: int,
    *,
    face_speed: float = 1.5,
    physical: bool = True,
    distance: float = 0.0,
    surface: str = "face",
    other_geom: str = "racket_face",
    hit_type: str = "active",
) -> dict[str, Any]:
    """构造单个接触事件字典（字段逐字复制 s0/generate_goldens.py）。"""
    return {
        "step": int(step),
        "time_s": float(step) * DT,
        "ball_geom_name": "ball_geom",
        "other_geom_name": other_geom,
        "surface_kind": surface,
        "distance_m": float(distance),
        "face_speed_m_s": float(face_speed),
        "physical_contact": bool(physical),
        "hit_type": hit_type,
    }


def _success_contact_events(contact_step: int) -> list[dict[str, Any]]:
    """构造“顺序敏感”的成功接触三重事件（proximity→face→weak face）。"""
    return [
        _contact_event(
            max(0, contact_step - 3),
            face_speed=0.0,
            physical=False,
            distance=0.35,
            hit_type="miss",
        ),
        _contact_event(contact_step, face_speed=1.5),
        _contact_event(contact_step, face_speed=0.25, distance=0.01),
    ]


def _build_eval_input(
    *,
    n_steps: int,
    protocol: dict[str, Any],
    contact_events: list[dict[str, Any]],
    run_metrics: dict[str, Any],
    last_stop_reason: str | None,
    recovery: dict[str, Any],
    wall_time_s: float | None,
    tcp_nan: bool = False,
    tau_overflow: bool = False,
) -> dict[str, Any]:
    """构造一个纯评分 fixture 输入 payload（原始证据字段 + 协议）。"""
    history = _build_history_arrays(n_steps)
    if tcp_nan:
        history["tcp"][3] = math.nan
    if tau_overflow:
        history["tau"][:] = 1e200
    q_lower, q_upper, qdot_max = _q_limits()
    return {
        "nq": NQ,
        "nu": NU,
        "dt": DT,
        "history_includes_initial_state": True,
        "protocol": protocol,
        "x_history": _encode_array(history["x"]),
        "u_history": _encode_array(history["u"]),
        "ball_pos_history": _encode_array(history["ball_pos"]),
        "ball_vel_history": _encode_array(history["ball_vel"]),
        "tcp_speed_history": _encode_array(history["tcp"]),
        "tau_history": _encode_array(history["tau"]),
        "contact_events": _encode_loose_tree(contact_events),
        "q_lower": _encode_array(q_lower),
        "q_upper": _encode_array(q_upper),
        "qdot_max": _encode_array(qdot_max),
        "run_metrics": run_metrics,
        "last_stop_reason": last_stop_reason,
        "recovery": recovery,
        "wall_time_s": wall_time_s,
    }


def _recovery_states() -> list[np.ndarray]:
    """构造 recovery fixture 的三帧关节状态（逐字复制 s0）。"""
    q_ref = np.array(
        [0.10, -0.20, 0.30, 0.05, -0.15, 0.25, 0.00], dtype=np.float64
    )
    qdot_ref = np.array(
        [0.01, -0.02, 0.03, 0.00, -0.04, 0.02, 0.01], dtype=np.float64
    )
    delta_a = np.array(
        [0.30, -0.02, 0.40, 0.00, -0.30, 0.03, 0.01], dtype=np.float64
    )
    delta_b = np.array(
        [-0.04, 0.06, -0.02, 0.09, -0.05, 0.00, 0.07], dtype=np.float64
    )
    reference = np.concatenate([q_ref, qdot_ref])
    return [reference, q_ref + delta_a, q_ref + delta_b]


def _hold_control_reference() -> tuple[np.ndarray, np.ndarray]:
    """返回 torque 恢复 fixture 的参考关节位置/速度（逐字复制 s0）。"""
    q_ref = np.array(
        [0.10, -0.20, 0.30, 0.05, -0.15, 0.25, 0.00], dtype=np.float64
    )
    qdot_ref = np.array(
        [0.01, -0.02, 0.03, 0.00, -0.04, 0.02, 0.01], dtype=np.float64
    )
    return q_ref, qdot_ref


def _torque_recovery_states() -> list[np.ndarray]:
    """构造 torque 恢复 fixture 的 3 帧状态（每帧 [q(7), qdot(7)]）。"""
    q_ref, qdot_ref = _hold_control_reference()
    delta_a = np.array(
        [0.30, -0.02, 0.40, 0.00, -0.30, 0.03, 0.01], dtype=np.float64
    )
    delta_b = np.array(
        [-0.04, 0.06, -0.02, 0.09, -0.05, 0.00, 0.07], dtype=np.float64
    )
    return [
        np.concatenate([q_ref, qdot_ref]),
        np.concatenate([q_ref + delta_a, qdot_ref]),
        np.concatenate([q_ref + delta_b, qdot_ref]),
    ]


def _hold_control_model_xml() -> str:
    """构造 7 关节内联 MuJoCo 模型 XML（逐字复制 s0 hold_control 模型定义）。"""
    bodies: list[str] = []
    actuators: list[str] = []
    for index in range(NQ):
        bodies.append(
            f'<body name="b{index}" pos="0 {0.10 + 0.02 * index:.2f} 0.20">'
            f'<joint name="j{index}" type="hinge" axis="1 0 0" damping="0.02"/>'
            f'<geom name="g{index}" type="capsule" size="0.01" '
            f'fromto="0 0 0 0 0 {0.10 + 0.03 * index:.2f}" density="8000"/>'
            "</body>"
        )
        actuators.append(
            f'<motor name="m{index}" joint="j{index}" '
            'ctrlrange="-0.5 0.5" ctrllimited="true"/>'
        )
    return (
        '<mujoco model="s0_hold_control">'
        '<compiler angle="radian"/>'
        '<option gravity="0 0 -9.81" integrator="implicitfast"/>'
        f"<worldbody>{''.join(bodies)}</worldbody>"
        f"<actuator>{''.join(actuators)}</actuator>"
        "</mujoco>"
    )


def _hold_gains() -> tuple[np.ndarray, np.ndarray]:
    """返回 torque 恢复 fixture 的 PD 增益（full(2.0)/full(3.0)）。"""
    return (
        np.full((NU,), 2.0, dtype=np.float64),
        np.full((NU,), 3.0, dtype=np.float64),
    )


def _build_recovery_input(
    *,
    protocol: dict[str, Any],
    run_metrics: dict[str, Any],
    states: Sequence[np.ndarray],
    position_mode: bool,
    start_step: int | None = None,
    reject_at_filter_call: int | None = None,
    reject_reason: str = "tcp_speed",
    fail_at_execute_call: int | None = None,
    mpc_ball_unreachable: bool = False,
    hold_kp: np.ndarray | None = None,
    hold_kd: np.ndarray | None = None,
) -> dict[str, Any]:
    """构造一个 run_recovery_hold fixture 输入 payload（H3 复用）。"""
    q_lower, q_upper, qdot_max = _q_limits()
    return {
        "protocol": protocol,
        "run_metrics": run_metrics,
        "start_step": start_step,
        "mode": "position" if position_mode else "torque",
        "prep": {
            "nq": NQ,
            "nu": NU,
            "dt": DT,
            "q_lower": _encode_array(q_lower),
            "q_upper": _encode_array(q_upper),
            "qdot_max": _encode_array(qdot_max),
            "execution_states": [_encode_array(state) for state in states],
            "position_mode": bool(position_mode),
            "hold_kp": None if hold_kp is None else _encode_array(hold_kp),
            "hold_kd": None if hold_kd is None else _encode_array(hold_kd),
        },
        "assembly_behavior": {
            "safety_reject_at_filter_call": reject_at_filter_call,
            "safety_reject_reason": reject_reason,
            "sim_execute_fail_at_call": fail_at_execute_call,
            "mpc_ball_unreachable": bool(mpc_ball_unreachable),
        },
    }


def _build_torque_recovery_input() -> dict[str, Any]:
    """构造 torque 恢复 fixture 输入（PD + mj_rne 前馈 bias + ctrlrange 裁剪）。"""
    protocol = _fixture_protocol(
        total_steps=4,
        min_post_contact_steps=0,
        contact_deadline_step=0,
        settle_window_steps=1,
    )
    run_metrics = {
        "total_steps": 2,
        "safe_steps": 2,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    q_ref, qdot_ref = _hold_control_reference()
    hold_kp, hold_kd = _hold_gains()
    payload = _build_recovery_input(
        protocol=protocol,
        run_metrics=run_metrics,
        states=_torque_recovery_states(),
        position_mode=False,
        hold_kp=hold_kp,
        hold_kd=hold_kd,
    )
    payload["prep"]["hold_control"] = {
        "model_xml": _hold_control_model_xml(),
        "nq": NQ,
        "nv": NQ,
        "nu": NU,
        "q_ref": _encode_array(q_ref),
        "qdot_ref": _encode_array(qdot_ref),
    }
    return payload


def _boundary_events(case_name: str) -> list[dict[str, Any]]:
    """构造 R1-01 边界 fixture 某个 case 的 contact_events（单变量）。"""
    if case_name == "none_time_nonphysical":
        event = _contact_event(
            5, face_speed=0.0, physical=False, distance=0.35, hit_type="miss"
        )
        event["time_s"] = None
        event["face_speed_m_s"] = None
        return [event]
    if case_name == "none_time_physical_nonface":
        event = _contact_event(6, physical=True, surface="frame", other_geom="ground")
        event["time_s"] = None
        return [event]
    if case_name == "none_time_physical_face":
        event = _contact_event(7)
        event["time_s"] = None
        return [event]
    if case_name == "none_face_speed_physical_face":
        event = _contact_event(7)
        event["face_speed_m_s"] = None
        return [event]
    if case_name == "missing_fields_physical_face":
        return [
            {
                "step": 7,
                "ball_geom_name": "ball_geom",
                "other_geom_name": "racket_face",
                "surface_kind": "face",
                "physical_contact": True,
                "hit_type": "active",
            }
        ]
    if case_name == "missing_time_physical_face":
        event = _contact_event(7)
        del event["time_s"]
        return [event]
    if case_name == "nan_time_physical_face":
        event = _contact_event(7)
        event["time_s"] = math.nan
        return [event]
    if case_name == "inf_time_physical_face":
        event = _contact_event(7)
        event["time_s"] = math.inf
        return [event]
    if case_name == "inf_face_speed_physical_face":
        event = _contact_event(7)
        event["face_speed_m_s"] = math.inf
        return [event]
    if case_name == "nan_distance_physical_face":
        event = _contact_event(7, distance=0.0)
        event["distance_m"] = math.nan
        return [event]
    if case_name == "none_distance_physical_face":
        event = _contact_event(7, distance=0.0)
        event["distance_m"] = None
        return [event]
    if case_name == "none_nonphysical_then_valid":
        none_event = _contact_event(
            4, face_speed=0.0, physical=False, distance=0.35, hit_type="miss"
        )
        none_event["time_s"] = None
        none_event["face_speed_m_s"] = None
        return [none_event, _contact_event(7, face_speed=1.5)]
    raise ValueError(f"未知 R1-01 边界 case：{case_name!r}")


def _boundary_eval_input(case_name: str) -> dict[str, Any]:
    """构造单个 R1-01 边界 case 的纯评分输入（仅 contact_events 变化）。"""
    protocol = _fixture_protocol(
        total_steps=24,
        min_post_contact_steps=0,
        contact_deadline_step=18,
        settle_window_steps=1,
    )
    run_metrics = {
        "total_steps": 24,
        "safe_steps": 24,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    recovery = {
        "start_step": 24,
        "end_step": 24,
        "steps": 0,
        "failed": False,
        "failure_reason": None,
        "safety_stop_reason": None,
        "numerical_failure": False,
    }
    return _build_eval_input(
        n_steps=24,
        protocol=protocol,
        contact_events=_boundary_events(case_name),
        run_metrics=run_metrics,
        last_stop_reason=None,
        recovery=recovery,
        wall_time_s=1.25,
    )


def _build_scoring_fixtures() -> dict[str, Any]:
    """构造 H2 纯评分 5 组 fixture bundle（固定输入；键见 _SCORING_FIXTURE_KEYS）。"""
    full_protocol = _fixture_protocol(
        total_steps=24,
        min_post_contact_steps=4,
        contact_deadline_step=18,
        settle_window_steps=4,
    )
    full_run_metrics = {
        "total_steps": 24,
        "safe_steps": 24,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    success_recovery = {
        "start_step": 24,
        "end_step": 24,
        "steps": 0,
        "failed": False,
        "failure_reason": None,
        "safety_stop_reason": None,
        "numerical_failure": False,
    }
    success_events = _success_contact_events(8)
    return {
        "eval_success_full": {
            "kind": "eval",
            "input": _build_eval_input(
                n_steps=24,
                protocol=full_protocol,
                contact_events=success_events,
                run_metrics=full_run_metrics,
                last_stop_reason=None,
                recovery=success_recovery,
                wall_time_s=1.25,
            ),
        },
        "eval_no_contact": {
            "kind": "eval",
            "input": _build_eval_input(
                n_steps=24,
                protocol=full_protocol,
                contact_events=[
                    _contact_event(
                        5,
                        face_speed=0.0,
                        physical=False,
                        distance=0.35,
                        hit_type="miss",
                    )
                ],
                run_metrics=full_run_metrics,
                last_stop_reason=None,
                recovery=success_recovery,
                wall_time_s=1.25,
            ),
        },
        "eval_main_safety_stop": {
            "kind": "eval",
            "input": _build_eval_input(
                n_steps=12,
                protocol=full_protocol,
                contact_events=success_events,
                run_metrics={
                    "total_steps": 12,
                    "safe_steps": 10,
                    "mpc_done": False,
                    "stop_reason": "unsafe",
                    "unsafe": True,
                },
                last_stop_reason="tcp_speed",
                recovery={
                    "start_step": 12,
                    "end_step": 12,
                    "steps": 0,
                    "failed": True,
                    "failure_reason": "main_stop_unsafe",
                    "safety_stop_reason": None,
                    "numerical_failure": False,
                },
                wall_time_s=None,
            ),
        },
        "eval_nonfinite": {
            "kind": "eval_cases",
            "cases": {
                "tcp_nan": _build_eval_input(
                    n_steps=24,
                    protocol=full_protocol,
                    contact_events=success_events,
                    run_metrics=full_run_metrics,
                    last_stop_reason=None,
                    recovery=success_recovery,
                    wall_time_s=1.25,
                    tcp_nan=True,
                ),
                "tau_overflow": _build_eval_input(
                    n_steps=24,
                    protocol=full_protocol,
                    contact_events=success_events,
                    run_metrics=full_run_metrics,
                    last_stop_reason=None,
                    recovery=success_recovery,
                    wall_time_s=1.25,
                    tau_overflow=True,
                ),
            },
        },
        "eval_contact_boundaries": {
            "kind": "eval_boundary_cases",
            "cases": {
                case_name: _boundary_eval_input(case_name)
                for case_name in _BOUNDARY_CASE_NAMES
            },
        },
    }


def _build_recovery_fixtures() -> dict[str, Any]:
    """构造 H3 复用的 3 组 recovery fixture（输入序列化形式）。"""
    recovery_protocol = _fixture_protocol(
        total_steps=10,
        min_post_contact_steps=0,
        contact_deadline_step=0,
        settle_window_steps=1,
    )
    recovery_run_metrics = {
        "total_steps": 8,
        "safe_steps": 8,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    states = _recovery_states()
    exception_protocol = _fixture_protocol(
        total_steps=6,
        min_post_contact_steps=0,
        contact_deadline_step=0,
        settle_window_steps=1,
    )
    exception_run_metrics = {
        "total_steps": 2,
        "safe_steps": 2,
        "mpc_done": True,
        "stop_reason": "mpc_done",
        "unsafe": False,
    }
    return {
        "recovery_safety_reject": {
            "kind": "recovery",
            "input": _build_recovery_input(
                protocol=recovery_protocol,
                run_metrics=recovery_run_metrics,
                states=states,
                position_mode=True,
                reject_at_filter_call=1,
                reject_reason="tcp_speed",
            ),
        },
        "recovery_execute_exception": {
            "kind": "recovery",
            "input": _build_recovery_input(
                protocol=exception_protocol,
                run_metrics=exception_run_metrics,
                states=states,
                position_mode=True,
                fail_at_execute_call=3,
            ),
        },
        "recovery_torque_hold": {
            "kind": "recovery",
            "input": _build_torque_recovery_input(),
        },
    }


def _build_shared_fixtures() -> dict[str, Any]:
    """构造 5 组纯评分 + 3 组 recovery 的完整共享 fixture bundle（H3 复用）。"""
    fixtures = dict(_build_scoring_fixtures())
    fixtures.update(_build_recovery_fixtures())
    return fixtures


def _serialize_fixtures(fixtures: dict[str, Any]) -> bytes:
    """把 fixture bundle 序列化为确定性严格 JSON 字节（输入同一性基准）。"""
    text = json.dumps(
        fixtures,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return text.encode("utf-8")


# ---------------------------------------------------------------------------
# 子进程启动协议
# ---------------------------------------------------------------------------


def _bootstrap_child(root: Path) -> None:
    """子进程初始化：切换 cwd、覆盖 sys.path、禁止写 .pyc。"""
    root = root.resolve()
    if not (root / _REPO_MARKER).is_file():
        raise SystemExit(f"--root 缺少仓库标记 {_REPO_MARKER}：{root}")
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.path.insert(0, str(root))
    os.chdir(root)


def _prepare_output_dir(root: Path, out: Path) -> Path:
    """解析输出目录并禁止其位于只读 root 内。"""
    root = root.resolve()
    out = out.resolve()
    if out.is_relative_to(root):
        raise SystemExit(f"输出目录不得位于只读 root 内：{out}")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _child_env(root: Path, cache_dir: Path) -> dict[str, str]:
    """构造子进程环境：PYTHONPATH 覆盖为 root，缓存指向测试 tmp。"""
    cache_dir = cache_dir.resolve()
    matplotlib_dir = cache_dir / "matplotlib"
    xdg_dir = cache_dir / "xdg-cache"
    matplotlib_dir.mkdir(parents=True, exist_ok=True)
    xdg_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(
        {
            "PYTHONPATH": str(root.resolve()),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONHASHSEED": "0",
            "MPLBACKEND": "Agg",
            "MUJOCO_GL": "egl",
            "MPLCONFIGDIR": str(matplotlib_dir),
            "XDG_CACHE_HOME": str(xdg_dir),
        }
    )
    return env


def _invoke_child(
    argv: Sequence[str],
    *,
    root: Path,
    cache_dir: Path,
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    """启动本文件子进程执行一次 root 内任务；超时即 fail。"""
    command = [sys.executable, str(_TEST_FILE), *argv]
    try:
        return subprocess.run(
            command,
            cwd=str(root.resolve()),
            env=_child_env(root, cache_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        pytest.fail(
            f"子进程超时（{timeout}s）：{' '.join(command)}\n"
            f"stdout 尾部：\n{_tail_text(stdout)}\n"
            f"stderr 尾部：\n{_tail_text(stderr)}",
            pytrace=False,
        )


def _tail_text(text: str, limit: int = 500) -> str:
    """返回末尾 limit 行文本。"""
    lines = text.splitlines()
    return "\n".join(lines[-limit:]) if lines else ""


def _child_failure_message(
    completed: subprocess.CompletedProcess[str],
    label: str,
) -> str:
    """格式化子进程失败信息（stderr 尾 500 行）。"""
    return (
        f"{label} 子进程退出码 {completed.returncode}\n"
        f"stdout 尾部：\n{_tail_text(completed.stdout)}\n"
        f"stderr 尾部：\n{_tail_text(completed.stderr)}"
    )


# ---------------------------------------------------------------------------
# 子进程：从序列化原始证据重建 EvaluationEvidence 并纯评分
# ---------------------------------------------------------------------------


def _decorate_result(output: Any) -> dict[str, Any]:
    """把执行结果包装为 {output, encoded, strict_json, nonfinite_paths}。"""
    plain = _jsonable(output)
    encoded = _encode_loose_tree(plain)
    return {
        "output": plain,
        "encoded": encoded,
        "strict_json": _strict_json_record(encoded),
        "nonfinite_paths": _nonfinite_paths(plain),
    }


def _contact_evidence_from_spec(event: dict[str, Any], contact_cls: Any) -> Any:
    """按采集层缺省语义把序列化事件重建为 ContactEvidence。

    缺键用采集层缺省（step=-1、time_s=0.0、face_speed_m_s=0.0、名称空串、
    physical_contact=False、hit_type="miss"）；显式 None/NaN/Inf 原样保留，
    绝不提前 int()/float() 归一（异常分类与顺序是父契约）。
    """
    return contact_cls(
        step=event.get("step", -1),
        time_s=event.get("time_s", 0.0),
        ball_geom_name=str(event.get("ball_geom_name", "")),
        other_geom_name=str(event.get("other_geom_name", "")),
        surface_kind=str(event.get("surface_kind", "")),
        distance_m=event.get("distance_m"),
        face_speed_m_s=event.get("face_speed_m_s", 0.0),
        physical_contact=bool(event.get("physical_contact", False)),
        hit_type=str(event.get("hit_type", "miss")),
    )


def _evidence_from_spec(input_spec: dict[str, Any], records: Any) -> Any:
    """把序列化原始证据 payload 重建为 EvaluationEvidence（纯数据，无 MuJoCo）。"""
    histories = {
        name: _decode_array(input_spec[name])
        for name in (
            "x_history",
            "u_history",
            "ball_pos_history",
            "ball_vel_history",
            "tcp_speed_history",
            "tau_history",
        )
    }
    raw_events = _decode_loose_tree(input_spec["contact_events"])
    contact_events = tuple(
        _contact_evidence_from_spec(event, records.ContactEvidence)
        for event in raw_events
    )
    return records.EvaluationEvidence(
        nq=int(input_spec["nq"]),
        nu=int(input_spec["nu"]),
        dt=input_spec["dt"],
        history_includes_initial_state=bool(
            input_spec["history_includes_initial_state"]
        ),
        x_history=[row.copy() for row in histories["x_history"]],
        u_history=[row.copy() for row in histories["u_history"]],
        ball_pos_history=[row.copy() for row in histories["ball_pos_history"]],
        ball_vel_history=[row.copy() for row in histories["ball_vel_history"]],
        tcp_speed_history=[
            float(value) for value in histories["tcp_speed_history"]
        ],
        tau_history=[row.copy() for row in histories["tau_history"]],
        contact_events=contact_events,
        q_lower=_decode_array(input_spec["q_lower"]),
        q_upper=_decode_array(input_spec["q_upper"]),
        qdot_max=_decode_array(input_spec["qdot_max"]),
        run_metrics=dict(input_spec["run_metrics"]),
        last_stop_reason=input_spec["last_stop_reason"],
        recovery=records.RecoveryOutcome(**input_spec["recovery"]),
        wall_time_s=input_spec["wall_time_s"],
    )


def _score_evidence_spec(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    records: Any,
    scoring: Any,
) -> dict[str, Any]:
    """对单个序列化证据 payload 调唯一纯评分入口 evaluate_evidence。"""
    evidence = _evidence_from_spec(input_spec, records)
    protocol = protocol_cls.from_dict(input_spec["protocol"])
    return scoring.evaluate_evidence(evidence, protocol)


def _capture_scoring_case(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    records: Any,
    scoring: Any,
) -> dict[str, Any]:
    """执行单个边界 case；异常也编码成与正常输出同构的记录（父契约含异常）。"""
    try:
        output = _score_evidence_spec(
            input_spec,
            protocol_cls=protocol_cls,
            records=records,
            scoring=scoring,
        )
    except Exception as error:  # noqa: BLE001 - 边界契约要求对照异常本身
        error_record = _encode_loose_tree(
            {
                "exception_type": type(error).__name__,
                "exception_message": str(error),
            }
        )
        return {
            "raised": True,
            "output": None,
            "encoded": error_record,
            "strict_json": _strict_json_record(error_record),
            "nonfinite_paths": [],
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        }
    decorated = _decorate_result(output)
    decorated["raised"] = False
    decorated["exception_type"] = None
    decorated["exception_message"] = None
    return decorated


def _score_fixture_bundle(
    fixtures: dict[str, Any],
    *,
    protocol_cls: Any,
    records: Any,
    scoring: Any,
) -> dict[str, Any]:
    """执行 5 组纯评分 fixture，返回逐类输出（含严格 JSON/非有限记录）。"""
    results: dict[str, Any] = {}
    for key in _SCORING_FIXTURE_KEYS:
        spec = fixtures[key]
        kind = spec.get("kind")
        if kind == "eval":
            results[key] = {
                "kind": "eval",
                **_decorate_result(
                    _score_evidence_spec(
                        spec["input"],
                        protocol_cls=protocol_cls,
                        records=records,
                        scoring=scoring,
                    )
                ),
            }
        elif kind == "eval_cases":
            cases: dict[str, Any] = {}
            for case_name, case_input in spec["cases"].items():
                cases[case_name] = _decorate_result(
                    _score_evidence_spec(
                        case_input,
                        protocol_cls=protocol_cls,
                        records=records,
                        scoring=scoring,
                    )
                )
            results[key] = {"kind": "eval_cases", "cases": cases}
        elif kind == "eval_boundary_cases":
            boundary_cases: dict[str, Any] = {}
            for case_name, case_input in spec["cases"].items():
                boundary_cases[case_name] = _capture_scoring_case(
                    case_input,
                    protocol_cls=protocol_cls,
                    records=records,
                    scoring=scoring,
                )
            results[key] = {"kind": "eval_boundary_cases", "cases": boundary_cases}
        else:
            raise ValueError(f"未知纯评分 fixture kind：{kind!r}")
    return results


def _execute_scoring_supplement(
    fixtures: dict[str, Any],
    *,
    protocol_cls: Any,
    scoring: Any,
) -> dict[str, Any]:
    """补充调用 contact_success / evaluate_unreachable（同一组冻结入口）。"""
    success_input = fixtures["eval_success_full"]["input"]
    protocol = protocol_cls.from_dict(success_input["protocol"])
    events = _decode_loose_tree(success_input["contact_events"])
    return {
        "contact_success_success_full": scoring.contact_success(events, protocol),
        "unreachable_default": scoring.evaluate_unreachable(protocol),
        "unreachable_custom": scoring.evaluate_unreachable(
            protocol, reason="no_hit_window"
        ),
    }


def _run_legacy_scoring_child(root: Path, fixtures_path: Path, out: Path) -> int:
    """子进程入口：在目标 root 内纯评分固定证据并落盘对照 payload。"""
    root = root.resolve()
    out = _prepare_output_dir(root, out)
    _bootstrap_child(root)
    fixtures_path = fixtures_path.resolve()

    status_before = _git(root, *_GIT_STATUS_ARGS)
    head_before = _git(root, "rev-parse", "HEAD")
    if status_before is None or head_before is None:
        raise SystemExit(f"无法读取 git 状态：{root}")

    module_records = _module_records(root, _LEGACY_SCORING_MODULES)
    facade = importlib.import_module("src.sim.episode.evaluation")
    protocol_cls = importlib.import_module(
        "src.sim.episode.evaluation_protocol"
    ).EvaluationProtocol
    records = importlib.import_module("src.sim.episode.assessment.records")
    scoring = importlib.import_module("src.sim.episode.assessment.scoring")
    evidence = importlib.import_module("src.sim.episode.assessment.evidence")

    fixture_bytes = fixtures_path.read_bytes()
    input_sha = _sha256_bytes(fixture_bytes)
    fixtures = json.loads(fixture_bytes.decode("utf-8"))

    results = _score_fixture_bundle(
        fixtures,
        protocol_cls=protocol_cls,
        records=records,
        scoring=scoring,
    )
    supplement = _decorate_result(
        _execute_scoring_supplement(
            fixtures,
            protocol_cls=protocol_cls,
            scoring=scoring,
        )
    )

    status_after = _git(root, *_GIT_STATUS_ARGS)
    head_after = _git(root, "rev-parse", "HEAD")
    payload = {
        "schema": _SCORING_OUTPUT_SCHEMA,
        "root": str(root),
        "python": platform.python_version(),
        "python_executable": sys.executable,
        "modules": module_records,
        "head_before": head_before,
        "head_after": head_after,
        "status_before": status_before,
        "status_after": status_after,
        "readonly_ok": bool(
            head_before == head_after and status_before == status_after
        ),
        "input_sha256": input_sha,
        "fixtures": results,
        "supplement": supplement,
        "facade_checks": {
            "evaluation_module_is_facade": Path(str(facade.__file__)).resolve()
            == (root / _LEGACY_REL_FILES["evaluation"]).resolve(),
            "facade_contact_success_is_scoring": facade.contact_success
            is scoring.contact_success,
            "facade_evaluate_unreachable_is_scoring": facade.evaluate_unreachable
            is scoring.evaluate_unreachable,
            "evidence_module_has_evaluate_episode": callable(
                getattr(evidence, "evaluate_episode", None)
            ),
        },
    }
    (out / "legacy-scoring-output.json").write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=True),
        encoding="utf-8",
    )
    return 0


# ---------------------------------------------------------------------------
# 父进程：fixture 落盘、子进程调度与 payload 校验
# ---------------------------------------------------------------------------


def _write_fixtures(tmp_path: Path) -> tuple[Path, str]:
    """构造固定 fixture 并落盘；返回 (路径, 输入 SHA256)；SHA 不符即 fail。"""
    fixtures = _build_scoring_fixtures()
    if tuple(fixtures) != _SCORING_FIXTURE_KEYS:
        pytest.fail(
            "纯评分 fixture 键集不符：期望 "
            f"{list(_SCORING_FIXTURE_KEYS)} 实际 {list(fixtures)}",
            pytrace=False,
        )
    payload = _serialize_fixtures(fixtures)
    fixture_sha = _sha256_bytes(payload)
    if fixture_sha != _SCORING_FIXTURE_SHA256:
        pytest.fail(
            "固定序列化证据输入的 SHA256 与钉死常量不符：期望 "
            f"{_SCORING_FIXTURE_SHA256} 实际 {fixture_sha}；"
            "若是有意修改 fixture，必须显式更新 _SCORING_FIXTURE_SHA256 并在"
            "提交说明中给出理由。",
            pytrace=False,
        )
    fixtures_path = tmp_path / "legacy-scoring-fixtures.json"
    fixtures_path.write_bytes(payload)
    return fixtures_path, fixture_sha


def _validate_scoring_payload(
    payload: Any,
    root: Path,
    expected_input_sha: str,
    label: str,
    expected_head: str | None = None,
) -> None:
    """校验子进程 payload 的来源/只读/输入同一性，防止 harness 空转。"""
    root = root.resolve()
    if not isinstance(payload, dict):
        pytest.fail(f"{label} payload 不是字典：{payload!r}", pytrace=False)
    if payload.get("schema") != _SCORING_OUTPUT_SCHEMA:
        pytest.fail(
            f"{label} payload schema 不符：{payload.get('schema')!r}",
            pytrace=False,
        )
    recorded_root = payload.get("root")
    if not isinstance(recorded_root, str) or Path(recorded_root).resolve() != root:
        pytest.fail(
            f"{label} payload root 不符：记录={recorded_root!r} 期望={root!s}",
            pytrace=False,
        )
    if payload.get("python_executable") != sys.executable:
        pytest.fail(
            f"{label} 子进程解释器不符：{payload.get('python_executable')!r} "
            f"期望 {sys.executable!r}",
            pytrace=False,
        )
    if payload.get("python") != platform.python_version():
        pytest.fail(
            f"{label} 子进程 Python 版本不符：{payload.get('python')!r} "
            f"期望 {platform.python_version()!r}",
            pytrace=False,
        )
    if payload.get("input_sha256") != expected_input_sha:
        pytest.fail(
            f"{label} 输入 SHA256 不符：{payload.get('input_sha256')!r} "
            f"期望 {expected_input_sha!r}；两个 root 必须评分同一份固定证据。",
            pytrace=False,
        )
    if payload.get("readonly_ok") is not True:
        pytest.fail(
            f"{label} 只读校验失败：head/status 在子进程期间变化；"
            f"HEAD={payload.get('head_before')!r}->{payload.get('head_after')!r} "
            f"status={payload.get('status_before')!r}->"
            f"{payload.get('status_after')!r}",
            pytrace=False,
        )
    before = (payload.get("head_before"), payload.get("status_before"))
    after = (payload.get("head_after"), payload.get("status_after"))
    if before != after:
        pytest.fail(f"{label} HEAD/status 前后快照不一致：{before!r} vs {after!r}",
                    pytrace=False)
    if expected_head is not None and before[1] != "":
        pytest.fail(
            f"{label} root 不是干净基线（子进程开始前 status 非空）："
            f"{before[1]!r}",
            pytrace=False,
        )
    if expected_head is not None and payload.get("head_before") != expected_head:
        pytest.fail(
            f"{label} HEAD 不是冻结提交：{payload.get('head_before')!r} "
            f"期望 {expected_head!r}",
            pytrace=False,
        )
    _validate_module_records(
        root, payload.get("modules"), _LEGACY_SCORING_MODULES, label
    )
    fixtures = payload.get("fixtures")
    if not isinstance(fixtures, dict) or set(fixtures) != set(_SCORING_FIXTURE_KEYS):
        pytest.fail(
            f"{label} fixtures 组不符："
            f"{sorted(fixtures) if isinstance(fixtures, dict) else fixtures!r}",
            pytrace=False,
        )
    for key, entry in fixtures.items():
        if not isinstance(entry, dict):
            pytest.fail(f"{label}.{key} 不是字典：{entry!r}", pytrace=False)
        kind = entry.get("kind")
        if key == "eval_nonfinite":
            if kind != "eval_cases" or set(entry.get("cases") or {}) != set(
                _EVAL_NONFINITE_CASES
            ):
                pytest.fail(
                    f"{label}.{key} case 结构不符：{entry.get('cases')!r}",
                    pytrace=False,
                )
        elif key == "eval_contact_boundaries":
            if kind != "eval_boundary_cases" or set(
                entry.get("cases") or {}
            ) != set(_BOUNDARY_CASE_NAMES):
                pytest.fail(
                    f"{label}.{key} case 结构不符：{entry.get('cases')!r}",
                    pytrace=False,
                )
        elif kind != "eval":
            pytest.fail(
                f"{label}.{key} kind 应为 eval：{kind!r}", pytrace=False
            )
    supplement = payload.get("supplement")
    expected_supplement = {
        "contact_success_success_full",
        "unreachable_default",
        "unreachable_custom",
    }
    if not isinstance(supplement, dict) or set(supplement) != {
        "output",
        "encoded",
        "strict_json",
        "nonfinite_paths",
    }:
        pytest.fail(
            f"{label} facade 补充输出不是装饰记录：{supplement!r}",
            pytrace=False,
        )
    supplement_output = supplement.get("output")
    if not isinstance(supplement_output, dict) or set(
        supplement_output
    ) != expected_supplement:
        pytest.fail(
            f"{label} facade 补充输出结构不符：{supplement_output!r}",
            pytrace=False,
        )
    facade_checks = payload.get("facade_checks") or {}
    for name in (
        "evaluation_module_is_facade",
        "facade_contact_success_is_scoring",
        "facade_evaluate_unreachable_is_scoring",
        "evidence_module_has_evaluate_episode",
    ):
        if facade_checks.get(name) is not True:
            pytest.fail(
                f"{label} facade/来源自检失败：{name}={facade_checks.get(name)!r}",
                pytrace=False,
            )


def _run_scoring_root(
    root: Path,
    *,
    fixtures_path: Path,
    fixture_sha: str,
    out_dir: Path,
    label: str,
    expected_head: str | None = None,
) -> dict[str, Any]:
    """启动一次纯评分子进程并校验/加载输出；失败即 fail。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = [
        "--run-legacy-scoring",
        "--root",
        str(root.resolve()),
        "--fixtures",
        str(fixtures_path.resolve()),
        "--out",
        str(out_dir.resolve()),
    ]
    completed = _invoke_child(
        argv,
        root=root,
        cache_dir=out_dir / "cache",
        timeout=_SCORING_TIMEOUT_S,
    )
    if completed.returncode != 0:
        pytest.fail(_child_failure_message(completed, label), pytrace=False)
    json_path = out_dir / "legacy-scoring-output.json"
    if not json_path.is_file():
        pytest.fail(
            f"{label} 子进程未落盘输出：{json_path}", pytrace=False
        )
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        pytest.fail(f"{label} 输出不可读：{exc}", pytrace=False)
    _validate_scoring_payload(
        payload, root, fixture_sha, label, expected_head=expected_head
    )
    return payload


# ---------------------------------------------------------------------------
# 语义守卫：严格 JSON / 目标分支 / 边界期望表
# ---------------------------------------------------------------------------


def _assert_output_guards(record: Any, label: str) -> None:
    """断言单条输出记录严格 JSON 成功且无非有限值泄漏。"""
    if not isinstance(record, dict):
        pytest.fail(f"{label} 记录不是字典：{record!r}", pytrace=False)
    strict = record.get("strict_json") or {}
    if strict.get("ok") is not True:
        pytest.fail(
            f"{label} 严格 JSON 序列化失败：{strict.get('error')!r}",
            pytrace=False,
        )
    nonfinite = record.get("nonfinite_paths") or []
    if nonfinite:
        pytest.fail(
            f"{label} 输出含非有限值：{nonfinite[:10]}", pytrace=False
        )


# R1-01 边界 case 的冻结实现实测行为（success 分支字段 / 异常 type+message）。
_BOUNDARY_EXPECTED: dict[str, dict[str, Any]] = {
    "none_time_nonphysical": {
        "raised": False,
        "status": "ok",
        "failure_reason": "no_qualified_contact:no_physical_contact",
        "contact_success": False,
        "numerical_failure": False,
    },
    "none_time_physical_nonface": {
        "raised": False,
        "status": "ok",
        "failure_reason": "no_qualified_contact:no_physical_contact",
        "contact_success": False,
        "numerical_failure": False,
    },
    "none_time_physical_face": {
        "raised": True,
        "exception_type": "TypeError",
        "exception_message": (
            "float() argument must be a string or a real number, not 'NoneType'"
        ),
    },
    "none_face_speed_physical_face": {
        "raised": True,
        "exception_type": "TypeError",
        "exception_message": (
            "float() argument must be a string or a real number, not 'NoneType'"
        ),
    },
    "missing_fields_physical_face": {
        "raised": False,
        "status": "ok",
        "failure_reason": "no_qualified_contact:face_speed_too_low",
        "contact_success": False,
        "numerical_failure": False,
        "contact_fields": {"contact_distance_m": None},
    },
    "missing_time_physical_face": {
        "raised": False,
        "status": "ok",
        "failure_reason": None,
        "contact_success": True,
        "numerical_failure": False,
    },
    "nan_time_physical_face": {
        "raised": False,
        "status": "failed",
        "failure_reason": "numerical_failure",
        "contact_success": True,
        "numerical_failure": True,
        "numerical_sources_include": "contact_events",
    },
    "inf_time_physical_face": {
        "raised": False,
        "status": "failed",
        "failure_reason": "numerical_failure",
        "contact_success": True,
        "numerical_failure": True,
        "numerical_sources_include": "contact_events",
    },
    "inf_face_speed_physical_face": {
        "raised": False,
        "status": "failed",
        "failure_reason": "no_qualified_contact:non_finite_face_speed",
        "contact_success": False,
        "numerical_failure": True,
        "numerical_sources_include": "contact_events",
    },
    "nan_distance_physical_face": {
        "raised": False,
        "status": "failed",
        "failure_reason": "numerical_failure",
        "contact_success": True,
        "numerical_failure": True,
        "numerical_sources_include": "contact_events",
        "contact_fields": {"contact_distance_m": None},
    },
    "none_distance_physical_face": {
        "raised": False,
        "status": "ok",
        "failure_reason": None,
        "contact_success": True,
        "numerical_failure": False,
        "contact_fields": {"contact_distance_m": None},
    },
    "none_nonphysical_then_valid": {
        "raised": False,
        "status": "ok",
        "failure_reason": None,
        "contact_success": True,
        "numerical_failure": False,
    },
}


def _assert_boundary_semantics(cases: dict[str, Any], label: str) -> None:
    """断言 R1-01 边界 case 走到冻结实现记录的完全相同分支（成功/异常都钉住）。"""
    if set(cases) != set(_BOUNDARY_CASE_NAMES):
        pytest.fail(
            f"{label} 边界 case 键集不符：期望 {sorted(_BOUNDARY_CASE_NAMES)} "
            f"实际 {sorted(cases)}",
            pytrace=False,
        )
    for case_name in _BOUNDARY_CASE_NAMES:
        record = cases[case_name]
        expected = _BOUNDARY_EXPECTED[case_name]
        if record.get("raised") is not expected["raised"]:
            pytest.fail(
                f"{label}.{case_name} raised 不符：{record.get('raised')!r} "
                f"期望 {expected['raised']!r}",
                pytrace=False,
            )
        if expected["raised"]:
            if record.get("exception_type") != expected["exception_type"]:
                pytest.fail(
                    f"{label}.{case_name} 异常类型不符："
                    f"{record.get('exception_type')!r}",
                    pytrace=False,
                )
            if record.get("exception_message") != expected["exception_message"]:
                pytest.fail(
                    f"{label}.{case_name} 异常消息不符："
                    f"{record.get('exception_message')!r}",
                    pytrace=False,
                )
            if record.get("output") is not None:
                pytest.fail(
                    f"{label}.{case_name} 抛异常却仍有 output", pytrace=False
                )
            continue
        output = record.get("output")
        if not isinstance(output, dict):
            pytest.fail(f"{label}.{case_name} 缺少正常输出", pytrace=False)
        for field in ("status", "failure_reason", "contact_success"):
            if output.get(field) != expected[field]:
                pytest.fail(
                    f"{label}.{case_name} {field} 不符：{output.get(field)!r} "
                    f"期望 {expected[field]!r}",
                    pytrace=False,
                )
        safety = output.get("safety") or {}
        if safety.get("numerical_failure") is not expected["numerical_failure"]:
            pytest.fail(
                f"{label}.{case_name} numerical_failure 不符："
                f"{safety.get('numerical_failure')!r}",
                pytrace=False,
            )
        expected_source = expected.get("numerical_sources_include")
        if expected_source is not None:
            sources = safety.get("numerical_failure_sources") or []
            if expected_source not in sources:
                pytest.fail(
                    f"{label}.{case_name} 非有限来源缺少 {expected_source!r}："
                    f"{sources!r}",
                    pytrace=False,
                )
        contact = output.get("contact") or {}
        for field, value in (expected.get("contact_fields") or {}).items():
            if contact.get(field) != value:
                pytest.fail(
                    f"{label}.{case_name} contact.{field} 不符："
                    f"{contact.get(field)!r} 期望 {value!r}",
                    pytrace=False,
                )


def _assert_scoring_fixture_semantics(fixtures: dict[str, Any], label: str) -> None:
    """断言 5 组纯评分 fixture 的执行分支符合冻结实现语义。"""
    success = (fixtures["eval_success_full"].get("output")) or {}
    if (
        success.get("status") != "ok"
        or success.get("failure_reason") is not None
        or success.get("contact_success") is not True
        or success.get("safe_complete_success") is not True
    ):
        pytest.fail(
            f"{label}.eval_success_full 语义不符：status="
            f"{success.get('status')!r} failure_reason="
            f"{success.get('failure_reason')!r} contact_success="
            f"{success.get('contact_success')!r} safe_complete_success="
            f"{success.get('safe_complete_success')!r}",
            pytrace=False,
        )
    no_contact = (fixtures["eval_no_contact"].get("output")) or {}
    if no_contact.get("failure_reason") != (
        "no_qualified_contact:no_physical_contact"
    ):
        pytest.fail(
            f"{label}.eval_no_contact failure_reason 不符："
            f"{no_contact.get('failure_reason')!r}",
            pytrace=False,
        )
    main_stop = (fixtures["eval_main_safety_stop"].get("output")) or {}
    main_safety = main_stop.get("safety") or {}
    if main_stop.get("failure_reason") != (
        "safety_filter_stop_after_contact"
    ) or main_safety.get("stop_after_contact") is not True:
        pytest.fail(
            f"{label}.eval_main_safety_stop 语义不符：failure_reason="
            f"{main_stop.get('failure_reason')!r} safety="
            f"{main_safety!r}",
            pytrace=False,
        )
    nonfinite_cases = fixtures["eval_nonfinite"].get("cases") or {}
    tcp_nan = (nonfinite_cases.get("tcp_nan") or {}).get("output") or {}
    tcp_safety = tcp_nan.get("safety") or {}
    tcp_sources = tcp_safety.get("numerical_failure_sources") or []
    if (
        tcp_nan.get("failure_reason") != "numerical_failure"
        or tcp_safety.get("numerical_failure") is not True
        or "tcp_speed_history" not in tcp_sources
    ):
        pytest.fail(
            f"{label}.eval_nonfinite.tcp_nan 语义不符：failure_reason="
            f"{tcp_nan.get('failure_reason')!r} safety={tcp_safety!r}",
            pytrace=False,
        )
    tau_overflow = (nonfinite_cases.get("tau_overflow") or {}).get("output") or {}
    tau_safety = tau_overflow.get("safety") or {}
    tau_sources = tau_safety.get("numerical_failure_sources") or []
    if (
        tau_overflow.get("failure_reason") != "numerical_failure"
        or tau_safety.get("numerical_failure") is not True
        or "metrics" not in tau_sources
    ):
        pytest.fail(
            f"{label}.eval_nonfinite.tau_overflow 语义不符：failure_reason="
            f"{tau_overflow.get('failure_reason')!r} safety={tau_safety!r}",
            pytrace=False,
        )


def _assert_scoring_guards(payload: dict[str, Any], label: str) -> None:
    """断言子进程 payload 的 5 组输出结构、严格 JSON 与目标分支语义。"""
    fixtures = payload["fixtures"]
    for key in _SCORING_FIXTURE_KEYS:
        entry = fixtures[key]
        if key in ("eval_nonfinite", "eval_contact_boundaries"):
            for case_name, case_record in (entry.get("cases") or {}).items():
                _assert_output_guards(case_record, f"{label}.{key}.{case_name}")
        else:
            _assert_output_guards(entry, f"{label}.{key}")
    _assert_output_guards(payload["supplement"], f"{label}.supplement")
    _assert_scoring_fixture_semantics(fixtures, label)
    _assert_boundary_semantics(
        fixtures["eval_contact_boundaries"]["cases"], label
    )


# ---------------------------------------------------------------------------
# pytest 测试
# ---------------------------------------------------------------------------


def test_missing_legacy_base_env_fails_not_skips(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺失/空白 EPISODE_ASSESSMENT_LEGACY_BASE 必须 pytest.fail，绝不 skip。"""
    monkeypatch.delenv(_LEGACY_BASE_ENV_VAR, raising=False)
    monkeypatch.delenv(_OLD_BASE_ENV_VAR, raising=False)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _require_legacy_base_root()
    message = str(excinfo.value)
    assert _LEGACY_BASE_ENV_VAR in message
    assert "skip" in message


def test_old_base_env_var_is_not_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """旧 H1 变量 EPISODE_ASSESSMENT_BASE 不得被 H2 接受（防回退/混用）。"""
    monkeypatch.delenv(_LEGACY_BASE_ENV_VAR, raising=False)
    monkeypatch.setenv(_OLD_BASE_ENV_VAR, str(tmp_path))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _require_legacy_base_root()
    message = str(excinfo.value)
    assert _LEGACY_BASE_ENV_VAR in message
    assert _OLD_BASE_ENV_VAR in message


@pytest.mark.parametrize("raw", ["", "   "])
def test_blank_legacy_base_env_fails_not_skips(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """空白环境变量值必须 fail（不 skip），并给出明确修法。"""
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, raw)
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _require_legacy_base_root()
    assert _LEGACY_BASE_ENV_VAR in str(excinfo.value)


def test_nonexistent_legacy_base_env_fails_not_skips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """不存在的历史 checkout 路径必须 fail，不 skip。"""
    missing = tmp_path / "does-not-exist"
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, str(missing))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _require_legacy_base_root()
    assert "不是已存在目录" in str(excinfo.value)


def test_base_without_repo_marker_fails_not_skips(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """缺少仓库标记的目录不是有效 checkout，必须 fail。"""
    empty = tmp_path / "not-a-repo"
    empty.mkdir()
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, str(empty))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _require_legacy_base_root()
    assert _REPO_MARKER in str(excinfo.value)


def test_current_worktree_rejected_as_legacy_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """把当前 worktree 当 legacy base 必须 fail（差分无意义）。"""
    monkeypatch.setenv(_LEGACY_BASE_ENV_VAR, str(_REPO_ROOT))
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _require_legacy_base_root()
    assert "与当前 worktree 相同" in str(excinfo.value)


def test_fixture_serialization_is_pinned() -> None:
    """固定序列化证据输入的 SHA256 与钉死常量一致，且键集稳定。"""
    fixtures = _build_scoring_fixtures()
    assert tuple(fixtures) == _SCORING_FIXTURE_KEYS
    payload = _serialize_fixtures(fixtures)
    assert _sha256_bytes(payload) == _SCORING_FIXTURE_SHA256


def test_boundary_expected_covers_all_cases() -> None:
    """边界期望表与 fixture case 键集完全一致（防止新增 case 漏钉）。"""
    assert set(_BOUNDARY_EXPECTED) == set(_BOUNDARY_CASE_NAMES)
    fixture_cases = set(
        _build_scoring_fixtures()["eval_contact_boundaries"]["cases"]
    )
    assert fixture_cases == set(_BOUNDARY_CASE_NAMES)


def test_module_validation_rejects_foreign_source(tmp_path: Path) -> None:
    """模块来源越界（不在 root 下）必须 pytest.fail，不得静默通过。"""
    records = {
        "src.sim.episode.evaluation": {
            "file": "../outside.py",
            "sha256": "0" * 64,
        }
    }
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _validate_module_records(
            tmp_path, records, ("src.sim.episode.evaluation",), "unit"
        )
    assert "root" in str(excinfo.value)


def test_comparator_rejects_single_safety_field_mutation() -> None:
    """共享 safety 字段改动一个键即失败（禁止整体忽略 safety 字典）。"""
    history = {
        "status": "ok",
        "safety": {"stop_after_contact": False, "numerical_failure": False},
    }
    current = {
        "status": "ok",
        "safety": {"stop_after_contact": True, "numerical_failure": False},
    }
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _assert_legacy_fields_equal(history, current, "unit")
    assert "safety.stop_after_contact" in str(excinfo.value)


def test_comparator_rejects_extra_safety_key() -> None:
    """safety 多出未登记键必须失败（即使其它共享键相同）。"""
    history = {"safety": {"stop_after_contact": False}}
    current = {
        "safety": {"stop_after_contact": False, "new_safety_field": 1}
    }
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _assert_legacy_fields_equal(history, current, "unit")
    assert "safety.new_safety_field" in str(excinfo.value)


def test_comparator_rejects_unlisted_extra_metadata() -> None:
    """未列入白名单的额外顶层字段必须失败。"""
    history = {"status": "ok"}
    current = {"status": "ok", "evaluation_contract_version": "legacy_v1"}
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _assert_legacy_fields_equal(history, current, "unit")
    assert "evaluation_contract_version" in str(excinfo.value)


def test_comparator_accepts_explicitly_allowlisted_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式登记且通过校验器的新字段可放行；值不符仍失败。"""
    history = {"status": "ok"}
    current = {"status": "ok", "evaluation_contract_version": "legacy_v1"}
    monkeypatch.setitem(
        _ADDITIVE_NEW_METADATA,
        "evaluation_contract_version",
        lambda value: value == "legacy_v1",
    )
    _assert_legacy_fields_equal(history, current, "unit")
    bad = {"status": "ok", "evaluation_contract_version": "v3"}
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _assert_legacy_fields_equal(history, bad, "unit")
    assert "evaluation_contract_version" in str(excinfo.value)


def test_comparator_rejects_missing_legacy_field() -> None:
    """当前实现缺少历史共享字段必须失败。"""
    history = {"status": "ok", "failure_reason": None}
    current = {"status": "ok"}
    with pytest.raises(pytest.fail.Exception) as excinfo:
        _assert_legacy_fields_equal(history, current, "unit")
    assert "failure_reason" in str(excinfo.value)


def test_legacy_base_identity_pins_frozen_commit() -> None:
    """真实历史基点必须通过 HEAD/status/execution/evaluation 四重身份校验。"""
    base = _require_legacy_base_root()
    _assert_legacy_base_identity(base)
    assert _sha256_file(base / _LEGACY_REL_FILES["execution"]) == (
        _LEGACY_EXECUTION_SHA
    )
    assert _sha256_file(base / _LEGACY_REL_FILES["evaluation"]) == (
        _LEGACY_EVALUATION_SHA
    )


def test_legacy_scoring_parent_vs_new(tmp_path: Path) -> None:
    """H2 主测试：两个 root 对固定证据的纯评分输出逐字段严格对照。"""
    base = _require_legacy_base_root()
    _assert_legacy_base_identity(base)

    fixtures_path, fixture_sha = _write_fixtures(tmp_path)
    base_snapshot = _git_snapshot(base)
    current_snapshot = _git_snapshot(_REPO_ROOT)
    if base_snapshot[0] is None or base_snapshot[1] is None:
        pytest.fail(f"无法读取历史基点 git 快照：{base_snapshot!r}", pytrace=False)
    if current_snapshot[0] is None or current_snapshot[1] is None:
        pytest.fail(f"无法读取当前 worktree git 快照：{current_snapshot!r}",
                    pytrace=False)

    history_payload = _run_scoring_root(
        base,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "history-output",
        label="冻结历史实现",
        expected_head=_LEGACY_HEAD,
    )
    current_payload = _run_scoring_root(
        _REPO_ROOT,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "current-output",
        label="当前实现",
    )
    _assert_git_snapshot_unchanged(base, base_snapshot, "历史基点 checkout")
    _assert_git_snapshot_unchanged(
        _REPO_ROOT, current_snapshot, "当前 worktree"
    )

    _assert_scoring_guards(history_payload, "历史冻结实现")
    _assert_scoring_guards(current_payload, "当前实现")
    _assert_legacy_fields_equal(
        history_payload["fixtures"],
        current_payload["fixtures"],
        "H2 纯评分 fixtures",
    )
    _assert_legacy_fields_equal(
        history_payload["supplement"],
        current_payload["supplement"],
        "H2 facade 补充输出",
    )


# ---------------------------------------------------------------------------
# 子进程 CLI
# ---------------------------------------------------------------------------


def _main(argv: Sequence[str]) -> int:
    """子进程入口：仅支持 --run-legacy-scoring 模式。"""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-legacy-scoring", action="store_true")
    parser.add_argument("--root")
    parser.add_argument("--fixtures")
    parser.add_argument("--out")
    args, unknown = parser.parse_known_args(list(argv))
    if unknown:
        raise SystemExit(f"未知参数：{unknown!r}")
    if not args.run_legacy_scoring:
        raise SystemExit("子进程必须指定 --run-legacy-scoring")
    if args.root is None or args.fixtures is None or args.out is None:
        raise SystemExit("--run-legacy-scoring 需要 --root/--fixtures/--out")
    return _run_legacy_scoring_child(
        Path(args.root), Path(args.fixtures), Path(args.out)
    )


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
