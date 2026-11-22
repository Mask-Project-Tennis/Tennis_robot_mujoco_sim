"""episode assessment 父/新版本逐位等价测试（E1/S4 默认，E3 阶段化基点）。

本文件有两种运行模式，同时是 pytest 测试文件与子进程脚本：

1. **真实回合差分**（``test_real_round_parent_vs_new``，标记 ``slow``）：
   用冻结 campaign ``configs/experiments/r1d_v12_tuning.yaml`` 的 P0
   ``seed=10000`` 单 case，在父提交 checkout（由 ``EPISODE_ASSESSMENT_PHASE``
   选择：默认 ``E1`` → ``HEAD=7426776``；``E3`` → ``HEAD=148a921``）与当前
   worktree 两个只读 root 下分别执行 2 模式（torque/position）× 2 路径
   （legacy/evaluation）共 8 个真实回合，另加 1 个父版本重复回合做确定性
   自检；比较 6 个历史数组的逐位 SHA256、标量、metrics、evaluation 与
   physics_snapshot（仅剔除 design §3.3 的墙钟路径与 ``meta.*`` 代码身份/
   运行环境）。
2. **轻量 fixture 差分**（``test_fixture_parent_vs_new``）：纯 NumPy 构造
   evaluate/recovery 输入，两个 root 各自调用公共 facade
   ``src.sim.episode.evaluation`` 的同一组名字，比较输出全字段。fixture
   输入构造自 s0 goldens 生成器（``.workflow/.../s0/generate_goldens.py``），
   输出由两个版本现算，不读取历史 goldens。

环境门禁：父 checkout 绝对路径必须通过 ``EPISODE_ASSESSMENT_BASE`` 提供；
缺失、空白、不存在或缺少仓库标记时一律 ``pytest.fail``，**绝不 skip**。

阶段选择（``EPISODE_ASSESSMENT_PHASE``，缺省 ``E1``）：

- ``E1``（默认，S4 原合同）：父 ``HEAD=7426776``、父 execution.py 源码 SHA
  ``d74994f8…``；当前 worktree 的 execution.py 必须已接线（父/新 SHA 不同，
  否则 fail 并提示等待 S3）。
- ``E3``：父 ``HEAD=148a921``（E2d 已批准最终提交，tree ``9ad6b5f…``）、
  父 execution.py 源码 SHA ``ea42c9d8…``；允许父/新 execution.py 相同
  （合法业务 no_change），但父 HEAD、父 execution.py SHA、物理/协议身份
  漂移一律 fail。Q0 冻结后重跑使用 ``EPISODE_ASSESSMENT_PHASE=E3`` 并
  ``EPISODE_ASSESSMENT_BASE`` 指向 E2d 只读 checkout。

未知或空白阶段值一律 ``pytest.fail``，**绝不 skip**。真实回合的 8+1 回合
比较逻辑、字段期望与身份 pin 不随阶段变化，仅父基点合同按阶段选择。

子进程协议（父/新隔离的根因）：``python 本文件 --run-round/--run-fixture``，
子进程 ``cwd=root``、``PYTHONPATH=root``（覆盖而非追加），保证 ``src`` 与
``scripts`` 解析到目标 root 的代码，而不是当前工作目录。子进程运行前后校验
``git status --porcelain`` 与 ``HEAD`` 不变，父 checkout 一旦被写盘即失败。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import logging
import math
import os
import platform
import re
import struct
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 常量（全部内嵌，主进程不导入 src/scripts：父/新 root 只能由子进程解析）
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TEST_FILE = Path(__file__).resolve()
_BASE_ENV_VAR = "EPISODE_ASSESSMENT_BASE"
_REPO_MARKER = "src/sim/v12_episode.py"

# 阶段选择：缺省 E1（S4 原合同）；E3 使用已批准的 E2d 父提交。
_PHASE_ENV_VAR = "EPISODE_ASSESSMENT_PHASE"
_DEFAULT_PHASE = "E1"

# 设计/协议冻结身份（probe 实测，见 s4/probe-report.md；E1/E3 两阶段共用）。
_PINNED_DESIGN_HASH = (
    "59dc2dfcb1cf65f5c15b238d9cf77bc8453934e02491be2bbd33f5748f9989bf"
)
_PINNED_PROTOCOL_HASH = (
    "1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a"
)
_PROTOCOL_SHA = "a2160d998528ffbda05f80cabfe6d1eece70eeaf3cdda44283238e0172295a76"

# 阶段化基点合同：父 HEAD 与父 execution.py 源码 SHA 都必须精确匹配。
# 常量已用已批准 commit 对象核验（git cat-file -p <commit>:src/sim/episode/execution.py
# | sha256sum）；E1 父 7426776、E3 父 148a921（E2d 最终提交，tree 9ad6b5f…）。
_PHASE_CONTRACTS: dict[str, dict[str, object]] = {
    "E1": {
        "parent_head": "74267764e92ac6a8c5b0407507c7b9576e94ad71",
        "parent_execution_sha": (
            "d74994f853a3e0fa68c6659c7fcd7a073019fcba88256571aebf128ff9ed09fe"
        ),
        "require_new_execution": True,
        "description": "E1/S4 合同：父 HEAD=7426776，且新版本 execution.py 必须已接线",
    },
    "E3": {
        "parent_head": "148a921fca64452cd9b551ff3c1313bdff454cef",
        "parent_execution_sha": (
            "ea42c9d816c030f7b2fee409e72df901d698b3abc11c855267399f90b49ea3ab"
        ),
        "require_new_execution": False,
        "description": (
            "E3 合同：父 HEAD=148a921（E2d 已批准最终提交），"
            "允许业务 no_change 时父/新 execution.py 相同"
        ),
    },
}


@dataclass(frozen=True)
class _BaselineContract:
    """阶段化真实差分基点合同（父 HEAD + 父 execution.py 源码 SHA）。"""

    phase: str
    parent_head: str
    parent_execution_sha: str
    require_new_execution: bool
    description: str


def _resolve_baseline_contract() -> _BaselineContract:
    """解析 ``EPISODE_ASSESSMENT_PHASE``；缺省 E1，未知或空白一律 fail（不 skip）。"""
    raw = os.environ.get(_PHASE_ENV_VAR)
    if raw is None:
        phase = _DEFAULT_PHASE
    else:
        stripped = raw.strip()
        if not stripped:
            pytest.fail(
                f"{_PHASE_ENV_VAR}={raw!r} 为空白；不设置表示默认 E1，"
                "允许值只有 E1/E3；本测试不得 skip。",
                pytrace=False,
            )
        phase = stripped
    entry = _PHASE_CONTRACTS.get(phase)
    if entry is None:
        pytest.fail(
            f"{_PHASE_ENV_VAR}={raw!r} 非法；只允许 E1（默认，父 7426776）"
            "或 E3（Q0 冻结阶段，父 148a921）；本测试不得 skip。",
            pytrace=False,
        )
    return _BaselineContract(
        phase=phase,
        parent_head=str(entry["parent_head"]),
        parent_execution_sha=str(entry["parent_execution_sha"]),
        require_new_execution=bool(entry["require_new_execution"]),
        description=str(entry["description"]),
    )


_CAMPAIGN_ID_PATTERN = re.compile(r"^r1d-t7-[0-9a-f]{12}$")
_CAMPAIGN_REL_PATH = Path("configs/experiments/r1d_v12_tuning.yaml")

# 父/新必须同版本的物理/协议身份文件（真实回合输入同一性守卫）。
_IDENTITY_REL_FILES = (
    _CAMPAIGN_REL_PATH,
    Path("docs/experiments/design/r1d_v12_parallel_tuning.md"),
    Path("configs/scenarios/r1d_v12_active.yaml"),
    Path("configs/robots/r1d_right.yaml"),
    Path("configs/robots/r1d_v12_runtime_right.yaml"),
    Path("configs/rackets/blade100_v9_reference.yaml"),
    Path("configs/r1d_v12.yaml"),
    Path("src/robot/r1d_model_right.xml"),
    Path("src/sim/episode/evaluation_protocol.py"),
)

# 子进程内必须来自目标 root 的模块（防 PYTHONPATH/安装副本假通过）。
_PROJECT_MODULES = (
    "src.sim.v12_episode",
    "src.sim.episode.execution",
    "src.sim.episode.evaluation",
    "src.sim.episode.evaluation_protocol",
    "src.sim.episode.physics",
    "src.sim.episode.results",
    "src.sim.episode.types",
    "scripts.exp.r1d_tuning_schema",
    "scripts.exp.r1d_tuning_cases",
)
_FIXTURE_MODULES = (
    "src.sim.episode.evaluation",
    "src.sim.episode.evaluation_protocol",
)

# 冻结 case 身份（campaign P0 seed=10000，probe 实测）。
_EXPECTED_CASE: dict[str, Any] = {
    "case_id": "case-1ac13be132e2fd27",
    "seed": 10000,
    "p0": [-3.8160185389946992, 1.3905557692036017, 2.118855062514749],
    "v0": [
        -6.72966292355001,
        -1.9265609088207767,
        0.13824682921501363,
    ],
    "p_hit": [
        -11.765260169496713,
        -0.8851448645537207,
        1.1931842702780011,
    ],
}

# nominal 物理条件（PhysicsOverride.from_dict 的确定性输入）。
_EXPECTED_PHYSICS_CONDITION: dict[str, Any] = {
    "condition_id": "nominal",
    "damping_scale": 1.0,
    "armature_scale": 1.0,
    "racket_mass_scale": 1.0,
    "restitution": None,
    "notes": "标称",
    "apply_to": "execution_only",
}

# 默认评价协议 13 字段（fixture 输入构造用；与 EvaluationProtocol() 默认值一致）。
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

_MODES = ("torque", "position")
_PATHS = ("legacy", "evaluation")
_ARRAY_FIELDS = ("X", "U", "ball_pos", "ball_vel", "time", "racket_pos")
_SCALAR_FIELDS = (
    "robot_id",
    "mode",
    "joint_names",
    "dt",
    "racket_id",
    "hit_type",
    "hit_step",
    "active_contact",
    "passive_contact",
    "v_ee_at_hit",
    "p_ee_at_hit",
    "ball_pos_at_hit",
    "ball_out_speed",
    "ball_out_vy",
)

# meta 中参与比较的输入身份字段；其余 meta（root/head/status/modules/env/
# setup_s/wallclock/schema/python/platform/campaign_id/campaign_path）属于
# 代码身份、运行环境或路径，按 design §3.3 排除。
_META_COMPARED_KEYS = (
    "case",
    "mode",
    "path",
    "protocol",
    "protocol_hash",
    "physics_condition",
    "resolved",
    "design_hash",
)

# design §3.3 的 7 个墙钟路径 + evaluation.metrics.wall_time_s（恒 None 仍剔除）。
_METRICS_WALL_CLOCK_PATHS = (
    "wall_time_s",
    "first_plan_ms",
    "mpc_time_s",
    "phase_timings.total_s",
    "phase_timings.mpc_s",
    "r1d_artifact.episode.first_plan_ms",
    "r1d_artifact.episode.wall_time_s",
)
_EVALUATION_WALL_CLOCK_PATHS = ("metrics.wall_time_s",)

_ENV_RECORD_KEYS = (
    "PYTHONPATH",
    "PYTHONDONTWRITEBYTECODE",
    "PYTHONHASHSEED",
    "MPLBACKEND",
    "MUJOCO_GL",
    "MPLCONFIGDIR",
    "XDG_CACHE_HOME",
)

_ROUND_TIMEOUT_S = 1800
_FIXTURE_TIMEOUT_S = 600
_MAX_COLLECTED_DIFFS = 200
_MAX_REPORTED_DIFFS = 20

_REAL_SCHEMA = "s4_equivalence_round_v1"
_FIXTURE_SCHEMA = "s4_fixture_output_v1"

# fixture 八类（s0 goldens 同名对应 + R1-03 torque 恢复 + R1-01 边界），键即夹具名。
_FIXTURE_KEYS = (
    "eval_success_full",
    "eval_no_contact",
    "eval_main_safety_stop",
    "eval_nonfinite",
    "eval_contact_boundaries",
    "recovery_safety_reject",
    "recovery_execute_exception",
    "recovery_torque_hold",
)
_EVAL_NONFINITE_CASES = ("tcp_nan", "tau_overflow")

# R1-01 边界 fixture：contact_events 显式 None / 缺失键 / NaN / Inf 的逐 case 名称。
_BOUNDARY_CASE_NAMES = (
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

# fixture 输入的数组维度（R1D 单臂 7 DOF）。
NQ = 7
NU = 7
DT = 0.005

# 非有限值的 fixture 传输 token（与 s0 goldens 编码约定一致）。
_NONFINITE_TOKENS: dict[str, float] = {
    "NaN": math.nan,
    "Infinity": math.inf,
    "-Infinity": -math.inf,
}


# ---------------------------------------------------------------------------
# 环境门禁与 git 只读守卫
# ---------------------------------------------------------------------------


def _require_base_root() -> Path:
    """读取并校验父 checkout 绝对路径；任何缺失/无效都 pytest.fail（不 skip）。

    同时校验 ``EPISODE_ASSESSMENT_PHASE`` 合法（缺省 E1，允许 E1/E3），
    非法阶段值与无效 base 一样 fail，绝不 skip。

    Returns:
        已解析的父 checkout 绝对路径。

    Raises:
        pytest.fail.Exception: 未设置、空白、不存在、缺少仓库标记或与当前
            worktree 相同；或阶段值非法。异常类型即 ``pytest.fail``，
            测试不会被跳过。
    """
    _resolve_baseline_contract()
    raw = os.environ.get(_BASE_ENV_VAR)
    if raw is None or not raw.strip():
        pytest.fail(
            f"必须设置环境变量 {_BASE_ENV_VAR} 为父提交 checkout 的绝对路径，"
            "例如 EPISODE_ASSESSMENT_BASE=<父 worktree>；本测试不得 skip。",
            pytrace=False,
        )
    candidate = Path(raw.strip()).expanduser()
    try:
        resolved = candidate.resolve()
    except OSError as exc:  # pragma: no cover - 仅在极端文件系统下触发
        pytest.fail(
            f"{_BASE_ENV_VAR}={raw!r} 无法解析为路径：{exc}；本测试不得 skip。",
            pytrace=False,
        )
    if not resolved.is_dir():
        pytest.fail(
            f"{_BASE_ENV_VAR}={raw!r} 不是已存在目录；本测试不得 skip。",
            pytrace=False,
        )
    if not (resolved / _REPO_MARKER).is_file():
        pytest.fail(
            f"{_BASE_ENV_VAR}={raw!r} 缺少仓库标记 {_REPO_MARKER}，"
            "不是有效的父 checkout；本测试不得 skip。",
            pytrace=False,
        )
    if resolved == _REPO_ROOT.resolve():
        pytest.fail(
            f"{_BASE_ENV_VAR} 与当前 worktree 相同（{resolved}），差分无意义；"
            "请指向父提交 checkout。",
            pytrace=False,
        )
    return resolved


# 父目录干净性检查显式要求完整展开未跟踪文件：只写 `status --porcelain`
# 会受用户全局/仓库级 status.showUntrackedFiles 配置影响而漏掉未跟踪源码。
_GIT_STATUS_ARGS: tuple[str, ...] = (
    "status",
    "--porcelain",
    "--untracked-files=all",
)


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
    """返回 (HEAD, 完整展开未跟踪文件的 status --porcelain) 快照；失败为 None。"""
    return (_git(root, "rev-parse", "HEAD"), _git(root, *_GIT_STATUS_ARGS))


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


def _sha256_array(array: np.ndarray) -> str:
    """按 float64 连续内存字节返回数组 SHA256（逐位比较的基准）。"""
    contiguous = np.ascontiguousarray(array, dtype=np.float64)
    return _sha256_bytes(contiguous.tobytes())


def _module_records(
    root: Path,
    module_names: Sequence[str],
) -> dict[str, dict[str, str]]:
    """导入模块并记录其文件相对路径与 SHA256；来源必须在 root 内。

    Args:
        root: 目标 checkout 根目录。
        module_names: 需审计的模块名序列。

    Returns:
        模块名 → {"file": root 相对路径, "sha256": 摘要}。

    Raises:
        RuntimeError: 模块文件不在 root 下（说明解析到了其他副本）。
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
                f"{label} 模块 {name} SHA256 记录自相矛盾：记录={record.get('sha256')} "
                f"实际={actual}",
                pytrace=False,
            )


# ---------------------------------------------------------------------------
# JSON / 非有限值工具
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


# ---------------------------------------------------------------------------
# 严格比较（float 按 IEEE-754 位模式；bool/int/float 不互认；-0.0 逐位）
# ---------------------------------------------------------------------------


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
        f"{location}: {reason}；父={_describe_value(left)} 新={_describe_value(right)}"
    )


def _compare_values(left: Any, right: Any, path: str, diffs: list[str]) -> None:
    """递归比较两个 JSON 原生值并把差异追加到 diffs。"""
    if type(left) is not type(right):
        _append_diff(diffs, path, left, right, "类型不同")
        return
    if isinstance(left, float):
        if _float_bits(left) != _float_bits(right):
            _append_diff(diffs, path, left, right, "float 位模式不同")
        return
    if isinstance(left, dict):
        left_keys = set(left)
        right_keys = set(right)
        if left_keys != right_keys:
            missing = sorted(left_keys - right_keys)
            extra = sorted(right_keys - left_keys)
            _append_diff(
                diffs,
                path,
                left_keys,
                right_keys,
                f"字典键集不同（父独有={missing} 新独有={extra}）",
            )
        for key in sorted(left_keys & right_keys):
            _compare_values(
                left[key],
                right[key],
                f"{path}.{key}" if path else str(key),
                diffs,
            )
        return
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            _append_diff(diffs, path, left, right, f"长度不同（{len(left)} vs {len(right)}）")
        for index in range(min(len(left), len(right))):
            _compare_values(left[index], right[index], f"{path}[{index}]", diffs)
        return
    if left != right:
        _append_diff(diffs, path, left, right, "值不同")


def _assert_payloads_equal(left: Any, right: Any, label: str) -> None:
    """断言两个 JSON 原生 payload 逐位相等；失败时列出前 20 条差异路径。"""
    diffs: list[str] = []
    _compare_values(left, right, "", diffs)
    if not diffs:
        return
    shown = diffs[:_MAX_REPORTED_DIFFS]
    suffix = ""
    if len(diffs) > _MAX_REPORTED_DIFFS:
        suffix = (
            f"\n...（共收集 {len(diffs)} 条差异，仅显示前 "
            f"{_MAX_REPORTED_DIFFS} 条）"
        )
    pytest.fail(
        f"{label} 存在逐位差异：\n" + "\n".join(shown) + suffix,
        pytrace=False,
    )


def _drop_dotted_path(payload: Any, dotted: str) -> None:
    """按点路径删除字典键；路径缺失时静默（不同版本字段可能缺省）。"""
    parts = dotted.split(".")
    node = payload
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            return
        node = node[part]
    if isinstance(node, dict):
        node.pop(parts[-1], None)


def _prune_paths(payload: Any, dotted_paths: Sequence[str]) -> Any:
    """深拷贝后按点路径剔除墙钟字段，原 payload 不被修改。"""
    pruned = copy.deepcopy(payload)
    for dotted in dotted_paths:
        _drop_dotted_path(pruned, dotted)
    return pruned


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
# fixture 输入编码（纯 NumPy，复制 s0/generate_goldens.py 的确定性构造）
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
        raise ValueError(f"fixture 数组 dtype 必须为 float64：{encoded.get('dtype')!r}")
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
    """构造一个 evaluate_episode fixture 输入 payload。"""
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
        "execution": {
            "x_frames": int(history["x"].shape[0]),
            "u_tau_frames": int(history["u"].shape[0]),
            "ball_frames": int(history["ball_pos"].shape[0]),
            "tcp_frames": int(history["tcp"].shape[0]),
        },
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
    """构造 torque 恢复 fixture 的 3 帧状态（每帧 [q(7), qdot(7)]，逐字复制 s0）。"""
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
    """返回 torque 恢复 fixture 的 PD 增益（full(2.0)/full(3.0)，逐字复制 s0）。"""
    return (
        np.full((NU,), 2.0, dtype=np.float64),
        np.full((NU,), 3.0, dtype=np.float64),
    )


def _build_torque_recovery_input() -> dict[str, Any]:
    """构造 torque 恢复 fixture 输入（PD + mj_rne 前馈 bias + ctrlrange 裁剪全链路）。"""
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
    """构造单个 R1-01 边界 case 的 evaluate_episode 输入（仅 contact_events 变化）。"""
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
    """构造一个 run_recovery_hold fixture 输入 payload（torque 可带 PD 增益）。"""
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


def _build_fixture_bundle() -> dict[str, Any]:
    """构造 8 类 fixture 的完整输入 bundle（主进程写 JSON 用）。"""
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


# ---------------------------------------------------------------------------
# fixture 子进程执行用的 stub 与输出装饰
# ---------------------------------------------------------------------------


class _ExecutionStub:
    """recovery 用执行环境 stub：按序返回固定关节状态。"""

    def __init__(
        self,
        states: Sequence[np.ndarray],
        *,
        model: Any = None,
        data: Any = None,
    ) -> None:
        """states 为按序返回的状态；torque fixture 额外注入 MuJoCo model/data。"""
        self.NQ = NQ
        self.NU = NU
        self.model = model
        self.data = data
        self.states = [np.asarray(state, dtype=np.float64).copy() for state in states]
        self.state_calls = 0

    def get_arm_state(self) -> np.ndarray:
        """返回下一帧状态；越界后重复最后一帧。"""
        index = min(self.state_calls, len(self.states) - 1)
        self.state_calls += 1
        return self.states[index].copy()


class _SimExecuteStub:
    """recovery 用执行器 stub：记录控制序列，可在指定调用抛异常。"""

    def __init__(self, fail_at_call: int | None = None) -> None:
        self.fail_at_call = fail_at_call
        self.call_count = 0
        self.controls: list[np.ndarray] = []

    def execute(self, control: Any) -> None:
        """记录一次执行；命中失败调用时抛 RuntimeError("boom")。"""
        self.call_count += 1
        if self.fail_at_call is not None and self.call_count == self.fail_at_call:
            raise RuntimeError("boom")
        self.controls.append(np.array(control, dtype=np.float64, copy=True))


class _SafetyFilterStub:
    """recovery 用安全过滤器 stub：记录输入，可在指定调用拒绝。"""

    def __init__(
        self,
        reject_at_call: int | None = None,
        reject_reason: str = "tcp_speed",
    ) -> None:
        self.reject_at_call = reject_at_call
        self.reject_reason = reject_reason
        self.filter_calls = 0
        self.last_stop_reason: str | None = None
        self.inputs: list[tuple[np.ndarray, np.ndarray]] = []

    def filter(self, u: Any, arm_state: Any) -> tuple[np.ndarray, bool]:
        """返回 (控制量, 是否通过)；命中拒绝调用时置 last_stop_reason。"""
        index = self.filter_calls
        self.filter_calls += 1
        u_array = np.asarray(u, dtype=np.float64).copy()
        state_array = np.asarray(arm_state, dtype=np.float64).copy()
        self.inputs.append((u_array, state_array))
        if self.reject_at_call is not None and index == self.reject_at_call:
            self.last_stop_reason = self.reject_reason
            return u_array, False
        return u_array, True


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


def _capture_eval_case(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    evaluate_episode: Any,
    recovery_cls: Any,
) -> dict[str, Any]:
    """执行单个 evaluate 边界 case；异常也作为可对照结果记录（type/message）。

    边界契约要求父/新在两边的“成功或异常”行为完全一致：任何一边成功、另一边
    抛异常都算失败，因此这里把异常本身也编码成与正常输出同构的记录。
    """
    try:
        output = _execute_eval_spec(
            input_spec,
            protocol_cls=protocol_cls,
            evaluate_episode=evaluate_episode,
            recovery_cls=recovery_cls,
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


def _execute_eval_spec(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    evaluate_episode: Any,
    recovery_cls: Any,
) -> dict[str, Any]:
    """按 fixture 输入构造 fake prep/assembly 并调用 evaluate_episode。"""
    arrays = {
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
    prep = SimpleNamespace(
        execution=SimpleNamespace(
            NQ=int(input_spec["nq"]),
            NU=int(input_spec["nu"]),
        ),
        limits=SimpleNamespace(
            q_lower=_decode_array(input_spec["q_lower"]),
            q_upper=_decode_array(input_spec["q_upper"]),
            qdot_max=_decode_array(input_spec["qdot_max"]),
        ),
        dt=float(input_spec["dt"]),
    )
    sim_component = SimpleNamespace(
        X_history=[row.copy() for row in arrays["x_history"]],
        U_history=[row.copy() for row in arrays["u_history"]],
        ball_pos_history=[row.copy() for row in arrays["ball_pos_history"]],
        ball_vel_history=[row.copy() for row in arrays["ball_vel_history"]],
        contact_events=[
            dict(event) for event in _decode_loose_tree(input_spec["contact_events"])
        ],
        tcp_speed_history=[float(value) for value in arrays["tcp_speed_history"]],
        tau_history=[row.copy() for row in arrays["tau_history"]],
        history_includes_initial_state=bool(input_spec["history_includes_initial_state"]),
    )
    assembly = SimpleNamespace(
        sim_component=sim_component,
        safety=SimpleNamespace(last_stop_reason=input_spec["last_stop_reason"]),
    )
    protocol = protocol_cls.from_dict(input_spec["protocol"])
    recovery = recovery_cls(**input_spec["recovery"])
    return evaluate_episode(
        prep=prep,
        assembly=assembly,
        run_metrics=dict(input_spec["run_metrics"]),
        protocol=protocol,
        recovery=recovery,
        wall_time_s=input_spec["wall_time_s"],
    )


def _execute_recovery_spec(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    run_recovery_hold: Any,
) -> dict[str, Any]:
    """按 fixture 输入构造 stubs 并调用 run_recovery_hold，异常原样记录。"""
    prep_spec = input_spec["prep"]
    states = [_decode_array(encoded) for encoded in prep_spec["execution_states"]]
    hold_kp = (
        None
        if prep_spec["hold_kp"] is None
        else _decode_array(prep_spec["hold_kp"])
    )
    hold_kd = (
        None
        if prep_spec["hold_kd"] is None
        else _decode_array(prep_spec["hold_kd"])
    )
    hold_control_spec = prep_spec.get("hold_control")
    if hold_control_spec is None:
        execution_stub = _ExecutionStub(states)
    else:
        # torque fixture：在子进程内用内联 XML 重建 model/data，保持与父/新同环境。
        import mujoco

        model = mujoco.MjModel.from_xml_string(str(hold_control_spec["model_xml"]))
        data = mujoco.MjData(model)
        data.qpos[:] = _decode_array(hold_control_spec["q_ref"])
        data.qvel[:] = _decode_array(hold_control_spec["qdot_ref"])
        mujoco.mj_forward(model, data)
        expected_dims = (
            int(hold_control_spec["nq"]),
            int(hold_control_spec["nv"]),
            int(hold_control_spec["nu"]),
        )
        actual_dims = (int(model.nq), int(model.nv), int(model.nu))
        if actual_dims != expected_dims:
            raise ValueError(
                f"hold_control 模型维度不匹配：actual={actual_dims} "
                f"expected={expected_dims}"
            )
        execution_stub = _ExecutionStub(states, model=model, data=data)
    prep = SimpleNamespace(
        execution=execution_stub,
        limits=SimpleNamespace(
            q_lower=_decode_array(prep_spec["q_lower"]),
            q_upper=_decode_array(prep_spec["q_upper"]),
            qdot_max=_decode_array(prep_spec["qdot_max"]),
        ),
        dt=float(prep_spec["dt"]),
        is_position_mode=bool(prep_spec["position_mode"]),
        bundle=SimpleNamespace(
            hold_kp=hold_kp,
            hold_kd=hold_kd,
            # PT-R1-01：新恢复实现按 bundle 绑定的主动 dof 地址取前馈偏置；
            # 该 fixture 的执行模型为 NU 个主动关节（无球自由关节），地址即 0..NU-1。
            # 父实现（7426776）不读取该字段，额外属性对父/新对照无影响。
            active_dof_indices=np.arange(NU, dtype=np.int64),
        ),
    )
    behavior = input_spec["assembly_behavior"]
    sim_stub = _SimExecuteStub(fail_at_call=behavior["sim_execute_fail_at_call"])
    safety_stub = _SafetyFilterStub(
        reject_at_call=behavior["safety_reject_at_filter_call"],
        reject_reason=str(behavior["safety_reject_reason"]),
    )
    assembly = SimpleNamespace(
        sim_component=sim_stub,
        safety=safety_stub,
        mpc=SimpleNamespace(ball_unreachable=bool(behavior["mpc_ball_unreachable"])),
    )
    protocol = protocol_cls.from_dict(input_spec["protocol"])
    raised: Exception | None = None
    outcome: Any = None
    try:
        outcome = run_recovery_hold(
            prep=prep,
            assembly=assembly,
            protocol=protocol,
            run_metrics=dict(input_spec["run_metrics"]),
            start_step=input_spec["start_step"],
        )
    except Exception as exc:  # noqa: BLE001 - 契约要求原样记录异常类型/消息
        raised = exc
    output: dict[str, Any] = {
        "recovery_outcome": None if outcome is None else outcome.to_dict(),
        "outcome_returned": outcome is not None,
        "filter_calls": safety_stub.filter_calls,
        "execute_calls": sim_stub.call_count,
        "executed_controls": [_encode_array(row) for row in sim_stub.controls],
        "filter_inputs": [
            {
                "u_cmd": _encode_array(u_cmd),
                "arm_state": _encode_array(arm_state),
            }
            for u_cmd, arm_state in safety_stub.inputs
        ],
        "raised": raised is not None,
        "successful_execute_steps": len(sim_stub.controls),
    }
    if raised is not None:
        output["exception_type"] = type(raised).__name__
        output["exception_message"] = str(raised)
        output["exception_args"] = [_jsonable(arg) for arg in raised.args]
    return output


def _execute_fixture_bundle(
    fixtures: dict[str, Any],
    *,
    protocol_cls: Any,
    evaluate_episode: Any,
    run_recovery_hold: Any,
    recovery_cls: Any,
) -> dict[str, Any]:
    """执行完整 fixture bundle 并返回逐类输出（含严格 JSON/非有限记录）。"""
    results: dict[str, Any] = {}
    for key, spec in fixtures.items():
        kind = spec.get("kind")
        if kind == "eval":
            results[key] = {
                "kind": "eval",
                **_decorate_result(
                    _execute_eval_spec(
                        spec["input"],
                        protocol_cls=protocol_cls,
                        evaluate_episode=evaluate_episode,
                        recovery_cls=recovery_cls,
                    )
                ),
            }
        elif kind == "eval_cases":
            cases: dict[str, Any] = {}
            for case_name, case_input in spec["cases"].items():
                cases[case_name] = _decorate_result(
                    _execute_eval_spec(
                        case_input,
                        protocol_cls=protocol_cls,
                        evaluate_episode=evaluate_episode,
                        recovery_cls=recovery_cls,
                    )
                )
            results[key] = {"kind": "eval_cases", "cases": cases}
        elif kind == "eval_boundary_cases":
            boundary_cases: dict[str, Any] = {}
            for case_name, case_input in spec["cases"].items():
                boundary_cases[case_name] = _capture_eval_case(
                    case_input,
                    protocol_cls=protocol_cls,
                    evaluate_episode=evaluate_episode,
                    recovery_cls=recovery_cls,
                )
            results[key] = {"kind": "eval_boundary_cases", "cases": boundary_cases}
        elif kind == "recovery":
            results[key] = {
                "kind": "recovery",
                **_decorate_result(
                    _execute_recovery_spec(
                        spec["input"],
                        protocol_cls=protocol_cls,
                        run_recovery_hold=run_recovery_hold,
                    )
                ),
            }
        else:
            raise ValueError(f"未知 fixture kind：{kind!r}")
    return results


def _execute_facade_supplement(
    fixtures: dict[str, Any],
    *,
    protocol_cls: Any,
    contact_success: Any,
    evaluate_unreachable: Any,
) -> dict[str, Any]:
    """补充调用 facade 的 contact_success / evaluate_unreachable（同一组名字）。"""
    success_input = fixtures["eval_success_full"]["input"]
    protocol = protocol_cls.from_dict(success_input["protocol"])
    events = _decode_loose_tree(success_input["contact_events"])
    return {
        "contact_success_success_full": contact_success(events, protocol),
        "unreachable_default": evaluate_unreachable(protocol),
        "unreachable_custom": evaluate_unreachable(protocol, reason="no_hit_window"),
    }


# ---------------------------------------------------------------------------
# 真实回合子进程
# ---------------------------------------------------------------------------


def _run_round_child(root: Path, mode: str, path: str, seed: int, out: Path) -> int:
    """在目标 root 内执行一个真实回合，落盘 npz/json 证据。"""
    total_start = time.perf_counter()
    root = root.resolve()
    out = _prepare_output_dir(root, out)
    _bootstrap_child(root)
    status_before = _git(root, "status", "--porcelain")
    head_before = _git(root, "rev-parse", "HEAD")
    if status_before is None or head_before is None:
        raise SystemExit(f"无法读取 git 状态：{root}")

    setup_start = time.perf_counter()
    module_records = _module_records(root, _PROJECT_MODULES)
    from scripts.exp.r1d_tuning_cases import build_cases, resolve_mode_config
    from scripts.exp.r1d_tuning_schema import load_campaign
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.physics import PhysicsOverride
    from src.sim.v12_episode import run_v12_episode

    campaign_path = root / _CAMPAIGN_REL_PATH
    campaign = load_campaign(campaign_path)
    matched = [case for case in build_cases(campaign, "P0") if int(case.seed) == int(seed)]
    if len(matched) != 1:
        raise SystemExit(f"P0 中 seed={seed} 的 case 命中 {len(matched)} 个，期望 1 个")
    case = matched[0]
    case_payload = {
        "case_id": str(case.case_id),
        "seed": int(case.seed),
        "p0": [float(value) for value in np.asarray(case.p0).reshape(-1)],
        "v0": [float(value) for value in np.asarray(case.v0).reshape(-1)],
        "p_hit": [float(value) for value in np.asarray(case.p_hit).reshape(-1)],
    }
    if case_payload != _EXPECTED_CASE:
        raise SystemExit(
            f"冻结 case 身份不符：实际={case_payload!r} 期望={_EXPECTED_CASE!r}"
        )
    config = resolve_mode_config(
        campaign,
        mode,
        {},
        seed=int(case.seed),
        output=str(out / "episode_output"),
    )
    nominal = next(
        condition for condition in campaign.physical_conditions if condition.is_nominal
    )
    protocol = EvaluationProtocol() if path == "evaluation" else None
    physics_override = PhysicsOverride.from_dict(nominal.to_dict())
    p0 = np.asarray(case.p0, dtype=np.float64)
    v0 = np.asarray(case.v0, dtype=np.float64)

    meta: dict[str, Any] = {
        "schema": _REAL_SCHEMA,
        "root": str(root),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "env": {key: os.environ.get(key) for key in _ENV_RECORD_KEYS},
        "head_before": head_before,
        "status_before": status_before,
        "modules": module_records,
        "campaign_path": str(campaign_path),
        "campaign_id": campaign.campaign_id,
        "design_hash": campaign.design_hash,
        "protocol_hash": campaign.evaluation_protocol.hash,
        "case": case_payload,
        "mode": mode,
        "path": path,
        "resolved": {
            "actuator_mode": str(config.actuator_mode),
            "seed": None if config.seed is None else int(config.seed),
            "solver_backend": str(config.solver_backend),
            "position_mode": bool(config.mpc_config.get("is_position_mode", False)),
        },
        "protocol": None if protocol is None else protocol.to_dict(),
        "physics_condition": nominal.to_dict(),
    }
    meta["setup_s"] = time.perf_counter() - setup_start

    run_start = time.perf_counter()
    import mujoco

    result = run_v12_episode(
        config,
        ball_initial_state=(p0, v0),
        evaluation_protocol=protocol,
        physics_override=physics_override,
        first_plan_flight=False,
    )
    run_s = time.perf_counter() - run_start

    arrays = {
        name: np.ascontiguousarray(getattr(result, name), dtype=np.float64)
        for name in _ARRAY_FIELDS
    }
    tag = f"{mode}-{path}"
    npz_path = out / f"{tag}.npz"
    np.savez_compressed(npz_path, **arrays)

    evaluation = None if result.evaluation is None else _jsonable(result.evaluation)
    metrics = _jsonable(result.metrics)
    physics_snapshot = (
        None if result.physics_snapshot is None else _jsonable(result.physics_snapshot)
    )
    meta.update(
        {
            "mujoco_version": getattr(mujoco, "__version__", "unknown"),
            "head_after": _git(root, "rev-parse", "HEAD"),
            "status_after": _git(root, "status", "--porcelain"),
            "readonly_ok": (
                _git(root, "rev-parse", "HEAD") == head_before
                and _git(root, "status", "--porcelain") == status_before
            ),
            "wallclock": {
                "setup_s": meta["setup_s"],
                "run_s": run_s,
                "total_s": time.perf_counter() - total_start,
            },
        }
    )
    payload: dict[str, Any] = {
        "meta": meta,
        "arrays": {
            name: {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
                "sha256": _sha256_array(array),
                "size": int(array.size),
            }
            for name, array in arrays.items()
        },
        "scalars": {name: _jsonable(getattr(result, name)) for name in _SCALAR_FIELDS},
        "metrics": metrics,
        "evaluation": evaluation,
        "physics_snapshot": physics_snapshot,
        "nonfinite_paths": {
            "metrics": _nonfinite_paths(metrics, "metrics"),
            "evaluation": _nonfinite_paths(evaluation, "evaluation"),
            "physics_snapshot": _nonfinite_paths(physics_snapshot, "physics_snapshot"),
        },
        "strict_json": {
            "metrics": _strict_json_record(metrics),
            "evaluation": _strict_json_record(evaluation),
            "physics_snapshot": _strict_json_record(physics_snapshot),
        },
        "npz": npz_path.as_posix(),
    }
    json_path = out / f"{tag}.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=True),
        encoding="utf-8",
    )
    logger.info(
        "回合完成 root=%s tag=%s setup=%.2fs run=%.2fs readonly_ok=%s",
        root,
        tag,
        meta["setup_s"],
        run_s,
        meta["readonly_ok"],
    )
    if not meta["readonly_ok"]:
        logger.error("root git 状态变化，疑似写入目标 checkout：%s", root)
        return 3
    return 0


# ---------------------------------------------------------------------------
# fixture 子进程
# ---------------------------------------------------------------------------


def _run_fixture_child(root: Path, fixtures_path: Path, out: Path) -> int:
    """在目标 root 下执行 fixture bundle 并落盘输出 JSON。"""
    root = root.resolve()
    out = _prepare_output_dir(root, out)
    fixtures_path = fixtures_path.resolve()
    _bootstrap_child(root)
    status_before = _git(root, "status", "--porcelain")
    head_before = _git(root, "rev-parse", "HEAD")
    if status_before is None or head_before is None:
        raise SystemExit(f"无法读取 git 状态：{root}")

    module_records = _module_records(root, _FIXTURE_MODULES)
    from src.sim.episode.evaluation import (
        RecoveryOutcome,
        contact_success,
        evaluate_episode,
        evaluate_unreachable,
        run_recovery_hold,
    )
    from src.sim.episode.evaluation_protocol import EvaluationProtocol

    raw = fixtures_path.read_bytes()
    input_sha = _sha256_bytes(raw)
    fixtures = json.loads(raw.decode("utf-8"))
    results = _execute_fixture_bundle(
        fixtures,
        protocol_cls=EvaluationProtocol,
        evaluate_episode=evaluate_episode,
        run_recovery_hold=run_recovery_hold,
        recovery_cls=RecoveryOutcome,
    )
    supplement_outputs = _execute_facade_supplement(
        fixtures,
        protocol_cls=EvaluationProtocol,
        contact_success=contact_success,
        evaluate_unreachable=evaluate_unreachable,
    )
    supplement = {
        "outputs": _jsonable(supplement_outputs),
        "strict_json": _strict_json_record(_encode_loose_tree(_jsonable(supplement_outputs))),
        "nonfinite_paths": _nonfinite_paths(_jsonable(supplement_outputs)),
    }

    head_after = _git(root, "rev-parse", "HEAD")
    status_after = _git(root, "status", "--porcelain")
    readonly_ok = head_after == head_before and status_after == status_before
    payload = {
        "schema": _FIXTURE_SCHEMA,
        "root": str(root),
        "python": sys.version,
        "python_executable": sys.executable,
        "modules": module_records,
        "head_before": head_before,
        "head_after": head_after,
        "status_before": status_before,
        "status_after": status_after,
        "readonly_ok": readonly_ok,
        "input_sha256": input_sha,
        "fixtures": results,
        "supplement": supplement,
    }
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "fixture-output.json"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=True),
        encoding="utf-8",
    )
    logger.info("fixture 完成 root=%s readonly_ok=%s out=%s", root, readonly_ok, json_path)
    if not readonly_ok:
        logger.error("root git 状态变化，疑似写入目标 checkout：%s", root)
        return 3
    return 0


# ---------------------------------------------------------------------------
# 子进程入口
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """构造子进程参数解析器。"""
    parser = argparse.ArgumentParser(description="父/新版本差分测试子进程（E1/S4 默认，E3 阶段）")
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument("--run-round", action="store_true", help="执行一个真实回合")
    mode_group.add_argument("--run-fixture", action="store_true", help="执行 fixture bundle")
    parser.add_argument("--root", type=Path, required=True, help="目标 checkout 根目录")
    parser.add_argument("--out", type=Path, required=True, help="证据输出目录（不得在 root 内）")
    parser.add_argument("--mode", choices=_MODES, help="执行器模式（--run-round 必填）")
    parser.add_argument("--path", choices=_PATHS, help="评价路径（--run-round 必填）")
    parser.add_argument("--seed", type=int, default=10000, help="P0 case seed")
    parser.add_argument("--fixtures", type=Path, help="fixture 输入 JSON（--run-fixture 必填）")
    return parser


def _main(argv: Sequence[str] | None = None) -> int:
    """子进程入口：按参数执行真实回合或 fixture bundle。"""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.run_round:
        if args.mode is None or args.path is None:
            parser.error("--run-round 需要 --mode 与 --path")
        return _run_round_child(
            args.root,
            mode=str(args.mode),
            path=str(args.path),
            seed=int(args.seed),
            out=args.out,
        )
    if args.fixtures is None:
        parser.error("--run-fixture 需要 --fixtures")
    return _run_fixture_child(args.root, args.fixtures, args.out)


# ---------------------------------------------------------------------------
# 父进程侧：真实回合 payload 校验与比较
# ---------------------------------------------------------------------------


def _load_round_arrays(npz_path: Path) -> dict[str, np.ndarray]:
    """读取 npz 中的 6 个历史数组（独立副本）。"""
    with np.load(npz_path) as data:
        return {name: np.array(data[name], dtype=np.float64, copy=True) for name in data.files}


def _validate_round_payload(
    payload: dict[str, Any],
    arrays: dict[str, np.ndarray],
    root: Path,
    mode: str,
    path: str,
    label: str,
) -> None:
    """校验单回合证据自洽性（模块来源、只读、数组、严格 JSON、路径协议）。"""
    root = root.resolve()
    meta = payload.get("meta")
    if not isinstance(meta, dict) or meta.get("schema") != _REAL_SCHEMA:
        pytest.fail(f"{label} meta.schema 非法：{payload.get('meta')!r}", pytrace=False)
    if meta.get("python_executable") != sys.executable:
        pytest.fail(
            f"{label} 子进程解释器不符：{meta.get('python_executable')!r} "
            f"期望 {sys.executable!r}",
            pytrace=False,
        )
    if meta.get("root") != str(root):
        pytest.fail(f"{label} meta.root 不符：{meta.get('root')!r} 期望 {root}", pytrace=False)
    if meta.get("mode") != mode or meta.get("path") != path:
        pytest.fail(
            f"{label} mode/path 不符：{meta.get('mode')!r}/{meta.get('path')!r}",
            pytrace=False,
        )
    if meta.get("readonly_ok") is not True:
        pytest.fail(f"{label} 子进程报告 root 被写盘（readonly_ok=False）", pytrace=False)
    if meta.get("head_before") != meta.get("head_after"):
        pytest.fail(f"{label} HEAD 前后不一致", pytrace=False)
    if meta.get("status_before") != meta.get("status_after"):
        pytest.fail(f"{label} git status 前后不一致", pytrace=False)
    env_record = meta.get("env") or {}
    if env_record.get("PYTHONPATH") != str(root):
        pytest.fail(
            f"{label} 子进程 PYTHONPATH 未覆盖为 root：{env_record.get('PYTHONPATH')!r}",
            pytrace=False,
        )
    _validate_module_records(root, meta.get("modules") or {}, _PROJECT_MODULES, label)

    recorded_arrays = payload.get("arrays")
    if not isinstance(recorded_arrays, dict) or set(recorded_arrays) != set(_ARRAY_FIELDS):
        pytest.fail(
            f"{label} 数组字段集合不符：{sorted(recorded_arrays) if isinstance(recorded_arrays, dict) else recorded_arrays!r}",
            pytrace=False,
        )
    if set(arrays) != set(_ARRAY_FIELDS):
        pytest.fail(f"{label} npz 数组字段集合不符：{sorted(arrays)}", pytrace=False)
    for name in _ARRAY_FIELDS:
        array = arrays[name]
        record = recorded_arrays[name]
        if array.dtype != np.float64:
            pytest.fail(f"{label} 数组 {name} dtype={array.dtype}，期望 float64", pytrace=False)
        if list(array.shape) != list(record.get("shape", [])):
            pytest.fail(
                f"{label} 数组 {name} shape 记录不符：{record.get('shape')} vs {list(array.shape)}",
                pytrace=False,
            )
        if int(record.get("size", -1)) != int(array.size):
            pytest.fail(
                f"{label} 数组 {name} size 记录不符：{record.get('size')} vs {array.size}",
                pytrace=False,
            )
        actual_sha = _sha256_array(array)
        if record.get("sha256") != actual_sha:
            pytest.fail(
                f"{label} 数组 {name} SHA256 记录与 npz 自相矛盾："
                f"{record.get('sha256')} vs {actual_sha}",
                pytrace=False,
            )

    nonfinite = payload.get("nonfinite_paths") or {}
    if not isinstance(nonfinite, dict) or set(nonfinite) != {
        "metrics",
        "evaluation",
        "physics_snapshot",
    }:
        pytest.fail(f"{label} nonfinite_paths 结构非法：{nonfinite!r}", pytrace=False)
    for section, paths in nonfinite.items():
        if paths:
            pytest.fail(
                f"{label} {section} 含非有限值（前 10 条）：{list(paths)[:10]}",
                pytrace=False,
            )
    strict_records = payload.get("strict_json") or {}
    if set(strict_records) != {"metrics", "evaluation", "physics_snapshot"}:
        pytest.fail(f"{label} strict_json 结构非法：{strict_records!r}", pytrace=False)
    for section, record in strict_records.items():
        if not isinstance(record, dict) or record.get("ok") is not True:
            pytest.fail(
                f"{label} {section} 严格 JSON 序列化失败：{record!r}",
                pytrace=False,
            )

    x_array = arrays["X"]
    u_array = arrays["U"]
    if x_array.ndim != 2 or x_array.shape[0] < 2:
        pytest.fail(f"{label} X 形状不足以证明真实回合：{x_array.shape}", pytrace=False)
    if u_array.ndim != 2 or u_array.shape[0] < 2:
        pytest.fail(f"{label} U 形状不足以证明真实回合：{u_array.shape}", pytrace=False)
    if x_array.shape[1] != 14 or u_array.shape[1] != 7:
        pytest.fail(
            f"{label} R1D 数组宽度不符：X{x_array.shape} U{u_array.shape}",
            pytrace=False,
        )
    if arrays["time"].ndim != 1 or arrays["time"].shape[0] != x_array.shape[0]:
        pytest.fail(f"{label} time 形状不符：{arrays['time'].shape}", pytrace=False)
    if arrays["racket_pos"].shape != (x_array.shape[0], 3):
        pytest.fail(
            f"{label} racket_pos 形状不符：{arrays['racket_pos'].shape}",
            pytrace=False,
        )

    evaluation = payload.get("evaluation")
    if path == "legacy":
        if evaluation is not None:
            pytest.fail(f"{label} legacy 路径不应产生 evaluation：{evaluation!r}", pytrace=False)
    else:
        if not isinstance(evaluation, dict):
            pytest.fail(f"{label} evaluation 路径缺少 evaluation 字典", pytrace=False)
        if evaluation.get("protocol_hash") != _PINNED_PROTOCOL_HASH:
            pytest.fail(
                f"{label} evaluation.protocol_hash 不符：{evaluation.get('protocol_hash')!r}",
                pytrace=False,
            )
        if int(evaluation.get("total_steps", 0)) <= 0:
            pytest.fail(
                f"{label} evaluation.total_steps 非正：{evaluation.get('total_steps')!r}",
                pytrace=False,
            )
        if "recovery" not in evaluation:
            pytest.fail(f"{label} evaluation 缺少 recovery 字段", pytrace=False)


def _validate_expected_meta(meta: dict[str, Any], label: str) -> None:
    """校验 meta 的冻结输入身份（case/design/protocol/campaign_id/协议有无）。"""
    if meta.get("case") != _EXPECTED_CASE:
        pytest.fail(
            f"{label} 冻结 case 身份不符：实际={meta.get('case')!r} 期望={_EXPECTED_CASE!r}",
            pytrace=False,
        )
    if meta.get("design_hash") != _PINNED_DESIGN_HASH:
        pytest.fail(
            f"{label} design_hash 不符：{meta.get('design_hash')!r}",
            pytrace=False,
        )
    if meta.get("protocol_hash") != _PINNED_PROTOCOL_HASH:
        pytest.fail(
            f"{label} campaign protocol_hash 不符：{meta.get('protocol_hash')!r}",
            pytrace=False,
        )
    if meta.get("physics_condition") != _EXPECTED_PHYSICS_CONDITION:
        pytest.fail(
            f"{label} physics_condition 不符：{meta.get('physics_condition')!r}",
            pytrace=False,
        )
    campaign_id = str(meta.get("campaign_id", ""))
    if not _CAMPAIGN_ID_PATTERN.match(campaign_id):
        pytest.fail(
            f"{label} campaign_id 不符合 ^r1d-t7-[0-9a-f]{{12}}$：{campaign_id!r}",
            pytrace=False,
        )
    path = meta.get("path")
    protocol = meta.get("protocol")
    if path == "legacy" and protocol is not None:
        pytest.fail(f"{label} legacy 路径不应携带 protocol", pytrace=False)
    if path == "evaluation" and protocol is None:
        pytest.fail(f"{label} evaluation 路径缺少 protocol", pytrace=False)


def _assert_round_identity(
    parent: dict[str, Any],
    new: dict[str, Any],
    label: str,
) -> None:
    """断言父/新输入身份一致（case/design/protocol/physics/resolved 等）。"""
    _validate_expected_meta(parent["meta"], f"{label} 父版本")
    _validate_expected_meta(new["meta"], f"{label} 新版本")
    parent_identity = {key: parent["meta"].get(key) for key in _META_COMPARED_KEYS}
    new_identity = {key: new["meta"].get(key) for key in _META_COMPARED_KEYS}
    _assert_payloads_equal(parent_identity, new_identity, f"{label} 输入身份")


def _array_difference_message(
    left: np.ndarray,
    right: np.ndarray,
    label: str,
) -> str:
    """返回数组逐位差异摘要（前 20 个位置）。"""
    left_bits = np.ascontiguousarray(left, dtype=np.float64).view(np.uint64)
    right_bits = np.ascontiguousarray(right, dtype=np.float64).view(np.uint64)
    positions = np.flatnonzero(left_bits.reshape(-1) != right_bits.reshape(-1))
    lines = [
        f"{label} 数组逐位不同：共 {positions.size} 处（shape={left.shape}）",
    ]
    for flat in positions[:20]:
        index = tuple(int(item) for item in np.unravel_index(int(flat), left.shape))
        lines.append(
            f"  索引 {index}: 父={left[index]!r} "
            f"(bits={_float_bits(float(left[index])).hex()}) "
            f"新={right[index]!r} "
            f"(bits={_float_bits(float(right[index])).hex()})"
        )
    if positions.size > 20:
        lines.append(f"  ...（共 {positions.size} 处，仅显示前 20 处）")
    return "\n".join(lines)


def _assert_arrays_identical(
    parent: dict[str, Any],
    new: dict[str, Any],
    label: str,
) -> None:
    """逐位比较 6 个历史数组（shape/dtype/字节 SHA256），并校验记录自洽。"""
    parent_arrays = parent["arrays"]
    new_arrays = new["arrays"]
    parent_records = parent["payload"]["arrays"]
    new_records = new["payload"]["arrays"]
    for name in _ARRAY_FIELDS:
        left = parent_arrays[name]
        right = new_arrays[name]
        if left.dtype != np.float64 or right.dtype != np.float64:
            pytest.fail(
                f"{label} 数组 {name} dtype 非 float64：{left.dtype}/{right.dtype}",
                pytrace=False,
            )
        if left.shape != right.shape:
            pytest.fail(
                f"{label} 数组 {name} shape 不同：{left.shape} vs {right.shape}",
                pytrace=False,
            )
        left_sha = _sha256_array(left)
        right_sha = _sha256_array(right)
        if parent_records[name].get("sha256") != left_sha:
            pytest.fail(f"{label} 数组 {name} 父记录 sha 与 npz 不符", pytrace=False)
        if new_records[name].get("sha256") != right_sha:
            pytest.fail(f"{label} 数组 {name} 新记录 sha 与 npz 不符", pytrace=False)
        if left_sha != right_sha:
            pytest.fail(
                _array_difference_message(left, right, f"{label} {name}"),
                pytrace=False,
            )


def _comparable_round(payload: dict[str, Any]) -> dict[str, Any]:
    """构造真实回合的可比较投影（仅剔除墙钟路径与 meta 代码身份/环境）。"""
    meta = payload["meta"]
    evaluation = payload["evaluation"]
    if evaluation is not None:
        evaluation = _prune_paths(evaluation, _EVALUATION_WALL_CLOCK_PATHS)
    return {
        "meta": {key: meta.get(key) for key in _META_COMPARED_KEYS},
        "arrays": payload["arrays"],
        "scalars": payload["scalars"],
        "metrics": _prune_paths(payload["metrics"], _METRICS_WALL_CLOCK_PATHS),
        "evaluation": evaluation,
        "physics_snapshot": payload["physics_snapshot"],
    }


def _assert_clean_parent_status(base_root: Path) -> None:
    """要求父 checkout 是干净基线（显式展开未跟踪文件，不依赖 Git 全局配置）。

    只检查父目录；当前开发 worktree 允许携带待审修改参与差分。
    显式传 ``--untracked-files=all``，避免用户全局/仓库级
    ``status.showUntrackedFiles=no`` 让未跟踪源码（如模块遮蔽
    ``src/ilqt/solver/__init__.py``）从门禁前漏掉。

    Raises:
        pytest.fail.Exception: ``status`` 读取失败或非空。
    """
    parent_status = _git(base_root, *_GIT_STATUS_ARGS)
    if parent_status is None:
        pytest.fail(
            "无法读取父 checkout 的 git status --porcelain "
            f"--untracked-files=all（父可能是非 git 目录或 git 不可用）："
            f"{base_root!r}；本测试不得 skip。",
            pytrace=False,
        )
    if parent_status:
        pytest.fail(
            "父 checkout 不是干净基线：git status --porcelain "
            "--untracked-files=all 非空（显式展开未跟踪文件，不依赖 "
            "status.showUntrackedFiles 配置），真实差分要求父为已批准固定提交的"
            "干净只读 checkout；"
            f"实际状态={parent_status!r}。仅父目录要求干净，当前开发 "
            "worktree 的待审修改允许存在；本测试不得 skip。",
            pytrace=False,
        )


def _assert_real_round_preconditions(
    base_root: Path,
    contract: _BaselineContract,
) -> None:
    """真实差分前置条件：父 HEAD/execution 冻结、阶段接线要求、身份同版本。

    Args:
        base_root: ``EPISODE_ASSESSMENT_BASE`` 指向的父 checkout。
        contract: 由 ``_resolve_baseline_contract`` 解析出的阶段基点合同。

    Raises:
        pytest.fail.Exception: 父 checkout 的 ``git status --porcelain
            --untracked-files=all`` 读取失败或非空（父不是干净基线）、
            父 HEAD 或父 execution.py SHA 与阶段合同不符、新 execution.py
            缺失、E1 阶段父/新 execution.py 相同、物理/协议身份文件不一致
            或协议 SHA 漂移。全部 fail，绝不 skip。
    """
    # 先要求父 checkout 是干净基线：固定提交的只读 checkout 不允许既有改动。
    _assert_clean_parent_status(base_root)
    base_head = _git(base_root, "rev-parse", "HEAD")
    if base_head != contract.parent_head:
        pytest.fail(
            f"{contract.phase} 阶段父 checkout HEAD 不符：实际={base_head!r} "
            f"期望={contract.parent_head}（{contract.description}）",
            pytrace=False,
        )
    parent_execution = _sha256_file(base_root / "src/sim/episode/execution.py")
    new_execution = _sha256_file(_REPO_ROOT / "src/sim/episode/execution.py")
    if parent_execution != contract.parent_execution_sha:
        pytest.fail(
            f"{contract.phase} 阶段父 execution.py SHA 不符（父 checkout 可能被改动）："
            f"{parent_execution!r} 期望={contract.parent_execution_sha}",
            pytrace=False,
        )
    if new_execution is None:
        pytest.fail(
            "当前 worktree 缺少 src/sim/episode/execution.py，无法做真实差分；"
            "本测试不得 skip。",
            pytrace=False,
        )
    if contract.require_new_execution and new_execution == parent_execution:
        pytest.fail(
            "S3 尚未完成（E1 阶段）：src/sim/episode/execution.py 的父/新 SHA 相同"
            f"（{parent_execution}），新版本还未接线 capture→evaluate，"
            "此时跑真实差分是假通过。请等待 S3 完成后再运行本测试（本测试不 skip）。"
            "若当前任务是 E3 no_change，请显式设置 "
            f"{_PHASE_ENV_VAR}=E3 并指向已批准 E2d 父 checkout。",
            pytrace=False,
        )
    for relative in _IDENTITY_REL_FILES:
        parent_sha = _sha256_file(base_root / relative)
        new_sha = _sha256_file(_REPO_ROOT / relative)
        if parent_sha is None or new_sha is None or parent_sha != new_sha:
            pytest.fail(
                f"物理/协议身份文件必须父/新同版本：{relative.as_posix()} "
                f"父={parent_sha!r} 新={new_sha!r}",
                pytrace=False,
            )
    protocol_sha = _sha256_file(_REPO_ROOT / "src/sim/episode/evaluation_protocol.py")
    if protocol_sha != _PROTOCOL_SHA:
        pytest.fail(
            f"evaluation_protocol.py SHA 不符（协议被改动）：{protocol_sha!r}",
            pytrace=False,
        )


def _run_real_round(
    root: Path,
    *,
    mode: str,
    path: str,
    out_dir: Path,
    cache_dir: Path,
    label: str,
) -> dict[str, Any]:
    """父进程侧：启动一个真实回合子进程并校验/加载证据。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{mode}-{path}"
    argv = [
        "--run-round",
        "--root",
        str(root.resolve()),
        "--mode",
        mode,
        "--path",
        path,
        "--seed",
        str(_EXPECTED_CASE["seed"]),
        "--out",
        str(out_dir.resolve()),
    ]
    completed = _invoke_child(
        argv,
        root=root,
        cache_dir=cache_dir,
        timeout=_ROUND_TIMEOUT_S,
    )
    if completed.returncode != 0:
        pytest.fail(_child_failure_message(completed, label), pytrace=False)
    json_path = out_dir / f"{tag}.json"
    npz_path = out_dir / f"{tag}.npz"
    if not json_path.is_file() or not npz_path.is_file():
        pytest.fail(f"{label} 子进程未落盘证据：{json_path} / {npz_path}", pytrace=False)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    arrays = _load_round_arrays(npz_path)
    _validate_round_payload(payload, arrays, root, mode, path, label)
    episode_output = out_dir / "episode_output"
    if episode_output.exists():
        pytest.fail(
            f"{label} 出现非预期磁盘产物 {episode_output}（run_v12_episode "
            "dump_trajectory=None 时不应写 episode 产物）",
            pytrace=False,
        )
    return {
        "payload": payload,
        "arrays": arrays,
        "json_path": json_path,
        "npz_path": npz_path,
    }


# ---------------------------------------------------------------------------
# 父进程侧：fixture 子进程校验与比较
# ---------------------------------------------------------------------------


def _validate_fixture_payload(
    payload: dict[str, Any],
    root: Path,
    expected_input_sha: str,
    label: str,
) -> None:
    """校验 fixture 子进程证据（schema/解释器/输入 sha/只读/模块/键集）。"""
    root = root.resolve()
    if payload.get("schema") != _FIXTURE_SCHEMA:
        pytest.fail(f"{label} fixture schema 非法：{payload.get('schema')!r}", pytrace=False)
    if payload.get("python_executable") != sys.executable:
        pytest.fail(
            f"{label} 子进程解释器不符：{payload.get('python_executable')!r}",
            pytrace=False,
        )
    if payload.get("root") != str(root):
        pytest.fail(f"{label} fixture root 不符：{payload.get('root')!r}", pytrace=False)
    if payload.get("input_sha256") != expected_input_sha:
        pytest.fail(
            f"{label} fixture 输入 SHA256 不符：{payload.get('input_sha256')!r} "
            f"期望 {expected_input_sha}",
            pytrace=False,
        )
    if payload.get("readonly_ok") is not True:
        pytest.fail(f"{label} fixture 子进程报告 root 被写盘", pytrace=False)
    if payload.get("head_before") != payload.get("head_after"):
        pytest.fail(f"{label} fixture HEAD 前后不一致", pytrace=False)
    if payload.get("status_before") != payload.get("status_after"):
        pytest.fail(f"{label} fixture git status 前后不一致", pytrace=False)
    _validate_module_records(root, payload.get("modules") or {}, _FIXTURE_MODULES, label)
    fixtures = payload.get("fixtures") or {}
    if set(fixtures) != set(_FIXTURE_KEYS):
        pytest.fail(
            f"{label} fixture 键集不符：期望 {sorted(_FIXTURE_KEYS)} 实际 {sorted(fixtures)}",
            pytrace=False,
        )
    supplement = payload.get("supplement") or {}
    if not isinstance(supplement, dict) or "outputs" not in supplement:
        pytest.fail(f"{label} 缺少 facade 补充输出", pytrace=False)


def _assert_output_guards(record: dict[str, Any], label: str) -> None:
    """断言 fixture 输出的严格 JSON 成功且不含非有限值。"""
    strict = record.get("strict_json") or {}
    if strict.get("ok") is not True:
        pytest.fail(f"{label} 严格 JSON 失败：{strict.get('error')!r}", pytrace=False)
    if "encoded" not in record or "output" not in record:
        pytest.fail(f"{label} 缺少 output/encoded 字段", pytrace=False)
    paths = record.get("nonfinite_paths") or []
    if paths:
        pytest.fail(
            f"{label} 输出含非有限值（前 10 条）：{paths[:10]}",
            pytrace=False,
        )


def _assert_fixture_semantics(fixtures: dict[str, Any], label: str) -> None:
    """断言 8 类 fixture 确实走到目标分支（防止 harness 空转假通过）。"""
    success = fixtures["eval_success_full"]["output"]
    if success.get("status") != "ok" or success.get("failure_reason") is not None:
        pytest.fail(
            f"{label}.eval_success_full 期望 ok/None，实际 "
            f"{success.get('status')!r}/{success.get('failure_reason')!r}",
            pytrace=False,
        )
    if success.get("contact_success") is not True:
        pytest.fail(f"{label}.eval_success_full 未识别接接触成功", pytrace=False)
    if success.get("safe_complete_success") is not True:
        pytest.fail(f"{label}.eval_success_full 未判定安全完成成功", pytrace=False)

    no_contact = fixtures["eval_no_contact"]["output"]
    expected_no_contact = "no_qualified_contact:no_physical_contact"
    if no_contact.get("failure_reason") != expected_no_contact:
        pytest.fail(
            f"{label}.eval_no_contact failure_reason 不符："
            f"{no_contact.get('failure_reason')!r}",
            pytrace=False,
        )

    safety_stop = fixtures["eval_main_safety_stop"]["output"]
    if safety_stop.get("failure_reason") != "safety_filter_stop_after_contact":
        pytest.fail(
            f"{label}.eval_main_safety_stop failure_reason 不符："
            f"{safety_stop.get('failure_reason')!r}",
            pytrace=False,
        )
    safety_info = safety_stop.get("safety") or {}
    if safety_info.get("stop_after_contact") is not True:
        pytest.fail(f"{label}.eval_main_safety_stop 未标记接触后停止", pytrace=False)

    expected_sources = {
        "tcp_nan": "tcp_speed_history",
        "tau_overflow": "metrics",
    }
    nonfinite_cases = fixtures["eval_nonfinite"]["cases"]
    for case_name in _EVAL_NONFINITE_CASES:
        output = nonfinite_cases[case_name]["output"]
        safety_info = output.get("safety") or {}
        if output.get("failure_reason") != "numerical_failure":
            pytest.fail(
                f"{label}.eval_nonfinite.{case_name} failure_reason 不符："
                f"{output.get('failure_reason')!r}",
                pytrace=False,
            )
        if safety_info.get("numerical_failure") is not True:
            pytest.fail(
                f"{label}.eval_nonfinite.{case_name} numerical_failure 标记缺失",
                pytrace=False,
            )
        sources = safety_info.get("numerical_failure_sources") or []
        expected_source = expected_sources[case_name]
        if expected_source not in sources:
            pytest.fail(
                f"{label}.eval_nonfinite.{case_name} 非有限来源缺少 "
                f"{expected_source!r}：{sources!r}",
                pytrace=False,
            )

    reject = fixtures["recovery_safety_reject"]["output"]
    outcome = reject.get("recovery_outcome") or {}
    if reject.get("outcome_returned") is not True:
        pytest.fail(f"{label}.recovery_safety_reject 未返回恢复结果", pytrace=False)
    if (
        outcome.get("steps") != 1
        or outcome.get("failed") is not True
        or outcome.get("safety_stop_reason") != "tcp_speed"
    ):
        pytest.fail(
            f"{label}.recovery_safety_reject 恢复结果不符：{outcome!r}",
            pytrace=False,
        )
    if reject.get("filter_calls") != 2 or reject.get("execute_calls") != 1:
        pytest.fail(
            f"{label}.recovery_safety_reject 调用次数不符："
            f"filter={reject.get('filter_calls')} execute={reject.get('execute_calls')}",
            pytrace=False,
        )

    exception = fixtures["recovery_execute_exception"]["output"]
    if (
        exception.get("raised") is not True
        or exception.get("exception_type") != "RuntimeError"
        or exception.get("exception_message") != "boom"
    ):
        pytest.fail(
            f"{label}.recovery_execute_exception 异常未原样上抛："
            f"{exception.get('exception_type')!r}/{exception.get('exception_message')!r}",
            pytrace=False,
        )
    if (
        exception.get("successful_execute_steps") != 2
        or exception.get("filter_calls") != 3
        or exception.get("execute_calls") != 3
        or exception.get("outcome_returned") is not False
    ):
        pytest.fail(
            f"{label}.recovery_execute_exception 调用/成功步数不符："
            f"{exception.get('successful_execute_steps')!r}/"
            f"{exception.get('filter_calls')!r}/{exception.get('execute_calls')!r}",
            pytrace=False,
        )

    # R1-03 torque 恢复：PD + mj_rne 前馈 bias + ctrlrange 裁剪必须全链路触发。
    torque = fixtures["recovery_torque_hold"]["output"]
    if torque.get("raised") is not False or torque.get("outcome_returned") is not True:
        pytest.fail(
            f"{label}.recovery_torque_hold 未正常返回恢复结果："
            f"raised={torque.get('raised')!r}",
            pytrace=False,
        )
    torque_outcome = torque.get("recovery_outcome") or {}
    if (
        torque_outcome.get("start_step") != 2
        or torque_outcome.get("end_step") != 4
        or torque_outcome.get("steps") != 2
        or torque_outcome.get("failed") is not False
    ):
        pytest.fail(
            f"{label}.recovery_torque_hold 恢复结果不符：{torque_outcome!r}",
            pytrace=False,
        )
    if torque.get("filter_calls") != 2 or torque.get("execute_calls") != 2:
        pytest.fail(
            f"{label}.recovery_torque_hold 调用次数不符："
            f"filter={torque.get('filter_calls')} execute={torque.get('execute_calls')}",
            pytrace=False,
        )
    torque_controls = torque.get("executed_controls") or []
    if len(torque_controls) != 2:
        pytest.fail(
            f"{label}.recovery_torque_hold 执行步数不符：{len(torque_controls)}",
            pytrace=False,
        )
    clipped = False
    for encoded_row in torque_controls:
        row = _decode_array(encoded_row)
        if row.shape != (NU,):
            pytest.fail(
                f"{label}.recovery_torque_hold 控制维度不符：{row.shape}",
                pytrace=False,
            )
        clipped = clipped or bool(np.any(row == 0.5) or np.any(row == -0.5))
    if not clipped:
        pytest.fail(
            f"{label}.recovery_torque_hold 未触发 ctrlrange 裁剪（期望某步控制"
            "精确等于 ±0.5）",
            pytrace=False,
        )
    torque_filter_inputs = torque.get("filter_inputs") or []
    if len(torque_filter_inputs) != 2:
        pytest.fail(
            f"{label}.recovery_torque_hold filter 输入步数不符："
            f"{len(torque_filter_inputs)}",
            pytrace=False,
        )
    for filter_input in torque_filter_inputs:
        if _decode_array(filter_input["u_cmd"]).shape != (NU,):
            pytest.fail(
                f"{label}.recovery_torque_hold filter u_cmd 维度不符", pytrace=False
            )
        if _decode_array(filter_input["arm_state"]).shape != (2 * NU,):
            pytest.fail(
                f"{label}.recovery_torque_hold filter arm_state 维度不符",
                pytrace=False,
            )


def _assert_fixture_guards(payload: dict[str, Any], label: str) -> None:
    """断言 8 类 fixture 结构、严格 JSON、输出净化与目标分支语义。"""
    fixtures = payload["fixtures"]
    for key in _FIXTURE_KEYS:
        entry = fixtures[key]
        kind = entry.get("kind")
        if key == "eval_nonfinite":
            if kind != "eval_cases":
                pytest.fail(f"{label}.{key} kind 应为 eval_cases：{kind!r}", pytrace=False)
            cases = entry.get("cases") or {}
            if set(cases) != set(_EVAL_NONFINITE_CASES):
                pytest.fail(
                    f"{label}.{key} cases 不符：{sorted(cases)}",
                    pytrace=False,
                )
            for case_name, case_record in cases.items():
                _assert_output_guards(case_record, f"{label}.{key}.{case_name}")
        elif key == "eval_contact_boundaries":
            if kind != "eval_boundary_cases":
                pytest.fail(
                    f"{label}.{key} kind 应为 eval_boundary_cases：{kind!r}",
                    pytrace=False,
                )
            boundary_cases = entry.get("cases") or {}
            if set(boundary_cases) != set(_BOUNDARY_CASE_NAMES):
                pytest.fail(
                    f"{label}.{key} cases 不符：{sorted(boundary_cases)}",
                    pytrace=False,
                )
            for case_name, case_record in boundary_cases.items():
                _assert_output_guards(case_record, f"{label}.{key}.{case_name}")
        else:
            _assert_output_guards(entry, f"{label}.{key}")
    _assert_fixture_semantics(fixtures, label)
    supplement = payload["supplement"]
    supplement_strict = supplement.get("strict_json") or {}
    if supplement_strict.get("ok") is not True:
        pytest.fail(
            f"{label} facade 补充输出严格 JSON 失败：{supplement_strict.get('error')!r}",
            pytrace=False,
        )
    supplement_paths = supplement.get("nonfinite_paths") or []
    if supplement_paths:
        pytest.fail(
            f"{label} facade 补充输出含非有限值：{supplement_paths[:10]}",
            pytrace=False,
        )


def _run_fixture_root(
    root: Path,
    *,
    fixtures_path: Path,
    fixture_sha: str,
    out_dir: Path,
    cache_dir: Path,
    label: str,
) -> dict[str, Any]:
    """启动一次 fixture 子进程并校验/加载输出。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = [
        "--run-fixture",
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
        cache_dir=cache_dir,
        timeout=_FIXTURE_TIMEOUT_S,
    )
    if completed.returncode != 0:
        pytest.fail(_child_failure_message(completed, label), pytrace=False)
    json_path = out_dir / "fixture-output.json"
    if not json_path.is_file():
        pytest.fail(f"{label} fixture 子进程未落盘输出：{json_path}", pytrace=False)
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    _validate_fixture_payload(payload, root, fixture_sha, label)
    return payload


# R1-01 边界 case 的父实现实测行为（success 分支字段 / 异常 type+message）。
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
    """断言 R1-01 边界 case 走到父实现实测的目标分支（success 或异常都在此钉住）。

    期望值来自父 checkout 实跑（EPISODE_ASSESSMENT_BASE 指向的父实现），用于
    防止 harness 空转 / 新根静默改变“显式 None、缺失键、NaN/Inf”的语义；父/新
    输出的一致性本身由 _assert_payloads_equal 逐位对照。
    """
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


# ---------------------------------------------------------------------------
# 测试 1：EPISODE_ASSESSMENT_BASE 缺失必须 fail（绝不 skip）
# ---------------------------------------------------------------------------


def test_missing_base_env_fails_not_skips(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """环境变量缺失/空白/路径无效/目录无效时都必须 pytest.fail，绝不 skip。"""
    monkeypatch.delenv(_BASE_ENV_VAR, raising=False)
    with pytest.raises(pytest.fail.Exception):
        _require_base_root()

    monkeypatch.setenv(_BASE_ENV_VAR, "   ")
    with pytest.raises(pytest.fail.Exception):
        _require_base_root()

    missing_path = tmp_path / "not-existing-parent"
    monkeypatch.setenv(_BASE_ENV_VAR, str(missing_path))
    with pytest.raises(pytest.fail.Exception):
        _require_base_root()

    empty_dir = tmp_path / "empty-parent"
    empty_dir.mkdir()
    monkeypatch.setenv(_BASE_ENV_VAR, str(empty_dir))
    with pytest.raises(pytest.fail.Exception):
        _require_base_root()

    # 把当前 worktree 指向自己同样无效（差分无意义）。
    monkeypatch.setenv(_BASE_ENV_VAR, str(_REPO_ROOT))
    with pytest.raises(pytest.fail.Exception):
        _require_base_root()


# ---------------------------------------------------------------------------
# 测试 2：fixture 父/新差分（不依赖 S3 接线）
# ---------------------------------------------------------------------------


def test_fixture_parent_vs_new(tmp_path: Path) -> None:
    """两个 root 各自执行同一份 fixture 输入，输出全字段与输入同一性一致。"""
    base_root = _require_base_root()
    new_root = _REPO_ROOT.resolve()
    bundle = _build_fixture_bundle()
    fixtures_text = json.dumps(
        bundle,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    fixtures_path = tmp_path / "fixtures.json"
    fixtures_path.write_text(fixtures_text, encoding="utf-8")
    fixture_sha = _sha256_text(fixtures_text)

    base_snapshot = _git_snapshot(base_root)
    new_snapshot = _git_snapshot(new_root)

    parent_payload = _run_fixture_root(
        base_root,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "parent",
        cache_dir=tmp_path / "cache" / "parent",
        label="父版本 fixture",
    )
    new_payload = _run_fixture_root(
        new_root,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "new",
        cache_dir=tmp_path / "cache" / "new",
        label="新版本 fixture",
    )
    _assert_fixture_guards(parent_payload, "父版本")
    _assert_fixture_guards(new_payload, "新版本")
    _assert_boundary_semantics(
        parent_payload["fixtures"]["eval_contact_boundaries"]["cases"], "父版本"
    )
    _assert_boundary_semantics(
        new_payload["fixtures"]["eval_contact_boundaries"]["cases"], "新版本"
    )
    _assert_payloads_equal(
        parent_payload["fixtures"],
        new_payload["fixtures"],
        "fixture 输出（父 vs 新）",
    )
    _assert_payloads_equal(
        parent_payload["supplement"],
        new_payload["supplement"],
        "facade 补充输出（父 vs 新）",
    )
    _assert_git_snapshot_unchanged(base_root, base_snapshot, "父 checkout")
    _assert_git_snapshot_unchanged(new_root, new_snapshot, "新 worktree")


def test_fixture_runner_deterministic_on_new_root(tmp_path: Path) -> None:
    """当前 worktree 连跑两次 fixture 必须逐位一致（不依赖 EPISODE_ASSESSMENT_BASE）。"""
    new_root = _REPO_ROOT.resolve()
    bundle = _build_fixture_bundle()
    fixtures_text = json.dumps(
        bundle,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
    )
    fixtures_path = tmp_path / "fixtures.json"
    fixtures_path.write_text(fixtures_text, encoding="utf-8")
    fixture_sha = _sha256_text(fixtures_text)
    snapshot = _git_snapshot(new_root)

    first = _run_fixture_root(
        new_root,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "first",
        cache_dir=tmp_path / "cache" / "first",
        label="新版本 fixture 第一次",
    )
    second = _run_fixture_root(
        new_root,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "second",
        cache_dir=tmp_path / "cache" / "second",
        label="新版本 fixture 第二次",
    )
    _assert_fixture_guards(first, "新版本 fixture 第一次")
    _assert_payloads_equal(
        first["fixtures"],
        second["fixtures"],
        "fixture 重复运行输出",
    )
    _assert_payloads_equal(
        first["supplement"],
        second["supplement"],
        "facade 补充输出重复运行",
    )
    _assert_git_snapshot_unchanged(new_root, snapshot, "新 worktree")


# ---------------------------------------------------------------------------
# 测试 3：真实 8(+1) 回合父/新差分（E1 需 S3 接线；E3 允许业务 no_change）
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_real_round_parent_vs_new(tmp_path: Path) -> None:
    """父/新 × 2 模式 × 2 路径共 8 回合 + 1 回合父重复，逐位比较。

    父基点由 ``EPISODE_ASSESSMENT_PHASE`` 决定：默认 E1（父 7426776，要求
    新 execution.py 已接线）；E3（父 148a921，允许业务 no_change 时父/新
    execution.py 相同）。比较逻辑与字段期望不随阶段变化。
    """
    base_root = _require_base_root()
    new_root = _REPO_ROOT.resolve()
    contract = _resolve_baseline_contract()
    _assert_real_round_preconditions(base_root, contract)
    base_snapshot = _git_snapshot(base_root)
    new_snapshot = _git_snapshot(new_root)

    results: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for mode in _MODES:
        for path in _PATHS:
            tag = f"{mode}-{path}"
            parent = _run_real_round(
                base_root,
                mode=mode,
                path=path,
                out_dir=tmp_path / "parent" / tag,
                cache_dir=tmp_path / "cache" / "parent" / tag,
                label=f"父版本 {tag}",
            )
            new = _run_real_round(
                new_root,
                mode=mode,
                path=path,
                out_dir=tmp_path / "new" / tag,
                cache_dir=tmp_path / "cache" / "new" / tag,
                label=f"新版本 {tag}",
            )
            results[(mode, path)] = {"parent": parent, "new": new}
            _assert_round_identity(parent["payload"], new["payload"], tag)
            _assert_arrays_identical(parent, new, tag)
            _assert_payloads_equal(
                _comparable_round(parent["payload"]),
                _comparable_round(new["payload"]),
                f"{tag} 父 vs 新",
            )

    repeat = _run_real_round(
        base_root,
        mode="torque",
        path="evaluation",
        out_dir=tmp_path / "parent-repeat" / "torque-evaluation",
        cache_dir=tmp_path / "cache" / "parent-repeat" / "torque-evaluation",
        label="父版本 torque-evaluation 重复",
    )
    first = results[("torque", "evaluation")]["parent"]
    _assert_round_identity(
        first["payload"],
        repeat["payload"],
        "父确定性自检 torque-evaluation",
    )
    _assert_arrays_identical(first, repeat, "父确定性自检 torque-evaluation")
    _assert_payloads_equal(
        _comparable_round(first["payload"]),
        _comparable_round(repeat["payload"]),
        "父确定性自检 torque-evaluation",
    )

    _assert_git_snapshot_unchanged(base_root, base_snapshot, "父 checkout")
    _assert_git_snapshot_unchanged(new_root, new_snapshot, "新 worktree")


# 子进程入口必须放在所有定义之后：pytest 收集本文件时不会触发。
if __name__ == "__main__":
    sys.exit(_main())
