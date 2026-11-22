"""阶段规范行采集：按任务枚举 attempt 目录，汇总或隔离规范行。

``collect_phase_canonical_rows`` 经旧 facade 运行期可 patch（cases/run 用
getattr、pipeline 测试直接 patch facade 属性），本模块不含内部自调用。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from scripts.exp.r1d_tuning_schema import TaskSpec
from scripts.exp.tuning_evidence.constants import ATTEMPT_RESOLUTION_NAME
from scripts.exp.tuning_evidence.errors import (
    AttemptResolutionError,
    EvidenceError,
    EvidenceIntegrityError,
)
from scripts.exp.tuning_evidence.rows import _canonical_invalid_row
from scripts.exp.tuning_evidence.verify import verify_attempt_evidence

# ---------------------------------------------------------------------------
# 阶段规范行收集（S3 extractor / phase 决策复用）
# ---------------------------------------------------------------------------


def _task_attempt_dirs(task: TaskSpec, campaign_root: Path) -> list[Path]:
    """枚举一个 task 磁盘上真实存在的 attempt 目录（按 attempt 数字升序）。"""
    campaign_root = Path(campaign_root)
    try:
        parent = task.attempt_dir(campaign_root, 1).parent
    except (KeyError, ValueError) as exc:
        raise EvidenceIntegrityError(
            f"无法由 output_template 计算 attempt 目录：task={task.task_id!r}：{exc}"
        ) from exc
    if not parent.is_dir():
        return []
    prefix = "attempt-"
    found: list[tuple[int, Path]] = []
    for entry in parent.iterdir():
        if not entry.is_dir():
            continue
        name = entry.name
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix):]
        if not suffix.isdigit():
            continue
        found.append((int(suffix), entry))
    found.sort(key=lambda item: item[0])
    return [entry for _number, entry in found]


def collect_phase_canonical_rows(
    tasks_path: Path,
    tasks: Sequence[TaskSpec],
    *,
    campaign_root: Path,
) -> list[dict[str, Any]]:
    """收集一个阶段全部已存在 attempt 的规范行（S3 extractor 复用入口）。

    逐 planned task、attempt_id 升序，对磁盘上存在 ``completion.json`` 或
    ``attempt_resolution.json`` 的 attempt 调 :func:`verify_attempt_evidence`；
    verify 抛出的证据异常（``EvidenceError`` 及其子类、``AttemptResolutionError``、
    ``OSError``）**不会**向外传播，而是生成 ``status=invalid`` 的隔离规范行，
    防止坏证据被其它有效终态遮蔽（R1-06）。

    返回行可以是 ``invalid``/``interrupted``/``unknown`` 等非终态；没有
    completion/resolution 记录的空 attempt 不返回行（缺失行由 extractor
    自行合成）。行内含 gates ``_selected_digest`` 使用的全部稳定键。

    Args:
        tasks_path: 本阶段任务 JSONL 路径（用于审计与存在性校验）。
        tasks: 本阶段计划任务序列；顺序即返回行的 task 顺序。
        campaign_root: campaign 根目录（attempt 目录的祖先）。

    Returns:
        list[dict]: 规范行列表（JSON 可序列化）。

    Raises:
        FileNotFoundError: 任务清单文件不存在（调用方 bug，不是证据损坏）。
    """
    tasks_path = Path(tasks_path)
    campaign_root = Path(campaign_root)
    if not tasks_path.is_file():
        raise FileNotFoundError(f"任务清单不存在：{tasks_path}")
    rows: list[dict[str, Any]] = []
    for task in tasks:
        for attempt_dir in _task_attempt_dirs(task, campaign_root):
            completion_path = attempt_dir / "completion.json"
            if not completion_path.is_file() and not (
                attempt_dir / ATTEMPT_RESOLUTION_NAME
            ).is_file():
                continue
            try:
                row = verify_attempt_evidence(task, completion_path)
            except (EvidenceError, AttemptResolutionError, OSError) as exc:
                row = _canonical_invalid_row(task, attempt_dir, exc)
            rows.append(row)
    return rows
