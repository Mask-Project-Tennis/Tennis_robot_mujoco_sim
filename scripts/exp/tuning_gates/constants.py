"""门禁共享常量：schema 名、冻结字段与检查项、阶段/状态集合、路径与
manifest 引用名、仓库根。

``_DEFAULT_REPO_ROOT`` 以本文件位置反推仓库根（包目录深一层，用 ``parents[3]``）；
所有默认参数值必须与 F 一字不差。
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# 常量与异常
# ---------------------------------------------------------------------------

#: 阶段决策 schema（v1 仅历史只读，新路径拒绝）。

PHASE_DECISION_SCHEMA = "r1d_tuning_phase_decision_v2"

#: Q0 冻结记录 schema。

FREEZE_SCHEMA = "r1d_tuning_freeze_v1"

#: 固定输入清单 schema（配置/模型闭包/物理估计）。

FIXED_INPUT_MANIFEST_SCHEMA = "r1d_tuning_fixed_input_manifest_v1"

#: 候选清单 schema（两模式 48×2 候选 payload 摘要）。

CANDIDATE_MANIFEST_SCHEMA = "r1d_tuning_candidate_manifest_v1"

#: worker 单任务输入清单 schema（与运行器 ``_build_input_manifest`` 对齐）。

_INPUT_MANIFEST_SCHEMA = "r1d_tuning_input_manifest_v1"


#: Q0 冻结必须覆盖的 7 项检查（键名冻结，生成器/运行器共同消费）。

FREEZE_CHECKS: tuple[str, ...] = (
    "regression",
    "candidate_wiring",
    "physics_consistency",
    "p0_complete",
    "evidence_integrity",
    "parallel_equivalence",
    "resume_integrity",
)


#: 冻结记录必需顶层字段；缺一即拒绝（不接受“可选字段”形态）。

FREEZE_REQUIRED_FIELDS: tuple[str, ...] = (
    "schema",
    "campaign_id",
    "status",
    "created_utc",
    "code_commit",
    "code_identity_hash",
    "protocol_hash",
    "candidate_manifest_hash",
    "input_manifest_hash",
    "p0_tasks_sha256",
    "p0_summary_sha256",
    "manifests",
    "environment",
    "run_parameters",
    "checks",
    "record_sha256",
)


#: 冻结记录中的易变字段（同内容幂等时允许不同）。

FREEZE_VOLATILE_FIELDS: tuple[str, ...] = ("created_utc", "record_sha256")


#: 允许产生阶段决策的阶段（P0 仅诊断，不写决策）。

_DECISION_PHASES: tuple[str, ...] = ("P1", "P2", "P3", "P4")

#: 合法终态 status（error/timeout 是终态，interrupted/missing 不是）。

_TERMINAL_STATUSES = frozenset({"ok", "failed", "timeout", "error"})

#: 结果行中显式表示“证据损坏”的 error_kind（invalid 优先级最高）。

_INVALID_ERROR_KINDS = frozenset(
    {"invalid", "input_integrity_error", "artifact_integrity_error"}
)

#: 决策 selected 中单个模式的候选数量上限。

_DECISION_LIMITS: dict[str, int] = {
    "P1": 4,
    "P2": 1,
    "P3": 1,
    "P4": 1,
}

#: P2/P3/P4 启动时应存在的前序决策阶段。

_PREVIOUS_PHASE: dict[str, str] = {"P2": "P1", "P3": "P2", "P4": "P3"}

#: 冻结记录中如需携带、则必须是 64 位十六进制摘要的字段。

_FREEZE_DIGEST_FIELDS: tuple[str, ...] = (
    "code_identity_hash",
    "protocol_hash",
    "candidate_manifest_hash",
    "input_manifest_hash",
    "p0_tasks_sha256",
    "p0_summary_sha256",
)

#: 冻结记录 ``manifests`` 必须恰好引用的四份文件。

_FREEZE_MANIFEST_NAMES: tuple[str, ...] = (
    "fixed_input_manifest",
    "candidate_manifest",
    "p0_tasks",
    "p0_summary",
)


#: 默认仓库根（worktree 根）。

_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[3]


#: 固定输入清单排除项：由任务/候选/运行产物承载，避免清单自我引用。

_FIXED_INPUT_EXCLUDED: tuple[str, ...] = (
    "reports/freeze.json",
    "reports/input_manifest.json",
    "reports/candidate_manifest.json",
    "results.csv",
    "journal.jsonl",
    "tasks/",
    "cases/",
    "candidates/",
    "physics/",
    "raw/",
    "decisions/",
    "manifests/",
)


#: campaign 六项固定输入（仓库相对路径字段）。

_FIXED_REPO_FILE_FIELDS: tuple[tuple[str, str], ...] = (
    ("scenario", "scenario_path"),
    ("robot_profile", "robot_profile_path"),
    ("runtime", "runtime_path"),
    ("racket", "racket_path"),
    ("task_config", "task_config_path"),
    ("robot_model", "robot_model_path"),
)

#: 启动时读取、但不在 campaign 字段里的固定配置源（V12 默认参数层）。

_LAUNCH_CONFIG_FILES: tuple[tuple[str, str], ...] = (
    ("launch_default_config", "configs/default.yaml"),
    ("launch_mpc_config", "configs/mpc.yaml"),
)

#: campaign 根目录下由物化写入的固定文件（角色 → campaign 相对路径）。

_FIXED_CAMPAIGN_FILES: tuple[tuple[str, str], ...] = (
    ("protocol", "protocol.json"),
    ("config", "config.yaml"),
)

#: worker argv 角色 → 冻结 repo_files 角色。

_ARGV_ROLE_TO_REPO_ROLE: dict[str, str] = {
    "robot_config": "robot_profile",
    "runtime_config": "runtime",
    "racket_config": "racket",
}

_ENVIRONMENT_FIELDS: tuple[str, ...] = (
    "python_version",
    "numpy_version",
    "platform",
    "mujoco_version",
)
