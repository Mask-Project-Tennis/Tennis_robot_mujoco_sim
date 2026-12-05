"""R1D 时序对照实验（E1/E2/R1-fix）的行为合同测试。

本文件只验证新增实验设施的行为合同，不复制被验证实现：

- 清单展开、科学身份与工具/科学闭包绑定（R1-01）；
- plan-only 不加载仿真、身份不一致时拒绝续跑（R1-05）；
- 剩余预算不清零、软超时保留事实、线程环境如实继承（R1-06/R1-07）；
- 提取器严格校验原始摘要与身份、主分析恒为 attempt-0000、
  整体成功三态、JT 归因未知不代填 0（R1-02/R1-03/R1-04/R1-08）。

测试通过只证明合同成立，不构成 pilot 科学结论，也不宣称真实 v2 数据
已经跑通（本批不重跑 8 回合）。
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.exp import _run_r1d_timing_episode as worker
from scripts.exp import r1d_timing_contract as contract
from scripts.exp import r1d_timing_evidence as evidence
from scripts.exp import run_r1d_timing_comparison as coordinator
from scripts.exp.r1d_tuning_schema import canonical_json, sha256_text
from scripts.extract import extract_r1d_timing_comparison as extractor

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "configs" / "experiments" / "r1d_timing_comparison.yaml"

EXPECTED_CASE_IDS: tuple[str, ...] = (
    "torque-burst-jt",
    "torque-burst-stop",
    "torque-overrun-jt",
    "torque-overrun-stop",
    "position-burst-jt",
    "position-burst-stop",
    "position-overrun-jt",
    "position-overrun-stop",
)

CLEAN_CLOSURE_EVIDENCE: dict[str, Any] = {
    "tool_match": True,
    "science_match": True,
    "science_code_dirty": False,
    "tool_closure_sha256": "1" * 64,
    "science_closure_sha256": "2" * 64,
}


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _sha256_file(path: Path) -> str:
    """计算文件 sha256（测试辅助）。"""

    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    """写 JSON 文件（测试辅助；使用规范序列化保证可复算）。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(canonical_json(payload) + "\n", encoding="utf-8")


def _read_json(path: Path) -> Any:
    """读 JSON 文件。"""

    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    """读 CSV 为字典列表。"""

    import csv

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _snapshot_tree(root: Path) -> dict[str, str]:
    """对目录树逐文件做 sha256 快照（用于证明“零写入”）。"""

    snapshot: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            snapshot[path.relative_to(root).as_posix()] = _sha256_file(path)
    return snapshot


# --------------------------------------------------------------------------- #
# 真实清单 / 展开（session 级，只读）
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def manifest() -> dict[str, Any]:
    """加载冻结 manifest（只读）。"""

    return coordinator.load_manifest(MANIFEST_PATH)


@pytest.fixture(scope="session")
def cases(manifest: Mapping[str, Any]) -> list[dict[str, Any]]:
    """展开 8 个 pilot case（v2 合同）。"""

    return coordinator.build_cases(manifest)


@pytest.fixture(scope="session")
def pairs(
    cases: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """构造 4 个配对。"""

    return coordinator.build_pairs(cases)


@pytest.fixture()
def case_map(cases: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """按 case_id 索引的深拷贝（测试可安全修改）。"""

    return {str(case["case_id"]): copy.deepcopy(case) for case in cases}


# --------------------------------------------------------------------------- #
# 假 runner / payload / writer（不加载 MuJoCo，不写真实产物）
# --------------------------------------------------------------------------- #
def _timing_spec_from_condition(
    condition: Mapping[str, Any]
) -> dict[str, Any]:
    """从科学条件复制 timing 四字段（extractor 会逐字段核对）。"""

    timing = condition["timing"]
    return {
        "prepare_wait_s": timing["prepare_wait_s"],
        "first_response_delay_s": timing["first_response_delay_s"],
        "replan_delay_cycle_s": list(timing["replan_delay_cycle_s"]),
        "exhaustion_policy": timing["exhaustion_policy"],
    }


def _control(
    physical_step: int,
    control_source: str,
    *,
    plan_id: int | None = None,
    runtime_s: float | None = None,
) -> dict[str, Any]:
    """构造一条 timed control 记录。"""

    return {
        "physical_step": physical_step,
        "phase": "active",
        "control_source": control_source,
        "plan_id": plan_id,
        "accepted_buffer_index": None,
        "runtime_s": runtime_s if runtime_s is not None else physical_step * 0.005,
    }


def _standard_controls() -> list[dict[str, Any]]:
    """40 startup_hold + 200 accepted_plan + 3 JT 回退 + 3 policy_stop + 14 hold。

    同时包含 JT 回退段与 policy_stop 段，覆盖 jt/stop 两种策略的
    effect/attribution 证据需求（数据仍是合成 fixture，不是真实 pilot）。
    """

    controls: list[dict[str, Any]] = []
    step = 0
    for _ in range(40):
        controls.append(_control(step, "startup_hold"))
        step += 1
    for _ in range(200):
        controls.append(_control(step, "accepted_plan", plan_id=1))
        step += 1
    for _ in range(3):
        controls.append(_control(step, "buffer_fallback", plan_id=1))
        step += 1
    for _ in range(3):
        controls.append(_control(step, "policy_stop"))
        step += 1
    for _ in range(14):
        controls.append(_control(step, "hold"))
        step += 1
    return controls


def _requests(applied_plan_id: int = 1) -> list[dict[str, Any]]:
    """构造请求账（request 0 已被接纳）。"""

    return [
        {
            "request_id": 0,
            "request_step": 40,
            "submit_step": 40,
            "decision": "applied",
            "apply_decision": "applied",
            "plan_id": applied_plan_id,
            "is_first_plan": True,
            "status": "applied",
            "reject_reason": None,
        }
    ]


def _timing_report(
    case: Mapping[str, Any],
    *,
    served: bool = True,
    observation: bool = True,
    sampling: bool = True,
    safe: bool = True,
    contact_success: bool = True,
    settle_ok: bool = True,
    contact_outcome: str = "qualified",
    stop_reason: str = "main_cutoff",
    planning_failed: bool = False,
    planner_error: Any = None,
    record_errors: Sequence[str] = (),
    controls: Sequence[Mapping[str, Any]] | None = None,
    requests: Sequence[Mapping[str, Any]] | None = None,
    contact_step: int | None = 253,
) -> dict[str, Any]:
    """构造一份最小的 r1d_timing_v1 报告（字段语义与真实产物一致）。"""

    condition = case["scientific_condition"]
    controls_list = [dict(item) for item in (controls or _standard_controls())]
    jt_steps = sum(
        1
        for item in controls_list
        if item.get("control_source") in {"jt", "buffer_fallback"}
    )
    policy_stop = sum(
        1 for item in controls_list if item.get("control_source") == "policy_stop"
    )
    report: dict[str, Any] = {
        "schema": "r1d_timing_v1",
        "spec": _timing_spec_from_condition(condition),
        "served": served,
        "serve_runtime_s": 0.2,
        "release": {
            "runtime_s": 0.2,
            "outcome": "applied",
            "physical_step": 40,
            "preparation_wall_s": 1.5,
        },
        "stop": {
            "reason": stop_reason,
            "observation_complete": observation,
            "mpc_done": stop_reason == "mpc_done",
            "timed_out": False,
            "cancelled": False,
            "unsafe": False,
        },
        "timed_stop": {
            "reason": stop_reason,
            "planning_failed": planning_failed,
            "planner_error": planner_error,
            "execution_stop_reason": None,
            "safety_stop_count": 0,
        },
        "planning_terminal": {
            "reached": True,
            "reason": stop_reason,
            "controller_done": False,
            "mpc_done": stop_reason == "mpc_done",
            "source": "pre_recovery_stop_reason",
        },
        "sampling_complete": sampling,
        "evaluation": {
            "safe_complete_success": safe,
            "contact_success": contact_success,
            "settle": {"ok": settle_ok},
            "status": "ok",
            "failure_reason": None,
        },
        "contact_outcome": contact_outcome,
        "controls": controls_list,
        "requests": [dict(item) for item in (requests or _requests())],
        "jt": {
            "cumulative_steps": jt_steps,
            "longest_run": jt_steps,
        },
        "policy_stop_steps": policy_stop,
        "record_errors": list(record_errors),
        "execution": {
            "total_steps": len(controls_list),
            "safe_steps": len(controls_list),
            "completed_execute_calls": 1,
            "recovery_hold_steps": 0,
        },
        "observation_steps": 500,
        "main_cutoff_step": 270,
        "effective_parameters": {
            "dt": 0.005,
            "total_horizon": 270,
            "follow_through_steps": 0,
        },
        "final_state": {"q": [0.0] * 7, "qdot": [0.0] * 7},
        "hashes": {
            "controls_sha256": "3" * 64,
            "requests_sha256": "4" * 64,
        },
    }
    if contact_step is not None:
        report["contact"] = {"step": contact_step, "source": "accepted_plan"}
    return report


def _scene_snapshot_from_condition(condition: Mapping[str, Any]) -> dict[str, Any]:
    """按真实快照格式构造自洽场景快照（服务于 `payload_fact_evidence`）。

    只使用条件 `resolved_config` 的冻结字段与 serve-box 生成式：
    `ball_initial.velocity` 的水平模长等于 `serve_config.ball_speed`。
    """

    resolved = condition["resolved_config"]
    scene_config = resolved["scene_config"]
    serve_config = resolved["serve_config"]
    ball_speed = float(serve_config["ball_speed"])
    return {
        "source": "r1d_v12_scene_snapshot",
        "dt": resolved["dt"],
        "seed": resolved["seed"],
        "target_center": list(resolved["target_center"]),
        "workspace_radius": resolved["workspace_radius"],
        "proximity": {"ball_radius": scene_config["ball_radius"]},
        "ball_initial": {
            "position": [0.0, 0.0, 0.1],
            "velocity": [ball_speed, 0.0, 0.0],
        },
    }


def _asset_files() -> list[dict[str, Any]]:
    """构造一个可复算的小型依赖资产条目列表（与 `compute_assets_digest` 规则一致）。"""

    return [
        {
            "relative_path": "assets/r1d_scene.xml",
            "sha256": "5" * 64,
            "size": 3,
        }
    ]


def _snapshot_manifest_from_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """按 payload 所称输入/资产事实派生快照 manifest（供 writer / 测试自洽）。"""

    input_sha256 = payload["input_sha256"]
    assets = payload["assets"]
    return {
        "schema": "r1d_scene_snapshot_v1",
        "files": [
            {
                "role": role,
                "path": f"snapshot/{role}.json",
                "sha256": input_sha256[role],
                "size_bytes": 1,
            }
            for role in contract.SNAPSHOT_INPUT_ROLES
        ],
        "assets": {"digest": assets["digest"], "count": assets["count"]},
    }


def _payload_from_report(
    case: Mapping[str, Any], report: Mapping[str, Any]
) -> dict[str, Any]:
    """构造与 report 一致、且事实可复算的 v12_episode payload（不写真实产物）。

    R3-04 要求：``scene_snapshot``/``assets`` 摘要可由 payload 自身按仓库既有规则
    重算，物理分区结构与条件 ``scene_config``/``serve_config`` 绑定，快照 manifest
    与输入/资产事实逐角色一致。测试 fixture 必须同真实产物一样满足这些合同，
    否则正例本身会被 unknown 遮蔽。
    """

    condition = case["scientific_condition"]
    resolved = condition["resolved_config"]
    scene_config = resolved["scene_config"]
    scene_snapshot = _scene_snapshot_from_condition(condition)
    scene_digest = sha256_text(canonical_json(scene_snapshot))
    files = _asset_files()
    assets_digest = contract.compute_assets_digest(files)
    assert assets_digest is not None  # fixture 自检：摘要规则必须可复算
    input_sha256 = {
        role: case["input_files"][role]["sha256"] for role in contract.INPUT_ROLES
    }
    input_sha256.update(
        {
            "model": "1" * 64,
            "assets": assets_digest,
            "scene_snapshot": scene_digest,
            "effective_physics": "4" * 64,
        }
    )
    shared = {
        "joints": "a" * 64,
        "actuators": "b" * 64,
        "opt": "c" * 64,
        "racket": "d" * 64,
    }
    ball_physics = {
        key: scene_config[key] for key in contract.BALL_PHYSICS_BOUND_KEYS
    }
    return {
        "schema": "v12_episode_v2",
        "status": "ok",
        "execution_outcome": "completed",
        "timing_report": dict(report),
        "served": report["served"],
        "contact_outcome": report["contact_outcome"],
        "backend": {
            "requested": "python",
            "effective": "python-fd",
            "solver_backend": "auto",
            "finite_difference": True,
        },
        "input_sha256": input_sha256,
        "wall_time_s": 1.0,
        "assets": {
            "status": "ok",
            "kind": "r1d_scene_assets",
            "count": len(files),
            "digest": assets_digest,
            "files": files,
        },
        "physics_identity": {
            "version": contract.PHYSICS_IDENTITY_VERSION,
            "hash": "4" * 64,
            "available": True,
            "scope": "r1d_right",
            "inputs": {
                "execution": {**shared, "ball": "e" * 64},
                "planning": dict(shared),
                "ball_physics": ball_physics,
                "override": {},
                "applied_restitution": None,
            },
            "parity": {
                "reference_key": "shared_v1",
                "execution_key": "execution_v1",
            },
        },
        "scene_snapshot": scene_snapshot,
        "ball_initial": dict(scene_snapshot["ball_initial"]),
    }


class _FakeResult:
    """最小 runner 结果替身：只带 metrics/timing_report/evaluation。"""

    def __init__(
        self,
        *,
        metrics: Mapping[str, Any] | None = None,
        timing_report: Mapping[str, Any] | None = None,
        evaluation: Mapping[str, Any] | None = None,
    ) -> None:
        self.metrics = dict(metrics or {})
        self.timing_report = timing_report
        self.evaluation = evaluation


def _make_writer(payload: Mapping[str, Any]) -> Callable[..., Mapping[str, Any]]:
    """构造 fake artifact writer：写出三角色真实文件并返回 payload。"""

    def _writer(result: Any, episode_dir: Path) -> Mapping[str, Any]:
        directory = Path(episode_dir)
        snapshot_dir = directory / "snapshot"
        snapshot_dir.mkdir(parents=True, exist_ok=True)
        (directory / "v12_episode.json").write_text(
            canonical_json(payload) + "\n", encoding="utf-8"
        )
        (directory / "v12_episode.npz").write_bytes(b"PKFAKE-NPZ")
        (snapshot_dir / "manifest.json").write_text(
            canonical_json(_snapshot_manifest_from_payload(payload)) + "\n",
            encoding="utf-8",
        )
        return payload

    return _writer


def _patch_execution_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    """把回合前身份/resolved 核对替换为始终通过（测试 fixture 专用）。"""

    monkeypatch.setattr(
        worker.contract,
        "verify_execution_identity",
        lambda condition, *, project_root: dict(CLEAN_CLOSURE_EVIDENCE),
    )
    monkeypatch.setattr(
        worker.contract,
        "verify_resolved_config",
        lambda condition, config, *, project_root: None,
    )


def _write_process_terminal(attempt_dir: Path, *, exit_code: int = 0, **extra: Any) -> None:
    """写父进程终态 process.json（r1d_tuning_process_v1）。"""

    payload: dict[str, Any] = {
        "schema": "r1d_tuning_process_v1",
        "pid": 12345,
        "started_utc": "2026-12-05T00:00:00+00:00",
        "state": "finished",
        "finished_utc": "2026-12-05T00:01:00+00:00",
        "exit_code": exit_code,
        "timed_out": False,
        "interrupted": False,
        "wall_time_s": 60.0,
        "error": None,
    }
    payload.update(extra)
    _write_json(attempt_dir / "process.json", payload)


# --------------------------------------------------------------------------- #
# R3-03：真实 episode_process 启动的 fake worker 子进程（不运行 MuJoCo 回合）
# --------------------------------------------------------------------------- #
FAKE_WORKER_SOURCE = '''"""R3-03 测试用 fake worker：按模板写自洽产物与 completion。

只使用标准库；由真实 ``scripts.exp.episode_process.run_episode_subprocess``
启动，用于贯通协调器 → 子进程文件 → 提取器，不加载 MuJoCo、不跑真实回合。
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        + "\\n",
        encoding="utf-8",
    )


def _deep_merge(target, patch):
    if isinstance(target, dict) and isinstance(patch, dict):
        for key, value in patch.items():
            if value is None:
                target.pop(key, None)
            else:
                target[key] = _deep_merge(target.get(key), value)
        return target
    return patch


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--deadline-monotonic", type=float, required=True)
    args = parser.parse_args()
    attempt = args.output_dir
    case = json.loads(args.case.read_text(encoding="utf-8"))
    template_path = Path(__file__).with_name("fake_worker_template.json")
    template = json.loads(template_path.read_text(encoding="utf-8"))
    early_stop = template.get("early_stop")
    if early_stop:
        status = "timeout" if early_stop == "timeout_before_run" else "error"
        early_completion = {
            "schema": "r1d_timing_completion_v2",
            "attempt_id": int(attempt.name.rsplit("-", 1)[-1]),
            "case_id": case["case_id"],
            "case_key": case["case_key"],
            "identity_sha256": case["identity_sha256"],
            "status": status,
            "run_attempted": False,
            "backend": None,
            "input_sha256": None,
            "evaluation": None,
            "served": None,
            "contact_outcome": None,
            "timing_report_present": False,
            "artifacts": [],
            "failure_reason": (
                "deadline_expired_before_run"
                if status == "timeout"
                else "episode_prepare_failed"
            ),
            "error": (
                None
                if status == "timeout"
                else {
                    "type": "RuntimeError",
                    "message": "fake 准备阶段异常",
                    "stage": "episode",
                }
            ),
            "deadline": {"deadline_exceeded": status == "timeout"},
            "missing_fields": [],
            "wall_time_s": 0.0,
            "started_utc": "2026-12-05T00:00:00+00:00",
            "finished_utc": "2026-12-05T00:00:00+00:00",
        }
        _deep_merge(early_completion, template.get("completion_patch") or {})
        _write_json(attempt / "completion.json", early_completion)
        return 0 if status == "timeout" else 1
    condition = case["scientific_condition"]
    timing = condition["timing"]
    payload = json.loads(json.dumps(template["payload"]))
    report = payload["timing_report"]
    report["spec"] = {
        key: timing[key]
        for key in (
            "prepare_wait_s",
            "first_response_delay_s",
            "replan_delay_cycle_s",
            "exhaustion_policy",
        )
    }
    payload["input_sha256"].update(
        {
            role: case["input_files"][role]["sha256"]
            for role in ("robot_profile", "runtime", "task", "racket")
        }
    )
    _deep_merge(payload, template.get("payload_patch") or {})
    episode_dir = attempt / "v12_episode"
    _write_json(episode_dir / "v12_episode.json", payload)
    (episode_dir / "v12_episode.npz").write_bytes(b"PKFAKE-NPZ")
    manifest = json.loads(json.dumps(template["snapshot_manifest"]))
    for entry in manifest["files"]:
        entry["sha256"] = payload["input_sha256"][entry["role"]]
    _write_json(episode_dir / "snapshot" / "manifest.json", manifest)
    artifacts = []
    for role, relative in (
        ("payload", "v12_episode/v12_episode.json"),
        ("trajectory", "v12_episode/v12_episode.npz"),
        ("snapshot", "v12_episode/snapshot/manifest.json"),
    ):
        target = attempt / relative
        artifacts.append(
            {
                "role": role,
                "path": relative,
                "sha256": _sha256(target),
                "size_bytes": target.stat().st_size,
            }
        )
    evaluation = payload["timing_report"]["evaluation"]
    completion = {
        "schema": "r1d_timing_completion_v2",
        "attempt_id": int(attempt.name.rsplit("-", 1)[-1]),
        "case_id": case["case_id"],
        "case_key": case["case_key"],
        "identity_sha256": case["identity_sha256"],
        "status": "completed",
        "run_attempted": True,
        "backend": payload["backend"],
        "input_sha256": {
            role: case["input_files"][role]["sha256"]
            for role in ("robot_profile", "runtime", "task", "racket")
        },
        "evaluation": evaluation,
        "served": payload["served"],
        "contact_outcome": payload["contact_outcome"],
        "timing_report_present": True,
        "artifacts": artifacts,
        "failure_reason": None,
        "error": None,
        "deadline": {"deadline_exceeded": False},
        "missing_fields": [],
        "wall_time_s": 0.1,
        "started_utc": "2026-12-05T00:00:00+00:00",
        "finished_utc": "2026-12-05T00:00:01+00:00",
    }
    _deep_merge(completion, template.get("completion_patch") or {})
    if template.get("drop_snapshot_artifact"):
        completion["artifacts"] = [
            item for item in completion["artifacts"] if item["role"] != "snapshot"
        ]
        (episode_dir / "snapshot" / "manifest.json").unlink(missing_ok=True)
    if template.get("drop_completion"):
        return int(template.get("exit_code", 0))
    _write_json(attempt / "completion.json", completion)
    return int(template.get("exit_code", 0))


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _fake_worker_template(
    case: Mapping[str, Any],
    *,
    payload_patch: Mapping[str, Any] | None = None,
    completion_patch: Mapping[str, Any] | None = None,
    exit_code: int = 0,
    drop_snapshot_artifact: bool = False,
    drop_completion: bool = False,
    early_stop: str | None = None,
) -> dict[str, Any]:
    """按 case 的条件构造 fake worker 模板（payload 自洽、可复算）。"""

    report = _timing_report(case)
    payload = _payload_from_report(case, report)
    return {
        "payload": payload,
        "snapshot_manifest": _snapshot_manifest_from_payload(payload),
        "payload_patch": dict(payload_patch or {}),
        "completion_patch": dict(completion_patch or {}),
        "exit_code": exit_code,
        "drop_snapshot_artifact": drop_snapshot_artifact,
        "drop_completion": drop_completion,
        "early_stop": early_stop,
    }


def _install_fake_worker(
    directory: Path, template: Mapping[str, Any]
) -> Path:
    """在目录下写 fake_worker.py + 模板，返回可执行脚本路径。"""

    script = directory / "fake_worker.py"
    script.write_text(FAKE_WORKER_SOURCE, encoding="utf-8")
    _write_json(directory / "fake_worker_template.json", dict(template))
    return script


def _real_episode_process_module() -> Any:
    """返回真实 episode_process 模块（R3-03 使用真实子进程生命周期）。"""

    from scripts.exp import episode_process

    return episode_process


def _fake_worker_coordinator_module() -> Any:
    """构造协调器可用的 episode_process 模块接口（真子进程、真注册表）。"""

    real = _real_episode_process_module()
    return SimpleNamespace(
        run_episode_subprocess=real.run_episode_subprocess,
        ProcessRegistry=real.ProcessRegistry,
    )


def _run_fake_attempt(
    case: Mapping[str, Any],
    attempt_dir: Path,
    *,
    monkeypatch: pytest.MonkeyPatch,
    report: Mapping[str, Any] | None = None,
    result_metrics: Mapping[str, Any] | None = None,
    raise_runner: bool = False,
    write_completion: bool = True,
) -> dict[str, Any]:
    """用 fake runner/writer 生成一个真实格式的 v2 attempt 目录。"""

    _patch_execution_gates(monkeypatch)
    attempt_dir.mkdir(parents=True, exist_ok=True)
    # 协调器在 spawn 前写 case.json 快照；fixture 必须一致。
    _write_json(attempt_dir / "case.json", case)
    report_value = dict(report or _timing_report(case))
    payload = _payload_from_report(case, report_value)
    runner = _make_runner(
        payload,
        result_metrics=result_metrics,
        raise_runner=raise_runner,
    )
    completion = worker.run_case(
        case,
        output_dir=attempt_dir,
        deadline_monotonic=None,
        episode_runner=runner,
        artifact_writer=_make_writer(payload),
        project_root=REPO_ROOT,
    )
    if write_completion:
        worker.write_completion(attempt_dir, completion)
    return completion


def _make_runner(
    payload: Mapping[str, Any],
    *,
    result_metrics: Mapping[str, Any] | None = None,
    raise_runner: bool = False,
) -> Callable[..., Any]:
    """构造 fake runner：返回与 payload 一致的结果对象。"""

    def _runner(config: Any, *, evaluation_protocol: Any, timing: Any) -> Any:
        if raise_runner:
            raise RuntimeError("fake runner 失败")
        return _FakeResult(
            metrics=dict(result_metrics or {}),
            timing_report=dict(payload["timing_report"]),
            evaluation=dict(payload["timing_report"]["evaluation"]),
        )

    return _runner


def _write_case_file(case: Mapping[str, Any], path: Path) -> Path:
    """把 case 文档写成 worker CLI 需要的 case.json。"""

    _write_json(path, case)
    return path


# --------------------------------------------------------------------------- #
# E1：清单展开 / 科学身份 / plan-only
# --------------------------------------------------------------------------- #
def test_pilot_manifest_has_four_exact_pairs(
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
) -> None:
    """8 个 case 固定顺序、8 个唯一身份、4 个派生配对。"""

    assert [case["case_id"] for case in cases] == list(EXPECTED_CASE_IDS)
    identities = [case["identity_sha256"] for case in cases]
    assert len(set(identities)) == 8
    for case in cases:
        contract.validate_case_document(case)
        condition = case["scientific_condition"]
        assert case["case_key"] == contract.case_key(condition)
        assert case["identity_sha256"] == contract.condition_identity(condition)
        assert case["case_key"] == f"case:{case['identity_sha256']}"
        assert case["pair_key"] == contract.pair_key(condition)
        assert case["pair_key"].startswith("pair:")
    assert len(pairs) == 4
    assert len({pair["pair_key"] for pair in pairs}) == 4

    # JT/stop 只差策略与派生 exhaustion_policy，配对条件一致。
    by_pair: dict[str, dict[str, Any]] = {}
    for case in cases:
        by_pair.setdefault(case["pair_key"], {})[case["exhaustion_policy"]] = case
    for pair_key, sides in by_pair.items():
        assert set(sides) == {"jt", "stop"}
        left = contract.pair_condition(sides["jt"]["scientific_condition"])
        right = contract.pair_condition(sides["stop"]["scientific_condition"])
        assert contract.deep_equal(left, right)
        assert pair_key == sides["jt"]["pair_key"] == sides["stop"]["pair_key"]

    # 参考派生值（与计划及 resolved 配置一致）。
    first = cases[0]["scientific_condition"]
    assert first["comparison_id"] == "r1d_jt_delay_comparison_v1"
    assert first["phase"] == "pilot"
    assert first["replicate_id"] == "R0"
    assert first["seed"] == 42
    assert len(first["tool_code"]["files"]) == len(contract.TOOL_IDENTITY_FILES)
    assert first["science_code"]["repo_commit"]
    assert first["expected_backend"] == {
        "solver_backend": "auto",
        "requested": "python",
        "effective": "python-fd",
        "finite_difference": True,
    }
    assert first["protocol"]["sha256"] == (
        "1757ba7e7a442a5d677f175d024a06aa98dbfdc84967da0ad376230f94ec6e6a"
    )
    for case in cases:
        timing = case["scientific_condition"]["timing"]
        assert timing["first_response_delay_s"] == 0.2
        if case["delay_profile"] == "burst":
            assert timing["replan_delay_cycle_s"] == [0.05, 0.05, 0.4]
        else:
            assert timing["replan_delay_cycle_s"] == [2.7]
        # 顶层冗余字段必须与科学条件完全一致（执行参数不得独立漂移）。
        flat_pairs = (
            ("timing", "timing"),
            ("input_files", "inputs"),
            ("expected_backend", "expected_backend"),
            ("protocol", "protocol"),
        )
        for flat_key, condition_key in flat_pairs:
            assert contract.deep_equal(
                case[flat_key], case["scientific_condition"][condition_key]
            )


def test_plan_only_never_imports_simulation(
    tmp_path: Path, manifest: Mapping[str, Any]
) -> None:
    """plan-only 在禁止仿真导入的拦截器下仍能展开 8/4 且不写运行证据。"""

    output_dir = tmp_path / "plan_only"
    probe = tmp_path / "plan_only_probe.py"
    probe.write_text(
        "\n".join(
            [
                "import runpy",
                "import sys",
                f"sys.path.insert(0, {str(REPO_ROOT)!r})",
                "BLOCKED = (",
                "    'mujoco',",
                "    'src.sim.v12_episode',",
                "    'src.sim.episode.execution',",
                "    'src.sim.episode.assembly',",
                ")",
                "class _Blocker:",
                "    def find_module(self, name, path=None):",
                "        return self if any(",
                "            name == item or name.startswith(item + '.')",
                "            for item in BLOCKED",
                "        ) else None",
                "    def find_spec(self, name, path, target=None):",
                "        if any(name == item or name.startswith(item + '.')",
                "               for item in BLOCKED):",
                "            raise ImportError(",
                "                f'plan-only 禁止加载仿真模块：{name}')",
                "        return None",
                "sys.meta_path.insert(0, _Blocker())",
                "sys.argv = ['run_r1d_timing_comparison', '--manifest', "
                + f"{str(MANIFEST_PATH)!r}, '--output-dir', {str(output_dir)!r}, "
                + "'--phase', 'pilot', '--plan-only']",
                "runpy.run_module(",
                "    'scripts.exp.run_r1d_timing_comparison', run_name='__main__')",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, str(probe)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    summary = json.loads(completed.stdout.strip().splitlines()[-1])
    assert summary["status"] == "plan_only"
    assert summary["case_count"] == 8
    assert summary["pair_count"] == 4

    expansion = _read_json(output_dir / "expansion.json")
    assert expansion["schema"] == contract.EXPANSION_SCHEMA
    assert expansion["tool_version"] == contract.TOOL_VERSION
    assert len(expansion["cases"]) == 8
    assert len(expansion["pairs"]) == 4
    assert len(expansion["tool_code"]["files"]) == len(contract.TOOL_IDENTITY_FILES)
    science = expansion["science_code"]
    # 提交前后都允许 plan-only：脏树须列闭包，干净树须冻结提交/树并有无脏闭包。
    assert science["dirty"] in (True, False)
    if science["dirty"]:
        assert science["closure"]
    else:
        assert science["repo_commit"]
        assert science["repo_tree"]
        assert science.get("closure", []) == []
    text = (output_dir / "expansion.json").read_text(encoding="utf-8")
    assert "/data/" not in text
    assert "attempt-" not in text
    # expansion 顶层可有 generated_utc（运行记录），但科学条件内不得含时戳。
    for case in expansion["cases"]:
        condition_text = canonical_json(case["scientific_condition"])
        assert "started_utc" not in condition_text
        assert "generated_utc" not in condition_text
        assert "attempt-" not in condition_text
        assert "/data/" not in condition_text
    assert not (output_dir / "run.json").exists()
    assert not (output_dir / "cases").exists()


def test_identity_includes_backend_inputs_and_replicate(
    cases: Sequence[Mapping[str, Any]],
    tmp_path: Path,
) -> None:
    """身份包含后端/输入/复现编号与工具闭包，改动任一科学字段即换身份。"""

    condition = copy.deepcopy(cases[0]["scientific_condition"])
    base_identity = contract.condition_identity(condition)

    # 合法但不同的科学字段：身份必须变化（不能沿用旧身份）。
    identity_mutations = {
        "seed": ("seed", 43),
        "replicate": ("replicate_id", "R1"),
        "policy": ("exhaustion_policy", "stop"),
        "timing": (
            "timing",
            {**condition["timing"], "first_response_delay_s": 0.3},
        ),
        "input_sha": (
            "inputs",
            {
                **condition["inputs"],
                "task": {
                    **condition["inputs"]["task"],
                    "sha256": "9" * 64,
                },
            },
        ),
        "tool_code": (
            "tool_code",
            {**condition["tool_code"], "closure_sha256": "8" * 64},
        ),
        "science_code": (
            "science_code",
            {**condition["science_code"], "closure_sha256": "7" * 64},
        ),
    }
    for label, (key, value) in identity_mutations.items():
        mutated = copy.deepcopy(condition)
        mutated[key] = value
        assert contract.condition_identity(mutated) != base_identity, label

    # 非法科学字段：必须拒绝（后端/路径/时戳不能伪造）。
    invalid_mutations = {
        "expected_backend": {
            **condition["expected_backend"],
            "effective": "python",
        },
    }
    for key, value in invalid_mutations.items():
        mutated = copy.deepcopy(condition)
        mutated[key] = value
        with pytest.raises(contract.ContractError):
            contract.validate_condition(mutated)

    # 任何绝对路径/时戳/attempt 前缀都不得进入科学条件。
    for invalid in (
        "/data/fxy/research/Tennis_robot_mujoco_sim",
        "attempt-0000",
        "2026-12-05T00:00:00+00:00",
    ):
        broken = copy.deepcopy(condition)
        broken["inputs"]["robot_profile"]["path"] = invalid
        with pytest.raises(contract.ContractError):
            contract.validate_condition(broken)

    # 工具闭包必须与实际文件字节一致；科学闭包必须来自 git 树。
    tool_code = contract.tool_code_payload(REPO_ROOT)
    assert len(tool_code["files"]) == len(contract.TOOL_IDENTITY_FILES)
    assert len(tool_code["closure_sha256"]) == 64
    science_code = contract.science_code_payload(REPO_ROOT)
    assert science_code["repo_commit"]
    assert science_code["repo_tree"]
    assert science_code["file_count"] > 100
    assert science_code["closure_sha256"] == contract.science_code_payload(
        REPO_ROOT
    )["closure_sha256"]


def test_execution_gate_rejects_timing_drift(
    cases: Sequence[Mapping[str, Any]],
) -> None:
    """worker 只执行签名的科学条件：顶层 timing/config 漂移一律拒绝。"""

    case = copy.deepcopy(cases[0])
    drifted = copy.deepcopy(case)
    drifted["timing"] = {**drifted["timing"], "first_response_delay_s": 9.0}
    with pytest.raises(worker.CaseValidationError):
        worker.validate_case(drifted)

    drifted_config = copy.deepcopy(case)
    drifted_config["config_inputs"] = {
        **drifted_config["config_inputs"],
        "mode_overrides": {
            **drifted_config["config_inputs"]["mode_overrides"],
            "mpc.total_horizon": 999,
        },
    }
    with pytest.raises(worker.CaseValidationError):
        worker.validate_case(drifted_config)

    eroded = copy.deepcopy(case)
    eroded["scientific_condition"]["resolved_config"]["ball_physics"] = None
    with pytest.raises(worker.CaseValidationError):
        worker.validate_case(eroded)

    # 顶层冗余字段正确时仍然通过（避免过度拒绝）。
    assert worker.validate_case(case) is not None


# --------------------------------------------------------------------------- #
# R1-06 / R1-07：线程环境、剩余预算与软超时
# --------------------------------------------------------------------------- #
def test_worker_remaining_deadline_is_not_reset() -> None:
    """软截止折算始终基于同一绝对截止，不重新赠送预算。"""

    now = time.monotonic()
    deadline = now + 0.4
    assert worker.remaining_seconds(deadline, now=now) == pytest.approx(0.4, abs=1e-6)
    assert worker.remaining_seconds(deadline, now=now + 0.3) == pytest.approx(
        0.1, abs=1e-6
    )

    environ: dict[str, str] = {}
    remaining = worker.apply_soft_deadline(deadline, environ=environ, now=now)
    assert remaining == pytest.approx(0.4, abs=1e-6)
    assert environ["R1D_SOFT_DEADLINE_S"] == "0.400000"

    # 第二次折算按当前时刻重算，剩余更少而不是又给 0.4s。
    environ_second: dict[str, str] = {}
    remaining_second = worker.apply_soft_deadline(
        deadline, environ=environ_second, now=now + 0.3
    )
    assert remaining_second == pytest.approx(0.1, abs=1e-6)
    assert environ_second["R1D_SOFT_DEADLINE_S"] == "0.100000"

    # 已过期：不写环境变量。
    expired_environ: dict[str, str] = {}
    assert worker.apply_soft_deadline(
        deadline, environ=expired_environ, now=deadline + 1.0
    ) <= 0.0
    assert "R1D_SOFT_DEADLINE_S" not in expired_environ


def test_worker_expired_deadline_writes_timeout_without_running(
    cases: Sequence[Mapping[str, Any]], tmp_path: Path
) -> None:
    """进程启动后发现预算已过期：写 timeout completion，不创建产物。"""

    case = cases[0]
    case_path = _write_case_file(case, tmp_path / "case.json")
    attempt_dir = tmp_path / "attempt-0000"
    deadline = time.monotonic() - 1.0
    monkeypatch: pytest.MonkeyPatch = pytest.MonkeyPatch()
    try:
        _patch_execution_gates(monkeypatch)
        exit_code = worker.main(
            [
                "--case",
                str(case_path),
                "--output-dir",
                str(attempt_dir),
                "--deadline-monotonic",
                f"{deadline:.6f}",
            ]
        )
    finally:
        monkeypatch.undo()

    assert exit_code == 0
    completion = _read_json(attempt_dir / "completion.json")
    assert completion["schema"] == contract.COMPLETION_SCHEMA
    assert completion["status"] == "timeout"
    assert completion["failure_reason"] == "deadline_expired_before_run"
    assert completion["run_attempted"] is False
    assert completion["deadline"]["deadline_exceeded"] is True
    assert completion["resource"]["deadline_exceeded"] is True
    assert completion["artifacts"] == []
    assert not (attempt_dir / "v12_episode").exists()


def test_worker_records_inherited_thread_env_and_clocks(
    cases: Sequence[Mapping[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """完成回合如实记录继承的线程环境、完整时钟边界与资源事实。"""

    case = cases[0]
    attempt_dir = tmp_path / "attempt-0000"
    completion = _run_fake_attempt(case, attempt_dir, monkeypatch=monkeypatch)

    assert completion["status"] == "completed"
    assert completion["failure_reason"] is None
    assert completion["schema"] == contract.COMPLETION_SCHEMA
    assert completion["metadata"]["contract_version"] == contract.TOOL_VERSION
    thread_env = completion["metadata"]["thread_env"]
    assert thread_env["source"] == "inherited_process_environment"
    expected = contract.collect_thread_env(dict(os.environ))
    assert thread_env["inherited"] == expected
    # 不能伪造线程变量：记录值必须与真实进程环境一致。
    for name in contract.THREAD_ENV_NAMES:
        assert thread_env["inherited"].get(name) == os.environ.get(name)

    clocks = completion["clocks"]
    boundaries = [
        clocks["case_loaded_monotonic"],
        clocks["prepare_done_monotonic"],
        clocks["episode_entry_monotonic"],
        clocks["episode_exit_monotonic"],
        clocks["payload_written_monotonic"],
        clocks["finished_monotonic"],
    ]
    assert boundaries == sorted(boundaries)
    assert completion["resource"]["payload_written"] is True
    assert completion["resource"]["deadline_exceeded"] is False
    assert completion["resource"]["payload_after_deadline"] is False
    assert [item["role"] for item in completion["artifacts"]] == [
        "payload",
        "trajectory",
        "snapshot",
    ]
    assert completion["backend"]["effective"] == "python-fd"
    # 生产 payload 记录 8 个输入角色；case 科学条件只冻结其中 4 个文件角色。
    for role in contract.INPUT_ROLES:
        assert completion["input_sha256"][role] == case["input_files"][role]["sha256"]
    assert completion["timing_report_present"] is True
    assert completion["served"] is True


def test_worker_soft_timeout_keeps_partial_payload(
    cases: Sequence[Mapping[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """软超时仍保留已写产物与评价事实，状态记 timeout 而不是丢弃。"""

    case = cases[0]
    attempt_dir = tmp_path / "attempt-0000"
    report = _timing_report(case, safe=False)
    completion = _run_fake_attempt(
        case,
        attempt_dir,
        monkeypatch=monkeypatch,
        report=report,
        result_metrics={"timed_out": True},
    )
    assert completion["status"] == "timeout"
    assert completion["failure_reason"] == "soft_deadline_exceeded"
    assert completion["deadline"]["deadline_exceeded"] is True
    assert completion["run_attempted"] is True
    assert [item["role"] for item in completion["artifacts"]] == [
        "payload",
        "trajectory",
        "snapshot",
    ]
    assert completion["evaluation"] is not None
    assert completion["timing_report_present"] is True
    assert completion["resource"]["payload_written"] is True


def test_worker_refuses_overwrite_and_bad_identity(
    cases: Sequence[Mapping[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """已有 completion 不覆盖；身份损坏时 exit 2 且不写 evidence。"""

    case = cases[0]
    case_path = _write_case_file(case, tmp_path / "case.json")
    attempt_dir = tmp_path / "attempt-0000"
    attempt_dir.mkdir(parents=True)
    completion_path = attempt_dir / "completion.json"
    completion_path.write_text('{"schema": "existing"}\n', encoding="utf-8")
    original = completion_path.read_bytes()

    monkeypatch.setattr(
        worker.contract,
        "verify_execution_identity",
        lambda condition, *, project_root: dict(CLEAN_CLOSURE_EVIDENCE),
    )
    with pytest.raises(SystemExit):
        worker.main(
            [
                "--case",
                str(case_path),
                "--output-dir",
                str(attempt_dir),
                "--deadline-monotonic",
                f"{time.monotonic() + 60:.6f}",
            ]
        )
    assert completion_path.read_bytes() == original

    broken_case = copy.deepcopy(case)
    broken_case["identity_sha256"] = "f" * 64
    broken_path = _write_case_file(broken_case, tmp_path / "broken_case.json")
    broken_attempt = tmp_path / "attempt-broken"
    exit_code = worker.main(
        [
            "--case",
            str(broken_path),
            "--output-dir",
            str(broken_attempt),
            "--deadline-monotonic",
            f"{time.monotonic() + 60:.6f}",
        ]
    )
    assert exit_code == 2
    assert not (broken_attempt / "completion.json").exists()
    assert not (broken_attempt / "v12_episode").exists()


def test_coordinator_worker_environment_inherits_thread_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """协调器只继承线程环境变量，不做旧调参工具式的强制覆盖。"""

    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    env, thread_env, _ = coordinator._build_worker_environment(REPO_ROOT)
    assert env["OMP_NUM_THREADS"] == "7"
    assert thread_env["OMP_NUM_THREADS"] == "7"
    for name in contract.THREAD_ENV_NAMES:
        if name not in os.environ:
            assert thread_env.get(name) is None
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(REPO_ROOT.resolve())


# --------------------------------------------------------------------------- #
# R1-05：恢复只读预检与零写入
# --------------------------------------------------------------------------- #
def _prepare_valid_run_root(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    case_count: int = 2,
) -> Path:
    """构造一个“已验证 + 有完成 attempt”的输出根。"""

    root = tmp_path / "run"
    selected = list(cases[:case_count])
    selected_pairs = [pair for pair in pairs][: case_count // 2]
    coordinator.write_expansion(root, manifest, selected, selected_pairs)
    expansion = _read_json(root / "expansion.json")
    run_record = coordinator.build_run_record(
        manifest,
        expansion_sha256=coordinator._expansion_sha256(expansion),
        repo_commit=coordinator._repo_commit(REPO_ROOT),
    )
    _write_json(root / "run.json", run_record)
    for case in selected:
        attempt = root / "cases" / str(case["case_id"]) / "attempt-0000"
        _run_fake_attempt(case, attempt, monkeypatch=monkeypatch)
        _write_process_terminal(attempt)
    return root


def _preflight(
    root: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """调用协调器恢复前只读预检。"""

    manifest_path, manifest_sha256 = coordinator._manifest_source(manifest)
    return coordinator._preflight_output(
        root,
        cases=cases,
        pairs=pairs,
        manifest=manifest,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
    )


def test_resume_preflight_accepts_verified_terminal_attempts(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """已完成且证据完整的 attempt 可被恢复预检接受。"""

    root = _prepare_valid_run_root(
        tmp_path, manifest, cases, pairs, monkeypatch, case_count=2
    )
    result = _preflight(root, manifest, cases[:2], pairs[:1])
    assert result["expansion"] is not None
    assert result["run"] is not None


def test_resume_preflight_rejects_identity_mismatch_with_zero_write(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """case.json 身份被篡改：退出 2 且不写任何文件。"""

    root = _prepare_valid_run_root(
        tmp_path, manifest, cases, pairs, monkeypatch, case_count=2
    )
    case_path = root / "cases" / str(cases[0]["case_id"]) / "attempt-0000" / "case.json"
    case_doc = _read_json(case_path)
    case_doc["seed"] = 43
    _write_json(case_path, case_doc)

    before = _snapshot_tree(root)
    with pytest.raises(coordinator.ComparisonError):
        _preflight(root, manifest, cases[:2], pairs[:1])
    assert _snapshot_tree(root) == before


def test_resume_preflight_rejects_tampered_expansion(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """expansion 中的 case 摘要被篡改时拒绝续跑（零写入）。"""

    root = _prepare_valid_run_root(
        tmp_path, manifest, cases, pairs, monkeypatch, case_count=2
    )
    expansion_path = root / "expansion.json"
    expansion = _read_json(expansion_path)
    expansion["cases"][0]["identity_sha256"] = "f" * 64
    _write_json(expansion_path, expansion)

    before = _snapshot_tree(root)
    with pytest.raises(coordinator.ComparisonError):
        _preflight(root, manifest, cases[:2], pairs[:1])
    assert _snapshot_tree(root) == before


def test_resume_preflight_blocks_live_attempt_process(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """父进程仍存活（process.json state=running）时禁止启动新 worker。"""

    root = _prepare_valid_run_root(
        tmp_path, manifest, cases, pairs, monkeypatch, case_count=2
    )
    attempt = root / "cases" / str(cases[0]["case_id"]) / "attempt-0000"
    _write_json(
        attempt / "process.json",
        {
            "schema": "r1d_tuning_process_v1",
            "pid": os.getpid(),
            "pgid": os.getpgid(0),
            "started_utc": "2026-12-05T00:00:00+00:00",
            "state": "running",
        },
    )
    with pytest.raises(coordinator.ComparisonError):
        _preflight(root, manifest, cases[:2], pairs[:1])


def test_resume_accepts_verified_timeout_attempt(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """可核验的 timeout 终态可跳过，而不是阻断整个批次（R1-05）。"""

    root = tmp_path / "run"
    selected = list(cases[:2])
    coordinator.write_expansion(root, manifest, selected, pairs[:1])
    expansion = _read_json(root / "expansion.json")
    _write_json(
        root / "run.json",
        coordinator.build_run_record(
            manifest,
            expansion_sha256=coordinator._expansion_sha256(expansion),
            repo_commit=coordinator._repo_commit(REPO_ROOT),
        ),
    )
    attempt = root / "cases" / str(selected[0]["case_id"]) / "attempt-0000"
    _run_fake_attempt(
        selected[0],
        attempt,
        monkeypatch=monkeypatch,
        report=_timing_report(selected[0], safe=False, contact_outcome="unknown"),
        result_metrics={"timed_out": True},
    )
    _write_process_terminal(attempt, timed_out=True, exit_code=0)

    result = _preflight(root, manifest, selected, pairs[:1])
    assert result["run"] is not None
    status = coordinator._classify_attempt(attempt, selected[0])
    assert status["status"] == "timeout"


def test_resume_skips_verified_completed_attempt_without_spawning(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """run_cases 对已验证完成 attempt 记 skipped_resumed 且不启动 worker。"""

    root = _prepare_valid_run_root(
        tmp_path, manifest, cases, pairs, monkeypatch, case_count=2
    )
    run_record = _read_json(root / "run.json")
    run_record["cases"] = []
    calls: list[Any] = []

    def _fail_spawn(*args: Any, **kwargs: Any) -> Any:
        calls.append((args, kwargs))
        raise AssertionError("不应启动 worker 子进程")

    from scripts.exp import episode_process as episode_process_module

    monkeypatch.setattr(
        episode_process_module, "run_episode_subprocess", _fail_spawn
    )
    updated = coordinator.run_cases(
        manifest,
        list(cases[:2]),
        output_dir=root,
        worker_script=tmp_path / "not_exists_worker.py",
        run_record=run_record,
    )
    assert calls == []
    skipped = [item for item in updated["cases"] if item["status"] == "skipped_resumed"]
    assert len(skipped) == 2
    assert all(item["previous_status"] == "completed" for item in skipped)


def test_retry_appends_new_attempt_without_overwriting(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """显式重试写 attempt-0001，attempt-0000 字节不变（R1-05）。"""

    root = _prepare_valid_run_root(
        tmp_path, manifest, cases, pairs, monkeypatch, case_count=2
    )
    attempt0 = root / "cases" / str(cases[0]["case_id"]) / "attempt-0000"
    original = _snapshot_tree(attempt0)
    attempt1 = attempt0.parent / "attempt-0001"
    _run_fake_attempt(cases[0], attempt1, monkeypatch=monkeypatch)
    _write_process_terminal(attempt1)
    assert _snapshot_tree(attempt0) == original
    status = coordinator._classify_attempt(attempt1, cases[0])
    assert status["status"] == "completed"
    assert status["attempt_id"] == 1


# --------------------------------------------------------------------------- #
# 提取器合成数据集（v2 证据；全部在 pytest 临时目录，不碰真实 results/）
# --------------------------------------------------------------------------- #
def _policy_controls(policy: str) -> list[dict[str, Any]]:
    """按策略构造控制来源序列：JT 侧有回退段，stop 侧有锁存段。"""

    if policy == "jt":
        return _standard_controls()
    controls: list[dict[str, Any]] = []
    step = 0
    for _ in range(40):
        controls.append(_control(step, "startup_hold"))
        step += 1
    for _ in range(200):
        controls.append(_control(step, "accepted_plan", plan_id=1))
        step += 1
    for _ in range(20):
        controls.append(_control(step, "policy_stop"))
        step += 1
    for _ in range(10):
        controls.append(_control(step, "hold"))
        step += 1
    return controls


def _default_report(case: Mapping[str, Any]) -> dict[str, Any]:
    """按策略构造一份“默认合格”的 timing 报告。"""

    policy = str(case["exhaustion_policy"])
    controls = _policy_controls(policy)
    if policy == "stop":
        return _timing_report(
            case,
            controls=controls,
            stop_reason="plan_exhausted",
            contact_outcome="qualified",
        )
    return _timing_report(
        case,
        controls=controls,
        stop_reason="main_cutoff",
        contact_outcome="qualified",
    )


def _build_run_record_for_dataset(
    root: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    statuses: Mapping[str, str],
) -> None:
    """写 run.json：绑定 expansion 摘要，并给每个 case 记录包装器资源事实。"""

    expansion = _read_json(root / "expansion.json")
    run_record = coordinator.build_run_record(
        manifest,
        expansion_sha256=coordinator._expansion_sha256(expansion),
        repo_commit=coordinator._repo_commit(REPO_ROOT),
    )
    run_record["status"] = "completed"
    # R2-01：模拟生产扁平追加格式（每 attempt 一条记录，无 case 级汇总）。
    run_cases: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case["case_id"])
        status = statuses.get(case_id, "missing")
        if status == "missing":
            continue
        attempt_dir = root / "cases" / case_id / "attempt-0000"
        completion_file = attempt_dir / "completion.json"
        sha = _sha256_file(completion_file) if completion_file.is_file() else ""
        run_cases.append(
            {
                "case_id": case_id,
                "case_key": case["case_key"],
                "attempt_id": 0,
                "status": status,
                "started_utc": "2026-12-05T00:00:00+00:00",
                "finished_utc": "2026-12-05T00:01:00+00:00",
                "wrapper_wall_s": 60.0,
                "wrapper_finished_utc": "2026-12-05T00:01:00+00:00",
                "resource_complete": status == "completed",
                "budget_s": 900.0,
                "worker_exit_code": 0 if status in {"completed", "timeout"} else 1,
                "worker_timed_out": status == "timeout",
                "worker_interrupted": False,
                "completion_sha256": sha,
            }
        )
    run_record["cases"] = run_cases
    _write_json(root / "run.json", run_record)


def _make_dataset(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    *,
    statuses: Mapping[str, str] | None = None,
    reports: Mapping[str, Mapping[str, Any]] | None = None,
    controls: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    skip: Sequence[str] = (),
) -> Path:
    """构造 v2 合成证据根：8 case 展开 + 指定终态的 attempt 目录。"""

    root = tmp_path / "run"
    coordinator.write_expansion(root, manifest, list(cases), list(pairs))
    status_plan = dict(statuses or {case["case_id"]: "completed" for case in cases})
    report_plan = dict(reports or {})
    control_plan = dict(controls or {})
    for case in cases:
        case_id = str(case["case_id"])
        if case_id in skip:
            continue
        status = status_plan.get(case_id, "completed")
        if status == "missing":
            continue
        attempt_dir = root / "cases" / case_id / "attempt-0000"
        report = dict(report_plan.get(case_id) or _default_report(case))
        if case_id in control_plan:
            report = _timing_report(
                case,
                controls=control_plan[case_id],
                stop_reason=report.get("stop", {}).get("reason", "main_cutoff"),
                safe=bool(
                    report.get("evaluation", {}).get("safe_complete_success", True)
                ),
                contact_outcome=str(report.get("contact_outcome", "qualified")),
            )
        if status == "completed":
            _run_fake_attempt(
                case,
                attempt_dir,
                monkeypatch=monkeypatch,
                report=report,
            )
            _write_process_terminal(attempt_dir)
        elif status == "timeout":
            _run_fake_attempt(
                case,
                attempt_dir,
                monkeypatch=monkeypatch,
                report=report,
                result_metrics={"timed_out": True},
            )
            _write_process_terminal(attempt_dir, timed_out=True)
        elif status == "error":
            _run_fake_attempt(
                case,
                attempt_dir,
                monkeypatch=monkeypatch,
                report=report,
                raise_runner=True,
            )
            _write_process_terminal(attempt_dir, exit_code=1)
        else:  # pragma: no cover - 测试参数错误
            raise AssertionError(f"未知状态：{status}")
    _build_run_record_for_dataset(root, manifest, cases, status_plan)
    return root


def _patch_clean_closures(monkeypatch: pytest.MonkeyPatch) -> None:
    """让提取器在脏工作树中也能得到“干净科学闭包”的测试证据。"""

    monkeypatch.setattr(
        extractor.contract,
        "verify_condition_closures",
        lambda condition, *, project_root: dict(CLEAN_CLOSURE_EVIDENCE),
    )


def _run_extract(root: Path, output_dir: Path) -> dict[str, Any]:
    """执行提取并返回四份产物的解析结果。"""

    summary = extractor.extract_comparison(root, output_dir=output_dir)
    attempts = _read_csv_rows(output_dir / "attempts.csv")
    cases = _read_csv_rows(output_dir / "cases.csv")
    pairs = _read_csv_rows(output_dir / "pairs.csv")
    completeness = _read_json(output_dir / "completeness.json")
    return {
        "summary": summary,
        "attempts": attempts,
        "cases": cases,
        "pairs": pairs,
        "completeness": completeness,
    }


def _row(rows: Sequence[Mapping[str, str]], key: str, value: str) -> dict[str, str]:
    """按字段取值定位 CSV 行。"""

    for row in rows:
        if row.get(key) == value:
            return dict(row)
    raise AssertionError(f"找不到 {key}={value} 的行")


# --------------------------------------------------------------------------- #
# E2：提取合同
# --------------------------------------------------------------------------- #
def test_failed_unserved_missing_cases_remain_in_denominator(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """失败/timeout/缺失都留在 8 case/4 pair 分母中，pair 不因缺行消失。"""

    _patch_clean_closures(monkeypatch)
    statuses = {"torque-burst-jt": "timeout", "torque-burst-stop": "error"}
    root = _make_dataset(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        statuses=statuses,
        skip=("position-overrun-stop",),
    )
    result = _run_extract(root, tmp_path / "analysis")
    summary = result["summary"]
    assert summary["expected_case_count"] == 8
    assert summary["expected_pair_count"] == 4
    assert len(result["attempts"]) == 7
    assert len(result["cases"]) == 8
    assert len(result["pairs"]) == 4
    assert all(row["pair_complete"] in {"0", "1"} for row in result["pairs"])
    missing_case = _row(result["cases"], "case_id", "position-overrun-stop")
    assert missing_case["primary_status"] == "missing"
    assert missing_case["case_complete"] == "0"
    for case_id in statuses:
        row = _row(result["cases"], "case_id", case_id)
        assert row["primary_status"] in {"timeout", "error"}
        assert row["overall_case_success"] in {"", "0"}
    assert result["completeness"]["expected_case_count"] == 8
    assert result["completeness"]["expected_pair_count"] == 4


def test_retry_does_not_replace_primary_failure(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """attempt-0000 失败时，补测 attempt-0001 不得提升为主分析。"""

    _patch_clean_closures(monkeypatch)
    statuses = {"torque-burst-jt": "error"}
    root = _make_dataset(
        tmp_path, manifest, cases, pairs, monkeypatch, statuses=statuses
    )
    failed_attempt = root / "cases" / "torque-burst-jt" / "attempt-0000"
    retry_attempt = failed_attempt.parent / "attempt-0001"
    _run_fake_attempt(
        cases[0], retry_attempt, monkeypatch=monkeypatch, report=_default_report(cases[0])
    )
    _write_process_terminal(retry_attempt)

    result = _run_extract(root, tmp_path / "analysis")
    rows = [
        row
        for row in result["attempts"]
        if row["case_id"] == "torque-burst-jt"
    ]
    assert {row["attempt_id"] for row in rows} == {"0", "1"}
    primary = _row(rows, "attempt_id", "0")
    retry = _row(rows, "attempt_id", "1")
    assert primary["is_primary"] == "1"
    assert retry["is_primary"] == "0"
    assert primary["status"] == "error"
    assert primary["overall_attempt_success"] == "0"
    case_row = _row(result["cases"], "case_id", "torque-burst-jt")
    assert case_row["primary_status"] == "error"
    assert case_row["retry_attempt_ids"] == "1"


def test_missing_primary_attempt_is_not_promoted(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """attempt-0000 缺失时主分析为 missing，不把 attempt-0001 提升为 0。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    attempt0 = root / "cases" / "torque-burst-jt" / "attempt-0000"
    attempt1 = attempt0.parent / "attempt-0001"
    attempt0.rename(attempt1)

    result = _run_extract(root, tmp_path / "analysis")
    rows = [
        row for row in result["attempts"] if row["case_id"] == "torque-burst-jt"
    ]
    assert len(rows) == 1
    assert rows[0]["attempt_id"] == "1"
    assert rows[0]["is_primary"] == "0"
    assert rows[0]["is_first_attempt"] == "0"
    case_row = _row(result["cases"], "case_id", "torque-burst-jt")
    assert case_row["primary_status"] == "missing"
    assert case_row["primary_attempt_id"] == ""
    assert case_row["overall_case_success"] == ""
    assert case_row["retry_attempt_ids"] == "1"


def test_tampered_payload_digest_is_invalid_not_completed(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """payload 内容被改但 completion 摘要未更新：invalid，不静默采信。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    payload_path = (
        root
        / "cases"
        / "torque-burst-jt"
        / "attempt-0000"
        / "v12_episode"
        / "v12_episode.json"
    )
    payload = _read_json(payload_path)
    # 翻转评价事实而不更新 completion 摘要：必须被摘要校验拦截。
    payload["timing_report"]["evaluation"]["safe_complete_success"] = False
    payload["timing_report"]["evaluation"]["contact_success"] = False
    _write_json(payload_path, payload)

    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", "torque-burst-jt")
    assert row["status"] == "invalid"
    assert row["artifact_digest_match"] == "0"
    assert "artifacts.payload.sha256" in row["reason"]
    case_row = _row(result["cases"], "case_id", "torque-burst-jt")
    assert case_row["primary_status"] == "invalid"
    assert case_row["overall_case_success"] in {"", "0"}


def test_qualified_contact_is_not_complete_success(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """接触合格≠完整成功：safe_complete_success=false 时整体成功为 0。"""

    _patch_clean_closures(monkeypatch)
    reports = {
        "torque-burst-jt": _timing_report(
            cases[0], safe=False, contact_outcome="qualified"
        )
    }
    root = _make_dataset(
        tmp_path, manifest, cases, pairs, monkeypatch, reports=reports
    )
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", "torque-burst-jt")
    assert row["status"] == "completed"
    assert row["contact_outcome"] == "qualified"
    assert row["eval_contact_success"] == "1"
    assert row["eval_safe_complete_success"] == "0"
    assert row["overall_attempt_success"] == "0"
    assert "evaluation.safe_complete_success" in row["explicit_failure_fields"]


def test_startup_hold_is_not_buffer_exhaustion(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """只有 startup_hold/hold 而没有回退段时不判 JT 耗尽。"""

    _patch_clean_closures(monkeypatch)
    hold_only = [_control(step, "startup_hold") for step in range(40)]
    hold_only += [_control(step, "accepted_plan", plan_id=1) for step in range(40, 80)]
    hold_only += [_control(step, "hold") for step in range(80, 90)]
    report = _timing_report(
        cases[0], controls=hold_only, stop_reason="mpc_done"
    )
    root = _make_dataset(
        tmp_path, manifest, cases, pairs, monkeypatch,
        reports={"torque-burst-jt": report},
    )
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", "torque-burst-jt")
    assert row["jt_attribution"] == "none"
    assert row["exhausted_jt_steps"] == "0"
    # 没有回退段时“未归因步数”是确知 0，不是 unknown。
    assert row["jt_unattributed_steps"] in {"", "0"}
    assert row["plan_exhausted"] == "0"


def test_jt_attribution_requires_accepted_plan_evidence(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """回退段能关联已接纳计划才算耗尽；否则 unknown 而不是 0。"""

    _patch_clean_closures(monkeypatch)
    # 1) 正常归因：3 步回退且 plan_id=1 已在请求账中 applied。
    attributed = _timing_report(cases[0])
    # 2) 无法归因：回退段指向未接纳的 plan_id。
    unmatched_controls = _policy_controls("jt")
    for item in unmatched_controls:
        if item["control_source"] == "buffer_fallback":
            item["plan_id"] = 99
    unattributed = _timing_report(
        cases[2], controls=unmatched_controls, stop_reason="main_cutoff"
    )
    # 3) 控制步缺失/乱序：直接标 invalid_controls，不累计。
    invalid_controls = _policy_controls("jt")
    invalid_controls[45].pop("physical_step")
    invalid_report = _timing_report(
        cases[4], controls=invalid_controls, stop_reason="main_cutoff"
    )
    root = _make_dataset(
        tmp_path, manifest, cases, pairs, monkeypatch,
        reports={
            "torque-burst-jt": attributed,
            "torque-overrun-jt": unattributed,
            "position-burst-jt": invalid_report,
        },
    )
    result = _run_extract(root, tmp_path / "analysis")
    good = _row(result["attempts"], "case_id", "torque-burst-jt")
    assert good["jt_attribution"] == "attributed"
    assert good["exhausted_jt_steps"] == "3"
    assert good["jt_cumulative_steps_all"] == "3"
    assert good["plan_exhausted_source"] == "attributed_fallback"

    unknown = _row(result["attempts"], "case_id", "torque-overrun-jt")
    assert unknown["jt_attribution"] == "unattributable"
    assert unknown["jt_unattributed_steps"] == "3"
    assert unknown["exhausted_jt_steps"] == ""

    broken = _row(result["attempts"], "case_id", "position-burst-jt")
    assert broken["jt_attribution"] == "invalid_controls"
    assert broken["exhausted_jt_steps"] == ""
    assert broken["jt_unattributed_steps"] == ""


def test_observation_incomplete_blocks_overall_success(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """观察窗未完成时整体成功必须为 0（不能只看 safe_complete_success）。"""

    _patch_clean_closures(monkeypatch)
    report = _timing_report(cases[0], observation=False)
    root = _make_dataset(
        tmp_path, manifest, cases, pairs, monkeypatch,
        reports={"torque-burst-jt": report},
    )
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", "torque-burst-jt")
    assert row["observation_complete"] == "0"
    assert row["eval_safe_complete_success"] == "1"
    assert row["overall_attempt_success"] == "0"
    assert "stop.observation_complete" in row["explicit_failure_fields"]


def test_parent_cleanup_failure_blocks_overall_success(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """父进程清理异常时整体成功必须为 0（不能只看回合评价）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    attempt = root / "cases" / "torque-burst-jt" / "attempt-0000"
    _write_process_terminal(
        attempt, cleanup_error="进程组清理未确认"
    )
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", "torque-burst-jt")
    # R3-01：finished 记录携带非空 cleanup_error 属于明确冲突（清理未确认），
    # 必须是 invalid 而不是可判定的成功/失败。
    assert row["status"] == "invalid"
    assert row["process_cleanup_error"]
    assert row["overall_attempt_success"] == ""
    assert row["completion_payload_conflict"] == "process.cleanup_error"
    assert "process.cleanup_error" in row["reason"]


def test_unknown_fields_stay_unknown(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺失评价证据时整体成功留空（unknown），不得代填 0/1。"""

    _patch_clean_closures(monkeypatch)
    # 直接构造一个完成但 timing_report 没有 evaluation 的 attempt。
    root = _make_dataset(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        statuses={"torque-burst-jt": "missing"},
        skip=("torque-burst-jt",),
    )
    attempt = root / "cases" / "torque-burst-jt" / "attempt-0000"
    # 先正常完成一次，再移除 payload 中的 evaluation 并同步摘要，
    # 模拟“完成但评价证据缺失”的真实缺陷形态。
    _run_fake_attempt(
        cases[0], attempt, monkeypatch=monkeypatch, report=_default_report(cases[0])
    )
    payload_path = attempt / "v12_episode" / "v12_episode.json"
    payload = _read_json(payload_path)
    payload["timing_report"].pop("evaluation", None)
    payload["timing_report"].pop("contact_outcome", None)
    _write_json(payload_path, payload)
    new_payload_sha = _sha256_file(payload_path)
    completion_path = attempt / "completion.json"
    completion = _read_json(completion_path)
    completion["evaluation"] = None
    for artifact in completion["artifacts"]:
        if artifact["role"] == "payload":
            artifact["sha256"] = new_payload_sha
            artifact["size_bytes"] = payload_path.stat().st_size
    _write_json(completion_path, completion)
    _write_process_terminal(attempt)
    # 重新绑定 run.json 摘要（该 case 现在有完成 attempt）。
    statuses = {case["case_id"]: "completed" for case in cases}
    _build_run_record_for_dataset(root, manifest, cases, statuses)

    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", "torque-burst-jt")
    assert row["status"] == "completed"
    assert row["eval_safe_complete_success"] == ""
    assert row["overall_attempt_success"] == ""
    assert "evaluation" in row["missing_fields"]
    case_row = _row(result["cases"], "case_id", "torque-burst-jt")
    assert case_row["overall_case_success"] == ""


def test_pairs_keep_observable_divergence_with_identity(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """干净 v2 数据集上 4 对身份匹配、观测到 JT 回退/stop 锁存分歧。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    result = _run_extract(root, tmp_path / "analysis")
    for row in result["pairs"]:
        assert row["pair_complete"] == "1"
        assert row["pair_identity_match"] == "true"
        assert row["pair_structure_match"] == "1"
        assert row["pair_analysis_eligible"] == "1"
        assert row["jt_first_plan_accepted"] == "1"
        assert row["stop_first_plan_accepted"] == "1"
        assert row["stop_plan_exhausted"] == "1"
        assert row["jt_plan_exhausted"] == "1"
        assert row["jt_effect_observable"] == "1"
        assert row["jt_exhausted_jt_steps"] == "3"
        assert row["stop_exhausted_jt_steps"] == "0"
    all_attempts = result["attempts"]
    assert all(row["status"] == "completed" for row in all_attempts)
    assert result["completeness"]["complete_attempt_count"] == 8
    assert result["completeness"]["invalid_attempt_count"] == 0
    assert result["summary"]["identity_consistent"] is True


def test_extractor_cli_rejects_bad_root(tmp_path: Path) -> None:
    """root 不存在时退出码 2 且 stderr 给出中文错误。"""

    output_dir = tmp_path / "analysis"
    code = extractor.main(
        ["--root", str(tmp_path / "not_exists"), "--output-dir", str(output_dir)]
    )
    assert code == 2


# --------------------------------------------------------------------------- #
# R2-fix：生产 run.json / 摘要 / 角色 / 终态 / 物理事实合同
# --------------------------------------------------------------------------- #
def _attempt_dir_of(root: Path, case_id: str, attempt_id: int = 0) -> Path:
    """返回合成证据根下的 attempt 目录。"""

    return root / "cases" / case_id / f"attempt-{attempt_id:04d}"


def _payload_path_of(root: Path, case_id: str, attempt_id: int = 0) -> Path:
    """返回 attempt 内 v12 payload 的规范路径。"""

    return _attempt_dir_of(root, case_id, attempt_id) / "v12_episode" / "v12_episode.json"


def _rewrite_payload(
    root: Path, case_id: str, mutate: Callable[[dict[str, Any]], None]
) -> None:
    """改写 payload、同步 completion 工件摘要与 run.json 完成摘要（测试辅助）。"""

    attempt_dir = _attempt_dir_of(root, case_id)
    payload_path = _payload_path_of(root, case_id)
    payload = _read_json(payload_path)
    mutate(payload)
    _write_json(payload_path, payload)
    completion_path = attempt_dir / "completion.json"
    completion = _read_json(completion_path)
    for entry in completion["artifacts"]:
        if entry["role"] == "payload":
            entry["sha256"] = _sha256_file(payload_path)
            entry["size_bytes"] = payload_path.stat().st_size
    _write_json(completion_path, completion)
    run = _read_json(root / "run.json")
    for record in run["cases"]:
        if record["case_id"] == case_id and record["attempt_id"] == 0:
            record["completion_sha256"] = _sha256_file(completion_path)
    _write_json(root / "run.json", run)


def _flat_run_record(
    case: Mapping[str, Any], attempt_id: int, status: str, attempt_dir: Path
) -> dict[str, Any]:
    """构造与生产协调器一致的扁平 run.json 记录（测试辅助）。"""

    completion = attempt_dir / "completion.json"
    return {
        "case_id": case["case_id"],
        "case_key": case["case_key"],
        "attempt_id": attempt_id,
        "status": status,
        "started_utc": "2026-12-05T00:00:00+00:00",
        "finished_utc": "2026-12-05T00:01:00+00:00",
        "wrapper_wall_s": 60.0,
        "wrapper_finished_utc": "2026-12-05T00:01:00+00:00",
        "resource_complete": status == "completed",
        "budget_s": 900.0,
        "worker_exit_code": 0 if status in {"completed", "timeout"} else 1,
        "worker_timed_out": status == "timeout",
        "worker_interrupted": False,
        "completion_sha256": _sha256_file(completion) if completion.is_file() else "",
    }


def test_flat_production_run_records_index_every_attempt(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """生产扁平追加记录能被提取器按 (case_id, attempt_id) 索引（R2-01）。

    重试追加 attempt-0001 时，主分析仍固定 attempt-0000；两条记录都保留。
    """

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    target = cases[0]
    case_id = str(target["case_id"])
    attempt0 = _attempt_dir_of(root, case_id, 0)
    attempt1 = _attempt_dir_of(root, case_id, 1)
    # 先复制出一次成功重试，再把首次 attempt 改成 timeout 科学失败。
    shutil.copytree(attempt0, attempt1)
    completion1 = _read_json(attempt1 / "completion.json")
    completion1["attempt_id"] = 1
    _write_json(attempt1 / "completion.json", completion1)
    completion0 = _read_json(attempt0 / "completion.json")
    completion0["status"] = "timeout"
    completion0["failure_reason"] = "hard_timeout"
    _write_json(attempt0 / "completion.json", completion0)
    _write_process_terminal(attempt0, exit_code=0, timed_out=True)
    run = _read_json(root / "run.json")
    records = []
    for record in run["cases"]:
        if record["case_id"] == case_id:
            refreshed = _flat_run_record(target, 0, "timeout", attempt0)
            records.append(refreshed)
        else:
            records.append(record)
    records.append(_flat_run_record(target, 1, "completed", attempt1))
    run["cases"] = records
    _write_json(root / "run.json", run)

    result = _run_extract(root, tmp_path / "analysis")
    assert len(result["attempts"]) == 9
    primary = _row(
        [row for row in result["attempts"] if row["case_id"] == case_id],
        "attempt_id",
        "0",
    )
    retry = _row(
        [row for row in result["attempts"] if row["case_id"] == case_id],
        "attempt_id",
        "1",
    )
    assert primary["status"] == "timeout"
    assert primary["is_first_attempt"] == "1"
    assert primary["is_primary"] == "1"
    assert primary["run_attempt_status"] == "timeout"
    assert primary["run_completion_sha256_match"] == "1"
    assert retry["status"] == "completed"
    assert retry["is_primary"] == "0"
    assert retry["run_attempt_status"] == "completed"
    assert retry["run_completion_sha256_match"] == "1"
    case_row = _row(result["cases"], "case_id", case_id)
    assert case_row["primary_status"] == "timeout"
    assert case_row["primary_attempt_id"] == "0"
    assert case_row["retry_attempt_ids"] == "1"


def test_skipped_resumed_record_is_not_execution_evidence(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """恢复跳过的 skipped_resumed 行不得被当作资源/时钟证据（R2-01）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    target = cases[0]
    case_id = str(target["case_id"])
    run = _read_json(root / "run.json")
    run["cases"] = [
        record for record in run["cases"] if record["case_id"] != case_id
    ]
    run["cases"].append(
        {
            "case_id": case_id,
            "attempt_id": 0,
            "status": "skipped_resumed",
            "previous_status": "completed",
            "skipped": True,
        }
    )
    _write_json(root / "run.json", run)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "completed"
    assert row["run_attempt_status"] == ""
    assert row["resource_complete"] == ""
    assert row["run_completion_sha256_match"] == ""
    assert row["overall_attempt_success"] == ""


def test_conflicting_flat_run_records_mark_invalid(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一 attempt 出现摘要冲突的多条执行记录时不得当成功（R2-01）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    run = _read_json(root / "run.json")
    forged = dict(_flat_run_record(cases[0], 0, "completed", _attempt_dir_of(root, case_id)))
    forged["completion_sha256"] = "f" * 64
    run["cases"].append(forged)
    _write_json(root / "run.json", run)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""
    assert "run.attempt_record" in row["completion_payload_conflict"]


def test_artifact_role_path_binding_rejects_swapped_paths(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """payload/trajectory 角色与规范路径错配必须 invalid（R2-02）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    completion_path = _attempt_dir_of(root, case_id) / "completion.json"
    completion = _read_json(completion_path)
    by_role = {entry["role"]: entry for entry in completion["artifacts"]}
    by_role["payload"]["path"] = by_role["trajectory"]["path"]
    _write_json(completion_path, completion)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""
    assert row["artifact_digest_match"] in {"0", ""}


def test_payload_physics_hash_conflict_is_invalid(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """payload 物理身份与输入摘要冲突时不得当成功（R2-02/R2-04）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])

    def _mutate(payload: dict[str, Any]) -> None:
        payload["physics_identity"]["hash"] = "9" * 64

    _rewrite_payload(root, case_id, _mutate)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""
    assert row["physics_identity_hash"] == "9" * 64
    assert row["effective_physics_sha256"] == "4" * 64


def test_run_completion_sha_mismatch_is_invalid(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run.json 记录的 completion 摘要与实际文件冲突必须 invalid（R2-02）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    run = _read_json(root / "run.json")
    for record in run["cases"]:
        if record["case_id"] == case_id:
            record["completion_sha256"] = "0" * 64
    _write_json(root / "run.json", run)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""
    assert row["run_completion_sha256_match"] == "0"


def test_missing_process_record_blocks_success(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completed attempt 缺 process.json 时整体成功必须 unknown（R2-03/R2-04）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    (_attempt_dir_of(root, case_id) / "process.json").unlink()
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "completed"
    assert row["process_state"] == ""
    assert row["overall_attempt_success"] == ""


def test_stop_unsafe_flag_blocks_success(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """payload.stop.unsafe=True 时整体成功不得为 1（R2-04）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])

    def _mutate(payload: dict[str, Any]) -> None:
        payload["timing_report"]["stop"]["unsafe"] = True

    _rewrite_payload(root, case_id, _mutate)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "completed"
    assert row["overall_attempt_success"] == "0"


def test_pair_actual_physics_drift_is_not_comparable(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同条件但两侧实际物理事实不同：pair 不得判可比较（R2-04）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    stop_case_id = "torque-burst-stop"

    def _mutate(payload: dict[str, Any]) -> None:
        payload["physics_identity"]["hash"] = "9" * 64
        payload["input_sha256"]["effective_physics"] = "9" * 64

    _rewrite_payload(root, stop_case_id, _mutate)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["pairs"], "pair_key", cases[0]["pair_key"])
    assert row["pair_identity_match"] == "false"
    assert row["pair_structure_match"] == "0"
    assert row["pair_analysis_eligible"] == "0"
    assert "pair_actual_facts_mismatch" in row["missing_fields"]


def test_preflight_rejects_orphan_attempt_without_run_files(
    tmp_path: Path,
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    manifest: Mapping[str, Any],
) -> None:
    """只有 attempt 目录而缺 expansion/run 时必须零写入拒绝（R2-03）。"""

    output = tmp_path / "orphan"
    attempt_dir = output / "cases" / str(cases[0]["case_id"]) / "attempt-0000"
    attempt_dir.mkdir(parents=True)
    (attempt_dir / "completion.json").write_text("{}", encoding="utf-8")
    before = sorted(str(path.relative_to(output)) for path in output.rglob("*"))
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator._preflight_output(
            output,
            cases=list(cases),
            pairs=list(pairs),
            manifest=manifest,
            manifest_path=str(MANIFEST_PATH),
            manifest_sha256=_sha256_file(MANIFEST_PATH),
        )
    assert excinfo.value.exit_code == 2
    after = sorted(str(path.relative_to(output)) for path in output.rglob("*"))
    assert before == after


def _new_run_record(
    root: Path, manifest: Mapping[str, Any], cases: Sequence[Mapping[str, Any]], pairs: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """写出 expansion 并返回协调器的初始 run.json 记录。"""

    coordinator.write_expansion(root, manifest, list(cases), list(pairs))
    expansion = _read_json(root / "expansion.json")
    return coordinator.build_run_record(
        manifest,
        expansion_sha256=coordinator._expansion_sha256(expansion),
        repo_commit=coordinator._repo_commit(REPO_ROOT),
    )


def _rewrite_completion(
    root: Path, case_id: str, mutate: Callable[[dict[str, Any]], None]
) -> None:
    """改写 completion 并同步 run.json 的完成摘要（测试辅助）。"""

    attempt_dir = _attempt_dir_of(root, case_id)
    completion_path = attempt_dir / "completion.json"
    completion = _read_json(completion_path)
    mutate(completion)
    _write_json(completion_path, completion)
    run = _read_json(root / "run.json")
    for record in run["cases"]:
        if record["case_id"] == case_id and record["attempt_id"] == 0:
            record["completion_sha256"] = _sha256_file(completion_path)
    _write_json(root / "run.json", run)


def _rewrite_process(root: Path, case_id: str, mutate: Any) -> None:
    """改写 process.json（测试辅助）。"""

    process_path = _attempt_dir_of(root, case_id) / "process.json"
    process = _read_json(process_path)
    data = mutate(process)
    _write_json(process_path, data if isinstance(data, Mapping) else process)


def _prepare_fake_worker_run(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    template_case: Mapping[str, Any],
    *,
    overrides: Mapping[str, Any] | None = None,
    selected: Sequence[Mapping[str, Any]] | None = None,
    run_record: dict[str, Any] | None = None,
) -> tuple[Path, dict[str, Any], Path, list[Mapping[str, Any]]]:
    """准备真实 episode_process + fake worker 子进程的 run_cases 输入。"""

    _patch_clean_closures(monkeypatch)
    root = tmp_path / "run"
    if run_record is None:
        run_record = _new_run_record(root, manifest, cases, pairs)
    template = _fake_worker_template(template_case, **dict(overrides or {}))
    script = _install_fake_worker(tmp_path, template)
    selected_cases = list(selected if selected is not None else [cases[0]])
    return root, run_record, script, selected_cases


def test_production_run_cases_writes_flat_indexable_run_record(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实协调器 run_cases → 真子进程 fake worker → 提取器全链路（R2-01/R3-03）。

    只跑同一 pair 的两个 case（不运行真实 MuJoCo 回放，也不重跑 pilot）。
    """

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path, manifest, cases, pairs, monkeypatch, cases[0], selected=cases[:2]
    )
    result = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=run_record,
    )
    assert result["status"] == "completed"
    records = result["cases"]
    assert len(records) == 2
    for record in records:
        assert record["attempt_id"] == 0
        assert record["status"] == "completed"
        assert record["resource_complete"] is True
        assert record["completion_sha256"]
        assert record.get("started_utc")
        assert "attempts" not in record

    extracted = _run_extract(root, tmp_path / "analysis")
    assert len(extracted["attempts"]) == 2
    for row in extracted["attempts"]:
        assert row["status"] == "completed"
        assert row["run_attempt_status"] == "completed"
        assert row["run_completion_sha256_match"] == "1"
        assert row["resource_complete"] == "1"
        assert row["overall_attempt_success"] == "1"
        assert float(row["wrapper_wall_s"]) >= 0.0
    pair_row = _row(extracted["pairs"], "pair_key", cases[0]["pair_key"])
    assert pair_row["pair_complete"] == "1"
    assert pair_row["pair_identity_match"] == "true"
    assert pair_row["pair_structure_match"] == "1"
    assert pair_row["pair_analysis_eligible"] == "1"
    assert pair_row["jt_effect_observable"] == "1"


def _run_case_and_resume(
    root: Path,
    manifest: Mapping[str, Any],
    selected: Sequence[Mapping[str, Any]],
    script: Path,
    run_record: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """跑一次真实 run_cases，再以落盘 run.json 复用一次（resume 路径）。"""

    first = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=run_record,
    )
    stored = _read_json(root / "run.json")
    second = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=stored,
    )
    return first, second


@pytest.mark.parametrize(
    ("early_stop", "expected_status"),
    [
        ("timeout_before_run", "timeout"),
        ("error_before_run", "error"),
    ],
)
def test_early_stop_without_payload_is_legal_partial(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    early_stop: str,
    expected_status: str,
) -> None:
    """启动前终态（无 payload/后端/评价）可保留、可 resume skip、不得当成功（R2-01）。

    真实 ``_run_r1d_timing_episode.run_case`` 在绝对截止已过时直接写
    ``run_attempted=false`` 的 timeout completion（无 v12_episode）；准备阶段
    异常同理写 error completion。这里用同构的 fake worker 贯通真实
    episode_process 子进程，验证执行/恢复/提取三入口不再强加完整产物要求。
    """

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"early_stop": early_stop},
        selected=cases[:1],
    )
    first = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=run_record,
    )
    assert first["status"] == "failed"
    record = first["cases"][0]
    assert record["status"] == expected_status
    assert record["attempt_id"] == 0
    assert record["completion_sha256"]
    attempt_dir = root / "cases" / str(cases[0]["case_id"]) / "attempt-0000"
    assert (attempt_dir / "completion.json").is_file()
    assert not (attempt_dir / "v12_episode" / "v12_episode.json").exists()

    # resume：已核验的早停终态直接 skip，不重跑、不新增 attempt。
    stored = _read_json(root / "run.json")
    attempt_mtime = (attempt_dir / "completion.json").stat().st_mtime_ns
    second = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=stored,
    )
    assert second["cases"][-1]["status"] == "skipped_resumed"
    assert len(list((root / "cases" / str(cases[0]["case_id"])).iterdir())) == 1
    assert (attempt_dir / "completion.json").stat().st_mtime_ns == attempt_mtime

    # 提取：行保留、终态保留、overall 不得 1、身份不得 true（科学事实不存在）。
    extracted = _run_extract(root, tmp_path / "analysis")
    assert len(extracted["attempts"]) == 1
    row = extracted["attempts"][0]
    assert row["status"] == expected_status
    assert row["overall_attempt_success"] == "0"
    assert row["identity_verified"] in {"", "unknown"}
    assert row["payload_status"] == ""
    assert row["backend_effective"] == ""


def test_real_worker_expired_deadline_is_legal_partial(
    cases: Sequence[Mapping[str, Any]], tmp_path: Path
) -> None:
    """真实 worker 的启动前 timeout（无 payload）通过统一证据门禁，不得被拒（R2-01）。"""

    from scripts.exp import r1d_timing_evidence as evidence

    case = cases[0]
    case_path = _write_case_file(case, tmp_path / "case.json")
    attempt_dir = tmp_path / "attempt-0000"
    monkeypatch: pytest.MonkeyPatch = pytest.MonkeyPatch()
    try:
        _patch_execution_gates(monkeypatch)
        exit_code = worker.main(
            [
                "--case",
                str(case_path),
                "--output-dir",
                str(attempt_dir),
                "--deadline-monotonic",
                f"{time.monotonic() - 1.0:.6f}",
            ]
        )
    finally:
        monkeypatch.undo()
    assert exit_code == 0
    _write_case_file(case, attempt_dir / "case.json")
    _write_process_terminal(attempt_dir, exit_code=0)
    report = _z1_evidence_report(attempt_dir, case)
    assert report.status == "timeout"
    assert report.overall_success == "0"
    assert report.identity_verified in {"", "unknown"}
    assert evidence.completion_gate_problems(report) == []


def test_real_worker_runner_error_is_legal_partial(
    cases: Sequence[Mapping[str, Any]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """真实 worker 的准备/执行异常（无 payload）可核验且可恢复，不得误判工程缺陷。"""

    from scripts.exp import r1d_timing_evidence as evidence

    case = cases[0]
    attempt_dir = tmp_path / "attempt-0000"
    completion = _run_fake_attempt(
        case, attempt_dir, monkeypatch=monkeypatch, raise_runner=True
    )
    assert completion["status"] == "error"
    assert completion["backend"] is None
    assert completion["evaluation"] is None
    _write_case_file(case, attempt_dir / "case.json")
    _write_process_terminal(attempt_dir, exit_code=1)
    report = _z1_evidence_report(attempt_dir, case)
    assert report.status == "error"
    assert report.overall_success == "0"
    assert evidence.completion_gate_problems(report) == []


def test_completed_missing_backend_is_still_rejected(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completed 回合仍必须带完整产物证据：缺 backend 不得放行（R2-01 不放松）。"""

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"completion_patch": {"backend": None}},
        selected=cases[:1],
    )
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    assert excinfo.value.exit_code == 3
    assert "completion.backend" in str(excinfo.value)
    stored = _read_json(root / "run.json")
    assert stored["status"] == "failed"


def test_run_cases_exit_zero_without_completion_stops_batch(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """exit 0 但没有 completion 属工程异常：落盘失败记录后 exit 3 停批（R2-03）。"""

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"drop_completion": True},
        selected=cases[:2],
    )
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    assert excinfo.value.exit_code == 3
    stored = _read_json(root / "run.json")
    assert stored["status"] == "failed"
    assert len(stored["cases"]) == 1
    assert stored["cases"][0]["status"] == "failed"
    assert "未写 completion" in stored["cases"][0]["failure_reason"]
    assert (_attempt_dir_of(root, str(cases[0]["case_id"])) / "attempt_error.json").is_file()
    assert not (root / "cases" / str(cases[1]["case_id"]) / "attempt-0000").exists()


def test_run_cases_evaluation_conflict_stops_batch(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completion 与 payload 评价冲突属于工程异常：exit 3 且不启动后续 case（R3-03）。"""

    conflicting = {"evaluation": {"safe_complete_success": False}}
    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"completion_patch": conflicting},
        selected=cases[:2],
    )
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    assert excinfo.value.exit_code == 3
    # Z1：统一证据判定的冲突代码直接进入错误消息（不再依赖旧文案）。
    assert "completion.evaluation" in str(excinfo.value)
    stored = _read_json(root / "run.json")
    assert stored["status"] == "failed"
    assert len(stored["cases"]) == 1
    assert not (root / "cases" / str(cases[1]["case_id"]) / "attempt-0000").exists()


def test_run_cases_backend_conflict_stops_batch(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completion 与 payload 后端事实冲突同样停批（R3-03）。"""

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"completion_patch": {"backend": {"effective": "python"}}},
        selected=cases[:2],
    )
    with pytest.raises(coordinator.ComparisonError):
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    stored = _read_json(root / "run.json")
    assert stored["status"] == "failed"
    assert len(stored["cases"]) == 1


def test_run_cases_missing_payload_status_stops_batch(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completed completion 缺少 payload 成功状态时不接受（R3-01/R3-03）。"""

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"payload_patch": {"status": None}},
        selected=cases[:2],
    )
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    assert excinfo.value.exit_code == 3
    stored = _read_json(root / "run.json")
    assert stored["status"] == "failed"
    assert len(stored["cases"]) == 1


def test_run_cases_scientific_failure_is_retained(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """科学失败（safe=false）各来源一致时保留为合法 partial（R3-03）。"""

    evaluation = {
        "safe_complete_success": False,
        "contact_success": False,
        "settle": {"ok": False},
        "status": "failed",
        "failure_reason": "synthetic_science_failure",
    }
    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"payload_patch": {"timing_report": {"evaluation": evaluation}}},
        selected=cases[:1],
    )
    result = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=run_record,
    )
    assert result["status"] == "completed"
    record = result["cases"][0]
    assert record["status"] == "completed"
    extracted = _run_extract(root, tmp_path / "analysis")
    row = _row(extracted["attempts"], "case_id", str(cases[0]["case_id"]))
    assert row["eval_safe_complete_success"] == "0"
    assert row["overall_attempt_success"] == "0"


def test_resume_keeps_original_clocks_and_skips_spawn(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """恢复复用历史终态：原时钟保留、不重新启动 worker（R3-03 恢复要求）。"""

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path, manifest, cases, pairs, monkeypatch, cases[0], selected=cases[:2]
    )
    first = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=run_record,
    )
    original = {record["case_id"]: dict(record) for record in first["cases"]}
    attempt_dirs = sorted(
        path for case in selected
        for path in (root / "cases" / str(case["case_id"])).glob("attempt-*")
    )
    mtimes = {str(path): path.stat().st_mtime_ns for path in attempt_dirs}

    stored = _read_json(root / "run.json")
    second = coordinator.run_cases(
        manifest,
        selected,
        output_dir=root,
        worker_script=script,
        run_record=stored,
    )
    assert second["status"] == "completed"
    skipped = [record for record in second["cases"] if record["status"] == "skipped_resumed"]
    assert len(skipped) == 2
    for record in skipped:
        assert record.get("started_utc") is None
        assert record["previous_status"] == "completed"
    for case_id, record in original.items():
        stored_record = next(
            item for item in second["cases"] if item["case_id"] == case_id
        )
        assert stored_record == record
    # 没有新的 attempt 目录，历史 attempt 文件未被重写。
    assert sorted(
        path for case in selected
        for path in (root / "cases" / str(case["case_id"])).glob("attempt-*")
    ) == attempt_dirs
    assert {str(path): path.stat().st_mtime_ns for path in attempt_dirs} == mtimes

    extracted = _run_extract(root, tmp_path / "analysis")
    assert len(extracted["attempts"]) == 2
    assert all(row["status"] == "completed" for row in extracted["attempts"])
    assert all(float(row["wrapper_wall_s"]) >= 0.0 for row in extracted["attempts"])


def test_run_cases_retry_appends_attempt_without_overwriting_primary(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """重试追加新 attempt，不替换首次失败；主分析仍固定 attempt-0000（R2-03）。"""

    root, run_record, script, _ = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"drop_completion": True, "exit_code": 1},
        selected=cases[:1],
    )
    first = coordinator.run_cases(
        manifest,
        [cases[0]],
        output_dir=root,
        worker_script=script,
        run_record=run_record,
    )
    assert first["status"] == "failed"
    attempt0 = root / "cases" / str(cases[0]["case_id"]) / "attempt-0000"
    assert attempt0.is_dir()

    success_script = _install_fake_worker(
        tmp_path, _fake_worker_template(cases[0])
    )
    retry_case = dict(cases[0])
    retry_case["_retry_note"] = {
        "reason": "fake retry",
        "retry_of": 0,
        "utc": "2026-12-05T00:00:00+00:00",
    }
    stored = _read_json(root / "run.json")
    second = coordinator.run_cases(
        manifest,
        [retry_case],
        output_dir=root,
        worker_script=success_script,
        run_record=stored,
    )
    assert second["status"] == "completed"
    case_records = [item for item in second["cases"] if item["case_id"] == cases[0]["case_id"]]
    assert [item["attempt_id"] for item in case_records] == [0, 1]
    assert case_records[0]["status"] == "failed"
    assert case_records[1]["status"] == "completed"
    assert attempt0.is_dir()
    assert (attempt0.parent / "attempt-0001").is_dir()

    extracted = _run_extract(root, tmp_path / "analysis")
    rows = [
        row for row in extracted["attempts"]
        if row["case_id"] == str(cases[0]["case_id"])
    ]
    assert len(rows) == 2
    primary = [row for row in rows if row["is_primary"] == "1"]
    assert len(primary) == 1 and primary[0]["attempt_id"] == "0"
    assert primary[0]["status"] != "completed"
    cases_row = _row(extracted["cases"], "case_id", str(cases[0]["case_id"]))
    assert cases_row["primary_status"] != "completed"
    assert cases_row["case_complete"] == "0"


# --------------------------------------------------------------------------- #
# R3-01：真实进程 schema 与成功门禁（每个负例先证明同一基准正例成功）
# --------------------------------------------------------------------------- #
def _baseline_map(
    root: Path, tmp_path: Path, case_id: str
) -> dict[str, str]:
    """先对未改动的同一数据集做提取，确认正例成功，再返回共享行。"""

    baseline = _run_extract(root, tmp_path / "baseline")
    row = _row(baseline["attempts"], "case_id", case_id)
    assert row["status"] == "completed"
    assert row["overall_attempt_success"] == "1"
    assert row["artifact_digest_match"] == "1"
    assert row["process_cleanup_error"] == ""
    return row


def test_r3_positive_baseline_completed_attempt_succeeds(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3-01 正例：真实 finished process（无 cleanup_error）可判成功。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    row = _baseline_map(root, tmp_path, case_id)
    assert row["process_schema"] == "r1d_tuning_process_v1"
    assert row["process_state"] == "finished"
    assert row["process_exit_code"] == "0"


def test_r3_missing_payload_status_marks_unknown(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺 payload.status：保持 unknown，不能判成功（旧 bug 为 overall=1）。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_payload(root, case_id, lambda payload: payload.pop("status", None))
    row = _row(_run_extract(root, tmp_path / "mutated")["attempts"], "case_id", case_id)
    assert row["payload_status"] == ""
    assert row["overall_attempt_success"] == ""


def test_r3_missing_required_artifact_role_marks_unknown(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completion 缺必需 trajectory 角色：不得被 all(剩余条目) 判为一致。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_completion(
        root,
        case_id,
        lambda completion: completion.__setitem__(
            "artifacts",
            [entry for entry in completion["artifacts"] if entry["role"] != "trajectory"],
        ),
    )
    result = _run_extract(root, tmp_path / "mutated")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["artifact_digest_match"] == ""
    assert row["overall_attempt_success"] == ""
    pair_row = _row(result["pairs"], "pair_key", str(cases[0]["pair_key"]))
    assert pair_row["pair_analysis_eligible"] == "0"


def test_r3_process_exit_code_type_error_is_invalid(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """process.exit_code 为布尔（类型错误）必须独立阻止成功。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_process(root, case_id, lambda process: process.update(exit_code=False))
    row = _row(_run_extract(root, tmp_path / "mutated")["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""


def test_r3_process_missing_schema_marks_unknown(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """process.schema 缺失：未知而不是成功。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_process(root, case_id, lambda process: process.pop("schema", None))
    row = _row(_run_extract(root, tmp_path / "mutated")["attempts"], "case_id", case_id)
    assert row["process_schema"] == ""
    assert row["overall_attempt_success"] == ""


def test_r3_process_missing_finished_utc_marks_unknown(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """process.finished_utc 缺失：未知而不是成功。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_process(root, case_id, lambda process: process.pop("finished_utc", None))
    row = _row(_run_extract(root, tmp_path / "mutated")["attempts"], "case_id", case_id)
    assert row["overall_attempt_success"] == ""


def test_r3_process_timed_out_contradicts_completed_status(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completed 终态与 process.timed_out=true 明确冲突：invalid。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_process(root, case_id, lambda process: process.update(timed_out=True))
    result = _run_extract(root, tmp_path / "mutated")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""
    pair_row = _row(result["pairs"], "pair_key", str(cases[0]["pair_key"]))
    assert pair_row["pair_analysis_eligible"] == "0"
    assert pair_row["jt_effect_observable"] == "0"


# --------------------------------------------------------------------------- #
# R3-02：effect 资格必须核资源/采样/观测/错误完整性
# --------------------------------------------------------------------------- #
def test_r3_effect_requires_resource_complete(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run.resource_complete=false 时不得判 effect=1（旧 bug）。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    run = _read_json(root / "run.json")
    for record in run["cases"]:
        if record["case_id"] == case_id:
            record["resource_complete"] = False
    _write_json(root / "run.json", run)
    result = _run_extract(root, tmp_path / "mutated")
    row = _row(result["attempts"], "case_id", case_id)
    # R1-03：run.resource_complete=false 与父进程（exit0/未超时/预算内）矛盾，
    # 整行证据不可采信；不得据此判成功或 effect 可观察。
    assert row["status"] == "invalid"
    assert row["resource_complete"] == "0"
    assert row["overall_attempt_success"] == ""
    assert "run.resource_complete" in row["completion_payload_conflict"]
    pair_row = _row(result["pairs"], "pair_key", str(cases[0]["pair_key"]))
    assert pair_row["pair_analysis_eligible"] == "0"
    assert pair_row["jt_effect_observable"] == "0"


def test_r3_effect_requires_sampling_complete(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """采样不完整时不得判 effect=1。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    case_by_id = {str(case["case_id"]): case for case in cases}
    reports = {
        case_id: _timing_report(case_by_id[case_id], sampling=False),
        str(cases[1]["case_id"]): _timing_report(cases[1], sampling=False),
    }
    root = _make_dataset(
        tmp_path, manifest, cases, pairs, monkeypatch, reports=reports
    )
    row = _row(_run_extract(root, tmp_path / "analysis")["attempts"], "case_id", case_id)
    assert row["sampling_complete"] == "0"
    assert row["overall_attempt_success"] == "0"
    result = _run_extract(root, tmp_path / "pair_analysis")
    pair_row = _row(result["pairs"], "pair_key", str(cases[0]["pair_key"]))
    assert pair_row["pair_analysis_eligible"] == "0"
    assert pair_row["jt_effect_observable"] == "0"


def test_r3_scientific_failure_remains_observable(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """科学失败（safe/contact/settle 均 false）仍是合法 0 且 effect 可观察。"""

    _patch_clean_closures(monkeypatch)
    jt_id = str(cases[0]["case_id"])
    stop_id = str(cases[1]["case_id"])
    case_by_id = {str(case["case_id"]): case for case in cases}
    reports = {
        case_id: _timing_report(
            case_by_id[case_id],
            safe=False,
            contact_success=False,
            settle_ok=False,
            contact_outcome="miss",
        )
        for case_id in (jt_id, stop_id)
    }
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch, reports=reports)
    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", jt_id)
    assert row["eval_safe_complete_success"] == "0"
    assert row["overall_attempt_success"] == "0"
    pair_row = _row(result["pairs"], "pair_key", str(cases[0]["pair_key"]))
    assert pair_row["pair_analysis_eligible"] == "1"
    assert pair_row["jt_effect_observable"] == "1"


# --------------------------------------------------------------------------- #
# R3-04：物理/资产/场景/初态事实必须与条件、快照、资产摘要绑定
# --------------------------------------------------------------------------- #
def test_r3_ball_initial_must_match_condition(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """两侧初态同步改成任意值但违反 serve 生成口径：identity 必须 false。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)

    def _mutate(payload: dict[str, Any]) -> None:
        snapshot = payload["scene_snapshot"]
        snapshot["ball_initial"] = {
            "position": [99.0, 99.0, 99.0],
            "velocity": [99.0, 99.0, 99.0],
        }
        payload["ball_initial"] = dict(snapshot["ball_initial"])

    _rewrite_payload(root, case_id, _mutate)
    result = _run_extract(root, tmp_path / "mutated")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["identity_verified"] == "false"
    assert row["overall_attempt_success"] == ""
    pair_row = _row(result["pairs"], "pair_key", str(cases[0]["pair_key"]))
    assert pair_row["pair_identity_match"] == "false"
    assert pair_row["pair_structure_match"] == "0"
    assert pair_row["pair_analysis_eligible"] == "0"


def test_r3_assets_digest_must_recompute_from_files(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """资产文件字节摘要改变但 assets.digest 未同步：invalid。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)

    def _mutate(payload: dict[str, Any]) -> None:
        payload["assets"]["files"][0]["sha256"] = "6" * 64

    _rewrite_payload(root, case_id, _mutate)
    row = _row(_run_extract(root, tmp_path / "mutated")["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""


def test_r3_physics_hash_must_bind_effective_physics(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """physics_identity.hash 与 input_sha256.effective_physics 不一致：invalid。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_payload(
        root,
        case_id,
        lambda payload: payload["input_sha256"].__setitem__(
            "effective_physics", "7" * 64
        ),
    )
    row = _row(_run_extract(root, tmp_path / "mutated")["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""


def test_r3_scene_snapshot_digest_must_recompute(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """场景快照被改但 input_sha256.scene_snapshot 未同步：invalid。"""

    _patch_clean_closures(monkeypatch)
    case_id = str(cases[0]["case_id"])
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    _baseline_map(root, tmp_path, case_id)
    _rewrite_payload(
        root,
        case_id,
        lambda payload: payload["scene_snapshot"].__setitem__(
            "target_center", [0.0, 0.0, 0.0]
        ),
    )
    row = _row(_run_extract(root, tmp_path / "mutated")["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] == ""


# --------------------------------------------------------------------------- #
# Z1：统一证据判定（R3-03 两反例三入口 + legacy/partial 不回退）
# --------------------------------------------------------------------------- #
def _z1_expectation(case: Mapping[str, Any]) -> Any:
    """由 case 文档构造统一证据期望（与协调器 ``_case_expectation`` 同源字段）。"""

    from scripts.exp import r1d_timing_evidence as evidence

    condition = dict(case["scientific_condition"])
    return evidence.CaseExpectation(
        kind="v2",
        condition=condition,
        identity_sha256=str(case["identity_sha256"]),
        case_key=str(case["case_key"]),
        scenario_sha256=str(case["scenario_sha256"]),
        timing=dict(condition.get("timing") or {}),
        validation_state="ok",
    )


def _z1_evidence_report(
    attempt_dir: Path, case: Mapping[str, Any]
) -> Any:
    """直接调用统一证据入口评估一个 attempt（不经过协调器/提取器包装）。"""

    from scripts.exp import r1d_timing_evidence as evidence

    return evidence.evaluate_attempt_evidence(
        attempt_dir,
        attempt_id=0,
        case_id=str(case["case_id"]),
        expectation=_z1_expectation(case),
    )


def _z1_count_issue_codes(report: Any) -> set[str]:
    """返回证据报告中全部问题代码集合（missing/invalid/conflict 统一）。"""

    return {issue.code for issue in report.issues}


def test_z1_bad_timing_report_schema_three_entries_consistent(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3-03 反例 1：改写 payload.timing_report.schema 后，执行/resume/提取一致拒绝。

    先证同一夹具未扰动时可执行成功且提取 overall=1，再做单字段扰动，避免
    “正常 unknown 掩盖负例”。
    """

    baseline_root, baseline_record, baseline_script, baseline_selected = (
        _prepare_fake_worker_run(
            tmp_path / "baseline",
            manifest,
            cases,
            pairs,
            monkeypatch,
            cases[0],
            selected=cases[:2],
        )
    )
    baseline_result = coordinator.run_cases(
        manifest,
        baseline_selected,
        output_dir=baseline_root,
        worker_script=baseline_script,
        run_record=baseline_record,
    )
    assert baseline_result["status"] == "completed"
    baseline_extract = _run_extract(baseline_root, tmp_path / "baseline_analysis")
    baseline_row = _row(
        baseline_extract["attempts"], "case_id", str(cases[0]["case_id"])
    )
    assert baseline_row["overall_attempt_success"] == "1"

    tampered = {"timing_report": {"schema": "unrecognized_wrong_schema"}}
    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path / "tampered",
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"payload_patch": tampered},
        selected=cases[:2],
    )
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    message = str(excinfo.value)
    assert excinfo.value.exit_code == 3
    assert "payload.timing_report.schema" in message
    assert not (root / "cases" / str(cases[1]["case_id"])).exists()

    attempt_dir = _attempt_dir_of(root, str(cases[0]["case_id"]))
    report = _z1_evidence_report(attempt_dir, cases[0])
    assert "payload.timing_report.schema" in _z1_count_issue_codes(report)
    assert report.overall_success == "0"

    before = _snapshot_tree(root)
    with pytest.raises(coordinator.ComparisonError) as resume_excinfo:
        _preflight(root, manifest, cases, pairs)
    assert resume_excinfo.value.exit_code == 2
    assert "payload.timing_report.schema" in str(resume_excinfo.value)
    assert _snapshot_tree(root) == before

    extracted = _run_extract(root, tmp_path / "tampered_analysis")
    row = _row(extracted["attempts"], "case_id", str(cases[0]["case_id"]))
    assert row["status"] == "invalid"
    assert "payload.timing_report.schema" in row["reason"]
    assert row["overall_attempt_success"] == ""


def test_z1_evaluation_settle_conflict_three_entries_consistent(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R3-03 反例 2：completion.evaluation.settle.ok 与 payload 相反时三入口一致拒绝。

    真实 producer 整份拷贝 evaluation（含 settle），因此只有 completion 侧被扰动
    就是工程冲突；不能只在白名单四个字段上比较。
    """

    baseline_report = _timing_report(cases[0])
    settle_ok = bool(baseline_report["evaluation"]["settle"]["ok"])
    conflicting = {"evaluation": {"settle": {"ok": not settle_ok}}}

    baseline_root, baseline_record, baseline_script, baseline_selected = (
        _prepare_fake_worker_run(
            tmp_path / "baseline",
            manifest,
            cases,
            pairs,
            monkeypatch,
            cases[0],
            selected=cases[:2],
        )
    )
    baseline_result = coordinator.run_cases(
        manifest,
        baseline_selected,
        output_dir=baseline_root,
        worker_script=baseline_script,
        run_record=baseline_record,
    )
    assert baseline_result["status"] == "completed"
    baseline_extract = _run_extract(baseline_root, tmp_path / "baseline_analysis")
    assert (
        _row(baseline_extract["attempts"], "case_id", str(cases[0]["case_id"]))[
            "overall_attempt_success"
        ]
        == "1"
    )

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path / "tampered",
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"completion_patch": conflicting},
        selected=cases[:2],
    )
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    message = str(excinfo.value)
    assert excinfo.value.exit_code == 3
    assert "completion.evaluation" in message
    assert not (root / "cases" / str(cases[1]["case_id"])).exists()

    attempt_dir = _attempt_dir_of(root, str(cases[0]["case_id"]))
    report = _z1_evidence_report(attempt_dir, cases[0])
    assert "completion.evaluation" in _z1_count_issue_codes(report)
    assert report.overall_success == "0"

    before = _snapshot_tree(root)
    with pytest.raises(coordinator.ComparisonError) as resume_excinfo:
        _preflight(root, manifest, cases, pairs)
    assert resume_excinfo.value.exit_code == 2
    assert "completion.evaluation" in str(resume_excinfo.value)
    assert _snapshot_tree(root) == before

    extracted = _run_extract(root, tmp_path / "tampered_analysis")
    row = _row(extracted["attempts"], "case_id", str(cases[0]["case_id"]))
    assert row["status"] == "invalid"
    assert "completion.evaluation" in row["reason"]
    assert row["overall_attempt_success"] == ""


def test_z1_legacy_case_identity_is_unprovable(
    tmp_path: Path,
) -> None:
    """legacy v1 case 只允许 legacy_unprovable，不伪造身份/整体成功（Z1 不回退）。"""

    from scripts.exp import r1d_timing_contract as contract
    from scripts.exp import r1d_timing_evidence as evidence

    condition = {
        "mode": "torque",
        "delay_profile": "burst",
        "policy": "jt",
        "seed": 42,
        "timing": {
            "prepare_wait_s": 0.2,
            "first_response_delay_s": 0.2,
            "replan_delay_cycle_s": [0.05, 0.05, 0.4],
            "exhaustion_policy": "jt",
        },
        "inputs": {},
        "protocol": {"key": "evaluation_protocol", "sha256": "a" * 64},
    }
    condition["case_id"] = "torque-burst-jt"
    identity = contract.sha256_text(contract.canonical_json(condition))
    case_document = {
        "schema": contract.LEGACY_CASE_SCHEMA,
        "case_id": "torque-burst-jt",
        "identity_sha256": identity,
        "scientific_condition": condition,
    }
    attempt_dir = tmp_path / "legacy" / "attempt-0000"
    attempt_dir.mkdir(parents=True)
    _write_json(attempt_dir / "case.json", case_document)
    report = evidence.evaluate_attempt_evidence(
        attempt_dir,
        attempt_id=0,
        case_id="torque-burst-jt",
        expectation=evidence.CaseExpectation(kind="legacy"),
    )
    assert report.identity_verified == "legacy_unprovable"
    assert report.overall_success == ""
    assert "legacy_unprovable" in report.identity_evidence
    assert not any(
        issue.code == "case.json" for issue in report.issues
    )


def test_z1r1_legal_timeout_partial_is_retained_but_not_effect_observable(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """合法 partial（软超时）保留行与分母、可被恢复，但完整观察前提不成立（R1-03）。

    正例按真实 producer 形状构造：worker 在资源预算内无异常退出（exit 0），
    父进程记录了 timed_out=true，因此 run.resource_complete=false 与父进程事实
    一致（不再手工把 resource_complete 改成 true）。
    """

    _patch_clean_closures(monkeypatch)
    selected = list(cases[:2])
    root = _make_dataset(
        tmp_path,
        manifest,
        selected,
        pairs[:1],
        monkeypatch,
        statuses={case["case_id"]: "timeout" for case in selected},
    )
    extracted = _run_extract(root, tmp_path / "analysis")
    rows = [
        row
        for row in extracted["attempts"]
        if row["case_id"] in {case["case_id"] for case in selected}
    ]
    assert len(rows) == 2
    for row in rows:
        assert row["status"] == "timeout"
        assert row["resource_complete"] == "0"
        assert row["overall_attempt_success"] in {"", "0"}
        assert row["overall_attempt_success"] != "1"
    pair_row = _row(extracted["pairs"], "pair_key", cases[0]["pair_key"])
    assert pair_row["pair_complete"] == "1"
    assert pair_row["pair_analysis_eligible"] == "0"
    assert pair_row["jt_effect_observable"] == "0"
    # 恢复：同一证据在协调器侧被分类为 timeout 终态，而不是工程缺失/矛盾。
    scanned = coordinator._scan_attempt(
        _attempt_dir_of(root, selected[0]["case_id"]), selected[0]
    )
    assert scanned["status"] == "timeout"


def test_z1r1_resource_claim_contradicting_parent_facts_is_invalid(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run.resource_complete=true 与父进程超时矛盾时整行 invalid（R1-03 反例）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    run = _read_json(root / "run.json")
    for record in run["cases"]:
        if record["case_id"] != case_id:
            continue
        record["resource_complete"] = True
        record["worker_timed_out"] = True
    _write_json(root / "run.json", run)
    extracted = _run_extract(root, tmp_path / "analysis")
    row = _row(extracted["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert "run.resource_complete" in row["completion_payload_conflict"]
    assert row["overall_attempt_success"] == ""
    pair_row = _row(extracted["pairs"], "pair_key", str(cases[0]["pair_key"]))
    assert pair_row["jt_effect_observable"] == "0"


def test_z1_missing_timing_schema_is_unknown_not_invalid(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺 timing_report.schema 记 unknown（非 invalid、非成功），且与提取器一致。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])

    def mutate(payload: dict[str, Any]) -> None:
        payload["timing_report"].pop("schema", None)

    _rewrite_payload(root, case_id, mutate)
    report = _z1_evidence_report(_attempt_dir_of(root, case_id), cases[0])
    schema_issues = [
        issue for issue in report.issues if issue.code == "payload.timing_report.schema"
    ]
    assert schema_issues
    assert all(issue.kind == "missing" for issue in schema_issues)
    assert report.status == "completed"
    assert report.overall_success == "", "缺失证据必须记 unknown 而不是成功"

    result = _run_extract(root, tmp_path / "analysis")
    row = _row(result["attempts"], "case_id", case_id)
    assert row["status"] == "completed"
    assert row["overall_attempt_success"] == ""
    assert "payload.timing_report.schema" in row["missing_fields"]
    assert ":" not in row["reason"], "缺失不得被写成 invalid 原因（字段: 详情）"


# --------------------------------------------------------------------------- #
# Z1-R1-fix：完整终态证据门禁 / 坏形状归一 / 三入口一致
# --------------------------------------------------------------------------- #
def _write_raw_text(path: Path, content: str) -> None:
    """按原始文本写文件（构造坏 JSON/坏形状证据）。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def test_z1r1_missing_timing_schema_stops_batch_then_resume_rejects_zero_write(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺 timing_report.schema：执行 exit3 停批、恢复 exit2 零写入、提取 unknown（R1-01）。"""

    root, run_record, script, selected = _prepare_fake_worker_run(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        cases[0],
        overrides={"payload_patch": {"timing_report": {"schema": None}}},
        selected=cases[:2],
    )
    with pytest.raises(coordinator.ComparisonError) as excinfo:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=run_record,
        )
    assert excinfo.value.exit_code == 3
    assert "payload.timing_report.schema" in str(excinfo.value)
    stored = _read_json(root / "run.json")
    assert stored["status"] == "failed"
    assert len(stored["cases"]) == 1
    assert not (root / "cases" / str(cases[1]["case_id"]) / "attempt-0000").exists()

    extracted = _run_extract(root, tmp_path / "analysis")
    row = _row(extracted["attempts"], "case_id", str(cases[0]["case_id"]))
    assert row["status"] == "completed"
    assert row["overall_attempt_success"] == ""
    assert "payload.timing_report.schema" in row["missing_fields"]
    assert "missing:payload.timing_report.schema" in row["reason"]

    before = _snapshot_tree(root)
    with pytest.raises(coordinator.ComparisonError) as resume_info:
        coordinator.run_cases(
            manifest,
            selected,
            output_dir=root,
            worker_script=script,
            run_record=stored,
        )
    assert resume_info.value.exit_code == 2
    assert _snapshot_tree(root) == before


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("attempt_id", None, "completion.attempt_id"),
        ("case_id", None, "completion.case_id"),
        ("evaluation", None, "completion.evaluation"),
        ("backend", None, "completion.backend"),
        ("input_sha256", None, "completion.input_sha256"),
    ],
)
def test_z1r1_completion_gate_requires_identity_backend_and_inputs(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
    code: str,
) -> None:
    """完成身份/后端/输入任一缺失都阻止完整终态验证；提取行记为 unknown（R1-01）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    attempt = _attempt_dir_of(root, case_id)

    def mutate(completion: dict[str, Any]) -> None:
        completion[field] = value

    _rewrite_completion(root, case_id, mutate)
    report = _z1_evidence_report(attempt, cases[0])
    problems = evidence.completion_gate_problems(report)
    assert any(code in problem for problem in problems), problems
    with pytest.raises(coordinator.ComparisonError):
        coordinator._validate_attempt_evidence(attempt, cases[0])
    extracted = _run_extract(root, tmp_path / "analysis")
    row = _row(extracted["attempts"], "case_id", case_id)
    assert row["overall_attempt_success"] != "1"
    assert row["status"] in {"completed", "invalid"}


def test_z1r1_scientific_safe_false_is_not_engineering_missing(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """科学 safe_complete_success=false 是合法失败结果，不是工程缺失（R1-01）。"""

    _patch_clean_closures(monkeypatch)
    case = cases[0]
    report_value = _timing_report(case, safe=False)
    root = _make_dataset(
        tmp_path,
        manifest,
        cases,
        pairs,
        monkeypatch,
        reports={str(case["case_id"]): report_value},
    )
    attempt = _attempt_dir_of(root, str(case["case_id"]))
    report = _z1_evidence_report(attempt, case)
    assert report.status == "completed"
    assert evidence.completion_gate_problems(report) == []
    assert report.overall_success == "0"
    coordinator._validate_attempt_evidence(attempt, case)  # 不抛：科学失败不触发停批
    extracted = _run_extract(root, tmp_path / "analysis")
    row = _row(extracted["attempts"], "case_id", str(case["case_id"]))
    assert row["status"] == "completed"
    assert row["overall_attempt_success"] == "0"
    # 科学失败被记录为“明确失败字段”，而不是 invalid/工程缺失。
    assert "invalid" not in row["reason"]
    assert "evaluation.safe_complete_success" in row["reason"]


@pytest.mark.parametrize(
    ("relative", "content"),
    [
        ("process.json", "[]"),
        ("completion.json", "[]"),
        ("case.json", "[]"),
        ("v12_episode/v12_episode.json", "[]"),
        ("process.json", "{not json"),
        ("completion.json", "null"),
    ],
)
def test_z1r1_bad_shape_documents_never_crash_and_stay_invalid(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    relative: str,
    content: str,
) -> None:
    """数组/null/坏 JSON 在读取边界归一：提取不崩溃、行 invalid、分母保留（R1-02）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    attempt = _attempt_dir_of(root, case_id)
    _write_raw_text(attempt / relative, content)
    extracted = _run_extract(root, tmp_path / "analysis")
    assert len(extracted["attempts"]) == 8
    assert len(extracted["cases"]) == 8
    assert len(extracted["pairs"]) == 4
    row = _row(extracted["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] != "1"
    with pytest.raises(coordinator.ComparisonError):
        coordinator._scan_attempt(attempt, cases[0])


def test_z1r1_bad_shape_completion_is_not_treated_as_missing_completion(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """completion.json=[] 是“存在但形状错”，不得静默当成 missing_completion（R1-02）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    attempt = _attempt_dir_of(root, case_id)
    _write_raw_text(attempt / "completion.json", "[]")
    extracted = _run_extract(root, tmp_path / "analysis")
    row = _row(extracted["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert "missing_completion" not in row["status"]


def test_z1r1_unreadable_artifact_is_invalid_without_losing_rows(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """工件读字节 OSError（这里是目录）应记为 invalid，不整表中断（R1-02）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    attempt = _attempt_dir_of(root, case_id)
    trajectory = attempt / "v12_episode" / "v12_episode.npz"
    assert trajectory.is_file()
    trajectory.unlink()
    trajectory.mkdir()
    extracted = _run_extract(root, tmp_path / "analysis")
    assert len(extracted["attempts"]) == 8
    row = _row(extracted["attempts"], "case_id", case_id)
    assert row["status"] == "invalid"
    assert row["overall_attempt_success"] != "1"


def test_r1_02_same_attempt_row_and_case_aggregation_are_stable(
    tmp_path: Path,
    manifest: Mapping[str, Any],
    cases: Sequence[Mapping[str, Any]],
    pairs: Sequence[Mapping[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """同一 ``_Attempt`` 对象重复取行/聚合不得改变报告、缺失字段内容与顺序（R1-02）。"""

    _patch_clean_closures(monkeypatch)
    root = _make_dataset(tmp_path, manifest, cases, pairs, monkeypatch)
    case_id = str(cases[0]["case_id"])
    attempt_dir = root / "cases" / case_id / "attempt-0000"
    # 让证据报告与提取侧都产生缺失：删 payload 的 evaluation 与 contact_outcome，
    # 与 test_unknown_fields_stay_unknown 的构造一致。
    payload_path = attempt_dir / "v12_episode" / "v12_episode.json"
    payload = _read_json(payload_path)
    payload["timing_report"].pop("evaluation", None)
    payload["timing_report"].pop("contact_outcome", None)
    _write_json(payload_path, payload)
    new_payload_sha = _sha256_file(payload_path)
    completion_path = attempt_dir / "completion.json"
    completion = _read_json(completion_path)
    completion["evaluation"] = None
    for artifact in completion["artifacts"]:
        if artifact["role"] == "payload":
            artifact["sha256"] = new_payload_sha
            artifact["size_bytes"] = payload_path.stat().st_size
    _write_json(completion_path, completion)
    _write_process_terminal(attempt_dir)
    statuses = {str(case["case_id"]): "completed" for case in cases}
    _build_run_record_for_dataset(root, manifest, cases, statuses)

    expansion = extractor._load_expansion(root)
    spec = next(item for item in expansion.cases if item.case_id == case_id)
    anomalies: list[str] = []
    entries = extractor._discover_attempts(root / "cases" / case_id, anomalies)
    assert [attempt_id for attempt_id, _ in entries] == [0]
    attempt = extractor._Attempt(
        root,
        case_spec=spec,
        attempt_id=0,
        attempt_dir=entries[0][1],
        closure_cache={},
    )

    report_before = copy.deepcopy(attempt.report)
    row_first = dict(attempt.row())
    case_row_first = extractor._build_case_row(spec, [attempt])
    # 交错调用统计与取行，再深比较报告与产物的稳定性。
    case_row_second = extractor._build_case_row(spec, [attempt])
    row_second = dict(attempt.row())
    case_row_third = extractor._build_case_row(spec, [attempt])

    assert copy.deepcopy(attempt.report) == report_before
    assert row_first == row_second
    assert case_row_first == case_row_second == case_row_third
    assert row_first["missing_fields"].split(",") == row_second["missing_fields"].split(",")
    report_missing = set(report_before.missing_fields)
    row_missing = [item for item in row_first["missing_fields"].split(",") if item]
    assert report_missing, "该构造应产生证据报告侧缺失字段"
    assert any(item not in report_missing for item in row_missing), "该构造应产生提取侧本地缺失字段"
