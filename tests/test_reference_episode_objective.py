"""R1-E12：真实有界第二目标 episode 端到端证据。

本文件用生产 ``run_v12_episode`` 入口跑一个**有界短回合**，把
``tennis_joint_reference`` 作为第二目标（非默认击球目标）接入真实
prepare → MPC → solver → execute → 结果层证据 → v2 产物 → 读回链路：

* 目标工厂在回合准备阶段读取参考文件一次并冻结进 ``input_snapshots``；
* 规划真实运行（``far_plan_policy=optimize``），接受计划带
  ``ObjectiveReport``（真实成本分项、参考项权重/梯度方法、后端事实）；
* 执行器真实执行至少一步（``ExecutionCallEvidence`` 有 completed 记录）；
* 产物写出后从磁盘读回 ``inputs/joint_reference.bin`` 与文件字节/哈希一致；
* 允许本有界回合未命中（结果只记录接触/安全事实），但不得出现硬安全
  停止/禁止机身接触；不承诺命中率或调参。

运行时间约数秒（短地平线 + C++ 后端），属离线仿真口径。
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_SCRIPTS = ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import rm65_mpc_v12 as v12

from src.ilqt.objectives.types import ObjectiveSpec
from src.sim.artifacts import load_episode_artifacts
from src.sim.artifacts.snapshot import write_episode_artifacts
from src.sim.v12_episode import run_v12_episode

#: RM65 关节顺序（模型冻结顺序，仅用于生成参考文件）。
_JOINT_NAMES = ("r_joint1", "r_joint2", "r_joint3",
                "r_joint4", "r_joint5", "r_joint6")

#: 与 ``tests/test_episode_artifacts.py`` 一致的最短闭环参数；额外显式打开
#: ``far_plan_policy=optimize``，确保远段也走真实求解器（评估 E12 第二目标）。
_SHORT_ARGV = [
    "--serve-box",
    "--ball-speed", "7",
    "--seed", "42",
    "--no-plot",
    "--horizon", "60",
    "--iter", "2",
    "--near-iters", "2",
    "--first-plan-iters", "2",
    "--near-threshold", "30",
    "--replan-interval", "20",
    "--task-overrides", "mpc.far_plan_policy=optimize",
]


def _resolve_config() -> object:
    """用真实 CLI 解析器 + 解析层构造被测 RM65 短回合配置。"""
    parser = v12._build_parser()
    args = parser.parse_args(_SHORT_ARGV)
    # 生产 CLI 在解析层之前把 ``--task-overrides`` 列表转成点路径 dict；
    # 这里复用同一转换函数，避免绕过真实入口语义。
    args.task_overrides = v12._parse_task_overrides(args.task_overrides)
    explicit = v12._explicit_cli_actions(parser, _SHORT_ARGV)
    return v12.resolve_v12_config(args, explicit)


def _write_reference(path: Path, config: object) -> dict[str, object]:
    """写冻结参考文件（JSON 作 YAML）：绝对步 N+1 行、不插值不补帧。"""
    # 行数覆盖最远击球时间：有界短回合中 k_hit 仍由来球物理决定（约 200+ 步）。
    rows = 1200
    q_ref = [[0.0] * len(_JOINT_NAMES) for _ in range(rows)]
    payload = {
        "schema_version": 1,
        "dt": float(config.dt),
        "joint_names": list(_JOINT_NAMES),
        "q_ref": q_ref,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _reference_spec(path: Path) -> ObjectiveSpec:
    """构造 tennis_joint_reference 目标壳（参数只含参考文件与权重）。"""
    return ObjectiveSpec(
        spec_version=1,
        id="tennis_joint_reference",
        params={
            "reference_path": str(path),
            "reference_weight": 5.0,
            "terminal_reference_weight": 2.0,
        },
    )


def test_bounded_reference_episode_executes_and_persists_snapshot(
    tmp_path: Path,
) -> None:
    """真实有界第二目标 episode：execute + objective report + artifact 快照。"""
    config = _resolve_config()
    reference_path = tmp_path / "joint_reference.yaml"
    reference_payload = _write_reference(reference_path, config)
    config = dataclasses.replace(
        config,
        objective_spec=_reference_spec(reference_path),
    )

    result = run_v12_episode(config)

    # ── 1. 结果层：回合确实执行并有目标证据 ──────────────────────────
    assert result.hit_type in {"miss", "passive", "active"}
    assert result.metrics.get("objective") is not None, "缺少目标证据段"
    objective_section = result.metrics["objective"]
    assert objective_section["schema_version"] == 1
    evidence = objective_section["evidence"]
    attempts = evidence.get("plan_attempts") or []
    accepted = evidence.get("accepted_plans") or []
    calls = evidence.get("execution_calls") or []
    assert attempts, "真实回合至少记录一次规划尝试"
    assert accepted, "真实回合至少接受一次计划"
    assert calls, "真实回合至少记录一次执行调用"
    assert any(call.get("status") == "completed" for call in calls)
    # 执行证据不伪造物理结果：runner 不可观测 -> unknown。
    assert all(call.get("physical_outcome") == "unknown" for call in calls)
    assert all(call["record"].get("controller_u") is not None for call in calls)
    assert all(call["record"].get("call_status") == "started" for call in calls)

    # ── 2. 接受计划的报告：参考项真实进入目标与成本分项 ─────────────
    report = accepted[-1]["objective_report"]
    assert report["spec_id"] == "tennis_joint_reference"
    assert report["formula_version"] == "2"
    assert report["cost_scope"] == "solver_rollout"
    assert report["status"] in {"ok", "degraded"}
    assert report["actual_backend"] in {"cpp", "python-analytic", "python-fd"}
    assert report["gradient_methods"], "梯度方法必须声明"
    term_ids = [str(term.get("id", "")) for term in report.get("terms") or []]
    assert any("JointReferenceRunningTerm" in term_id for term_id in term_ids), term_ids
    assert any("JointReferenceTerminalTerm" in term_id for term_id in term_ids), term_ids
    reference_running = [
        term for term in report.get("terms") or []
        if "JointReferenceRunningTerm" in str(term.get("id", ""))
        and term.get("enabled")
    ]
    assert reference_running, "参考运行项必须启用"
    # 参考参数/实例身份可复核（同一回合固定）。
    assert isinstance(report.get("parameter_identity_hash"), str)
    assert isinstance(report.get("instance_identity_hash"), str)
    # 远端策略与参考窗口在报告里如实记录（同一回合的绝对步窗口）。
    policy = report.get("policy") or {}
    assert policy.get("far_plan_policy") == "optimize"
    assert policy.get("solver_step_policy") == "line_search"
    assert attempts[-1].get("far_plan_policy") == "optimize"
    reference_block = report.get("reference") or {}
    assert reference_block.get("has_source") is True
    assert int(reference_block.get("window_start", -1)) >= 0
    reference_sources = reference_block.get("sources") or []
    assert any(item.get("role") == "joint_reference" for item in reference_sources)

    # ── 3. 输入快照：同回合加载的参考字节/哈希被冻结 ────────────────
    roles = {snapshot.role: snapshot for snapshot in result.input_snapshots}
    assert "joint_reference" in roles
    frozen = roles["joint_reference"]
    reference_bytes = reference_path.read_bytes()
    assert frozen.raw_bytes == reference_bytes
    assert frozen.sha256 == hashlib.sha256(reference_bytes).hexdigest()

    # ── 4. 产物写盘 + 读回：公开 writer 不静默丢快照 ─────────────────
    output_dir = tmp_path / "episode"
    payload = write_episode_artifacts(result, output_dir)
    assert payload["schema"] == "v12_episode_v2"
    assert payload["mode"] in {"torque", "position"}
    assert payload["objective"]["schema_version"] == 1
    episode = payload.get("episode") or {}
    assert int(episode.get("safe_steps", 0)) <= int(episode.get("total_steps", 0))
    assert payload.get("emergency_stop_count", 0) == 0
    assert payload.get("safety_stop_count", 0) == 0
    # 允许本有界回合未命中/被动命中：只记录事实，不承诺命中。
    assert result.hit_type in {"miss", "passive", "active"}
    loaded = load_episode_artifacts(output_dir)
    loaded_snapshot = loaded.input_snapshots["joint_reference"]
    assert loaded_snapshot.raw_bytes == reference_bytes
    assert loaded_snapshot.sha256 == frozen.sha256
    # 参考文件未在本回合内被改动（读到的是准备阶段冻结字节）。
    assert reference_path.read_bytes() == reference_bytes
    # 后端/耗时事实如实落盘（离线仿真，不称实时）。
    backend = payload.get("backend") or {}
    assert backend.get("effective") in {"cpp", "python-analytic", "python-fd"}
    assert float(payload.get("wall_time_s", 0.0)) > 0.0
    assert reference_payload["joint_names"] == list(_JOINT_NAMES)
