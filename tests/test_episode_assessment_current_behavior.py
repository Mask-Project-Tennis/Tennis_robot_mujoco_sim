"""H3 当前行为基线：当前分支正常案例的确定性、评分输出结构与恢复语义。

本文件是 B1/S2 历史验证迁移后的 H3 层，只验证**当前分支**的行为基线，
**不依赖** ``EPISODE_ASSESSMENT_LEGACY_BASE``（不需要历史 checkout），也
不复制历史实现。H2 层（冻结 e8416ef 纯评分 oracle）在
``tests/test_episode_assessment_equivalence.py``，其 harness 通过 importlib
按路径复用，避免重复实现。

职责划分（与 plan §8 一致）：

- **H1**：历史整回合/整 fixture 等价合同，继续由固定只读 history checkout
  内的原文件执行（当前分支不再运行整回合逐位等价）。
- **H2**：冻结 e8416ef 与当前显式 legacy 评分的两 root 逐字段差分。
- **H3**（本文件）：
  1. 当前纯评分输出结构基线：legacy_v1 为 19 个顶层键（B3 后默认推断仍为
     legacy，见 ``_EVAL_OUTPUT_KEYS``）；v2（``r1d_execution_safety_v2``）为
     legacy 19 + 4 个安全键 = 23 键（见 ``_V2_EVAL_OUTPUT_KEYS`` 与
     ``test_current_scoring_v2_contract_baseline``）；并对 schema、
     index_convention、contact/settle/metrics/safety 子键集做冻结断言；
  2. 当前纯评分语义基线（5 组 fixture 与 12 个边界 case 的冻结实现行为）；
  3. 当前评分子进程两次运行逐位一致（确定性）；
  4. ``evaluate_episode`` 包装层（capture→score）输出必须与纯评分路径一致；
  5. recovery 3 组 fixture 的核心语义（迁移自旧 equivalence 文件
     ``test_fixture_parent_vs_new`` 的 recovery 分支）与重复执行一致性。
- 后续 B3/B5 在这里按新评分版本（``r1d_execution_safety_v2`` /
  ``r1d_protocol_scoring_v3``）增加断言，而不是反复修改 H2 的 legacy 预期。

旧 nodeid → H3 归属（本文件承接部分）：

- ``tests/test_episode_assessment_equivalence.py::test_fixture_runner_deterministic_on_new_root``
  → ``test_current_scoring_is_deterministic_across_children``
  （旧文件同时比较 recovery fixture；其 recovery 语义分支见下条）。
- 同上文件的 ``test_fixture_parent_vs_new`` 中 recovery 3 组 fixture 的
  语义断言 → ``test_current_recovery_semantics_baseline`` 与
  ``test_current_recovery_is_repeatable``；``evaluate_episode`` 包装层对比
  → ``test_current_evaluate_episode_matches_pure_scoring``。
- 旧 ``test_real_round_parent_vs_new``（整回合逐位等价）只由 H1 承担，
  当前分支不再运行；E1/E3 phase 概念同样只属于 H1。

运行（cwd=实现 worktree，``$PY`` 为 conda 环境解释器）：

    PYTHONDONTWRITEBYTECODE=1 $PY -m pytest -q \\
        tests/test_episode_assessment_current_behavior.py
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# H2 harness 加载（复用固定证据输入、子进程协议与严格比较器）
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[1]
_H2_TEST = _REPO_ROOT / "tests" / "test_episode_assessment_equivalence.py"
_H2_MODULE_NAME = "_episode_assessment_h2_harness"

# 当前分支纯评分输出的结构基线（与 H2 输出契约一致；B3/B5 若有版本化新增
# 字段，应在此处显式扩展并解释来源，而不是放宽比较）。
_EVAL_OUTPUT_KEYS = (
    "schema",
    "index_convention",
    "protocol_version",
    "protocol_hash",
    "status",
    "safe_complete_success",
    "failure_reason",
    "contact_success",
    "contact",
    "post_contact_steps",
    "min_post_contact_steps",
    "evaluated_steps",
    "total_steps",
    "evidence_issues",
    "safety",
    "settle",
    "metrics",
    "recovery",
    "run_metrics",
)
_EVAL_SCHEMA = "r1d_tuning_evaluation_v2"
# v2（r1d_execution_safety_v2）在 legacy 19 键之外新增的 4 个顶层键（B3/S8）。
_V2_NEW_OUTPUT_KEYS = (
    "evaluation_contract_version",
    "safety_evidence",
    "safety_pass",
    "safety_problems",
)
_V2_EVAL_OUTPUT_KEYS = _EVAL_OUTPUT_KEYS + _V2_NEW_OUTPUT_KEYS
# S3 安全证据的 12 个字段（v2 下 safety_evidence 的子键集）。
_SAFETY_EVIDENCE_KEYS = {
    "version",
    "applicability",
    "sampling_complete",
    "executed_physical_steps",
    "observed_forbidden_contact_steps",
    "initial_forbidden_contact",
    "first_observed_forbidden_contact",
    "events",
    "safety_stop_count",
    "emergency_stop_count",
    "incomplete_reasons",
    "observation_error",
}
_EVALUATION_CONTRACT_VERSION_LEGACY = "legacy_v1"
_EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2 = "r1d_execution_safety_v2"
# B5/S12 起 R1D 调参评价的默认评分合同（safety_evidence.applicability ==
# "applicable" 且未显式传版本时推断；历史 v2 必须显式传版本）。
_EVALUATION_CONTRACT_VERSION_V3 = "r1d_protocol_scoring_v3"
_INDEX_CONVENTION = {
    "event_step": "zero_based_post_step",
    "completed_step": "one_based_count",
    "post_contact_steps": "executed_minus_contact_completed",
}
_CONTACT_KEYS = {
    "contact_success",
    "contact_step",
    "contact_time_s",
    "contact_completed_step",
    "contact_completed_time_s",
    "contact_distance_m",
    "face_speed_m_s",
    "surface_kind",
    "other_geom_name",
    "hit_type",
    "reason",
}
_SAFETY_KEYS = {
    "unsafe_stop",
    "stop_reason",
    "stop_before_contact",
    "stop_after_contact",
    "recovery_failed",
    "recovery_failure_reason",
    "forbidden_contact",
    "numerical_failure",
    "numerical_failure_sources",
    "last_stop_reason",
}
_SETTLE_KEYS = {
    "ok",
    "qdot_ok",
    "tcp_ok",
    "window_steps",
    "qdot_limit_rad_s",
    "qdot_ratio_limit",
    "tcp_limit_m_s",
}
_METRICS_KEYS = {
    "min_joint_margin_rad",
    "max_qdot_rad_s",
    "max_tcp_speed_m_s",
    "control_effort_integral_n2m2s",
    "wall_time_s",
}
_UNREACHABLE_CONTACT_KEYS = {
    "contact_success",
    "contact_step",
    "contact_time_s",
    "contact_completed_step",
    "contact_completed_time_s",
    "contact_distance_m",
    "reason",
}
_UNREACHABLE_SETTLE_KEYS = {"ok", "qdot_ok", "tcp_ok"}


def _load_h2_module() -> ModuleType:
    """按路径加载 H2 harness（与 baseline_contract 共用同一个模块实例）。"""
    cached = sys.modules.get(_H2_MODULE_NAME)
    if cached is not None:
        return cached
    if not _H2_TEST.is_file():
        pytest.fail(
            f"H2 harness 文件不存在：{_H2_TEST}；本测试不得 skip。",
            pytrace=False,
        )
    spec = importlib.util.spec_from_file_location(_H2_MODULE_NAME, _H2_TEST)
    if spec is None or spec.loader is None:  # pragma: no cover - 极端环境
        pytest.fail(
            f"无法为 {_H2_TEST} 构造 import spec；本测试不得 skip。",
            pytrace=False,
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[_H2_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 当前 root 子进程评分
# ---------------------------------------------------------------------------


def _run_current_root(tmp_path: Path, label: str) -> dict[str, Any]:
    """用 H2 harness 对当前 worktree 跑一次纯评分子进程并返回 payload。"""
    h2 = _load_h2_module()
    tmp_path.mkdir(parents=True, exist_ok=True)
    fixtures_path, fixture_sha = h2._write_fixtures(tmp_path)
    return h2._run_scoring_root(
        _REPO_ROOT,
        fixtures_path=fixtures_path,
        fixture_sha=fixture_sha,
        out_dir=tmp_path / "out",
        label=label,
        expected_head=None,
    )


# ---------------------------------------------------------------------------
# 模块级真实子进程结果夹具（两次解释器隔离，消费者各自深拷贝）
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _current_scoring_runs(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """在临时根下用两个独立目录各跑一次真实评分子进程。

    两次 ``_run_current_root`` 各自启动独立解释器、写独立输出目录，因此仍是
    两次真实子进程运行的隔离结果；H2 输入 SHA 与历史 oracle 校验不在此层改变。
    """
    base_dir = tmp_path_factory.mktemp("current_scoring_runs")
    first = _run_current_root(base_dir / "run1", "current 第一次")
    second = _run_current_root(base_dir / "run2", "current 第二次")
    return first, second


@pytest.fixture()
def current_scoring_runs(
    _current_scoring_runs: tuple[dict[str, Any], dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """每个消费者拿到两份独立深拷贝，避免修改污染模块级保存的真实结果。"""
    return copy.deepcopy(_current_scoring_runs)


def _eval_fixture_records(
    payload: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """把子进程 payload 摊平成 {fixture_or_case_name: 输出记录}，便于结构断言。"""
    h2 = _load_h2_module()
    records: dict[str, dict[str, Any]] = {}
    fixtures = payload["fixtures"]
    for key in h2._SCORING_FIXTURE_KEYS:
        entry = fixtures[key]
        kind = entry.get("kind")
        if kind == "eval":
            records[key] = entry
        elif key in ("eval_nonfinite", "eval_contact_boundaries"):
            for case_name, record in (entry.get("cases") or {}).items():
                records[f"{key}.{case_name}"] = record
    return records


# ---------------------------------------------------------------------------
# evaluate_episode 包装层 fixture 执行（从旧 equivalence fixture harness 迁移）
# ---------------------------------------------------------------------------


def _execute_eval_spec(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    evaluate_episode: Any,
    recovery_cls: Any,
) -> dict[str, Any]:
    """按 fixture 输入构造 fake prep/assembly 并调用 evaluate_episode。"""
    h2 = _load_h2_module()
    arrays = {
        name: h2._decode_array(input_spec[name])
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
            q_lower=h2._decode_array(input_spec["q_lower"]),
            q_upper=h2._decode_array(input_spec["q_upper"]),
            qdot_max=h2._decode_array(input_spec["qdot_max"]),
        ),
        dt=float(input_spec["dt"]),
    )
    sim_component = SimpleNamespace(
        X_history=[row.copy() for row in arrays["x_history"]],
        U_history=[row.copy() for row in arrays["u_history"]],
        ball_pos_history=[row.copy() for row in arrays["ball_pos_history"]],
        ball_vel_history=[row.copy() for row in arrays["ball_vel_history"]],
        contact_events=[
            dict(event)
            for event in h2._decode_loose_tree(input_spec["contact_events"])
        ],
        tcp_speed_history=[
            float(value) for value in arrays["tcp_speed_history"]
        ],
        tau_history=[row.copy() for row in arrays["tau_history"]],
        history_includes_initial_state=bool(
            input_spec["history_includes_initial_state"]
        ),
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


def _capture_eval_case(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    evaluate_episode: Any,
    recovery_cls: Any,
) -> dict[str, Any]:
    """执行单个 evaluate 边界 case；异常也编码成与子进程同构的记录。"""
    h2 = _load_h2_module()
    try:
        output = _execute_eval_spec(
            input_spec,
            protocol_cls=protocol_cls,
            evaluate_episode=evaluate_episode,
            recovery_cls=recovery_cls,
        )
    except Exception as error:  # noqa: BLE001 - 边界契约要求对照异常本身
        error_record = h2._encode_loose_tree(
            {
                "exception_type": type(error).__name__,
                "exception_message": str(error),
            }
        )
        return {
            "raised": True,
            "output": None,
            "encoded": error_record,
            "strict_json": h2._strict_json_record(error_record),
            "nonfinite_paths": [],
            "exception_type": type(error).__name__,
            "exception_message": str(error),
        }
    decorated = h2._decorate_result(output)
    decorated["raised"] = False
    decorated["exception_type"] = None
    decorated["exception_message"] = None
    return decorated


# ---------------------------------------------------------------------------
# recovery fixture 执行（从旧 equivalence fixture harness 迁移）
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
        """states 为按序返回的 (nq+nv,) 状态；torque fixture 注入 MuJoCo model/data。"""
        self.NQ = 7
        self.NU = 7
        self.model = model
        self.data = data
        self.states = [
            np.asarray(state, dtype=np.float64).copy() for state in states
        ]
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


def _execute_recovery_spec(
    input_spec: dict[str, Any],
    *,
    protocol_cls: Any,
    run_recovery_hold: Any,
) -> dict[str, Any]:
    """按 fixture 输入构造 stubs 并调用 run_recovery_hold，异常原样记录。"""
    h2 = _load_h2_module()
    prep_spec = input_spec["prep"]
    states = [
        h2._decode_array(encoded)
        for encoded in prep_spec["execution_states"]
    ]
    hold_kp = (
        None
        if prep_spec["hold_kp"] is None
        else h2._decode_array(prep_spec["hold_kp"])
    )
    hold_kd = (
        None
        if prep_spec["hold_kd"] is None
        else h2._decode_array(prep_spec["hold_kd"])
    )
    hold_control_spec = prep_spec.get("hold_control")
    if hold_control_spec is None:
        execution_stub = _ExecutionStub(states)
    else:
        # torque fixture：用内联 XML 重建 model/data，保持与历史 fixture 同环境。
        import mujoco

        model = mujoco.MjModel.from_xml_string(
            str(hold_control_spec["model_xml"])
        )
        data = mujoco.MjData(model)
        data.qpos[:] = h2._decode_array(hold_control_spec["q_ref"])
        data.qvel[:] = h2._decode_array(hold_control_spec["qdot_ref"])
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
            q_lower=h2._decode_array(prep_spec["q_lower"]),
            q_upper=h2._decode_array(prep_spec["q_upper"]),
            qdot_max=h2._decode_array(prep_spec["qdot_max"]),
        ),
        dt=float(prep_spec["dt"]),
        is_position_mode=bool(prep_spec["position_mode"]),
        bundle=SimpleNamespace(
            hold_kp=hold_kp,
            hold_kd=hold_kd,
            # PT-R1-01：恢复实现按 bundle 绑定的主动 dof 地址取前馈偏置；
            # 该 fixture 执行模型为 NU 个主动关节（无球自由关节），地址即
            # 0..NU-1。历史父实现不读取该字段，额外属性不影响对照。
            active_dof_indices=np.arange(7, dtype=np.int64),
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
        mpc=SimpleNamespace(
            ball_unreachable=bool(behavior["mpc_ball_unreachable"])
        ),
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
        "executed_controls": [
            h2._encode_array(row) for row in sim_stub.controls
        ],
        "filter_inputs": [
            {
                "u_cmd": h2._encode_array(u_cmd),
                "arm_state": h2._encode_array(arm_state),
            }
            for u_cmd, arm_state in safety_stub.inputs
        ],
        "raised": raised is not None,
        "successful_execute_steps": len(sim_stub.controls),
    }
    if raised is not None:
        output["exception_type"] = type(raised).__name__
        output["exception_message"] = str(raised)
        output["exception_args"] = [h2._jsonable(arg) for arg in raised.args]
    return output


def _execute_shared_recovery_fixtures() -> dict[str, dict[str, Any]]:
    """执行 3 组 recovery fixture，返回 {fixture_key: 输出记录}。"""
    h2 = _load_h2_module()
    from src.sim.episode.evaluation import (
        EvaluationProtocol,
        RecoveryOutcome,
        evaluate_episode,
        run_recovery_hold,
    )

    fixtures = h2._build_shared_fixtures()
    outputs: dict[str, dict[str, Any]] = {}
    for key in h2._RECOVERY_FIXTURE_KEYS:
        spec = fixtures[key]
        if spec.get("kind") != "recovery":
            pytest.fail(
                f"{key} 不是 recovery fixture：kind={spec.get('kind')!r}",
                pytrace=False,
            )
        outputs[key] = _execute_recovery_spec(
            spec["input"],
            protocol_cls=EvaluationProtocol,
            run_recovery_hold=run_recovery_hold,
        )
    # 显式引用，证明 facade 同对象可用（evaluate_episode 由包装层测试使用）。
    assert evaluate_episode is not None
    assert RecoveryOutcome is not None
    return outputs


# ---------------------------------------------------------------------------
# 测试：当前评分确定性与结构基线
# ---------------------------------------------------------------------------


def test_current_scoring_is_deterministic_across_children(
    current_scoring_runs: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    """当前分支纯评分子进程连跑两次，输出必须逐位一致。

    两份结果由模块级夹具在两个独立目录各启动一次真实子进程得到，本用例只消费
    逐测深拷贝，不改变模块级保存的真实结果。
    """
    h2 = _load_h2_module()
    first, second = current_scoring_runs
    h2._assert_scoring_guards(first, "current 第一次")
    h2._assert_scoring_guards(second, "current 第二次")
    h2._assert_legacy_fields_equal(
        first["fixtures"], second["fixtures"], "两次子进程 fixtures"
    )
    h2._assert_legacy_fields_equal(
        first["supplement"], second["supplement"], "两次子进程 supplement"
    )
    if first["input_sha256"] != second["input_sha256"]:
        pytest.fail(
            "两次子进程读取的输入 SHA256 不同："
            f"{first['input_sha256']!r} vs {second['input_sha256']!r}",
            pytrace=False,
        )


def test_current_scoring_output_structure_baseline(
    current_scoring_runs: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    """当前纯评分输出结构基线：legacy_v1 的 19 顶层键与各子字典键集固定。

    H2 固定 fixture 证据不带 ``safety_evidence``，因此默认推断为 legacy_v1；
    v2 的 23 键结构由 ``test_current_scoring_v2_contract_baseline`` 单独覆盖，
    本用例不放宽 legacy 断言。只消费两份真实结果的第一份深拷贝。
    """
    payload, _ = current_scoring_runs
    records = _eval_fixture_records(payload)
    assert records, "结构基线未取到任何评分记录"
    for name, record in records.items():
        if record.get("raised"):
            continue
        output = record.get("output")
        if not isinstance(output, dict):
            pytest.fail(
                f"{name} 输出不是字典：{output!r}", pytrace=False
            )
        if set(output) != set(_EVAL_OUTPUT_KEYS):
            pytest.fail(
                f"{name} 顶层键集不符：实际 {sorted(output)!r} "
                f"期望 {sorted(_EVAL_OUTPUT_KEYS)!r}",
                pytrace=False,
            )
        if output["schema"] != _EVAL_SCHEMA:
            pytest.fail(
                f"{name} schema 不符：{output['schema']!r}", pytrace=False
            )
        if output["index_convention"] != _INDEX_CONVENTION:
            pytest.fail(
                f"{name} index_convention 不符："
                f"{output['index_convention']!r}",
                pytrace=False,
            )
        if set(output["contact"]) != _CONTACT_KEYS:
            pytest.fail(
                f"{name} contact 键集不符：{sorted(output['contact'])}",
                pytrace=False,
            )
        if set(output["safety"]) != _SAFETY_KEYS:
            pytest.fail(
                f"{name} safety 键集不符：{sorted(output['safety'])}",
                pytrace=False,
            )
        if set(output["settle"]) != _SETTLE_KEYS:
            pytest.fail(
                f"{name} settle 键集不符：{sorted(output['settle'])}",
                pytrace=False,
            )
        if set(output["metrics"]) != _METRICS_KEYS:
            pytest.fail(
                f"{name} metrics 键集不符：{sorted(output['metrics'])}",
                pytrace=False,
            )
        tests_report = {
            "protocol_version": output["protocol_version"],
            "protocol_hash": output["protocol_hash"],
        }
        if not isinstance(tests_report["protocol_version"], str):
            pytest.fail(
                f"{name} protocol_version 非字符串："
                f"{tests_report['protocol_version']!r}",
                pytrace=False,
            )
        if not isinstance(tests_report["protocol_hash"], str):
            pytest.fail(
                f"{name} protocol_hash 非字符串："
                f"{tests_report['protocol_hash']!r}",
                pytrace=False,
            )


def test_current_scoring_v2_contract_baseline() -> None:
    """B3/S8：v2（r1d_execution_safety_v2）输出结构基线（B5 起显式传版本）。

    冻结约定：

    - 无 ``safety_evidence`` 的 legacy 证据仍输出 legacy_v1 的 19 键；
    - 适用且完整、零违例的安全证据**显式传 v2** 时：23 键（19 + 4），
      ``safety_evidence`` 为 S3 的 12 字段快照，``safety_pass is True``；
      B5/S12 起默认推断改为 v3，历史 v2 行为只能显式传版本对照；
    - 证据不完整时 fail closed 为 ``safety_evidence_incomplete``，不得
      把“未证明安全”写成“已发生碰撞”；
    - 显式 ``legacy_v1`` 始终 19 键（legacy 输入绝不进 v2）。
    """
    h2 = _load_h2_module()
    fixtures = h2._build_scoring_fixtures()
    records = importlib.import_module("src.sim.episode.assessment.records")
    scoring = importlib.import_module("src.sim.episode.assessment.scoring")
    protocol_cls = importlib.import_module(
        "src.sim.episode.evaluation_protocol"
    ).EvaluationProtocol
    input_spec = fixtures["eval_success_full"]["input"]
    evidence = h2._evidence_from_spec(input_spec, records)
    protocol = protocol_cls.from_dict(input_spec["protocol"])

    # 1) legacy 输入（无安全证据）→ 19 键（不放宽既有结构基线）。
    legacy = scoring.evaluate_evidence(evidence, protocol)
    if set(legacy) != set(_EVAL_OUTPUT_KEYS):
        pytest.fail(
            f"legacy 输出顶层键集不符：{sorted(legacy)!r}", pytrace=False
        )

    # 2) 适用且完整的零违例证据 → 显式 v2 时 23 键。
    #    B5/S12 起默认推断改为 v3（design §1.1），历史 v2 行为必须显式传
    #    ``evaluation_contract_version`` 才能冻结对照。
    safety_evidence = {
        "version": 1,
        "applicability": "applicable",
        "sampling_complete": True,
        "executed_physical_steps": 24,
        "observed_forbidden_contact_steps": 0,
        "initial_forbidden_contact": False,
        "first_observed_forbidden_contact": None,
        "events": [],
        "safety_stop_count": 0,
        "emergency_stop_count": 0,
        "incomplete_reasons": [],
        "observation_error": None,
    }
    v2 = scoring.evaluate_evidence(
        dataclasses.replace(evidence, safety_evidence=safety_evidence),
        protocol,
        evaluation_contract_version=_EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    )
    if set(v2) != set(_V2_EVAL_OUTPUT_KEYS):
        pytest.fail(
            f"v2 输出顶层键集不符：{sorted(v2)!r} "
            f"期望 {sorted(_V2_EVAL_OUTPUT_KEYS)!r}",
            pytrace=False,
        )
    if v2["evaluation_contract_version"] != (
        _EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2
    ):
        pytest.fail(
            f"v2 合同版本不符：{v2['evaluation_contract_version']!r}",
            pytrace=False,
        )
    if set(v2["safety_evidence"]) != _SAFETY_EVIDENCE_KEYS:
        pytest.fail(
            f"v2 safety_evidence 键集不符：{sorted(v2['safety_evidence'])!r}",
            pytrace=False,
        )
    assert v2["safety_pass"] is True
    assert v2["safety_problems"] == []
    assert v2["safe_complete_success"] == legacy["safe_complete_success"]
    assert v2["failure_reason"] == legacy["failure_reason"]

    # 3) 不完整证据：fail closed 为 safety_evidence_incomplete。
    incomplete_evidence = dict(safety_evidence)
    incomplete_evidence["sampling_complete"] = False
    incomplete = scoring.evaluate_evidence(
        dataclasses.replace(evidence, safety_evidence=incomplete_evidence),
        protocol,
        evaluation_contract_version=_EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    )
    assert incomplete["safety_pass"] is False
    assert incomplete["failure_reason"] == "safety_evidence_incomplete"
    assert "safety_evidence_incomplete" in incomplete["safety_problems"]
    assert "observed_forbidden_contact" not in incomplete["safety_problems"]

    # 4) 显式 legacy_v1：即使带安全证据也仍输出 19 键（legacy 输入绝不进 v2）。
    explicit_legacy = scoring.evaluate_evidence(
        dataclasses.replace(evidence, safety_evidence=safety_evidence),
        protocol,
        evaluation_contract_version=_EVALUATION_CONTRACT_VERSION_LEGACY,
    )
    if set(explicit_legacy) != set(_EVAL_OUTPUT_KEYS):
        pytest.fail(
            f"显式 legacy_v1 输出键集不符：{sorted(explicit_legacy)!r}",
            pytrace=False,
        )


def test_current_scoring_v3_contract_baseline() -> None:
    """B5/S12：v3（r1d_protocol_scoring_v3）输出结构基线。

    冻结约定（design §1.1）：

    - 常量 ``EVALUATION_CONTRACT_VERSION_V3`` 在评分白名单内；
    - 适用安全证据 + 未显式传版本 → 默认推断 v3：23 键（与 v2 同形顶层
      键集），版本值为 ``r1d_protocol_scoring_v3``；
    - v3 继承 v2 安全否决：``safety_pass``/``safety_problems`` 与 v2 同规则；
    - 权威拍面 geom 名缺失时 v3 fail-closed（``face_geometry_unresolved``），
      不依赖 ``hit_type`` 或几何名字子串；
    - 提供权威拍面名后同一证据合格，``status == "ok"``；
    - 输出必须可严格 JSON 序列化（``allow_nan=False``）。
    """
    h2 = _load_h2_module()
    fixtures = h2._build_scoring_fixtures()
    records = importlib.import_module("src.sim.episode.assessment.records")
    scoring = importlib.import_module("src.sim.episode.assessment.scoring")
    protocol_cls = importlib.import_module(
        "src.sim.episode.evaluation_protocol"
    ).EvaluationProtocol
    input_spec = fixtures["eval_success_full"]["input"]
    evidence = h2._evidence_from_spec(input_spec, records)
    protocol = protocol_cls.from_dict(input_spec["protocol"])

    # 1) 常量与白名单。
    assert (
        scoring.EVALUATION_CONTRACT_VERSION_V3
        == _EVALUATION_CONTRACT_VERSION_V3
    )
    assert _EVALUATION_CONTRACT_VERSION_V3 in tuple(
        scoring._EVALUATION_CONTRACT_VERSIONS
    )

    safety_evidence = {
        "version": 1,
        "applicability": "applicable",
        "sampling_complete": True,
        "executed_physical_steps": 24,
        "observed_forbidden_contact_steps": 0,
        "initial_forbidden_contact": False,
        "first_observed_forbidden_contact": None,
        "events": [],
        "safety_stop_count": 0,
        "emergency_stop_count": 0,
        "incomplete_reasons": [],
        "observation_error": None,
    }
    applicable = dataclasses.replace(evidence, safety_evidence=safety_evidence)

    # 2) 默认推断：适用安全证据 + 未显式传版本 → v3 23 键。
    v3_default = scoring.evaluate_evidence(applicable, protocol)
    assert set(v3_default) == set(_V2_EVAL_OUTPUT_KEYS)
    assert (
        v3_default["evaluation_contract_version"]
        == _EVALUATION_CONTRACT_VERSION_V3
    )
    assert v3_default["safety_pass"] is True
    assert v3_default["safety_problems"] == []

    # 3) 权威拍面名缺失 → v3 fail-closed，不得猜测命中类型。
    assert v3_default["contact_success"] is False
    assert v3_default["contact"]["reason"] == "face_geometry_unresolved"
    assert v3_default["failure_reason"] == (
        "no_qualified_contact:face_geometry_unresolved"
    )
    # status 沿用 legacy 规则（接触不合格不改写 status），但安全完成必须 False。
    assert v3_default["safe_complete_success"] is False
    assert v3_default["status"] == "ok"

    # 4) 补权威拍面名后同一证据在 v3 下合格。
    v3_ok = scoring.evaluate_evidence(
        dataclasses.replace(applicable, face_geom_name="racket_face"),
        protocol,
    )
    assert v3_ok["evaluation_contract_version"] == _EVALUATION_CONTRACT_VERSION_V3
    assert v3_ok["contact_success"] is True
    assert v3_ok["contact"]["reason"] == "ok"
    assert v3_ok["failure_reason"] is None
    assert v3_ok["safe_complete_success"] is True
    assert v3_ok["status"] == "ok"

    # 5) 显式 v2 仍按历史规则输出 23 键（版本值 v2，安全通过）。
    v2_explicit = scoring.evaluate_evidence(
        applicable,
        protocol,
        evaluation_contract_version=_EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    )
    assert (
        v2_explicit["evaluation_contract_version"]
        == _EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2
    )
    assert v2_explicit["safety_pass"] is True

    # 6) v3 继承 v2 安全否决：不完整证据 fail closed，不得写成“已碰撞”。
    incomplete = scoring.evaluate_evidence(
        dataclasses.replace(
            applicable,
            face_geom_name="racket_face",
            safety_evidence={**safety_evidence, "sampling_complete": False},
        ),
        protocol,
    )
    assert incomplete["evaluation_contract_version"] == _EVALUATION_CONTRACT_VERSION_V3
    assert incomplete["safety_pass"] is False
    assert incomplete["failure_reason"] == "safety_evidence_incomplete"
    assert "safety_evidence_incomplete" in incomplete["safety_problems"]
    assert "observed_forbidden_contact" not in incomplete["safety_problems"]
    assert incomplete["status"] == "error"

    # 7) 显式 legacy_v1 仍 19 键。
    explicit_legacy = scoring.evaluate_evidence(
        applicable,
        protocol,
        evaluation_contract_version=_EVALUATION_CONTRACT_VERSION_LEGACY,
    )
    assert set(explicit_legacy) == set(_EVAL_OUTPUT_KEYS)

    # 8) v3 输出严格 JSON 可序列化（不得出现 NaN/Infinity）。
    json.dumps(v3_ok, allow_nan=False)


def test_current_scoring_semantics_baseline(
    current_scoring_runs: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    """当前纯评分语义基线：5 组 fixture 分支与 12 个边界 case 行为冻结。

    只消费两份真实结果的第一份深拷贝。
    """
    h2 = _load_h2_module()
    payload, _ = current_scoring_runs
    h2._assert_scoring_guards(payload, "current 语义基线")
    supplement = payload["supplement"]["output"]
    contact = supplement["contact_success_success_full"]
    if (
        contact.get("contact_success") is not True
        or contact.get("reason") != "ok"
    ):
        pytest.fail(
            f"facade contact_success 语义不符：{contact!r}", pytrace=False
        )
    if supplement["unreachable_default"].get("failure_reason") != (
        "ball_unreachable"
    ):
        pytest.fail(
            "evaluate_unreachable 默认 reason 不符："
            f"{supplement['unreachable_default'].get('failure_reason')!r}",
            pytrace=False,
        )
    if supplement["unreachable_custom"].get("failure_reason") != (
        "no_hit_window"
    ):
        pytest.fail(
            "evaluate_unreachable 自定义 reason 不符："
            f"{supplement['unreachable_custom'].get('failure_reason')!r}",
            pytrace=False,
        )
    unreachable = supplement["unreachable_default"]
    if set(unreachable["contact"]) != _UNREACHABLE_CONTACT_KEYS:
        pytest.fail(
            "unreachable contact 键集不符："
            f"{sorted(unreachable['contact'])}",
            pytrace=False,
        )
    if set(unreachable["settle"]) != _UNREACHABLE_SETTLE_KEYS:
        pytest.fail(
            f"unreachable settle 键集不符：{sorted(unreachable['settle'])}",
            pytrace=False,
        )
    if unreachable["run_metrics"] != {}:
        pytest.fail(
            f"unreachable run_metrics 应为空：{unreachable['run_metrics']!r}",
            pytrace=False,
        )
    if unreachable["status"] != "failed":
        pytest.fail(
            f"unreachable status 应为 failed：{unreachable['status']!r}",
            pytrace=False,
        )


def test_current_evaluate_episode_matches_pure_scoring(
    current_scoring_runs: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    """evaluate_episode 包装层输出必须与纯评分子进程输出逐字段一致。

    只消费两份真实结果的第一份深拷贝。
    """
    h2 = _load_h2_module()
    from src.sim.episode.evaluation import (
        EvaluationProtocol,
        RecoveryOutcome,
        evaluate_episode,
    )

    payload, _ = current_scoring_runs
    fixtures = h2._build_scoring_fixtures()
    child_records = _eval_fixture_records(payload)
    compared = 0
    for key in h2._SCORING_FIXTURE_KEYS:
        spec = fixtures[key]
        kind = spec.get("kind")
        if kind == "eval":
            wrapper = _capture_eval_case(
                spec["input"],
                protocol_cls=EvaluationProtocol,
                evaluate_episode=evaluate_episode,
                recovery_cls=RecoveryOutcome,
            )
            h2._assert_legacy_fields_equal(
                child_records[key]["output"],
                wrapper["output"],
                f"包装层 {key}",
            )
            compared += 1
        elif key == "eval_nonfinite":
            # eval_cases 分支只记录正常输出；包装层同样只比较 output。
            for case_name, case_input in spec["cases"].items():
                wrapper = _capture_eval_case(
                    case_input,
                    protocol_cls=EvaluationProtocol,
                    evaluate_episode=evaluate_episode,
                    recovery_cls=RecoveryOutcome,
                )
                h2._assert_legacy_fields_equal(
                    child_records[f"{key}.{case_name}"]["output"],
                    wrapper["output"],
                    f"包装层 {key}.{case_name}",
                )
                compared += 1
        elif key == "eval_contact_boundaries":
            # 边界分支同时记录成功输出或异常 type/message，整条记录比较。
            for case_name, case_input in spec["cases"].items():
                wrapper = _capture_eval_case(
                    case_input,
                    protocol_cls=EvaluationProtocol,
                    evaluate_episode=evaluate_episode,
                    recovery_cls=RecoveryOutcome,
                )
                h2._assert_legacy_fields_equal(
                    child_records[f"{key}.{case_name}"],
                    wrapper,
                    f"包装层 {key}.{case_name}",
                )
                compared += 1
    if compared == 0:
        pytest.fail("包装层对比没有执行任何 case", pytrace=False)


# ---------------------------------------------------------------------------
# 测试：recovery 当前语义与可重复性
# ---------------------------------------------------------------------------


def test_current_recovery_semantics_baseline() -> None:
    """recovery 3 组 fixture 的核心语义与旧冻结实现一致。"""
    outputs = _execute_shared_recovery_fixtures()

    reject = outputs["recovery_safety_reject"]
    if (
        reject["raised"]
        or reject["outcome_returned"] is not True
        or reject["filter_calls"] != 2
        or reject["execute_calls"] != 1
    ):
        pytest.fail(
            f"recovery_safety_reject 调用语义不符：{reject!r}",
            pytrace=False,
        )
    reject_outcome = reject["recovery_outcome"] or {}
    if (
        reject_outcome.get("steps") != 1
        or reject_outcome.get("failed") is not True
        or reject_outcome.get("safety_stop_reason") != "tcp_speed"
    ):
        pytest.fail(
            f"recovery_safety_reject outcome 不符：{reject_outcome!r}",
            pytrace=False,
        )

    exception = outputs["recovery_execute_exception"]
    if (
        exception["raised"] is not True
        or exception.get("exception_type") != "RuntimeError"
        or exception.get("exception_message") != "boom"
        or exception["outcome_returned"] is not False
    ):
        pytest.fail(
            f"recovery_execute_exception 异常语义不符：{exception!r}",
            pytrace=False,
        )
    if (
        exception["successful_execute_steps"] != 2
        or exception["filter_calls"] != 3
        or exception["execute_calls"] != 3
    ):
        pytest.fail(
            f"recovery_execute_exception 调用次数不符：{exception!r}",
            pytrace=False,
        )

    torque = outputs["recovery_torque_hold"]
    if torque["raised"] or torque["outcome_returned"] is not True:
        pytest.fail(
            f"recovery_torque_hold 应正常返回：{torque!r}", pytrace=False
        )
    torque_outcome = torque["recovery_outcome"] or {}
    if (
        torque_outcome.get("start_step") != 2
        or torque_outcome.get("end_step") != 4
        or torque_outcome.get("steps") != 2
        or torque_outcome.get("failed") is not False
    ):
        pytest.fail(
            f"recovery_torque_hold outcome 不符：{torque_outcome!r}",
            pytrace=False,
        )
    if torque["filter_calls"] != 2 or torque["execute_calls"] != 2:
        pytest.fail(
            f"recovery_torque_hold 调用次数不符：{torque!r}", pytrace=False
        )
    h2 = _load_h2_module()
    controls = [
        h2._decode_array(encoded) for encoded in torque["executed_controls"]
    ]
    if len(controls) != 2 or any(row.shape != (7,) for row in controls):
        pytest.fail(
            f"recovery_torque_hold 执行控制形状不符："
            f"{[row.shape for row in controls]!r}",
            pytrace=False,
        )
    clipped = [
        value for row in controls for value in row if abs(value) == 0.5
    ]
    if not clipped:
        pytest.fail(
            f"recovery_torque_hold 未出现 ctrlrange ±0.5 裁剪："
            f"{[row.tolist() for row in controls]!r}",
            pytrace=False,
        )
    filter_inputs = torque["filter_inputs"]
    if len(filter_inputs) != 2:
        pytest.fail(
            f"recovery_torque_hold filter 输入数不符：{filter_inputs!r}",
            pytrace=False,
        )
    for index, entry in enumerate(filter_inputs):
        u_cmd = h2._decode_array(entry["u_cmd"])
        arm_state = h2._decode_array(entry["arm_state"])
        if u_cmd.shape != (7,) or arm_state.shape != (14,):
            pytest.fail(
                f"recovery_torque_hold filter 输入 {index} 形状不符："
                f"u={u_cmd.shape} state={arm_state.shape}",
                pytrace=False,
            )


def test_current_recovery_is_repeatable() -> None:
    """recovery 3 组 fixture 同进程重复执行两次，输出必须逐位一致。"""
    h2 = _load_h2_module()
    first = _execute_shared_recovery_fixtures()
    second = _execute_shared_recovery_fixtures()
    h2._assert_legacy_fields_equal(first, second, "recovery 重复执行")


# ---------------------------------------------------------------------------
# 测试：评分合同常量基线（与输出结构分离，便于 B3/B5 版本化扩展）
# ---------------------------------------------------------------------------


def test_current_scoring_protocol_constants_are_frozen() -> None:
    """当前协议与 schema 常量基线：版本号、schema、索引约定固定。

    跨 Python 版本的可重复性由 H2 harness 子进程 payload 的
    ``python``/``python_executable`` 字段校验保证。
    """
    from src.sim.episode import evaluation as facade
    from src.sim.episode.evaluation_protocol import PROTOCOL_VERSION

    assert PROTOCOL_VERSION == "v1"
    assert facade.EVALUATION_SCHEMA == _EVAL_SCHEMA
    assert facade.INDEX_CONVENTION == _INDEX_CONVENTION


# ---------------------------------------------------------------------------
# R1-07：评分合同版本按 robot_id 作用域（RM65 → legacy_v1；R1D → v3）
# ---------------------------------------------------------------------------


def _scoring_inputs() -> tuple[dict[str, Any], Any, Any]:
    """构造固定评分 fixture 与模块引用（与 H2 共用，不依赖仿真）。"""
    h2 = _load_h2_module()
    fixtures = h2._build_scoring_fixtures()
    records = importlib.import_module("src.sim.episode.assessment.records")
    scoring = importlib.import_module("src.sim.episode.assessment.scoring")
    return fixtures, records, scoring


def _evidence_and_protocol(
    input_spec: dict[str, Any], records: Any
) -> tuple[Any, Any]:
    """从 H2 冻结输入重建证据与协议（不依赖仿真）。"""
    from src.sim.episode.evaluation_protocol import EvaluationProtocol

    h2 = _load_h2_module()
    evidence = h2._evidence_from_spec(input_spec, records)
    protocol = EvaluationProtocol.from_dict(input_spec["protocol"])
    return evidence, protocol

def test_resolve_run_contract_version_rm65_defaults_to_legacy() -> None:
    """R1-07：RM65 默认 legacy_v1（不再被 R1D 专用 v3 否决）。"""
    from src.sim.episode.assessment.scoring import (
        EVALUATION_CONTRACT_VERSION_LEGACY,
    )
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.execution import _resolve_run_contract_version

    assert (
        _resolve_run_contract_version(EvaluationProtocol(), robot_id="rm65", environ={})
        == EVALUATION_CONTRACT_VERSION_LEGACY
    )


@pytest.mark.parametrize(
    "version",
    ["r1d_execution_safety_v2", "r1d_protocol_scoring_v3"],
)
def test_resolve_run_contract_version_rm65_rejects_r1d_only_env(
    version: str,
) -> None:
    """R1-07：RM65 不允许通过环境变量选择 R1D 专用版本（尽早 ValueError）。"""
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.execution import _resolve_run_contract_version

    with pytest.raises(ValueError, match="RM65"):
        _resolve_run_contract_version(
            EvaluationProtocol(),
            robot_id="rm65",
            environ={"R1D_EVALUATION_CONTRACT_VERSION": version},
        )


def test_resolve_run_contract_version_rm65_allows_explicit_legacy_env() -> None:
    """R1-07：RM65 显式选择 legacy_v1 合法（与默认一致）。"""
    from src.sim.episode.assessment.scoring import (
        EVALUATION_CONTRACT_VERSION_LEGACY,
    )
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.execution import _resolve_run_contract_version

    resolved = _resolve_run_contract_version(
        EvaluationProtocol(),
        robot_id="rm65",
        environ={
            "R1D_EVALUATION_CONTRACT_VERSION": EVALUATION_CONTRACT_VERSION_LEGACY
        },
    )
    assert resolved == EVALUATION_CONTRACT_VERSION_LEGACY


def test_resolve_run_contract_version_r1d_defaults_to_v3() -> None:
    """R1-07：R1D 默认 r1d_protocol_scoring_v3。"""
    from src.sim.episode.assessment.scoring import EVALUATION_CONTRACT_VERSION_V3
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.execution import _resolve_run_contract_version

    assert (
        _resolve_run_contract_version(
            EvaluationProtocol(), robot_id="unitree_r1d", environ={}
        )
        == EVALUATION_CONTRACT_VERSION_V3
    )


def test_resolve_run_contract_version_r1d_env_override_honored() -> None:
    """R1-07：环境变量显式覆盖仅对 R1D 生效。"""
    from src.sim.episode.assessment.scoring import (
        EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2,
    )
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.execution import _resolve_run_contract_version

    assert (
        _resolve_run_contract_version(
            EvaluationProtocol(),
            robot_id="unitree_r1d",
            environ={
                "R1D_EVALUATION_CONTRACT_VERSION": (
                    EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2
                )
            },
        )
        == EVALUATION_CONTRACT_VERSION_R1D_SAFETY_V2
    )


def test_resolve_run_contract_version_rejects_unknown_version() -> None:
    """R1-07：白名单外版本 ValueError（两机器人作用域一致）。"""
    from src.sim.episode.evaluation_protocol import EvaluationProtocol
    from src.sim.episode.execution import _resolve_run_contract_version

    with pytest.raises(ValueError):
        _resolve_run_contract_version(
            EvaluationProtocol(),
            robot_id="unitree_r1d",
            environ={"R1D_EVALUATION_CONTRACT_VERSION": "bogus_v9"},
        )


def test_rm65_missing_r1d_safety_evidence_not_vetoed_by_scoring() -> None:
    """R1-07：RM65 证据缺 R1D safety_evidence 时默认推断仍为 legacy（19 键）。"""
    fixtures, records, scoring = _scoring_inputs()
    input_spec = fixtures["eval_success_full"]["input"]
    evidence, protocol = _evidence_and_protocol(input_spec, records)
    evidence = dataclasses.replace(evidence, safety_evidence=None)
    output = scoring.evaluate_evidence(evidence, protocol)
    # legacy 输出为 19 键（无 evaluation_contract_version/safety_* 键）；
    # 缺 R1D safety_evidence 不得被 v3 安全否决。
    assert len(output) == 19
    assert "safety_pass" not in output
    assert "safety_problems" not in output
    assert output["status"] == "ok"


class _VersionHarness:
    """评价分支装配替身：只关心合同版本的解析与传递。"""

    def __init__(self) -> None:
        self.observer = _VersionObserver()
        self.safety = SimpleNamespace(k_hit_remaining=0, emergency_stop_count=None)
        # S6：首飞运行选项退休，prep 不再携带 first_plan_flight_value；
        # S1：普通 run 的球读取时域只消费显式 execution.dt。
        from src.sim.episode_runtime import EpisodeBudgetFacts

        self.prep = SimpleNamespace(
            hit_info=object(),
            physics_snapshot=None,
            total_steps=100,
            # S2：编排只消费预算事实投影；替身保持 total_steps == B 的生产形状。
            budget=EpisodeBudgetFacts(
                total_horizon=100,
                follow_through_steps=0,
                requested_cap=None,
                main_steps=100,
                legacy_early_max_steps=100,
            ),
            limits=SimpleNamespace(terminal_exempt_steps=2),
            execution=SimpleNamespace(
                dt=0.005, get_arm_state=lambda: np.zeros(12),
            ),
        )
        self.assembly = SimpleNamespace(
            safety=self.safety,
            runner=SimpleNamespace(run=self._run),
            contact_observer=self.observer,
            contact_face_geom_name=None,
        )
        self.build_kwargs: dict[str, Any] = {}
        self.scoring_versions: list[str | None] = []

    def _run(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "total_steps": 2,
            "safe_steps": 2,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        }

    def _build(self, **kwargs: Any) -> object:
        self.build_kwargs = dict(kwargs)
        return object()


class _VersionObserver:
    """安全观察器替身：无锁存停止、finalize 返回适用证据。"""

    stop_reason = None

    def finalize(
        self, *, safety_stop_count: int, emergency_stop_count: int | None
    ) -> dict[str, Any]:
        return {
            "version": 1,
            "applicability": "applicable",
            "sampling_complete": True,
            "executed_physical_steps": 2,
            "observed_forbidden_contact_steps": 0,
            "initial_forbidden_contact": False,
            "first_observed_forbidden_contact": None,
            "events": [],
            "safety_stop_count": int(safety_stop_count),
            "emergency_stop_count": emergency_stop_count,
            "incomplete_reasons": [],
            "observation_error": None,
        }


def _version_config(robot_id: str) -> Any:
    """构造不依赖真实模型文件的冻结配置（与元测试同源）。"""
    from pathlib import Path as _Path

    from src.sim.v12_config import ResolvedV12Config

    return ResolvedV12Config(
        robot_id=robot_id,
        task_mode="legacy_cli",
        robot_profile_path=None,
        runtime_path=None,
        racket_path=None,
        task_path=None,
        dt=0.005,
        seed=0,
        actuator_mode="torque",
        feedforward=None,
        kp=None,
        kd=None,
        ablation_mode="full",
        solver_backend="cpp",
        solver_config={"backend": "cpp"},
        mpc_config={"total_horizon": 10},
        cost_config={},
        perception_config={},
        hitting_config={},
        scene_config={},
        serve_config={"mode": "serve_box", "ball_speed": 7.0},
        target_center=np.zeros(3),
        target_offset=0.1,
        workspace_radius=0.8,
        output_dir=_Path("results/test"),
        viewer=False,
        no_plot=True,
        sources={},
        explicit_options=frozenset(),
    )


@pytest.mark.parametrize(
    ("robot_id", "expected_version"),
    [
        ("rm65", "legacy_v1"),
        ("unitree_r1d", "r1d_protocol_scoring_v3"),
    ],
)
def test_run_v12_episode_impl_passes_robot_scoped_contract_version_to_scoring(
    monkeypatch: pytest.MonkeyPatch,
    robot_id: str,
    expected_version: str,
) -> None:
    """R1-07 真实编排入口：评价分支向评分器传递按 robot_id 解析的版本。"""
    from src.sim.episode import execution as execution_module
    from src.sim.episode.assessment.records import RecoveryOutcome
    from src.sim.episode.evaluation_protocol import EvaluationProtocol

    harness = _VersionHarness()

    monkeypatch.delenv("R1D_EVALUATION_CONTRACT_VERSION", raising=False)
    monkeypatch.delenv("R1D_SOFT_DEADLINE_S", raising=False)

    def _fake_prepare(*args: Any, **kwargs: Any) -> Any:
        return harness.prep

    def _fake_assemble(*args: Any, **kwargs: Any) -> Any:
        return harness.assembly

    def _fake_recovery(**kwargs: Any) -> RecoveryOutcome:
        return RecoveryOutcome(start_step=2, end_step=3, steps=1, failed=False)

    def _fake_capture(**kwargs: Any) -> dict[str, Any]:
        return {"fake_evidence": True}

    def _fake_score(evidence: Any, protocol: Any, **kwargs: Any) -> dict[str, Any]:
        harness.scoring_versions.append(
            kwargs.get("evaluation_contract_version")
        )
        return {
            "status": "failed",
            "evaluation_contract_version": kwargs.get(
                "evaluation_contract_version"
            ),
        }

    monkeypatch.setattr(execution_module, "prepare_episode", _fake_prepare)
    monkeypatch.setattr(execution_module, "assemble_episode", _fake_assemble)
    monkeypatch.setattr(execution_module, "build_result", harness._build)
    monkeypatch.setattr(execution_module, "run_recovery_hold", _fake_recovery)
    monkeypatch.setattr(
        execution_module.evidence_module,
        "capture_evaluation_evidence",
        _fake_capture,
    )
    monkeypatch.setattr(
        execution_module.scoring_module, "evaluate_evidence", _fake_score
    )

    protocol = EvaluationProtocol(
        total_steps=10,
        min_post_contact_steps=0,
        contact_deadline_step=10,
        settle_window_steps=1,
        recovery_hold=True,
    )
    execution_module.run_v12_episode_impl(
        _version_config(robot_id),
        evaluation_protocol=protocol,
    )

    run_metrics = harness.build_kwargs["run_metrics"]
    assert run_metrics["evaluation_contract_version"] == expected_version
    assert harness.scoring_versions == [expected_version]


def test_rm65_run_without_evaluation_protocol_keeps_legacy_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R1-07：RM65 未走评价协议时不写 R1D 合同版本键（旧字段逐字保留）。"""
    from src.sim.episode import execution as execution_module

    harness = _VersionHarness()
    monkeypatch.setattr(execution_module, "prepare_episode", lambda *a, **k: harness.prep)
    monkeypatch.setattr(execution_module, "assemble_episode", lambda *a, **k: harness.assembly)
    monkeypatch.setattr(execution_module, "build_result", harness._build)
    # 非评价分支会进入 post_hit；用空实现替代，避免加载执行环境。
    monkeypatch.setattr(
        execution_module, "run_post_hit", lambda **kwargs: (0, "test_skip")
    )

    execution_module.run_v12_episode_impl(_version_config("rm65"))

    run_metrics = harness.build_kwargs["run_metrics"]
    assert "evaluation_contract_version" not in run_metrics
    assert harness.build_kwargs["evaluation"] is None
    assert harness.build_kwargs["evaluation_evidence"] is None
