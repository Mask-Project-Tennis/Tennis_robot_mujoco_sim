"""S3 评价实现拆分后的兼容契约测试。

覆盖：
1. ``src.sim.episode.evaluation`` facade 只导出父 ``evaluation.py`` 的旧名字，
   且与实现模块同一对象（``is``）与同一签名；
2. facade 不含第二份实现（无函数/类/常量定义），并明确不多导出 S3 新名字；
3. ``assessment.recovery`` 的依赖方向（不 import 反向模块）；
4. ``execution`` 的 stage 顺序（evaluation / unreachable / legacy）；
5. wrapper 一次采集 + 一次评分（recovery → capture → score），legacy/unreachable
   不采集；
6. 恢复保持六类 golden fixture 与父输出逐项一致（父输出字面量内嵌，运行时不读
   ``.workflow``）；
7. 默认注入在 ``run_v12_episode`` 调用时读取（facade 注入语义不变）；
8. ``assessment`` 纯模块 import 无 mujoco 副作用。
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mujoco
import numpy as np
import pytest

import src.sim.episode.assessment.evidence as evidence_module
import src.sim.episode.assessment.records as records_module
import src.sim.episode.assessment.recovery as recovery_module
import src.sim.episode.assessment.scoring as scoring_module
import src.sim.episode.evaluation as evaluation_module
import src.sim.episode.evaluation_protocol as evaluation_protocol_module
import src.sim.episode.execution as execution_module
from src.sim.configuration.types import ResolvedV12Config
from src.sim.episode.assessment.records import RecoveryOutcome
from src.sim.episode.evaluation_protocol import EvaluationProtocol

_ROOT = Path(__file__).resolve().parents[1]
_NQ = 7
_NU = 7

# 父 ``7426776`` 的 evaluation.py 模块级名字（25 名）+ EvaluationProtocol。
# 值实现模块用于 ``is`` 同一性断言；logger 比较底层 Logger 自身。
_FACADE_SOURCES: dict[str, Any] = {
    "EvaluationProtocol": evaluation_protocol_module,
    "logger": recovery_module,
    "EVALUATION_SCHEMA": scoring_module,
    "INDEX_CONVENTION": scoring_module,
    "_NUMERICAL_FAILURE_SOURCE_ORDER": scoring_module,
    "_CONTACT_FLOAT_FIELDS": scoring_module,
    "_require_evaluation_protocol": scoring_module,
    "_native_run_metric_int": scoring_module,
    "_native_run_metric_bool": scoring_module,
    "_native_run_metric_str": scoring_module,
    "_validate_run_metrics": scoring_module,
    "_validate_history_shapes": scoring_module,
    "_event_field": scoring_module,
    "_finite_or_none": scoring_module,
    "_provided_distance": scoring_module,
    "contact_success": scoring_module,
    "RecoveryOutcome": records_module,
    "_hold_control": recovery_module,
    "run_recovery_hold": recovery_module,
    "_as_float_array": scoring_module,
    "_last_window_qdot": scoring_module,
    "_history_has_nonfinite": scoring_module,
    "_contact_events_have_nonfinite": scoring_module,
    "_validate_evaluation_inputs": scoring_module,
    "evaluate_episode": evidence_module,
    "evaluate_unreachable": scoring_module,
}

# S3 新增、只允许从 ``assessment.*`` 导入的名字，不得出现在旧 facade。
_NEW_ASSESSMENT_ONLY_NAMES = (
    "capture_evaluation_evidence",
    "evaluate_evidence",
    "ContactEvidence",
    "EvaluationEvidence",
)

_SIGNATURE_NAMES = (
    "evaluate_episode",
    "contact_success",
    "evaluate_unreachable",
    "run_recovery_hold",
    "_hold_control",
    "_require_evaluation_protocol",
)


def _small_protocol(total_steps: int) -> EvaluationProtocol:
    """构造满足窗口约束的小规模协议（golden 之外的编排测试用）。"""
    return EvaluationProtocol(
        total_steps=total_steps,
        min_post_contact_steps=0,
        contact_deadline_step=0,
        settle_window_steps=1,
    )


# ---------------------------------------------------------------------------
# 父契约快照（R2-04）
# ---------------------------------------------------------------------------

# 父实现 74267764e92ac6a8c5b0407507c7b9576e94ad71 的公共入口调用契约快照。
# 获取方法（只读，不 checkout）：
#   git show 7426776:src/sim/episode/evaluation.py > /tmp/parent_evaluation.py
# 再按参数名/种类/默认值投影（默认值取 ``ast.unparse``）。快照只冻结调用契约，
# 不比较注解：父入口的 prep/assembly 注解为 Any，新实现收窄为具体类型，属于
# 静态类型改进，不改变任何调用要求，也不放宽父契约。
_PARENT_SHA = "74267764e92ac6a8c5b0407507c7b9576e94ad71"

_PARENT_SIGNATURES: dict[str, dict[str, Any]] = {
    "_require_evaluation_protocol": {
        "pos": ["protocol"],
        "defaults": [],
        "kwonly": [],
        "kw_defaults": [],
        "vararg": None,
        "kwarg": None,
    },
    "contact_success": {
        "pos": ["contact_events", "protocol"],
        "defaults": [],
        "kwonly": [],
        "kw_defaults": [],
        "vararg": None,
        "kwarg": None,
    },
    "_hold_control": {
        "pos": [],
        "defaults": [],
        "kwonly": ["prep", "q_ref", "arm_state", "nq", "nu"],
        "kw_defaults": [None, None, None, None, None],
        "vararg": None,
        "kwarg": None,
    },
    "run_recovery_hold": {
        "pos": [],
        "defaults": [],
        "kwonly": ["prep", "assembly", "protocol", "run_metrics", "start_step"],
        "kw_defaults": [None, None, None, None, "None"],
        "vararg": None,
        "kwarg": None,
    },
    "evaluate_episode": {
        "pos": [],
        "defaults": [],
        "kwonly": [
            "prep",
            "assembly",
            "run_metrics",
            "protocol",
            "recovery",
            "wall_time_s",
        ],
        "kw_defaults": [None, None, None, None, None, "None"],
        "vararg": None,
        "kwarg": None,
    },
    "evaluate_unreachable": {
        "pos": ["protocol", "reason"],
        "defaults": ["'ball_unreachable'"],
        "kwonly": [],
        "kw_defaults": [],
        "vararg": None,
        "kwarg": None,
    },
}

# 父快照之后追加的 keyword-only 可选参数（additive 演进）：
# 不新增必需位置参数、默认 None，旧调用方零改动。父快照保持历史原样，测试
# 比较时先从实际契约剥离这些尾部字段再严格对账，同时单独断言它们确实是
# keyword-only 且默认 None——防止把“新增可选参数”误当成放宽父契约。
# evaluate_episode 的两个追加项按**当前签名顺序**登记（本清单只冻结顺序，
# 不表示二者有先后引入历史）：``safety_evidence`` 在前、``face_geom_name``
# 在后，均为 keyword-only、默认 None；顺序或默认值漂移即破坏兼容断言。
_ADDITIVE_KEYWORD_ONLY_EVOLUTIONS: dict[str, tuple[str, ...]] = {
    "evaluate_episode": ("safety_evidence", "face_geom_name"),
    "evaluate_unreachable": ("evaluation_contract_version",),
    # R1-08：恢复保持段增加可选绝对软 deadline 与可注入单调时钟（分别默认
    # None），在物理步/滤波前检查到期；R2-05 再追加协作取消令牌（默认 None）。
    # 均为 keyword-only 尾部参数，旧调用方零改动。
    # R1-fix：恢复保持段追加 timed 契约、共享证据记录器与执行 hooks
    # （均 keyword-only、默认 None，旧调用方零改动）。
    "run_recovery_hold": (
        "deadline_monotonic",
        "clock",
        "cancellation",
        "step_contract",
        "objective_evidence",
        "on_executed_hooks",
        "post_exec_hooks",
    ),
}

# 旧 facade 仍导出的私有 helper 中，父/新输入要求确有差异的清单（R2-04 显式记录）。
# 这些差异是 S3 拆分（评分输入改为只读 EvaluationEvidence）的已知后果，不属于
# 公共入口契约；这里冻结父/新参数名，防止静默漂移或被再次破坏。
_HELPER_INPUT_CONTRACT_DIFFERENCES: dict[str, dict[str, Any]] = {
    "_validate_evaluation_inputs": {
        "parent_params": ("prep", "nq"),
        "current_params": ("evidence", "nq"),
        "note": "父从 prep 读取 dt/限位；新实现从只读 EvaluationEvidence 读取",
    },
    "_validate_history_shapes": {
        "parent_params": ("sim_component", "nq", "nu"),
        "current_params": ("evidence", "nq", "nu"),
        "note": "父从 sim_component 读取六类 history；新实现从 EvaluationEvidence 读取",
    },
}


def _signature_contract(func: Any) -> dict[str, Any]:
    """把函数签名投影成与父快照同形的调用契约（忽略注解与别名）。"""
    params = list(inspect.signature(func).parameters.values())
    positional = [
        parameter
        for parameter in params
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    keyword_only = [
        parameter
        for parameter in params
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    ]
    varargs = [
        parameter
        for parameter in params
        if parameter.kind is inspect.Parameter.VAR_POSITIONAL
    ]
    varkw = [
        parameter
        for parameter in params
        if parameter.kind is inspect.Parameter.VAR_KEYWORD
    ]
    return {
        "pos": [parameter.name for parameter in positional],
        "defaults": [
            repr(parameter.default)
            for parameter in positional
            if parameter.default is not inspect.Parameter.empty
        ],
        "kwonly": [parameter.name for parameter in keyword_only],
        "kw_defaults": [
            None
            if parameter.default is inspect.Parameter.empty
            else repr(parameter.default)
            for parameter in keyword_only
        ],
        "vararg": varargs[0].name if varargs else None,
        "kwarg": varkw[0].name if varkw else None,
    }


# ---------------------------------------------------------------------------
# 1) facade 导出面与同一性
# ---------------------------------------------------------------------------


def test_facade_exports_are_same_objects() -> None:
    """facade 的每个旧名字都与实现模块同名对象 ``is`` 同一。"""
    for name, source_module in _FACADE_SOURCES.items():
        facade_obj = getattr(evaluation_module, name)
        if name == "logger":
            assert facade_obj is recovery_module._LOGGER
            assert facade_obj is logging.getLogger("src.sim.episode.evaluation")
            continue
        source_obj = getattr(source_module, name)
        assert facade_obj is source_obj, f"{name} 不是同一对象"
        if inspect.isfunction(source_obj) or inspect.isclass(source_obj):
            assert facade_obj.__module__ == source_obj.__module__, name

    # 模块级名字集合精确等于旧导出面（``annotations`` 是 from __future__ 的
    # 模块级副产物，父模块同样存在，不属于导出面）。
    actual = {name for name in vars(evaluation_module) if not name.startswith("__")}
    assert actual == set(_FACADE_SOURCES) | {"annotations"}
    assert not hasattr(evaluation_module, "__all__")

    # 签名不自证：旧入口调用契约由 ``test_facade_signatures_match_parent_contract``
    # 对照父 7426776 固定快照逐项验证（同一对象比对不能证明与父兼容）。

    # 历史 logger 名不变（caplog 契约）。
    assert evaluation_module.logger.name == "src.sim.episode.evaluation"
    assert recovery_module.logger is recovery_module._LOGGER


def test_facade_does_not_export_new_assessment_names() -> None:
    """facade 只服务旧路径，不扩大公开面：S3 新名字不得转发。"""
    for name in _NEW_ASSESSMENT_ONLY_NAMES:
        assert not hasattr(evaluation_module, name), f"facade 不应导出 {name}"
        # 新名字在实现模块中确实存在，说明这是“故意不转发”而非漏实现。
        owner = (
            evidence_module
            if name in ("capture_evaluation_evidence", "evaluate_episode")
            else scoring_module
            if name == "evaluate_evidence"
            else records_module
        )
        assert hasattr(owner, name), name
    # 旧 facade 仍然只从 assessment 实现模块取对象，无本地副本。
    assert evaluation_module.evaluate_episode is evidence_module.evaluate_episode


def test_facade_signatures_match_parent_contract() -> None:
    """R2-04：旧公共入口契约对照父 7426776 固定快照，不对同一对象自证。

    快照只比较调用契约（参数名/种类/默认值）：父入口的 ``prep``/``assembly``
    注解是 ``Any``，新实现收窄为具体类型；这是静态类型改进，不改变调用要求，
    因此不纳入兼容性比较项。父/新私有 helper 的输入差异见
    ``_HELPER_INPUT_CONTRACT_DIFFERENCES``。
    """
    for name, expected in _PARENT_SIGNATURES.items():
        facade_fn = getattr(evaluation_module, name)
        source_fn = getattr(_FACADE_SOURCES[name], name)
        # facade 仍必须是同一对象转发（反 wrapper），但兼容性证据来自父快照。
        assert facade_fn is source_fn, name
        actual = _signature_contract(facade_fn)
        additive = _ADDITIVE_KEYWORD_ONLY_EVOLUTIONS.get(name, ())
        if additive:
            # 追加参数必须是 keyword-only、默认 None，且位于签名尾部。
            parameters = inspect.signature(facade_fn).parameters
            for added in additive:
                assert added in parameters, (name, added)
                parameter = parameters[added]
                assert parameter.kind is inspect.Parameter.KEYWORD_ONLY, (
                    name,
                    added,
                )
                assert parameter.default is None, (name, added)
            assert actual["kwonly"][-len(additive) :] == list(additive), (
                name,
                actual["kwonly"],
            )
            # 剥离 additive 尾部字段后逐项对照父契约。
            actual = {
                **actual,
                "kwonly": actual["kwonly"][: -len(additive)],
                "kw_defaults": actual["kw_defaults"][: -len(additive)],
            }
        assert actual == expected, (
            f"{name} 调用契约偏离父 {_PARENT_SHA}：{actual} != {expected}"
        )


def test_exported_helper_input_contract_differences_are_recorded() -> None:
    """R2-04：旧导出 helper 的父/新输入要求差异必须显式记录且与现状一致。"""
    for name, record in _HELPER_INPUT_CONTRACT_DIFFERENCES.items():
        func = getattr(evaluation_module, name)
        current_params = tuple(inspect.signature(func).parameters)
        assert current_params == record["current_params"], (
            f"{name} 输入要求已漂移：{current_params} != {record['current_params']}"
        )
        # 差异是真实的（父/新不同），且必须写明原因。
        assert record["parent_params"] != record["current_params"], name
        assert record["note"], name
        assert _FACADE_SOURCES[name] is scoring_module, name


# ---------------------------------------------------------------------------
# 2) 无第二份实现 / 依赖方向
# ---------------------------------------------------------------------------


# execution 中不得复活的本地实现/旧入口（AST 判定，不依赖源码排版）。
_EXECUTION_LOCAL_NAMES = (
    "evaluate_episode",
    "contact_success",
    "evaluate_unreachable",
    "run_recovery_hold",
    "capture_evaluation_evidence",
    "evaluate_evidence",
)


def _imported_symbols(tree: ast.AST) -> set[tuple[str, str]]:
    """收集 ``from module import name`` 的全部符号（含函数内 import）。"""
    symbols: set[tuple[str, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            for imported in node.names:
                symbols.add((node.module, imported.name))
    return symbols


def _assessment_import_surface(source: str) -> list[str]:
    """返回从 assessment 包导入的符号（module.name），与 import 排版无关。"""
    return sorted(
        f"{module}.{name}"
        for module, name in _imported_symbols(ast.parse(source))
        if module.startswith("src.sim.episode.assessment")
    )


def _execution_import_violations(source: str) -> list[str]:
    """返回 execution 结构违规项：旧 facade 依赖 / 旧评分入口 / 本地重复实现。"""
    tree = ast.parse(source)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "src.sim.episode.evaluation":
            violations.append("from src.sim.episode.evaluation import ...")
        if isinstance(node, ast.Import):
            for imported in node.names:
                if imported.name == "src.sim.episode.evaluation":
                    violations.append("import src.sim.episode.evaluation")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name in _EXECUTION_LOCAL_NAMES
        ):
            violations.append(f"def {node.name}")
    symbols = _imported_symbols(tree)
    for module, name in (
        ("src.sim.episode.assessment.evidence", "evaluate_episode"),
        ("src.sim.episode.assessment.scoring", "evaluate_evidence"),
    ):
        if (module, name) in symbols:
            violations.append(f"from {module} import {name}")
    return violations


def test_no_duplicate_implementations() -> None:
    """facade 只有 import 转发；execution 只从新实现模块 import（AST 检查）。"""
    facade_source = (_ROOT / "src/sim/episode/evaluation.py").read_text(encoding="utf-8")
    facade_tree = ast.parse(facade_source)
    for node in facade_tree.body:
        assert not isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ), ast.dump(node)
        assert not isinstance(node, (ast.Assign, ast.AnnAssign)), ast.dump(node)

    execution_source = (_ROOT / "src/sim/episode/execution.py").read_text(
        encoding="utf-8"
    )
    assert _execution_import_violations(execution_source) == []
    tree = ast.parse(execution_source)
    symbols = _imported_symbols(tree)
    required = {
        # 采集/评分必须以模块属性调用（E2d 合同 D：单次捕获→同对象评分；
        # 模块属性延迟解析，便于替换 assessment 入口做契约测试）。
        ("src.sim.episode.assessment", "evidence"),
        ("src.sim.episode.assessment", "scoring"),
        ("src.sim.episode.assessment.recovery", "run_recovery_hold"),
        ("src.sim.episode.assessment.scoring", "evaluate_unreachable"),
        ("src.sim.episode.evaluation_protocol", "EvaluationProtocol"),
    }
    assert required <= symbols, required - symbols
    # 旧接缝不得复活：评分入口只能经模块属性延迟解析，避免双份入口破坏
    # “单次捕获 / 同一对象评分”契约。
    assert ("src.sim.episode.assessment.evidence", "evaluate_episode") not in symbols
    assert ("src.sim.episode.assessment.scoring", "evaluate_evidence") not in symbols
    calls = {
        (node.func.value.id, node.func.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
    }
    assert ("evidence_module", "capture_evaluation_evidence") in calls
    assert ("scoring_module", "evaluate_evidence") in calls


def test_execution_import_structure_is_ast_based() -> None:
    """R2-05：结构检查不绑定单行 import 排版，负例由 AST/对象身份拒绝。"""
    single_line = "from src.sim.episode.assessment import evidence as evidence_module\n"
    parenthesized = (
        "from src.sim.episode.assessment import (\n"
        "    evidence as evidence_module,\n"
        "    scoring as scoring_module,\n"
        ")\n"
    )
    # 两种等价排版都必须通过（源码子串匹配只认其中一种）。
    assert _execution_import_violations(single_line) == []
    assert _execution_import_violations(parenthesized) == []
    assert _assessment_import_surface(single_line) == [
        "src.sim.episode.assessment.evidence"
    ]
    assert _assessment_import_surface(parenthesized) == [
        "src.sim.episode.assessment.evidence",
        "src.sim.episode.assessment.scoring",
    ]
    # 负例：旧 facade 依赖（任意排版/函数内 import 都要被 AST 检出）。
    assert _execution_import_violations(
        "from src.sim.episode.evaluation import evaluate_episode\n"
    )
    assert _execution_import_violations(
        "def helper():\n    from src.sim.episode.evaluation import contact_success\n"
    )
    # 负例：反向 facade 会复制实现（本地 def）以及旧评分入口直连。
    assert _execution_import_violations("def run_recovery_hold():\n    pass\n")
    assert _execution_import_violations(
        "from src.sim.episode.assessment.scoring import evaluate_evidence as evaluate_evidence\n"
    )


def test_recovery_module_dependency_direction() -> None:
    """recovery 只依赖标准库/numpy/mujoco/run_control/step_context/records/scoring/protocol。"""
    source = (_ROOT / "src/sim/episode/assessment/recovery.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
        elif isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
    banned_prefixes = (
        "src.sim.episode.assessment.evidence",
        "src.sim.episode.execution",
        "src.sim.episode.preparation",
        "src.sim.episode.assembly",
        "src.sim.episode.post_hit",
        "src.sim.episode.results",
    )
    for module_name in imported_modules:
        for banned in banned_prefixes:
            assert not module_name.startswith(banned), module_name
    assert imported_modules <= {
        "__future__",
        "logging",
        "collections.abc",
        "typing",
        "time",  # R1-08：恢复保持段软 deadline 使用 time.monotonic 注入时钟
        "mujoco",
        "numpy",
        # R2-04/R2-05：恢复保持段复用共享协作原语（deadline/取消判定），
        # 属于 ilqt 基础层，不反向依赖 sim/episode 编排模块。
        "src.ilqt.run_control",
        # R2-04：恢复段 hooks 合同与 WAIT/ACTIVE 一致，使用共享 StepContext
        # （纯 dataclass 基础层，无 episode 反向依赖）。
        "src.ilqt.step_context",
        "src.sim.episode.assessment.records",
        "src.sim.episode.assessment.scoring",
        "src.sim.episode.evaluation_protocol",
    }
    # RecoveryOutcome 与门禁函数都是借用实现模块唯一对象。
    assert recovery_module.RecoveryOutcome is records_module.RecoveryOutcome
    assert (
        recovery_module._require_evaluation_protocol
        is scoring_module._require_evaluation_protocol
    )


# ---------------------------------------------------------------------------
# 3) execution 编排 stage 顺序
# ---------------------------------------------------------------------------

_HIT_INFO: dict[str, Any] = {"fake": "hit-info"}


def _resolved_config_stub() -> ResolvedV12Config:
    """绕过 dataclass ``__init__`` 构造实例（impl 只做 isinstance 检查）。"""
    return object.__new__(ResolvedV12Config)  # type: ignore[return-value]


def _fake_prep(
    *,
    hit_info: Any = _HIT_INFO,
    first_plan_flight_value: bool = False,
    total_steps: int = 3,
) -> SimpleNamespace:
    execution = SimpleNamespace(
        NQ=_NQ,
        NU=_NU,
        get_arm_state=lambda: np.zeros(2 * _NQ, dtype=np.float64),
    )
    return SimpleNamespace(
        first_plan_flight_value=first_plan_flight_value,
        hit_info=hit_info,
        total_steps=total_steps,
        limits=SimpleNamespace(terminal_exempt_steps=20),
        execution=execution,
        physics_snapshot={"fake": "physics-snapshot"},
        dt=0.005,
        bundle=SimpleNamespace(hold_kp=None, hold_kd=None),
        is_position_mode=True,
    )


_DEFAULT_RUN_METRICS: dict[str, Any] = {
    "total_steps": 3,
    "safe_steps": 3,
    "mpc_done": True,
    "stop_reason": "mpc_done",
    "unsafe": False,
}


def _fake_assembly(
    *, run_metrics: dict[str, Any] | None = None, captured: dict[str, Any] | None = None
) -> SimpleNamespace:
    metrics = dict(_DEFAULT_RUN_METRICS if run_metrics is None else run_metrics)

    def fake_run(**kwargs: Any) -> dict[str, Any]:
        if captured is not None:
            captured["run_kwargs"] = kwargs
        return metrics

    return SimpleNamespace(
        runner=SimpleNamespace(run=fake_run),
        safety=SimpleNamespace(last_stop_reason=None),
        sim_component=SimpleNamespace(),
    )


def _install_execution_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    prep: SimpleNamespace,
    assembly: SimpleNamespace,
    events: list[str],
    captured: dict[str, Any],
) -> None:
    """替换 execution 的 prepare/assemble/post_hit/result 边界，保留编排。"""

    def fake_prepare(config: ResolvedV12Config, **kwargs: Any) -> SimpleNamespace:
        events.append("prepare")
        captured["prepare_config"] = config
        captured["prepare_kwargs"] = kwargs
        return prep

    def fake_assemble(prep_arg: Any, **kwargs: Any) -> SimpleNamespace:
        events.append("assemble")
        assert prep_arg is prep
        captured["assemble_kwargs"] = kwargs
        return assembly

    def fake_post_hit(**kwargs: Any) -> tuple[int, str | None]:
        events.append("post_hit")
        captured["post_hit_kwargs"] = kwargs
        return 2, "fake_legacy_reason"

    def fake_build_result(**kwargs: Any) -> SimpleNamespace:
        captured["build_result"] = kwargs
        return SimpleNamespace(kind="built")

    def fake_build_unreachable(prep_arg: Any, **kwargs: Any) -> SimpleNamespace:
        events.append("unreachable_result")
        captured["build_unreachable"] = kwargs
        return SimpleNamespace(kind="unreachable")

    monkeypatch.setattr(execution_module, "prepare_episode", fake_prepare)
    monkeypatch.setattr(execution_module, "assemble_episode", fake_assemble)
    monkeypatch.setattr(execution_module, "run_post_hit", fake_post_hit)
    monkeypatch.setattr(execution_module, "build_result", fake_build_result)
    monkeypatch.setattr(
        execution_module, "build_unreachable_result", fake_build_unreachable
    )


def _install_stage_spies(
    monkeypatch: pytest.MonkeyPatch, events: list[str], captured: dict[str, Any]
) -> None:
    """替换恢复/采集/评分边界：捕获一次证据，评分拿到同一对象。

    E2d 合同 D 把旧 ``evaluate_episode`` 接缝拆成
    ``capture_evaluation_evidence`` + ``evaluate_evidence``；execution 通过
    ``assessment.evidence`` / ``assessment.scoring`` 模块属性调用，因此这里
    patch 模块属性而非 execution 模块的直接名字。
    """

    def fake_recovery(**kwargs: Any) -> RecoveryOutcome:
        events.append("recovery")
        captured["recovery_kwargs"] = kwargs
        outcome = RecoveryOutcome(start_step=0, end_step=0, steps=0, failed=False)
        captured["recovery_outcome"] = outcome
        return outcome

    def fake_capture(**kwargs: Any) -> object:
        events.append("capture")
        captured["capture_kwargs"] = kwargs
        evidence = SimpleNamespace(kind="spy_evidence")
        captured["evidence"] = evidence
        return evidence

    def fake_score(evidence: Any, protocol: Any, **kwargs: Any) -> dict[str, Any]:
        events.append("score")
        captured["score_args"] = (evidence, protocol)
        captured["score_kwargs"] = kwargs
        return {"schema": "spy_evaluation"}

    def fake_unreachable(*args: Any, **kwargs: Any) -> dict[str, Any]:
        events.append("unreachable_eval")
        captured["unreachable_args"] = (args, kwargs)
        return {"schema": "spy_unreachable"}

    monkeypatch.setattr(execution_module, "run_recovery_hold", fake_recovery)
    monkeypatch.setattr(
        evidence_module, "capture_evaluation_evidence", fake_capture
    )
    monkeypatch.setattr(scoring_module, "evaluate_evidence", fake_score)
    monkeypatch.setattr(execution_module, "evaluate_unreachable", fake_unreachable)


def test_execution_stage_order_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluation: recovery→evaluate；unreachable: 只纯评分；legacy: 都不调。"""
    # --- evaluation 模式 ---
    events: list[str] = []
    captured: dict[str, Any] = {}
    prep = _fake_prep(total_steps=3)
    assembly = _fake_assembly(captured=captured)
    _install_execution_stubs(
        monkeypatch, prep=prep, assembly=assembly, events=events, captured=captured
    )
    _install_stage_spies(monkeypatch, events, captured)
    protocol = _small_protocol(5)
    result = execution_module.run_v12_episode_impl(
        _resolved_config_stub(), evaluation_protocol=protocol
    )
    assert result.kind == "built"
    # 阶段顺序：恢复保持 → 采集一次证据 → 对同一对象评分一次。
    assert events == ["prepare", "assemble", "recovery", "capture", "score"]
    assert captured["run_kwargs"]["max_steps"] == 3  # min(prep 3, protocol 5)
    assert assembly.safety.k_hit_remaining == 99
    assert captured["recovery_kwargs"]["protocol"] is protocol
    assert captured["recovery_kwargs"]["run_metrics"] is not None
    capture_kwargs = captured["capture_kwargs"]
    assert capture_kwargs["recovery"] is captured["recovery_outcome"]
    assert capture_kwargs["run_metrics"] is not None
    assert capture_kwargs["prep"] is prep
    assert capture_kwargs["assembly"] is assembly
    assert capture_kwargs["wall_time_s"] >= 0.0
    assert captured["score_args"] == (captured["evidence"], protocol)
    # B5/S12：评分合同版本显式传入（默认 v3）；采集透传 fake 装配缺失的
    # 权威拍面 geom 名（None，评分层据此 fail-closed）。
    assert captured["score_kwargs"] == {
        "evaluation_contract_version": scoring_module.EVALUATION_CONTRACT_VERSION_V3
    }
    assert capture_kwargs["face_geom_name"] is None
    build_kwargs = captured["build_result"]
    assert build_kwargs["evaluation"] == {"schema": "spy_evaluation"}
    assert build_kwargs["evaluation_evidence"] is captured["evidence"]
    assert build_kwargs["post_hit_steps"] == 0
    assert build_kwargs["post_hit_skipped_reason"] == "evaluation_protocol"
    assert build_kwargs["physics_snapshot"] is prep.physics_snapshot

    # --- unreachable 早退（hit_info=None）：只 evaluate_unreachable ---
    events = []
    captured = {}
    prep = _fake_prep(hit_info=None, total_steps=3)
    assembly = _fake_assembly(captured=captured)
    _install_execution_stubs(
        monkeypatch, prep=prep, assembly=assembly, events=events, captured=captured
    )
    _install_stage_spies(monkeypatch, events, captured)
    result = execution_module.run_v12_episode_impl(
        _resolved_config_stub(), evaluation_protocol=protocol
    )
    assert result.kind == "unreachable"
    assert events == ["prepare", "unreachable_eval", "unreachable_result"]
    assert captured["unreachable_args"][1] == {
        "evaluation_contract_version": scoring_module.EVALUATION_CONTRACT_VERSION_V3
    }
    assert captured["build_unreachable"]["evaluation"] == {"schema": "spy_unreachable"}
    assert captured["build_unreachable"]["physics_snapshot"] is prep.physics_snapshot

    # --- legacy（无协议）：post_hit，不调 recovery/evaluate ---
    events = []
    captured = {}
    prep = _fake_prep(total_steps=3)
    assembly = _fake_assembly(captured=captured)
    _install_execution_stubs(
        monkeypatch, prep=prep, assembly=assembly, events=events, captured=captured
    )
    _install_stage_spies(monkeypatch, events, captured)
    result = execution_module.run_v12_episode_impl(_resolved_config_stub())
    assert result.kind == "built"
    assert events == ["prepare", "assemble", "post_hit"]
    assert captured["run_kwargs"]["max_steps"] == 3
    build_kwargs = captured["build_result"]
    assert build_kwargs["evaluation"] is None
    assert build_kwargs["post_hit_steps"] == 2
    assert build_kwargs["post_hit_skipped_reason"] == "fake_legacy_reason"
    assert "recovery" not in events
    assert "capture" not in events and "score" not in events

    # --- first_plan_flight=True + 协议：仍在 prepare 后立即拒绝 ---
    events = []
    captured = {}
    prep = _fake_prep(first_plan_flight_value=True, total_steps=3)
    assembly = _fake_assembly(captured=captured)
    _install_execution_stubs(
        monkeypatch, prep=prep, assembly=assembly, events=events, captured=captured
    )
    _install_stage_spies(monkeypatch, events, captured)
    with pytest.raises(ValueError, match="first_plan_flight"):
        execution_module.run_v12_episode_impl(
            _resolved_config_stub(), evaluation_protocol=protocol
        )
    assert events == ["prepare"]


# ---------------------------------------------------------------------------
# 3b) 评价合同版本解析与 k_hit 接线（B5/S12 D-002 / S12-tests）
# ---------------------------------------------------------------------------


def _protocol_with_k_hit(*, total_steps: int = 5, k_hit_remaining: int = 99) -> EvaluationProtocol:
    """构造小规模协议并显式指定 ``k_hit_remaining``（D-002 接线用）。"""
    return EvaluationProtocol(
        total_steps=total_steps,
        min_post_contact_steps=0,
        contact_deadline_step=0,
        settle_window_steps=1,
        k_hit_remaining=k_hit_remaining,
    )


def _run_evaluation_stage(
    monkeypatch: pytest.MonkeyPatch,
    protocol: EvaluationProtocol,
    *,
    prep: SimpleNamespace | None = None,
    assembly: SimpleNamespace | None = None,
    register_spies: bool = True,
) -> tuple[dict[str, Any], list[str]]:
    """用 fake prep/assembly 跑一次评价分支，返回捕获字典与事件序列。"""
    events: list[str] = []
    captured: dict[str, Any] = {}
    prep_obj = _fake_prep(total_steps=3) if prep is None else prep
    assembly_obj = (
        _fake_assembly(captured=captured) if assembly is None else assembly
    )
    _install_execution_stubs(
        monkeypatch,
        prep=prep_obj,
        assembly=assembly_obj,
        events=events,
        captured=captured,
    )
    if register_spies:
        _install_stage_spies(monkeypatch, events, captured)
    execution_module.run_v12_episode_impl(
        _resolved_config_stub(), evaluation_protocol=protocol
    )
    return captured, events


def test_execution_wires_protocol_k_hit_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """D-002：``protocol.k_hit_remaining`` 真实写入安全预算（不再被 99 掩盖）。"""
    protocol = _protocol_with_k_hit(total_steps=5, k_hit_remaining=120)
    captured: dict[str, Any] = {}
    assembly = _fake_assembly(captured=captured)
    prep = _fake_prep(total_steps=3)  # terminal_exempt_steps=20
    _run_evaluation_stage(
        monkeypatch, protocol, prep=prep, assembly=assembly
    )
    assert assembly.safety.k_hit_remaining == 120
    assert captured["run_kwargs"]["max_steps"] == 3


def test_execution_default_k_hit_remaining_stays_99(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """协议默认 ``k_hit_remaining=99`` 时行为与历史一致（默认 99 保持）。"""
    protocol = _small_protocol(5)
    assert protocol.k_hit_remaining == 99
    captured: dict[str, Any] = {}
    assembly = _fake_assembly(captured=captured)
    _run_evaluation_stage(monkeypatch, protocol, assembly=assembly)
    assert assembly.safety.k_hit_remaining == 99


@pytest.mark.parametrize("k_hit_remaining", [20, 19, 1])
def test_execution_rejects_k_hit_not_above_terminal_exempt(
    monkeypatch: pytest.MonkeyPatch, k_hit_remaining: int
) -> None:
    """D-002：``k_hit_remaining <= terminal_exempt_steps`` 必须抛 ValueError。"""
    protocol = _protocol_with_k_hit(total_steps=5, k_hit_remaining=k_hit_remaining)
    captured: dict[str, Any] = {}
    assembly = _fake_assembly(captured=captured)
    prep = _fake_prep(total_steps=3)  # terminal_exempt_steps=20
    events: list[str] = []
    _install_execution_stubs(
        monkeypatch, prep=prep, assembly=assembly, events=events, captured=captured
    )
    _install_stage_spies(monkeypatch, events, captured)
    with pytest.raises(ValueError) as excinfo:
        execution_module.run_v12_episode_impl(
            _resolved_config_stub(), evaluation_protocol=protocol
        )
    message = str(excinfo.value)
    assert "k_hit_remaining" in message
    assert "terminal_exempt_steps" in message
    assert str(k_hit_remaining) in message
    assert "20" in message
    # 拒绝发生在 runner.run 之前：不产生恢复/采集/评分阶段，也不跑回合。
    assert events == ["prepare", "assemble"]
    assert "run_kwargs" not in captured


def test_execution_evaluation_contract_version_defaults_to_v3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未设置环境变量时评价路径默认 v3，并显式传给评分层/写入 metrics。"""
    monkeypatch.delenv("R1D_EVALUATION_CONTRACT_VERSION", raising=False)
    protocol = _small_protocol(5)
    captured, events = _run_evaluation_stage(monkeypatch, protocol)
    assert events == ["prepare", "assemble", "recovery", "capture", "score"]
    assert captured["score_kwargs"] == {
        "evaluation_contract_version": scoring_module.EVALUATION_CONTRACT_VERSION_V3
    }
    assert (
        captured["build_result"]["run_metrics"]["evaluation_contract_version"]
        == scoring_module.EVALUATION_CONTRACT_VERSION_V3
    )


@pytest.mark.parametrize(
    "version",
    [
        "legacy_v1",
        "r1d_execution_safety_v2",
        "r1d_protocol_scoring_v3",
    ],
)
def test_execution_env_contract_version_override(
    monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    """``R1D_EVALUATION_CONTRACT_VERSION`` 白名单值显式覆盖默认 v3。"""
    monkeypatch.setenv("R1D_EVALUATION_CONTRACT_VERSION", version)
    captured, _events = _run_evaluation_stage(monkeypatch, _small_protocol(5))
    assert captured["score_kwargs"] == {"evaluation_contract_version": version}
    assert (
        captured["build_result"]["run_metrics"]["evaluation_contract_version"]
        == version
    )


@pytest.mark.parametrize("raw", ["", "   "])
def test_execution_blank_env_contract_version_uses_default(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    """环境变量为空/纯空白时回退默认 v3（不当作显式值）。"""
    monkeypatch.setenv("R1D_EVALUATION_CONTRACT_VERSION", raw)
    captured, _events = _run_evaluation_stage(monkeypatch, _small_protocol(5))
    assert captured["score_kwargs"] == {
        "evaluation_contract_version": scoring_module.EVALUATION_CONTRACT_VERSION_V3
    }


def test_execution_invalid_env_contract_version_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """环境变量取值不在白名单→ValueError（不静默回退默认）。"""
    monkeypatch.setenv("R1D_EVALUATION_CONTRACT_VERSION", "r1d_bogus_v9")
    events: list[str] = []
    captured: dict[str, Any] = {}
    _install_execution_stubs(
        monkeypatch,
        prep=_fake_prep(total_steps=3),
        assembly=_fake_assembly(captured=captured),
        events=events,
        captured=captured,
    )
    _install_stage_spies(monkeypatch, events, captured)
    with pytest.raises(ValueError) as excinfo:
        execution_module.run_v12_episode_impl(
            _resolved_config_stub(), evaluation_protocol=_small_protocol(5)
        )
    message = str(excinfo.value)
    assert "R1D_EVALUATION_CONTRACT_VERSION" in message
    assert "r1d_bogus_v9" in message
    assert "r1d_protocol_scoring_v3" in message
    # 非法版本在 prepare 之前失败（不留半初始化执行状态）。
    assert events == []


def test_execution_legacy_path_ignores_contract_version_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """无评价协议（legacy 路径）不解析版本环境变量，非法值也不影响。"""
    monkeypatch.setenv("R1D_EVALUATION_CONTRACT_VERSION", "r1d_bogus_v9")
    events: list[str] = []
    captured: dict[str, Any] = {}
    assembly = _fake_assembly(captured=captured)
    _install_execution_stubs(
        monkeypatch,
        prep=_fake_prep(total_steps=3),
        assembly=assembly,
        events=events,
        captured=captured,
    )
    _install_stage_spies(monkeypatch, events, captured)
    result = execution_module.run_v12_episode_impl(_resolved_config_stub())
    assert result.kind == "built"
    assert events == ["prepare", "assemble", "post_hit"]
    assert "score" not in events and "capture" not in events


def test_execution_passes_authoritative_face_geom_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """采集层透传装配的权威拍面 geom 名 ``contact_face_geom_name``。"""
    protocol = _small_protocol(5)
    assembly = _fake_assembly(captured={})
    assembly.contact_face_geom_name = "r_racket_face"
    captured, _events = _run_evaluation_stage(
        monkeypatch, protocol, assembly=assembly
    )
    assert captured["capture_kwargs"]["face_geom_name"] == "r_racket_face"


def test_execution_unreachable_contract_version_default_v3(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """不可达早退也显式传版本（默认 v3），并在 metrics 记录版本。"""
    monkeypatch.delenv("R1D_EVALUATION_CONTRACT_VERSION", raising=False)
    events: list[str] = []
    captured: dict[str, Any] = {}
    _install_execution_stubs(
        monkeypatch,
        prep=_fake_prep(hit_info=None, total_steps=3),
        assembly=_fake_assembly(captured=captured),
        events=events,
        captured=captured,
    )
    _install_stage_spies(monkeypatch, events, captured)
    execution_module.run_v12_episode_impl(
        _resolved_config_stub(), evaluation_protocol=_small_protocol(5)
    )
    assert events == ["prepare", "unreachable_eval", "unreachable_result"]
    assert captured["unreachable_args"][1] == {
        "evaluation_contract_version": scoring_module.EVALUATION_CONTRACT_VERSION_V3
    }


# ---------------------------------------------------------------------------
# 4) wrapper：一次采集 + 一次评分
# ---------------------------------------------------------------------------


def test_wrapper_capture_score_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """evaluation 路径 recovery→capture→score 各一次；legacy/unreachable 不采集。"""
    protocol = _small_protocol(10)
    sentinel_recovery = RecoveryOutcome(
        start_step=10, end_step=10, steps=0, failed=False
    )
    sentinel_evidence = object()
    sentinel_payload = {"schema": "spy_evaluation_payload"}

    events: list[str] = []
    captured: dict[str, Any] = {}
    prep = _fake_prep(total_steps=10)
    assembly = _fake_assembly(
        run_metrics={
            "total_steps": 10,
            "safe_steps": 10,
            "mpc_done": True,
            "stop_reason": "mpc_done",
            "unsafe": False,
        },
        captured=captured,
    )
    _install_execution_stubs(
        monkeypatch, prep=prep, assembly=assembly, events=events, captured=captured
    )

    def recovery_spy(**kwargs: Any) -> RecoveryOutcome:
        events.append("recovery")
        captured["recovery_kwargs"] = kwargs
        return sentinel_recovery

    def capture_spy(**kwargs: Any) -> object:
        events.append("capture")
        captured["capture_kwargs"] = kwargs
        return sentinel_evidence

    def score_spy(
        evidence: object, protocol_arg: EvaluationProtocol, **kwargs: Any
    ) -> dict[str, Any]:
        events.append("score")
        captured["score_args"] = (evidence, protocol_arg)
        captured["score_kwargs"] = kwargs
        return sentinel_payload

    monkeypatch.setattr(execution_module, "run_recovery_hold", recovery_spy)
    monkeypatch.setattr(evidence_module, "capture_evaluation_evidence", capture_spy)
    monkeypatch.setattr(scoring_module, "evaluate_evidence", score_spy)

    result = execution_module.run_v12_episode_impl(
        _resolved_config_stub(), evaluation_protocol=protocol
    )
    assert result.kind == "built"
    assert events == ["prepare", "assemble", "recovery", "capture", "score"]
    assert events.count("capture") == 1 and events.count("score") == 1
    assert captured["capture_kwargs"]["recovery"] is sentinel_recovery
    assert captured["capture_kwargs"]["prep"] is prep
    assert captured["capture_kwargs"]["assembly"] is assembly
    # B3/S8：单源安全证据透传——采集层新增可选 ``safety_evidence`` keyword
    # （本用例 fake assembly 无 contact_observer，故透传 None，不伪造证据）。
    # B5/S12：采集层新增可选 ``face_geom_name`` keyword（透传权威拍面 geom 名）。
    assert set(captured["capture_kwargs"]) == {
        "prep",
        "assembly",
        "run_metrics",
        "recovery",
        "wall_time_s",
        "safety_evidence",
        "face_geom_name",
    }
    assert captured["capture_kwargs"]["safety_evidence"] is None
    assert captured["capture_kwargs"]["face_geom_name"] is None
    assert captured["build_result"]["safety_evidence"] is None
    assert captured["score_args"][0] is sentinel_evidence
    assert captured["score_args"][1] is protocol
    assert captured["score_kwargs"] == {
        "evaluation_contract_version": scoring_module.EVALUATION_CONTRACT_VERSION_V3
    }
    assert captured["build_result"]["evaluation"] is sentinel_payload

    # --- legacy：不采集、不评分 ---
    events = []
    captured = {}
    _install_execution_stubs(
        monkeypatch,
        prep=_fake_prep(total_steps=10),
        assembly=_fake_assembly(captured=captured),
        events=events,
        captured=captured,
    )
    execution_module.run_v12_episode_impl(_resolved_config_stub())
    assert "capture" not in events and "score" not in events

    # --- unreachable：只 evaluate_unreachable，不采集、不评分 ---
    events = []
    captured = {}
    _install_execution_stubs(
        monkeypatch,
        prep=_fake_prep(hit_info=None, total_steps=10),
        assembly=_fake_assembly(captured=captured),
        events=events,
        captured=captured,
    )

    def unreachable_spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        events.append("unreachable")
        return {"schema": "unreachable"}

    monkeypatch.setattr(execution_module, "evaluate_unreachable", unreachable_spy)
    execution_module.run_v12_episode_impl(
        _resolved_config_stub(), evaluation_protocol=protocol
    )
    assert events.count("unreachable") == 1
    assert "capture" not in events and "score" not in events


# ---------------------------------------------------------------------------
# 5) 恢复保持 golden fixture（父输出字面量内嵌）
# ---------------------------------------------------------------------------

_GOLDEN_JSON: str = r'''
{"hold_control_position":{"assembly":{"mpc_ball_unreachable":false,"safety_reject_at_filter_call":null,"safety_reject_reason":"tcp_speed","sim_execute_fail_at_call":null},"dt":0.005,"hold_kd":null,"hold_kp":null,"mode":"position","output":{"exception_message":null,"exception_type":null,"execute_calls":2,"executed_controls":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0],[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]],"filter_calls":2,"filter_inputs":[{"arm_state":[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]},{"arm_state":[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]}],"outcome_returned":true,"raised":false,"recovery_outcome":{"end_step":5,"failed":false,"failure_reason":null,"numerical_failure":false,"safety_stop_reason":null,"start_step":3,"steps":2}},"position_mode":true,"protocol":{"contact_deadline_step":0,"contact_min_face_speed_m_s":0.3,"k_hit_remaining":99,"legacy_post_hit_hold_steps":20,"min_post_contact_steps":0,"protocol_version":"v1","qdot_limit_rad_s":0.5,"qdot_ratio_limit":0.1,"recovery_hold":true,"settle_window_steps":1,"tcp_limit_m_s":0.1,"timeout_s":900.0,"total_steps":5},"q_lower":[-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0],"q_upper":[2.0,2.0,2.0,2.0,2.0,2.0,2.0],"qdot_max":[10.0,10.0,10.0,10.0,10.0,10.0,10.0],"run_metrics":{"mpc_done":true,"safe_steps":3,"stop_reason":"mpc_done","total_steps":3,"unsafe":false},"start_step":null,"states":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01]]},"hold_control_torque":{"assembly":{"mpc_ball_unreachable":false,"safety_reject_at_filter_call":null,"safety_reject_reason":"tcp_speed","sim_execute_fail_at_call":null},"dt":0.005,"hold_control":{"bias_tau":[-0.013948017004266799,0.04563523102521963,-0.10103413433874671,-0.023802911717879054,0.09456703422350353,-0.2007850449147486,0.0],"ctrlrange":[[-0.5,0.5],[-0.5,0.5],[-0.5,0.5],[-0.5,0.5],[-0.5,0.5],[-0.5,0.5],[-0.5,0.5]],"model_xml":"<mujoco model=\"s0_hold_control\"><compiler angle=\"radian\"/><option gravity=\"0 0 -9.81\" integrator=\"implicitfast\"/><worldbody><body name=\"b0\" pos=\"0 0.1 0.20\"><joint name=\"j0\" type=\"hinge\" axis=\"1 0 0\" damping=\"0.02\"/><geom name=\"g0\" type=\"capsule\" size=\"0.01\" fromto=\"0 0 0 0 0 0.1\" density=\"8000\"/></body><body name=\"b1\" pos=\"0 0.12000000000000001 0.20\"><joint name=\"j1\" type=\"hinge\" axis=\"1 0 0\" damping=\"0.02\"/><geom name=\"g1\" type=\"capsule\" size=\"0.01\" fromto=\"0 0 0 0 0 0.13\" density=\"8000\"/></body><body name=\"b2\" pos=\"0 0.14 0.20\"><joint name=\"j2\" type=\"hinge\" axis=\"1 0 0\" damping=\"0.02\"/><geom name=\"g2\" type=\"capsule\" size=\"0.01\" fromto=\"0 0 0 0 0 0.16\" density=\"8000\"/></body><body name=\"b3\" pos=\"0 0.16 0.20\"><joint name=\"j3\" type=\"hinge\" axis=\"1 0 0\" damping=\"0.02\"/><geom name=\"g3\" type=\"capsule\" size=\"0.01\" fromto=\"0 0 0 0 0 0.19\" density=\"8000\"/></body><body name=\"b4\" pos=\"0 0.18 0.20\"><joint name=\"j4\" type=\"hinge\" axis=\"1 0 0\" damping=\"0.02\"/><geom name=\"g4\" type=\"capsule\" size=\"0.01\" fromto=\"0 0 0 0 0 0.22\" density=\"8000\"/></body><body name=\"b5\" pos=\"0 0.2 0.20\"><joint name=\"j5\" type=\"hinge\" axis=\"1 0 0\" damping=\"0.02\"/><geom name=\"g5\" type=\"capsule\" size=\"0.01\" fromto=\"0 0 0 0 0 0.25\" density=\"8000\"/></body><body name=\"b6\" pos=\"0 0.22 0.20\"><joint name=\"j6\" type=\"hinge\" axis=\"1 0 0\" damping=\"0.02\"/><geom name=\"g6\" type=\"capsule\" size=\"0.01\" fromto=\"0 0 0 0 0 0.28\" density=\"8000\"/></body></worldbody><actuator><motor name=\"m0\" joint=\"j0\" ctrlrange=\"-0.5 0.5\" ctrllimited=\"true\"/><motor name=\"m1\" joint=\"j1\" ctrlrange=\"-0.5 0.5\" ctrllimited=\"true\"/><motor name=\"m2\" joint=\"j2\" ctrlrange=\"-0.5 0.5\" ctrllimited=\"true\"/><motor name=\"m3\" joint=\"j3\" ctrlrange=\"-0.5 0.5\" ctrllimited=\"true\"/><motor name=\"m4\" joint=\"j4\" ctrlrange=\"-0.5 0.5\" ctrllimited=\"true\"/><motor name=\"m5\" joint=\"j5\" ctrlrange=\"-0.5 0.5\" ctrllimited=\"true\"/><motor name=\"m6\" joint=\"j6\" ctrlrange=\"-0.5 0.5\" ctrllimited=\"true\"/></actuator></mujoco>","model_xml_sha256":"fe0ef998fb32ce7bbafcfd069de5fc78e7d69f7d474446b765c8f9940fd01cff","nq":7,"nu":7,"nv":7,"q_ref":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0],"qdot_ref":[0.01,-0.02,0.03,0.0,-0.04,0.02,0.01]},"hold_kd":[3.0,3.0,3.0,3.0,3.0,3.0,3.0],"hold_kp":[2.0,2.0,2.0,2.0,2.0,2.0,2.0],"mode":"torque","output":{"exception_message":null,"exception_type":null,"execute_calls":2,"executed_controls":[[-0.5,0.1456352310252196,-0.5,-0.023802911717879054,0.5,-0.3207850449147487,-0.05],[0.0360519829957332,-0.014364768974780368,-0.15103413433874668,-0.20380291171787907,0.31456703422350357,-0.26078504491474863,-0.17]],"filter_calls":2,"filter_inputs":[{"arm_state":[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[-0.5,0.1456352310252196,-0.5,-0.023802911717879054,0.5,-0.3207850449147487,-0.05]},{"arm_state":[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.0360519829957332,-0.014364768974780368,-0.15103413433874668,-0.20380291171787907,0.31456703422350357,-0.26078504491474863,-0.17]}],"outcome_returned":true,"raised":false,"recovery_outcome":{"end_step":4,"failed":false,"failure_reason":null,"numerical_failure":false,"safety_stop_reason":null,"start_step":2,"steps":2}},"position_mode":false,"protocol":{"contact_deadline_step":0,"contact_min_face_speed_m_s":0.3,"k_hit_remaining":99,"legacy_post_hit_hold_steps":20,"min_post_contact_steps":0,"protocol_version":"v1","qdot_limit_rad_s":0.5,"qdot_ratio_limit":0.1,"recovery_hold":true,"settle_window_steps":1,"tcp_limit_m_s":0.1,"timeout_s":900.0,"total_steps":4},"q_lower":[-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0],"q_upper":[2.0,2.0,2.0,2.0,2.0,2.0,2.0],"qdot_max":[10.0,10.0,10.0,10.0,10.0,10.0,10.0],"run_metrics":{"mpc_done":true,"safe_steps":2,"stop_reason":"mpc_done","total_steps":2,"unsafe":false},"start_step":null,"states":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01]]},"recovery_execute_exception":{"assembly":{"mpc_ball_unreachable":false,"safety_reject_at_filter_call":null,"safety_reject_reason":"tcp_speed","sim_execute_fail_at_call":3},"dt":0.005,"hold_kd":null,"hold_kp":null,"mode":"position","output":{"exception_message":"boom","exception_type":"RuntimeError","execute_calls":3,"executed_controls":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0],[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]],"filter_calls":3,"filter_inputs":[{"arm_state":[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]},{"arm_state":[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]},{"arm_state":[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]}],"outcome_returned":false,"raised":true,"recovery_outcome":null},"position_mode":true,"protocol":{"contact_deadline_step":0,"contact_min_face_speed_m_s":0.3,"k_hit_remaining":99,"legacy_post_hit_hold_steps":20,"min_post_contact_steps":0,"protocol_version":"v1","qdot_limit_rad_s":0.5,"qdot_ratio_limit":0.1,"recovery_hold":true,"settle_window_steps":1,"tcp_limit_m_s":0.1,"timeout_s":900.0,"total_steps":6},"q_lower":[-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0],"q_upper":[2.0,2.0,2.0,2.0,2.0,2.0,2.0],"qdot_max":[10.0,10.0,10.0,10.0,10.0,10.0,10.0],"run_metrics":{"mpc_done":true,"safe_steps":2,"stop_reason":"mpc_done","total_steps":2,"unsafe":false},"start_step":null,"states":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01]]},"recovery_main_stop_unsafe":{"assembly":{"mpc_ball_unreachable":false,"safety_reject_at_filter_call":null,"safety_reject_reason":"tcp_speed","sim_execute_fail_at_call":null},"dt":0.005,"hold_kd":null,"hold_kp":null,"mode":"position","output":{"exception_message":null,"exception_type":null,"execute_calls":0,"executed_controls":[],"filter_calls":0,"filter_inputs":[],"outcome_returned":true,"raised":false,"recovery_outcome":{"end_step":4,"failed":true,"failure_reason":"main_stop_unsafe","numerical_failure":false,"safety_stop_reason":null,"start_step":4,"steps":0}},"position_mode":true,"protocol":{"contact_deadline_step":0,"contact_min_face_speed_m_s":0.3,"k_hit_remaining":99,"legacy_post_hit_hold_steps":20,"min_post_contact_steps":0,"protocol_version":"v1","qdot_limit_rad_s":0.5,"qdot_ratio_limit":0.1,"recovery_hold":true,"settle_window_steps":1,"tcp_limit_m_s":0.1,"timeout_s":900.0,"total_steps":10},"q_lower":[-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0],"q_upper":[2.0,2.0,2.0,2.0,2.0,2.0,2.0],"qdot_max":[10.0,10.0,10.0,10.0,10.0,10.0,10.0],"run_metrics":{"mpc_done":false,"safe_steps":3,"stop_reason":"unsafe","total_steps":4,"unsafe":true},"start_step":null,"states":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01]]},"recovery_safety_reject":{"assembly":{"mpc_ball_unreachable":false,"safety_reject_at_filter_call":1,"safety_reject_reason":"tcp_speed","sim_execute_fail_at_call":null},"dt":0.005,"hold_kd":null,"hold_kp":null,"mode":"position","output":{"exception_message":null,"exception_type":null,"execute_calls":1,"executed_controls":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]],"filter_calls":2,"filter_inputs":[{"arm_state":[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]},{"arm_state":[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],"u_cmd":[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0]}],"outcome_returned":true,"raised":false,"recovery_outcome":{"end_step":9,"failed":true,"failure_reason":"tcp_speed","numerical_failure":false,"safety_stop_reason":"tcp_speed","start_step":8,"steps":1}},"position_mode":true,"protocol":{"contact_deadline_step":0,"contact_min_face_speed_m_s":0.3,"k_hit_remaining":99,"legacy_post_hit_hold_steps":20,"min_post_contact_steps":0,"protocol_version":"v1","qdot_limit_rad_s":0.5,"qdot_ratio_limit":0.1,"recovery_hold":true,"settle_window_steps":1,"tcp_limit_m_s":0.1,"timeout_s":900.0,"total_steps":10},"q_lower":[-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0],"q_upper":[2.0,2.0,2.0,2.0,2.0,2.0,2.0],"qdot_max":[10.0,10.0,10.0,10.0,10.0,10.0,10.0],"run_metrics":{"mpc_done":true,"safe_steps":8,"stop_reason":"mpc_done","total_steps":8,"unsafe":false},"start_step":null,"states":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.4,-0.22,0.7,0.05,-0.44999999999999996,0.28,0.01,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01],[0.060000000000000005,-0.14,0.27999999999999997,0.14,-0.2,0.25,0.07,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01]]},"recovery_zero_budget":{"assembly":{"mpc_ball_unreachable":false,"safety_reject_at_filter_call":null,"safety_reject_reason":"tcp_speed","sim_execute_fail_at_call":null},"dt":0.005,"hold_kd":null,"hold_kp":null,"mode":"position","output":{"exception_message":null,"exception_type":null,"execute_calls":0,"executed_controls":[],"filter_calls":0,"filter_inputs":[],"outcome_returned":true,"raised":false,"recovery_outcome":{"end_step":6,"failed":false,"failure_reason":null,"numerical_failure":false,"safety_stop_reason":null,"start_step":6,"steps":0}},"position_mode":true,"protocol":{"contact_deadline_step":0,"contact_min_face_speed_m_s":0.3,"k_hit_remaining":99,"legacy_post_hit_hold_steps":20,"min_post_contact_steps":0,"protocol_version":"v1","qdot_limit_rad_s":0.5,"qdot_ratio_limit":0.1,"recovery_hold":true,"settle_window_steps":1,"tcp_limit_m_s":0.1,"timeout_s":900.0,"total_steps":6},"q_lower":[-2.0,-2.0,-2.0,-2.0,-2.0,-2.0,-2.0],"q_upper":[2.0,2.0,2.0,2.0,2.0,2.0,2.0],"qdot_max":[10.0,10.0,10.0,10.0,10.0,10.0,10.0],"run_metrics":{"mpc_done":true,"safe_steps":6,"stop_reason":"mpc_done","total_steps":6,"unsafe":false},"start_step":null,"states":[[0.1,-0.2,0.3,0.05,-0.15,0.25,0.0,0.01,-0.02,0.03,0.0,-0.04,0.02,0.01]]}}
'''
_GOLDENS: dict[str, Any] = json.loads(_GOLDEN_JSON)


_RECOVERY_FIXTURE_NAMES = (
    "recovery_main_stop_unsafe",
    "recovery_safety_reject",
    "recovery_execute_exception",
    "recovery_zero_budget",
    "hold_control_position",
    "hold_control_torque",
)


class _ExecutionStub:
    """恢复保持用的执行组件 stub（状态序列 + 可选 MuJoCo model/data）。"""

    def __init__(
        self,
        states: list[list[float]],
        *,
        model: mujoco.MjModel | None = None,
        data: mujoco.MjData | None = None,
    ) -> None:
        self.NQ = _NQ
        self.NU = _NU
        self._states = [np.asarray(state, dtype=np.float64) for state in states]
        self._calls = 0
        self.model = model
        self.data = data

    def get_arm_state(self) -> np.ndarray:
        """按调用次序返回状态（超出后重复最后一个，与父 golden harness 一致）。"""
        index = min(self._calls, len(self._states) - 1)
        self._calls += 1
        return self._states[index].copy()


class _SafetyFilterStub:
    """安全滤波 stub：记录每步输入，可在指定调用序号拒绝。"""

    def __init__(self, *, reject_at_call: int | None, reject_reason: str) -> None:
        self.reject_at_call = reject_at_call
        self.reject_reason = reject_reason
        self.filter_calls = 0
        self.filter_inputs: list[dict[str, np.ndarray]] = []
        self.last_stop_reason: str | None = None

    def filter(
        self, control: np.ndarray, arm_state: np.ndarray
    ) -> tuple[np.ndarray, bool]:
        index = self.filter_calls
        self.filter_calls += 1
        safe_control = np.asarray(control, dtype=np.float64).copy()
        self.filter_inputs.append(
            {
                "u_cmd": safe_control.copy(),
                "arm_state": np.asarray(arm_state, dtype=np.float64).copy(),
            }
        )
        is_safe = index != self.reject_at_call
        if not is_safe:
            self.last_stop_reason = self.reject_reason
        return safe_control, is_safe


class _SimExecuteStub:
    """物理执行 stub：统计调用次数，可在指定调用序号抛 ``RuntimeError("boom")``。"""

    def __init__(self, *, fail_at_call: int | None) -> None:
        self.fail_at_call = fail_at_call
        self.call_count = 0
        self.executed: list[np.ndarray] = []

    def execute(self, control: np.ndarray) -> None:
        self.call_count += 1
        if self.fail_at_call is not None and self.call_count == self.fail_at_call:
            raise RuntimeError("boom")
        self.executed.append(np.asarray(control, dtype=np.float64).copy())


def _build_recovery_harness(
    golden: dict[str, Any],
) -> tuple[SimpleNamespace, SimpleNamespace, _SimExecuteStub, _SafetyFilterStub]:
    """按 golden fixture 的 input 构造 prep/assembly 与可观测 stub。"""
    model: mujoco.MjModel | None = None
    data: mujoco.MjData | None = None
    hold_control = golden.get("hold_control")
    if hold_control is not None:
        model = mujoco.MjModel.from_xml_string(hold_control["model_xml"])
        data = mujoco.MjData(model)
        data.qpos[:] = np.asarray(hold_control["q_ref"], dtype=np.float64)
        data.qvel[:] = np.asarray(hold_control["qdot_ref"], dtype=np.float64)
        mujoco.mj_forward(model, data)
    execution = _ExecutionStub(golden["states"], model=model, data=data)

    hold_kp = golden.get("hold_kp")
    hold_kd = golden.get("hold_kd")
    prep = SimpleNamespace(
        is_position_mode=golden["position_mode"],
        bundle=SimpleNamespace(
            hold_kp=None if hold_kp is None else np.asarray(hold_kp, dtype=np.float64),
            hold_kd=None if hold_kd is None else np.asarray(hold_kd, dtype=np.float64),
            # PT-R1-01：恢复保持前馈按 bundle 绑定的主动 dof 地址取力；
            # 本 golden 的执行模型为 7 个主动关节（无球自由关节），地址即 0..6。
            active_dof_indices=np.arange(_NU, dtype=np.int64),
        ),
        execution=execution,
        dt=golden["dt"],
        limits=SimpleNamespace(
            q_lower=np.asarray(golden["q_lower"], dtype=np.float64),
            q_upper=np.asarray(golden["q_upper"], dtype=np.float64),
            qdot_max=np.asarray(golden["qdot_max"], dtype=np.float64),
        ),
    )

    behavior = golden["assembly"]
    safety = _SafetyFilterStub(
        reject_at_call=behavior["safety_reject_at_filter_call"],
        reject_reason=behavior["safety_reject_reason"] or "safety_filter_stop",
    )
    sim = _SimExecuteStub(fail_at_call=behavior["sim_execute_fail_at_call"])
    assembly = SimpleNamespace(
        sim_component=sim,
        safety=safety,
        mpc=SimpleNamespace(ball_unreachable=behavior["mpc_ball_unreachable"]),
    )
    return prep, assembly, sim, safety


def _array_bit_mismatch_message(
    actual: np.ndarray, expected: np.ndarray, label: str
) -> str:
    """生成逐位差异摘要（元素索引 + 十进制值 + IEEE-754 位模式）。"""
    actual_flat = actual.reshape(-1)
    expected_flat = expected.reshape(-1)
    actual_bits = actual.view(np.uint64).reshape(-1)
    expected_bits = expected.view(np.uint64).reshape(-1)
    both_finite = np.isfinite(actual_flat) & np.isfinite(expected_flat)
    same_bits = actual_bits == expected_bits
    both_nan = np.isnan(actual_flat) & np.isnan(expected_flat)
    both_inf = np.isinf(actual_flat) & np.isinf(expected_flat) & same_bits
    matched = (both_finite & same_bits) | both_nan | both_inf
    bad_positions = np.flatnonzero(~matched)
    lines = [
        f"{label} 存在逐位差异：共 {bad_positions.size} 处（shape={actual.shape}）",
    ]
    for flat in bad_positions[:20]:
        index = tuple(int(item) for item in np.unravel_index(int(flat), actual.shape))
        lines.append(
            f"  索引 {index}: actual={actual_flat[flat]!r} "
            f"(bits={actual_bits[flat]:016x}) expected={expected_flat[flat]!r} "
            f"(bits={expected_bits[flat]:016x})"
        )
    if bad_positions.size > 20:
        lines.append(f"  ...（共 {bad_positions.size} 处，仅显示前 20 处）")
    return "\n".join(lines)


def _assert_arrays_bit_exact(actual: Any, expected: Any, label: str = "") -> None:
    """断言实际数组（或数组序列）与 golden 逐位相等，不使用任何容差。

    有限值按 float64 的 IEEE-754 位模式比较（``-0.0`` 与 ``+0.0`` 不相等）；
    NaN 只要求双方都是 NaN（允许载荷位不同，语义相等）；``±Inf`` 要求两侧
    同为同号无穷（符号必须正确）；shape 必须一致。golden 由父实现实跑产生，
    逐位断言比旧 1e-12 容差严格，可暴露任何未声明的实现差异。

    Args:
        actual: 实际值（``np.ndarray``、控制行 ``ndarray`` 的 list 或 float 行 list）。
        expected: golden 值（JSON 解出的 float 行 list 或 ``np.ndarray``）。
        label: 失败信息前缀，用于定位数组位置。

    Raises:
        AssertionError: 形状不同或存在任何逐位/语义不等。
    """
    expected_is_rows = isinstance(expected, (list, tuple)) and (
        len(expected) == 0 or isinstance(expected[0], (list, tuple, np.ndarray))
    )
    if expected_is_rows:
        if isinstance(actual, np.ndarray):
            assert actual.ndim == 2, (
                f"{label} 期望二维行序列，实际 shape={actual.shape}"
            )
            actual_rows: list[Any] = [actual[index] for index in range(actual.shape[0])]
        else:
            assert isinstance(actual, (list, tuple)), (
                f"{label} 期望行序列，实际类型 {type(actual).__name__}"
            )
            actual_rows = list(actual)
        assert len(actual_rows) == len(expected), (
            f"{label} 行数不同：actual={len(actual_rows)} expected={len(expected)}"
        )
        for index, (actual_row, expected_row) in enumerate(
            zip(actual_rows, expected, strict=True)
        ):
            _assert_arrays_bit_exact(actual_row, expected_row, f"{label}[{index}]")
        return
    actual_array = np.ascontiguousarray(np.asarray(actual, dtype=np.float64))
    expected_array = np.ascontiguousarray(np.asarray(expected, dtype=np.float64))
    assert actual_array.shape == expected_array.shape, (
        f"{label} 形状不同：actual={actual_array.shape} "
        f"expected={expected_array.shape}"
    )
    actual_flat = actual_array.reshape(-1)
    expected_flat = expected_array.reshape(-1)
    actual_bits = actual_array.view(np.uint64).reshape(-1)
    expected_bits = expected_array.view(np.uint64).reshape(-1)
    both_finite = np.isfinite(actual_flat) & np.isfinite(expected_flat)
    same_bits = actual_bits == expected_bits
    both_nan = np.isnan(actual_flat) & np.isnan(expected_flat)
    both_inf = np.isinf(actual_flat) & np.isinf(expected_flat) & same_bits
    matched = (both_finite & same_bits) | both_nan | both_inf
    assert bool(np.all(matched)), _array_bit_mismatch_message(
        actual_array, expected_array, label
    )


def test_golden_fixtures_present() -> None:
    """内嵌的六类 fixture 与预期名字集合完全一致（防止漏嵌/改错工具）。"""
    assert set(_GOLDENS) == set(_RECOVERY_FIXTURE_NAMES)


@pytest.mark.parametrize("fixture_name", _RECOVERY_FIXTURE_NAMES)
def test_recovery_trace_matches_parent(
    fixture_name: str, caplog: pytest.LogCaptureFixture
) -> None:
    """六类恢复保持 fixture 的输入→父输出逐项对照。"""
    golden = _GOLDENS[fixture_name]
    expected = golden["output"]
    protocol = EvaluationProtocol.from_dict(dict(golden["protocol"]))
    prep, assembly, sim, safety = _build_recovery_harness(golden)

    raised: BaseException | None = None
    outcome: RecoveryOutcome | None = None
    with caplog.at_level(logging.ERROR, logger="src.sim.episode.evaluation"):
        try:
            outcome = recovery_module.run_recovery_hold(
                prep=prep,
                assembly=assembly,
                protocol=protocol,
                run_metrics=dict(golden["run_metrics"]),
                start_step=golden["start_step"],
            )
        except RuntimeError as exc:  # golden 只记录 RuntimeError("boom")
            raised = exc

    # 执行/滤波调用次数与执行控制序列（与 golden 逐位相等，不容差）。
    assert safety.filter_calls == expected["filter_calls"]
    assert sim.call_count == expected["execute_calls"]
    _assert_arrays_bit_exact(sim.executed, expected["executed_controls"], "executed_controls")

    # filter 输入（控制量 + 当步臂状态）逐位一致。
    filter_inputs = expected["filter_inputs"]
    assert len(safety.filter_inputs) == len(filter_inputs)
    for index, (actual_input, expected_input) in enumerate(
        zip(safety.filter_inputs, filter_inputs, strict=True)
    ):
        _assert_arrays_bit_exact(
            actual_input["u_cmd"],
            expected_input["u_cmd"],
            f"filter_inputs[{index}].u_cmd",
        )
        _assert_arrays_bit_exact(
            actual_input["arm_state"],
            expected_input["arm_state"],
            f"filter_inputs[{index}].arm_state",
        )

    # 返回值 / 异常与父输出一致。
    if expected["raised"]:
        assert expected["outcome_returned"] is False
        assert raised is not None
        assert type(raised).__name__ == expected["exception_type"]
        assert str(raised) == expected["exception_message"]
        assert isinstance(raised, RuntimeError)
        # 历史 logger 文本契约（父实现逐字保留）。
        messages = [
            record.getMessage()
            for record in caplog.records
            if record.name == "src.sim.episode.evaluation"
        ]
        assert any("确认完整返回的 execute 次数=2" in message for message in messages)
        assert any(
            "未知" in message and "不足以证明" in message for message in messages
        )
    else:
        assert raised is None
        assert expected["outcome_returned"] is True
        assert outcome is not None
        assert outcome == RecoveryOutcome(**expected["recovery_outcome"])

    # torque fixture 额外钉住 PD+前馈 bias+ctrlrange 裁剪的原料。
    hold_control = golden.get("hold_control")
    if hold_control is not None:
        assert hashlib.sha256(
            hold_control["model_xml"].encode("utf-8")
        ).hexdigest() == hold_control["model_xml_sha256"]
        model = prep.execution.model
        data = prep.execution.data
        assert model is not None and data is not None
        assert (int(model.nq), int(model.nv), int(model.nu)) == (
            hold_control["nq"],
            hold_control["nv"],
            hold_control["nu"],
        )
        # ctrlrange 与 bias 也逐位钉住（torque 控制链路的裁剪阈值与重力前馈）。
        _assert_arrays_bit_exact(
            model.actuator_ctrlrange[:_NU], hold_control["ctrlrange"], "ctrlrange"
        )
        data.qacc[:] = 0.0
        bias = np.zeros(int(model.nv), dtype=np.float64)
        mujoco.mj_rne(model, data, 0, bias)
        _assert_arrays_bit_exact(bias, hold_control["bias_tau"], "bias_tau")


# ---------------------------------------------------------------------------
# 6) 默认注入在调用时读取（facade 注入语义）
# ---------------------------------------------------------------------------


def test_default_injection_read_at_call_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``run_v12_episode`` 调用时读取本模块的注入点（而非 import 期绑定）。"""
    import src.sim.v12_episode as v12_episode_module

    sentinel_robot_builder = object()
    sentinel_mpc_cls = object()
    sentinel_sim_cls = object()
    monkeypatch.setattr(
        v12_episode_module, "build_v12_robot", sentinel_robot_builder
    )
    monkeypatch.setattr(v12_episode_module, "MPCController", sentinel_mpc_cls)
    monkeypatch.setattr(v12_episode_module, "SimComponent", sentinel_sim_cls)

    captured: dict[str, Any] = {}

    def fake_impl(config: Any, **kwargs: Any) -> SimpleNamespace:
        captured.update(config=config, **kwargs)
        return SimpleNamespace(kind="fake_impl")

    monkeypatch.setattr(v12_episode_module, "run_v12_episode_impl", fake_impl)
    config = _resolved_config_stub()
    result = v12_episode_module.run_v12_episode(config)
    assert result.kind == "fake_impl"
    assert captured["config"] is config
    assert captured["robot_builder"] is sentinel_robot_builder
    assert captured["mpc_controller_cls"] is sentinel_mpc_cls
    assert captured["sim_component_cls"] is sentinel_sim_cls


# ---------------------------------------------------------------------------
# 7) assessment 纯模块 import 无副作用
# ---------------------------------------------------------------------------


def _import_probe(module_name: str) -> dict[str, Any]:
    """子进程导入单个 assessment 模块并返回 sys.modules 观测结果。"""
    script = f"""
import json
import sys

import {module_name}

modules = sorted(sys.modules)
print(json.dumps({{
    "mujoco": [name for name in modules if name == "mujoco" or name.startswith("mujoco.")],
    "scoring": "src.sim.episode.assessment.scoring" in sys.modules,
    "evidence": "src.sim.episode.assessment.evidence" in sys.modules,
    "recovery": "src.sim.episode.assessment.recovery" in sys.modules,
}}))
"""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("MPLBACKEND", "Agg")
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        env=env,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_import_side_effect_free() -> None:
    """records/scoring/evidence 顶层不 import mujoco，也不反向 import。"""
    records_probe = _import_probe("src.sim.episode.assessment.records")
    assert records_probe["mujoco"] == []
    assert records_probe["scoring"] is False
    assert records_probe["evidence"] is False
    assert records_probe["recovery"] is False

    scoring_probe = _import_probe("src.sim.episode.assessment.scoring")
    assert scoring_probe["mujoco"] == []
    assert scoring_probe["evidence"] is False
    assert scoring_probe["recovery"] is False

    # evidence 顶层只依赖 records：不 import scoring（组合入口函数内延迟 import）。
    evidence_probe = _import_probe("src.sim.episode.assessment.evidence")
    assert evidence_probe["mujoco"] == []
    assert evidence_probe["scoring"] is False
    assert evidence_probe["recovery"] is False

    evidence_source = (
        _ROOT / "src/sim/episode/assessment/evidence.py"
    ).read_text(encoding="utf-8")
    for line in evidence_source.splitlines():
        if line.startswith("from ") and "scoring" in line:
            pytest.fail(f"evidence 顶层不得 import scoring：{line}")
