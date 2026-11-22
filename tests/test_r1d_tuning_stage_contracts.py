"""R3 阶段启动契约：PT-R3-01（P1–P4 统一冻结身份校验）与 PT-R3-05（P4 形状共用）。

本文件用合成假世界（复用 ``tests/test_r1d_tuning_gates.py`` 的帮助函数）
验证：

- P1–P4 启动（含 resume/dry-run 与合法空任务计划）都先核验 Q0 冻结与
  当前代码/环境一致；缺冻结、损坏、代码身份漂移、环境漂移一律报
  ``FreezeError``，且该检查发生在任何 ``Popen`` 之前（运行器测试用哨兵
  证明 ``_run_locked`` 未被调用）；
- P1 专属约束（workers/timeout 与冻结一致、P0 摘要）不会误套到 P2–P4；
- P2–P4 的 0 任务计划仍先过门禁，之后才走“空计划直接成功”短路；
- gates 的 ``_check_p4_lock`` 与 extractor 的 ``_load_p4_lock`` 对同一份
  ``P4_lock.json`` 得到完全一致的规范候选集合，坏形状/坏 JSON 两侧都
  清晰拒绝，文件缺失保持“无锁参”语义。

所有测试只写 ``tmp_path``，不触碰仓库 ``results/``，不启动仿真。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp import r1d_tuning_gates as gates
from scripts.exp import run_r1d_tuning as runner
from scripts.exp.r1d_tuning_gates import (
    FREEZE_CHECKS,
    FreezeError,
    GateError,
    validate_phase_start,
)
from scripts.exp.r1d_tuning_schema import (
    CampaignConfig,
    load_campaign,
    sha256_file,
    write_tasks,
)
from scripts.extract.extract_r1d_tuning_results import (
    ExtractError,
    _load_p4_lock,
)

#: P1–P4 两个模式都保留 base+cand，便于构造合法展开计划。
CANDIDATES: dict[str, list[str]] = {
    "torque": ["torque-base", "torque-cand"],
    "position": ["position-base", "position-cand"],
}
#: 上游决策在 P1–P3 都选中 cand（baseline 由门禁自动并回）。
SELECTED: dict[str, list[str]] = {
    "torque": ["torque-cand"],
    "position": ["position-cand"],
}


@pytest.fixture(scope="module")
def campaign() -> CampaignConfig:
    """加载真实 campaign 配置（只读，仅用于合成假世界）。"""
    return load_campaign(
        REPO_ROOT / "configs" / "experiments" / "r1d_v12_tuning.yaml"
    )


def _gates_helpers() -> types.ModuleType:
    """按文件路径加载 gates 测试模块，复用其合成世界帮助函数。"""
    module_name = "_r3_gates_test_helpers"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = Path(__file__).with_name("test_r1d_tuning_gates.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


H = _gates_helpers()


def _pin_runtime_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    """把 runner 使用的前序行收集固定为测试世界的规范行（不读真实产物）。"""
    collect = lambda _path, tasks, **_kwargs: [
        H._row(task) for task in tasks
    ]
    monkeypatch.setattr(
        runner.evidence_module,
        "collect_phase_canonical_rows",
        collect,
        raising=False,
    )


def _build_world(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_freeze: bool = True,
) -> types.SimpleNamespace:
    """构造假世界：P0 任务/摘要、可选 Q0 冻结、候选清单。"""
    world = H._make_world(tmp_path, campaign, monkeypatch)
    H._write_p0_files(world)
    if with_freeze:
        H._write_freeze(world)
    H._seed_candidate_manifest(world)
    return world


def _phase_tasks(world: types.SimpleNamespace, phase: str) -> list[Any]:
    """按固定候选矩阵构造某阶段任务。"""
    return H._phase_candidate_tasks(world, phase=phase, candidates=CANDIDATES)


def _seed_chain(
    world: types.SimpleNamespace, through: str
) -> list[dict[str, Any]]:
    """铺 P1..through 的任务/规范行/决策，返回 through 的规范行。"""
    rows: list[dict[str, Any]] = []
    for phase in ("P1", "P2", "P3"):
        tasks = _phase_tasks(world, phase)
        rows = H._seed_previous_phase(
            world, phase=phase, tasks=tasks, selected=SELECTED
        )
        if phase == through:
            return rows
    raise AssertionError(f"不支持的阶段：{through}")


def _start(
    world: types.SimpleNamespace,
    phase: str,
    tasks: list[Any],
    *,
    previous_rows: list[dict[str, Any]] | None = None,
    workers: int = 2,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """按假世界配置调用阶段启动门禁。"""
    return validate_phase_start(
        world.config,
        world.root,
        phase,
        tasks,
        workers=workers,
        timeout_s=timeout_s,
        repo_root=world.repo,
        previous_rows=previous_rows,
    )


def _previous_rows_for(
    world: types.SimpleNamespace, phase: str
) -> list[dict[str, Any]] | None:
    """为给定阶段铺前序链并返回其 previous_rows。"""
    predecessor = {"P2": "P1", "P3": "P2", "P4": "P3"}.get(phase)
    if predecessor is None:
        return None
    return _seed_chain(world, predecessor)


def _p4_lock_path(world: types.SimpleNamespace) -> Path:
    """P4 锁参文件路径。"""
    return world.root / "decisions" / "P4_lock.json"


# ---------------------------------------------------------------------------
# PT-R3-01：P1–P4 统一冻结/当前身份校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("phase", ["P1", "P2", "P3", "P4"])
def test_start_requires_freeze_for_all_phases(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """缺 ``freeze.json`` 时 P1–P4 都必须抛 FreezeError。

    P2–P4 特意不传 ``previous_rows``：若实现把阶段特有校验放在冻结校验
    之前，会先抛“缺少前序行”的 GateError 而不是 FreezeError。
    """
    world = _build_world(tmp_path, campaign, monkeypatch, with_freeze=False)
    assert not world.freeze_path.exists()
    with pytest.raises(FreezeError):
        _start(world, phase, _phase_tasks(world, phase))


@pytest.mark.parametrize("phase", ["P1", "P2", "P3", "P4"])
def test_start_accepts_valid_freeze_all_phases(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """合法冻结下 P1–P4 启动通过，并回填统一的冻结身份字段。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    previous_rows = _previous_rows_for(world, phase)
    tasks = _phase_tasks(world, phase)
    if phase == "P4":
        _p4_lock_path(world).write_text(
            json.dumps({"selected": {"torque": "torque-cand"}}),
            encoding="utf-8",
        )
    result = _start(world, phase, tasks, previous_rows=previous_rows)
    assert result["ok"] is True
    assert Path(result["freeze_path"]) == world.freeze_path
    assert result["freeze_sha256"] == sha256_file(world.freeze_path)
    assert result["checks"] == sorted(FREEZE_CHECKS)
    assert result["code_commit"] == H.FAKE_COMMIT
    assert result["environment"] == H.FAKE_ENV
    if phase == "P1":
        assert "previous" not in result
    else:
        assert result["previous"] == {
            "P2": "P1",
            "P3": "P2",
            "P4": "P3",
        }[phase]


def test_p2_start_ignores_p1_run_parameters(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """workers/timeout 必须与冻结一致是 P1 专属约束，不能套到 P2。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    previous_rows = _previous_rows_for(world, "P2")
    result = _start(
        world,
        "P2",
        _phase_tasks(world, "P2"),
        previous_rows=previous_rows,
        workers=7,
        timeout_s=99.0,
    )
    assert result["ok"] is True


@pytest.mark.parametrize("phase", ["P1", "P2", "P3", "P4"])
def test_start_rejects_corrupt_freeze(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    """``freeze.json`` 不是合法 JSON 时 P1–P4 都拒绝。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    previous_rows = _previous_rows_for(world, phase)
    world.freeze_path.write_text("{not-json", encoding="utf-8")
    with pytest.raises(FreezeError):
        _start(world, phase, _phase_tasks(world, phase), previous_rows=previous_rows)


def test_start_rejects_tampered_freeze_record(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """内容被改但记录摘要未同步（非自洽）时拒绝。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    payload = H._load_json(world.freeze_path)
    payload["code_commit"] = "f" * 40
    H._write_json(world.freeze_path, payload)
    with pytest.raises(FreezeError):
        _start(world, "P2", _phase_tasks(world, "P2"), previous_rows=_previous_rows_for(world, "P2"))


@pytest.mark.parametrize(
    "mutation",
    [
        {"dirty": True},
        {"git_commit": "f" * 40},
    ],
    ids=["dirty-worktree", "commit-drift"],
)
def test_start_rejects_code_identity_drift(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
    mutation: dict[str, Any],
) -> None:
    """当前代码身份（脏工作区/提交漂移）与冻结不一致时拒绝。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    drifted = dict(world.identity)
    drifted.update(mutation)
    monkeypatch.setattr(
        gates, "collect_code_identity", lambda **_kwargs: dict(drifted)
    )
    with pytest.raises(FreezeError):
        _start(world, "P1", _phase_tasks(world, "P1"))


def test_start_rejects_environment_drift(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """运行环境（numpy 版本）漂移时拒绝。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    drifted = dict(H.FAKE_ENV)
    drifted["numpy_version"] = "9.9.9"
    monkeypatch.setattr(
        gates, "installed_environment", lambda: dict(drifted)
    )
    with pytest.raises(FreezeError):
        _start(world, "P2", _phase_tasks(world, "P2"), previous_rows=_previous_rows_for(world, "P2"))


def test_p2_empty_plan_still_validates_freeze(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """合法空任务计划也必须先过冻结校验，不得因空计划短路。"""
    world = _build_world(tmp_path, campaign, monkeypatch, with_freeze=False)
    previous_rows = _previous_rows_for(world, "P2")
    with pytest.raises(FreezeError):
        _start(world, "P2", [], previous_rows=previous_rows)


def test_p2_empty_plan_accepted_after_freeze_and_decision(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """上游两模式都停止时，P2 的 0 任务计划在冻结与前序决策校验后合法。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    p1_tasks = _phase_tasks(world, "P1")
    rows = H._seed_previous_phase(
        world,
        phase="P1",
        tasks=p1_tasks,
        selected={"torque": [], "position": []},
    )
    result = _start(world, "P2", [], previous_rows=rows)
    assert result["ok"] is True
    assert result["previous"] == "P1"


# ---------------------------------------------------------------------------
# PT-R3-01：运行器顺序契约（门禁在 Popen 之前、空计划不短路门禁）
# ---------------------------------------------------------------------------


def _write_stub_script(tmp_path: Path) -> Path:
    """写一个永远不会被执行到的子进程脚本桩。"""
    script = tmp_path / "episode_stub.py"
    script.write_text("raise SystemExit(0)\n", encoding="utf-8")
    return script


def _sentinel_run_locked(*_args: Any, **_kwargs: Any) -> int:
    """哨兵：门禁未通过时任何对 _run_locked 的调用都让测试失败。"""
    raise AssertionError("门禁未通过时应拒绝启动子进程")


@pytest.mark.parametrize("phase", ["P1", "P2"])
@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("dry_run", [False, True])
def test_run_campaign_rejects_before_launch(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
    resume: bool,
    dry_run: bool,
) -> None:
    """缺冻结时 run_campaign 在锁内门禁失败：报 SchedulerError 且不启动子进程。"""
    world = _build_world(tmp_path, campaign, monkeypatch, with_freeze=False)
    if phase == "P2":
        _seed_chain(world, "P1")
        _pin_runtime_identity(monkeypatch)
    tasks_path = runner.phase_tasks_path(world.config, world.root, phase)
    write_tasks(tasks_path, _phase_tasks(world, phase))
    script = _write_stub_script(tmp_path)
    monkeypatch.setattr(runner, "_run_locked", _sentinel_run_locked)

    with pytest.raises(runner.SchedulerError, match="阶段启动门禁未通过"):
        runner.run_campaign(
            world.config,
            workers=2,
            resume=resume,
            phase=phase,
            campaign_root=world.root,
            dry_run=dry_run,
            episode_command=[sys.executable, str(script)],
        )


def test_run_campaign_empty_plan_does_not_bypass_gate(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """真实门禁路径：空任务计划 + 缺冻结仍然报门禁错误。"""
    world = _build_world(tmp_path, campaign, monkeypatch, with_freeze=False)
    _seed_chain(world, "P1")
    _pin_runtime_identity(monkeypatch)
    tasks_path = runner.phase_tasks_path(world.config, world.root, "P2")
    write_tasks(tasks_path, [])
    monkeypatch.setattr(runner, "_run_locked", _sentinel_run_locked)
    with pytest.raises(runner.SchedulerError, match="阶段启动门禁未通过"):
        runner.run_campaign(
            world.config,
            workers=2,
            resume=False,
            phase="P2",
            campaign_root=world.root,
            dry_run=True,
        )


def test_run_campaign_empty_plan_calls_gate_before_zero_shortcut(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """空计划“直接成功”之前必须已经调用过门禁（0 任务短路位于门禁之后）。"""
    world = _build_world(tmp_path, campaign, monkeypatch, with_freeze=False)
    tasks_path = runner.phase_tasks_path(world.config, world.root, "P2")
    write_tasks(tasks_path, [])
    calls: list[list[Any]] = []

    def fake_gates(
        _config: Any,
        _root: Path,
        _phase: str,
        tasks: list[Any],
        **_kwargs: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        calls.append(list(tasks))
        return {"ok": True}, {"task_count": len(tasks)}

    monkeypatch.setattr(runner, "_validate_phase_gates", fake_gates)
    monkeypatch.setattr(runner, "_run_locked", _sentinel_run_locked)
    script = _write_stub_script(tmp_path)
    exit_code = runner.run_campaign(
        world.config,
        workers=2,
        resume=True,
        phase="P2",
        campaign_root=world.root,
        dry_run=False,
        episode_command=[sys.executable, str(script)],
    )
    assert exit_code == 0
    assert calls == [[]], "空任务计划也必须先经过阶段门禁"


# ---------------------------------------------------------------------------
# PT-R3-05：gates 与 extractor 共用 P4 锁参形状解析
# ---------------------------------------------------------------------------

#: (写入的 JSON 载荷, gate/extractor 期望的规范候选集合)。
LOCK_SHAPES: list[tuple[dict[str, Any], dict[str, str | None]]] = [
    (
        {"selected": {"torque": "torque-cand", "position": "position-cand"}},
        {"torque": "torque-cand", "position": "position-cand"},
    ),
    (
        {"torque": ["torque-cand"], "position": "position-cand"},
        {"torque": "torque-cand", "position": "position-cand"},
    ),
    (
        {"selected": {"torque": ["torque-cand"], "position": ["position-cand"]}},
        {"torque": "torque-cand", "position": "position-cand"},
    ),
    (
        {"torque": "torque-cand", "position": ["position-cand"]},
        {"torque": "torque-cand", "position": "position-cand"},
    ),
    (
        {"selected": {"torque": None, "position": []}},
        {"torque": None, "position": None},
    ),
    ({}, {}),
    ({"selected": {}}, {}),
]


@pytest.fixture()
def p4_world(
    tmp_path: Path,
    campaign: CampaignConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> types.SimpleNamespace:
    """带 P1–P3 决策链与合法冻结的 P4 假世界。"""
    world = _build_world(tmp_path, campaign, monkeypatch)
    _seed_chain(world, "P3")
    return world


def _p4_start(
    world: types.SimpleNamespace,
) -> dict[str, Any]:
    """以 P3 规范行启动 P4 门禁（读取当前 P4_lock.json）。"""
    p3_rows = H._seed_previous_phase(
        world,
        phase="P3",
        tasks=_phase_tasks(world, "P3"),
        selected=SELECTED,
    )
    return _start(
        world,
        "P4",
        _phase_tasks(world, "P4"),
        previous_rows=p3_rows,
    )


@pytest.mark.parametrize(
    ("payload", "expected"),
    LOCK_SHAPES,
    ids=[
        "wrapped-str",
        "direct-list-str",
        "wrapped-lists",
        "direct-str-list",
        "null-and-empty",
        "empty-object",
        "wrapped-empty",
    ],
)
def test_p4_lock_shape_shared_between_gate_and_extractor(
    p4_world: types.SimpleNamespace,
    payload: dict[str, Any],
    expected: dict[str, str | None],
) -> None:
    """同一份锁参文件：gate 规范集合与 extractor 读取结果逐项一致。"""
    _p4_lock_path(p4_world).write_text(
        json.dumps(payload), encoding="utf-8"
    )
    result = _p4_start(p4_world)
    assert result["lock"] == expected
    assert _load_p4_lock(p4_world.root) == expected


BAD_LOCK_SHAPES: list[Any] = [
    [],
    "torque-cand",
    3,
    {"selected": ["torque-cand"]},
    {"selected": {"torque": ["torque-cand", "position-cand"]}},
    {"selected": {"torque": 3}},
    {"selected": {"torque": True}},
    {"selected": {"unknown-mode": "torque-cand"}},
]


@pytest.mark.parametrize("payload", BAD_LOCK_SHAPES, ids=repr)
def test_p4_lock_bad_shape_rejected_by_both_sides(
    p4_world: types.SimpleNamespace, payload: Any
) -> None:
    """坏形状：gate 抛 GateError、extractor 抛 ExtractError，且都说明形状不合法。"""
    _p4_lock_path(p4_world).write_text(
        json.dumps(payload), encoding="utf-8"
    )
    with pytest.raises(GateError, match="形状不合法"):
        _p4_start(p4_world)
    with pytest.raises(ExtractError, match="形状不合法"):
        _load_p4_lock(p4_world.root)


def test_p4_lock_bad_json_rejected_by_both_sides(
    p4_world: types.SimpleNamespace,
) -> None:
    """坏 JSON：两侧都按“文件损坏”拒绝，而不是静默当成无锁参。"""
    _p4_lock_path(p4_world).write_text("{not-json", encoding="utf-8")
    with pytest.raises(GateError, match="损坏"):
        _p4_start(p4_world)
    with pytest.raises(ExtractError, match="损坏"):
        _load_p4_lock(p4_world.root)


def test_p4_lock_missing_semantics_shared(
    p4_world: types.SimpleNamespace,
) -> None:
    """文件缺失：gate 拒绝启动（P4 必须有锁参），extractor 返回 None 走 missing 语义。"""
    path = _p4_lock_path(p4_world)
    if path.exists():
        path.unlink()
    with pytest.raises(GateError, match="锁参记录"):
        _p4_start(p4_world)
    assert _load_p4_lock(p4_world.root) is None


def test_p4_lock_never_written_as_string_pseudo_candidate(
    p4_world: types.SimpleNamespace,
) -> None:
    """``[]``/``None`` 不得被字符串化成 "[]"/"None" 伪候选。"""
    _p4_lock_path(p4_world).write_text(
        json.dumps({"selected": {"torque": [], "position": None}}),
        encoding="utf-8",
    )
    result = _p4_start(p4_world)
    assert result["lock"] == {"torque": None, "position": None}
    assert _load_p4_lock(p4_world.root) == {"torque": None, "position": None}
    assert "[]" not in json.dumps(result["lock"])
