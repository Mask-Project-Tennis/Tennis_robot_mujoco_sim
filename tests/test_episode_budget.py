"""回合预算事实（``EpisodeBudgetFacts``）的纯规则矩阵与结果投影测试。

第一段（S1）覆盖 ``src.sim.episode_runtime`` 新增的冻结记录与唯一构造函数：

- 普通 / timed / 历史早退三种投影在真实模式差异（显式 cap、禁随挥、
  观察窗口 T）下的手写期望值；
- 既有 ``max_steps`` 非法值校验复用原入口错误语义（不新增阈值）；
- 冻结记录与"不持有调用方可变配置引用"。

第二段（S3）覆盖结果层（``src.sim.episode.results``）的直接 builder 合同：
显式 ``main_budget`` 原样进入 R1D artifact；早退/零执行缺省只投影
``prep.budget.legacy_early_max_steps``，正常缺省仍投影 ``prep.total_steps``。

全部用例只用字面量配置字典与手写整数期望值，不经过 Runner / 模型 /
仿真，也不调用被测投影方法来自证期望。
"""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.sim.episode_runtime import (
    EpisodeBudgetFacts,
    resolve_episode_budget_facts,
)

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for _path in (ROOT, TESTS_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# 复用「真实 R1D build_result/build_unreachable_result + fake bundle/execution」
# 的既有最小夹具，避免第二份结果构造替身与真实配置解析分叉。
from test_b1r2_m2_results import (  # 需先保证 tests 目录可导入
    _config,
    _FakeExecution,
    _FakeSimComponent,
    _make_assembly,
    _make_prep,
    _run_metrics,
)

from src.sim.episode.results import (
    build_ball_state_unavailable_result,
    build_early_stop_result,
    build_result,
    build_unreachable_result,
)

# ---------------------------------------------------------------------------
# 模式矩阵：字段语义与三种投影
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "mpc_config",
        "runtime",
        "observation_steps",
        "expected_total_horizon",
        "expected_follow_through_steps",
        "expected_requested_cap",
        "expected_main_steps",
        "expected_legacy_early_max_steps",
        "expected_ordinary_none",
        "expected_ordinary_at_t",
        "expected_timed_at_t",
        "expected_early_none",
        "expected_early_at_t",
    ),
    [
        pytest.param(
            {"total_horizon": 270, "follow_through_steps": 60},
            {},
            200,
            270,
            60,
            None,
            330,
            330,
            330,
            200,
            330,
            330,
            200,
            id="no-cap-follow-through",
        ),
        pytest.param(
            {
                "total_horizon": 270,
                "follow_through_steps": 60,
                "no_follow_through": True,
            },
            {},
            200,
            270,
            0,
            None,
            270,
            330,
            270,
            200,
            270,
            330,
            200,
            id="no-follow-through-keeps-legacy-early-value",
        ),
        pytest.param(
            {"total_horizon": 270, "follow_through_steps": 60},
            {"max_steps": 900},
            500,
            270,
            60,
            900,
            900,
            330,
            900,
            500,
            500,
            900,
            500,
            id="explicit-cap-dominates-follow-through",
        ),
        pytest.param(
            {"total_horizon": 270, "follow_through_steps": 60},
            {"max_steps": 123},
            500,
            270,
            60,
            123,
            123,
            330,
            123,
            123,
            123,
            123,
            123,
            id="cap-smaller-than-observation-window",
        ),
        pytest.param(
            {},
            {},
            200,
            200,
            0,
            None,
            200,
            200,
            200,
            200,
            200,
            200,
            200,
            id="defaults-and-observation-equals-budget",
        ),
    ],
)
def test_budget_facts_preserve_mode_matrix(
    mpc_config: dict[str, object],
    runtime: dict[str, object],
    observation_steps: int,
    expected_total_horizon: int,
    expected_follow_through_steps: int,
    expected_requested_cap: int | None,
    expected_main_steps: int,
    expected_legacy_early_max_steps: int,
    expected_ordinary_none: int,
    expected_ordinary_at_t: int,
    expected_timed_at_t: int,
    expected_early_none: int,
    expected_early_at_t: int,
) -> None:
    """手写字面量矩阵锁定 H/F/cap/B/T 的字段与三种投影语义。"""
    facts = resolve_episode_budget_facts(mpc_config=mpc_config, runtime=runtime)

    assert facts.total_horizon == expected_total_horizon
    assert facts.follow_through_steps == expected_follow_through_steps
    assert facts.requested_cap == expected_requested_cap
    assert facts.main_steps == expected_main_steps
    assert facts.legacy_early_max_steps == expected_legacy_early_max_steps

    assert facts.ordinary_main_steps(None) == expected_ordinary_none
    assert facts.ordinary_main_steps(observation_steps) == expected_ordinary_at_t
    assert facts.timed_main_steps(observation_steps) == expected_timed_at_t
    assert facts.ordinary_early_max_steps(None) == expected_early_none
    assert facts.ordinary_early_max_steps(observation_steps) == expected_early_at_t


def test_budget_facts_treat_none_follow_through_as_zero() -> None:
    """配置显式 ``follow_through_steps=None`` 按 0 处理，不当作有效随挥。"""
    facts = resolve_episode_budget_facts(
        mpc_config={"total_horizon": 200, "follow_through_steps": None},
        runtime={},
    )

    assert facts.total_horizon == 200
    assert facts.follow_through_steps == 0
    assert facts.requested_cap is None
    assert facts.main_steps == 200
    assert facts.legacy_early_max_steps == 200


# ---------------------------------------------------------------------------
# 既有非法 cap 校验复用：错误语义不新增
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_cap", [True, 0, -1, 1.5, "3"])
def test_budget_factory_reuses_existing_cap_validation(bad_cap: object) -> None:
    """非法 ``max_steps`` 经唯一工厂抛原 ``ValueError`` 文字（无新阈值）。"""
    with pytest.raises(ValueError, match="max_steps 必须是正整数"):
        resolve_episode_budget_facts(
            mpc_config={"total_horizon": 270, "follow_through_steps": 60},
            runtime={"max_steps": bad_cap},
        )


# ---------------------------------------------------------------------------
# 冻结与调用方隔离
# ---------------------------------------------------------------------------


def test_budget_facts_are_frozen() -> None:
    """字段赋值抛 ``FrozenInstanceError``（记录不可变）。"""
    facts = resolve_episode_budget_facts(
        mpc_config={"total_horizon": 200, "follow_through_steps": 0},
        runtime={},
    )

    with pytest.raises(FrozenInstanceError):
        facts.main_steps = 1
    with pytest.raises(FrozenInstanceError):
        facts.total_horizon = 1


def test_budget_facts_do_not_hold_mutable_config_references() -> None:
    """构造后修改传入 ``mpc_config`` / ``runtime`` 字典不影响已构造记录。"""
    mpc_config: dict[str, object] = {
        "total_horizon": 270,
        "follow_through_steps": 60,
    }
    runtime: dict[str, object] = {"max_steps": 900}

    facts = resolve_episode_budget_facts(mpc_config=mpc_config, runtime=runtime)

    mpc_config["total_horizon"] = 1
    mpc_config["follow_through_steps"] = 2
    mpc_config["no_follow_through"] = True
    runtime["max_steps"] = 5

    assert facts == EpisodeBudgetFacts(
        total_horizon=270,
        follow_through_steps=60,
        requested_cap=900,
        main_steps=900,
        legacy_early_max_steps=330,
    )
    assert facts.ordinary_main_steps(None) == 900
    assert facts.ordinary_early_max_steps(None) == 900


# ---------------------------------------------------------------------------
# S3：结果层预算投影（直接 builder 合同）
# ---------------------------------------------------------------------------


def _r1d_result_prep(
    *,
    budget: EpisodeBudgetFacts,
    total_steps: int = 270,
) -> SimpleNamespace:
    """构造真实 R1D 结果构造链所需的最小 ``prep`` 替身（显式预算事实）。

    配置的 ``mpc`` 节故意置空：结果层不应再从配置推算主段预算，缺省投影
    只能来自 ``prep.budget``（早退）或 ``prep.total_steps``（正常）。

    Args:
        budget: 准备阶段已确定的预算事实（测试用字面量显式构造）。
        total_steps: 正常路径准备阶段旧字段 ``total_steps``（B 的旧投影）。

    Returns:
        覆盖 ``build_result`` / 三个早退 builder 读取字段的 prep 替身。
    """
    config = replace(_config(), mpc_config={})
    prep = _make_prep(config)
    prep.total_steps = total_steps
    prep.budget = budget
    prep.rng = np.random.default_rng(0)
    prep.target_center = np.zeros(3, dtype=np.float64)
    prep.workspace_radius = 0.5
    prep.workspace_center = None
    prep.backend = {"solver": "test"}
    prep.hit_info = None
    prep.physics_snapshot = None
    return prep


def _build_normal_result(
    *, prep: SimpleNamespace, main_budget: int | None = None,
) -> Any:
    """用真实 ``build_result`` 构造 R1D 结果；``main_budget`` 缺省时不传。"""
    kwargs: dict[str, Any] = {}
    if main_budget is not None:
        kwargs["main_budget"] = main_budget
    return build_result(
        prep=prep,
        assembly=_make_assembly(_FakeSimComponent()),
        run_metrics=_run_metrics(),
        x_current=np.zeros(_FakeExecution.NX, dtype=np.float64),
        t_total_start=0.0,
        t_mpc_end=0.01,
        post_hit_steps=0,
        post_hit_skipped_reason=None,
        dump_trajectory=None,
        **kwargs,
    )


def _episode_max_steps(result: Any) -> int:
    """取结果中 R1D artifact 报告的 ``episode.max_steps``。"""
    return result.metrics["r1d_artifact"]["episode"]["max_steps"]


def test_result_budget_projection_preserves_legacy_defaults() -> None:
    """S3：结果层只投影显式整数或已准备预算事实，缺省保持旧报告值。

    1. 显式 ``main_budget``：正常、不可达、球状态未就绪、准备边界早退四条
       真实构造路径都把它原样写入 ``r1d_artifact.episode.max_steps``；fixture
       的 ``mpc`` 配置节为空，证明结果层不再从配置预算字段推算。
    2. 早退/零执行缺省：只投影 ``prep.budget.legacy_early_max_steps``。
       取 H=270、原始 F=60、``no_follow_through=true``：有效 F=0（实际主段
       预算 270），历史展示值仍为 330。
    3. 正常 ``build_result`` 缺省：仍投影 ``prep.total_steps``（270），不读
       预算记录的主段字段。
    4. 早退结果的 artifact episode 键集合/类型、失败原因与实际零步保持现行为。
    """
    budget = EpisodeBudgetFacts(
        total_horizon=270,
        follow_through_steps=0,
        requested_cap=None,
        main_steps=270,
        legacy_early_max_steps=330,
    )

    # 1) 显式整数：四条真实结果构造路径原样进入 artifact。
    assert _episode_max_steps(
        _build_normal_result(
            prep=_r1d_result_prep(budget=budget), main_budget=123
        )
    ) == 123
    for explicit_result in (
        build_unreachable_result(
            _r1d_result_prep(budget=budget), main_budget=123
        ),
        build_ball_state_unavailable_result(
            _r1d_result_prep(budget=budget), main_budget=123
        ),
        build_early_stop_result(
            _r1d_result_prep(budget=budget), cause="timed_out", main_budget=123
        ),
    ):
        assert _episode_max_steps(explicit_result) == 123

    # 2) 早退与零执行缺省：只有 legacy 历史展示值 330，不读配置（配置为空）。
    unreachable = build_unreachable_result(_r1d_result_prep(budget=budget))
    episode = unreachable.metrics["r1d_artifact"]["episode"]
    assert episode["max_steps"] == 330
    assert type(episode["max_steps"]) is int
    assert set(episode) == {
        "max_steps",
        "total_steps",
        "safe_steps",
        "mpc_done",
        "first_plan_ms",
        "wall_time_s",
        "failure_reason",
    }
    assert type(episode["total_steps"]) is int
    assert type(episode["safe_steps"]) is int
    assert type(episode["mpc_done"]) is bool
    assert type(episode["first_plan_ms"]) is float
    assert type(episode["wall_time_s"]) is float
    assert episode["failure_reason"] == "ball_unreachable"
    assert unreachable.metrics["failure_reason"] == "ball_unreachable"
    assert unreachable.metrics["total_steps"] == 0
    assert unreachable.metrics["safe_steps"] == 0

    unavailable = build_ball_state_unavailable_result(
        _r1d_result_prep(budget=budget),
        run_metrics={
            "total_steps": 0,
            "safe_steps": 0,
            "error": "no_ball",
            "stop_reason": "no_ball",
            "unsafe": False,
        },
    )
    assert _episode_max_steps(unavailable) == 330
    assert unavailable.metrics["failure_reason"] == "ball_state_unavailable"
    assert unavailable.metrics["unreachable"] is False
    assert unavailable.metrics["total_steps"] == 0

    early_stop = build_early_stop_result(
        _r1d_result_prep(budget=budget), cause="timed_out"
    )
    assert _episode_max_steps(early_stop) == 330
    assert early_stop.metrics["failure_reason"] == "wall_timeout"
    assert early_stop.metrics["timed_out"] is True
    assert early_stop.metrics["total_steps"] == 0

    # 3) 正常缺省：仍投影 prep.total_steps=270（不改成读 budget.main_steps）。
    default_normal = _build_normal_result(
        prep=_r1d_result_prep(budget=budget, total_steps=270)
    )
    assert _episode_max_steps(default_normal) == 270
    assert (
        default_normal.metrics["r1d_artifact"]["episode"]["total_steps"]
        == _run_metrics()["total_steps"]
    )
