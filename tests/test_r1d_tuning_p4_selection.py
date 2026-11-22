"""P4 锁参规范化函数 ``normalize_p4_selection`` 的形状契约测试。

该函数是门禁与提取器共用的唯一形状解析实现：测试覆盖直接 mode 映射与
``{"selected": ...}`` 包裹对象两种顶层形状、None/列表/字符串的规范化、以及
两类损坏输入（顶层/selected 非映射、未知 mode、多项列表、非字符串值）。
测试纯内存执行，不读锁参文件、不看 P3 决策、不跑 campaign。
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.exp.r1d_tuning_schema import MODES, normalize_p4_selection

TORQUE_ID = "torque-00a3d03eb5c9edf4"
POSITION_ID = "position-9a687629c45c650b"


def test_direct_mapping_normalizes_strings() -> None:
    """直接 mode 映射：字符串候选原样保留，返回同序新字典。"""
    payload = {"torque": TORQUE_ID, "position": POSITION_ID}
    assert normalize_p4_selection(payload) == {
        "torque": TORQUE_ID,
        "position": POSITION_ID,
    }


def test_wrapped_selected_is_unwrapped() -> None:
    """含 selected 的包裹对象只解析 selected，其余键忽略。"""
    payload = {"selected": {"torque": TORQUE_ID}, "note": "ignored"}
    assert normalize_p4_selection(payload) == {"torque": TORQUE_ID}


def test_direct_and_wrapped_shapes_are_equivalent() -> None:
    """同一 mode 值在两种顶层形状下的规范化结果一致。"""
    values = {mode: value for mode, value in zip(MODES, (TORQUE_ID, None))}
    assert normalize_p4_selection(dict(values)) == normalize_p4_selection(
        {"selected": dict(values)}
    )


def test_none_and_empty_list_normalize_to_none() -> None:
    """None 与 [] 都表示该模式未锁参。"""
    payload = {"torque": None, "position": []}
    assert normalize_p4_selection(payload) == {"torque": None, "position": None}


def test_single_element_string_list_unwraps() -> None:
    """单元素字符串列表是历史落盘形状，必须解包成字符串而不是 str() 化。"""
    payload = {"torque": [TORQUE_ID], "position": [POSITION_ID]}
    assert normalize_p4_selection(payload) == {
        "torque": TORQUE_ID,
        "position": POSITION_ID,
    }


def test_empty_string_is_preserved_not_none() -> None:
    """空字符串不被偷偷转成 None，随后仍由候选合法性检查拒绝。"""
    assert normalize_p4_selection({"torque": ""}) == {"torque": ""}


def test_missing_mode_is_not_filled() -> None:
    """缺失的 mode 不补 None，调用方沿用 dict.get 的旧语义。"""
    result = normalize_p4_selection({"position": POSITION_ID})
    assert result == {"position": POSITION_ID}
    assert MODES[0] not in result
    assert normalize_p4_selection({}) == {}
    assert normalize_p4_selection({"selected": {}}) == {}


def test_input_order_is_preserved() -> None:
    """返回字典按输入顺序排列，方便调用方逐模式比较。"""
    payload = {"position": POSITION_ID, "torque": TORQUE_ID}
    assert list(normalize_p4_selection(payload)) == ["position", "torque"]


def test_multiple_candidate_list_is_rejected() -> None:
    """多个候选的列表不能静默截断或 str() 化。"""
    with pytest.raises(ValueError, match="0/1"):
        normalize_p4_selection({"torque": [TORQUE_ID, POSITION_ID]})
    with pytest.raises(ValueError, match="0/1"):
        normalize_p4_selection({"selected": {"position": ["a", "b", "c"]}})


@pytest.mark.parametrize(
    "value",
    [1, 1.5, True, None, {"candidate": TORQUE_ID}, ("a",), b"a"],
)
def test_non_string_list_element_is_rejected(value: object) -> None:
    """单元素列表中的元素必须是字符串，其他类型一律拒绝。"""
    with pytest.raises(ValueError):
        normalize_p4_selection({"torque": [value]})


@pytest.mark.parametrize("value", [True, 1, 1.5, {"candidate": TORQUE_ID}, ()])
def test_unsupported_scalar_value_is_rejected(value: object) -> None:
    """只接受字符串/None/list，其他标量类型一律拒绝。"""
    with pytest.raises(ValueError, match="值类型不支持"):
        normalize_p4_selection({"torque": value})


def test_unknown_mode_is_rejected() -> None:
    """未知 mode 键必须拒绝，不能静默忽略或正常化。"""
    with pytest.raises(ValueError, match="未知 mode"):
        normalize_p4_selection({"unknown": TORQUE_ID})
    with pytest.raises(ValueError, match="未知 mode"):
        normalize_p4_selection({"torque": TORQUE_ID, "unknown": None})
    with pytest.raises(ValueError, match="未知 mode"):
        normalize_p4_selection({"selected": {"unknown": [TORQUE_ID]}})


@pytest.mark.parametrize("payload", [None, [], "torque", 1, 1.5, (TORQUE_ID,)])
def test_broken_top_level_is_rejected(payload: object) -> None:
    """顶层不是映射（含损坏 JSON 的标量/数组）必须抛 ValueError。"""
    with pytest.raises(ValueError, match="顶层"):
        normalize_p4_selection(payload)


@pytest.mark.parametrize("selected", [None, [], "torque-aaa", 1, [TORQUE_ID]])
def test_broken_selected_is_rejected(selected: object) -> None:
    """selected 非映射（字符串/数组/null）必须抛 ValueError。"""
    with pytest.raises(ValueError, match="selected"):
        normalize_p4_selection({"selected": selected})


def test_errors_are_exactly_value_error() -> None:
    """门禁与提取器共用该函数，异常类型固定为内置 ValueError。"""
    with pytest.raises(ValueError) as excinfo:
        normalize_p4_selection({"unknown": TORQUE_ID})
    assert type(excinfo.value) is ValueError
    with pytest.raises(ValueError) as excinfo:
        normalize_p4_selection({"torque": [TORQUE_ID, "x"]})
    assert type(excinfo.value) is ValueError


def test_input_is_not_mutated() -> None:
    """规范化不修改调用方传入的对象，列表也不会被就地替换。"""
    payload = {"torque": [TORQUE_ID], "position": None}
    snapshot = copy.deepcopy(payload)
    result = normalize_p4_selection(payload)
    assert payload == snapshot
    assert result is not payload
    assert result["torque"] == TORQUE_ID


def test_normalization_is_idempotent() -> None:
    """规范化结果再次输入必须得到同一结果。"""
    payload = {"torque": [TORQUE_ID], "position": []}
    once = normalize_p4_selection(payload)
    assert normalize_p4_selection(once) == once


def test_values_are_strings_or_none() -> None:
    """返回值只包含单个候选 ID 字符串或 None，绝不出现列表/其他类型。"""
    result = normalize_p4_selection(
        {"torque": [TORQUE_ID], "position": []}
    )
    assert set(result) <= set(MODES)
    assert all(
        value is None or isinstance(value, str) for value in result.values()
    )
