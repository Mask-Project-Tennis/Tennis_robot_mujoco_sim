"""T7：关节参考目标（tens_joint_reference 的参考项）与输入快照契约测试。

契约来源：``.workflow/objective-refactor-v1/objective-refactor-plan.md`` Task7 与
design 第二阶段参考轨迹/产物。本文件只使用 ``src.ilqt.objectives.reference``
的公开入口，不复制实现：

- ``load_joint_reference(path)`` 一次读盘 → 字节哈希 → YAML 解析 → 输入快照；
- ``JointReference.from_snapshot`` 纯内存视图，不再次解析/读盘；
- ``window(start_step, horizon, dt, joint_names)`` 只做原始行切片，返回只读
  ``(horizon+1, NQ)``，不插值/不补帧；
- 运行项 ``0.5*Qr*Σ_k||q_k-q_ref,k||²``、终端项 ``0.5*Qf*||q_N-q_ref,N||²``，
  导数为手算解析式（这里用独立中心差分核验），作为额外终端项进入
  ``CompositeCost`` 时不得被 softmin 吞掉。

数值期望全部来自设计文档公式与本文件独立实现（中心差分/显式求和），
不使用被检对象的求导结果生成期望。
"""

from __future__ import annotations

import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ilqt.objectives.reference import (
    JOINT_REFERENCE_ROLE,
    JointReference,
    JointReferenceRunningTerm,
    JointReferenceTerminalTerm,
    load_joint_reference,
)

_JOINT_NAMES: tuple[str, ...] = (
    "r_joint1",
    "r_joint2",
    "r_joint3",
    "r_joint4",
    "r_joint5",
    "r_joint6",
)
_NQ = len(_JOINT_NAMES)
_NX = 2 * _NQ
_NU = _NQ
_DT = 0.02
_ROWS = 8
_FD_EPSILONS: tuple[float, ...] = (1e-6, 5e-6)


# ---------------------------------------------------------------------------
# 参考输入 fixture（真实 YAML 文件，走公开加载入口）
# ---------------------------------------------------------------------------


def _q_ref(rows: int = _ROWS, *, scale: float = 0.1, offset: float = 0.05) -> np.ndarray:
    """确定性的参考关节轨迹：行号=回合绝对控制步，列=关节顺序。"""
    row_basis = np.arange(rows, dtype=np.float64)[:, np.newaxis]
    col_basis = np.arange(_NQ, dtype=np.float64)[np.newaxis, :]
    return offset + scale * (row_basis + 0.25 * col_basis)


def _reference_payload(
    *,
    q_ref: np.ndarray | None = None,
    joint_names: tuple[str, ...] = _JOINT_NAMES,
    dt: float = _DT,
    schema_version: Any = 1,
) -> dict[str, Any]:
    """构造一份合法参考 YAML 的字典表示。"""
    array = _q_ref() if q_ref is None else np.asarray(q_ref, dtype=np.float64)
    return {
        "schema_version": schema_version,
        "dt": float(dt),
        "joint_names": list(joint_names),
        "q_ref": array.tolist(),
    }


def _write_reference(
    directory: Path,
    payload: dict[str, Any],
    *,
    name: str = "joint_reference.yaml",
) -> Path:
    """把参考输入写成真实 YAML 文件并返回路径。"""
    path = directory / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _load(tmp_path: Path, payload: dict[str, Any] | None = None) -> Any:
    """写 fixture 并走公开加载入口。"""
    path = _write_reference(tmp_path, payload or _reference_payload())
    return load_joint_reference(path)


def _reference(tmp_path: Path, payload: dict[str, Any] | None = None) -> Any:
    """加载并构造成纯内存参考视图。"""
    return JointReference.from_snapshot(_load(tmp_path, payload))


# ---------------------------------------------------------------------------
# 测试替身：不需要 FK 的最小 env / 击球项
# ---------------------------------------------------------------------------


class _NoFkEnv:
    """CompositeCost/FKContext 需要的最小环境替身（不会被真正做 FK）。

    ``needs_fk=False`` 的项不会触发 ``env.set_arm_state``；但 Tube softmin 路径
    会经共享 FKContext 查询末端量，因此这里给出固定的零位几何。
    """

    def __init__(self) -> None:
        self.NQ = _NQ
        self.NX = _NX
        self.NU = _NU
        self._x = np.zeros(_NX)

    def set_arm_state(self, x: np.ndarray) -> None:
        self._x = np.asarray(x, dtype=np.float64)

    def get_ee_pos(self) -> np.ndarray:
        return np.zeros(3)

    def get_ee_vel(self) -> np.ndarray:
        return np.zeros(3)

    def get_ee_jacp(self) -> np.ndarray:
        return np.zeros((3, _NQ))

    def get_ee_jacr(self) -> np.ndarray:
        return np.zeros((3, _NQ))

    def get_ee_normal(self) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0])


@dataclass(frozen=True)
class _FakeTerminalDerivatives:
    """CompositeCost 只读取 ``l_x``/``l_xx`` 两个字段。"""

    l_x: np.ndarray
    l_xx: np.ndarray


class _FakeHitTerminal:
    """假击球终端：有 CompositeCost 兼容属性、无需 FK、代价可独立复算。"""

    needs_fk = False

    def __init__(self) -> None:
        self.p_hit = np.array([0.1, -0.2, 0.3])
        self.v_hit = np.array([0.4, 0.0, -0.1])
        self.Q_p = np.diag([80.0, 90.0, 70.0])
        self.Q_v = np.diag([2.0, 3.0, 2.5])
        self.Q_n = 0.0
        self.n_des: np.ndarray | None = None

    def terminal_cost(self, x: np.ndarray, fk: Any) -> float:
        # 用状态前 3 维充当“位置”，只为制造一个非零、可复算的终端代价。
        residual = np.asarray(x, dtype=np.float64)[:3] - self.p_hit
        return float(0.5 * residual @ self.Q_p @ residual)

    def terminal_derivatives(self, x: np.ndarray, fk: Any) -> _FakeTerminalDerivatives:
        l_x = np.zeros(_NX)
        l_x[:3] = self.Q_p @ (np.asarray(x, dtype=np.float64)[:3] - self.p_hit)
        l_xx = np.zeros((_NX, _NX))
        l_xx[:3, :3] = self.Q_p
        return _FakeTerminalDerivatives(l_x=l_x, l_xx=l_xx)


def _make_tube(horizon: int) -> Any:
    """构造多候选 HittingTube（softmin 生效需要候选数 > 1）。"""
    from src.ilqt.tube_types import HittingTube

    k_candidates = np.array([1, 2, 3], dtype=np.int64)
    p_ball = np.array(
        [
            [0.30, 0.00, 0.10],
            [0.32, 0.02, 0.12],
            [0.34, 0.04, 0.14],
        ]
    )
    v_racket = np.array(
        [
            [0.50, -0.10, 0.20],
            [0.52, -0.08, 0.22],
            [0.54, -0.06, 0.24],
        ]
    )
    n_racket = np.tile(np.array([0.0, 0.0, 1.0]), (3, 1))
    v_ball = np.tile(np.array([0.1, -2.0, 0.3]), (3, 1))
    return HittingTube(
        k_candidates=k_candidates,
        p_racket_des=p_ball,
        v_racket_des=v_racket,
        n_racket_des=n_racket,
        p_ball=p_ball,
        v_ball=v_ball,
        weights=np.array([0.3, 0.4, 0.3]),
        best_k=2,
    )


# ---------------------------------------------------------------------------
# 独立数值 oracle
# ---------------------------------------------------------------------------


def _independent_running_sum(
    x: np.ndarray, start_step: int, horizon: int, q_ref: np.ndarray, weight: float
) -> float:
    """独立实现运行项整条窗口公式（单状态逐步求和）。"""
    total = 0.0
    for k in range(horizon):
        dq = np.asarray(x, dtype=np.float64)[:_NQ] - q_ref[start_step + k]
        total += 0.5 * weight * float(dq @ dq)
    return total


def _central_gradient(fn: Any, x: np.ndarray, epsilon: float) -> np.ndarray:
    """独立中心差分梯度（逐坐标，与生产求导无关）。"""
    gradient = np.zeros_like(x, dtype=np.float64)
    for i in range(x.size):
        step = np.zeros_like(x, dtype=np.float64)
        step[i] = epsilon
        gradient[i] = (fn(x + step) - fn(x - step)) / (2.0 * epsilon)
    return gradient


def _assert_gradient_matches_fd(
    analytic: np.ndarray,
    fn: Any,
    x: np.ndarray,
    *,
    atol: float = 1e-6,
) -> None:
    """在两个扰动步长下把解析梯度与中心差分对照（稳定区检查）。"""
    for epsilon in _FD_EPSILONS:
        numeric = _central_gradient(fn, x, epsilon)
        np.testing.assert_allclose(
            analytic,
            numeric,
            rtol=0.0,
            atol=atol,
            err_msg=f"解析梯度与中心差分不一致（epsilon={epsilon}）",
        )


# ---------------------------------------------------------------------------
# 加载与快照语义
# ---------------------------------------------------------------------------


def test_load_joint_reference_reads_bytes_once_and_hashes(tmp_path: Path) -> None:
    """加载只读一次字节，哈希为加载时内容，role/source_path/data 正确。"""
    path = _write_reference(tmp_path, _reference_payload())
    raw = path.read_bytes()
    expected_sha = hashlib.sha256(raw).hexdigest()

    read_calls: list[int] = []
    original_read_bytes = Path.read_bytes

    def counting_read_bytes(self: Path) -> bytes:
        if self.resolve() == path.resolve():
            read_calls.append(1)
        return original_read_bytes(self)

    Path.read_bytes = counting_read_bytes  # type: ignore[method-assign]
    try:
        snapshot = load_joint_reference(path)
    finally:
        Path.read_bytes = original_read_bytes  # type: ignore[method-assign]

    assert len(read_calls) == 1, "load_joint_reference 必须只读取源文件一次"
    assert snapshot.role == JOINT_REFERENCE_ROLE
    assert Path(snapshot.source_path) == path
    assert snapshot.sha256 == expected_sha
    assert snapshot.raw_bytes == raw
    assert float(snapshot.data["dt"]) == pytest.approx(_DT)
    assert tuple(snapshot.data["joint_names"]) == _JOINT_NAMES
    np.testing.assert_allclose(np.asarray(snapshot.data["q_ref"], dtype=np.float64), _q_ref())


def test_window_slices_absolute_steps_without_interpolation(tmp_path: Path) -> None:
    """request_step=3、horizon=2 取原始第 3/4/5 行，形状 (N+1, NQ)、只读。"""
    reference = _reference(tmp_path)
    window = reference.window(
        start_step=3, horizon=2, dt=_DT, joint_names=_JOINT_NAMES
    )

    assert window.shape == (3, _NQ)
    np.testing.assert_array_equal(window, _q_ref()[3:6])
    assert not window.flags.writeable, "window 返回数组必须只读"
    with pytest.raises(ValueError):
        window[0, 0] = 1.0


def test_window_does_not_read_disk_and_ignores_source_changes(tmp_path: Path) -> None:
    """同回合两次窗口不读盘；加载后修改/删除源文件不影响已加载参考。"""
    path = _write_reference(tmp_path, _reference_payload())
    snapshot = load_joint_reference(path)
    reference = JointReference.from_snapshot(snapshot)
    first = reference.window(
        start_step=1, horizon=3, dt=_DT, joint_names=_JOINT_NAMES
    ).copy()

    # 加载之后禁止任何磁盘读取：把 Path.read_bytes 变成必失败。
    original_read_bytes = Path.read_bytes

    def forbidden_read_bytes(self: Path) -> bytes:  # pragma: no cover - 触发即失败
        raise AssertionError(f"参考窗口不得再次读取源文件：{self}")

    Path.read_bytes = forbidden_read_bytes  # type: ignore[method-assign]
    try:
        second = JointReference.from_snapshot(snapshot).window(
            start_step=2, horizon=2, dt=_DT, joint_names=_JOINT_NAMES
        )
    finally:
        Path.read_bytes = original_read_bytes  # type: ignore[method-assign]
    np.testing.assert_array_equal(second, _q_ref()[2:5])
    np.testing.assert_array_equal(first, _q_ref()[1:5])

    # 加载后改写并删除源文件：已加载窗口值不变。
    changed = _reference_payload(q_ref=_q_ref() + 10.0)
    path.write_text(yaml.safe_dump(changed, sort_keys=False), encoding="utf-8")
    np.testing.assert_array_equal(
        reference.window(start_step=1, horizon=3, dt=_DT, joint_names=_JOINT_NAMES),
        _q_ref()[1:5],
    )
    path.unlink()
    np.testing.assert_array_equal(
        reference.window(start_step=0, horizon=1, dt=_DT, joint_names=_JOINT_NAMES),
        _q_ref()[0:2],
    )


def test_new_load_after_source_change_gets_new_hash(tmp_path: Path) -> None:
    """新回合重新加载：改文件后重新读盘，内容与哈希都更新（不是缓存）。"""
    path = _write_reference(tmp_path, _reference_payload())
    first = load_joint_reference(path)

    shifted = _q_ref() + 0.5
    path.write_text(
        yaml.safe_dump(_reference_payload(q_ref=shifted), sort_keys=False),
        encoding="utf-8",
    )
    second = load_joint_reference(path)

    assert second.sha256 != first.sha256
    np.testing.assert_allclose(
        np.asarray(second.data["q_ref"], dtype=np.float64), shifted
    )
    np.testing.assert_allclose(
        np.asarray(first.data["q_ref"], dtype=np.float64), _q_ref()
    )


def test_window_returns_defensive_copy(tmp_path: Path) -> None:
    """调用方修改返回数组（甚至解除只读）不影响快照内容。"""
    reference = _reference(tmp_path)
    window = reference.window(
        start_step=0, horizon=2, dt=_DT, joint_names=_JOINT_NAMES
    )
    mutable = np.array(window, copy=True)
    mutable[0, 0] = 123.0
    np.testing.assert_array_equal(
        reference.window(start_step=0, horizon=2, dt=_DT, joint_names=_JOINT_NAMES),
        _q_ref()[0:3],
    )


# ---------------------------------------------------------------------------
# 严格拒绝：dt / 关节顺序 / 覆盖不足 / 输入内容
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dt",
    [np.float64(0.021), np.float64(0.0199), np.float64(0.0200001)],
)
def test_window_rejects_mismatched_dt(tmp_path: Path, dt: np.float64) -> None:
    """dt 与输入不一致必须报错（不插值、不近似换算）。"""
    reference = _reference(tmp_path)
    with pytest.raises(ValueError, match="dt"):
        reference.window(start_step=0, horizon=2, dt=float(dt), joint_names=_JOINT_NAMES)


def test_window_rejects_mismatched_joint_order(tmp_path: Path) -> None:
    """关节名顺序不符必须报错（含顺序交换，不只是集合比较）。"""
    reference = _reference(tmp_path)
    swapped = (list(reversed(_JOINT_NAMES)))[:]
    with pytest.raises(ValueError, match="关节"):
        reference.window(
            start_step=0, horizon=2, dt=_DT, joint_names=tuple(swapped)
        )
    renamed = ("x_joint1",) + _JOINT_NAMES[1:]
    with pytest.raises(ValueError):
        reference.window(start_step=0, horizon=2, dt=_DT, joint_names=renamed)


@pytest.mark.parametrize("start_step", [-1, 1.5, True])
def test_window_rejects_invalid_start_step(tmp_path: Path, start_step: Any) -> None:
    """start_step 必须是非负整数。"""
    reference = _reference(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        reference.window(
            start_step=start_step, horizon=2, dt=_DT, joint_names=_JOINT_NAMES
        )


@pytest.mark.parametrize("horizon", [0, -1, 2.0, False])
def test_window_rejects_invalid_horizon(tmp_path: Path, horizon: Any) -> None:
    """horizon 必须是 >=1 的整数。"""
    reference = _reference(tmp_path)
    with pytest.raises((TypeError, ValueError)):
        reference.window(
            start_step=0, horizon=horizon, dt=_DT, joint_names=_JOINT_NAMES
        )


def test_window_rejects_insufficient_coverage(tmp_path: Path) -> None:
    """覆盖不足（缺帧）必须报错，不补帧、不裁剪。"""
    reference = _reference(tmp_path)  # 8 行，有效绝对步 0..7
    # start=4, horizon=4 需要第 4..8 行 → 越界一帧。
    with pytest.raises(ValueError, match="覆盖|缺帧|行"):
        reference.window(
            start_step=4, horizon=4, dt=_DT, joint_names=_JOINT_NAMES
        )
    # 恰好覆盖最后一行是允许的。
    tail = reference.window(
        start_step=5, horizon=2, dt=_DT, joint_names=_JOINT_NAMES
    )
    np.testing.assert_array_equal(tail, _q_ref()[5:8])


def _mutate(payload: dict[str, Any], mutation: Any) -> dict[str, Any]:
    """对合法 payload 做一次深拷贝后施加破坏操作。"""
    import copy

    broken = copy.deepcopy(payload)
    mutation(broken)
    return broken


@pytest.mark.parametrize(
    ("name", "mutation"),
    [
        ("missing_schema_version", lambda p: p.pop("schema_version")),
        ("wrong_schema_version", lambda p: p.__setitem__("schema_version", 2)),
        ("bool_schema_version", lambda p: p.__setitem__("schema_version", True)),
        ("missing_dt", lambda p: p.pop("dt")),
        ("zero_dt", lambda p: p.__setitem__("dt", 0.0)),
        ("negative_dt", lambda p: p.__setitem__("dt", -0.02)),
        ("string_dt", lambda p: p.__setitem__("dt", "0.02")),
        ("nan_dt", lambda p: p.__setitem__("dt", float("nan"))),
        ("missing_joint_names", lambda p: p.pop("joint_names")),
        ("empty_joint_names", lambda p: p.__setitem__("joint_names", [])),
        ("short_joint_names", lambda p: p.__setitem__("joint_names", ["r_joint1"])),
        (
            "duplicate_joint_names",
            lambda p: p.__setitem__("joint_names", list(_JOINT_NAMES[:-1]) + ["r_joint1"]),
        ),
        ("missing_q_ref", lambda p: p.pop("q_ref")),
        ("flat_q_ref", lambda p: p.__setitem__("q_ref", [0.1] * _NQ)),
        (
            "q_ref_column_mismatch",
            lambda p: p.__setitem__(
                "q_ref", np.zeros((_ROWS, _NQ - 1), dtype=np.float64).tolist()
            ),
        ),
        (
            "q_ref_nan",
            lambda p: p.__setitem__(
                "q_ref",
                np.where(
                    np.arange(_ROWS * _NQ).reshape(_ROWS, _NQ) == 3,
                    np.nan,
                    _q_ref(),
                ).tolist(),
            ),
        ),
        (
            "q_ref_inf",
            lambda p: p.__setitem__(
                "q_ref",
                np.where(
                    np.arange(_ROWS * _NQ).reshape(_ROWS, _NQ) == 5,
                    np.inf,
                    _q_ref(),
                ).tolist(),
            ),
        ),
        ("q_ref_scalar", lambda p: p.__setitem__("q_ref", 0.1)),
        ("unknown_key", lambda p: p.__setitem__("q_ref_velocity", [[0.0] * _NQ])),
        ("root_not_mapping", lambda p: p.clear()),
    ],
)
def test_loader_rejects_invalid_reference_inputs(
    tmp_path: Path, name: str, mutation: Any
) -> None:
    """加载器严格拒绝缺失/版本/NaN/非二维/列宽/未知键等非法输入。"""
    payload = _mutate(_reference_payload(), mutation)
    path = _write_reference(tmp_path, payload, name=f"{name}.yaml")
    with pytest.raises((ValueError, TypeError)):
        load_joint_reference(path)


def test_loader_rejects_non_yaml_and_missing_file(tmp_path: Path) -> None:
    """非 YAML/非映射根与文件缺失必须显式失败。"""
    broken = tmp_path / "broken.yaml"
    broken.write_text("schema_version: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_joint_reference(broken)

    list_root = tmp_path / "list.yaml"
    list_root.write_text(yaml.safe_dump([1, 2, 3]), encoding="utf-8")
    with pytest.raises((ValueError, TypeError)):
        load_joint_reference(list_root)

    with pytest.raises((FileNotFoundError, OSError)):
        load_joint_reference(tmp_path / "absent.yaml")


# ---------------------------------------------------------------------------
# 参考项：值/梯度与独立差分
# ---------------------------------------------------------------------------


def _terms(tmp_path: Path, *, Qr: float = 4.0, Qf: float = 2.5) -> tuple[Any, Any, Any]:
    """构造 (window, running term, terminal term)。"""
    reference = _reference(tmp_path)
    window = reference.window(
        start_step=2, horizon=4, dt=_DT, joint_names=_JOINT_NAMES
    )
    return window, JointReferenceRunningTerm(window, Qr), JointReferenceTerminalTerm(
        window, Qf
    )


def _random_state(seed: int = 20261130) -> tuple[np.ndarray, np.ndarray]:
    """构造非零状态/控制，避免全零掩盖错误。"""
    rng = np.random.default_rng(seed)
    x = rng.normal(scale=0.2, size=_NX)
    u = rng.normal(scale=0.1, size=_NU)
    return x, u


def test_running_term_cost_matches_independent_sum(tmp_path: Path) -> None:
    """运行项逐步代价与整条窗口公式都等于独立实现。"""
    window, running, _terminal = _terms(tmp_path, Qr=4.0)
    x, u = _random_state()
    q_ref_window = np.asarray(window, dtype=np.float64)

    per_stage = 0.0
    for k in range(4):
        value = running.running_cost(x, u, k, None)
        expected = 0.5 * 4.0 * float(
            (x[:_NQ] - q_ref_window[k]) @ (x[:_NQ] - q_ref_window[k])
        )
        assert value == pytest.approx(expected, abs=0.0, rel=0.0)
        per_stage += value
    assert per_stage == pytest.approx(
        _independent_running_sum(x, 2, 4, np.asarray(_q_ref()), 4.0),
        abs=0.0,
        rel=0.0,
    )


def test_terminal_term_cost_matches_independent_value(tmp_path: Path) -> None:
    """终端项等于 0.5*Qf*||q_N - q_ref,N||²（独立实现）。"""
    window, _running, terminal = _terms(tmp_path, Qf=2.5)
    x, _u = _random_state()
    q_ref_window = np.asarray(window, dtype=np.float64)
    dq = x[:_NQ] - q_ref_window[window.shape[0] - 1]
    expected = 0.5 * 2.5 * float(dq @ dq)
    assert terminal.terminal_cost(x, None) == pytest.approx(expected, abs=0.0, rel=0.0)


def test_running_term_gradient_and_hessian(tmp_path: Path) -> None:
    """运行项手算梯度/二阶与独立中心差分、显式二次型对照。"""
    _window, running, _terminal = _terms(tmp_path, Qr=4.0)
    x, u = _random_state()

    derivatives = running.running_derivatives(x, u, 1, None)
    l_x = np.asarray(derivatives.l_x, dtype=np.float64)
    l_u = np.asarray(derivatives.l_u, dtype=np.float64)
    l_ux = np.asarray(derivatives.l_ux, dtype=np.float64)
    l_uu = np.asarray(derivatives.l_uu, dtype=np.float64)
    l_xx = np.asarray(derivatives.l_xx, dtype=np.float64)

    for epsilon in _FD_EPSILONS:
        _assert_gradient_matches_fd(
            l_x, lambda state: running.running_cost(state, u, 1, None), x
        )
    # 只依赖 q 的前 NQ 维，其余状态/控制梯度为零。
    np.testing.assert_array_equal(l_x[_NQ:], np.zeros(_NQ))
    np.testing.assert_array_equal(l_u, np.zeros(_NU))
    np.testing.assert_array_equal(l_ux, np.zeros((_NU, _NX)))
    np.testing.assert_array_equal(l_uu, np.zeros((_NU, _NU)))

    expected_hessian = np.zeros((_NX, _NX))
    expected_hessian[:_NQ, :_NQ] = 4.0 * np.eye(_NQ)
    np.testing.assert_allclose(l_xx, expected_hessian, rtol=0.0, atol=0.0)


def test_terminal_term_gradient_and_hessian(tmp_path: Path) -> None:
    """终端项手算梯度/二阶与独立中心差分、显式二次型对照。"""
    _window, _running, terminal = _terms(tmp_path, Qf=2.5)
    x, _u = _random_state()

    derivatives = terminal.terminal_derivatives(x, None)
    l_x = np.asarray(derivatives.l_x, dtype=np.float64)
    l_xx = np.asarray(derivatives.l_xx, dtype=np.float64)

    for epsilon in _FD_EPSILONS:
        _assert_gradient_matches_fd(
            l_x, lambda state: terminal.terminal_cost(state, None), x
        )
    np.testing.assert_array_equal(l_x[_NQ:], np.zeros(_NQ))
    expected_hessian = np.zeros((_NX, _NX))
    expected_hessian[:_NQ, :_NQ] = 2.5 * np.eye(_NQ)
    np.testing.assert_allclose(l_xx, expected_hessian, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("weight", [0.0, -1.0, float("nan"), float("inf")])
def test_running_term_rejects_invalid_weight(tmp_path: Path, weight: float) -> None:
    """运行项要求 Qr > 0 且有限。"""
    window, _running, _terminal = _terms(tmp_path)
    with pytest.raises(ValueError):
        JointReferenceRunningTerm(window, weight)


@pytest.mark.parametrize("weight", [-1.0, float("nan"), float("inf")])
def test_terminal_term_rejects_invalid_weight(tmp_path: Path, weight: float) -> None:
    """终端项要求 Qf >= 0 且有限；Qf=0 合法（保留项但不产生代价）。"""
    window, _running, _terminal = _terms(tmp_path)
    with pytest.raises(ValueError):
        JointReferenceTerminalTerm(window, weight)
    zero_term = JointReferenceTerminalTerm(window, 0.0)
    x, _u = _random_state()
    assert zero_term.terminal_cost(x, None) == 0.0
    np.testing.assert_array_equal(zero_term.terminal_derivatives(x, None).l_x, np.zeros(_NX))


def test_running_term_rejects_stage_outside_window(tmp_path: Path) -> None:
    """运行项只接受窗口内 k（0..N-1），越界不得静默取错行。"""
    _window, running, _terminal = _terms(tmp_path)
    x, u = _random_state()
    for k in (-1, 4, 7):
        with pytest.raises(ValueError):
            running.running_cost(x, u, k, None)


def test_two_reference_fixtures_differ_in_value_and_gradient(tmp_path: Path) -> None:
    """两份不同参考（同形状）值/梯度必须不同，避免 fixture 退化为常量。"""
    base = _reference(tmp_path)
    shifted_payload = _reference_payload(q_ref=_q_ref() + 0.7)
    shifted_path = _write_reference(tmp_path, shifted_payload, name="shifted.yaml")
    shifted = JointReference.from_snapshot(load_joint_reference(shifted_path))

    window_a = base.window(start_step=0, horizon=3, dt=_DT, joint_names=_JOINT_NAMES)
    window_b = shifted.window(start_step=0, horizon=3, dt=_DT, joint_names=_JOINT_NAMES)
    assert not np.array_equal(window_a, window_b)

    x, u = _random_state()
    running_a = JointReferenceRunningTerm(window_a, 3.0)
    running_b = JointReferenceRunningTerm(window_b, 3.0)
    assert running_a.running_cost(x, u, 0, None) != running_b.running_cost(x, u, 0, None)
    grad_a = np.asarray(running_a.running_derivatives(x, u, 0, None).l_x)
    grad_b = np.asarray(running_b.running_derivatives(x, u, 0, None).l_x)
    assert not np.array_equal(grad_a, grad_b)


# ---------------------------------------------------------------------------
# CompositeCost / Tube 四消融：额外终端参考项不得被 softmin 吞掉
# ---------------------------------------------------------------------------


def test_composite_cost_keeps_extra_terminal_reference(tmp_path: Path) -> None:
    """CompositeCost 显式 hit_term 下，参考终端项是 extra_terminal_terms 成员。"""
    from src.ilqt.cost import CompositeCost

    _window, _running, terminal = _terms(tmp_path, Qr=3.0, Qf=2.0)
    env = _NoFkEnv()
    hit = _FakeHitTerminal()
    composite = CompositeCost(env, [], [hit, terminal], hit_term=hit)

    assert composite.extra_terminal_terms == (terminal,)
    x, _u = _random_state()
    assert composite.terminal_cost(x) == pytest.approx(
        hit.terminal_cost(x, None) + terminal.terminal_cost(x, None), abs=0.0, rel=0.0
    )
    l_x, l_xx = composite.terminal_derivatives(x)
    expected_l_x = np.zeros(_NX)
    expected_l_x[:_NQ] = 2.0 * (x[:_NQ] - np.asarray(_window, dtype=np.float64)[-1])
    expected_l_x[:3] += hit.Q_p @ (x[:3] - hit.p_hit)
    np.testing.assert_allclose(l_x, expected_l_x, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(l_xx, np.asarray(terminal.terminal_derivatives(x, None).l_xx) + np.block([[hit.Q_p, np.zeros((3, _NX - 3))], [np.zeros((_NX - 3, 3)), np.zeros((_NX - 3, _NX - 3))]]), rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("mode", ["none", "tube_only", "softmin_only", "full"])
def test_all_tube_ablations_keep_joint_reference_terminal(
    tmp_path: Path, mode: str
) -> None:
    """四种消融组合都保留独立关节终端参考项（含 softmin 生效分支）。"""
    from src.ilqt.objectives import assemble_tennis_local_cost
    from src.ilqt.tube_types import TubeConfig

    horizon = 4
    env = _NoFkEnv()
    tube = _make_tube(horizon)
    config = TubeConfig(use_softmin_terminal=True, softmin_beta=1.0)
    _window, _running, terminal = _terms(tmp_path, Qr=3.0, Qf=2.0)
    hit = _FakeHitTerminal()
    x, _u = _random_state()

    with_reference = assemble_tennis_local_cost(
        env, [], hit, [terminal], tube, config, mode, horizon=horizon
    )
    baseline = assemble_tennis_local_cost(
        env, [], hit, [], tube, config, mode, horizon=horizon
    )

    value_delta = with_reference.terminal_cost(x) - baseline.terminal_cost(x)
    assert value_delta == pytest.approx(terminal.terminal_cost(x, None), abs=1e-12)

    ref_derivatives = terminal.terminal_derivatives(x, None)
    with_lx, with_lxx = with_reference.terminal_derivatives(x)
    base_lx, base_lxx = baseline.terminal_derivatives(x)
    np.testing.assert_allclose(
        np.asarray(with_lx) - np.asarray(base_lx),
        np.asarray(ref_derivatives.l_x),
        rtol=0.0,
        atol=1e-12,
        err_msg=f"消融 {mode} 的终端梯度丢失参考项",
    )
    np.testing.assert_allclose(
        np.asarray(with_lxx) - np.asarray(base_lxx),
        np.asarray(ref_derivatives.l_xx),
        rtol=0.0,
        atol=1e-12,
        err_msg=f"消融 {mode} 的终端 Hessian 丢失参考项",
    )
    # softmin 生效时仍必须保留描述条目（可解释性/报告用）。
    ids = [descriptor.id for descriptor in with_reference.describe()]
    assert any("JointReferenceTerminalTerm" in term_id for term_id in ids), ids


# ---------------------------------------------------------------------------
# A-P6：JointReference 是纯内存视图，必须与受信快照共享只读 q_ref（不再全量拷贝）
# ---------------------------------------------------------------------------


def test_from_snapshot_shares_frozen_q_ref_and_window_with_snapshot(tmp_path: Path) -> None:
    """from_snapshot/window 共享快照的只读 q_ref；窗口切片不再额外复制。"""
    snapshot = _load(tmp_path)
    reference = JointReference.from_snapshot(snapshot)

    assert np.shares_memory(reference.q_ref, snapshot.data["q_ref"])
    assert reference.q_ref.flags.writeable is False
    assert reference.q_ref.dtype == np.float64
    assert reference.q_ref.flags.c_contiguous

    window = reference.window(
        start_step=0, horizon=2, dt=_DT, joint_names=_JOINT_NAMES
    )
    assert np.shares_memory(window, snapshot.data["q_ref"])
    assert window.flags.writeable is False
    np.testing.assert_array_equal(window, _q_ref()[0:3])


def test_from_snapshot_does_not_recompute_trusted_snapshot_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """快照构造时已完成 sha256 校验；from_snapshot 不得每请求重复计算。"""
    snapshot = _load(tmp_path)

    import src.ilqt.objectives.reference as reference_module

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("from_snapshot 不得再次计算 sha256")

    monkeypatch.setattr(reference_module.hashlib, "sha256", _boom)
    first = JointReference.from_snapshot(snapshot)
    second = JointReference.from_snapshot(snapshot)
    assert np.shares_memory(first.q_ref, second.q_ref)
    assert np.shares_memory(first.q_ref, snapshot.data["q_ref"])


def test_from_snapshot_ignores_source_file_change_in_same_episode(tmp_path: Path) -> None:
    """同一回合内源文件被改写/删除不影响既有快照构造出的参考视图。"""
    path = _write_reference(tmp_path, _reference_payload())
    snapshot = load_joint_reference(path)
    path.write_text("not: a valid reference anymore\n", encoding="utf-8")

    reference = JointReference.from_snapshot(snapshot)
    np.testing.assert_array_equal(reference.q_ref, _q_ref())
    window = reference.window(
        start_step=2, horizon=2, dt=_DT, joint_names=_JOINT_NAMES
    )
    np.testing.assert_array_equal(window, _q_ref()[2:5])
