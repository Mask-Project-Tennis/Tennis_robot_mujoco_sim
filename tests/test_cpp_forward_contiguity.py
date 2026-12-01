"""C++ 前向传递控制边界连续性回归（B3）。

背景：``actuator_ctrlrange`` 的列切片与 ``_torque_ctrlrange`` 的列视图均为
非 C 连续 numpy 数组。pybind11 绑定形参为普通 ``py::array_t<double>``，
内核按裸指针连续读取；若 Python 包装直接传这些视图，控制上下界会被读成
错位值（cpp-probe 定位的 6875752 回归）。本文件锁定生产包装
``CppILQTSolver._forward_pass_cpp`` 与 Python 参考前向在真实 RM65 环境上
的等价性，并显式断言测试前置条件（env 边界视图确实非连续）。
"""

from pathlib import Path

import numpy as np
import pytest

from src.ilqt.utils import forward_pass_single as py_forward_pass_single
from src.sim.rm65_env import RM65Env

# C++ 扩展缺失时必须显式失败并提示构建，不得 skip 伪装通过。
_CPP_IMPORT_ERROR: BaseException | None = None
try:
    from src.cpp.solver_cpp import _CPP_AVAILABLE, CppILQTSolver  # noqa: F401
except (ImportError, ModuleNotFoundError) as _exc:  # pragma: no cover - 环境
    CppILQTSolver = None  # type: ignore[assignment]
    _CPP_IMPORT_ERROR = _exc


pytestmark = pytest.mark.skipif(False, reason="占位：缺失 C++ 时由夹具显式失败")


@pytest.fixture(autouse=True)
def _require_cpp_module() -> None:
    """C++ 扩展不可用时以明确信息失败（不 skip）。"""
    if _CPP_IMPORT_ERROR is not None:
        pytest.fail(
            "需要已编译的 C++ 扩展 src.cpp.iLQR_Core："
            f"{_CPP_IMPORT_ERROR}。请先在当前工作树运行 "
            "`python setup.py build_ext --inplace` 后重跑。",
            pytrace=False,
        )


def _make_env() -> RM65Env:
    """创建测试用 RM65Env（力矩模式）。"""
    model_path = Path(__file__).resolve().parent.parent / "src" / "robot" / "rm65_model.xml"
    return RM65Env(model_path)


def _make_trajectory(env: RM65Env, n_steps: int = 6) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """生成小规模真实轨迹与随机增益。

    Args:
        env: RM65 环境。
        n_steps: 步数。

    Returns:
        (X, U, Ks, ks)：状态轨迹/控制序列/后向增益。
    """
    rng = np.random.default_rng(7)
    X = np.zeros((n_steps + 1, 12))
    U = rng.normal(0.0, 0.1, (n_steps, 6))
    env.reset(q0=np.zeros(6))
    env.set_arm_collision(False)
    for k in range(n_steps):
        X[k + 1] = env.step_from_state(X[k], U[k])
    env.set_arm_collision(True)
    Ks = np.zeros((n_steps, 6, 12))
    ks = rng.normal(0.0, 0.01, (n_steps, 6))
    return X, U, Ks, ks


def _solver_config() -> dict[str, object]:
    """构造 CppILQTSolver 所需最小配置。"""
    return {
        "max_iter": 1,
        "tol": 1e-6,
        "mu_min": 1e-6,
        "mu_max": 1e6,
        "mu_init": 1.0,
        "delta_0": 1.0,
        "alpha_list": [1.0],
        "lin_eps": 1e-5,
        "horizon": 6,
    }


def test_env_control_bound_views_are_non_contiguous() -> None:
    """前置条件：RM65 的 ctrlrange/torque_max 视图确实非 C 连续。"""
    env = _make_env()
    torque_max_view = env._torque_ctrlrange[:, 1]
    ctrl_lo_view = env.model.actuator_ctrlrange[: env.NU, 0]
    assert torque_max_view.flags.c_contiguous is False
    assert ctrl_lo_view.flags.c_contiguous is False


def test_cpp_wrapper_forward_matches_python_with_env_views() -> None:
    """生产包装前向与 Python 参考一致（非连续边界视图不得错位）。"""
    env = _make_env()
    X, U, Ks, ks = _make_trajectory(env)
    solver = CppILQTSolver(_solver_config())

    X_cpp, U_cpp, _, _ = solver._forward_pass_cpp(env, X, U, Ks, ks, 0.5)
    assert X_cpp is not None and U_cpp is not None, "C++ 前向应成功"

    X_py, U_py, _, _ = py_forward_pass_single(
        env, None, X.copy(), U.copy(), Ks, ks, alpha=0.5
    )
    assert X_py is not None and U_py is not None, "Python 参考前向应成功"

    np.testing.assert_allclose(
        X_cpp,
        X_py,
        atol=1e-10,
        err_msg="C++ 包装前向 X 与 Python 参考不一致（疑似边界视图错位）",
    )
    np.testing.assert_allclose(
        U_cpp,
        U_py,
        atol=1e-10,
        err_msg="C++ 包装前向 U 与 Python 参考不一致（疑似边界视图错位）",
    )
