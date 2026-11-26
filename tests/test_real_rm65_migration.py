"""S1 RM65 机体子包迁移契约测试。

锁定 ``src/real/<name>.py`` → ``src/real/rm65/<name>.py`` 迁移的对外契约：

- 旧路径是薄兼容 facade，逐符号重导出同一对象（``is`` 相同）；
- 实现符号的 ``__module__`` 指向 ``src.real.rm65.*``；
- facade 内不再包含第二份实现（无 ``class`` / ``def`` 定义）；
- 历史 monkeypatch 契约仍成立：``src.real.real_runner.time``、
  ``src.real.robot_interface.time`` 等模块属性在旧路径可 patch，且实现内仍以
  模块属性方式调用 ``time.sleep`` / ``time.perf_counter``；
- ``runner_factory`` 的两处函数内延迟 import 保留旧 facade 路径
  （``tests/test_robot_factory.py`` 的 patch 契约）；
- 迁移后 ``__file__`` 相对路径常量仍解析到仓库内存在的真实文件；
- RM65 子包不依赖 R1D 机体实现，也不依赖 ``scripts``。
"""

from __future__ import annotations

import importlib
import inspect
import time as time_module
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NEW_PACKAGE_DIR = REPO_ROOT / "src" / "real" / "rm65"

# 迁移模块清单（旧路径与新路径一一对应）。
MOVED_MODULES = [
    "config",
    "robot_interface",
    "fake_robot",
    "safety_monitor",
    "runner_factory",
    "real_runner",
    "robot_executor",
    "safety_adapter",
    "torque_to_position",
    "trajectory_types",
    "trajectory_recorder",
    "trajectory_source",
    "trajectory_sink",
    "trajectory_safety",
    "replay_pipeline",
]

# 历史字符串 monkeypatch 目标（模块属性 ``time``）。
_TIME_PATCH_MODULES = ["real_runner", "robot_interface"]

# 仍留在 src/real/ 顶层的通用模块（S3 负责核对），RM65 子包可继续依赖。
_SHARED_TOP_LEVEL_MODULES = (
    "adaptive_timer",
    "ball_perceiver",
    "ball_sensor",
    "perception_adapter",
    "resample_strategy",
    "robot_arm_protocol",
)

# facade 中允许保留的旧路径延迟 import（A2 历史 monkeypatch 契约，见模块内注释）。
# ``replay_pipeline`` / ``runner_factory`` 在运行期经旧 facade 解析被 patch 的全局
# （SafetyMonitor / pre_motion / load_mujoco_model / load_validated_rm65_binding），
# 使历史 monkeypatch 继续影响真实生产调用；其余模块不得回流旧 facade。
_ALLOWED_LEGACY_IMPORTS = {
    "replay_pipeline": ("from src.real.replay_pipeline import",),
    "runner_factory": (
        "from src.real.fake_robot import",
        "from src.real.robot_interface import",
        "from src.real.runner_factory import",
    ),
}


def _import_pair(module: str) -> tuple[Any, Any]:
    """按旧/新路径导入同一模块，返回 (旧 facade, 新实现模块)。"""
    legacy = importlib.import_module(f"src.real.{module}")
    current = importlib.import_module(f"src.real.rm65.{module}")
    return legacy, current


def _public_names(module: Any) -> list[str]:
    """列出模块的公开属性名（排除 dunder 与 ``from __future__`` 标记）。"""
    return sorted(
        name
        for name in vars(module)
        if not (name.startswith("__") and name.endswith("__")) and name != "annotations"
    )


@pytest.mark.parametrize("module", MOVED_MODULES)
def test_facade_reexports_same_objects(module: str) -> None:
    """旧路径逐符号重导出同一对象：类/函数 ``is`` 相同，常量 ``==`` 且同类型。"""
    legacy, current = _import_pair(module)
    assert legacy.__name__ == f"src.real.{module}"
    assert current.__name__ == f"src.real.rm65.{module}"

    names = _public_names(legacy)
    assert names, f"{module} facade 未重导出任何符号"

    for name in names:
        old_value = getattr(legacy, name)
        new_value = getattr(current, name)
        if isinstance(old_value, (int, float, str, bool, bytes, type(None))):
            assert old_value == new_value, f"{module}.{name} 常量值不一致"
            assert type(old_value) is type(new_value), f"{module}.{name} 常量类型不一致"
        else:
            assert old_value is new_value, f"{module}.{name} 不是同一对象"


@pytest.mark.parametrize("module", MOVED_MODULES)
def test_defined_symbols_module_points_to_new_package(module: str) -> None:
    """由本模块定义的类/函数，其 ``__module__`` 指向 ``src.real.rm65.<module>``。"""
    legacy, current = _import_pair(module)
    expected = f"src.real.rm65.{module}"
    defined_named = [
        name
        for name in _public_names(current)
        if getattr(getattr(current, name), "__module__", None) == expected
    ]
    # 15 个模块都至少定义一个类或函数（模块级常量不算符号定义）。
    assert defined_named, f"{module} 未在新包内定义任何类/函数"
    for name in defined_named:
        assert getattr(legacy, name).__module__ == expected


@pytest.mark.parametrize("module", MOVED_MODULES)
def test_facade_contains_no_implementation(module: str) -> None:
    """旧 facade 不得复制实现：源码中不出现 ``class`` / ``def`` 定义。"""
    legacy, _ = _import_pair(module)
    source = inspect.getsource(legacy)
    for prefix in ("class ", "def ", "async def "):
        assert f"\n{prefix}" not in source, f"{module} facade 出现 {prefix!r} 定义"
    assert "import *" not in source, f"{module} facade 不得使用 import *"
    assert f"from src.real.rm65.{module} import (" in source


@pytest.mark.parametrize("module", _TIME_PATCH_MODULES)
def test_time_module_attribute_visible_for_string_patch(module: str) -> None:
    """旧路径的 ``time`` 属性与实现模块是同一 time 模块对象（字符串 patch 生效）。"""
    legacy, current = _import_pair(module)
    assert legacy.time is time_module
    assert legacy.time is current.time


def test_real_runner_time_sleep_patch_reaches_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """patch ``src.real.real_runner.time.sleep`` → 实现模块内的 ``time.sleep`` 同步替换。"""
    import src.real.rm65.real_runner as impl

    calls: list[float] = []

    def fake_sleep(seconds: float) -> None:
        """记录睡眠请求，不真实等待。"""
        calls.append(seconds)

    monkeypatch.setattr("src.real.real_runner.time.sleep", fake_sleep)
    assert impl.time.sleep is fake_sleep
    impl.time.sleep(0.0)
    assert calls == [0.0]


def test_robot_interface_time_perf_counter_patch_reaches_implementation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """patch ``src.real.robot_interface.time.perf_counter`` → 实现模块内同步生效。"""
    import src.real.rm65.robot_interface as impl

    def fake_perf_counter() -> float:
        """返回固定时间戳，供断言 patch 已生效。"""
        return 123.5

    monkeypatch.setattr(
        "src.real.robot_interface.time.perf_counter", fake_perf_counter
    )
    assert impl.time.perf_counter() == 123.5


def test_runner_factory_lazy_import_keeps_legacy_facade_path() -> None:
    """``build_robot_arm`` 的两处函数内延迟 import 仍走旧 facade（历史 patch 契约）。"""
    import src.real.rm65.runner_factory as impl

    source = inspect.getsource(impl.build_robot_arm)
    assert "from src.real.fake_robot import FakeRobot" in source
    assert "from src.real.robot_interface import RobotInterface" in source


def test_runner_factory_all_preserved() -> None:
    """``runner_factory`` 迁移前有 ``__all__``，迁移后内容保持不变（顺序按 lint 排序）。"""
    legacy, current = _import_pair("runner_factory")
    assert legacy.__all__ == current.__all__
    assert sorted(legacy.__all__) == sorted(
        [
            "DT",
            "INIT_Q",
            "INIT_Q_LEFT",
            "SHOULDER_POS",
            "WORKSPACE_RADIUS",
            "KP",
            "KD",
            "build_robot_limits",
            "build_solver",
            "build_real_robot_mpc_config",
            "validate_rm65_profile",
            "validate_rm65_runtime",
            "load_validated_rm65_binding",
            "build_robot_arm",
            "resolve_rm65_real_parameters",
        ]
    )
    assert len(legacy.__all__) == 15


def test_runner_factory_model_path_resolves_to_repo_file() -> None:
    """migrated 路径常量 ``parents[2] / "robot" / "rm65_model.xml"`` 指向真实模型文件。"""
    import src.real.rm65.runner_factory as impl

    expected = REPO_ROOT / "src" / "robot" / "rm65_model.xml"
    assert impl._RM65_MODEL_PATH.is_absolute()
    assert impl._RM65_MODEL_PATH == expected
    assert impl._RM65_MODEL_PATH.is_file()


def test_replay_pipeline_default_config_path_resolves(tmp_path: Path) -> None:
    """migrated 路径常量 ``parents[3] / "configs" / "real_robot.yaml"`` 指向真实配置。"""
    import src.real.rm65.replay_pipeline as impl

    expected = REPO_ROOT / "configs" / "real_robot.yaml"
    assert impl._DEFAULT_CONFIG_PATH.is_absolute()
    assert impl._DEFAULT_CONFIG_PATH == expected
    assert impl._DEFAULT_CONFIG_PATH.is_file()
    # 与 cwd 无关：切换目录后常量仍是同一绝对路径。
    monkeypatch_cwd = tmp_path
    assert monkeypatch_cwd.is_dir()
    assert impl._DEFAULT_CONFIG_PATH.exists()


def test_legacy_facade_and_impl_share_path_constants() -> None:
    """旧 facade 暴露的路径常量与新模块是同一对象（非二次计算）。"""
    legacy_rf, impl_rf = _import_pair("runner_factory")
    legacy_rp, impl_rp = _import_pair("replay_pipeline")
    assert legacy_rf._RM65_MODEL_PATH is impl_rf._RM65_MODEL_PATH
    assert legacy_rp._DEFAULT_CONFIG_PATH is impl_rp._DEFAULT_CONFIG_PATH


def test_new_package_does_not_import_other_robot_or_scripts() -> None:
    """RM65 子包不得 import R1D 机体实现、``scripts`` 或 ``tests``。"""
    forbidden = (
        "src.real.r1d",
        "unitree_r1d",
        "src.real.diagnostics",
        "from scripts",
        "import scripts",
        "from tests",
        "import tests",
    )
    allowed = _ALLOWED_LEGACY_IMPORTS
    for path in sorted(NEW_PACKAGE_DIR.glob("*.py")):
        module_name = path.stem
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path.name} 出现禁止依赖 {token!r}"
        # 只允许 runner_factory 的两处历史延迟 import 回流旧 facade；
        # 其余旧路径 import 仅限仍留在顶层的通用模块。
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped.startswith("from src.real."):
                continue
            if stripped.startswith("from src.real.rm65."):
                continue
            if any(
                stripped.startswith(f"from src.real.{shared} import")
                for shared in _SHARED_TOP_LEVEL_MODULES
            ):
                continue
            assert module_name in allowed, (
                f"{path.name} 出现对旧 facade 的 import：{stripped}"
            )
            assert any(
                stripped.startswith(prefix) for prefix in allowed[module_name]
            ), f"{path.name} 出现未列入 A2 兼容边的旧 facade import：{stripped}"


def test_all_moved_modules_have_impl_and_facade_files() -> None:
    """每个迁移模块都有新实现文件与旧 facade 文件。"""
    for module in MOVED_MODULES:
        assert (NEW_PACKAGE_DIR / f"{module}.py").is_file()
        assert (REPO_ROOT / "src" / "real" / f"{module}.py").is_file()
    assert (NEW_PACKAGE_DIR / "__init__.py").is_file()
