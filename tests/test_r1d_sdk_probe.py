"""R1D SDK 离线探针测试（S4 切片）。

验证 ``probe_r1d_sdk`` 的离线纪律：

- 只做“已安装 SDK 的离线可用性”检查，不安装依赖、不创建 DDS 通道；
- 本机未安装 ``unitree_sdk2py`` 时必须给出 ``unverifiable``，绝不产出
  ``verified``（更不构成实机验收通过）；
- 输出目录已存在必须拒绝覆盖；输出 JSON 与返回摘要一致。

所有断言只依赖探针的公开返回值与写盘内容，不 mock 真实 SDK 把缺失项
标成通过（真实 SDK 可用性由 ``tests/test_r1d_sdk_serialization.py`` 在
缺依赖时保持 skipped 的同一口径负责）。下面的假 SDK 模块只用于验证
**方法级接口检查的判定语义**（类存在但驱动调用的方法缺失/改名必须 fail，
完整替身才 verified），不代表真实 SDK 可用。
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from src.real.r1d.sdk_probe import (
    R1D_SDK_PROBE_SCHEMA_VERSION,
    R1D_SDK_PROBE_VERDICTS,
    probe_r1d_sdk,
)

_SDK_PACKAGE = "unitree_sdk2py"


def _sdk_installed() -> bool:
    """本机是否可发现已安装的 SDK（用于选择缺失/已安装两种场景）。"""
    try:
        return importlib.util.find_spec(_SDK_PACKAGE) is not None
    except (ImportError, ValueError):
        return False


def test_verdict_vocabulary_is_frozen() -> None:
    """verdict 取值域冻结：verified / unverifiable / fail。"""
    assert R1D_SDK_PROBE_VERDICTS == ("verified", "unverifiable", "fail")


def test_probe_rejects_non_path_output_dir(tmp_path: Path) -> None:
    """output_dir 必须是 pathlib.Path（拒绝字符串拼接路径）。"""
    with pytest.raises(TypeError):
        probe_r1d_sdk(str(tmp_path / "probe"))  # type: ignore[arg-type]


def test_probe_refuses_existing_output_dir(tmp_path: Path) -> None:
    """输出目录已存在必须拒绝覆盖（每次探测独立目录）。"""
    output_dir = tmp_path / "probe"
    output_dir.mkdir()
    with pytest.raises(FileExistsError):
        probe_r1d_sdk(output_dir)


def test_probe_without_sdk_reports_unverifiable(tmp_path: Path) -> None:
    """本机缺 SDK 时必须是 unverifiable，且不得出现 verified/pass 结论。"""
    if _sdk_installed():
        pytest.skip("本机已安装 unitree_sdk2py，缺失场景不适用")

    output_dir = tmp_path / "probe"
    summary = probe_r1d_sdk(output_dir)

    assert summary["schema"] == f"r1d_sdk_probe_v{R1D_SDK_PROBE_SCHEMA_VERSION}"
    assert summary["verdict"] == "unverifiable"
    assert summary["verdict"] != "verified"
    assert summary["machine_acceptance"] is False
    assert str(summary["verdict"]).lower() not in {"pass", "ok"}

    checks = summary["checks"]
    assert isinstance(checks, dict)
    assert checks["package_spec"]["status"] == "unverifiable"
    assert checks["modules_import"]["status"] == "unverifiable"
    # 缺依赖时不得尝试导入 SDK（未安装就不能有可判定证据）。
    assert _SDK_PACKAGE not in __import__("sys").modules

    reasons = summary["reasons"]
    assert isinstance(reasons, list) and reasons
    assert any("不可验证" in str(reason) for reason in reasons)

    json_path = output_dir / "r1d_sdk_probe.json"
    assert json_path.is_file()
    on_disk = json.loads(json_path.read_text(encoding="utf-8"))
    assert on_disk == summary
    assert on_disk["checks"]["no_dds_channel_created"]["status"] == "ok"


def test_probe_reports_manifest_source_hash(tmp_path: Path) -> None:
    """摘要记录协议 manifest 路径与内容哈希（来源可追溯）。"""
    import hashlib

    summary = probe_r1d_sdk(tmp_path / "probe")
    manifest = summary["manifest"]
    assert isinstance(manifest, dict)
    path = Path(str(manifest["path"]))
    assert path.is_file()
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["sha256"] == expected


def test_probe_invariant_no_dds_channel(tmp_path: Path) -> None:
    """设计不变式：探针不创建 DDS 通道（检查项恒为 ok 并写明理由）。"""
    summary = probe_r1d_sdk(tmp_path / "probe")
    check = summary["checks"]["no_dds_channel_created"]
    assert check["status"] == "ok"
    assert "未创建" in str(check["detail"])


def test_probe_invariant_no_dds_channel_reports_sys_modules_snapshot(
    tmp_path: Path,
) -> None:
    """红线检查项必须给出 sys.modules 快照实测依据（不再硬编码 ok）。"""
    summary = probe_r1d_sdk(tmp_path / "probe")
    check = summary["checks"]["no_dds_channel_created"]
    assert check["status"] == "ok"
    detail = str(check["detail"])
    assert "未创建" in detail
    assert "快照" in detail
    assert "起始" in detail and "结束" in detail


def test_evaluate_no_dds_channel_flags_unexpected_sdk_module() -> None:
    """快照比较：探测期间新出现的未声明 DDS 模块必须记 fail 并点名。"""
    from src.real.r1d import sdk_probe as sdk_probe_module

    before = {"unitree_sdk2py"}
    after = {"unitree_sdk2py", "cyclonedds.fake_probe"}
    check = sdk_probe_module._evaluate_no_dds_channel_created(
        before=before,
        probe_imported=set(),
        after=after,
    )
    assert check["status"] == "fail"
    assert "cyclonedds.fake_probe" in str(check["detail"])


def test_evaluate_no_dds_channel_accepts_probe_declared_imports() -> None:
    """探针自身声明导入的 SDK 模块不算违规（已安装 SDK 机器仍可 ok）。"""
    from src.real.r1d import sdk_probe as sdk_probe_module

    before: set[str] = set()
    declared = {"unitree_sdk2py", "unitree_sdk2py.core.channel", "cyclonedds"}
    check = sdk_probe_module._evaluate_no_dds_channel_created(
        before=before,
        probe_imported=declared,
        after=set(declared),
    )
    assert check["status"] == "ok"
    assert "快照" in str(check["detail"])


def test_probe_detects_unexpected_module_imported_during_probe(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """探测期间注入未声明的假 cyclonedds 模块 → 红线检查项 fail（不真实导入）。"""
    from src.real.r1d import sdk_probe as sdk_probe_module

    fake_name = "cyclonedds.fake_probe_channel"
    original = sdk_probe_module._check_manifest_python_version
    injected: dict[str, bool] = {"done": False}

    def _inject(*args: object, **kwargs: object) -> dict[str, object]:
        sys.modules[fake_name] = types.ModuleType(fake_name)
        injected["done"] = True
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        sdk_probe_module, "_check_manifest_python_version", _inject
    )
    try:
        summary = probe_r1d_sdk(tmp_path / "probe")
    finally:
        sys.modules.pop(fake_name, None)

    assert injected["done"] is True
    check = summary["checks"]["no_dds_channel_created"]
    assert check["status"] == "fail"
    assert fake_name in str(check["detail"])
    assert summary["verdict"] == "fail"


# ---------------------------------------------------------------------------
# 假 SDK 模块（测试替身）：验证“类级 + 驱动实际调用方法级”接口检查的判定语义。
# 只 monkeypatch ``_safe_import`` 等发现函数，不导入、不安装、不调用真实 SDK，
# 也不建 DDS 通道（假类从不被实例化）。
# ---------------------------------------------------------------------------

_CHANNEL_MODULE = "unitree_sdk2py.core.channel"
_SWITCHER_MODULE = "unitree_sdk2py.comm.motion_switcher.motion_switcher_client"
_DDS_MODULE = "unitree_sdk2py.idl.unitree_hg.msg.dds_"
_CRC_MODULE = "unitree_sdk2py.utils.crc"

_CRC_UINT32_MASK = 0xFFFFFFFF


class _FakeIMUState:
    """假 IDL：字段与 manifest 冻结布局一致的全字段关键字构造。"""

    def __init__(
        self,
        *,
        quaternion: object,
        gyroscope: object,
        accelerometer: object,
        rpy: object,
        temperature: int,
    ) -> None:
        self.quaternion = quaternion
        self.gyroscope = gyroscope
        self.accelerometer = accelerometer
        self.rpy = rpy
        self.temperature = temperature


class _FakeMotorState:
    """假 IDL：MotorState_ 冻结字段。"""

    def __init__(
        self,
        *,
        mode: int,
        q: float,
        dq: float,
        ddq: float,
        tau_est: float,
        temperature: object,
        vol: float,
        sensor: object,
        motorstate: int,
        reserve: object,
    ) -> None:
        self.mode = mode
        self.q = q
        self.dq = dq
        self.ddq = ddq
        self.tau_est = tau_est
        self.temperature = temperature
        self.vol = vol
        self.sensor = sensor
        self.motorstate = motorstate
        self.reserve = reserve


class _FakeMotorCmd:
    """假 IDL：MotorCmd_ 冻结字段。"""

    def __init__(
        self,
        *,
        mode: int,
        q: float,
        dq: float,
        tau: float,
        kp: float,
        kd: float,
        reserve: int,
    ) -> None:
        self.mode = mode
        self.q = q
        self.dq = dq
        self.tau = tau
        self.kp = kp
        self.kd = kd
        self.reserve = reserve


class _FakeLowCmd:
    """假 IDL：LowCmd_ 冻结字段。"""

    def __init__(
        self,
        *,
        mode_pr: int,
        mode_machine: int,
        motor_cmd: object,
        reserve: object,
        crc: int,
    ) -> None:
        self.mode_pr = mode_pr
        self.mode_machine = mode_machine
        self.motor_cmd = motor_cmd
        self.reserve = reserve
        self.crc = crc


class _FakeLowState:
    """假 IDL：LowState_ 冻结字段。"""

    def __init__(
        self,
        *,
        version: object,
        mode_pr: int,
        mode_machine: int,
        tick: int,
        imu_state: object,
        motor_state: object,
        wireless_remote: object,
        reserve: object,
        crc: int,
    ) -> None:
        self.version = version
        self.mode_pr = mode_pr
        self.mode_machine = mode_machine
        self.tick = tick
        self.imu_state = imu_state
        self.motor_state = motor_state
        self.wireless_remote = wireless_remote
        self.reserve = reserve
        self.crc = crc


class _FakeCRC:
    """假 CRC：确定性且对关节角敏感（模拟真实 CRC 语义检查所需性质）。"""

    def Crc(self, command: object) -> int:
        total = 0
        for motor in getattr(command, "motor_cmd", ()):
            total = (
                total * 131 + round(float(getattr(motor, "q", 0.0)) * 1000)
            ) & _CRC_UINT32_MASK
        return total


class _FakeChannelPublisher:
    """假 publisher：方法名与驱动实际调用一致（Init/Write/Close）。"""

    def Init(self, *args: object, **kwargs: object) -> None:
        pass

    def Write(self, *args: object, **kwargs: object) -> None:
        pass

    def Close(self, *args: object, **kwargs: object) -> None:
        pass


class _FakeChannelSubscriber:
    """假 subscriber：方法名与驱动实际调用一致（Init/Close）。"""

    def Init(self, *args: object, **kwargs: object) -> None:
        pass

    def Close(self, *args: object, **kwargs: object) -> None:
        pass


class _FakeMotionSwitcherClient:
    """假 switcher：方法名与驱动实际调用一致（SetTimeout/Init/CheckMode/ReleaseMode）。"""

    def SetTimeout(self, *args: object, **kwargs: object) -> None:
        pass

    def Init(self, *args: object, **kwargs: object) -> None:
        pass

    def CheckMode(self, *args: object, **kwargs: object) -> None:
        pass

    def ReleaseMode(self, *args: object, **kwargs: object) -> None:
        pass


class _FakeChannelPublisherWithoutWrite:
    """负例 A：类存在但驱动调用的 ``Write`` 方法缺失。"""

    def Init(self, *args: object, **kwargs: object) -> None:
        pass

    def Close(self, *args: object, **kwargs: object) -> None:
        pass


class _FakeChannelPublisherRenamedWrite:
    """负例 B：``Write`` 被改名为 ``Publish``（真实 SDK 改名场景）。"""

    def Init(self, *args: object, **kwargs: object) -> None:
        pass

    def Publish(self, *args: object, **kwargs: object) -> None:
        pass

    def Close(self, *args: object, **kwargs: object) -> None:
        pass


def _fake_channel_factory_initialize(*args: object, **kwargs: object) -> None:
    """假模块级初始化函数（探针只检查可调用，不调用它）。"""


def _new_module(name: str, **attributes: object) -> types.ModuleType:
    """构造带指定属性的假模块对象（不注册进 ``sys.modules``）。"""
    module = types.ModuleType(name)
    for attribute_name, value in attributes.items():
        setattr(module, attribute_name, value)
    return module


def _fake_sdk_modules(
    publisher_class: type | None = None,
) -> dict[str, types.ModuleType]:
    """构造 4 个假 SDK 模块；``publisher_class`` 可替换成负例实现。"""
    publisher = _FakeChannelPublisher if publisher_class is None else publisher_class
    return {
        _CHANNEL_MODULE: _new_module(
            _CHANNEL_MODULE,
            ChannelFactoryInitialize=_fake_channel_factory_initialize,
            ChannelPublisher=publisher,
            ChannelSubscriber=_FakeChannelSubscriber,
        ),
        _SWITCHER_MODULE: _new_module(
            _SWITCHER_MODULE, MotionSwitcherClient=_FakeMotionSwitcherClient
        ),
        _DDS_MODULE: _new_module(
            _DDS_MODULE,
            LowCmd_=_FakeLowCmd,
            LowState_=_FakeLowState,
            MotorCmd_=_FakeMotorCmd,
            MotorState_=_FakeMotorState,
            IMUState_=_FakeIMUState,
        ),
        _CRC_MODULE: _new_module(_CRC_MODULE, CRC=_FakeCRC),
    }


def _patch_fake_sdk(
    monkeypatch: pytest.MonkeyPatch,
    *,
    publisher_class: type | None = None,
    cyclonedds_version: tuple[str | None, str | None] = ("0.10.2", None),
) -> None:
    """把探针的发现函数替换成假 SDK 模块（其余逻辑与真实运行一致）。

    ``cyclonedds_version`` 默认取 manifest 冻结 pin ``0.10.2``；传
    ``("99.0.0", None)`` 模拟版本不符，传 ``(None, 原因)`` 模拟读不到版本。
    """
    from src.real.r1d import sdk_probe as sdk_probe_module

    fake_modules = _fake_sdk_modules(publisher_class)
    manifest, _manifest_check = sdk_probe_module._load_manifest()
    assert manifest is not None
    sdk_section = manifest["sdk"]
    pinned_version = str(sdk_section["python_package_version"])
    pinned_commit = str(sdk_section["python_commit"])

    def _fake_import(module_name: str) -> tuple[types.ModuleType | None, str | None]:
        module = fake_modules.get(module_name)
        if module is None:
            return None, f"测试替身未登记模块 {module_name}"
        return module, None

    monkeypatch.setattr(sdk_probe_module, "_safe_import", _fake_import)
    monkeypatch.setattr(sdk_probe_module, "_module_spec_present", lambda name: True)
    monkeypatch.setattr(
        sdk_probe_module,
        "_distribution_version",
        lambda name: (pinned_version, None)
        if name == "unitree_sdk2py"
        else cyclonedds_version,
    )
    monkeypatch.setattr(
        sdk_probe_module, "_read_git_commit", lambda path: (pinned_commit, None)
    )
    # 只替换探针模块内的 importlib 绑定，避免污染全局 importlib.util。
    monkeypatch.setattr(
        sdk_probe_module,
        "importlib",
        types.SimpleNamespace(
            util=types.SimpleNamespace(
                find_spec=lambda name: (
                    types.SimpleNamespace(origin=f"/fake/{name}/__init__.py")
                    if name == "unitree_sdk2py"
                    else None
                )
            )
        ),
    )


def test_probe_with_complete_fake_sdk_is_verified(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """完整替身（含全部驱动方法）→ verified，且 machine_acceptance 仍为 False。"""
    _patch_fake_sdk(monkeypatch)
    output_dir = tmp_path / "probe"
    summary = probe_r1d_sdk(output_dir)

    checks = summary["checks"]
    assert isinstance(checks, dict)
    # 固定检查键集合：方法级检查升级不新增 checks 键（输出结构保持）。
    assert tuple(checks) == (
        "manifest_present",
        "python_version",
        "package_spec",
        "dependency_cyclonedds_spec",
        "package_metadata_version",
        "modules_import",
        "interfaces_present",
        "idl_fields",
        "crc_deterministic",
        "source_commit",
        "no_dds_channel_created",
    )
    assert {str(check["status"]) for check in checks.values()} == {"ok"}
    assert summary["verdict"] == "verified"
    assert summary["machine_acceptance"] is False
    json_path = output_dir / "r1d_sdk_probe.json"
    assert json.loads(json_path.read_text(encoding="utf-8")) == summary


def test_probe_fails_when_cyclonedds_version_differs_from_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DDS 版本 99.0.0 与 manifest 冻结 pin 不符 → fail，不得 verified。

    回归 C1-ST03：旧实现只看 cyclonedds spec 是否可见，把版本改成任意值
    仍 11 项全 ok / verdict=verified；现在必须与 ``cyclonedds==0.10.2`` 比对。
    """
    _patch_fake_sdk(monkeypatch, cyclonedds_version=("99.0.0", None))
    summary = probe_r1d_sdk(tmp_path / "probe")

    checks = summary["checks"]
    assert isinstance(checks, dict)
    check = checks["dependency_cyclonedds_spec"]
    assert check["status"] == "fail"
    detail = str(check["detail"])
    # 原因必须同时点名已安装值与冻结 pin，便于现场定位。
    assert "99.0.0" in detail
    assert "0.10.2" in detail

    assert summary["verdict"] == "fail"
    assert summary["verdict"] != "verified"
    assert summary["machine_acceptance"] is False
    reasons = summary["reasons"]
    assert isinstance(reasons, list)
    assert any(
        "dependency_cyclonedds_spec" in str(reason) and "99.0.0" in str(reason)
        for reason in reasons
    )


def test_probe_accepts_cyclonedds_version_matching_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DDS 版本与 manifest 冻结 pin 一致 → 该检查 ok，整体仍可 verified。"""
    _patch_fake_sdk(monkeypatch, cyclonedds_version=("0.10.2", None))
    summary = probe_r1d_sdk(tmp_path / "probe")

    checks = summary["checks"]
    assert isinstance(checks, dict)
    check = checks["dependency_cyclonedds_spec"]
    assert check["status"] == "ok"
    assert "0.10.2" in str(check["detail"])
    assert summary["verdict"] == "verified"
    assert summary["machine_acceptance"] is False


def test_probe_cyclonedds_version_missing_is_unverifiable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """无法读取已安装 DDS 版本 → 该检查 unverifiable，不得 verified。"""
    _patch_fake_sdk(
        monkeypatch,
        cyclonedds_version=(None, "测试注入：cyclonedds 元数据不可读"),
    )
    summary = probe_r1d_sdk(tmp_path / "probe")

    checks = summary["checks"]
    assert isinstance(checks, dict)
    check = checks["dependency_cyclonedds_spec"]
    assert check["status"] == "unverifiable"
    assert "无法读取已安装 cyclonedds 版本" in str(check["detail"])
    assert summary["verdict"] == "unverifiable"
    assert summary["verdict"] != "verified"
    assert summary["machine_acceptance"] is False


def test_probe_fails_when_manifest_lacks_cyclonedds_pin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """manifest 可用但缺 cyclonedds 冻结 pin → fail（契约缺陷不得 verified）。"""
    from src.real.r1d import sdk_probe as sdk_probe_module

    manifest, manifest_check = sdk_probe_module._load_manifest()
    assert manifest is not None
    stripped = json.loads(json.dumps(manifest))
    stripped["sdk"].pop("python_dependencies", None)
    monkeypatch.setattr(
        sdk_probe_module, "_load_manifest", lambda: (stripped, manifest_check)
    )
    _patch_fake_sdk(monkeypatch)
    summary = probe_r1d_sdk(tmp_path / "probe")

    checks = summary["checks"]
    assert isinstance(checks, dict)
    check = checks["dependency_cyclonedds_spec"]
    assert check["status"] == "fail"
    assert "python_dependencies" in str(check["detail"])
    assert summary["verdict"] == "fail"
    assert summary["verdict"] != "verified"
    assert summary["machine_acceptance"] is False


def test_evaluate_cyclonedds_dependency_manifest_unavailable_is_unverifiable() -> None:
    """manifest 不可用（pin 无从解析）→ 该检查 unverifiable，不得 verified。"""
    from src.real.r1d import sdk_probe as sdk_probe_module

    check = sdk_probe_module._evaluate_cyclonedds_dependency(
        pin=None,
        pin_error="manifest 不可用（测试注入）",
        manifest_available=False,
        spec_present=True,
        installed_version="0.10.2",
        version_error=None,
    )
    assert check["status"] == "unverifiable"
    assert "manifest 不可用" in str(check["detail"])


@pytest.mark.parametrize(
    "publisher_class",
    [_FakeChannelPublisherWithoutWrite, _FakeChannelPublisherRenamedWrite],
    ids=["方法缺失", "方法改名"],
)
def test_probe_fails_when_driver_method_missing_or_renamed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, publisher_class: type
) -> None:
    """类存在但驱动调用的方法缺失/改名 → 不得 verified，且明细点名方法。"""
    _patch_fake_sdk(monkeypatch, publisher_class=publisher_class)
    summary = probe_r1d_sdk(tmp_path / "probe")

    checks = summary["checks"]
    assert isinstance(checks, dict)
    check = checks["interfaces_present"]
    assert check["status"] == "fail"
    detail = check["detail"]
    assert isinstance(detail, dict)

    missing_method = "unitree_sdk2py.core.channel.ChannelPublisher.Write"
    assert detail["missing_methods"] == [missing_method]
    assert detail["missing"] == [missing_method]
    assert detail["complete"] is False
    assert missing_method in str(detail)

    assert summary["verdict"] == "fail"
    assert summary["verdict"] != "verified"
    assert summary["machine_acceptance"] is False
    reasons = summary["reasons"]
    assert isinstance(reasons, list)
    assert any(
        "确定性失败" in str(reason) and missing_method in str(reason)
        for reason in reasons
    )


def test_probe_interfaces_flags_non_callable_channel_factory() -> None:
    """模块级初始化函数存在但不可调用同样判接口不完整。"""
    from src.real.r1d import sdk_probe as sdk_probe_module

    modules = _fake_sdk_modules()
    modules[_CHANNEL_MODULE] = _new_module(
        _CHANNEL_MODULE,
        ChannelFactoryInitialize=1,
        ChannelPublisher=_FakeChannelPublisher,
        ChannelSubscriber=_FakeChannelSubscriber,
    )
    detail = sdk_probe_module._probe_interfaces(modules)
    assert detail["complete"] is False
    assert detail["non_callable"] == [
        "unitree_sdk2py.core.channel.ChannelFactoryInitialize"
    ]


def test_required_method_mapping_covers_driver_api_names() -> None:
    """13 个驱动 API 全部落位到 probe 的类级/方法级契约（plan A4 可追溯）。"""
    from src.real.r1d import sdk_probe as sdk_probe_module
    from src.real.r1d.r1d_types import R1D_SDK_API_NAMES

    # api 名 → (模块, 类/函数名, 驱动调用的方法名或 None 表示“类/函数本身”)。
    api_map: dict[str, tuple[str, str, str | None]] = {
        "channel_factory_initialize": (
            _CHANNEL_MODULE,
            "ChannelFactoryInitialize",
            None,
        ),
        "subscriber_create": (_CHANNEL_MODULE, "ChannelSubscriber", None),
        "subscriber_init": (_CHANNEL_MODULE, "ChannelSubscriber", "Init"),
        "subscriber_close": (_CHANNEL_MODULE, "ChannelSubscriber", "Close"),
        "switcher_create": (_SWITCHER_MODULE, "MotionSwitcherClient", None),
        "switcher_set_timeout": (
            _SWITCHER_MODULE,
            "MotionSwitcherClient",
            "SetTimeout",
        ),
        "switcher_init": (_SWITCHER_MODULE, "MotionSwitcherClient", "Init"),
        "switcher_check_mode": (
            _SWITCHER_MODULE,
            "MotionSwitcherClient",
            "CheckMode",
        ),
        "switcher_release_mode": (
            _SWITCHER_MODULE,
            "MotionSwitcherClient",
            "ReleaseMode",
        ),
        "publisher_create": (_CHANNEL_MODULE, "ChannelPublisher", None),
        "publisher_init": (_CHANNEL_MODULE, "ChannelPublisher", "Init"),
        "publisher_write": (_CHANNEL_MODULE, "ChannelPublisher", "Write"),
        "publisher_close": (_CHANNEL_MODULE, "ChannelPublisher", "Close"),
    }

    assert set(api_map) == set(R1D_SDK_API_NAMES)
    for api_name, (module_name, attribute_name, method_name) in api_map.items():
        assert attribute_name in sdk_probe_module._REQUIRED_INTERFACES[module_name], api_name
        if method_name is not None:
            assert method_name in sdk_probe_module._REQUIRED_METHODS[module_name][attribute_name], api_name

    # 反向约束：登记的方法级条目只能挂在已登记的类上（防止拼错类名静默失效）。
    for module_name, classes in sdk_probe_module._REQUIRED_METHODS.items():
        assert module_name in sdk_probe_module._REQUIRED_INTERFACES
        for class_name in classes:
            assert class_name in sdk_probe_module._REQUIRED_INTERFACES[module_name]

    # ChannelFactoryInitialize 还必须做可调用检查（方法级之外的第二层）。
    assert "ChannelFactoryInitialize" in sdk_probe_module._REQUIRED_CALLABLES[_CHANNEL_MODULE]
