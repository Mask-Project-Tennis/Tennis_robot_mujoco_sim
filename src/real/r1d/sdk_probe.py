"""R1D（宇树 R1）SDK 离线探针（S4 切片）。

本模块只检查**已安装**的 ``unitree_sdk2py`` SDK 是否具备本项目需要的能力：

* 包是否安装、版本与来源 commit 是否与 ``configs/robots/r1d_protocol_manifest.yaml``
  冻结值一致；
* 项目依赖的模块、类、函数是否可导入，以及驱动**实际调用**的方法
  （``ChannelPublisher.Init/Write/Close``、``MotionSwitcherClient.SetTimeout`` 等）
  是否存在——只做 ``hasattr`` 探测，不实例化、不调用；
* ``unitree_hg.msg.dds_.LowCmd_/LowState_/MotorCmd_`` 字段是否与 manifest 布局一致；
* ``unitree_sdk2py.utils.crc.CRC`` 是否可用且对同一命令确定。

设计红线（与 plan §4.2 一致）：

* **不安装/升级任何依赖**：缺失时只报告“不可验证”，绝不尝试安装；
* **不创建 DDS 通道**：不调用 ``ChannelFactoryInitialize``、不创建 publisher/subscriber；
* **不产出通过结论**：SDK 齐全也只说明“SDK 侧检查通过（verified）”，
  不构成实机验收通过（``machine_acceptance`` 恒为 False）；
* import 期零副作用：本模块 import 时不加载 SDK、不读盘、不写盘。

判定口径（冻结）：

* ``verified``：全部检查通过，且能证明 SDK 来源 commit 与冻结值一致；
* ``unverifiable``：缺少可判定依据（未安装 SDK / 未安装 cyclonedds / 版本元数据缺失 /
  版本不符 / 无法确认来源 commit），只报告事实，不产出通过结论；
* ``fail``：SDK 可加载但项目所需接口、IDL 字段或 CRC 语义与冻结契约确定不一致。
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import platform
import re
import sys
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]  # PyYAML 无类型存根，精确抑制避免新增 mypy 基线失败项

from src.real.r1d.diagnostics.acceptance_config import file_sha256

logger = logging.getLogger(__name__)

# 探针输出 schema 版本（摘要 schema 名 ``r1d_sdk_probe_v1``）。
R1D_SDK_PROBE_SCHEMA_VERSION = 1

# 探针 JSON 文件名（写在输出目录内；目录必须不存在，拒绝覆盖）。
R1D_SDK_PROBE_JSON_NAME = "r1d_sdk_probe.json"

# 探针判定取值域（冻结；S5/S6 只消费，不扩展）。
R1D_SDK_PROBE_VERDICTS: tuple[str, ...] = ("verified", "unverifiable", "fail")

# 协议 manifest 相对仓库根的路径（事实来源，只读）。
_MANIFEST_RELATIVE_PATH = Path("configs/robots/r1d_protocol_manifest.yaml")

# 项目实际依赖的 SDK 模块（懒导入；import 期不触发）。
_REQUIRED_MODULES: tuple[str, ...] = (
    "unitree_sdk2py.core.channel",
    "unitree_sdk2py.comm.motion_switcher.motion_switcher_client",
    "unitree_sdk2py.idl.unitree_hg.msg.dds_",
    "unitree_sdk2py.utils.crc",
)

# 模块 → 项目使用的接口名（缺失即确定性失败：项目无法按契约调用）。
_REQUIRED_INTERFACES: Mapping[str, tuple[str, ...]] = {
    "unitree_sdk2py.core.channel": (
        "ChannelFactoryInitialize",
        "ChannelPublisher",
        "ChannelSubscriber",
    ),
    "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": (
        "MotionSwitcherClient",
    ),
    "unitree_sdk2py.idl.unitree_hg.msg.dds_": (
        "LowCmd_",
        "LowState_",
        "MotorCmd_",
        "MotorState_",
        "IMUState_",
    ),
    "unitree_sdk2py.utils.crc": ("CRC",),
}

# 类 → 驱动实际调用的方法名（方法级契约：类存在但方法缺失/改名仍不可用）。
# 逐条映射 ``src/real/r1d/r1d_transport.py`` 的真实调用与
# ``src/real/r1d/r1d_types.py::R1D_SDK_API_NAMES`` 的 13 个调用节点：
#   ChannelPublisher.Init/Write/Close（publisher_init/write/close）；
#   ChannelSubscriber.Init/Close（subscriber_init/close）；
#   MotionSwitcherClient.SetTimeout/Init/CheckMode/ReleaseMode
#       （switcher_set_timeout/init/check_mode/release_mode）；
#   CRC.Crc（CRC 语义检查使用）。
# 只做 ``hasattr`` 探测，不实例化、不调用（保持“不创建 DDS 通道”红线）。
_REQUIRED_METHODS: Mapping[str, Mapping[str, tuple[str, ...]]] = {
    "unitree_sdk2py.core.channel": {
        "ChannelPublisher": ("Init", "Write", "Close"),
        "ChannelSubscriber": ("Init", "Close"),
    },
    "unitree_sdk2py.comm.motion_switcher.motion_switcher_client": {
        "MotionSwitcherClient": ("SetTimeout", "Init", "CheckMode", "ReleaseMode"),
    },
    "unitree_sdk2py.utils.crc": {"CRC": ("Crc",)},
}

# 模块级可调用对象（驱动直接调用；存在但不可调用同样不可用）。
_REQUIRED_CALLABLES: Mapping[str, tuple[str, ...]] = {
    "unitree_sdk2py.core.channel": ("ChannelFactoryInitialize",),
}

# IDL 类 → 期望字段（与 manifest lowcmd_layout/lowstate_layout/motor_cmd_layout 一致）。
_IDL_EXPECTED_FIELDS: Mapping[str, tuple[str, ...]] = {
    "LowCmd_": ("mode_pr", "mode_machine", "motor_cmd", "reserve", "crc"),
    "MotorCmd_": ("mode", "q", "dq", "tau", "kp", "kd", "reserve"),
    "LowState_": (
        "version",
        "mode_pr",
        "mode_machine",
        "tick",
        "imu_state",
        "motor_state",
        "wireless_remote",
        "reserve",
        "crc",
    ),
    "MotorState_": (
        "mode",
        "q",
        "dq",
        "ddq",
        "tau_est",
        "temperature",
        "vol",
        "sensor",
        "motorstate",
        "reserve",
    ),
    "IMUState_": (
        "quaternion",
        "gyroscope",
        "accelerometer",
        "rpy",
        "temperature",
    ),
}

# IDL 定长数组字段 → 期望长度（manifest 冻结布局）。
_IDL_EXPECTED_LENGTHS: Mapping[str, Mapping[str, int]] = {
    "LowCmd_": {"motor_cmd": 35, "reserve": 4},
    "LowState_": {"version": 2, "motor_state": 35, "wireless_remote": 40, "reserve": 4},
    "MotorState_": {"temperature": 2, "sensor": 2, "reserve": 4},
    "IMUState_": {"quaternion": 4, "gyroscope": 3, "accelerometer": 3, "rpy": 3},
}

# CRC 结果必须落在 uint32 范围内（manifest：crc uint32）。
_UINT32_MAX = 0xFFFFFFFF

# 检查状态取值（单条检查结果）。
_CHECK_OK = "ok"
_CHECK_UNVERIFIABLE = "unverifiable"
_CHECK_FAIL = "fail"

# SDK/DDS 模块命名空间前缀：用于 sys.modules 快照，核实探针未额外导入
# DDS 通道相关模块（import 本身不建通道，但未声明的导入属未预期副作用）。
_SDK_MODULE_PREFIXES: tuple[str, ...] = ("cyclonedds", "unitree_sdk2py")

# DDS 运行时依赖包名：manifest ``sdk.python_dependencies`` 中以 ``==`` 冻结。
_CYCLONEDDS_PACKAGE = "cyclonedds"

# 冻结 pin 形态：``==X.Y.Z``（三段数字，可带 PEP 440 预发布/本地标签后缀）。
# 只接受精确 pin；范围依赖（>=、~=）或不可解析文本一律不视为可核实的冻结值。
_EXACT_VERSION_PIN = re.compile(
    r"^\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?(?:\+[0-9A-Za-z.]+)?$"
)


def _utc_now_iso() -> str:
    """返回当前 UTC 时刻的 ISO-8601 字符串。"""
    return datetime.now(timezone.utc).isoformat()


def _repo_root() -> Path:
    """返回当前工作树仓库根（src/real/r1d/sdk_probe.py 上溯三级）。"""
    return Path(__file__).resolve().parents[3]


def _manifest_path() -> Path:
    """返回协议 manifest 的绝对路径（事实来源）。"""
    return _repo_root() / _MANIFEST_RELATIVE_PATH


def _check(status: str, detail: Mapping[str, object] | str) -> dict[str, object]:
    """构造单条检查结果（status 取值 ok/unverifiable/fail）。"""
    if status not in (_CHECK_OK, _CHECK_UNVERIFIABLE, _CHECK_FAIL):
        raise ValueError(f"非法检查状态：{status!r}")
    return {"status": status, "detail": detail}


def _safe_import(module_name: str) -> tuple[Any | None, str | None]:
    """导入模块；成功返回 (模块, None)，失败返回 (None, 错误文案)。

    只导入模块，不调用任何 DDS 初始化函数（导入本身不创建通道）。
    """
    try:
        return importlib.import_module(module_name), None
    except Exception as exc:  # 导入期可能抛 ImportError/OSError/其它绑定错误  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        return None, f"{type(exc).__name__}: {exc}"


def _snapshot_sdk_modules() -> set[str]:
    """快照当前 ``sys.modules`` 中属于 SDK/DDS 命名空间的模块名集合。"""
    return {
        name
        for name in sys.modules
        if any(
            name == prefix or name.startswith(f"{prefix}.")
            for prefix in _SDK_MODULE_PREFIXES
        )
    }


def _evaluate_no_dds_channel_created(
    *,
    before: set[str],
    probe_imported: set[str],
    after: set[str],
) -> dict[str, object]:
    """用 ``sys.modules`` 前后快照实测探针是否引入未声明的 SDK/DDS 模块。

    ``probe_imported`` 是探针自身按 ``_REQUIRED_MODULES`` 声明导入期间新增的
    模块集合（属于设计内导入，不算违规）。除此之外在探测期间新出现的
    SDK/DDS 模块说明有未声明的导入/初始化副作用（例如意外构造 channel），
    此时必须记 fail 而不是沿用硬编码 ok。

    Args:
        before: 探针开始时的 SDK/DDS 模块名快照。
        probe_imported: 探针声明的模块导入期间新增的模块名集合。
        after: 探针结束时的 SDK/DDS 模块名快照。

    Returns:
        ``_check`` 构造的单条检查结果；ok 时 detail 含快照规模与“未创建”语义，
        fail 时 detail 列出未声明的模块名。
    """
    unexpected = sorted((after - before) - probe_imported)
    if unexpected:
        return _check(
            _CHECK_FAIL,
            "探测期间出现非探针声明导入的 SDK/DDS 模块："
            f"{unexpected}（无法证明未创建 DDS 通道，本次探针不得记 ok）",
        )
    return _check(
        _CHECK_OK,
        "未调用 ChannelFactoryInitialize，未创建 publisher/subscriber；"
        "探测期间未导入非预期的 SDK/DDS 模块（sys.modules 快照："
        f"起始 {len(before)} 个、结束 {len(after)} 个、"
        f"探针声明导入 {len(probe_imported)} 个）",
    )


def _distribution_version(distribution_name: str) -> tuple[str | None, str | None]:
    """读取已安装发行版版本；返回 (版本, 错误文案)。"""
    try:
        return importlib.metadata.version(distribution_name), None
    except importlib.metadata.PackageNotFoundError:
        return None, "未找到发行版元数据（PackageNotFoundError）"
    except Exception as exc:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        return None, f"{type(exc).__name__}: {exc}"


def _module_spec_present(module_name: str) -> bool:
    """判断模块是否可被 import 系统发现（不导入模块本体）。"""
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        return False


def _parse_pinned_requirement(
    requirements: object, package_name: str
) -> tuple[str | None, str | None]:
    """从 manifest ``sdk.python_dependencies`` 解析某包的 ``==X.Y.Z`` 精确 pin。

    只接受冻结的精确 pin（``==`` 且版本形如 ``X.Y.Z``）；范围依赖
    （``>=``/``~=``/无版本）或不可解析文本都不算可核实的冻结值，
    由调用侧判 fail/unverifiable，绝不据此放行 verified。

    Args:
        requirements: manifest 中的 ``sdk.python_dependencies`` 原始值。
        package_name: 依赖包名（如 ``cyclonedds``）。

    Returns:
        (pin, 错误文案)：成功时返回 (版本字符串, None)；缺失、重复或不可解析
        时返回 (None, 中文原因)。
    """
    if not isinstance(requirements, (list, tuple)):
        return None, "manifest sdk.python_dependencies 缺失或不是列表"
    prefix = f"{package_name}=="
    pins: list[str] = []
    for requirement in requirements:
        if not isinstance(requirement, str):
            continue
        text = requirement.strip()
        if text.startswith(prefix):
            pins.append(text[len(prefix) :].strip())
    if not pins:
        return None, (
            f"manifest sdk.python_dependencies 未找到 {package_name} 的 == 冻结 pin"
        )
    if len(pins) > 1:
        return None, f"manifest {package_name} 冻结 pin 重复：{pins}"
    pin = pins[0]
    if _EXACT_VERSION_PIN.fullmatch(pin) is None:
        return None, (
            f"manifest {package_name} 冻结 pin 不可解析为精确版本 ==X.Y.Z：{pin!r}"
        )
    return pin, None


def _evaluate_cyclonedds_dependency(
    *,
    pin: str | None,
    pin_error: str | None,
    manifest_available: bool,
    spec_present: bool,
    installed_version: str | None,
    version_error: str | None,
) -> dict[str, object]:
    """判定已安装 ``cyclonedds`` 是否与 manifest 冻结 pin 一致（复用既有检查键）。

    判定口径（冻结）：
    * 已安装版本存在且与 pin 一致、且模块可见 → ``ok``；
    * 已安装版本存在但与 pin 不一致 → ``fail``（原因含 installed 与 pinned 值）；
    * 无法取得已安装版本（未安装/元数据缺失）→ ``unverifiable``；
    * manifest pin 缺失/不可解析：manifest 不可用时记 ``unverifiable``（与
      ``manifest_present`` 口径一致），manifest 可用但契约缺陷记 ``fail``。

    Args:
        pin: 已解析的冻结精确版本；解析失败为 None。
        pin_error: pin 解析失败原因；成功为 None。
        manifest_available: 协议 manifest 是否成功读取。
        spec_present: ``importlib.util.find_spec('cyclonedds')`` 是否可见。
        installed_version: 已安装发行版版本；无法取得为 None。
        version_error: 已安装版本读取失败原因。

    Returns:
        ``_check`` 构造的单条检查结果（复用 ``dependency_cyclonedds_spec`` 键）。
    """
    if pin is None:
        status = _CHECK_FAIL if manifest_available else _CHECK_UNVERIFIABLE
        detail = f"{pin_error}（无法证明 cyclonedds 版本符合冻结依赖，不得判 verified）"
        return _check(status, detail)
    if installed_version is None:
        return _check(
            _CHECK_UNVERIFIABLE,
            f"无法读取已安装 cyclonedds 版本（pinned={pin}）：{version_error}",
        )
    if str(installed_version) != pin:
        return _check(
            _CHECK_FAIL,
            "已安装 cyclonedds 版本 "
            f"{installed_version!r} != manifest 冻结 pin {pin!r}",
        )
    if not spec_present:
        return _check(
            _CHECK_UNVERIFIABLE,
            f"发行版元数据版本 {installed_version!r} 与冻结 pin {pin!r} 一致，"
            "但 importlib.util.find_spec('cyclonedds') 不可见"
            "（安装不完整或不在 sys.path，无法确认可导入）",
        )
    return _check(
        _CHECK_OK,
        f"已安装 cyclonedds 版本 {installed_version!r} 与 manifest 冻结 pin {pin!r} 一致",
    )


def _read_git_commit(package_path: Path) -> tuple[str | None, str | None]:
    """尝试从 SDK 安装路径向上发现 Git 仓库并读取 HEAD commit。

    Args:
        package_path: 已安装包的 ``__file__`` 路径。

    Returns:
        (commit, 错误文案)；无法确认时返回 (None, 原因)。
    """
    current = package_path.resolve().parent
    for _ in range(8):
        git_entry = current / ".git"
        if git_entry.is_dir():
            return _resolve_git_dir_commit(git_entry)
        if git_entry.is_file():
            try:
                content = git_entry.read_text(encoding="utf-8").strip()
            except OSError as exc:
                return None, f"读取 .git 文件失败：{exc}"
            prefix = "gitdir:"
            if not content.startswith(prefix):
                return None, ".git 文件缺少 gitdir: 前缀"
            git_dir = Path(content[len(prefix) :].strip())
            if not git_dir.is_absolute():
                git_dir = (current / git_dir).resolve()
            return _resolve_git_dir_commit(git_dir)
        if current.parent == current:
            break
        current = current.parent
    return None, "安装路径向上未发现 Git 仓库（可能为 wheel/site-packages 安装）"


def _resolve_git_dir_commit(git_dir: Path) -> tuple[str | None, str | None]:
    """从 Git 目录的 HEAD 解析当前 commit（不执行 git 命令）。"""
    head_path = git_dir / "HEAD"
    try:
        head = head_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return None, f"读取 HEAD 失败：{exc}"
    if not head:
        return None, "HEAD 为空"
    if not head.startswith("ref:"):
        # 分离头指针：HEAD 直接是 commit。
        return head, None
    reference = head[len("ref:") :].strip()
    ref_path = git_dir / reference
    try:
        commit = ref_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        return None, f"读取引用 {reference} 失败：{exc}"
    if not commit:
        return None, f"引用 {reference} 为空"
    return commit, None


def _call_signature_fields(class_object: Any) -> tuple[str, ...]:
    """返回 IDL 类 ``__init__`` 的参数名（cyclonedds 生成类的字段顺序）。"""
    try:
        signature = inspect.signature(class_object.__init__)
    except (TypeError, ValueError):
        return ()
    return tuple(
        name
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind
        in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
    )


def _construct_idl_sample(dds_module: Any) -> tuple[dict[str, Any], str | None]:
    """尽量构造 IDL 样本来核对字段与定长数组长度。

    cyclonedds 生成类在不同版本下可能要求显式给出全部字段；本函数按显式
    全字段构造，构造失败时返回已构造成功的部分与错误文案（不影响字段检查）。

    Returns:
        (已构造对象字典, 错误文案或 None)。
    """
    samples: dict[str, Any] = {}
    try:
        imu = dds_module.IMUState_(
            quaternion=[0.0, 0.0, 0.0, 0.0],
            gyroscope=[0.0, 0.0, 0.0],
            accelerometer=[0.0, 0.0, 0.0],
            rpy=[0.0, 0.0, 0.0],
            temperature=0,
        )
        samples["IMUState_"] = imu
        motor_state = dds_module.MotorState_(
            mode=0,
            q=0.0,
            dq=0.0,
            ddq=0.0,
            tau_est=0.0,
            temperature=[0, 0],
            vol=0.0,
            sensor=[0, 0],
            motorstate=0,
            reserve=[0, 0, 0, 0],
        )
        samples["MotorState_"] = motor_state
        motor_cmd = dds_module.MotorCmd_(
            mode=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, reserve=0
        )
        samples["MotorCmd_"] = motor_cmd
        samples["LowCmd_"] = dds_module.LowCmd_(
            mode_pr=0,
            mode_machine=0,
            motor_cmd=[dds_module.MotorCmd_(mode=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, reserve=0) for _ in range(35)],
            reserve=[0, 0, 0, 0],
            crc=0,
        )
        samples["LowState_"] = dds_module.LowState_(
            version=[0, 0],
            mode_pr=0,
            mode_machine=0,
            tick=0,
            imu_state=imu,
            motor_state=[motor_state for _ in range(35)],
            wireless_remote=[0] * 40,
            reserve=[0, 0, 0, 0],
            crc=0,
        )
    except Exception as exc:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        return samples, f"{type(exc).__name__}: {exc}"
    return samples, None


def _probe_idl(dds_module: Any) -> dict[str, object]:
    """检查 IDL 类字段与定长数组长度是否与 manifest 一致。"""
    class_names = tuple(_IDL_EXPECTED_FIELDS)
    missing_classes = [
        name for name in class_names if not hasattr(dds_module, name)
    ]
    sample_objects, construct_error = _construct_idl_sample(dds_module)
    fields_detail: dict[str, object] = {}
    mismatches: list[str] = []
    unknown: list[str] = []
    for name in class_names:
        expected = _IDL_EXPECTED_FIELDS[name]
        class_object = getattr(dds_module, name, None)
        if class_object is None:
            unknown.append(name)
            fields_detail[name] = {"present": False}
            continue
        signature_fields = _call_signature_fields(class_object)
        sample = sample_objects.get(name)
        sample_fields = (
            tuple(sample.__dict__.keys()) if sample is not None and hasattr(sample, "__dict__") else ()
        )
        known_fields = tuple(dict.fromkeys((*signature_fields, *sample_fields)))
        if not known_fields:
            unknown.append(name)
            fields_detail[name] = {
                "present": True,
                "fields": None,
                "expected": list(expected),
                "note": "无法读取字段名（构造与签名均不可用）",
            }
            continue
        missing = [field for field in expected if field not in known_fields]
        extra = [field for field in known_fields if field not in expected]
        lengths: dict[str, int | None] = {}
        for field_name, expected_length in _IDL_EXPECTED_LENGTHS.get(name, {}).items():
            if sample is None or not hasattr(sample, field_name):
                lengths[field_name] = None
                continue
            try:
                lengths[field_name] = len(getattr(sample, field_name))
            except TypeError:
                lengths[field_name] = None
            if lengths[field_name] is not None and lengths[field_name] != expected_length:
                mismatches.append(
                    f"{name}.{field_name} 长度 {lengths[field_name]} != {expected_length}"
                )
        if missing:
            mismatches.append(f"{name} 缺字段 {missing}")
        fields_detail[name] = {
            "present": True,
            "fields": list(known_fields),
            "expected": list(expected),
            "missing": missing,
            "extra": extra,
            "lengths": lengths,
        }
    if missing_classes:
        mismatches.append(f"缺 IDL 类：{missing_classes}")
    detail: dict[str, object] = {
        "classes": fields_detail,
        "construct_error": construct_error,
    }
    if mismatches:
        return _check(_CHECK_FAIL, {**detail, "mismatches": mismatches})
    if unknown:
        return _check(_CHECK_UNVERIFIABLE, {**detail, "unknown_classes": unknown})
    return _check(_CHECK_OK, detail)


def _probe_crc(crc_module: Any, dds_module: Any) -> dict[str, object]:
    """检查 CRC 类可计算且对同一命令确定，并做字段敏感性旁证。"""
    crc_class = getattr(crc_module, "CRC", None)
    if crc_class is None:
        return _check(_CHECK_FAIL, "unitree_sdk2py.utils.crc 缺 CRC 类")
    try:
        first_command = dds_module.LowCmd_(
            mode_pr=0,
            mode_machine=0,
            motor_cmd=[dds_module.MotorCmd_(mode=0, q=0.0, dq=0.0, tau=0.0, kp=0.0, kd=0.0, reserve=0) for _ in range(35)],
            reserve=[0, 0, 0, 0],
            crc=0,
        )
    except Exception as exc:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        return _check(
            _CHECK_UNVERIFIABLE,
            f"无法构造 LowCmd_ 样本做 CRC 检查：{type(exc).__name__}: {exc}",
        )
    try:
        first = int(crc_class().Crc(first_command))
        second = int(crc_class().Crc(first_command))
    except Exception as exc:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        return _check(_CHECK_FAIL, f"CRC().Crc 调用失败：{type(exc).__name__}: {exc}")
    deterministic = first == second
    in_range = 0 <= first <= _UINT32_MAX
    sensitivity: dict[str, object] = {"changed": None}
    try:
        mutated = dds_module.LowCmd_(
            mode_pr=0,
            mode_machine=0,
            motor_cmd=[
                dds_module.MotorCmd_(
                    mode=0,
                    q=0.5 if index == 0 else 0.0,
                    dq=0.0,
                    tau=0.0,
                    kp=0.0,
                    kd=0.0,
                    reserve=0,
                )
                for index in range(35)
            ],
            reserve=[0, 0, 0, 0],
            crc=0,
        )
        mutated_crc = int(crc_class().Crc(mutated))
        sensitivity = {"changed": mutated_crc != first, "mutated_crc": mutated_crc}
    except Exception as exc:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        sensitivity = {"changed": None, "error": f"{type(exc).__name__}: {exc}"}
    detail: dict[str, object] = {
        "available": True,
        "deterministic": deterministic,
        "sample_crc": first,
        "uint32_range": in_range,
        "sensitivity": sensitivity,
    }
    if not deterministic or not in_range:
        return _check(_CHECK_FAIL, detail)
    return _check(_CHECK_OK, detail)


def _probe_interfaces(module_objects: Mapping[str, Any]) -> dict[str, object]:
    """检查驱动实际调用的类/函数/方法是否齐全。

    分三层核对（全部只读 ``hasattr``/``callable``，不实例化、不调用，故不建 DDS 通道）：

    * 类级：``_REQUIRED_INTERFACES`` 登记的模块属性必须存在；
    * 方法级：``_REQUIRED_METHODS`` 登记的类必须带驱动实际调用的方法名
      （类存在但方法缺失或改名时，驱动运行期必然 ``AttributeError``）；
    * 可调用：``_REQUIRED_CALLABLES`` 登记的模块级函数必须存在且可调用。

    未导入的模块跳过（其缺失由 ``modules_import`` 检查单独报告），保持与原行为一致。

    Args:
        module_objects: 已成功导入的 SDK 模块 ``{模块名: 模块对象}``。

    Returns:
        明细字典，键：``missing``（``module.Class.method`` 记法的缺失清单）、
        ``missing_attributes``、``missing_methods``、``non_callable``、
        ``checked_methods``（方法级条目数）、``complete``。
    """
    missing_attributes: list[str] = []
    for module_name, attribute_names in _REQUIRED_INTERFACES.items():
        module = module_objects.get(module_name)
        if module is None:
            continue
        for attribute_name in attribute_names:
            if getattr(module, attribute_name, None) is None:
                missing_attributes.append(f"{module_name}.{attribute_name}")

    missing_methods: list[str] = []
    checked_methods = 0
    for module_name, classes in _REQUIRED_METHODS.items():
        module = module_objects.get(module_name)
        if module is None:
            continue
        for class_name, method_names in classes.items():
            class_object = getattr(module, class_name, None)
            if class_object is None:
                # 类级缺失已由 missing_attributes 报告，避免重复列同一缺陷。
                continue
            for method_name in method_names:
                checked_methods += 1
                if not hasattr(class_object, method_name):
                    missing_methods.append(
                        f"{module_name}.{class_name}.{method_name}"
                    )

    non_callable: list[str] = []
    for module_name, callable_names in _REQUIRED_CALLABLES.items():
        module = module_objects.get(module_name)
        if module is None:
            continue
        for callable_name in callable_names:
            attribute = getattr(module, callable_name, None)
            if attribute is not None and not callable(attribute):
                non_callable.append(f"{module_name}.{callable_name}")

    missing = missing_attributes + missing_methods
    return {
        "missing": missing,
        "missing_attributes": missing_attributes,
        "missing_methods": missing_methods,
        "non_callable": non_callable,
        "checked_methods": checked_methods,
        "complete": not missing and not non_callable,
    }


def _load_manifest() -> tuple[dict[str, Any] | None, dict[str, object]]:
    """读取协议 manifest；返回 (内容, 检查结果)。"""
    path = _manifest_path()
    if not path.is_file():
        return None, _check(
            _CHECK_UNVERIFIABLE, f"协议 manifest 不存在：{path}"
        )
    try:
        content = yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        return None, _check(
            _CHECK_FAIL, f"协议 manifest 解析失败：{type(exc).__name__}: {exc}"
        )
    if not isinstance(content, Mapping):
        return None, _check(_CHECK_FAIL, "协议 manifest 顶层不是映射")
    # 统一转成 dict[str, Any]：yaml.safe_load 的动态类型不能直接作为返回类型。
    manifest: dict[str, Any] = {str(key): value for key, value in content.items()}
    try:
        sha256 = file_sha256(path)
    except OSError as exc:
        sha256 = f"不可读：{type(exc).__name__}: {exc}"
    sdk_section = manifest.get("sdk")
    sdk = sdk_section if isinstance(sdk_section, Mapping) else {}
    detail: dict[str, object] = {
        "path": str(path),
        "sha256": sha256,
        "python_commit": sdk.get("python_commit"),
        "python_package_name": sdk.get("python_package_name"),
        "python_package_version": sdk.get("python_package_version"),
        "python_requires": sdk.get("python_requires"),
        "install_status": sdk.get("install_status"),
    }
    if not isinstance(sdk, Mapping) or not sdk.get("python_commit"):
        return manifest, _check(
            _CHECK_FAIL, {**detail, "reason": "manifest 缺 sdk.python_commit 冻结值"}
        )
    return manifest, _check(_CHECK_OK, detail)


def _aggregate_verdict(checks: Mapping[str, Mapping[str, object]]) -> str:
    """按冻结口径汇总判定：verified / unverifiable / fail。"""
    statuses = [str(check.get("status")) for check in checks.values()]
    if _CHECK_FAIL in statuses:
        return "fail"
    if _CHECK_UNVERIFIABLE in statuses or _CHECK_OK not in statuses:
        return "unverifiable"
    return "verified"


def _collect_reasons(checks: Mapping[str, Mapping[str, object]]) -> list[str]:
    """把非 ok 检查的 detail 汇总成人类可读原因（顺序稳定）。"""
    reasons: list[str] = []
    for name, check in checks.items():
        status = str(check.get("status"))
        if status == _CHECK_OK:
            continue
        detail = check.get("detail")
        if isinstance(detail, Mapping):
            text = "; ".join(
                f"{key}={value}" for key, value in detail.items() if key != "classes"
            )
        else:
            text = str(detail)
        prefix = "确定性失败" if status == _CHECK_FAIL else "不可验证"
        reasons.append(f"{prefix}：{name}：{text}")
    return reasons


def probe_r1d_sdk(output_dir: Path) -> dict[str, object]:
    """离线检查已安装 SDK 是否满足项目需要，并写 JSON 证据。

    红线：不安装/升级依赖、不创建 DDS 通道（不调用 ``ChannelFactoryInitialize``
    或任何 publisher/subscriber 构造）、不跑 SDK 例程、不连接硬件。

    Args:
        output_dir: 本次探针的独立输出目录（必须不存在，拒绝覆盖）。

    Returns:
        探针摘要字典（含 ``verdict`` / ``checks`` / ``environment`` / ``reasons``），
        与写入的 ``r1d_sdk_probe.json`` 内容一致。

    Raises:
        TypeError: output_dir 不是 ``pathlib.Path``。
        FileExistsError: 输出目录已存在（拒绝覆盖）。
        ValueError: output_dir 无目录名。
    """
    if not isinstance(output_dir, Path):
        raise TypeError("output_dir 必须是 pathlib.Path")
    if not output_dir.name:
        raise ValueError("output_dir 必须带目录名（用作探针身份）")
    if output_dir.exists():
        raise FileExistsError(
            f"输出目录已存在，拒绝覆盖：{output_dir}（每次探针必须独立目录）"
        )

    manifest, manifest_check = _load_manifest()
    checks: dict[str, dict[str, object]] = {"manifest_present": manifest_check}

    # 红线不变式实测：探测开始先快照 sys.modules 的 SDK/DDS 模块集合，结束时
    # 比较；探针自身按 _REQUIRED_MODULES 声明的导入单独记录（不算违规导入）。
    sdk_modules_before = _snapshot_sdk_modules()
    probe_imported_modules: set[str] = set()

    sdk_section: Mapping[str, Any] = {}
    dds_section: Mapping[str, Any] = {}
    if manifest is not None:
        raw_sdk = manifest.get("sdk")
        sdk_section = raw_sdk if isinstance(raw_sdk, Mapping) else {}
        raw_dds = manifest.get("dds")
        dds_section = raw_dds if isinstance(raw_dds, Mapping) else {}

    package_name = str(sdk_section.get("python_package_name") or "unitree_sdk2py")
    pinned_version = sdk_section.get("python_package_version")
    pinned_commit = sdk_section.get("python_commit")
    python_requires = str(sdk_section.get("python_requires") or ">=3.8")

    environment: dict[str, object] = {
        "python_version": sys.version.split()[0],
        "python_requires": python_requires,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "package_name": package_name,
        "pinned_package_version": pinned_version,
        "pinned_commit": pinned_commit,
    }

    # Python 版本门槛（manifest sdk.python_requires，例如 ">=3.8"）。
    checks["python_version"] = _check_manifest_python_version(python_requires, environment)

    # 依赖与 SDK 的发现（只查 spec/元数据，不导入模块）。
    sdk_spec_found = _module_spec_present(package_name)
    cyclonedds_spec_found = _module_spec_present("cyclonedds")
    checks["package_spec"] = _check(
        _CHECK_OK if sdk_spec_found else _CHECK_UNVERIFIABLE,
        f"importlib.util.find_spec({package_name!r}) "
        + ("可见" if sdk_spec_found else "不可见（SDK 未安装或不在 sys.path）"),
    )

    installed_version, version_error = _distribution_version(package_name)
    cyclonedds_version, cyclonedds_version_error = _distribution_version("cyclonedds")
    # DDS 运行时依赖同样必须与 manifest 冻结 pin 比对（旧实现只看 spec 可见，
    # 版本被改成任意值仍会 verified）。复用既有检查键，输出 schema 不变。
    cyclonedds_pin, cyclonedds_pin_error = _parse_pinned_requirement(
        sdk_section.get("python_dependencies"), _CYCLONEDDS_PACKAGE
    )
    environment["installed_package_version"] = installed_version
    environment["cyclonedds_version"] = cyclonedds_version
    environment["cyclonedds_pinned_version"] = cyclonedds_pin
    environment["cyclonedds_pin_error"] = cyclonedds_pin_error
    # 版本一致性：pin 或已安装版本不可得时为 None（不下结论，避免伪证）。
    cyclonedds_version_matches: bool | None = None
    if cyclonedds_version is not None and cyclonedds_pin is not None:
        cyclonedds_version_matches = str(cyclonedds_version) == cyclonedds_pin
    environment["cyclonedds_version_matches_manifest"] = cyclonedds_version_matches
    checks["dependency_cyclonedds_spec"] = _evaluate_cyclonedds_dependency(
        pin=cyclonedds_pin,
        pin_error=cyclonedds_pin_error,
        manifest_available=manifest is not None,
        spec_present=cyclonedds_spec_found,
        installed_version=cyclonedds_version,
        version_error=cyclonedds_version_error,
    )
    version_matches = (
        installed_version is not None
        and pinned_version is not None
        and str(installed_version) == str(pinned_version)
    )
    environment["version_matches_manifest"] = version_matches
    if installed_version is None:
        checks["package_metadata_version"] = _check(
            _CHECK_UNVERIFIABLE, f"无法读取已安装版本：{version_error}"
        )
    elif not version_matches:
        checks["package_metadata_version"] = _check(
            _CHECK_UNVERIFIABLE,
            f"已安装版本 {installed_version!r} != manifest 冻结值 {pinned_version!r}",
        )
    else:
        checks["package_metadata_version"] = _check(
            _CHECK_OK, f"已安装版本 {installed_version!r} 与 manifest 一致"
        )

    # 导入项目所需模块并核对接口（导入不创建 DDS 通道）。
    module_objects: dict[str, Any] = {}
    module_failures: dict[str, str] = {}
    for module_name in _REQUIRED_MODULES:
        modules_before_import = _snapshot_sdk_modules()
        module, error = _safe_import(module_name)
        # 记录探针自身声明的导入（含其直接触发的传递依赖），供红线检查排除。
        probe_imported_modules.update(
            _snapshot_sdk_modules() - modules_before_import
        )
        if module is None:
            module_failures[module_name] = str(error)
        else:
            module_objects[module_name] = module
    environment["modules_importable"] = sorted(module_objects)
    environment["module_import_failures"] = dict(module_failures)
    if module_failures:
        checks["modules_import"] = _check(
            _CHECK_UNVERIFIABLE,
            f"以下模块不可导入（SDK/依赖缺失或安装损坏）：{module_failures}",
        )
    elif not module_objects:
        checks["modules_import"] = _check(
            _CHECK_UNVERIFIABLE, "未导入任何 SDK 模块（SDK 未安装）"
        )
    else:
        checks["modules_import"] = _check(
            _CHECK_OK, f"已导入模块 {sorted(module_objects)}（未调用任何 DDS 初始化）"
        )

    # 类级 + 驱动实际调用方法级核对：类存在但方法缺失/改名同样判确定失败
    # （否则 SDK 改名后 probe 仍可能误报 verified，违反 plan A4 逐接口映射要求）。
    interface_detail = _probe_interfaces(module_objects)
    if not interface_detail["complete"]:
        checks["interfaces_present"] = _check(_CHECK_FAIL, interface_detail)
    elif not module_objects:
        checks["interfaces_present"] = _check(
            _CHECK_UNVERIFIABLE, "SDK 未导入，无法检查接口"
        )
    else:
        checks["interfaces_present"] = _check(
            _CHECK_OK,
            "项目所需模块/类/函数及驱动实际调用的 "
            f"{interface_detail['checked_methods']} 个方法均存在（只做 hasattr，未实例化）",
        )

    dds_module = module_objects.get("unitree_sdk2py.idl.unitree_hg.msg.dds_")
    crc_module = module_objects.get("unitree_sdk2py.utils.crc")
    if dds_module is None:
        checks["idl_fields"] = _check(_CHECK_UNVERIFIABLE, "IDL 模块不可导入")
    else:
        checks["idl_fields"] = _probe_idl(dds_module)
    if crc_module is None or dds_module is None:
        checks["crc_deterministic"] = _check(
            _CHECK_UNVERIFIABLE, "CRC 模块或 IDL 模块不可导入"
        )
    else:
        checks["crc_deterministic"] = _probe_crc(crc_module, dds_module)

    # 来源 commit 核对（只读安装路径上的 .git，不执行 git 命令）。
    package_spec = None
    try:
        package_spec = importlib.util.find_spec(package_name)
    except Exception:  # noqa: BLE001 - 探针把任意环境异常降级为不可验证/失败，不中止整体检查
        package_spec = None
    package_file: Path | None = None
    origin = getattr(package_spec, "origin", None)
    if isinstance(origin, str) and origin:
        package_file = Path(origin)
    installed_commit: str | None = None
    commit_error: str | None = None
    if package_file is not None:
        installed_commit, commit_error = _read_git_commit(package_file)
    else:
        commit_error = "无法定位已安装包路径（find_spec 无 origin）"
    commit_matches = (
        installed_commit is not None
        and pinned_commit is not None
        and str(installed_commit).strip() == str(pinned_commit).strip()
    )
    environment["installed_source_commit"] = installed_commit
    environment["source_commit_error"] = commit_error
    environment["source_commit_matches_manifest"] = commit_matches
    if installed_commit is None:
        checks["source_commit"] = _check(
            _CHECK_UNVERIFIABLE, f"无法确认 SDK 来源 commit：{commit_error}"
        )
    elif not commit_matches:
        checks["source_commit"] = _check(
            _CHECK_UNVERIFIABLE,
            f"来源 commit {installed_commit!r} != manifest 冻结值 {pinned_commit!r}",
        )
    else:
        checks["source_commit"] = _check(
            _CHECK_OK, f"来源 commit {installed_commit!r} 与 manifest 一致"
        )

    # 红线不变式：用 sys.modules 前后快照实测“未创建 DDS 通道所需模块”。
    checks["no_dds_channel_created"] = _evaluate_no_dds_channel_created(
        before=sdk_modules_before,
        probe_imported=probe_imported_modules,
        after=_snapshot_sdk_modules(),
    )

    verdict = _aggregate_verdict(checks)
    reasons = _collect_reasons(checks)
    if verdict == "verified":
        notes = [
            (
                "SDK 离线检查通过（verified）：仅证明已安装 SDK 具备项目所需能力，"
                "不构成实机验收通过。"
            )
        ]
    elif verdict == "unverifiable":
        notes = [
            (
                "SDK 离线检查不可验证（unverifiable）：缺少可判定依据，"
                "不得据此宣称 SDK 可用或验收通过。"
            )
        ]
    else:
        notes = [
            "SDK 离线检查确定不满足（fail）：已安装 SDK 与冻结契约不一致。"
        ]
    if dds_section:
        notes.append(
            "探针只核对 IDL 字段/数组长度与 CRC 语义；DDS 话题、域号与网卡属现场事实，"
            "不在本探针验证范围。"
        )

    summary: dict[str, object] = {
        "schema": f"r1d_sdk_probe_v{R1D_SDK_PROBE_SCHEMA_VERSION}",
        "generated_at_utc": _utc_now_iso(),
        "verdict": verdict,
        "reasons": reasons,
        "checks": checks,
        "environment": environment,
        "manifest": (
            manifest_check.get("detail")
            if isinstance(manifest_check.get("detail"), Mapping)
            else {}
        ),
        "notes": notes,
        "machine_acceptance": False,
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    target = output_dir / R1D_SDK_PROBE_JSON_NAME
    content = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        target.write_text(content, encoding="utf-8")
    except OSError:
        logger.exception("SDK 探针写盘失败")
        raise
    return summary


def _check_manifest_python_version(
    python_requires: str, environment: dict[str, object]
) -> dict[str, object]:
    """检查当前 Python 版本是否满足 manifest 声明的 python_requires。"""
    requirement = python_requires.strip()
    current = tuple(int(part) for part in sys.version.split()[0].split(".")[:2])
    if not requirement.startswith(">="):
        return _check(
            _CHECK_UNVERIFIABLE,
            f"无法解析 manifest sdk.python_requires={python_requires!r}（仅支持 >=X.Y）",
        )
    try:
        minimum = tuple(int(part) for part in requirement[2:].strip().split(".")[:2])
    except ValueError:
        return _check(
            _CHECK_UNVERIFIABLE,
            f"无法解析 manifest sdk.python_requires={python_requires!r}",
        )
    satisfied = current >= minimum
    environment["python_requires_satisfied"] = satisfied
    if satisfied:
        return _check(
            _CHECK_OK, f"Python {sys.version.split()[0]} 满足 {python_requires}"
        )
    return _check(
        _CHECK_FAIL, f"Python {sys.version.split()[0]} 不满足 {python_requires}"
    )


__all__ = [
    "R1D_SDK_PROBE_JSON_NAME",
    "R1D_SDK_PROBE_SCHEMA_VERSION",
    "R1D_SDK_PROBE_VERDICTS",
    "probe_r1d_sdk",
]
