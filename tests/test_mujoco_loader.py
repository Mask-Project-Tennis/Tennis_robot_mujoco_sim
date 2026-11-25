"""mujoco_loader 测试：资产缓存清理、副本缓存失效与测试隔离所有权。

覆盖范围:
- stale-sweep 清理逻辑（删除 >1h 的崩溃残留目录）与每个副本目录的
  atexit 独立清理
- 模块级副本缓存复用 / 内容摘要失效 / 跨项目根隔离
- ``_cleanup_temp`` 清理与所有权隔离（只删"本进程前缀 + 本测试新建"目录）
- ``mj_clearCache``：两处真正 ``from_xml_path`` 调用前清空 MuJoCo 资产缓存
  （直接加载分支 + 临时副本分支 + xml_text 参数化两分支）
- MuJoCo 资产缓存回归：同路径同整秒 mtime 改写网格必须读到新内容；
  缩小容量构造满缓存（Insert 被拒）时 loader 仍能正确加载
- Task 2.4: 内容感知缓存键（D2 资源 + 嵌套 XML 覆盖、等元数据变内容、
  非 ASCII 根 + 换 cwd）与 xml_text 参数化加载（不改源模板、不缓存
  MjModel 实例）

测试隔离策略（不使用"扫描删除系统临时目录下所有 mj_model_*"）:
- autouse 夹具把 ``tempfile.gettempdir`` 重定向到 ``tmp_path/sys_tmp``，
  loader 创建的临时副本全部落在 pytest 管理的测试目录内；
- 夹具快照模块级副本缓存全局量、临时目录所有权基线与资产缓存容量，
  在测试边界复位（失败也复位）；
- 夹具只删除"本次测试新建且属于本进程前缀"的目录，绝不触碰其他进程
  或无关目录（见 _cleanup_owned_mj_model_dirs 的隔离用例）。
- 不新增全局 conftest 缓存重置：缓存正确性由每个测试内的显式构造
  （旁路预填 / 满缓存）与 loader 每次加载前清缓存来验证，而不是靠
  定期清空掩盖回归。

未覆盖（有意为之，记录为已知缺口）:
- 跨进程竞态: 多进程同时启动时的 stale-sweep 竞争（概率趋近零）。
- 缓存目录被外部删除后的 .exists() 复查（代码层防御，不重复测）。
- Windows 真实平台行为：非 Windows 用
  ``patch.object(sys, "platform", "win32")`` 显式覆盖临时副本分支；
  直接加载分支在 Windows 非 ASCII 路径下不可达，对应用例跳过。
"""

from __future__ import annotations

import atexit
import hashlib
import os
import shutil
import stat
import struct
import sys
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import mujoco
import pytest

import src.utils.mujoco_loader as ml

# 本测试进程的副本目录前缀：所有权判定的唯一依据
_PID = os.getpid()
_OWN_DIR_PREFIX = f"mj_model_{_PID}_"

# MuJoCo 资产缓存 API 自 3.9 起提供；旧版本缺少时相关用例跳过，
# 其余加载语义用例照常运行（不因版本守卫整体 skip）。
_HAS_ASSET_CACHE_API: bool = all(
    hasattr(mujoco, name)
    for name in (
        "mj_clearCache",
        "mj_getCache",
        "mj_getCacheSize",
        "mj_getCacheCapacity",
        "mj_setCacheCapacity",
    )
)
_ASSET_CACHE_API_REASON = "当前 MuJoCo 版本无资产缓存 API（mj_clearCache 等，3.9+ 才有）"
requires_asset_cache_api = pytest.mark.skipif(
    not _HAS_ASSET_CACHE_API, reason=_ASSET_CACHE_API_REASON
)

# 模块导入时捕获的真实缓存 API 引用：故障注入用例会 monkeypatch/删除
# mujoco.mj_clearCache 等属性，夹具 teardown 必须用真实引用清缓存。
_REAL_MJ_CLEAR_CACHE = getattr(mujoco, "mj_clearCache", None)
_REAL_MJ_GET_CACHE = getattr(mujoco, "mj_getCache", None)


# ---------------------------------------------------------------------------
# 通用测试辅助：假项目、XML 与 STL
# ---------------------------------------------------------------------------


def _make_fake_project(root: Path) -> Path:
    """创建最小化假项目结构（src/robot/ + assets/ 空目录）。"""
    (root / "src" / "robot").mkdir(parents=True)
    (root / "assets").mkdir()
    return root


def _make_real_project(root: Path) -> Path:
    """创建可真实加载的最小假项目骨架（src/robot/nested + assets）。"""
    (root / "src" / "robot" / "nested").mkdir(parents=True)
    (root / "assets").mkdir()
    return root


def _write_binary_stl(path: Path, n_triangles: int, z_scale: float = 1.0) -> None:
    """写含 n_triangles 个三角形的合法最小二进制 STL 网格。

    第 i 个三角形位于 z = i*z_scale 平面，三角形顶点互不重合，保证不同
    n_triangles 的顶点数量可区分。固定 n_triangles 时文件字节数不变，
    z_scale 只改顶点相对构型——MuJoCo 加载会把顶点平移到几何中心，整体
    平移被归一化抵消，因此用相对构型（缩放）构造可观测的内容差异。

    Args:
        path: STL 输出路径（自动创建父目录）。
        n_triangles: 三角形数量（决定文件大小）。
        z_scale: 第 i 个三角形顶点的 z 值系数（i * z_scale，决定内容）。
    """
    buf = bytearray(b"\0" * 80)
    buf += struct.pack("<I", n_triangles)
    for i in range(n_triangles):
        z = float(i) * z_scale
        buf += struct.pack(
            "<12fH",
            0.0, 0.0, 1.0,          # 法向量
            0.0, 0.0, z,            # 顶点 1
            1.0, 0.0, z,            # 顶点 2
            0.0, 1.0, z,            # 顶点 3
            0,                      # 属性字节计数
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def _plain_model_xml(body_name: str = "probe", sphere_size: str = "0.1") -> str:
    """无外部资源的最小 MJCF（用于直接分支与 override 测试）。"""
    return (
        '<mujoco model="probe">'
        f'<worldbody><body name="{body_name}">'
        f'<geom name="g" type="sphere" size="{sphere_size}"/>'
        "</body></worldbody></mujoco>"
    )


def _mesh_model_xml(mesh_rel: str, body_name: str = "arm") -> str:
    """引用项目内 STL 网格的最小 MJCF（``mesh_rel`` 相对项目根）。"""
    return (
        '<mujoco model="probe">'
        f'<asset><mesh name="part" file="../../{mesh_rel}"/></asset>'
        f'<worldbody><body name="{body_name}">'
        '<geom type="mesh" mesh="part"/></body></worldbody></mujoco>'
    )


def _make_mesh_project(
    root: Path,
    mesh_rel: str,
    *,
    z_scale: float = 1.0,
    n_triangles: int = 3,
) -> tuple[Path, Path]:
    """创建最小可加载项目：一个 STL 网格 + 引用它的 model.xml。

    Args:
        root: 项目根目录（不存在则创建）。
        mesh_rel: 网格相对项目根的路径，如
            ``assets/unitree_r1d/meshes/part.STL``。
        z_scale: 网格 z 缩放系数（区分内容）。
        n_triangles: 三角形数量（决定文件大小）。

    Returns:
        (model.xml 路径, 网格路径)。
    """
    project_root = _make_real_project(root)
    mesh = project_root / mesh_rel
    _write_binary_stl(mesh, n_triangles, z_scale)
    model = project_root / "src" / "robot" / "model.xml"
    model.write_text(_mesh_model_xml(mesh_rel), encoding="utf-8")
    return model, mesh


def _d2_mesh_model_xml() -> str:
    """引用 D2 网格 + include 嵌套 XML 的最小 MJCF。

    网格路径相对 src/robot/ 解析（与 RM65 的 ../../assets 布局一致），
    嵌套 include 模拟 Task 2.1 的 d2_arm/d2_assets 片段组织方式。
    """
    return (
        '<mujoco model="probe">'
        '<include file="nested/extra.xml"/>'
        '<asset><mesh name="part" file="../../assets/unitree_d2/meshes/part.STL"/></asset>'
        '<worldbody><body name="arm"><geom type="mesh" mesh="part"/></body></worldbody>'
        "</mujoco>"
    )


def _nested_extra_xml(body_name: str = "extra") -> str:
    """被 include 的嵌套 XML 片段（mujocoinclude）。"""
    return (
        "<mujocoinclude>"
        f'<worldbody><body name="{body_name}"><geom type="sphere" size="0.05"/></body></worldbody>'
        "</mujocoinclude>"
    )


def _body_name(model: mujoco.MjModel, body_id: int) -> str:
    """读取指定 body id 的名称（测试断言辅助）。"""
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    assert name is not None
    return name


def _mesh_vert_z_max(model: mujoco.MjModel) -> float:
    """读取模型所有网格顶点的最大 z（用于判等/判异内容）。"""
    assert model.nmeshvert > 0, "模型未编译出网格顶点"
    verts = model.mesh_vert[: model.nmeshvert]
    return float(verts[:, 2].max())


# ---------------------------------------------------------------------------
# 所有权隔离辅助：只清理本进程本测试新建的目录
# ---------------------------------------------------------------------------


def _snapshot_owned_dirs(temp_root: Path, pid: int = _PID) -> set[Path]:
    """快照 temp_root 下属于进程 pid 的 mj_model_* 目录（所有权基线）。

    Args:
        temp_root: 临时根目录（本测试中为 pytest 管理的 sys_tmp）。
        pid: 目标进程号；只用 ``mj_model_{pid}_`` 前缀匹配，
            不会误匹配 ``mj_model_{pid}9_`` 等其他前缀。

    Returns:
        匹配目录集合。
    """
    return {
        path
        for path in temp_root.glob(f"mj_model_{pid}_*")
        if path.is_dir() and not path.is_symlink()
    }


def _cleanup_owned_mj_model_dirs(
    temp_root: Path, pid: int, before: set[Path]
) -> list[Path]:
    """只删除本进程前缀且"本测试期间新建"的 mj_model_* 目录。

    所有权规则：测试开始时已存在的同前缀目录属于其他测试/更早阶段，
    保留；其他 PID 的目录与不匹配前缀的目录一律不碰。绝不 glob 删除
    系统临时目录下的全部 mj_model_*。

    Args:
        temp_root: 临时根目录。
        pid: 本测试进程号。
        before: 测试开始时的所有权基线（_snapshot_owned_dirs 结果）。

    Returns:
        实际删除的目录列表。
    """
    removed: list[Path] = []
    for path in _snapshot_owned_dirs(temp_root, pid) - set(before):
        shutil.rmtree(path, ignore_errors=True)
        if not path.exists():
            removed.append(path)
    return removed


def _snapshot_loader_globals() -> tuple[Path | None, str | None, Path | None]:
    """快照 loader 模块级副本缓存全局量（测试边界恢复用）。"""
    return (ml._cached_tmp_dir, ml._cached_src_hash, ml._cached_project_root)


def _restore_loader_globals(
    snapshot: tuple[Path | None, str | None, Path | None],
) -> None:
    """恢复 loader 模块级全局量；失效的临时目录指针回退为 None。"""
    tmp_dir, src_hash, project_root = snapshot
    if tmp_dir is not None and not tmp_dir.exists():
        tmp_dir = None
    ml._cached_tmp_dir = tmp_dir
    ml._cached_src_hash = src_hash if tmp_dir is not None else None
    ml._cached_project_root = project_root if tmp_dir is not None else None


# ---------------------------------------------------------------------------
# MuJoCo 资产缓存辅助（不经过 loader，避免夹具依赖被测实现）
# ---------------------------------------------------------------------------


def _asset_cache_size() -> int | None:
    """当前 MuJoCo 资产缓存已用字节数；缺少 API 时返回 None。"""
    get_size = getattr(mujoco, "mj_getCacheSize", None)
    get_cache = getattr(mujoco, "mj_getCache", None)
    if get_size is None or get_cache is None:
        return None
    return int(get_size(get_cache()))


def _asset_cache_capacity() -> int | None:
    """当前 MuJoCo 资产缓存容量（字节）；缺少 API 时返回 None。"""
    get_capacity = getattr(mujoco, "mj_getCacheCapacity", None)
    get_cache = getattr(mujoco, "mj_getCache", None)
    if get_capacity is None or get_cache is None:
        return None
    return int(get_capacity(get_cache()))


def _set_asset_cache_capacity(size: int) -> int | None:
    """设置 MuJoCo 资产缓存容量；缺少 API 时返回 None。"""
    set_capacity = getattr(mujoco, "mj_setCacheCapacity", None)
    get_cache = getattr(mujoco, "mj_getCache", None)
    if set_capacity is None or get_cache is None:
        return None
    return int(set_capacity(get_cache(), size))


def _clear_asset_cache_directly() -> None:
    """直接清空 MuJoCo 资产缓存（不经过 loader，供夹具/断言使用）。

    使用模块导入时捕获的真实 API 引用，而非 ``getattr(mujoco, ...)``：
    故障注入用例会 monkeypatch/删除 ``mujoco.mj_clearCache``，若夹具
    清理也走 monkeypatch 后的对象，teardown 会再次抛异常。
    """
    if _REAL_MJ_CLEAR_CACHE is None or _REAL_MJ_GET_CACHE is None:
        return
    _REAL_MJ_CLEAR_CACHE(_REAL_MJ_GET_CACHE())


def _install_asset_cache_clear_spy(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[int | None, int | None]]:
    """包装 ``mujoco.mj_clearCache`` 记录每次清空前后缓存字节数。

    loader 在调用时通过 ``getattr`` 取该函数，因此 monkeypatch 后能观测到
    loader 的真实调用次数与清空效果。

    Args:
        monkeypatch: pytest 的 monkeypatch 夹具。

    Returns:
        记录列表，元素为 (清前字节数, 清后字节数)。
    """
    real_clear = mujoco.mj_clearCache
    records: list[tuple[int | None, int | None]] = []

    def _spy(cache: object) -> None:
        before = _asset_cache_size()
        real_clear(cache)  # type: ignore[arg-type]
        records.append((before, _asset_cache_size()))

    monkeypatch.setattr(mujoco, "mj_clearCache", _spy)
    return records


# ---------------------------------------------------------------------------
# 分支控制辅助：Linux 上显式覆盖临时副本分支
# ---------------------------------------------------------------------------


@contextmanager
def _forced_copy_branch() -> Generator[None, None, None]:
    """强制走"Win32 + 非 ASCII 路径"临时副本分支（不依赖真实 Windows）。

    loader 用 ``sys.platform`` 判定平台，配合非 ASCII 路径即可在 Linux 上
    覆盖原本只有 Windows 才触发的副本分支。调用方须确认路径为非 ASCII，
    并用 :func:`_assert_temp_copy_used` 断言副本确实建立（防止 patch 失效
    后静默退回直接分支）。
    """
    with patch.object(sys, "platform", "win32"):
        yield


def _assert_temp_copy_used() -> Path:
    """断言最近一次加载确实走了临时副本分支，返回副本目录。"""
    cached = ml._cached_tmp_dir
    assert cached is not None, "未建立临时副本：forced-copy 未生效（静默退回直接分支）"
    assert cached.is_dir(), f"临时副本目录不存在: {cached}"
    return cached


def _require_native_direct_branch(model_path: Path) -> None:
    """确认当前平台与路径会让 loader 走直接加载分支，否则跳过。

    直接加载分支的条件是 ``sys.platform != "win32"`` 或路径纯 ASCII；
    仅在 Windows 且路径含非 ASCII（此时必然走临时副本）时跳过，Linux
    上永不跳过。
    """
    if sys.platform == "win32" and not ml._is_ascii_path(model_path.resolve()):
        pytest.skip("Windows 非 ASCII 路径必走临时副本分支；该用例覆盖直接加载分支")


# ---------------------------------------------------------------------------
# autouse 夹具：测试边界隔离（重定向临时根 + 所有权清理 + 全局量/容量复位）
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_loader_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Generator[None, None, None]:
    """测试边界隔离夹具。

    1. 把 ``tempfile.gettempdir`` 重定向到 ``tmp_path/sys_tmp``，使 loader
       的临时副本全部落在 pytest 管理的目录内，不污染系统临时目录；
    2. 快照模块级副本缓存全局量、本测试所有权基线与资产缓存容量；
    3. 测试开始先用 ``_cleanup_temp()`` 清理上一测试可能遗留的副本目录
       （不裸置 ``_cached_tmp_dir = None``，避免制造 atexit 无法回收的孤儿），
       并直接清空 MuJoCo 资产缓存；
    4. 测试结束只删除本测试新建且属于本进程前缀的目录，恢复全局量、
       恢复资产缓存容量并清空缓存；失败路径同样执行。
    """
    sys_tmp = tmp_path / "sys_tmp"
    sys_tmp.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(sys_tmp))

    before_dirs = _snapshot_owned_dirs(sys_tmp)
    globals_before = _snapshot_loader_globals()
    capacity_before = _asset_cache_capacity()

    ml._cleanup_temp()
    _clear_asset_cache_directly()
    try:
        yield
    finally:
        ml._cleanup_temp()
        _cleanup_owned_mj_model_dirs(sys_tmp, _PID, before_dirs)
        _restore_loader_globals(globals_before)
        if capacity_before is not None:
            _set_asset_cache_capacity(capacity_before)
        _clear_asset_cache_directly()


# ---------------------------------------------------------------------------
# 基础缓存与清理语义
# ---------------------------------------------------------------------------


def test_stale_sweep_deletes_old_dirs(tmp_path: Path) -> None:
    """超过 _STALE_AGE_S 的 mj_model_* 目录被清理，新鲜的保留。"""
    project_root = _make_fake_project(tmp_path)
    tmp_root = Path(tempfile.gettempdir())
    ts = time.time_ns()

    old_dir = tmp_root / f"mj_model_test_old_{ts}"
    fresh_dir = tmp_root / f"mj_model_test_fresh_{ts}"
    old_dir.mkdir()
    fresh_dir.mkdir()

    # 将 old_dir 的 mtime 设为 2 小时前（超过 _STALE_AGE_S 阈值）
    old_time = time.time() - ml._STALE_AGE_S - 3600
    os.utime(old_dir, (old_time, old_time))

    ml._setup_temp_copy(project_root)

    assert not old_dir.exists(), f"旧目录未被清理: {old_dir}"
    assert fresh_dir.exists(), f"新鲜目录被误删: {fresh_dir}"


def test_cache_reuse_same_signature(tmp_path: Path) -> None:
    """同签名第二次调用复用缓存，返回相同路径。"""
    project_root = _make_fake_project(tmp_path)

    first = ml._setup_temp_copy(project_root)
    second = ml._setup_temp_copy(project_root)

    assert first == second


def test_cache_invalidation_on_sig_change(tmp_path: Path) -> None:
    """签名变化时重新复制，返回不同路径。"""
    project_root = _make_fake_project(tmp_path)

    with patch("src.utils.mujoco_loader._compute_dir_signature", return_value="sig_aaa"):
        first = ml._setup_temp_copy(project_root)
    with patch("src.utils.mujoco_loader._compute_dir_signature", return_value="sig_bbb"):
        second = ml._setup_temp_copy(project_root)

    assert first != second


def test_cleanup_temp_clears_state(tmp_path: Path) -> None:
    """_cleanup_temp 删除目录并清空模块级缓存。"""
    project_root = _make_fake_project(tmp_path)
    ml._setup_temp_copy(project_root)
    created_dir = ml._cached_tmp_dir
    assert created_dir is not None
    assert created_dir.exists()

    ml._cleanup_temp()

    assert not created_dir.exists()
    assert ml._cached_tmp_dir is None


def test_cleanup_temp_safe_when_no_model_loaded() -> None:
    """_cleanup_temp 在 _cached_tmp_dir=None 时安全 no-op（不应抛异常）。

    回归 M5：模块级 atexit.register 在导入时执行，此时若进程从未加载
    模型（_cached_tmp_dir 仍为 None），退出时 atexit 触发 _cleanup_temp
    必须安全返回，不能 NoneType.rmtree 崩溃。
    """
    ml._cached_tmp_dir = None
    # 多次调用也应幂等
    ml._cleanup_temp()
    ml._cleanup_temp()
    assert ml._cached_tmp_dir is None


def test_setup_temp_copy_registers_atexit_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """每个副本目录创建后单独注册 atexit 清理，不依赖模块级缓存指针。

    这是"外部把 _cached_tmp_dir 置空"场景下不遗留孤儿目录的保障
    （例如测试夹具或异常路径复位全局量后再无引用）。
    """
    registered: list[tuple[object, tuple[object, ...], dict[str, object]]] = []
    real_register = atexit.register

    def _spy(
        func: object, *args: object, **kwargs: object
    ) -> object:
        registered.append((func, args, kwargs))
        return real_register(func, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(atexit, "register", _spy)
    project_root = _make_fake_project(tmp_path / "project")

    cached = ml._setup_temp_copy(project_root)

    matches = [
        item
        for item in registered
        if item[0] is shutil.rmtree and item[1] == (cached,)
    ]
    assert len(matches) == 1, "临时副本目录未单独注册 atexit 清理"
    assert matches[0][2].get("ignore_errors") is True


def test_cleanup_owned_dirs_only_deletes_own_new_dirs(tmp_path: Path) -> None:
    """清理函数只删"本进程前缀 + 本测试新建"目录，保留既有/他人/无关目录。"""
    temp_root = Path(tempfile.gettempdir())  # 夹具已重定向到 tmp_path/sys_tmp
    pid = os.getpid()

    # 测试开始前已存在的同前缀目录：不属于本测试，必须保留
    existing_own = temp_root / f"mj_model_{pid}_existing"
    existing_own.mkdir()
    before = _snapshot_owned_dirs(temp_root, pid)

    new_own = temp_root / f"mj_model_{pid}_new"
    other_pid = temp_root / f"mj_model_{pid + 1000}_other"
    similar_prefix = temp_root / f"mj_model_{pid}9_looks_similar"
    unrelated = temp_root / "not_a_model_dir"
    for path in (new_own, other_pid, similar_prefix, unrelated):
        path.mkdir()

    removed = _cleanup_owned_mj_model_dirs(temp_root, pid, before)

    assert removed == [new_own]
    assert not new_own.exists(), "本进程新建目录未被清理"
    assert existing_own.exists(), "测试开始前已存在的同前缀目录被误删"
    assert other_pid.exists(), "其他进程目录被误删"
    assert similar_prefix.exists(), "相似前缀（pid9）目录被误匹配删除"
    assert unrelated.exists(), "无关目录被误删"


def test_temp_copy_sweep_keeps_other_process_dirs(tmp_path: Path) -> None:
    """副本创建触发的 stale-sweep 不删除其他 PID 或无关目录。"""
    temp_root = Path(tempfile.gettempdir())
    other_dir = temp_root / f"mj_model_{_PID + 1000}_other"
    unrelated = temp_root / "unrelated_dir"
    other_dir.mkdir()
    unrelated.mkdir()
    project_root = _make_fake_project(tmp_path / "project")

    cached = ml._setup_temp_copy(project_root)

    assert cached.exists()
    assert cached.name.startswith(_OWN_DIR_PREFIX)
    assert cached.parent == temp_root
    assert other_dir.exists(), "sweep 删除了其他进程的新鲜目录"
    assert unrelated.exists(), "sweep 删除了无关目录"


# ---------------------------------------------------------------------------
# MuJoCo 资产缓存：空缓存、每次加载清空、满缓存回归
# ---------------------------------------------------------------------------


def test_load_with_empty_asset_cache_succeeds(tmp_path: Path) -> None:
    """空缓存下加载成功（测试边界已清空 MuJoCo 资产缓存）。"""
    model, _mesh = _make_mesh_project(
        tmp_path / "plain_project", "assets/unitree_r1d/meshes/part.STL"
    )
    size = _asset_cache_size()
    assert size in (0, None), f"测试开始时资产缓存非空: {size}"

    loaded = ml.load_mujoco_model(model)

    assert loaded.nmeshvert == 9  # 3 个三角形 × 3 顶点
    assert _mesh_vert_z_max(loaded) == pytest.approx(1.0)


def test_same_path_same_mtime_second_new_mesh_content_is_loaded(
    tmp_path: Path,
) -> None:
    """直接分支：同路径 + 同整秒 mtime 改写网格，loader 必须读到新内容。

    修复前：MuJoCo 资产缓存键 = 资源路径 + mtime 整秒，同一秒内改写且
    大小不变的网格会命中旧资产，loader 返回旧几何。修复后每次真正
    ``from_xml_path`` 前清空缓存，加载结果只取决于磁盘当前内容。

    本用例先用旁路 ``from_xml_path``（不经 loader）预填缓存并诊断"旁路会
    命中旧资产"，再证明 loader 读到新几何——修复前此处必失败。
    """
    if sys.platform == "win32":
        pytest.skip("直接加载分支用例在 Windows 上由临时副本分支替代")

    model, mesh = _make_mesh_project(
        tmp_path / "网球项目", "assets/unitree_r1d/meshes/part.STL"
    )
    # 旁路预填缓存（模拟此前已加载过该模型，缓存键 = 路径 + 整秒 mtime）
    preloaded = mujoco.MjModel.from_xml_path(str(model))
    assert _mesh_vert_z_max(preloaded) == pytest.approx(1.0)

    # 同一秒内改写同大小网格，并精确还原 mtime（缓存键不变）
    st = mesh.stat()
    _write_binary_stl(mesh, 3, 2.0)
    os.utime(mesh, (st.st_atime, st.st_mtime))

    # 诊断：旁路加载命中旧资产（证明 stale 前提成立，而非平台偶然）
    stale = mujoco.MjModel.from_xml_path(str(model))
    assert _mesh_vert_z_max(stale) == pytest.approx(1.0), (
        "测试前提失效：旁路加载未命中旧资产（MuJoCo 缓存键粒度可能已改变）"
    )

    fresh = ml.load_mujoco_model(model)

    assert fresh is not preloaded
    assert _mesh_vert_z_max(fresh) == pytest.approx(2.0), (
        "loader 未在加载前清空资产缓存，读到旧网格"
    )


@requires_asset_cache_api
def test_loader_clears_asset_cache_before_each_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """每次真正加载前清 1 次缓存：直接分支与 xml_text 分支都不依赖缓存历史。"""
    model, _mesh = _make_mesh_project(
        tmp_path / "plain_project", "assets/unitree_r1d/meshes/part.STL"
    )
    _require_native_direct_branch(model)

    # 旁路预填充缓存，使"清前 size > 0"可断言
    mujoco.MjModel.from_xml_path(str(model))
    assert (_asset_cache_size() or 0) > 0
    records = _install_asset_cache_clear_spy(monkeypatch)

    first = ml.load_mujoco_model(model)
    assert len(records) == 1, f"直接分支加载应清缓存 1 次，实际 {len(records)}"
    before, after = records[0]
    assert before is not None and before > 0
    assert after == 0, "清缓存后缓存未归零"
    assert _mesh_vert_z_max(first) == pytest.approx(1.0)

    # 第二次加载：缓存已被上一次加载重新填充，应再清 1 次
    second = ml.load_mujoco_model(model)
    assert len(records) == 2, f"第二次加载未清缓存，实际调用 {len(records)} 次"
    before2, after2 = records[1]
    assert before2 is not None and before2 > 0
    assert after2 == 0
    assert _mesh_vert_z_max(second) == pytest.approx(1.0)

    # xml_text 参数化分支：同一调用点，必须同样清 1 次
    overridden = ml.load_mujoco_model(model, xml_text=_plain_model_xml(sphere_size="0.3"))
    assert len(records) == 3, f"xml_text 分支加载未清缓存，实际 {len(records)} 次"
    assert records[2][1] == 0
    assert overridden.geom_size[0][0] == pytest.approx(0.3)


@requires_asset_cache_api
def test_loader_loads_modified_mesh_with_full_asset_cache(tmp_path: Path) -> None:
    """满缓存（缩小容量使 Insert 被拒）下，loader 仍能加载同秒改写的网格。

    构造步骤：
    1. 把资产缓存容量缩到 4096 B，先加载目标模型占住缓存；
    2. 加载 filler 模型，其资产 Insert 必须被拒绝（缓存字节数不变）——
       证明缓存已满且 MuJoCo 不做淘汰；
    3. 同路径同整秒改写目标网格，旁路加载命中旧网格（满缓存不刷新）；
    4. loader 加载必须清空缓存并读到新网格（WP2 回归核心）。

    测试结束（含失败）恢复原容量并清空缓存。
    """
    model, mesh = _make_mesh_project(
        tmp_path / "网球项目", "assets/unitree_r1d/meshes/part.STL"
    )
    _require_native_direct_branch(model)
    filler_model, _filler_mesh = _make_mesh_project(
        tmp_path / "filler_project",
        "assets/unitree_r1d/meshes/filler.STL",
        z_scale=3.0,
    )

    initial_capacity = _asset_cache_capacity()
    try:
        assert _set_asset_cache_capacity(4096) == 4096
        assert _asset_cache_capacity() == 4096

        # 1) 目标模型先占住缩小的缓存（此后缓存已接近满）
        preloaded = mujoco.MjModel.from_xml_path(str(model))
        assert _mesh_vert_z_max(preloaded) == pytest.approx(1.0)
        size_after_target = _asset_cache_size()
        assert size_after_target is not None and size_after_target > 0

        # 2) filler 的资产 Insert 被拒绝：缓存字节数不变
        mujoco.MjModel.from_xml_path(str(filler_model))
        assert _asset_cache_size() == size_after_target, (
            "缓存满时 Insert 未被拒绝（无法构造满缓存前提）"
        )

        # 3) 同秒改写目标网格且还原 mtime
        st = mesh.stat()
        _write_binary_stl(mesh, 3, 2.0)
        os.utime(mesh, (st.st_atime, st.st_mtime))

        # 4) 满缓存不淘汰旧条目：旁路加载仍读到旧网格
        stale = mujoco.MjModel.from_xml_path(str(model))
        assert _mesh_vert_z_max(stale) == pytest.approx(1.0)

        # 5) loader 加载前清空缓存 → 新网格可 Insert → 读到新几何
        fresh = ml.load_mujoco_model(model)
        assert _mesh_vert_z_max(fresh) == pytest.approx(2.0), (
            "满缓存下 loader 未清空资产缓存，读到旧网格"
        )
    finally:
        if initial_capacity is not None:
            _set_asset_cache_capacity(initial_capacity)
        _clear_asset_cache_directly()
        assert _asset_cache_size() == 0


# ---------------------------------------------------------------------------
# R1（集中 review 第 1 轮）：缓存 API 存在但清理失败必须中止加载
# ---------------------------------------------------------------------------


def _install_no_load_spy(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """把 ``MjModel.from_xml_path`` 换成立即失败的探针，记录加载尝试。

    故障注入用例要求「缓存清理失败后不得继续加载」：若 loader 仍继续，
    这里抛出的 AssertionError 会让用例失败，而不是静默返回模型。

    Args:
        monkeypatch: pytest 的 monkeypatch 夹具。

    Returns:
        记录到的 from_xml_path 调用路径列表（正常应为空）。
    """
    calls: list[str] = []

    def _forbidden_from_xml_path(path: str) -> mujoco.MjModel:
        calls.append(str(path))
        raise AssertionError(f"缓存清理失败后仍尝试加载模型: {path}")

    monkeypatch.setattr(
        mujoco.MjModel, "from_xml_path", staticmethod(_forbidden_from_xml_path)
    )
    return calls


@requires_asset_cache_api
@pytest.mark.parametrize("exc_type", [TypeError, ValueError, RuntimeError])
def test_loader_raises_when_asset_cache_clear_fails_plain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_type: type[Exception],
) -> None:
    """普通 XML 分支：清理失败必须抛明确 RuntimeError 且不加载模型（R1）。"""
    model, _mesh = _make_mesh_project(
        tmp_path / "plain_project", "assets/unitree_r1d/meshes/part.STL"
    )
    _require_native_direct_branch(model)

    def _boom(_cache: object) -> None:
        raise exc_type("injected cache clear failure")

    monkeypatch.setattr(mujoco, "mj_clearCache", _boom)
    calls = _install_no_load_spy(monkeypatch)

    with pytest.raises(RuntimeError, match="缓存 API 存在但清理失败") as exc_info:
        ml.load_mujoco_model(model)

    assert isinstance(exc_info.value.__cause__, exc_type), (
        f"原始异常未保留为 cause: {exc_info.value.__cause__!r}"
    )
    assert "拒绝继续加载模型" in str(exc_info.value)
    assert calls == [], f"缓存清理失败后仍调用了 from_xml_path: {calls}"


@requires_asset_cache_api
def test_loader_raises_when_asset_cache_clear_fails_xml_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """xml_text 分支：清理失败不加载、临时 XML 清理、源模板不变（R1）。"""
    root = _make_real_project(tmp_path / "plain_project")
    model = root / "src" / "robot" / "model.xml"
    template = _plain_model_xml(sphere_size="0.1")
    model.write_text(template, encoding="utf-8")
    before = sorted(p.name for p in model.parent.iterdir())

    def _boom(_cache: object) -> None:
        raise TypeError("injected cache clear failure")

    monkeypatch.setattr(mujoco, "mj_clearCache", _boom)
    calls = _install_no_load_spy(monkeypatch)

    with pytest.raises(RuntimeError, match="缓存 API 存在但清理失败") as exc_info:
        ml.load_mujoco_model(model, xml_text=_plain_model_xml(sphere_size="0.3"))

    assert isinstance(exc_info.value.__cause__, TypeError)
    assert calls == [], "xml_text 分支清理失败后仍调用了 from_xml_path"
    # 参数化临时 XML 在 finally 中清理，源模板与目录不残留/不被改写
    assert model.read_text(encoding="utf-8") == template, "xml_text 源模板被改写"
    assert sorted(p.name for p in model.parent.iterdir()) == before, (
        "xml_text 临时文件未清理"
    )
    assert not list(model.parent.glob(".mj_text_*"))


@requires_asset_cache_api
def test_loader_raises_when_get_cache_api_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """只有 mj_clearCache、缺 mj_getCache 属「API 存在但不可用」，必须报错。"""
    model, _mesh = _make_mesh_project(
        tmp_path / "plain_project", "assets/unitree_r1d/meshes/part.STL"
    )
    _require_native_direct_branch(model)
    monkeypatch.delattr(mujoco, "mj_getCache")
    calls = _install_no_load_spy(monkeypatch)

    with pytest.raises(RuntimeError, match="缓存 API 存在但清理失败") as exc_info:
        ml.load_mujoco_model(model)

    # 无 cache 参数的兜底调用触发 TypeError，被包装并保留为 cause
    assert isinstance(exc_info.value.__cause__, TypeError)
    assert calls == []


def test_loader_skips_cache_clear_when_api_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """API 确实不存在时保留 getattr 兼容：普通 XML 与 xml_text 均可加载。"""
    model, _mesh = _make_mesh_project(
        tmp_path / "plain_project", "assets/unitree_r1d/meshes/part.STL"
    )
    _require_native_direct_branch(model)
    monkeypatch.delattr(mujoco, "mj_clearCache", raising=False)
    monkeypatch.delattr(mujoco, "mj_getCache", raising=False)

    loaded = ml.load_mujoco_model(model)
    assert loaded.nmeshvert > 0, "缺 API 兼容分支未成功加载网格模型"

    overridden = ml.load_mujoco_model(
        model, xml_text=_plain_model_xml(sphere_size="0.3")
    )
    assert overridden.geom_size[0][0] == pytest.approx(0.3)


# ---------------------------------------------------------------------------
# MC-41：mujoco.FatalError 必须链式转为 RuntimeError（不原样泄漏）
# ---------------------------------------------------------------------------


def _install_fatal_error_loader(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """把 ``MjModel.from_xml_path`` 换成抛 ``mujoco.FatalError`` 的探针。

    注入真实的 ``mujoco.FatalError``（MuJoCo 编译/加载失败时 C 层抛出的
    异常类型），记录每次加载尝试的路径，供断言“加载确实被尝试过且失败
    被包装”。

    Args:
        monkeypatch: pytest 的 monkeypatch 夹具。

    Returns:
        记录到的 from_xml_path 调用路径列表。
    """
    calls: list[str] = []

    def _fatal_from_xml_path(path: str) -> mujoco.MjModel:
        calls.append(str(path))
        raise mujoco.FatalError("injected compile failure")

    monkeypatch.setattr(
        mujoco.MjModel, "from_xml_path", staticmethod(_fatal_from_xml_path)
    )
    return calls


def test_loader_wraps_fatal_error_as_runtime_error_plain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """普通 XML 分支：FatalError → RuntimeError（保留 cause），清缓存先于加载。"""
    model, _mesh = _make_mesh_project(
        tmp_path / "plain_project", "assets/unitree_r1d/meshes/part.STL"
    )
    _require_native_direct_branch(model)
    clear_records = _install_asset_cache_clear_spy(monkeypatch)
    calls = _install_fatal_error_loader(monkeypatch)

    with pytest.raises(RuntimeError, match="MuJoCo 模型加载失败") as exc_info:
        ml.load_mujoco_model(model)

    assert isinstance(exc_info.value.__cause__, mujoco.FatalError), (
        f"原始 FatalError 未保留为 cause: {exc_info.value.__cause__!r}"
    )
    assert str(model) in str(exc_info.value), "错误信息未包含加载路径"
    assert calls == [str(model)], "加载前未尝试 from_xml_path"
    assert len(clear_records) == 1, "FatalError 路径未先清空资产缓存"


def test_loader_wraps_fatal_error_as_runtime_error_xml_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """xml_text 分支：FatalError → RuntimeError；临时 XML 清理、源模板不变。"""
    root = _make_real_project(tmp_path / "plain_project")
    model = root / "src" / "robot" / "model.xml"
    template = _plain_model_xml(sphere_size="0.1")
    model.write_text(template, encoding="utf-8")
    before = sorted(p.name for p in model.parent.iterdir())
    clear_records = _install_asset_cache_clear_spy(monkeypatch)
    calls = _install_fatal_error_loader(monkeypatch)

    with pytest.raises(RuntimeError, match="MuJoCo 模型加载失败") as exc_info:
        ml.load_mujoco_model(model, xml_text=_plain_model_xml(sphere_size="0.3"))

    assert isinstance(exc_info.value.__cause__, mujoco.FatalError)
    assert len(calls) == 1
    assert len(clear_records) == 1, "xml_text 分支未先清空资产缓存"
    assert model.read_text(encoding="utf-8") == template, "xml_text 源模板被改写"
    assert sorted(p.name for p in model.parent.iterdir()) == before, (
        "xml_text 临时文件未清理"
    )
    assert not list(model.parent.glob(".mj_text_*"))


# ---------------------------------------------------------------------------
# Task 2.4：内容感知副本缓存 + xml_text 参数化加载
# ---------------------------------------------------------------------------


def test_d2_mesh_and_nested_xml_invalidate_cache(tmp_path: Path) -> None:
    """D2 网格与嵌套 XML 变更都必须使副本缓存失效并加载到新内容。

    旧签名只覆盖 src/robot/*.xml（非递归）和 assets/rm_65 网格，
    assets/unitree_d2 网格与 src/robot 嵌套目录 XML 均不在键内，
    修改后仍会读到旧副本。Linux 上非 ASCII 根原本走直接分支、完全不
    触发副本缓存，这里用 forced-copy 显式覆盖。
    """
    root = _make_real_project(tmp_path / "网球项目")
    mesh = root / "assets" / "unitree_d2" / "meshes" / "part.STL"
    _write_binary_stl(mesh, 2)
    model = root / "src" / "robot" / "model.xml"
    model.write_text(_d2_mesh_model_xml(), encoding="utf-8")
    nested = root / "src" / "robot" / "nested" / "extra.xml"
    nested.write_text(_nested_extra_xml("extra"), encoding="utf-8")

    with _forced_copy_branch():
        m1 = ml.load_mujoco_model(model)
    _assert_temp_copy_used()
    assert m1.nbody == 3  # world + arm + extra
    assert m1.nmeshvert == 6  # 2 个三角形 × 3 顶点

    # D2 网格变更 → 副本缓存必须失效，读到新网格
    _write_binary_stl(mesh, 4)
    with _forced_copy_branch():
        m2 = ml.load_mujoco_model(model)
    assert m2.nmeshvert == 12, "D2 网格变更后仍读到旧副本"

    # 嵌套 XML（模拟 d2 片段 include）变更 → 副本缓存必须失效
    nested.write_text(_nested_extra_xml("extra_renamed"), encoding="utf-8")
    with _forced_copy_branch():
        m3 = ml.load_mujoco_model(model)
    names = {_body_name(m3, i) for i in range(m3.nbody)}
    assert "extra_renamed" in names, "嵌套 XML 变更后仍读到旧副本"


def test_equal_metadata_changed_content_invalidates(tmp_path: Path) -> None:
    """文件名与 mtime 完全一致但内容变化时，必须凭内容摘要重新复制。"""
    root = _make_real_project(tmp_path / "网球项目")
    model = root / "src" / "robot" / "model.xml"
    model.write_text(_plain_model_xml(sphere_size="0.1"), encoding="utf-8")

    with _forced_copy_branch():
        m1 = ml.load_mujoco_model(model)
    _assert_temp_copy_used()
    assert m1.geom_size[0][0] == pytest.approx(0.1)

    # 改内容但把 mtime 精确还原，模拟"元数据不变、内容已变"
    st = model.stat()
    model.write_text(_plain_model_xml(sphere_size="0.3"), encoding="utf-8")
    os.utime(model, (st.st_atime, st.st_mtime))

    with _forced_copy_branch():
        m2 = ml.load_mujoco_model(model)
    assert m2.geom_size[0][0] == pytest.approx(0.3), "mtime 未变时内容变更未使副本缓存失效"


def test_cache_does_not_cross_project_roots(tmp_path: Path) -> None:
    """不同项目根（同名文件、同 mtime、不同内容）不得共享缓存副本。"""
    root_a = _make_real_project(tmp_path / "项目甲")
    root_b = _make_real_project(tmp_path / "项目乙")
    model_a = root_a / "src" / "robot" / "model.xml"
    model_b = root_b / "src" / "robot" / "model.xml"
    model_a.write_text(_plain_model_xml(body_name="from_a"), encoding="utf-8")
    model_b.write_text(_plain_model_xml(body_name="from_b"), encoding="utf-8")

    # 抹平 mtime 差异，确保判等不可能依赖时间戳
    stamp = time.time() - 5000
    for path in (model_a, model_b):
        os.utime(path, (stamp, stamp))

    with _forced_copy_branch():
        m_a = ml.load_mujoco_model(model_a)
    with _forced_copy_branch():
        m_b = ml.load_mujoco_model(model_b)
    assert _body_name(m_a, 1) == "from_a"
    assert _body_name(m_b, 1) == "from_b", "跨项目根复用了同一份缓存副本"


def test_xml_override_keeps_source_unchanged(tmp_path: Path) -> None:
    """xml_text 参数化编译不改源模板、不残留临时 XML（直接加载分支）。"""
    root = _make_real_project(tmp_path / "plain_project")
    model = root / "src" / "robot" / "model.xml"
    original_text = _plain_model_xml(sphere_size="0.1")
    model.write_text(original_text, encoding="utf-8")
    _require_native_direct_branch(model)
    before_names = sorted(p.name for p in model.parent.iterdir())
    before_hash = hashlib.sha256(model.read_bytes()).hexdigest()

    loaded = ml.load_mujoco_model(
        model, xml_text=_plain_model_xml(sphere_size="0.3")
    )

    assert loaded.geom_size[0][0] == pytest.approx(0.3)
    assert model.read_text(encoding="utf-8") == original_text, "源模板被覆盖"
    assert hashlib.sha256(model.read_bytes()).hexdigest() == before_hash, (
        "源模板字节（hash）被改变"
    )
    assert sorted(p.name for p in model.parent.iterdir()) == before_names, (
        "原路径分支残留临时 XML"
    )
    assert not list(model.parent.glob(".mj_text_*"))


def test_xml_override_keeps_source_unchanged_in_temp_copy(tmp_path: Path) -> None:
    """临时副本分支下 xml_text 不改源模板/缓存模板、副本无临时 XML 残留。"""
    root = _make_real_project(tmp_path / "网球项目")
    model = root / "src" / "robot" / "model.xml"
    original_text = _plain_model_xml(sphere_size="0.1")
    model.write_text(original_text, encoding="utf-8")

    with _forced_copy_branch():
        warm = ml.load_mujoco_model(model)
    assert warm.geom_size[0][0] == pytest.approx(0.1)
    cached = _assert_temp_copy_used()
    cached_template = cached / "src" / "robot" / "model.xml"
    cached_before = sorted(p.name for p in cached_template.parent.iterdir())

    with _forced_copy_branch():
        loaded = ml.load_mujoco_model(
            model, xml_text=_plain_model_xml(sphere_size="0.3")
        )

    assert loaded.geom_size[0][0] == pytest.approx(0.3)
    assert model.read_text(encoding="utf-8") == original_text, "非 ASCII 分支源模板被覆盖"
    assert cached_template.read_text(encoding="utf-8") == original_text, "缓存模板被覆盖"
    assert sorted(p.name for p in cached_template.parent.iterdir()) == cached_before, (
        "缓存目录残留临时 XML"
    )
    assert not list(cached_template.parent.glob(".mj_text_*"))


def test_xml_override_falls_back_when_source_dir_readonly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """源模板目录不可写时，xml_text 仍可编译（降级到 ASCII 临时副本）。

    只读安装、只读容器挂载下，"读模型"的 API 不应要求能写源码目录。
    模拟方式：只让发往源目录的 mkstemp 抛 PermissionError，其余照常。
    同时断言降级递归只清 1 次缓存（不在两层重复清）。
    """
    root = _make_real_project(tmp_path / "plain_project")
    model = root / "src" / "robot" / "model.xml"
    model.write_text(_plain_model_xml(sphere_size="0.1"), encoding="utf-8")
    before = sorted(p.name for p in model.parent.iterdir())

    real_mkstemp = tempfile.mkstemp
    source_dir = model.parent.resolve()
    clear_records: list[tuple[int | None, int | None]] = []
    if _HAS_ASSET_CACHE_API:
        clear_records = _install_asset_cache_clear_spy(monkeypatch)

    def _guarded_mkstemp(*args: object, **kwargs: object) -> tuple[int, str]:
        target = kwargs.get("dir")
        if target is not None and Path(str(target)).resolve() == source_dir:
            raise PermissionError(13, "目录只读（测试模拟）", str(target))
        return real_mkstemp(*args, **kwargs)  # type: ignore[return-value]

    monkeypatch.setattr(tempfile, "mkstemp", _guarded_mkstemp)

    loaded = ml.load_mujoco_model(
        model, xml_text=_plain_model_xml(sphere_size="0.3")
    )

    assert loaded.geom_size[0][0] == pytest.approx(0.3)
    # 源目录未被写入（无临时 XML 残留）
    assert sorted(p.name for p in model.parent.iterdir()) == before
    # 降级路径确实建立了 ASCII 临时副本
    cached = _assert_temp_copy_used()
    assert (cached / "src" / "robot" / "model.xml").exists()
    # 降级递归路径只清 1 次缓存（由最终 in_place 调用点统一负责）
    if clear_records:
        assert len(clear_records) == 1, "xml_text 降级路径重复清缓存"


def test_temp_copy_dirs_get_write_permission(tmp_path: Path) -> None:
    """只读（0555）源目录复制的副本目录补足属主写权限，源目录不动。

    shutil.copytree 对每个复制目录执行 copystat，Unix 只读安装/容器
    挂载的目录权限会原样带进副本：xml_text 的只读降级路径会在副本内
    mkstemp 再次 PermissionError，rmtree 也清理不掉。Windows 的 chmod
    不控制目录访问，本用例在该平台退化为权限位级别断言（位会真实
    反映在 stat().st_mode），Linux 上是真实权限行为。
    """
    project_root = _make_fake_project(tmp_path)
    nested = project_root / "src" / "robot" / "deep"
    nested.mkdir()
    (nested / "scene.xml").write_text("<mujoco/>", encoding="utf-8")
    readonly_dirs = [
        tmp_path,
        project_root / "src",
        project_root / "src" / "robot",
        nested,
        project_root / "assets",
    ]
    try:
        for path in readonly_dirs:
            os.chmod(path, 0o555)

        tmp = ml._setup_temp_copy(project_root)

        # 副本内全部目录（含嵌套）都有属主写位
        for path in [tmp, *tmp.rglob("*")]:
            if path.is_dir():
                assert stat.S_IMODE(path.stat().st_mode) & stat.S_IWUSR, (
                    f"副本目录缺属主写权限: {path}"
                )
        # 源目录权限未被修改（只动副本）
        for path in readonly_dirs:
            assert not stat.S_IMODE(path.stat().st_mode) & stat.S_IWUSR
    finally:
        for path in readonly_dirs:
            os.chmod(path, 0o755)  # 恢复写权限，保证 tmp_path 可清理


def test_two_overrides_do_not_reuse_model(tmp_path: Path) -> None:
    """两套 xml_text 各编译各的独立 MjModel，不做实例缓存。"""
    root = _make_real_project(tmp_path / "plain_project")
    model = root / "src" / "robot" / "model.xml"
    model.write_text(_plain_model_xml(body_name="template"), encoding="utf-8")

    m1 = ml.load_mujoco_model(model, xml_text=_plain_model_xml(body_name="one"))
    m2 = ml.load_mujoco_model(model, xml_text=_plain_model_xml(body_name="two"))
    m3 = ml.load_mujoco_model(model, xml_text=_plain_model_xml(body_name="one"))

    assert m1 is not m2, "不同 xml_text 复用了同一 MjModel 实例"
    assert m2 is not m3 and m1 is not m3, "MjModel 实例被缓存复用"
    assert _body_name(m1, 1) == "one"
    assert _body_name(m2, 1) == "two"
    assert _body_name(m3, 1) == "one"

    # 无 xml_text 的常规加载不受 override 影响，读的是磁盘模板
    m4 = ml.load_mujoco_model(model)
    assert _body_name(m4, 1) == "template"


def test_unicode_root_and_changed_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """非 ASCII 项目根下切换 cwd 后重载，仍能凭内容摘要取到新模板。"""
    root = _make_real_project(tmp_path / "网球项目")
    model = root / "src" / "robot" / "model.xml"
    model.write_text(_plain_model_xml(body_name="v1"), encoding="utf-8")
    resolved = model.resolve()

    with _forced_copy_branch():
        m1 = ml.load_mujoco_model(resolved)
    _assert_temp_copy_used()
    assert _body_name(m1, 1) == "v1"

    # 内容改为 v2，但 mtime 还原成与 v1 完全一致
    st = model.stat()
    model.write_text(_plain_model_xml(body_name="v2"), encoding="utf-8")
    os.utime(model, (st.st_atime, st.st_mtime))

    # cwd 切到无关目录后用绝对路径重载
    monkeypatch.chdir(tempfile.gettempdir())
    with _forced_copy_branch():
        m2 = ml.load_mujoco_model(resolved)
    assert _body_name(m2, 1) == "v2", "换 cwd 后仍读到旧缓存副本"


def test_r1d_mesh_change_invalidates_loader_cache(tmp_path: Path) -> None:
    """R1D 网格内容变化（相同 mtime/大小）必须使副本缓存失效（Task 2.5a · N0-6）。

    assets/unitree_r1d 纳入 _SIGNATURE_RESOURCE_DIRS 后，同大小同 mtime
    但内容不同的网格必须凭内容摘要触发重新复制，不得命中旧副本。

    注：MuJoCo 加载 STL 会把顶点平移到 mesh 几何中心（整体平移被归一化
    抵消），因此用顶点 z 的相对构型变化（缩放）构造可观测的内容差异，
    而非整体偏移。Linux 上原用例走直接分支、不触发副本缓存，这里用
    forced-copy 显式覆盖。
    """
    root = _make_real_project(tmp_path / "网球项目")
    mesh = root / "assets" / "unitree_r1d" / "meshes" / "part.STL"
    _write_binary_stl(mesh, 3, 1.0)
    model = root / "src" / "robot" / "model.xml"
    model.write_text(
        _mesh_model_xml("assets/unitree_r1d/meshes/part.STL"), encoding="utf-8"
    )

    with _forced_copy_branch():
        m1 = ml.load_mujoco_model(model)
    verts_before = m1.mesh_vert[: m1.nmeshvert].copy()
    _assert_temp_copy_used()

    # 内容变化（顶点 z 从 i*1 变为 i*2），但大小（同三角形数）与
    # mtime 精确还原
    st = mesh.stat()
    _write_binary_stl(mesh, 3, 2.0)
    os.utime(mesh, (st.st_atime, st.st_mtime))

    with _forced_copy_branch():
        m2 = ml.load_mujoco_model(model)
    verts_after = m2.mesh_vert[: m2.nmeshvert]
    assert not (verts_before == verts_after).all(), (
        "R1D 网格内容变化（相同 mtime/大小）后仍读到旧缓存副本"
    )
    # 中心化后顶点 z：i*1 → {-1, 0, 1}；i*2 → {-2, 0, 2}
    assert verts_after[:, 2].max() - verts_before[:, 2].max() == pytest.approx(1.0)
