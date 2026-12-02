"""MuJoCo 模型安全加载工具。

MuJoCo 底层 C 函数 mj_loadXML 在 Windows 上不支持路径中包含非 ASCII 字符（如中文）。
本模块提供 load_mujoco_model() 函数，自动检测并处理该问题：
- Windows + 非 ASCII 路径 → 复制到临时 ASCII 目录后加载
- 其他情况 → 直接加载

两条路径在真正调用 ``mujoco.MjModel.from_xml_path``（C 层 ``mj_loadXML``）
前都清空 MuJoCo 进程级资产缓存（``mj_clearCache``）：MuJoCo 3.9 的缓存键
只包含「资源路径 + mtime 整秒」，且缓存装满时 ``Insert`` 直接拒绝新资产、
不做淘汰，导致同一秒内改写的内容读到旧资产，且结果依赖此前加载过哪些
模型（全量测试套件的顺序效应）。旧版本 MuJoCo 缺少该 API 时静默跳过
（debug 日志），加载语义不变。

缓存 API 存在但清理失败时**必须中止加载**并抛出明确的 ``RuntimeError``
（保留原始异常为 cause）：继续加载可能命中旧资产，违背本模块「加载结果
只取决于磁盘当前内容」的保证。

代价：清空会丢掉缓存命中、使每次加载退化为冷加载；2026-11-24 本机
Linux / mujoco 3.9.0 实测 RM65 模型较缓存命中路径多约 2–10 ms、
R1D 右臂模型多约 49–85 ms（随资产规模与机器负载变化），清空操作本身
的耗时未单独测量；全量测试套件的增加量随加载次数增长（估计值，需按套件
实测）。该缓存与下方 Task 2.4 的「内容摘要副本缓存」是两层独立机制，
互不影响；``mj_clearCache`` 作用于进程级全局状态，多线程并行加载需外部
串行化。

同时处理 XML 文件中引用的相对路径资源（mesh、texture 等）。

Task 2.4 扩展：
- 缓存键 = (resolved 项目根, 受控资源集合内容摘要)。摘要覆盖
  src/robot 全部嵌套 XML、RM65 网格、assets/unitree_d2 模型资源，
  按文件相对路径 + 内容 sha256 判等，不依赖文件名或秒级 mtime。
- ``xml_text`` 关键字参数支持参数化 XML 加载：在与模板同目录的唯一
  临时文件中编译（保持 include/mesh 相对路径基准），编译完成或失败
  均清理该临时 XML，不修改磁盘模板，也不缓存 MjModel 实例。
"""

import atexit
import hashlib
import logging
import os
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import mujoco

logger = logging.getLogger(__name__)

# 模块级缓存：同一进程只复制一次
# 缓存键 = (resolved 项目根, 资源内容摘要)，任一变化即重新复制
_cached_tmp_dir: Path | None = None
_cached_src_hash: str | None = None
_cached_project_root: Path | None = None

# 崩溃残留目录的判定年龄（秒）：超过此值的 mj_model_* 目录视为上次崩溃残留
_STALE_AGE_S: int = 3600

# 参与内容摘要的资源集合：(相对项目根的目录, 递归匹配模式)
# - src/robot 全部 XML（含嵌套，覆盖 RM65 模型与 D2 片段 d2_arm/d2_assets）
# - RM65 模型实际引用的网格目录
# - Unitree D2 官方模型资源（Task 2.1 并行创建，目录可能尚不存在，允许为空）
# - Unitree R1D 官方模型资源（Task 2.5a 接入）
# 注意：不得把整个 assets/ 纳入摘要（内含大型视觉算法仓库）
_SIGNATURE_RESOURCE_DIRS: tuple[tuple[str, str], ...] = (
    ("src/robot", "*.xml"),
    ("assets/rm_65/urdf/meshes", "*"),
    ("assets/unitree_d2", "*"),
    ("assets/unitree_r1d", "*"),
)


def _is_ascii_path(path: Path) -> bool:
    """检查路径是否仅包含 ASCII 字符。"""
    try:
        str(path).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _compute_dir_signature(project_root: Path) -> str:
    """计算受控模型资源集合的内容摘要（缓存键组成部分）。

    摘要对集合内每个文件的 (相对项目根路径, 内容 sha256) 依序累计哈希：
    文件名相同但内容变化、或元数据（mtime）被还原的修改都会改变摘要，
    杜绝仅按文件名或秒级 mtime 判等导致的旧副本命中。目录不存在时
    （如 assets/unitree_d2 尚未创建）按空集合处理，不报错。

    Args:
        project_root: 项目根目录。

    Returns:
        十六进制摘要字符串（截断 16 位）。
    """
    root = project_root.resolve()
    h = hashlib.sha256()
    for rel_dir, pattern in _SIGNATURE_RESOURCE_DIRS:
        base = root / rel_dir
        if not base.is_dir():
            continue
        for f in sorted(base.rglob(pattern), key=lambda p: p.as_posix()):
            if not f.is_file():
                continue
            h.update(f.relative_to(root).as_posix().encode("utf-8"))
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def _setup_temp_copy(project_root: Path) -> Path:
    """将 src/robot/ 和 assets/ 复制到系统临时目录下的唯一子目录。

    缓存键 = (resolved project_root, 资源内容摘要)：项目根不同或任一受控
    资源内容变化都会重新复制；键失效时顺带清理被替换的旧副本目录。
    每进程生成独立目录（PID 前缀 + mkdtemp 随机串）避免并发进程竞态；
    启动时清理超过 _STALE_AGE_S 的旧崩溃残留目录；每个新建副本目录都
    单独注册 atexit 清理（不依赖模块级 ``_cached_tmp_dir`` 是否仍指向它），
    ``_cleanup_temp`` 仍是进程内主动清理入口。
    """
    global _cached_tmp_dir, _cached_src_hash, _cached_project_root

    resolved_root = project_root.resolve()
    sig = _compute_dir_signature(project_root)
    if (
        _cached_tmp_dir is not None
        and _cached_project_root == resolved_root
        and _cached_src_hash == sig
    ):
        if _cached_tmp_dir.exists():
            logger.debug("复用缓存的临时模型目录: %s", _cached_tmp_dir)
            return _cached_tmp_dir
        logger.warning("缓存临时目录已被删除: %s，重新复制", _cached_tmp_dir)
        _cached_tmp_dir = None

    if _cached_tmp_dir is not None:
        # 缓存键已失效：立即清理被替换的旧副本目录，减少残留
        logger.info("缓存键失效，清理旧临时目录: %s", _cached_tmp_dir)
        shutil.rmtree(_cached_tmp_dir, ignore_errors=True)
        _cached_tmp_dir = None

    # 清理崩溃残留：超过 _STALE_AGE_S 的同类 mj_model_* 目录
    tmp_root = Path(tempfile.gettempdir())
    stale_threshold = time.time() - _STALE_AGE_S
    for old in tmp_root.glob("mj_model_*"):
        try:
            if old.is_dir() and old.stat().st_mtime < stale_threshold:
                shutil.rmtree(old, ignore_errors=True)
        except OSError:
            pass

    # 每进程唯一目录：mkdtemp 自带随机串，PID 前缀便于人工识别/清理
    tmp = Path(tempfile.mkdtemp(prefix=f"mj_model_{os.getpid()}_"))
    # 每个副本目录创建后立即单独注册 atexit 清理：即使外部（测试夹具、
    # 异常路径）把模块级 _cached_tmp_dir 置空导致 _cleanup_temp 找不到
    # 它，进程退出时仍会按目录回收，避免跨测试文件遗留孤儿目录。
    # 每个 mkdtemp 只创建一次目录，因此每个目录只注册一次（幂等）。
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    logger.info("复制模型文件到临时目录: %s", tmp)

    robot_dst = tmp / "src" / "robot"
    robot_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(project_root / "src" / "robot", robot_dst)

    assets_src = project_root / "assets"
    if assets_src.exists():
        shutil.copytree(assets_src, tmp / "assets")

    # copytree 对每个复制目录执行 copystat：Unix 只读安装/容器挂载的
    # 0555 源目录会把权限位原样带进副本，导致 xml_text 降级路径在副本
    # 目录内创建临时 XML 再次失败、rmtree 也无法清理只读目录。仅对
    # 副本目录补足属主写位（不动源目录，不改文件权限）。
    _ensure_dirs_writable(tmp)

    _cached_tmp_dir = tmp
    _cached_src_hash = sig
    _cached_project_root = resolved_root
    return tmp


def _ensure_dirs_writable(root: Path) -> None:
    """给临时副本的全部目录补足属主写权限（只动副本，不动源目录）。

    shutil.copytree 递归复制时对每个目录执行 copystat：Unix 下 0555
    （r-x）的只读源目录会把权限位原样带进副本，于是 (1) xml_text 的
    只读目录降级路径在副本目录内 mkstemp 再次 PermissionError——
    恰是该降级想要服务的只读部署场景；(2) rmtree 清理副本与崩溃残留
    清扫都会在只读目录上失败，留下永久残留。此处仅对副本目录 OR 上
    属主写位；文件权限不动（副本中的只读文件不影响编译加载）。

    Args:
        root: 临时副本根目录。
    """
    for dirpath, _dirnames, _filenames in os.walk(root):
        path = Path(dirpath)
        try:
            mode = stat.S_IMODE(path.stat().st_mode)
            if not mode & stat.S_IWUSR:
                os.chmod(path, mode | stat.S_IWUSR)
        except OSError as exc:  # pragma: no cover - 副本被外部并发改动
            logger.warning("补足临时副本目录写权限失败: %s (%s)", path, exc)


def _cleanup_temp() -> None:
    """进程退出时清理临时目录。"""
    global _cached_tmp_dir, _cached_src_hash, _cached_project_root
    if _cached_tmp_dir is not None:
        shutil.rmtree(_cached_tmp_dir, ignore_errors=True)
        _cached_tmp_dir = None
    _cached_src_hash = None
    _cached_project_root = None


def _clear_mujoco_asset_cache() -> None:
    """清空 MuJoCo 进程级资产缓存（MuJoCo 3.9+ 的 ``mj_clearCache``）。

    清理 API 存在但调用失败时抛 ``RuntimeError`` 拒绝本次加载（不静默继续、
    不回退旧资产）；仅当旧版 MuJoCo 确实没有该 API 时 debug 跳过。

    MuJoCo 3.9 的资产缓存键只包含「资源文件路径 + mtime **整秒**」，容量
    默认 500 MiB，满后 ``Insert`` 直接拒绝新资产、不做淘汰。若不清空，
    同一秒内改写且大小不变的网格/嵌套 XML 会命中旧资产，加载结果还会
    依赖此前加载过哪些模型（全量测试套件的顺序效应）。因此每次真正调用
    ``MjModel.from_xml_path`` 之前都清空缓存，使加载结果只取决于磁盘
    当前内容。

    3.9.0 的签名是 ``mj_clearCache(cache: CapsuleType)``，cache 由
    ``mj_getCache()`` 取；无参调用会抛 ``TypeError``。这里用 ``getattr``
    探测而不是比较版本号：requirements 只要求 ``mujoco>=3.0.0``，只有
    旧版本确实没有该 API 时才静默跳过（debug 日志，加载语义不变）。

    仅当 API 确实不存在时保留兼容跳过；API 存在但调用失败（``TypeError``
    / ``ValueError`` / ``RuntimeError``）时必须抛出不吞异常的
    ``RuntimeError``，且不得继续调用 ``MjModel.from_xml_path``——否则本次
    「先清缓存再加载」的内容新鲜性保证失效，可能读到缓存里的旧网格/XML。

    Raises:
        RuntimeError: 资产缓存 API 存在但清理失败；原始异常保留为 cause。

    注意:
        清空会让本次加载退化为冷加载（2026-11-24 实测 RM65 约多 2–10 ms、
        R1D 约多 49–85 ms，随资产规模与机器负载变化）；清空操作本身的
        耗时未单独测量。该缓存是进程级全局状态，多线程并行加载需外部
        串行化，且与 :func:`_setup_temp_copy` 的内容摘要副本缓存互不影响。
    """
    clear = getattr(mujoco, "mj_clearCache", None)
    if clear is None:
        logger.debug("当前 MuJoCo 版本无 mj_clearCache，跳过资产缓存清理")
        return
    get_cache = getattr(mujoco, "mj_getCache", None)
    try:
        if get_cache is None:  # 防御式兜底：异形绑定可能不接受 cache 参数
            clear()
        else:
            clear(get_cache())
    except (TypeError, ValueError, RuntimeError) as exc:
        # 清理失败不能静默继续：继续加载可能命中旧资产，必须中止本次加载
        raise RuntimeError(
            "MuJoCo 资产缓存 API 存在但清理失败；为避免读取旧资产，"
            "拒绝继续加载模型"
        ) from exc


# 模块导入时注册一次（而非每次 _setup_temp_copy 注册），避免长生命周期进程
# 中签名变化导致多次注册。_cleanup_temp 在 _cached_tmp_dir=None 时安全 no-op。
atexit.register(_cleanup_temp)


def load_mujoco_model(
    model_path: Path,
    *,
    xml_text: str | None = None,
    xml_transform: Callable[[str], str] | None = None,
) -> mujoco.MjModel:
    """安全加载 MuJoCo 模型，自动处理 Windows 非 ASCII 路径问题。

    当在 Windows 上且路径包含非 ASCII 字符时，将 src/robot/ 和 assets/
    复制到临时 ASCII 目录后加载模型。其他情况直接使用原始路径。

    Args:
        model_path: MuJoCo XML 模板文件路径。``xml_text``/``xml_transform``
            非 None 时其内容由参数化路径提供，但文件所在目录仍作为
            include/mesh 等相对资源的解析基准（非 ASCII 分支下即临时副本
            中的对应目录）。
        xml_text: 参数化 XML 文本，仅用于本次实例化，不写回磁盘模板。
            非 None 时在与模板同目录的唯一临时 XML 文件中编译，编译
            完成或失败均清理该临时文件；若该目录不可写（只读安装、
            只读容器挂载），自动降级到 ASCII 临时副本中的对应目录
            编译，因此本 API 不要求源码目录可写。不做 MjModel 实例
            缓存，每次调用返回独立模型。必须以关键字参数传递（兼容
            既有位置传参）。
        xml_transform: 可选的 XML 文本变换回调。仅当 ``xml_text`` 为
            None 时生效：读取模板文件（或非 ASCII 临时副本中的对应
            文件）文本并传给回调，返回值作为本次编译的 XML 文本。这
            让规划专用派生模型复用同一套路径解析、资产缓存清理与只读
            目录降级逻辑；出现异常时原样向上抛出，不静默回退原始模型。
            不得与 ``xml_text`` 同时提供。

    Returns:
        加载完成的 MjModel 对象（每次调用均为新实例）。

    Raises:
        ValueError: ``xml_text`` 与 ``xml_transform`` 同时提供。
        Exception: ``xml_transform`` 自身抛出的异常原样向上传递。

    注意:
        真正加载前会清空 MuJoCo 资产缓存（见 :func:`_clear_mujoco_asset_cache`），
        因此每次调用都会退化为冷加载（2026-11-24 实测 RM65 约多 2–10 ms、
        R1D 约多 49–85 ms）；这是让加载结果与缓存历史解耦、避免「路径 +
        mtime 整秒」命中旧资产的必要代价。
    """
    if xml_text is not None and xml_transform is not None:
        raise ValueError("xml_text 与 xml_transform 不能同时提供")
    path = Path(model_path).resolve()

    # 非 Windows 或纯 ASCII 路径：直接加载
    if sys.platform != "win32" or _is_ascii_path(path):
        base_xml = path
    else:
        # Windows + 非 ASCII 路径：需要复制到临时目录
        # 推断项目根目录（model_path 通常为 .../mujoco_sim/src/robot/xxx.xml）
        # 支持也放在 scripts/ 下直接调用的场景
        project_root = _infer_project_root(path)
        tmp = _setup_temp_copy(project_root)

        # 根据原始路径中的相对位置计算临时路径
        try:
            rel = path.relative_to(project_root)
            base_xml = tmp / rel
        except ValueError:
            # path 不在 project_root 下（不太可能），退回 src/robot/<文件名>
            base_xml = tmp / "src" / "robot" / path.name

        if not base_xml.exists():
            raise FileNotFoundError(
                f"临时目录中未找到模型文件: {base_xml} "
                f"(原始路径: {model_path})"
            )

        logger.info("从临时路径加载模型: %s (原路径: %s)", base_xml, model_path)

    if xml_text is not None:
        return _compile_xml_text_in_place(base_xml, xml_text)
    if xml_transform is not None:
        # 派生模型复用同一路径解析与编译入口：模板文本来自 base_xml
        # （非 ASCII 分支下即临时副本），相对资源仍以 base_xml 所在目录
        # 为基准；变换失败原样抛出，不退回未变换的原始模型。
        template_text = base_xml.read_text(encoding="utf-8-sig")
        return _compile_xml_text_in_place(base_xml, xml_transform(template_text))
    # 清空 MuJoCo 资产缓存 → 加载；FatalError 链式转 RuntimeError（MC-41）
    return _load_model_from_xml_path(base_xml)


def _load_model_from_xml_path(xml_path: Path) -> mujoco.MjModel:
    """清空资产缓存后加载 XML，并把 ``mujoco.FatalError`` 链式转为 ``RuntimeError``。

    顺序保证（MC-41）：先清空 MuJoCo 进程级资产缓存，再调用
    ``MjModel.from_xml_path``；缓存清空失败时后续加载根本不发生（异常由
    :func:`_clear_mujoco_asset_cache` 直接抛出）。

    ``mujoco.FatalError`` 是 MuJoCo C 层（``mj_loadXML`` 编译/加载失败）抛出的
    异常类型。它对调用方不是稳定的公共错误类型（不同 MuJoCo 版本可能变化），
    因此这里统一包装为 ``RuntimeError`` 并以 ``raise ... from exc`` 保留原始
    异常为 cause；消息中带上失败路径，便于定位是模板还是参数化临时 XML。

    Args:
        xml_path: 实际交给 MuJoCo 加载的 XML 路径（可能是参数化临时 XML）。

    Returns:
        加载完成的 MjModel 对象（每次调用均为新实例）。

    Raises:
        RuntimeError: 资产缓存清理失败（原始异常为 cause），或
            ``mujoco.FatalError`` 加载失败（原始异常为 cause）。
    """
    _clear_mujoco_asset_cache()
    try:
        return mujoco.MjModel.from_xml_path(str(xml_path))
    except mujoco.FatalError as exc:
        raise RuntimeError(
            f"MuJoCo 模型加载失败（mujoco.FatalError）: {xml_path}"
        ) from exc


def _compile_xml_text_in_place(
    base_xml: Path, xml_text: str, *, allow_temp_copy_fallback: bool = True
) -> mujoco.MjModel:
    """在与 base_xml 同目录的唯一临时文件中编译参数化 XML 文本。

    同目录放置保证 include/mesh/texture 等相对资源路径与原模板的解析
    基准一致（非 ASCII 分支下该目录即临时 ASCII 副本中的对应目录）。
    编译成功或失败都在 finally 中删除临时 XML；不覆盖 base_xml 指向的
    源模板或缓存模板，也不缓存编译出的 MjModel 实例。

    源目录不可写（只读安装、只读容器挂载）时，``mkstemp`` 会失败；
    此时降级到「ASCII 临时副本」中重试（``allow_temp_copy_fallback``），
    使只读部署仍可加载，而不是把"读模型"变成"必须能写源码目录"。

    Args:
        base_xml: 模板 XML 路径（仅取其所在目录作为资源解析基准）。
        xml_text: 待编译的完整 MJCF 文本。
        allow_temp_copy_fallback: 源目录不可写时是否允许降级到 ASCII
            临时副本；递归调用自身时置 False，避免无限降级。

    Returns:
        新编译的 MjModel 对象（每次调用独立）。
    """
    try:
        fd, name = tempfile.mkstemp(
            prefix=".mj_text_", suffix=".xml", dir=str(base_xml.parent)
        )
    except OSError as exc:
        if not allow_temp_copy_fallback:
            raise
        return _compile_xml_text_via_temp_copy(base_xml, xml_text, exc)
    tmp_xml = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(xml_text)
        logger.debug("从参数化临时 XML 编译模型: %s (基准模板: %s)", tmp_xml, base_xml)
        # 清空 MuJoCo 资产缓存 → 加载；FatalError 链式转 RuntimeError（MC-41）
        return _load_model_from_xml_path(tmp_xml)
    finally:
        try:
            tmp_xml.unlink()
        except OSError as exc:  # pragma: no cover - Windows 极端文件占用
            logger.warning("清理参数化临时 XML 失败: %s (%s)", tmp_xml, exc)


def _compile_xml_text_via_temp_copy(
    base_xml: Path, xml_text: str, cause: OSError
) -> mujoco.MjModel:
    """源模板目录不可写时，改用 ASCII 临时副本的同目录文件编译。

    副本中的相对目录结构与项目根一致（``_setup_temp_copy`` 复制
    src/robot 与 assets），因此 include/mesh 的相对基准仍成立。

    Args:
        base_xml: 原模板 XML 路径（源目录不可写）。
        xml_text: 待编译的完整 MJCF 文本。
        cause: 触发降级的原始 OSError（副本内仍失败时原样抛出）。

    Returns:
        新编译的 MjModel 对象。
    """
    cached = _cached_tmp_dir
    if cached is not None:
        try:
            Path(base_xml).resolve().relative_to(Path(cached).resolve())
        except ValueError:
            pass
        else:  # 已在临时副本中仍不可写：无可再降级，抛原始错误
            raise cause

    # 本函数不直接调用 from_xml_path：最终编译由 _compile_xml_text_in_place
    # 完成，其加载前的资产缓存清理由该函数统一负责。
    project_root = _infer_project_root(base_xml)
    tmp = _setup_temp_copy(project_root)
    try:
        rel = Path(base_xml).resolve().relative_to(project_root.resolve())
    except ValueError:
        raise cause
    fallback_base = tmp / rel
    logger.warning(
        "模板目录不可写（%s），改用 ASCII 临时副本编译: %s → %s",
        cause,
        base_xml,
        fallback_base,
    )
    return _compile_xml_text_in_place(
        fallback_base, xml_text, allow_temp_copy_fallback=False
    )


def _infer_project_root(model_path: Path) -> Path:
    """从模型文件路径推断项目根目录。

    假设目录结构为:
        mujoco_sim/src/robot/xxx.xml  → mujoco_sim/
        mujoco_sim/assets/...         → mujoco_sim/

    Args:
        model_path: 模型文件路径。

    Returns:
        推断的项目根目录路径。
    """
    resolved = model_path.resolve()

    # 向上查找包含 src/robot/ 的目录
    for parent in resolved.parents:
        if (parent / "src" / "robot").is_dir() and (parent / "assets").is_dir():
            return parent

    # 回退：假设模型文件在 src/robot/ 下，往上两级
    return model_path.parent.parent.parent
