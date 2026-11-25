"""R4/T2 进程测试共享的握手文件原子发布源码（MC-39 单一事实来源）。

``tests/test_r1d_tuning_process_cleanup.py`` 与
``tests/test_r1d_tuning_process_lifecycle.py`` 都需要启动“写握手文件”的
轻量 worker。此前两个文件各自内联一份相同源码，任何行为变更都要改两处，
且“只把原子写法留在字符串里、实际 worker 恢复非原子写”的变异无法被源码
文本断言检出（见 2026-11-24 merge-precheck 审查 R-11）。

因此把这份源码收敛到本模块：两份测试文件都从这里导入同一份字符串，行为
级用例（通过真实 worker 公开启动路径观察发布窗口）成为唯一验收口径，不再
依赖对源码文本的搜索断言。

约定（worker 侧）：

- worker 必须先把 ``root = sys.argv[1]`` 赋好再调用 ``_write``；
- ``_write(name, data)`` 先写同目录唯一临时文件，写完整关闭后再
  ``os.replace``，读取方要么看不到正式文件、要么看到完整内容；
- 环境变量 ``_HANDSHAKE_TEST_BARRIER`` 仅用于确定性回归测试：等于某个
  ``name`` 时，在 ``os.replace`` 前写 ``<name>.before_replace`` 并轮询
  ``<name>.release``；正常运行不设置该变量。
"""

from __future__ import annotations

#: 确定性发布窗口屏障的环境变量名（worker 与测试共享，避免各写一份字符串）。
HANDSHAKE_TEST_BARRIER_ENV = "_HANDSHAKE_TEST_BARRIER"

# 握手文件原子发布助手：先写同目录唯一临时文件，写完整关闭后再 os.replace。
# 读取方要么看不到正式文件、要么看到完整内容；进程在发布前被终止不会留下内容
# 不完整的正式握手文件，也不存在旧实现 open("w") 先创建空文件的窗口。
# 屏障环境变量仅供确定性回归测试在 os.replace 前暂停，正常运行不设置。
HANDSHAKE_WRITE_SOURCE = r'''
def _write(name, data):
    """原子发布握手文件（同目录临时文件写完整后 os.replace）。"""
    target = os.path.join(root, name)
    partial = os.path.join(root, name + ".partial." + str(os.getpid()))
    with open(partial, "w", encoding="utf-8") as handle:
        handle.write(str(data))
    barrier_name = os.environ.get("_HANDSHAKE_TEST_BARRIER")
    if barrier_name == name:
        marker = os.path.join(root, name + ".before_replace")
        with open(marker, "w", encoding="utf-8") as marker_handle:
            marker_handle.write(str(os.getpid()))
        release_path = os.path.join(root, name + ".release")
        deadline = time.monotonic() + 60.0
        while not os.path.exists(release_path):
            if time.monotonic() > deadline:
                raise RuntimeError("握手发布屏障等待超时: " + name)
            time.sleep(0.002)
    os.replace(partial, target)
'''
