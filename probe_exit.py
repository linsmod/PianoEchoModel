# -*- coding: utf-8 -*-
"""
probe_exit.py -- 测 Kontakt 在不同加载路径下的进程退出行为（退出码 + 退出耗时）。

用法：python -u probe_exit.py <main|engine|asio>
  main    : 主线程 load -> start -> unload        （基线，已知干净）
  engine  : 引擎线程 load -> unload               （服务器加载插件的方式）
  asio    : 开 ASIO + 采集 + 引擎线程 load -> unload -> close（服务器完整路径）

脚本只打印阶段标记；退出码与总耗时由 _watch_exit.ps1 记录。
注意：AsioEngine 的引擎线程是 daemon，没有 stop()，进程退出时随之结束。
"""

import sys
import time

from asio_engine import AsioEngine
from vst_host import VSTPlugin, enumerate_vst_plugins

t0 = time.time()
mode = sys.argv[1] if len(sys.argv) > 1 else "engine"
path = enumerate_vst_plugins()[0]["path"]
print("MODE=%s plugin=%s" % (mode, path.split("\\")[-1]), flush=True)


def lap(tag):
    print("%s +%.1fs" % (tag, time.time() - t0), flush=True)


if mode == "main":
    v = VSTPlugin(path).load()
    lap("main: load ok")
    v.start(48000.0, 512)
    v.unload()
    lap("main: unload ok")
elif mode == "engine":
    eng = AsioEngine()
    eng.start()
    r = eng.vst_load(path)
    lap("engine: vst_load ok=%s" % r.get("ok"))
    eng.vst_unload()
    lap("engine: vst_unload done")
else:  # asio：完整服务器路径
    eng = AsioEngine()
    eng.start()
    o = eng.open(0)
    lap("asio: open ok=%s" % o.get("ok"))
    s = eng.start_stream(capture=False)
    lap("asio: start_stream ok=%s" % s.get("ok"))
    r = eng.vst_load(path)
    lap("asio: vst_load ok=%s" % r.get("ok"))
    eng.vst_unload()
    lap("asio: vst_unload done")
    c = eng.close()
    lap("asio: close ok=%s" % c.get("ok"))

print("PRE_EXIT elapsed=%.1fs" % (time.time() - t0), flush=True)
