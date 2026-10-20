# -*- coding: utf-8 -*-
"""
probe_reinstantiate.py -- 受控验证 VST 插件生命周期与进程退出行为（Kontakt 8 Portable x64）

已验证结论（2026-10-20，每种模式多次复现）：
  1. **"启动过→卸载→再实例化必崩" 是误判**——再实例化 3/3 成功，与是否启动过无关。
     早期看到的异常/进程死亡是【并发竞态】（Kontakt 初始化与 ASIO open 同时进行），
     已由"VST 加载回到引擎命令队列串行化"修复。
  2. **真正的规则：进程退出前，每个创建过的实例都必须 effClose（unload）。**
     漏掉任何一个 → 进程退出时 0xC0000005 访问冲突（单实例、从未卸载时稳定复现）。
  3. 因此：切换/重载/断开/关闭服务器时都要卸载插件，不要"驻留不卸载"。

用法：python probe_reinstantiate.py <mode>
  single            基线：只加载一次，什么都不做            → 退出 0xC0000005（崩）
  single-start      加载 + start                            → 退出 0xC0000005（崩）
  single-unload     加载 + unload                            → 退出 0（干净）
  single-start-unload 加载 + start + unload                  → 退出 0（干净）
  started-unload    加载 -> start -> unload -> 再加载        → 再实例化成功
  fresh-unload      加载 -> unload(从未 start) -> 再加载     → 再实例化成功
  started-park      加载 -> start -> stop(不 unload) -> 再加载 -> start
  unload-both       两个实例都 unload                        → 退出 0（干净）
  park-unload       第一个只 stop 不 unload，第二个 unload    → 退出 0xC0000005（崩）

每个模式在全新进程中运行，完全串行，不打开 ASIO——排除"并发"和"ASIO"两个混淆因素。
"""

import sys

from vst_host import VSTPlugin, enumerate_vst_plugins


def mark(s):
    print(s, flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "started-unload"
    path = enumerate_vst_plugins()[0]["path"]
    mark("MODE=%s plugin=%s" % (mode, path.split("\\")[-1]))

    p1 = VSTPlugin(path).load()
    mark("load#1 ok name=%s" % p1.info().get("name"))

    if mode == "single":
        pass                       # 基线：只加载一次，什么都不做
    elif mode == "single-start":
        p1.start(48000.0, 512)
        mark("start#1 ok")
    elif mode == "single-unload":
        p1.unload()
        mark("unload#1 ok")
    elif mode == "single-start-unload":
        p1.start(48000.0, 512)
        p1.unload()
        mark("start#1 + unload ok")
    elif mode in ("started-unload", "double-start", "unload-both", "park-unload"):
        p1.start(48000.0, 512)
        mark("start#1 ok")
    if mode == "started-park":
        p1.start(48000.0, 512)
        p1.stop()
        mark("start#1 + stop ok")
    if mode in ("started-unload", "fresh-unload", "double-start", "unload-both"):
        p1.unload()
        mark("unload#1 ok")

    if mode.startswith("single"):
        mark("PROBE DONE")
        return

    p2 = VSTPlugin(path).load()
    mark("load#2 ok name=%s reused-path" % p2.info().get("name"))

    if mode in ("started-park", "double-start", "unload-both", "park-unload"):
        p2.start(48000.0, 512)
        mark("start#2 ok")
    if mode in ("unload-both", "park-unload"):
        p2.unload()
        mark("unload#2 ok（两个实例都已 effClose）")

    if mode == "double-start":
        p2.unload()
        mark("unload#2 ok")
        p3 = VSTPlugin(path).load()
        mark("load#3 ok name=%s" % p3.info().get("name"))

    mark("PROBE DONE")


if __name__ == "__main__":
    main()
