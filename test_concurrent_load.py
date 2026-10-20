# -*- coding: utf-8 -*-
"""
test_concurrent_load.py -- 复现“VST 加载与 ASIO 连接并发”场景（非 web 路径）

场景与钢琴页三 track 并行加载一致：
  线程A: open(设备0) -> start_stream(capture=False)
  线程B: vst_load(第一个 VST 插件，通常是最慢的 Kontakt)
两线程同时启动，观察 ASIO open 是否失败、VST 是否加载成功。

用法：python test_concurrent_load.py [轮数，默认 3]
输出同时写入同目录 test_concurrent_load.log
"""

import sys
import threading
import time

from asio_engine import AsioEngine, enumerate_drivers
from vst_host import enumerate_vst_plugins

LOG = "test_concurrent_load.log"


class Tee(object):
    def __init__(self, path):
        self._f = open(path, "w", encoding="utf-8", buffering=1)

    def write(self, s):
        try:
            sys.__stdout__.write(s)
        except Exception:  # noqa: BLE001
            pass
        self._f.write(s)

    def flush(self):
        try:
            sys.__stdout__.flush()
        except Exception:  # noqa: BLE001
            pass
        self._f.flush()


def run_round(rnd, path):
    print("\n===== 第 %d 轮：并发 open + vst_load =====" % rnd)
    eng = AsioEngine()
    eng.start()
    res = {}
    t0 = time.time()

    def track_a():
        res["open"] = eng.open(0)
        res["start"] = eng.start_stream(capture=False)

    def track_b():
        res["vst"] = eng.vst_load(path)

    ta = threading.Thread(target=track_a)
    tb = threading.Thread(target=track_b)
    ta.start()
    tb.start()
    ta.join(timeout=90)
    tb.join(timeout=90)
    dt = time.time() - t0

    print("耗时 %.2fs" % dt)
    o = res.get("open") or {}
    print("open  : ok=%s %s" % (o.get("ok"), o.get("error", "")))
    s = res.get("start") or {}
    print("start : ok=%s %s" % (s.get("ok"), s.get("error", "")))
    v = res.get("vst") or {}
    print("vst   : ok=%s %s name=%s"
          % (v.get("ok"), v.get("error", ""), (v.get("vst") or {}).get("name")))
    print("状态  : %s | VST=%s running=%s"
          % (eng.state, bool(eng.vst), eng.vst.running if eng.vst else None))
    ok = bool(o.get("ok")) and bool(s.get("ok")) and bool(v.get("ok"))
    # 轮次间按真实流程收尾：停止采集 + 卸载插件（effClose）+ 关闭驱动。
    # 下一轮会重新实例化同一插件——已验证安全，且每个实例都卸载过，退出才干净。
    # 必须 close()：否则每轮泄漏一个打开的 ASIO 驱动，进程退出会卡很久。
    eng.stop_stream()
    eng.vst_unload()
    eng.close()
    return ok


def main():
    sys.stdout = Tee(LOG)
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 3

    devs = enumerate_drivers()
    vsts = enumerate_vst_plugins()
    print("ASIO 设备:", [d["name"] for d in devs])
    print("VST 插件:", [v["name"] for v in vsts])
    if not devs or not vsts:
        print("缺少设备或插件，无法测试")
        return 1
    path = vsts[0]["path"]
    print("使用插件:", path)

    results = [run_round(i, path) for i in range(1, rounds + 1)]

    print("\n===== 对照组：串行（先 ASIO 后 VST）=====")
    eng = AsioEngine()
    eng.start()
    o = eng.open(0)
    s = eng.start_stream(capture=False)
    v = eng.vst_load(path)
    print("open  : ok=%s %s" % (o.get("ok"), o.get("error", "")))
    print("start : ok=%s %s" % (s.get("ok"), s.get("error", "")))
    print("vst   : ok=%s %s name=%s" % (v.get("ok"), v.get("error", ""),
                                        (v.get("vst") or {}).get("name")))
    print("VST running:", eng.vst.running if eng.vst else None)
    eng.close()

    print("\n并发轮次结果: %s" % ["OK" if r else "FAIL" for r in results])
    print("DONE")
    return 0 if all(results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
