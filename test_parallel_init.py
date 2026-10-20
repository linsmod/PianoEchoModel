# -*- coding: utf-8 -*-
"""
test_parallel_init.py -- 测“ASIO 打开”与“Kontakt 初始化”并行 vs 串行的完整周期开销

完全绕开 AsioEngine 的命令队列（直接调 _do_open / VSTPlugin.load），
并行模式用 threading.Barrier 让两侧同一瞬间起跑。

用法：
  python -u test_parallel_init.py parallel [轮数]
  python -u test_parallel_init.py serial   [轮数]

计时口径（每轮都记录，避免只看 init）：
  init_asio / init_vst  各自的初始化耗时
  td_asio  / td_vst     各自的销毁耗时（stop+close / effClose）
  wall_init             从起跑到两侧 init 都完成
  wall_total            完整周期：起跑 -> 两侧 init -> 两侧 teardown 都结束

重要约束（实测）：
  * 调用线程必须 CoInitialize，否则 CoCreateInstance 返回 0x800401F0
  * Kontakt 实例必须由创建它的线程卸载，跨线程 unload 会让进程静默退出（exit=0）
"""

import sys
import threading
import time

from asio_engine import AsioEngine, _ole32
from vst_host import VSTPlugin, enumerate_vst_plugins


class Side(threading.Thread):
    """一侧任务：自己 CoInitialize、自己 init、等放行后自己 teardown，并记录各阶段耗时。"""

    def __init__(self, name, init_fn, teardown_fn, bar):
        super().__init__(name=name)
        self.init_fn = init_fn
        self.teardown_fn = teardown_fn
        self.bar = bar
        self.done = threading.Event()
        self.release = threading.Event()
        self.join_evt = threading.Event()
        self.result = None
        self.error = None
        self.init_secs = 0.0
        self.td_secs = 0.0

    def run(self):
        try:
            _ole32.CoInitialize(None)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.bar.wait(timeout=60)
            t0 = time.time()
            try:
                self.result = self.init_fn()
            finally:
                self.init_secs = time.time() - t0
            self.done.set()
            self.release.wait(timeout=300)
            t1 = time.time()
            try:
                self.teardown_fn(self.result)
            except Exception as e:  # noqa: BLE001
                self.error = "teardown %s: %s" % (type(e).__name__, e)
            finally:
                self.td_secs = time.time() - t1
        except Exception as e:  # noqa: BLE001
            self.error = "%s: %s" % (type(e).__name__, e)
            self.done.set()
        finally:
            try:
                _ole32.CoUninitialize()
            except Exception:  # noqa: BLE001
                pass


def run_round(eng, path, mode):
    def asio_init():
        r = eng._do_open({"index": 0})
        s = eng._do_start({"capture": False})
        return {"open": r, "start": s}

    def asio_teardown(res):
        try:
            if (res or {}).get("start", {}).get("ok"):
                eng._do_stop({})
        finally:
            eng._do_close({})

    def vst_init():
        return VSTPlugin(path).load()

    def vst_teardown(v):
        if v is not None:
            v.unload()

    errs = []
    t0 = time.time()
    if mode == "parallel":
        bar = threading.Barrier(2)
        sa = Side("asio", asio_init, asio_teardown, bar)
        sb = Side("vst", vst_init, vst_teardown, bar)
        sa.start()
        sb.start()
        sa.done.wait(timeout=180)
        sb.done.wait(timeout=180)
        wall_init = time.time() - t0
        sa.release.set()
        sb.release.set()
        sa.join(timeout=180)
        sb.join(timeout=180)
        wall_total = time.time() - t0          # 含 teardown 的完整周期
        for s in (sa, sb):
            if s.error:
                errs.append("%s %s" % (s.name, s.error))
        return {
            "asio": sa.result, "vst": sb.result,
            "init": (sa.init_secs, sb.init_secs),
            "td": (sa.td_secs, sb.td_secs),
            "wall_init": wall_init, "wall_total": wall_total,
            "errs": errs,
        }

    # 串行：同一线程依次做完 init A -> init B -> teardown A -> teardown B
    a0 = time.time()
    ar = asio_init()
    a_init = time.time() - a0
    v0 = time.time()
    vr = vst_init()
    v_init = time.time() - v0
    wall_init = time.time() - t0
    a0 = time.time()
    asio_teardown(ar)
    a_td = time.time() - a0
    v0 = time.time()
    vst_teardown(vr)
    v_td = time.time() - v0
    wall_total = time.time() - t0
    return {
        "asio": ar, "vst": vr,
        "init": (a_init, v_init),
        "td": (a_td, v_td),
        "wall_init": wall_init, "wall_total": wall_total,
        "errs": errs,
    }


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "parallel"
    rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    path = enumerate_vst_plugins()[0]["path"]
    print("模式=%s 轮数=%d 插件=%s" % (mode, rounds, path.split("\\")[-1]), flush=True)

    if mode != "parallel":
        # 串行模式在主线程调 _do_open，主线程也必须 CoInitialize
        _ole32.CoInitialize(None)
        print("主线程 CoInitialize 完成", flush=True)

    eng = AsioEngine()
    okn = 0
    totals = []
    for i in range(1, rounds + 1):
        r = run_round(eng, path, mode)
        o = (r["asio"] or {}).get("open", {}).get("ok")
        s = (r["asio"] or {}).get("start", {}).get("ok")
        v = r["vst"] is not None
        good = bool(o and s and v) and not r["errs"]
        okn += 1 if good else 0
        totals.append(r["wall_total"])
        print("轮 %d: open=%s start=%s vst=%s | init ASIO %.1f VST %.1f (%.1fs)"
              " | td ASIO %.1f VST %.1f | 完整周期 %.2fs %s"
              % (i, o, s, v, r["init"][0], r["init"][1], r["wall_init"],
                 r["td"][0], r["td"][1], r["wall_total"], "OK" if good else "FAIL"),
              flush=True)
        if not o:
            print("   ! open:", (r["asio"] or {}).get("open", {}).get("error"), flush=True)
        for e in r["errs"]:
            print("   !", e, flush=True)

    if totals:
        print("\n完整周期: 首轮 %.2fs 稳定均值(2..n) %.2fs 最小 %.2fs 最大 %.2fs"
              % (totals[0], sum(totals[1:]) / max(1, len(totals) - 1),
                 min(totals), max(totals)), flush=True)
    print("结果: %d/%d 成功" % (okn, rounds), flush=True)
    print("PARALLEL TEST DONE", flush=True)
    if mode != "parallel":
        try:
            _ole32.CoUninitialize()
        except Exception:  # noqa: BLE001
            pass
    return 0 if okn == rounds else 2


if __name__ == "__main__":
    main()
