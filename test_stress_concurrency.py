# -*- coding: utf-8 -*-
"""
test_stress_concurrency.py -- 证明 ASIO + VST 的并发是否安全

用法：
  python -u test_stress_concurrency.py          # 正常（带 _vst_lock）
  python -u test_stress_concurrency.py unlocked # 对照：把锁换成空实现，暴露竞态

三个阶段：
  A 初始化并发：8 线程同时乱序发起 open/start/stop/close —— 验证命令队列串行化
  B 运行期并发：音频回调跑 Kontakt 时，6 线程狂发 note_on/note_off
  C 销毁竞态：音频回调 + 音符狂发的同时，反复 vst_unload -> vst_load
     （这里就是 use-after-free 的现场：effClose 与 process() 撞车）

判定：任何异常计数 > 0 或进程异常退出（外部 watcher 记录退出码）即 FAIL。
"""

import sys
import threading
import time

from asio_engine import AsioEngine
from vst_host import enumerate_vst_plugins


class NullLock:
    """空锁：仅用于 A/B 对照，故意暴露没有互斥时的竞态。"""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Stats:
    def __init__(self):
        self.lock = threading.Lock()
        self.ok = 0
        self.fail = 0
        self.errors = []

    def add(self, res, tag):
        with self.lock:
            if isinstance(res, dict) and res.get("ok"):
                self.ok += 1
            else:
                self.fail += 1
                if len(self.errors) < 8:
                    self.errors.append("%s -> %s" % (tag, res))

    def exc(self, e, tag):
        with self.lock:
            self.fail += 1
            if len(self.errors) < 8:
                self.errors.append("%s -> EXC %s: %s" % (tag, type(e).__name__, e))

    def report(self, name):
        print("  %-6s ok=%d fail=%d" % (name, self.ok, self.fail), flush=True)
        for e in self.errors:
            print("     !", e, flush=True)
        return self.fail == 0


def phase_a(eng):
    """4 线程并发乱序发起 ASIO 命令：验证全部排队到引擎线程、无异常、状态不损坏。

    注意：并发 open/close 互相抢设备时，业务上返回 {"ok": False, "尚未连接设备"}
    是正确行为，不算失败；只统计异常与最终状态一致性。
    """
    print("===== A 初始化并发：4 线程 x 6 轮 open/start/stop/close =====", flush=True)
    st = Stats()

    def worker(i):
        for _ in range(6):
            for tag, fn in (("open", lambda: eng.open(0)),
                            ("start", eng.start_stream),
                            ("stop", eng.stop_stream),
                            ("close", eng.close)):
                try:
                    r = fn()
                    if not isinstance(r, dict):
                        st.exc(TypeError("返回值不是 dict: %r" % (r,)), tag)
                except Exception as e:  # noqa: BLE001
                    st.exc(e, tag)

    ths = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    t0 = time.time()
    [t.start() for t in ths]
    [t.join(timeout=180) for t in ths]
    print("  耗时 %.1fs" % (time.time() - t0), flush=True)

    # 并发洪流结束后，单线程走一遍完整流程，确认状态没被搞坏
    try:
        seq = [eng.open(0), eng.start_stream(capture=False),
               eng.stop_stream(), eng.close()]
        ok_seq = all(x.get("ok") for x in seq)
        if not ok_seq:
            st.errors.append("收尾串行流程失败: %s" % seq)
        print("  收尾串行流程: %s" % ("OK" if ok_seq else "FAIL"), flush=True)
    except Exception as e:  # noqa: BLE001
        st.exc(e, "serial-after-storm")
        ok_seq = False
    return st.report("A") and ok_seq


def phase_b(eng, stats):
    """音频运行中，6 线程狂发音符（走直接入队路径，压音频回调）。"""
    print("===== B 运行期并发：6 线程 x 400 次 note_on/note_off =====", flush=True)

    def hammer(k):
        for i in range(400):
            note = 36 + ((i + k) % 48)
            try:
                stats.add(eng.note_on(note, 100), "note_on")
                stats.add(eng.note_off(note), "note_off")
            except Exception as e:  # noqa: BLE001
                stats.exc(e, "note")

    ths = [threading.Thread(target=hammer, args=(k,)) for k in range(6)]
    t0 = time.time()
    [t.start() for t in ths]
    [t.join(timeout=120) for t in ths]
    print("  耗时 %.1fs" % (time.time() - t0), flush=True)
    return True


def phase_c(eng, path, stats, cycles=5):
    """销毁竞态：音频回调正在 process() 时反复 effClose + 重建。"""
    print("===== C 销毁竞态：%d 轮 unload->load，同时 4 线程持续发音符 =====" % cycles,
          flush=True)
    stop = threading.Event()

    def hammer():
        i = 0
        while not stop.is_set():
            note = 48 + (i % 24)
            try:
                eng.note_on(note, 100)
                eng.note_off(note)
            except Exception as e:  # noqa: BLE001
                stats.exc(e, "note-during-unload")
            i += 1
            time.sleep(0.001)

    ths = [threading.Thread(target=hammer) for _ in range(4)]
    [t.start() for t in ths]
    t0 = time.time()
    try:
        for i in range(cycles):
            stats.add(eng.vst_unload(), "unload#%d" % (i + 1))
            stats.add(eng.vst_load(path), "load#%d" % (i + 1))
            print("  第 %d 轮完成 +%.1fs" % (i + 1, time.time() - t0), flush=True)
    finally:
        stop.set()
        [t.join(timeout=10) for t in ths]
    return True


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "locked"
    path = enumerate_vst_plugins()[0]["path"]
    print("模式: %s | 插件: %s" % (mode, path.split("\\")[-1]), flush=True)

    eng = AsioEngine()
    eng.start()
    if mode == "unlocked":
        eng._vst_lock = NullLock()   # 故意去掉互斥，做 A/B 对照
        print("已禁用 _vst_lock（对照组）", flush=True)

    st = Stats()
    ok_a = phase_a(eng)

    stats_b = Stats()
    o = eng.open(0)
    s = eng.start_stream(capture=False)
    r = eng.vst_load(path)
    print("  运行中: open=%s start=%s vst=%s"
          % (o.get("ok"), s.get("ok"), r.get("ok")), flush=True)
    ok_b = bool(o.get("ok") and s.get("ok") and r.get("ok")) and phase_b(eng, stats_b)

    stats_c = Stats()
    ok_c = phase_c(eng, path, stats_c)

    eng.stop_stream()
    if eng.vst is not None:
        eng.vst_unload()
    eng.close()

    print("\n--- 汇总 ---", flush=True)
    print("A 命令并发 : %s (ok=%d fail=%d)" % ("PASS" if ok_a else "FAIL", st.ok, st.fail))
    print("B 音符并发 : %s (ok=%d fail=%d)"
          % ("PASS" if ok_b and stats_b.fail == 0 else "FAIL",
             stats_b.ok, stats_b.fail))
    print("C 销毁竞态 : %s (ok=%d fail=%d)"
          % ("PASS" if stats_c.fail == 0 else "FAIL", stats_c.ok, stats_c.fail))
    print("VST 最终状态: %s" % (eng.vst is not None), flush=True)
    print("STRESS DONE", flush=True)
    allok = ok_a and ok_b and stats_b.fail == 0 and stats_c.fail == 0
    return 0 if allok else 2


if __name__ == "__main__":
    raise SystemExit(main())
