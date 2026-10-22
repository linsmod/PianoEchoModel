# -*- coding: utf-8 -*-
"""
test_resource_lifecycle.py -- ASIO / VST / MIDI 各自 open/close 对（不碰硬件）

只用桩对象直接调用引擎的资源释放逻辑（不启动引擎线程、不打开真实设备）：
  1) 切换/重开 ASIO 设备：_release_driver(keep_vst=True, keep_midi=True)
     -> 驱动被关，VST 实例保留（只 mains off），MIDI 句柄保留；
  2) 会话结束 / 进程退出前：_do_close()
     -> VST 必须 effClose（unload），MIDI 必须关闭。

用法：python test_resource_lifecycle.py
"""

import threading

from asio_engine import AsioEngine, PORT_WEB

bad = 0


def check(desc, got, want):
    global bad
    ok = got == want
    if not ok:
        bad += 1
    print("  [%s] %s  got=%r want=%r" % ("ok" if ok else "FAIL", desc, got, want))


class FakeDriver(object):
    def __init__(self, ops):
        self.ops = ops

    def stop(self):
        self.ops.append("driver.stop")

    def dispose_buffers(self):
        self.ops.append("driver.dispose")

    def release(self):
        self.ops.append("driver.release")


class FakeVST(object):
    """只记录生命周期调用，等价于 vst_host.VSTPlugin 的 stop/unload 契约。"""

    def __init__(self, ops):
        self.ops = ops
        self.running = True
        self.effect = object()      # 非 None 表示“实例还在”

    def all_notes_off(self, ch=0):
        self.ops.append("vst.all_notes_off")

    def stop(self):
        self.ops.append("vst.stop")
        self.running = False

    def unload(self):
        self.ops.append("vst.unload")
        self.running = False
        self.effect = None


def make_engine(ops, state="running"):
    """绕过 __init__：只要资源相关字段和没有副作用的方法。"""
    eng = object.__new__(AsioEngine)
    eng.driver = FakeDriver(ops)
    eng.state = state
    eng.buf_list = [1, 2, 3]
    eng.driver_info = {"name": "ASIO4ALL v2", "clsid": "{x}"}
    eng.input_names = ["in"]
    eng.output_names = ["out"]
    eng.vst = FakeVST(ops)
    eng.vst_info = {"name": "Kontakt 8", "path": "K:\\Kontakt.dll"}
    eng._active_notes = {(PORT_WEB, 0, 60)}
    eng.midis = {0: object()}     # MIDI 输入槽位（0/1）：_do_midiclose 会遍历关闭
    eng.midi_info = {0: {"index": 0, "name": "USB Oxygen 61"}}
    eng._vst_lock = threading.RLock()
    eng._midi_lock = threading.RLock()
    eng.capture_inputs = False
    eng._test_tone = False
    eng.last_error = ""
    eng._subs = []
    eng._subs_lock = threading.Lock()
    eng._idle_timer = None
    eng.recorder = None             # status()/recorder_state() 会读
    eng.sample_rate = 48000.0
    eng.buffer_size = 512
    eng._nonfinite = 0
    eng._prime_blocks = 0
    eng._panel_thread = None
    eng._panel_tid = None
    eng._editor_hwnd = None
    eng._editor_last_idle = 0.0
    return eng


print("== 1. 切换 ASIO 设备：只拆驱动，音源与 MIDI 保留 ==")
ops = []
eng = make_engine(ops)
r = eng._release_driver(keep_vst=True, keep_midi=True)
check("返回 ok", r.get("ok"), True)
check("驱动已停/释放", [o for o in ops if o.startswith("driver.")],
      ["driver.stop", "driver.dispose", "driver.release"])
check("VST mains off", "vst.stop" in ops, True)
check("VST 实例未被 effClose", "vst.unload" in ops, False)
check("VST 对象仍在", eng.vst is not None and eng.vst.effect is not None, True)
check("vst_info 未被清空", eng.vst_info.get("name"), "Kontakt 8")
check("MIDI 句柄保留", eng.midis.get(0) is not None, True)
check("MIDI 信息保留", eng.midi_info.get(0, {}).get("index"), 0)
check("状态回到 closed", eng.state, "closed")
check("驱动字段清空", (eng.driver, eng.driver_info, eng.buf_list), (None, {}, []))

print("== 2. 会话结束 / 进程退出前：全量释放（每个实例恰好一次 effClose）==")
ops = []
eng = make_engine(ops)
r = eng._do_close({})
check("返回 ok", r.get("ok"), True)
check("VST 走 unload（effClose）", "vst.unload" in ops, True)
check("VST 实例已销毁", eng.vst is None, True)
check("vst_info 已清空", eng.vst_info, {})
check("MIDI 已关闭", (eng.midis, eng.midi_info), ({}, {}))
check("驱动已释放", eng.driver is None and eng.state == "closed", True)

print("== 3. 已经 closed 时再释放：幂等、不抛异常 ==")
ops = []
eng = make_engine(ops, state="closed")
eng.driver = None
eng.vst = None
r = eng._do_close({})
check("返回 ok", r.get("ok"), True)
check("无副作用调用", [o for o in ops if o.startswith("vst.")], [])

print("== 4. 状态推送：状态帧走 SSE，不再靠前端轮询 ==")
import asio_engine as ae

check("open 属于状态变更命令", "open" in ae._STATUS_CMDS, True)
check("midiclose 属于状态变更命令", "midiclose" in ae._STATUS_CMDS, True)
check("vstparam 不推（高频）", "vstparam" in ae._STATUS_CMDS, False)

eng = make_engine([], state="running")
frame = eng.status()
check("状态帧类型", frame.get("kind"), "state")
check("带连接状态", frame.get("state"), "running")
check("带驱动名", frame.get("driver", {}).get("name"), "ASIO4ALL v2")
check("音源名轻量带上", frame.get("vst", {}).get("name"), "Kontakt 8")
check("不搬 params/programs 大字段", ("params" in frame["vst"], "programs" in frame["vst"]),
      (False, False))
check("带 MIDI 归属", frame.get("midi", {}).get("index"), 0)
check("带活动音", frame.get("active_notes"), [60])

q = eng.subscribe()
eng.push_status()
pushed = q.get_nowait()
check("push_status 推给订阅者", pushed.get("kind"), "state")
check("推送内容就是 status()", pushed.get("state"), "running")

print("== 5. 控制面板线程的窗口探测（面板只能开一次的根因）==")
from asio_engine import thread_window_count

check("线程 id 为 0 时返回 0", thread_window_count(0), 0)
check("不存在的线程 id 返回 0", thread_window_count(99999999), 0)
check("探测不会抛异常", isinstance(thread_window_count(threading.get_native_id()), int), True)

print("== 6. UI 线程：命令投递、异常传递、停止 ==")
from asio_engine import UIThread   # noqa: E402

ui = UIThread(name="test-ui")
ui.start()
check("UI 线程已启动", ui.alive, True)
check("call 返回结果", ui.call(lambda: 1 + 1), 2)


def _boom():
    raise ValueError("x")


try:
    ui.call(_boom)
    check("异常能传回调用方", False, True)
except ValueError:
    check("异常能传回调用方", True, True)
ui.stop()
check("UI 线程已停止", ui.alive, False)

print("ALL RESOURCE LIFECYCLE TESTS PASSED" if not bad else "FAILED")
raise SystemExit(1 if bad else 0)
