# -*- coding: utf-8 -*-
"""
test_fake_vtable.py -- 无硬件自测：伪造 IASIO COM 对象（虚表全用 Python 回调实现），
验证 asio_engine 的虚表分发、createBuffers/bufferSwitch 链路、电平统计与广播。

运行：python test_fake_vtable.py
"""
import ctypes
import math
import queue
import threading
import time
from ctypes import wintypes

import numpy as np

import asio_engine as ae
from asio_engine import (ASIOBufferInfo, ASIOChannelInfo, ASIOCallbacks, ASIOSamples,
                         ASIOTimeStamp, ASIOSTInt16LSB, ASE_OK, AsioEngine, IASIO)

BUF = 256
SR = 48000.0
IN_CH, OUT_CH = 2, 2
AMP = 8000  # int16 幅度，RMS 理论值 = AMP/32768 * (1/sqrt(2))

in_bufs = [(AMP * np.sin(2 * np.pi * f * np.arange(BUF) / SR)).astype(np.int16)
           for f in (440.0, 1000.0)]
out_bufs = [np.zeros(BUF, dtype=np.int16) for _ in range(OUT_CH)]

OBJ_ADDR = None
cbs_holder = {}
KEEPALIVE = []  # 保持 vtbl / 回调函数对象 / 假对象存活，否则地址指向已释放内存


def v(index, restype, argtypes, impl):
    """按与 IASIO._call 一致的原型造一个虚表项。"""
    proto = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    fn = proto(impl)
    KEEPALIVE.append(fn)  # cast 只保存地址，必须单独保持函数对象引用
    return ctypes.cast(fn, ctypes.c_void_p)


def f_release(this):
    print("  [fake] release")
    return 0


def f_init(this, sys_ref):
    assert this == OBJ_ADDR, "this 指针不正确: %s != %s" % (this, OBJ_ADDR)
    print("  [fake] init(sysRef=%s)" % sys_ref)
    return 1


def f_name(this, buf):
    # 注意：回调里输出型字符串参数必须声明为 c_void_p（c_char_p 会被转成只读 bytes）
    s = b"FakeASIO"
    ctypes.memmove(buf, s, len(s) + 1)


def f_version(this):
    return 1234


def f_channels(this, p_in, p_out):
    p_in.contents.value = IN_CH
    p_out.contents.value = OUT_CH
    return ASE_OK


def f_bufsize(this, pmin, pmax, ppref, pgran):
    pmin.contents.value = 64
    pmax.contents.value = 1024
    ppref.contents.value = BUF
    pgran.contents.value = -1
    return ASE_OK


def f_sr(this, p):
    p.contents.value = SR
    return ASE_OK


def f_chaninfo(this, p):
    p.contents.isActive = 1
    p.contents.channelGroup = 0
    p.contents.type = ASIOSTInt16LSB
    # 注意：c_char*N 字段读出来是不可变 bytes 副本，必须整体赋值才能写穿
    p.contents.name = (("Fake In %d" if p.contents.isInput else "Fake Out %d")
                       % p.contents.channel).encode()
    return ASE_OK


def f_pos(this, psp, pts):
    psp.contents.hi = 0
    psp.contents.lo = 4242
    return ASE_OK


def f_latencies(this, p_in, p_out):
    p_in.contents.value = 256
    p_out.contents.value = 512
    return ASE_OK


def f_create(this, infos, n, size, callbacks):
    print("  [fake] createBuffers(n=%d, size=%d, hasSwitchCb=%s)"
          % (n, size, bool(callbacks.contents.bufferSwitch)))
    for i in range(n):
        src = in_bufs[i] if i < IN_CH else out_bufs[i - IN_CH]
        addr = src.ctypes.data  # numpy 数组地址（addressof 不接受 numpy）
        infos[i].buffers[0] = addr
        infos[i].buffers[1] = addr
    cbs_holder["cbs"] = callbacks.contents
    return ASE_OK


def f_start(this):
    print("  [fake] start")

    def driver_thread():
        time.sleep(0.05)
        sw = ctypes.CFUNCTYPE(None, wintypes.LONG, wintypes.LONG)(cbs_holder["cbs"].bufferSwitch)
        for k in range(4):
            sw(k % 2, 0)
            time.sleep(0.02)

    threading.Thread(target=driver_thread, daemon=True).start()
    return ASE_OK


def f_stop(this):
    print("  [fake] stop")
    return ASE_OK


def f_dispose(this):
    return ASE_OK


def f_panel(this):
    print("  [fake] controlPanel")
    return ASE_OK


def f_outready(this):
    return ASE_OK


def build_fake():
    global OBJ_ADDR
    entries = [None] * 24
    entries[2] = v(2, wintypes.ULONG, [], f_release)
    entries[3] = v(3, wintypes.LONG, [wintypes.LPVOID], f_init)
    entries[4] = v(4, None, [ctypes.c_void_p], f_name)
    entries[5] = v(5, wintypes.LONG, [], f_version)
    entries[7] = v(7, wintypes.LONG, [], f_start)
    entries[8] = v(8, wintypes.LONG, [], f_stop)
    entries[9] = v(9, wintypes.LONG, [ctypes.POINTER(wintypes.LONG)] * 2, f_channels)
    entries[10] = v(10, wintypes.LONG, [ctypes.POINTER(wintypes.LONG)] * 2, f_latencies)
    entries[11] = v(11, wintypes.LONG, [ctypes.POINTER(wintypes.LONG)] * 4, f_bufsize)
    entries[13] = v(13, wintypes.LONG, [ctypes.POINTER(ctypes.c_double)], f_sr)
    entries[17] = v(17, wintypes.LONG, [ctypes.POINTER(ASIOSamples), ctypes.POINTER(ASIOTimeStamp)], f_pos)
    entries[18] = v(18, wintypes.LONG, [ctypes.POINTER(ASIOChannelInfo)], f_chaninfo)
    entries[19] = v(19, wintypes.LONG, [ctypes.POINTER(ASIOBufferInfo), wintypes.LONG,
                                        wintypes.LONG, ctypes.POINTER(ASIOCallbacks)], f_create)
    entries[20] = v(20, wintypes.LONG, [], f_dispose)
    entries[21] = v(21, wintypes.LONG, [], f_panel)
    entries[23] = v(23, wintypes.LONG, [], f_outready)

    vtbl = (ctypes.c_void_p * 24)(*[e.value if e is not None else None for e in entries])

    class FakeCom(ctypes.Structure):
        _fields_ = [("pvtbl", ctypes.c_void_p)]

    obj = FakeCom()
    OBJ_ADDR = ctypes.addressof(obj)
    obj.pvtbl = ctypes.addressof(vtbl)
    KEEPALIVE.extend([vtbl, obj])  # 防止被 GC
    return OBJ_ADDR


def main():
    obj_addr = build_fake()

    print("== 1. IASIO 虚表分发 ==")
    drv = IASIO(obj_addr)
    print("  name:", drv.get_driver_name())
    print("  version:", drv.get_driver_version())
    print("  channels:", drv.get_channels())
    print("  bufferSize:", drv.get_buffer_size())
    print("  sampleRate:", drv.get_sample_rate())
    print("  samplePosition:", drv.get_sample_position())
    ci = drv.get_channel_info(0, True)
    print("  channelInfo[0]:", ci.name, "type", ci.type)
    print("  init:", drv.init(0))
    print("  controlPanel:", drv.control_panel())
    print("  outputReady:", drv.output_ready())

    print("== 2. 引擎 open/start/SSE 广播 ==")
    # 用假对象替换枚举与 CoCreateInstance
    ae.enumerate_drivers = lambda: [{"name": "FakeASIO",
                                     "clsid": "{00000000-0000-0000-0000-000000000000}",
                                     "key": "fake"}]

    def fake_cocreate(pclsid, punk, ctx, piid, ppv):
        # ppv 是引擎传进来的 byref(CArgObject)，没有 .contents，用 memmove 写地址
        n = ctypes.sizeof(ctypes.c_void_p)
        ctypes.memmove(ppv, obj_addr.to_bytes(n, "little"), n)
        return 0

    ae._ole32.CoCreateInstance = fake_cocreate

    eng = AsioEngine()
    eng.start()
    r = eng.open(0)
    print("  open:", r)
    assert r["ok"], r
    assert r["driver"]["name"] == "FakeASIO"
    assert r["input_names"] == ["Fake In 0", "Fake In 1"]
    assert r["driver"]["sample_rate"] == SR
    assert r["driver"]["buffer_size"] == BUF

    q = eng.subscribe()
    r = eng.start_stream()
    print("  start:", r)
    assert r["ok"], r

    frames = []
    deadline = time.time() + 3
    while time.time() < deadline and len(frames) < 4:
        try:
            frames.append(q.get(timeout=1.0))
        except queue.Empty:
            break
    assert len(frames) == 4, "期望 4 帧，实际 %d" % len(frames)
    f = frames[-1]
    print("  帧数:", len(frames), "pos:", f["pos"])
    print("  rms:", [round(x, 4) for x in f["rms"]])
    print("  peak:", [round(x, 4) for x in f["peak"]])
    expect = (AMP / 32768.0) / math.sqrt(2)
    for ch in range(IN_CH):
        assert abs(f["rms"][ch] - expect) < 0.01, (ch, f["rms"][ch], expect)
        assert abs(f["peak"][ch] - AMP / 32768.0) < 0.01
    assert f["pos"] == 4242

    print("== 3. 测试音写入输出缓冲 ==")
    eng.set_test_tone(True)
    sw = ctypes.CFUNCTYPE(None, wintypes.LONG, wintypes.LONG)(cbs_holder["cbs"].bufferSwitch)
    sw(0, 0)
    out = np.ctypeslib.as_array(out_bufs[0])
    peak = float(np.max(np.abs(out.astype(np.float32))) / 32768.0)
    print("  输出峰值:", round(peak, 4), "(期望 ~0.2)")
    assert abs(peak - 0.2) < 0.02, peak
    eng.set_test_tone(False)

    print("== 4. stop / close ==")
    print("  stop:", eng.stop_stream())
    print("  close:", eng.close())
    eng.unsubscribe(q)

    print("\nALL FAKE-VTABLE TESTS PASSED")


if __name__ == "__main__":
    main()
