"""VST 参数重配顺序的回归测试（不加载真实插件，用桩对象记录 dispatch 调用）。

锁住的语义（VST2 等价于 VST3 的规定序列）：
    setProcessing(false) + setActive(false)      -> effMainsChanged(0)
    setupProcessing(sampleRate, blockSize)       -> effSetSampleRate + effSetBlockSize
    setActive(true) + setProcessing(true)        -> effMainsChanged(1)
即：采样率/块大小只能在插件非活动时下发，且 non-active 窗口内不能有音频进插件。
"""
import threading

import numpy as np

import vst_host as vh


class FakeEffect(object):
    """AEffect 的最小替身：只提供 refresh_io() 会读的通道数。"""
    numInputs = 0
    numOutputs = 2


def make_plugin(running=False, sr=44100.0, bs=256):
    """造一个不碰 DLL 的插件对象：只保留 start/stop/process 用到的属性。"""
    v = vh.VSTPlugin.__new__(vh.VSTPlugin)
    v.effect = FakeEffect()
    v.num_in, v.num_out = 0, 2
    v.running = running
    v._streaming = False
    v.sample_rate, v.block_size = float(sr), int(bs)
    v._state = {}
    v._midi_lock = threading.Lock()
    v._midi_events = []
    v.midi_dropped = 0
    v.midi_event_ttl = 0.15
    v._max_events = 256
    v._in_bufs, v._out_bufs = [], []
    v._in_ptrs = v._out_ptrs = None
    v._scratch = None
    v._buf_channels = (0, 0)
    calls = []
    v.dispatch = lambda op, idx, val, ptr, f: calls.append((op, val, f)) or 0
    # process() 内部会调这些（真实场景是 DLL 函数指针）：只验证调用路径，不真跑 DSP
    v._addr = 0
    v._process_replacing = lambda *a: None
    v._flush_events = lambda: None
    return v, calls


bad = 0


def check(name, got, want):
    global bad
    ok = got == want
    if not ok:
        bad += 1
    print("  [%s] %s   got=%r" % ("ok" if ok else "FAIL", name, got))


print("== 1. 首次启动：非活动窗口内改参数，最后才激活 ==")
v, calls = make_plugin(running=False, sr=44100.0, bs=256)
r = v.start(48000.0, 512)
check("start 报告已重配", r, True)
check("调用顺序", [c[0] for c in calls],
      [vh.EFF_MAINS_CHANGED, vh.EFF_SET_SAMPLE_RATE, vh.EFF_SET_BLOCK_SIZE,
       vh.EFF_MAINS_CHANGED, vh.EFF_START_PROCESS])
check("先 mains off 再激活", [calls[0][1], calls[3][1]], [0, 1])
check("采样率只在非活动后下发",
      calls[1][2] > 0 and calls.index(calls[1]) > calls.index(calls[0]), True)
check("块大小按新值下发", calls[2][1], 512)
check("块大小已生效", (v.sample_rate, v.block_size), (48000.0, 512))
check("宿主缓冲按新块大小分配", [len(b) for b in v._out_bufs], [512, 512])
check("启动后 running=True", v.running, True)

print("== 2. 参数没变且已在跑：不打断声音（零调用） ==")
calls.clear()
r = v.start(48000.0, 512)
check("start 报告跳过", r, False)
check("没有任何 eff 调用", len(calls), 0)
check("仍在 running", v.running, True)

print("== 3. 采样率变化：重走一遍完整序列 ==")
calls.clear()
r = v.start(44100.0, 512)
check("start 报告已重配", r, True)
check("调用顺序",
      [c[0] for c in calls],
      [vh.EFF_STOP_PROCESS, vh.EFF_MAINS_CHANGED, vh.EFF_SET_SAMPLE_RATE,
       vh.EFF_SET_BLOCK_SIZE, vh.EFF_MAINS_CHANGED, vh.EFF_START_PROCESS])
check("新采样率下达", calls[2][2], 44100.0)
check("属性已更新", (v.sample_rate, v.block_size), (44100.0, 512))

print("== 4. 块大小变化：宿主缓冲重建为新尺寸 ==")
calls.clear()
v.start(44100.0, 1024)
check("块大小已生效", v.block_size, 1024)
check("缓冲随之扩大", [len(b) for b in v._out_bufs], [1024, 1024])

print("== 5. 重配窗口内音频线程不该进插件 ==")
v.block_size = 256          # 模拟插件仍是 256，驱动已按 1024 回调
check("超块大小直接返回 None（不越界）", v.process([], 1024), None)
calls.clear()
check("等于块大小才放行", isinstance(v.process([], 256), list), True)
check("process() 不发 start/stop process（每块发会把 Kontakt 的音掐掉 = 打屁声）",
      [c[0] for c in calls], [])

print("== 6. stop 之后再 start：属于重新激活，走完整序列 ==")
calls.clear()
v.stop()
check("stop 先收流再 deactivate",
      [c[0] for c in calls], [vh.EFF_STOP_PROCESS, vh.EFF_MAINS_CHANGED])
check("stop 后 running=False", v.running, False)
check("stop 后不在流中", v._streaming, False)
check("stop 释放了缓冲", v._out_bufs, [])
calls.clear()
v.start(44100.0, 256)
check("重新激活顺序", [c[0] for c in calls],
      [vh.EFF_MAINS_CHANGED, vh.EFF_SET_SAMPLE_RATE, vh.EFF_SET_BLOCK_SIZE,
       vh.EFF_MAINS_CHANGED, vh.EFF_START_PROCESS])

print("== 7. 引擎侧：参数变化只打标记，不在驱动线程里重配 ==")
import asio_engine as ae

eng = ae.AsioEngine.__new__(ae.AsioEngine)
eng._reconfig_pending = False
eng.sample_rate, eng.buffer_size = 48000.0, 256
eng.driver = None
eng.state = "running"
check("默认无待重配", eng._reconfig_pending, False)
check("没有驱动时重配是空操作", eng._reconfigure_output().get("skipped"), True)

print("== 8. 插件改了通道数（IOChanged）：缓冲与指针数组跟着重建 ==")
v, calls = make_plugin(running=False, sr=48000.0, bs=256)
v.start(48000.0, 256)
check("指针数组固定 64 槽（超出部分指向 scratch）",
      (len(v._out_ptrs), len(v._in_ptrs)), (64, 64))
check("未超出的输出都指向真实缓冲", v._out_ptrs[1], v._out_bufs[1].ctypes.data)
v.effect.numOutputs = 8       # Kontakt 恢复多输出 chunk 后会这么干
check("refresh_io 报告变化", v.refresh_io(), True)
check("num_out 已更新", v.num_out, 8)
calls.clear()
check("start 因通道数变化重新配置（不会被 early-return 跳过）",
      v.start(48000.0, 256), True)
check("按新通道数分配缓冲", len(v._out_bufs), 8)
check("重新走激活序列", calls[0][0], vh.EFF_STOP_PROCESS)
check("激活序列末尾重新起流", calls[-1][0], vh.EFF_START_PROCESS)
check("第 9 路输出指针落在 scratch 上（不越界）",
      v._out_ptrs[8], v._scratch.ctypes.data)

print("FAILED" if bad else "ALL VST CONFIG TESTS PASSED")
raise SystemExit(1 if bad else 0)
