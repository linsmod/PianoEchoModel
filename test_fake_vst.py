# -*- coding: utf-8 -*-
"""
test_fake_vst.py -- 无硬件/无真实插件自测：在内存中伪造一个 AEffect
（虚函数全是 Python 回调），驱动 vst_host.VSTPlugin 的真实代码路径。

覆盖：结构体字段读取、宿主回调、打开序列、samplerate/blocksize 配置、
MIDI 事件编组（VstEvents/VstMidiEvent）、processReplacing 音频通路、
程序/参数查询与设置、卸载。

运行：python test_fake_vst.py
"""
import ctypes
from ctypes import wintypes

import numpy as np

import vst_host as vh
from vst_host import (AEffect, VSTPlugin, VstEvents, VstMidiEvent, kEffectMagic,
                      EFF_OPEN, EFF_CLOSE, EFF_SET_PROGRAM, EFF_GET_PROGRAM,
                      EFF_SET_SAMPLE_RATE, EFF_SET_BLOCK_SIZE, EFF_MAINS_CHANGED,
                      EFF_PROCESS_EVENTS, EFF_START_PROCESS, EFF_STOP_PROCESS,
                      EFF_GET_EFFECT_NAME, EFF_GET_VENDOR_STRING, EFF_GET_PRODUCT_STRING,
                      EFF_GET_PROGRAM_NAME_INDEXED, EFF_GET_PROGRAM_NAME,
                      EFF_GET_PARAM_NAME, EFF_GET_PARAM_LABEL, EFF_GET_PARAM_DISPLAY,
                      EFF_BEGIN_SET_PROGRAM, EFF_END_SET_PROGRAM)

# 与 vst_host 内部一致的原型
_DISPATCH = vh._DISPATCH
_PROC = vh._PROCESS_REPLACING
_SETP = vh._SET_PARAMETER
_GETP = vh._GET_PARAMETER

BUF = 128
SIGNAL = 0.25  # 假插件输出的恒定电平

calls = []          # dispatcher 收到的 (opcode, index, value, ptr, opt)
host_calls = []     # 宿主回调收到的 opcode
midi_received = []  # 解出的 MIDI 三元组
cur_program = [0]
param_values = {0: 0.5, 1: 0.75}
HOST_CB_REF = [None]  # 供假插件回调宿主用


def _w(ptr, s):
    b = s.encode()
    ctypes.memmove(ptr, b, len(b) + 1)


def fake_dispatch(this, opcode, index, value, ptr, opt):
    calls.append((opcode, index, value, ptr, opt))
    if opcode == EFF_GET_EFFECT_NAME:
        _w(ptr, "FakePiano")
    elif opcode == EFF_GET_VENDOR_STRING:
        _w(ptr, "FakeVendor")
    elif opcode == EFF_GET_PRODUCT_STRING:
        _w(ptr, "FakeProduct")
    elif opcode == EFF_GET_PROGRAM_NAME_INDEXED:
        _w(ptr, "Prog %d" % index)
        return 1
    elif opcode == EFF_GET_PROGRAM_NAME:
        _w(ptr, "Prog %d" % cur_program[0])
    elif opcode == EFF_GET_PARAM_NAME:
        _w(ptr, "Param %d" % index)
    elif opcode == EFF_GET_PARAM_LABEL:
        _w(ptr, "dB")
    elif opcode == EFF_GET_PARAM_DISPLAY:
        _w(ptr, "%.2f" % param_values.get(index, 0.0))
    elif opcode == EFF_GET_PROGRAM:
        return cur_program[0]
    elif opcode == EFF_PROCESS_EVENTS:
        # VstEvents.events 是变长数组，按地址读取：numEvents@0, events[]@16
        num = ctypes.cast(ptr, ctypes.POINTER(wintypes.LONG))[0]
        arr = ctypes.cast(ptr + 16, ctypes.POINTER(ctypes.c_void_p))
        for i in range(num):
            ev_addr = arr[i]
            # midiData 在 VstMidiEvent 偏移 24 处；c_char 数组切片会按 NUL 截断，必须按原始内存读
            raw = ctypes.string_at(ev_addr + 24, 4)
            midi_received.append((raw[0], raw[1], raw[2]))
        return 0
    elif opcode == EFF_OPEN and HOST_CB_REF[0] is not None:
        # 模拟真实插件在 open 时询问宿主版本
        host_calls.append(vh.AM_VERSION)
        HOST_CB_REF[0](None, vh.AM_VERSION, 0, 0, None, 0.0)
    elif opcode == EFF_SET_PROGRAM:
        cur_program[0] = value
    return 0


def fake_process(this, inputs, outputs, frames):
    for i in range(2):
        out = ctypes.cast(outputs[i], ctypes.POINTER(ctypes.c_float))
        for j in range(frames):
            out[j] = SIGNAL


def fake_setp(this, index, value):
    param_values[index] = value


def fake_getp(this, index):
    return param_values.get(index, 0.0)


def build_fake():
    eff = AEffect()
    eff.magic = kEffectMagic
    eff.dispatcher = ctypes.cast(_DISPATCH(fake_dispatch), ctypes.c_void_p).value
    eff.process = ctypes.cast(_PROC(fake_process), ctypes.c_void_p).value
    eff.processReplacing = eff.process
    eff.setParameter = ctypes.cast(_SETP(fake_setp), ctypes.c_void_p).value
    eff.getParameter = ctypes.cast(_GETP(fake_getp), ctypes.c_void_p).value
    eff.numPrograms = 3
    eff.numParams = 2
    eff.numInputs = 0
    eff.numOutputs = 2
    eff.flags = vh.EFF_FLAGS_IS_SYNTH | vh.EFF_FLAGS_CAN_REPLACING
    eff.version = 1100
    return eff


def main():
    fails = 0

    def check(name, got, want):
        nonlocal fails
        ok = got == want
        if not ok:
            fails += 1
        print(("PASS" if ok else "FAIL"), name, "| got:", got, "" if ok else "| want: %r" % (want,))

    eff = build_fake()
    addr = ctypes.addressof(eff)

    # 记录宿主回调：包一层 host_cb 统计（保持引用防 GC）
    real_cb = vh._make_host_callback({})

    def spy(effect, opcode, index, value, ptr, opt):
        host_calls.append(opcode)
        return real_cb(effect, opcode, index, value, ptr, opt)

    spy_cb = vh._HOST_CB(spy)

    spy_cb = vh._HOST_CB(spy)
    HOST_CB_REF[0] = spy

    p = VSTPlugin("fake.dll")
    # 手动走 attach 路径，但替换宿主回调以便统计
    p._host_cb = spy_cb
    p.attach(addr)

    print("== 1. 加载与基本信息 ==")
    check("numInputs", p.num_in, 0)
    check("numOutputs", p.num_out, 2)
    check("is_synth", bool(eff.flags & vh.EFF_FLAGS_IS_SYNTH), True)
    info = p.info()
    check("effect name", info["name"], "FakePiano")
    check("vendor", info["vendor"], "FakeVendor")
    check("product", info["product"], "FakeProduct")
    check("version", info["version"], 1100)
    check("打开序列含 effOpen", EFF_OPEN in [c[0] for c in calls], True)
    check("宿主回调收到 audioMasterVersion", vh.AM_VERSION in host_calls, True)

    print("== 2. 配置（samplerate/blocksize）==")
    calls.clear()
    p.start(48000.0, BUF)
    ops = [c[0] for c in calls]
    check("mains off->on", ops.count(EFF_MAINS_CHANGED), 2)
    check("setSampleRate", EFF_SET_SAMPLE_RATE in ops, True)
    check("setBlockSize", EFF_SET_BLOCK_SIZE in ops, True)
    sr_call = [c for c in calls if c[0] == EFF_SET_SAMPLE_RATE][0]
    check("samplerate 走 opt", sr_call[4], 48000.0)
    bs_call = [c for c in calls if c[0] == EFF_SET_BLOCK_SIZE][0]
    check("blocksize 走 value", bs_call[2], BUF)
    check("running", p.running, True)

    print("== 3. MIDI 事件编组 ==")
    midi_received.clear()
    p.note_on(60, 100)
    p.note_on(64, 90)
    p.note_off(60)
    out = p.process()
    check("事件数", len(midi_received), 3)
    check("note on 60 vel100", midi_received[0], (0x90, 60, 100))
    check("note on 64 vel90", midi_received[1], (0x90, 64, 90))
    check("note off 60", midi_received[2], (0x80, 60, 0))
    check("队列已清空", len(p._midi_events), 0)

    print("== 4. 音频通路 ==")
    check("输出缓冲数", len(out), 2)
    check("输出值", float(np.max(np.abs(out[0]))), SIGNAL)
    check("输入缓冲为 0（synth）", float(np.max(np.abs(p._in_bufs[0]))), 0.0)

    print("== 5. 程序与参数 ==")
    progs = p.programs()
    check("程序名", progs, ["Prog 0", "Prog 1", "Prog 2"])
    p.set_program(2)
    check("当前程序", p.get_program(), 2)
    params = p.params()
    check("参数名", params[0]["name"], "Param 0")
    check("参数 label", params[0]["label"], "dB")
    check("参数值", params[0]["value"], 0.5)
    p.set_param(1, 0.33)
    check("设置参数", abs(p.get_param(1) - 0.33) < 1e-6, True)

    print("== 6. 停止与卸载 ==")
    calls.clear()
    p.stop()
    check("stop mains off", EFF_MAINS_CHANGED in [c[0] for c in calls], True)
    check("running false", p.running, False)
    calls.clear()
    p.unload()
    check("effClose 已调用", EFF_CLOSE in [c[0] for c in calls], True)

    print()
    print("ALL FAKE-VST TESTS PASSED" if fails == 0 else "FAILED: %d" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
