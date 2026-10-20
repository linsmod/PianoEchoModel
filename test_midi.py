# -*- coding: utf-8 -*-
"""
test_midi.py -- MIDI 输入自测

1. 枚举 MIDI 输入设备（winmm，本机无设备也不报错）
2. 用桩 VST 驱动真实 AsioEngine._on_midi_event，验证消息解析与路由：
   note on / note off / note-on-vel0(视为 off) / CC123(all notes off) /
   CC64 延音(原样转发) / program change / pitch bend / active_notes 跟踪
3. 若本机存在 MIDI 输入设备，做一次 open->close 往返（不会发送任何数据）

运行：python test_midi.py
"""

from asio_engine import AsioEngine
from midi_input import enumerate_midi_devices, MidiInput


class FakeVST(object):
    def __init__(self):
        self.calls = []
        self.running = True     # 与真实 VSTPlugin 对齐：engine 会据此决定是否记账

    def note_on(self, note, velocity, channel=0):
        self.calls.append(("on", note, velocity, channel))

    def note_off(self, note, channel=0):
        self.calls.append(("off", note, channel))

    def all_notes_off(self, channel=0):
        self.calls.append(("alloff", channel))

    def send_midi(self, b0, b1, b2):
        self.calls.append(("raw", b0, b1, b2))


def main():
    fails = 0

    def check(name, got, want):
        nonlocal fails
        ok = got == want
        if not ok:
            fails += 1
        print(("PASS" if ok else "FAIL"), name, "| got:", repr(got),
              "" if ok else "| want: %r" % (want,))

    print("== 1. 设备枚举 ==")
    devs = enumerate_midi_devices()
    print("  本机 MIDI 输入设备 %d 个:" % len(devs))
    for d in devs:
        print("   ", d["index"], d["name"])
    check("枚举返回列表", isinstance(devs, list), True)

    print("== 2. 消息解析与路由 ==")
    eng = AsioEngine()
    vst = FakeVST()
    eng.vst = vst

    eng._on_midi_event(0x90, 60, 100)          # note on C4
    check("note on", vst.calls[-1], ("on", 60, 100, 0))
    check("active_notes", eng.active_notes(), [60])

    eng._on_midi_event(0x95, 64, 90)           # note on ch5
    check("note on ch5", vst.calls[-1], ("on", 64, 90, 5))
    check("active_notes 两个", sorted(eng.active_notes()), [60, 64])

    eng._on_midi_event(0x80, 60, 0)            # note off
    check("note off", vst.calls[-1], ("off", 60, 0))
    check("active_notes 剩一个", eng.active_notes(), [64])

    eng._on_midi_event(0x95, 64, 0)            # note on vel0 = note off（同通道 ch5）
    check("vel0 视为 off", vst.calls[-1], ("off", 64, 5))
    check("active_notes 空", eng.active_notes(), [])

    eng._on_midi_event(0xB0, 123, 0)           # all notes off
    check("CC123 -> all_notes_off", vst.calls[-1], ("alloff", 0))

    eng._on_midi_event(0xB0, 64, 127)          # sustain pedal -> 原样转发
    check("CC64 延音转发", vst.calls[-1], ("raw", 0xB0, 64, 127))

    eng._on_midi_event(0xC0, 5, 0)             # program change
    check("program change 转发", vst.calls[-1], ("raw", 0xC0, 5, 0))

    eng._on_midi_event(0xE1, 0x00, 0x40)       # pitch bend
    check("pitch bend 转发", vst.calls[-1], ("raw", 0xE1, 0x00, 0x40))

    # 无 VST 时不崩，仅跟踪
    eng.vst = None
    eng._on_midi_event(0x90, 67, 100)
    check("无 VST 也跟踪", eng.active_notes(), [67])
    eng.vst = vst

    print("== 3. 打开/关闭往返 ==")
    if devs:
        m = MidiInput(devs[0]["index"], on_event=lambda b0, b1, b2: None).open()
        check("open 成功", m.running, True)
        check("设备名", m.name, devs[0]["name"])
        m.close()
        check("close 成功", m.running, False)
    else:
        print("  （本机无 MIDI 输入设备，跳过 open/close 往返）")

    print()
    print("ALL MIDI TESTS PASSED" if fails == 0 else "FAILED: %d" % fails)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
