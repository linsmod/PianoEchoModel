# -*- coding: utf-8 -*-
"""
test_midi_backlog.py -- MIDI 事件队列的 TTL / 堆积行为（不需要声卡与插件）

要覆盖的语义：
  1) TTL 必须在**入队**时就生效：插件未 running（没 process）时队列不能只涨到上限；
  2) note off / All Notes Off 永不因 TTL 被丢弃（丢 off 会挂音，比迟到的 on 更糟）；
  3) 出队(_flush_events)时 TTL 仍然只丢迟到的 note on；
  4) 引擎侧活动音记账超过上限（off 丢失）时自动 all notes off 兜底。

用法：python test_midi_backlog.py
"""

import threading
import time
from collections import deque

from asio_engine import AsioEngine
from vst_host import (VSTPlugin, MIDI_NOTE_OFF, MIDI_NOTE_ON, MIDI_CC,
                      MIDI_ALL_NOTES_OFF, EFF_PROCESS_EVENTS, EFF_MAINS_CHANGED)

bad = 0


def check(desc, got, want):
    global bad
    ok = got == want
    if not ok:
        bad += 1
    print("  [%s] %s  got=%r want=%r" % ("ok" if ok else "FAIL", desc, got, want))


def new_plugin(ttl=0.05):
    """不加载 DLL 的 VSTPlugin：只测 MIDI 队列本身。"""
    p = VSTPlugin("fake.dll")
    p.effect = None
    p.running = False
    p.midi_event_ttl = ttl
    p.dispatch = lambda *a, **k: None
    return p


print("== 1. 未 running：TTL 在入队时生效，队列不会堆到上限 ==")
p = new_plugin()
now = time.perf_counter()
# 塞 8 条 0.5s 前的事件（模拟“没有 process 出队”的积压）
p._midi_events = [(now - 0.5, MIDI_NOTE_ON, 60 + i, 100) for i in range(8)]
p.send_midi(MIDI_NOTE_ON, 70, 100)          # 入队触发一次淘汰
check("过期 note on 入队即被淘汰，只剩新事件", p.pending_count(), 1)
check("丢弃计数 +8", p.midi_dropped, 8)

print("== 2. off / All Notes Off 永不因 TTL 丢弃 ==")
p = new_plugin()
now = time.perf_counter()
p._midi_events = [(now - 0.5, MIDI_NOTE_OFF, 60, 0) for _ in range(8)]
p.send_midi(MIDI_NOTE_ON, 71, 100)
check("过期的 note off 全部保留", p.pending_count(), 9)
p.send_midi(MIDI_CC, MIDI_ALL_NOTES_OFF, 0)
check("All Notes Off 也保留", p.pending_count(), 10)
check("没有误丢", p.midi_dropped, 0)

print("== 3. 出队时：只丢迟到的 note on，off 照发 ==")
p = new_plugin()
now = time.perf_counter()
p._midi_events = [(now - 0.5, MIDI_NOTE_ON, 60, 100),
                  (now - 0.5, MIDI_NOTE_OFF, 60, 0)]
dispatched = []
p.dispatch = lambda op, index=0, value=0, ptr=None, opt=0.0: dispatched.append(op)
p._flush_events()
check("迟到的 note on 被丢", p.midi_dropped, 1)
check("note off 仍然送出（1 个事件 = 1 次 PROCESS_EVENTS）", dispatched,
      [EFF_PROCESS_EVENTS])
check("队列已清空", p.pending_count(), 0)

print("== 4. 正常运行：入队 -> 出队，一条不丢、不触发 TTL ==")
p = new_plugin()
for n in (60, 64, 67):
    p.note_on(n, 100)
check("入队数", p.pending_count(), 3)
p._flush_events()
check("出队后清空", p.pending_count(), 0)
check("没有丢弃", p.midi_dropped, 0)

print("== 5. 引擎活动音记账：超过上限（off 丢失）自动兜底 ==")


class FakeVST(object):
    def __init__(self):
        self.calls = []

    def all_notes_off(self, ch=0):
        self.calls.append(ch)


eng = object.__new__(AsioEngine)
eng._active_notes = set()
eng._note_log = deque(maxlen=4096)   # note_on/off 记账（8 元组含 port/channel/seq/t_wall）
eng._log_seq = 0                     # 记账序号（增量游标用）
eng._log_unsent = []                 # 待随电平帧播出的日志（_log_note 会 append）
eng._echo_samples = 0                # 日志的样本时间基
eng._pc0 = None                      # perf_counter 锚（_log_note 算 tw 用）
eng._echo_t0 = None
eng._vst_lock = threading.RLock()

v = FakeVST()
for i in range(3):
    eng._track_note_on(v, 0, 60 + i)
check("正常几个音不触发兜底", v.calls, [])
check("记账内容", sorted({n for _p, _c, n in eng._active_notes}), [60, 61, 62])

v = FakeVST()
eng._active_notes = set()
for i in range(AsioEngine.MAX_TRACKED_NOTES + 1):
    eng._track_note_on(v, 0, i + 20)
check("超过上限 -> all notes off", v.calls, [0])
check("超过上限 -> 记账清空", eng._active_notes, set())

print("== 6. 诊断：队列信息可直接查（/api/state 的 midi_queue）==")
eng.vst = None
check("无插件时 pending=0", eng.midi_queue_info().get("pending"), 0)
eng.vst = new_plugin()
eng.vst.note_on(60, 100)
check("有插件时能看到 pending", eng.midi_queue_info().get("pending"), 1)

print("== 7. 切换/启动期间不许入队（否则恢复后第一块一次性弹出 = 爆音）==")


class FakeVST2(object):
    def __init__(self, running):
        self.running = running
        self.pending = 0

    def note_on(self, n, v=100, ch=0):
        self.pending += 1

    def all_notes_off(self, ch=0):
        pass


eng2 = object.__new__(AsioEngine)
eng2._vst_lock = threading.RLock()
eng2._active_notes = set()
eng2._note_log = deque(maxlen=4096)
eng2._log_seq = 0
eng2._log_unsent = []
eng2._echo_samples = 0
eng2._pc0 = None
eng2._echo_t0 = None
eng2.vst = FakeVST2(running=False)
eng2.state = 'open'
r = eng2.note_on(60, 100, 0)
check("音频未就绪时拒绝 note on", r.get("ok"), False)
check("未就绪时不产生事件", eng2.vst.pending, 0)
eng2.state = 'running'
r = eng2.note_on(60, 100, 0)
check("VST 未 running 时仍然拒绝", (r.get("ok"), eng2.vst.pending), (False, 0))
eng2.vst.running = True
r = eng2.note_on(60, 100, 0)
check("就绪后正常入队", (r.get("ok"), eng2.vst.pending), (True, 1))

print("== 8. VST 初始化完成时必须清空这期间堆积的事件 ==")
p = new_plugin()
p.effect = object()          # 让 start() 认为“插件已加载”
p.num_in, p.num_out = 0, 2


def dispatch(op, index=0, value=0, ptr=None, opt=0.0):
    # 在初始化的各个阶段都模拟“用户仍在按键”，这些都必须被清掉
    p.send_midi(MIDI_NOTE_ON, 60, 100)       # 每个 dispatch 都插一条


p.dispatch = dispatch
p.start(48000.0, 512)
check("初始化完成后队列为空", p.pending_count(), 0)
check("堆积事件被计入丢弃", p.midi_dropped >= 4, True)
check("running 已置位", p.running, True)
check("running 与清空同一把锁内完成（清完即可入队，不残留）",
      (p.pending_count(), p.running), (0, True))

print("ALL MIDI BACKLOG TESTS PASSED" if not bad else "FAILED")
raise SystemExit(1 if bad else 0)
