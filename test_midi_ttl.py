# -*- coding: utf-8 -*-
"""
test_midi_ttl.py -- MIDI 事件的时间窗口（TTL）行为

背景：send_midi 只是入队，真正的 effProcessEvents 发生在音频线程的 process()。
插件未 running（加载/启动阶段）时事件会堆积；若无时间戳，恢复后会在同一 block
把积压全部发出 -> 爆音。

这里不加载真实插件（构造 VSTPlugin 并替换 dispatch），只验证队列语义：
  1. 窗口内的事件正常送出
  2. 超过 TTL 的事件被丢弃（不送出）
  3. 混合情况下只送新鲜的
  4. 队列满时丢最旧的，而不是拒收新事件
  5. start()/stop() 会清空积压，避免跨启动残留
"""

import ctypes
import threading
import time

from vst_host import VSTPlugin, EFF_PROCESS_EVENTS


def make_plugin(ttl=0.15):
    """造一个未加载 DLL 的 VSTPlugin，仅用于测试 MIDI 队列。"""
    p = VSTPlugin.__new__(VSTPlugin)
    p._midi_lock = threading.Lock()
    p._midi_events = []
    p._max_events = 256
    p.midi_event_ttl = ttl
    p.midi_dropped = 0
    p._events_buf = None
    p._events_ptrs = None
    p._events_hdr = None
    p.effect = None
    p._state = {}
    p.num_in = 0
    p.num_out = 2
    p.block_size = 512
    p.sample_rate = 44100.0
    p.running = False
    p._dispatches = []
    p.dispatch = lambda opcode, index=0, value=0, ptr=None, opt=0.0: \
        p._dispatches.append(opcode)
    return p


def sent_count(p):
    """上一次 _flush_events 实际提交给插件的 numEvents。"""
    if p._events_hdr is None:
        return 0
    return ctypes.cast(ctypes.addressof(p._events_hdr),
                       ctypes.POINTER(ctypes.c_long))[0]


def test_fresh_delivered():
    p = make_plugin()
    p.send_midi(0x90, 60, 100)
    p._flush_events()
    assert sent_count(p) == 1 and p.midi_dropped == 0, (sent_count(p), p.midi_dropped)
    print("  [ok] 窗口内事件正常送出（1 条）")


def test_stale_dropped():
    p = make_plugin(ttl=0.1)
    p.send_midi(0x90, 60, 100)
    time.sleep(0.15)
    p._flush_events()
    assert sent_count(p) == 0 and p.midi_dropped == 1, (sent_count(p), p.midi_dropped)
    print("  [ok] 超过 TTL 的事件被丢弃（不再爆音）")


def test_mixed_only_fresh():
    p = make_plugin(ttl=0.12)
    p.send_midi(0x90, 60, 100)      # 旧的
    p.send_midi(0x90, 64, 100)      # 旧的
    time.sleep(0.15)
    p.send_midi(0x80, 60, 0)        # 新的（note off）
    p._flush_events()
    assert sent_count(p) == 1, sent_count(p)
    assert p.midi_dropped == 2, p.midi_dropped
    print("  [ok] 混合场景只送新鲜事件（旧 2 条丢弃，新 1 条送出）")


def test_overflow_keeps_newest():
    p = make_plugin(ttl=10.0)       # TTL 放宽，单看队列满的行为
    for i in range(300):
        p.send_midi(0x90, 60, i & 0x7F)
    assert len(p._midi_events) == 256, len(p._midi_events)
    assert p.midi_dropped == 44, p.midi_dropped
    # 最后一条必须还在（丢的是最旧的）
    assert p._midi_events[-1][1:] == (0x90, 60, 299 & 0x7F), p._midi_events[-1]
    p._flush_events()
    assert sent_count(p) == 256
    print("  [ok] 队列满时丢最旧的，保留最新输入（丢 44 / 送 256）")


def test_start_stop_clear_backlog():
    p = make_plugin(ttl=10.0)
    p.effect = ctypes.c_void_p(1)   # 让 start() 通过“已加载”检查
    p.send_midi(0x90, 60, 100)
    p.send_midi(0x90, 64, 100)
    p.start(44100.0, 512)
    assert p._midi_events == [], p._midi_events
    assert p.midi_dropped == 2, p.midi_dropped
    assert p.running is True
    p.send_midi(0x90, 67, 100)
    p.stop()
    assert p._midi_events == [] and p.midi_dropped == 3, p.midi_dropped
    print("  [ok] start()/stop() 清空积压，不跨启动残留")


def test_real_plugin_backlog_cleared():
    """用真实插件复现“加载成功前消息堆积 -> 启动爆音”的场景。"""
    from vst_host import enumerate_vst_plugins
    vsts = enumerate_vst_plugins()
    if not vsts:
        print("  [skip] 没有可用 VST 插件")
        return
    p = VSTPlugin(vsts[0]["path"]).load()
    try:
        for i in range(40):                 # 未 start 前狂按（模拟初始化期间）
            p.note_on(48 + i % 24, 100)
        queued = len(p._midi_events)
        assert queued == 40, queued
        p.start(44100.0, 512)               # 启动
        assert p._midi_events == [], len(p._midi_events)
        assert p.midi_dropped >= 40, p.midi_dropped
        print("  [ok] 真实插件：启动前积压 %d 条 -> 启动即清空（不会一次性爆出）"
              % queued)
    finally:
        p.unload()


def main():
    print("== MIDI 时间窗口测试 ==")
    for fn in (test_fresh_delivered, test_stale_dropped, test_mixed_only_fresh,
               test_overflow_keeps_newest, test_start_stop_clear_backlog,
               test_real_plugin_backlog_cleared):
        fn()
    print("ALL MIDI TTL TESTS PASSED")


if __name__ == "__main__":
    main()
