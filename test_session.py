# -*- coding: utf-8 -*-
"""test_session.py -- 会话保持与资源回收的单元测试（假引擎，不碰 ASIO）"""

import time

from sessions import SessionStore


class FakeEngine:
    def __init__(self):
        self.subs = []
        self.notes = []
        self.note_offs = []
        self.closed = 0
        self.midi_opens = 0
        self.midi_closes = 0
        self.midi_device = None
        self.midi_info = {}      # slot -> {"index": int, "name": str}

    def subscribe(self):
        q = object()
        self.subs.append(q)
        return q

    def unsubscribe(self, q):
        if q in self.subs:
            self.subs.remove(q)

    def note_on(self, note, velocity=100, channel=0):
        self.notes.append((channel, note))
        return {"ok": True}

    def note_off(self, note, channel=0):
        self.note_offs.append((channel, note))
        return {"ok": True}

    def close(self):
        self.closed += 1
        return {"ok": True}

    def midi_open(self, index, slot=0):
        self.midi_opens += 1
        self.midi_device = {"index": index, "name": "Fake MIDI %d" % index}
        self.midi_info[slot] = dict(self.midi_device)
        return {"ok": True, "slot": slot, "midi": dict(self.midi_device)}

    def midi_close(self, slot=None):
        self.midi_closes += 1
        self.midi_device = None
        if slot is None:
            self.midi_info.clear()
        else:
            self.midi_info.pop(slot, None)
        return {"ok": True}


def test_reuse_same_sid():
    eng = FakeEngine()
    st = SessionStore(eng, ttl=60, sweep_interval=999)
    s1, c1 = st.get_or_create(None)
    s2, c2 = st.get_or_create(s1.sid)
    assert c1 is True and c2 is False
    assert s1 is s2 and s1.sid == s2.sid
    print("  [ok] 同 sid 复用同一会话（会话保持）")


def test_expired_sid_new_session():
    eng = FakeEngine()
    st = SessionStore(eng, ttl=0.1, sweep_interval=999)
    s1, _ = st.get_or_create(None)
    time.sleep(0.2)
    s2, created = st.get_or_create(s1.sid)
    assert created is True and s2.sid != s1.sid, (created, s2.sid, s1.sid)
    assert s1.sid not in st._sessions
    print("  [ok] 超时后同一 sid 新建会话，旧会话被清理")


def test_sse_attach_detach_keeps_session():
    eng = FakeEngine()
    st = SessionStore(eng, ttl=60, sweep_interval=999)
    s, _ = st.get_or_create(None)
    q = st.attach_sse(s.sid)
    assert q in eng.subs and len(s.queues) == 1
    st.detach_sse(s.sid, q)
    assert q not in eng.subs and len(s.queues) == 0
    assert st.get(s.sid) is not None, "SSE 断开后会话应保留到 TTL"
    print("  [ok] SSE 挂载/摘除正确，断线后会话仍保留")


def test_close_releases_notes_and_queues():
    eng = FakeEngine()
    st = SessionStore(eng, ttl=60, sweep_interval=999)
    s, _ = st.get_or_create(None)
    q = st.attach_sse(s.sid)
    st.note_on(s.sid, 60, 100, 0)
    st.note_on(s.sid, 64, 100, 1)
    st.note_off(s.sid, 64, 1)          # 手动松开一个
    eng.note_offs.clear()              # 只统计“关闭时补发”的
    # 注意：reason="beacon" 会被挂起 close_grace 秒（等新页面认领），这里
    # 验证的是资源立即释放，用显式关闭理由；beacon 挂起/认领由 HTTP 测试覆盖
    r = st.close(s.sid, "client")
    assert r["closed"] and r["sse_unsubscribed"] == 1, r
    assert r["notes_off"] == 1, r       # 只剩 60 需要补 note_off
    assert eng.note_offs == [(0, 60)], eng.note_offs
    assert q not in eng.subs
    assert st.get(s.sid) is None
    assert r["engine_released"] is True and eng.closed == 1
    print("  [ok] 关闭会话: 退订 + 补 note_off + 最后会话释放引擎")


def test_last_session_only_releases_engine():
    eng = FakeEngine()
    st = SessionStore(eng, ttl=60, sweep_interval=999)
    a, _ = st.get_or_create(None)
    b, _ = st.get_or_create(None)
    r1 = st.close(a.sid, "client")     # beacon 会被挂起（见 test_close_releases... 注释）
    assert r1["engine_released"] is False and eng.closed == 0
    r2 = st.close(b.sid, "client")
    assert r2["engine_released"] is True and eng.closed == 1
    print("  [ok] 仅最后一个会话消失时才释放引擎")


def test_sweeper_expires_idle_session():
    eng = FakeEngine()
    st = SessionStore(eng, ttl=0.15, sweep_interval=0.05)
    s, _ = st.get_or_create(None)
    st.attach_sse(s.sid)               # 挂着 SSE 不该被回收
    st.start_sweeper()
    time.sleep(0.5)
    assert st.get(s.sid) is not None, "有 SSE 连接的会话不能被清理"
    st.detach_sse(s.sid, s.queues[0])
    time.sleep(0.6)
    assert st.get(s.sid) is None, "无连接且超时的会话应被清理"
    assert eng.closed == 1
    st.stop_sweeper()
    print("  [ok] 扫描器: 有 SSE 保活, 无连接超时即回收")


def test_close_puts_sentinel():
    eng = FakeEngine()

    class Q:
        def __init__(self):
            self.items = []

        def put_nowait(self, x):
            self.items.append(x)

    st = SessionStore(eng, ttl=60, sweep_interval=999)
    s, _ = st.get_or_create(None)
    q = Q()
    s.queues.append(q)
    st.close(s.sid, "client")   # beacon 会被挂起，收不到哨兵；显式关闭立即投递
    assert q.items and q.items[-1].get("__close__") is True
    print("  [ok] 关闭会话时投递关闭哨兵，SSE 线程可立即收尾")


def test_midi_bound_to_session():
    """MIDI 归属会话：会话结束就释放，即使还有别的会话活着。"""
    eng = FakeEngine()
    st = SessionStore(eng, ttl=60, sweep_interval=999)
    a, _ = st.get_or_create(None)
    b, _ = st.get_or_create(None)
    r = st.midi_open(a.sid, 0)
    assert r["ok"] and eng.midi_opens == 1, r
    assert a.midis.get(0) and a.midis[0]["name"] == "Fake MIDI 0", a.midis
    assert st.get(a.sid).info()["midi"] == "Fake MIDI 0"
    r = st.close(a.sid, "client")   # beacon 会被挂起（见 test_close_releases... 注释）
    assert r["midi_released"] is True, r
    assert eng.midi_closes == 1, eng.midi_closes
    assert eng.closed == 0, "还有会话存活，不应释放引擎"
    print("  [ok] 会话持有 MIDI，会话结束时随会话释放（别的会话仍在）")


def test_midi_close_only_by_owner():
    """非持有者关 MIDI 不能把别人的设备关掉。"""
    eng = FakeEngine()
    st = SessionStore(eng, ttl=60, sweep_interval=999)
    a, _ = st.get_or_create(None)
    b, _ = st.get_or_create(None)
    st.midi_open(a.sid, 1)
    r = st.midi_close(b.sid)
    assert r.get("already") and r.get("reason") == "not-owner", r
    assert eng.midi_closes == 0, "非持有者不应触发关闭"
    assert a.midis
    r = st.midi_close(a.sid)
    assert r.get("ok") and not r.get("already"), r
    assert eng.midi_closes == 1 and not a.midis
    print("  [ok] 只有持有者能关闭 MIDI；其他会话 close 无效")


def test_midi_steal_transfers_ownership():
    """另一会话打开 MIDI：归属转移，被抢占方失去声明。"""
    eng = FakeEngine()
    st = SessionStore(eng, ttl=60, sweep_interval=999)
    a, _ = st.get_or_create(None)
    b, _ = st.get_or_create(None)
    st.midi_open(a.sid, 0)
    r = st.midi_open(b.sid, 2)
    assert r["ok"] and r.get("stolen_from") == [a.sid], r
    assert not a.midis and b.midis.get(0, {}).get("index") == 2
    print("  [ok] MIDI 归属可转移，被抢占方声明被清除")


def main():
    print("== 会话层单元测试 ==")
    for fn in (test_reuse_same_sid, test_expired_sid_new_session,
               test_sse_attach_detach_keeps_session, test_close_releases_notes_and_queues,
               test_last_session_only_releases_engine, test_sweeper_expires_idle_session,
               test_close_puts_sentinel, test_midi_bound_to_session,
               test_midi_close_only_by_owner, test_midi_steal_transfers_ownership):
        fn()
    print("ALL SESSION TESTS PASSED")


if __name__ == "__main__":
    main()
