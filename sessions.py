# -*- coding: utf-8 -*-
"""
sessions.py -- 会话保持 + 会话级资源回收

设计：
  * 会话由 cookie `asio_sid` 标识；没有则新建。
  * 会话持有：SSE 订阅队列、本会话触发的音符、时间戳。
  * 会话保持（keep-alive）：只要还有 SSE 连接或还在发请求就续期；
    短暂断线（刷新页面、网络抖动）在 TTL 内重连会**复用同一个会话**。
  * 会话结束（显式关闭 / TTL 到期）时释放该会话的**全部**资源：
      1) 从引擎退订所有 SSE 队列，并投递关闭哨兵，让 SSE 线程立即收尾
      2) 补发 note_off，避免残音卡住
      3) 从会话表移除
      4) 若是最后一个会话 -> 释放引擎（停止采集、卸载 VST、关闭 ASIO 设备）
  * 引擎自身的 idle 自动关闭已停用（idle_timeout=None），生命周期由本模块统一决定。
  * 页面卸载时前端会 sendBeacon 关会话，但**刷新页面**也会触发它：信标可能比
    “刷新后新页面的第一个请求”更晚到，直接把刚从会话复用的会话打死 —— 新页面
    于是每个请求又各建一个会话，`_sessions` 里堆一堆只在 TTL 后才消失的会话。
    所以 beacon 关闭是**挂起**的（close_grace 秒）：这期间新页面只要认领
    （get_or_create / 挂 SSE）就撤销关闭；真关页面才会在 grace 到期后回收。
"""

import logging
import secrets
import threading
import time

CLOSE_SENTINEL = {"__close__": True}

log = logging.getLogger("session")


class Session:
    __slots__ = ("sid", "created", "last_seen", "queues", "notes", "midis", "closed")

    def __init__(self, sid):
        self.sid = sid
        self.created = time.time()
        self.last_seen = self.created
        self.queues = []          # 本会话的 SSE 队列
        self.notes = set()        # 本会话触发且未释放的 (channel, note)
        # 本会话打开的 MIDI 输入设备（按槽位，最多两路）：
        # {0: {"index": int, "name": str}, 1: {...}}。
        # MIDI 设备是进程级独占资源，但“谁打开的”绑定到会话+槽位：
        # 会话结束时必须释放，即使还有别的会话存活。
        self.midis = {}
        self.closed = False

    def touch(self):
        self.last_seen = time.time()

    def info(self):
        now = time.time()
        return {
            "sid": self.sid,
            "age": round(now - self.created, 1),
            "idle": round(now - self.last_seen, 1),
            "sse": len(self.queues),
            "notes": sorted(n for _, n in self.notes),
            "midi": (self.midis.get(0) or {}).get("name") or None,
            "midi2": (self.midis.get(1) or {}).get("name") or None,
            "closed": self.closed,
        }


class SessionStore:
    def __init__(self, engine, ttl=120.0, sweep_interval=5.0, close_grace=1.5):
        self.engine = engine
        self.ttl = float(ttl)
        self.sweep_interval = float(sweep_interval)
        self.close_grace = float(close_grace)   # beacon 关闭的挂起窗口（见模块注释）
        self._lock = threading.RLock()
        self._sessions = {}
        self._pending = {}      # sid -> Timer：收到“页面卸载”信标、等新页面认领的会话
        self._sweeper = None
        self._stop = threading.Event()
        # 会话真正回收后的钩子（server.py 注入）：复述等引擎之外的全局资源
        # 的软清理（停回弹、清预测缓存）在 这里做，本模块不 import echo_bridge
        self.on_closed = None    # callable(reason: str) -> None
        # beacon 关闭被新页面认领撤销时的钩子：旧页面已死、新页面从零接管，
        # 旧页面遗留的复述回弹/预测缓存一并清掉（引擎侧挂音由本模块直接
        # engine.soft_clean() 处理）
        self.on_reclaimed = None   # callable() -> None

    # ---------------- 会话生命周期 ----------------
    def get_or_create(self, sid=None):
        """取（或新建）会话；新会话会下发 cookie。返回 (session, created)。"""
        now = time.time()
        after = None
        with self._lock:
            if sid:
                s = self._sessions.get(sid)
                if s is not None and not s.closed:
                    # 有 SSE 挂着 = 页面明明还活着：引擎在跑时只有电平帧、没有
                    # HTTP 请求，last_seen 会“饿死”，绝不能按 TTL 判死
                    #（否则就是 sse=1 却被 expired 强杀、VST 连着被卸）。
                    if s.queues or now - s.last_seen <= self.ttl:
                        # 有这个 sid 的请求 = 页面还在用（刷新后的第一个请求就是它）：
                        # 撤销上一页 pagehide 挂起的关闭，会话继续复用，不新建。
                        self._claim_locked(sid)
                        s.touch()
                        return s, False
                    # 真没连接也没活动：清掉旧的再新建，避免资源泄漏。
                    # 引擎侧释放在锁外做（_close_locked 只做簿记）
                    _r, after = self._close_locked(s, "expired")
            # 旧会话已过期/不存在：一律建新 sid（服务端会重新下发 cookie），
            # 避免“旧会话资源已释放、新会话却沿用旧标识”造成的归属混淆
            new_sid = secrets.token_hex(16)
            s = Session(new_sid)
            self._sessions[new_sid] = s
            created = True
        self._release_after_close(after)
        return s, created

    def get(self, sid):
        with self._lock:
            s = self._sessions.get(sid)
            return s if (s is not None and not s.closed) else None

    def touch(self, sid):
        with self._lock:
            s = self._sessions.get(sid)
            if s is not None and not s.closed:
                s.touch()
                return True
        return False

    # ---------------- SSE 挂载 ----------------
    def attach_sse(self, sid):
        q = self.engine.subscribe()
        with self._lock:
            s = self._sessions.get(sid)
            if s is None or s.closed:
                # 会话正好被回收：立刻退订，避免泄漏
                log.warning("sid=%s.. SSE 挂载被拒：会话已被回收"
                            "（服务端主动断开新连接）", sid[:8])
                self.engine.unsubscribe(q)
                return None
            self._claim_locked(sid)      # 有页面挂上流了：撤销挂起的关闭
            s.queues.append(q)
            s.touch()
        return q

    # ---------------- beacon 关闭的挂起 / 认领 ----------------
    def _claim_locked(self, sid, from_beacon=False):
        """新页面复用了这个会话：撤销 pagehide 信标挂起的关闭。调用方持锁。

        from_beacon=True 是 beacon 去重（同一次卸载重复发信标），不算认领。
        真认领（新页面第一个请求/挂流）= 旧页面已死、新页面从零接管：旧页面
        遗留的挂音此时没人会再发 off，这里直接软清理（引擎补 off 记账 + 钩子
        清复述），否则卷轴上留下无结尾的音、复述还在自顾自弹。
        """
        t = self._pending.pop(sid, None)
        if t is not None:
            t.cancel()
            if not from_beacon:
                try:
                    self.engine.soft_clean()
                    if self.on_reclaimed is not None:
                        self.on_reclaimed()
                    log.info("sid=%s.. 认领撤销：已软清理（挂音补 off"
                             " + 复述停回弹/清缓存）", sid[:8])
                except Exception as e:  # noqa: BLE001
                    log.warning("认领时软清理失败: %s: %s", type(e).__name__, e)
            log.info("sid=%s.. beacon 关闭被认领撤销（页面复用）", sid[:8])
        return t is not None

    def _defer_close_locked(self, sid):
        """把 beacon 关闭挂起 close_grace 秒（刷新页面在这期间会认领回去）。"""
        self._claim_locked(sid, from_beacon=True)   # 同一次卸载重复发信标：只留一个计时器
        t = threading.Timer(self.close_grace, self._close_pending, args=(sid,))
        t.daemon = True
        self._pending[sid] = t
        t.start()
        log.info("sid=%s.. beacon 关闭挂起 %.1fs", sid[:8], self.close_grace)
        return {"ok": True, "closed": False, "pending": round(self.close_grace, 2),
                "reason": "beacon"}

    def _close_pending(self, sid):
        after = None
        with self._lock:
            if self._pending.pop(sid, None) is None:
                return
            s = self._sessions.get(sid)
            # 还有 SSE 队列 = 别的页面还在用（多标签/竞态），别误杀，交给 TTL
            if s is not None and not s.closed and not s.queues:
                _r, after = self._close_locked(s, "beacon")
        self._release_after_close(after)

    def detach_sse(self, sid, q):
        """SSE 断开：只摘队列，会话本身保留到 TTL（会话保持，刷新可复用）。"""
        with self._lock:
            s = self._sessions.get(sid)
            if s is not None:
                if q in s.queues:
                    s.queues.remove(q)
                s.touch()
        self.engine.unsubscribe(q)

    # ---------------- 音符（按会话记账，便于回收时补 note_off） ----------------
    def note_on(self, sid, note, velocity=100, channel=0):
        r = self.engine.note_on(note, velocity, channel)
        if isinstance(r, dict) and r.get("ok"):
            with self._lock:
                s = self._sessions.get(sid)
                if s is not None:
                    s.notes.add((channel & 0x0F, note & 0x7F))
                    s.touch()
        return r

    def note_off(self, sid, note, channel=0):
        r = self.engine.note_off(note, channel)
        with self._lock:
            s = self._sessions.get(sid)
            if s is not None:
                s.notes.discard((channel & 0x0F, note & 0x7F))
                s.touch()
        return r

    # ---------------- MIDI 输入（绑定到会话，双路） ----------------
    def midi_open(self, sid, index, slot=0):
        """为会话打开 MIDI 输入设备（slot 0/1 两路，互相独立）。

        MIDI 设备是进程级独占资源，归属权绑定到会话+槽位：
          * 成功打开后记录在 session.midis[slot]，会话结束时随会话释放；
          * 引擎槽位是全局唯一的：本会话认领某槽位后，其他会话对该槽位的
            归属记录作废（设备真的被本会话拿走了）；不同槽位的设备互不影响；
          * 幂等：本会话已持有同一槽位的同一设备且引擎确实开着时直接返回
            already，页面刷新/重复初始化不会把设备关了再开一遍。
        """
        index = int(index)
        slot = 0 if slot is None else int(slot)
        if slot not in (0, 1):
            return {"ok": False, "error": "slot 只支持 0/1"}
        with self._lock:
            s = self._sessions.get(sid)
            if s is None or s.closed:
                return {"ok": False, "error": "会话已结束"}
            held = s.midis.get(slot)
            if (held is not None and held.get("index") == index
                    and (self.engine.midi_info or {}).get(slot, {}).get("index") == index):
                s.touch()
                return {"ok": True, "already": True, "slot": slot, "midi": dict(held)}

        r = self.engine.midi_open(index, slot)

        with self._lock:
            s = self._sessions.get(sid)
            if s is None or s.closed:
                # 打开过程中会话结束：立刻关掉，避免句柄挂在已消失的会话上
                self.engine.midi_close(slot)
                return {"ok": False, "error": "会话已结束"}
            # 本会话认领该槽位：其他会话对该槽位的归属记录作废
            stolen = [o.sid for o in self._sessions.values()
                      if o is not s and slot in o.midis]
            for o in self._sessions.values():
                if o is not s:
                    o.midis.pop(slot, None)
            if isinstance(r, dict) and r.get("ok"):
                mi = r.get("midi") or {}
                s.midis[slot] = {"index": int(index), "name": mi.get("name", "")}
                s.touch()
        if stolen and isinstance(r, dict):
            r["stolen_from"] = stolen
        return r

    def midi_close(self, sid, slot=None):
        """关闭本会话持有的 MIDI 设备；非持有者调用不会关掉别人的设备。
        slot=None 关闭本会话的全部两路。"""
        with self._lock:
            s = self._sessions.get(sid)
            if s is None:
                return {"ok": True, "already": True, "reason": "no-session"}
            if slot is None:
                slots = sorted(s.midis.keys())
                if not slots:
                    return {"ok": True, "already": True, "reason": "not-owner"}
            else:
                slot = int(slot)
                if slot not in s.midis:
                    return {"ok": True, "already": True, "reason": "not-owner"}
                slots = [slot]
            for sl in slots:
                s.midis.pop(sl, None)
            s.touch()
        for sl in slots:
            self.engine.midi_close(sl)
        return {"ok": True, "closed": True, "slots": slots}

    # ---------------- 关闭与会话级资源回收 ----------------
    def close(self, sid, reason="client"):
        with self._lock:
            s = self._sessions.get(sid)
            if s is None:
                return {"ok": True, "closed": False, "reason": "already-gone"}
            # pagehide 的 beacon 分不清“关页面”还是“刷新”：先挂起，别立刻打死
            # 会话（刷新后新页面会认领回去，见模块头注释）
            if reason == "beacon" and self.close_grace > 0:
                return self._defer_close_locked(sid)
            r, after = self._close_locked(s, reason)
        self._release_after_close(after, r)
        return r

    def _close_locked(self, s, reason):
        """会话簿记与队列收尾（调用方必须持有 self._lock）。

        只做快的纯内存部分；引擎侧释放（on_closed 钩子 / soft_clean /
        MIDI / 引擎全量 close）打包进返回的 after，由调用方在**锁外**经
        _release_after_close 执行——engine.close()/midi_close() 都是 _post，
        各要等最长 20s（close 内部还要等 VST UI 线程 60s），持锁做会把
        所有要会话锁的 /api/* 卡死，页面上就是“切驱动半天没反应”。
        返回 (result, after)。
        """
        t = self._pending.pop(s.sid, None)
        if t is not None:
            t.cancel()
        s.closed = True
        self._sessions.pop(s.sid, None)
        queues = list(s.queues)
        s.queues.clear()
        notes = list(s.notes)
        s.notes.clear()
        midi_slots = sorted(s.midis.keys())
        s.midis = {}
        last = not self._sessions
        released = {
            "sid": s.sid,
            "reason": reason,
            "sse_unsubscribed": len(queues),
            "notes_off": len(notes),
            "midi_released": False,
            "engine_released": False,
        }

        # 1) 退订 + 投递关闭哨兵（让 SSE 线程立刻收尾并断开连接）
        for q in queues:
            try:
                q.put_nowait(CLOSE_SENTINEL)
            except Exception:  # noqa: BLE001
                pass
            self.engine.unsubscribe(q)

        log.info("sid=%s.. 会话回收 reason=%s：主动断开 SSE×%d、补 off×%d、"
                 "释放 MIDI%s；engine_close_pending=%s（引擎侧释放转锁外执行）",
                 s.sid[:8], reason, len(queues), len(notes), midi_slots, last)
        after = {"reason": reason, "midi_slots": midi_slots, "last": last,
                 "has_hook": self.on_closed is not None}
        return {"ok": True, "closed": True, **released}, after

    def _release_after_close(self, after, released=None):
        """执行 _close_locked 打包的引擎侧释放（必须在本模块锁外调用）。

        released（就是 close 结果 dict）原地更新各释放结果。last=True 时
        关引擎前再查一次会话表：拆锁到执行的间隙可能有新会话接入（比如
        过期会话被新页面顶替）——这时跳过全量释放，设备/音源留给接手者，
        等它自己的会话结束时再收，避免把新页面刚连上的驱动关掉。
        本方法会跑在 sweeper/Timer 线程里：整体兜一层异常，任何一步失败
        都不许把回收线程打死（回收线程一死，会话就再也不过期了）。
        """
        if not after:
            return
        try:
            self._release_after_close_impl(after, released)
        except Exception:  # noqa: BLE001
            log.exception("引擎侧释放意外异常（after=%r）", after)

    def _release_after_close_impl(self, after, released):
        # 2) 软清理。顺序：先停复述回弹（echo 可能正在自顾自弹，不停住的话
        #    它会在引擎清理之后又按下新音），再统一停所有挂着的声音
        #    （WebUI、MIDI 设备、复述回弹一视同仁），并按各音自己的 port 补
        #    off 记账——off 随电平帧/近史帧到达页面，卷轴上不会留下无结尾的音。
        if after.get("has_hook"):
            try:
                self.on_closed(after.get("reason"))
            except Exception as e:  # noqa: BLE001
                log.exception("on_closed 钩子失败")
                if released is not None:
                    released["hook_error"] = "%s: %s" % (type(e).__name__, e)
        try:
            self.engine.soft_clean()
        except Exception as e:  # noqa: BLE001
            log.warning("soft_clean 失败: %s: %s", type(e).__name__, e)
            if released is not None:
                released["soft_clean_error"] = str(e)
        # 2.5) 本会话持有的 MIDI 输入设备：随会话释放
        #      （即使还有别的会话存活，也必须关 —— MIDI 绑定在会话+槽位上；
        #        只关本会话认领的槽位，别的会话在另一槽位的设备不受影响）
        for sl in after.get("midi_slots") or ():
            try:
                self.engine.midi_close(sl)
                if released is not None:
                    released["midi_released"] = True
            except Exception as e:  # noqa: BLE001
                log.warning("midi_close(slot=%s) 失败: %s: %s",
                            sl, type(e).__name__, e)
                if released is not None:
                    released["midi_error"] = str(e)
        # 3) 最后一个会话消失 -> 释放引擎（停止采集 + 卸载 VST + 关闭 ASIO）
        if after.get("last"):
            with self._lock:
                if self._sessions:
                    log.info("跳过引擎全量释放：拆锁后已有新会话接入（设备/"
                             "音源留给接手会话，随它结束时再收）")
                    return
            r = self.engine.close()
            if released is not None:
                released["engine_released"] = bool(r.get("ok"))
            if not r.get("ok"):
                log.warning("引擎全量释放失败: %s", r.get("error"))

    # ---------------- 过期清理 ----------------
    def start_sweeper(self):
        if self._sweeper is not None and self._sweeper.is_alive():
            return
        self._stop.clear()
        self._sweeper = threading.Thread(target=self._sweep_loop,
                                         name="session-sweep", daemon=True)
        self._sweeper.start()

    def stop_sweeper(self):
        self._stop.set()

    def _sweep_loop(self):
        while not self._stop.wait(self.sweep_interval):
            now = time.time()
            afters = []
            with self._lock:
                # 只有“无 SSE 连接且超时”的会话才算失联；挂着 SSE 的一直保活
                stale = [s for s in self._sessions.values()
                         if not s.queues and now - s.last_seen > self.ttl]
                for s in stale:
                    _r, after = self._close_locked(s, "expired")
                    afters.append(after)
            # 引擎侧释放在锁外：持锁做会让并发请求卡到引擎超时为止
            for after in afters:
                self._release_after_close(after)

    # ---------------- 观测 ----------------
    def stats(self):
        with self._lock:
            return {
                "ttl": self.ttl,
                "count": len(self._sessions),
                "pending_close": len(self._pending),
                "sessions": [s.info() for s in self._sessions.values()],
            }
