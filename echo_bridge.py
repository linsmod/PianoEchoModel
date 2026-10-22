# -*- coding: utf-8 -*-
"""
echo_bridge.py -- 复述（echo）桥：模型直接跑在 server 进程里（无 HTTP 包装）

链路：
  1. 引擎音频回调把「插件输出」写进环形缓冲（就是用户弹出来的声音）；
  2. 复述时取最近 N 秒 -> PianoInference.infer()（inference.py，进程内，torch 延迟加载）；
  3. 按事件时间把 MIDI 经 engine.note_on/note_off(port=PORT_ECHO) 弹回来；
  4. 用引擎的按键日志（MIDI1 用户设备 + MIDI2 WebUI）当 ground truth，算 gap：
     note F1 / 起音 F1（同一口径）/ 力度 MAE / 起音时延。

触发：
  * 手动：POST /api/echo/trigger
  * 自动：打开 auto 后，检测到「刚弹过、且停了 ~0.7s」就自动复述一次
"""
import threading
import time
import traceback
import uuid

import numpy as np

from inference import PianoInference
from asio_engine import PORT_ECHO


def _perr(msg):
    """错误打到控制台：页面卡片上的错误会被下一次成功刷新掉，控制台能回看。"""
    print("[echo] %s" % msg, flush=True)

DEFAULTS = {
    "seconds": 5.0,
    "rounds": 6,
    "init": "zero",
    "thr": 0.5,
    "min_on": 6,
    "min_off": 3,
    "lead_ms": 150,
    "tol_ms": 50.0,
    "max_notes": 400,
    "auto_gap": 0.7,        # 停手多久算一句结束
    "cooldown": 1.0,        # 两次复述的最小间隔
    "ckpt": None,           # None = inference.py 的默认
    "stats": None,
    "device": None,
}


class EchoBridge(object):
    def __init__(self, engine, cfg=None):
        self.engine = engine
        self.cfg = dict(DEFAULTS)
        self.cfg.update({k: v for k, v in (cfg or {}).items() if v is not None})
        self.enabled = False
        self.auto = False
        self.busy = False
        self.last = None          # 最近一次结果（给页面显示）
        self._active_id = None    # 正在推理的请求 id（状态帧关联用）
        self._err_req = None      # 最近一次失败的请求 id（错误帧关联用）
        self.count = 0
        self.error = ""
        self._cancel = threading.Event()
        self._echoed_to = 0        # 已复述到的绝对采样点（游标，防重复播放）
        self._play_thread = None   # 当前播放线程（互斥用）
        self._play_gen = 0         # 播放代次：旧线程即使迟醒也不会再发声
        self._play_t0 = None       # 最近一批回弹的起点（单调钟；页面换算预测位置用）
        self._echo_held = {}       # 回声正按着的音 -> 起音时刻（跨窗放行 off 用）
        self._last_fire = 0.0
        self._last_use = 0.0
        self._thread = None
        self.infer = PianoInference(
            ckpt=self.cfg.get("ckpt"), stats=self.cfg.get("stats"),
            device=self.cfg.get("device"), rounds=int(self.cfg["rounds"]),
            init=self.cfg["init"], thr=float(self.cfg["thr"]),
            min_on=int(self.cfg["min_on"]), min_off=int(self.cfg["min_off"]))
        # 自动触发 + 状态推送线程：构造时常驻。以前由 configure() 懒启动——
        # 页面不点复述就永远没有推送，echo 卡片会冻结在加载初值。空转成本只是
        # 每 0.2s 一次状态签名比对，有变化才经 SSE 推帧（页面不再轮询
        # /api/echo/state）。
        self._thread = threading.Thread(target=self._auto_loop, daemon=True,
                                        name="echo-auto")
        self._thread.start()

    # ---------------- 模型（懒加载，仿 VST） ----------------
    def ensure_model(self):
        self.infer.ensure_loaded_async()
        return self.infer.status()

    def model_status(self):
        st = self.infer.status()
        st["manage"] = "in-process"
        return st

    # ---------------- 开关 ----------------
    def configure(self, **kw):
        for k, v in kw.items():
            if v is None:
                continue
            if k == "enabled":
                self.enabled = bool(v)
            elif k == "auto":
                self.auto = bool(v)
            elif k in self.cfg:
                base = DEFAULTS[k]
                if isinstance(base, int):
                    self.cfg[k] = int(v)
                elif isinstance(base, float):
                    self.cfg[k] = float(v)
                else:
                    self.cfg[k] = v
        if self.enabled:
            # 仿 VST 懒加载：一开复述就后台加载模型（首次 ~10s，不阻塞 HTTP）
            self.ensure_model()
        else:
            self._last_use = time.monotonic()
        return self.state()

    def state(self, since_t=None):
        m = self.model_status()
        last = self.last
        if since_t is not None and last is not None \
                and float(last.get("t") or 0.0) <= float(since_t):
            # 页面已经见过这一次结果：整批预测不必反复重传
            last = {k: v for k, v in last.items() if k != "all_events"}
        return {"enabled": self.enabled, "auto": self.auto, "busy": self.busy,
                "count": self.count, "error": self.error,
                "active_request_id": (self._active_id if self.busy else None),
                "error_request_id": (self._err_req if self.error else None),
                "service_ok": bool(m.get("ready")),
                "service": {"starting": bool(m.get("starting")),
                            "error": m.get("error") or "",
                            "ckpt": m.get("ckpt") or "",
                            "device": m.get("device") or "",
                            "load_sec": m.get("load_sec"),
                            "last_ms": m.get("last_ms")},
                "model": m,
                "cfg": {k: self.cfg[k] for k in
                        ("seconds", "rounds", "init", "lead_ms", "tol_ms",
                         "max_notes", "auto_gap", "cooldown")},
                "last": last}

    def _push_state(self):
        """把复述状态广播给所有 SSE 订阅者（页面卡片/预测刷新用）。

        页面不再轮询 /api/echo/state：预测批（last.all_events）必须赶在回弹播放
        之前画到 MIDI 时间线右侧，轮询的 150ms 间隔会直接把"预测未播"误判
        做出来。广播失败不影响复述本身（下次签名变化还会推）。
        """
        try:
            self.engine._broadcast({"kind": "echo", "state": self.state()})  # noqa: SLF001
        except Exception as e:      # noqa: BLE001
            _perr("推送复述状态失败: %s: %s" % (type(e).__name__, e))

    @staticmethod
    def _state_sig(s):
        """状态签名：只有这些字段变化才值得推一帧（否则 _auto_loop 每 0.2s
        做一次全量 state() 序列化 + 广播，平白烧 CPU/GIL）。"""
        m = s.get("model") or {}
        last = s.get("last") or {}
        svc = s.get("service") or {}
        w = m.get("watch") or {}
        # 模型身份字段（epoch/ckpt_time/watch.reloads…）必须进签名：训练脚本热
        # 替换同一个 best.pt 时路径不变、ready 仍是 True，少了它们签名不变，
        # 状态帧推不出来，页面卡片会一直挂着旧模型的 epoch/时间戳
        return (s.get("enabled"), s.get("auto"), s.get("busy"),
                s.get("service_ok"), s.get("error"),
                s.get("active_request_id"), s.get("error_request_id"),
                svc.get("starting"), svc.get("error"), svc.get("ckpt"),
                m.get("ready"), m.get("error"), last.get("t"),
                m.get("epoch"), m.get("ckpt_time"), m.get("load_sec"),
                m.get("device"),
                w.get("reloads"), w.get("error"), w.get("loaded_mtime"))

    # ---------------- 播放 ----------------
    def _stop_play(self):
        """停掉正在播放的线程（join 有超时；迟醒的旧线程靠代次检查拦住）。"""
        self._cancel.set()
        th = self._play_thread
        if th is not None:
            th.join(timeout=0.3)
        self._play_thread = None

    def _alive(self, gen):
        """本轮播放是否还有效：没被 panic/停止，且没有被更新的播放取代。"""
        return not self._cancel.is_set() and self._play_gen == gen

    def _play(self, events, sr):
        """按事件时间重新弹一遍（port=PORT_ECHO 即 MIDI3，不计进 gap 的
        ground truth）。

        播放期间把引擎回写音频静音（set_echo_mute），否则模型下一轮会把自己
        上轮回弹的声音当输入再转写一遍，auto 模式下形成回声反馈。
        互斥用「代次」：join 有超时，迟醒的旧线程靠 _alive 保证不会再发声。
        """
        # 先升代次再停旧播放：旧线程哪怕正在 finally 里也会立刻失效，
        # 不会跟着 all_notes_off 把新一轮还要用的挂音杀掉的竞态
        self._play_gen += 1
        gen = self._play_gen
        self._stop_play()
        self._cancel.clear()
        notes = [e for e in events if e.get("status") == "note_on"]
        if len(notes) > int(self.cfg["max_notes"]):
            keep = {id(e) for e in notes[:int(self.cfg["max_notes"])]}
            events = [e for e in events
                      if e.get("status") != "note_on" or id(e) in keep]
        lead = float(self.cfg["lead_ms"]) / 1000.0
        t0 = time.monotonic() + lead
        self._play_t0 = t0          # 供 trigger() 换算成墙钟（页面 MIDI 时间线的预测基准）
        hold_max = float(self.cfg["seconds"])   # 一个复述窗内没有 off 就强释
        # 起音就登记（同步，不等播放线程）：游标过滤要据此放行"跨窗迟来的 off"
        for e in events:
            if e.get("status") == "note_on":
                self._echo_held[int(e["note"])] = time.monotonic()

        def run():
            try:
                try:
                    self.engine.set_echo_mute(True)
                except Exception as e:     # noqa: BLE001
                    _perr("set_echo_mute(True) 失败: %s: %s"
                          % (type(e).__name__, e))
                for e in events:
                    if not self._alive(gen):
                        break
                    due = t0 + float(e.get("t_sec", 0.0))
                    dt = due - time.monotonic()
                    if dt > 0:
                        time.sleep(dt)
                    if not self._alive(gen):
                        break
                    st = e.get("status")
                    if st == "note_on":
                        n = int(e["note"])
                        self._echo_held[n] = time.monotonic()   # 起音时刻起算
                        self.engine.note_on(n, int(e.get("velocity", 100)),
                                            port=PORT_ECHO)
                    elif st == "note_off":
                        n = int(e["note"])
                        self._echo_held.pop(n, None)
                        self.engine.note_off(n, port=PORT_ECHO)
                # 还挂着的音（本批没给 off）：等它真正的 off 在后续窗口出现
                # （游标过滤会为 _echo_held 里的音放行 off），不在这里擅自编
                # 一个 off——那会把"模型没预测止音"的缺陷盖掉。
                # 只有挂超一个复述窗还没有 off 的才强释，并打出来让人看见。
                stuck = []
                for n, t_start in list(self._echo_held.items()):
                    if not self._alive(gen):
                        break
                    dt = t_start + hold_max - time.monotonic()
                    while dt > 0 and self._alive(gen):
                        time.sleep(min(0.05, dt))
                        dt = t_start + hold_max - time.monotonic()
                    if self._alive(gen) and self._echo_held.get(n) == t_start:
                        self._echo_held.pop(n, None)
                        self.engine.note_off(n, port=PORT_ECHO)
                        stuck.append(n)
                if stuck:
                    _perr("复述强释 %d 个整窗没有 off 的音"
                          "（模型未预测止音，或用户仍按着）: %s"
                          % (len(stuck), sorted(stuck)))
            finally:
                try:
                    self.engine.set_echo_mute(False)
                except Exception as e:     # noqa: BLE001
                    _perr("set_echo_mute(False) 失败: %s: %s"
                          % (type(e).__name__, e))
                # 只有「真的被停」（panic：代次没变）才全歇。被新一轮播放取代时
                # （代次已变）不能 all_notes_off——那会杀掉还在合法等待跨窗
                # off 的挂音，声音归属权已经交给新一轮了。
                if self._cancel.is_set() and self._play_gen == gen:
                    try:
                        self.engine.all_notes_off(0)
                    except Exception as e:     # noqa: BLE001
                        _perr("播放结束 all_notes_off 失败: %s: %s"
                              % (type(e).__name__, e))

        th = threading.Thread(target=run, daemon=True, name="echo-play")
        self._play_thread = th
        th.start()
        return th

    # ---------------- gap ----------------
    def _gap(self, pred, user, sr, tol_ms=None):
        """pred: 模型事件（t_sec 相对音频起点）；user: 引擎记录的按键。

        note_on 的 P/R/F1 之外还算 off（止音）侧的 P/R/F1、时长 MAE，以及
        no_off（预测起了音却整窗没有止音的音数）——没有这些，"模型该 off
        不 off"的缺陷在线上完全看不见（on 侧 F1 再好也可能是常亮不灭）。
        """
        tol = float(tol_ms if tol_ms is not None else self.cfg["tol_ms"]) \
            * sr / 1000.0

        def match(pl, ul):
            """按 (时刻, 音高) 贪心就近匹配，返回 (tp, dts, pairs)。"""
            pl = sorted(pl)
            ul = sorted(ul)
            used = [False] * len(ul)
            tp, dts, pairs = 0, [], []
            for it in pl:
                best, bd = -1, tol + 1
                for i, u in enumerate(ul):
                    if used[i] or u[1] != it[1]:
                        continue
                    d = abs(u[0] - it[0])
                    if d < bd:
                        bd, best = d, i
                if best >= 0:
                    used[best] = True
                    tp += 1
                    dts.append(bd / sr * 1000.0)
                    pairs.append((it, ul[best]))
            return tp, dts, pairs
        p_on = [e for e in pred if e.get("status") == "note_on"]
        u_on = [e for e in user if e.get("on")]
        p = [(float(e.get("t_sec", 0.0)) * sr, int(e["note"]),
              int(e.get("velocity", 100))) for e in p_on]
        u = [(float(e["sample"]), int(e["note"]), int(e.get("velocity", 100)))
             for e in u_on]
        p.sort()
        u.sort()
        used = [False] * len(u)
        tp = 0
        dts = []
        vels = []
        for pt, pn, pv in p:
            best, bd = -1, tol + 1
            for i, (ut, un, uv) in enumerate(u):
                if used[i] or un != pn:
                    continue
                d = abs(ut - pt)
                if d < bd:
                    bd, best = d, i
            if best >= 0:
                used[best] = True
                tp += 1
                dts.append(bd / sr * 1000.0)
                vels.append(abs(pv - u[best][2]))
        prec = tp / len(p) if p else 0.0
        rec = tp / len(u) if u else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        # ---- off（止音）侧：模型 off 能力的直接度量 ----
        p_off = [(float(e.get("t_sec", 0.0)) * sr, int(e["note"]))
                 for e in pred if e.get("status") == "note_off"]
        u_off = [(float(e["sample"]), int(e["note"]))
                 for e in user if not e.get("on")]
        off_tp, off_dts, off_pairs = match(p_off, u_off)
        off_prec = off_tp / len(p_off) if p_off else 0.0
        off_rec = off_tp / len(u_off) if u_off else 0.0
        off_f1 = 2 * off_prec * off_rec / (off_prec + off_rec) \
            if (off_prec + off_rec) > 0 else 0.0
        # 时长 MAE：on、off 都匹配上的音，比较 (off - on) 的时长
        pon = {}
        for pt, pn, _pv in p:
            pon.setdefault(pn, []).append(pt)
        uon = {}
        for ut, un, _uv in u:
            uon.setdefault(un, []).append(ut)
        durs = []
        for (p_off_t, pn), (u_off_t, _un) in off_pairs:
            pons = [t for t in pon.get(pn, []) if t <= p_off_t]
            uons = [t for t in uon.get(pn, []) if t <= u_off_t]
            if pons and uons:
                durs.append(abs((p_off_t - max(pons))
                                - (u_off_t - max(uons))))
        # no_off：预测起了音、整窗却没有对应止音的音数（模型缺陷的直接计数）
        off_notes = {n for _t, n in p_off}
        no_off = sum(1 for _t, n, _v in p if n not in off_notes)
        return {"pred_notes": len(p), "gt_notes": len(u), "matched": tp,
                "precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(f1, 4),
                "dt_ms": round(float(np.mean(dts)), 1) if dts else None,
                "vel_mae": round(float(np.mean(vels)), 1) if vels else None,
                "off_f1": round(off_f1, 4),
                "off_recall": round(off_rec, 4),
                "off_dt_ms": round(float(np.mean(off_dts)), 1)
                if off_dts else None,
                "dur_mae_ms": round(float(np.mean(durs)) / sr * 1000.0, 1)
                if durs else None,
                "no_off": no_off}

    # ---------------- 主流程 ----------------
    def trigger(self, play=True, auto=False, request_id=None):
        """复述一次。request_id 供前端关联异步结果帧（推理中/完成/出错都带它）。

        auto=True 时是自动触发：出声前做最后一刻命中判定（推理期间用户又
        弹了/还按着 → 判定脱靶，取消回放）。手动触发不套这道闸——人就在
        手边，按没按着他自己清楚。"""
        if self.busy:
            return {"ok": False, "error": "上一次复述还没结束"}
        if self.engine.state != "running":
            return {"ok": False, "error": "音频未就绪（先连接设备/加载音源）"}
        self._last_use = time.monotonic()

        if not self.infer.ready:
            self.ensure_model()
            st = self.infer.status()
            if st.get("starting"):
                return {"ok": False, "starting": True,
                        "error": "模型加载中（首次约 10-30 秒）"}
            return {"ok": False,
                    "error": st.get("error") or "模型未就绪"}

        self.busy = True
        rid = request_id or uuid.uuid4().hex[:12]
        self._active_id = rid
        self._err_req = None
        # 推理中即时帧（带 active_request_id）：前端按 id 关联"推理中↔完成"，
        # 过期的推理中帧（id 已有结果）会被忽略——修掉快照/完成推送竞态
        self._push_state()
        t_start = time.monotonic()
        try:
            sec = float(self.cfg["seconds"])
            pcm, s0, sr = self.engine.echo_audio(sec)
            if pcm.size < sr * 0.5:
                self._err_req = rid
                return {"ok": False, "error": "音频不足 0.5 秒"}
            peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
            if peak < 1e-3:
                self._err_req = rid
                return {"ok": False, "error": "这段是静音（先弹几个音再复述）",
                        "peak": peak}

            js = self.infer.infer(pcm, sr)
            if not js.get("ok"):
                self.error = str(js.get("error"))
                self._err_req = rid
                return {"ok": False, "error": self.error}

            events = js.get("events") or []
            s1 = s0 + int(pcm.size)
            user = self.engine.echo_notes(s0, s1)
            gap = self._gap(events, user, sr)   # gap 仍按整窗算，评估口径不变
            new_events = []
            if play and events:
                # 游标：只播「已复述到的位置」之后的新起音。没有它时每次触发
                # 都把整个窗口重弹，auto 模式下历史音被反复播（"按三遍"）。
                # note_off 只随本批新起音放行（旧音的 off 重发是空操作，还可能
                # 误杀用户重弹的同名音）；批尾配对负责兜底补 off。
                cut = max(self._echoed_to, s0)
                new_events, on_keys = [], set()
                for e in events:
                    st = e.get("status")
                    if st == "note_on":
                        if s0 + float(e.get("t_sec", 0.0)) * sr >= cut:
                            new_events.append(e)
                            on_keys.add(int(e["note"]))
                    elif st == "note_off":
                        # 本批新起音的 off，或回声还挂着的音的 off（止音可能
                        # 迟到后续窗口：跨窗/用户后才松开）。后者放行，回声的
                        # 时长才等于模型/用户给出的真实时长，而不是被我们截断
                        if int(e["note"]) in on_keys \
                                or int(e["note"]) in self._echo_held:
                            new_events.append(e)
                    else:
                        new_events.append(e)           # cc 踏板原样
                if new_events:
                    # 命中判定（出声前最后一刻，auto 专属）：决策到出声之间
                    # 隔着推理+lead 的飞行时间，这期间用户又弹了/还按着的话，
                    # 就是"没击中敌人敌人却死了"——取消回放，游标不动，
                    # 下一轮把这段连同新输入一起重新复述。
                    if auto and (self.engine.user_notes_held()
                                 or self.engine.echo_notes(
                                     s1, int(self.engine._echo_samples))):
                        # 不写 self.error（sticky）：脱靶是正常竞态不是故障，
                        # 卡片不该停在"出错"；打服务端控制台留痕即可
                        _perr("命中判定脱靶：推理期间检测到新的按键，"
                              "已取消本次复述")
                        return {"ok": False, "cancelled": True,
                                "error": "推理期间检测到新的按键，已取消复述"}
                    self._play(new_events, sr)
            self._echoed_to = s1
            self.count += 1
            self._last_fire = time.monotonic()
            self.error = ""
            # 给页面 MIDI 时间线：回弹起点的墙钟时刻 + 整批预测。
            # 页面把 all_events（整批，不受回放游标过滤）按 play_t0 + t_sec 加
            # 显示偏移画到渲染位置右侧（"模型这批到底输出了什么"）；实际回弹
            # 的音由按键日志（port 3）随流画出，不再拆增量单独推一遍。
            play_t0 = None
            if self._play_t0 is not None:
                play_t0 = round(time.time() + (self._play_t0 - time.monotonic()), 3)
            self.last = {"ok": True, "t": round(time.time(), 2),
                         "request_id": rid,
                         "seconds": sec, "n_events": len(events),
                         "play_t0": play_t0,
                         "all_events": [{"status": e.get("status"),
                                        "note": int(e["note"]),
                                        "velocity": int(e.get("velocity", 100)),
                                        "t_sec": round(float(e.get("t_sec", 0.0)), 4)}
                                       for e in events
                                       if e.get("status") in ("note_on", "note_off")],
                         "infer_ms": js.get("latency_ms"),
                         "roundtrip_ms": round(
                             (time.monotonic() - t_start) * 1000.0, 1),
                         "gap": gap, "sr": sr, "peak": round(peak, 4),
                         "total_ms": round(
                             (time.monotonic() - t_start) * 1000.0, 1)}
            # 即时推送：预测批要赶在 lead_ms 后的回弹播放之前画到时间线右侧
            # （等 _auto_loop 的 0.2s 签名比对就晚了）
            self._push_state()
            # last 保留在状态里（不清空）：结果帧只推一次，前端若恰在此刻
            # 断线错过，0.2s 签名比对无变化就永远不会再推——状态卡会停在
            # "推理中…"。留着重连初值帧可恢复；页面按 last.t 去重，不会画两遍。
            return dict(self.last)
        except Exception as e:      # noqa: BLE001
            self.error = "%s: %s" % (type(e).__name__, e)
            self._err_req = rid
            _perr("trigger 异常: " + self.error)
            traceback.print_exc()
            return {"ok": False, "error": self.error}
        finally:
            self.busy = False
            self._active_id = None

    def panic(self):
        self._cancel.set()
        self._echo_held.clear()      # 全部息音，挂音状态一并作废
        try:
            self.engine.all_notes_off(0)
        except Exception as e:      # noqa: BLE001
            _perr("panic all_notes_off 失败: %s: %s" % (type(e).__name__, e))

    def soft_clean(self):
        """断开/会话回收时的软清理（引擎的 soft_clean 管不到这里的状态）：

        * 停掉正在回弹的线程（panic：代次失效，迟醒也不会再发声）；
        * 清掉预测批缓存 last（下一个连上来的页面初值帧不带旧结果）；
        * 清掉上一次的 error（旧页面的失败不该挂在状态卡上）。
        配置（enabled/auto/cfg）保留：刷新后的新页面会按原配置继续。
        """
        self.panic()
        self.last = None
        self.error = ""
        return {"ok": True}

    # ---------------- 自动模式 ----------------
    def _auto_should_fire(self, n0, sr, win):
        """auto 触发判定（抽成方法便于测试）：窗口里有「游标之后的新用户键」、
        且停手够 auto_gap 才触发。

        停手的口径（与页面监听区的冻结判定一致）：
          * 当前没有还按着的用户音——按住不放不算停手（音还在响）；
          * 最后一个音符事件（起音**或止音**）距今 >= auto_gap——松手后还要
            安静一小段才提交，而不是长按一松手立刻打过去。
        """
        user = self.engine.echo_notes(n0 - win, n0)
        if not user:
            return False
        last_ev = max(int(e["sample"]) for e in user)
        idle = (win - last_ev) / float(sr)
        if idle < float(self.cfg["auto_gap"]):
            return False
        if self.engine.user_notes_held():
            return False
        w0 = n0 - win
        return any((w0 + int(e["sample"])) >= self._echoed_to
                   for e in user if e.get("on"))

    def _auto_loop(self):
        sig = None
        while True:
            time.sleep(0.2)
            try:
                # 复述状态变化经 SSE 推送（页面不再轮询 /api/echo/state）：模型
                # 加载完成/出错、开关切换、忙碌变化都在 0.2s 内到达卡片。推理
                # 结果（last.t）另在 trigger() 里即时推过，这里兜底补推。
                s = self.state()
                cur = self._state_sig(s)
                if cur != sig:
                    sig = cur
                    self._push_state()
                if not self.enabled:
                    continue
                now = time.monotonic()
                if self.auto and not self.busy \
                        and now - self._last_fire >= float(self.cfg["cooldown"]):
                    if self.engine.state == "running":
                        n0 = int(self.engine._echo_samples)   # noqa: SLF001
                        sr = int(self.engine.sample_rate or 48000)
                        win = int(float(self.cfg["seconds"]) * sr)
                        if self._auto_should_fire(n0, sr, win):
                            self.trigger(play=True, auto=True)
            except Exception as e:      # noqa: BLE001
                self.error = "auto: %s: %s" % (type(e).__name__, e)
                _perr("auto 循环异常: " + self.error)
                traceback.print_exc()
