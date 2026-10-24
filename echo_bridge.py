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

import math

import numpy as np

from inference import PianoInference
from asio_engine import PORT_ECHO


def _perr(msg):
    """错误打到控制台：页面卡片上的错误会被下一次成功刷新掉，控制台能回看。"""
    print("[echo] %s" % msg, flush=True)

DEFAULTS = {
    "seconds": 5.0,           # REC窗（REC范围）= 模型输入窗；模型就绪前
                              # 的占位，_sync_seconds 就绪后按 ckpt 窗改写
    # rounds=1：真实数据实测，迭代去噪（>1 轮）会在已确定的音符上继续加正例，
    # 反而过触发/吃掉音符（帧 F1 0.746 -> 0.037，且各输入收敛到同一串音）
    "rounds": 1,
    "init": "zero",
    # 提交口径：pos=只提交正例（默认，负例不写进可见上下文）；
    # all=旧口径按 |p-0.5| 提交 0/1（"不管输入都吐同样内容"的成因）
    "commit": "pos",
    # None = 跟随 ckpt["thr_note"]（训练时在 val 上扫出来的最优判决阈值）；
    # 填数字则强制覆盖（自动 pos_weight 让概率压在 0.5，0.5 直出会大量误触发）
    "thr": None,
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
        # 最近几批结果（新的在前）。**一批 = 一次复述结果 = 一份独立状态**：
        # 页面卷帘上可能同时叠着两批（旧批还没滑出窗、新批已经到了），单一
        # last 槽只给"最新那批"，旧批的音符/播放进度/存档状态全丢——它们会
        # 落到新批头上（后批的音符被当成已播，前批的还在响）。
        self.batches = []
        self._batch_max = 8
        self._active_id = None    # 正在推理的请求 id（状态帧关联用）
        self._err_req = None      # 最近一次失败的请求 id（错误帧关联用）
        self.count = 0
        self.error = ""
        self._cancel = threading.Event()
        self._echoed_to = 0        # 已复述到的绝对采样点（游标，防重复播放）
        self._plays = {}          # 批次 id -> {"cancel": Event, "thread": Thread}
                                  # 每批自己一套播放状态：新批次**不打断**旧批次
        self._echo_held = {}       # 回声正按着的音 -> {"t": 起音时刻, "batch": 批次 id}
                                  # （跨窗放行 off 用；批次 id 记清是谁按着的）
        self._last_fire = 0.0
        self._last_use = 0.0
        self._thread = None
        self.infer = PianoInference(
            ckpt=self.cfg.get("ckpt"), stats=self.cfg.get("stats"),
            device=self.cfg.get("device"), rounds=int(self.cfg["rounds"]),
            init=self.cfg["init"],
            thr=(None if self.cfg.get("thr") is None
                 else float(self.cfg["thr"])),
            min_on=int(self.cfg["min_on"]), min_off=int(self.cfg["min_off"]),
            commit=self.cfg.get("commit") or "pos",
            on_rel=float(self.cfg.get("on_rel") or 0.6),
            off_rel=float(self.cfg.get("off_rel") or 0.0))
        # API 显式设过的REC窗（秒）；None = 没设过 -> 跟随模型整窗。
        # REC窗 = 模型输入窗（ckpt args.window × hop）：大小由模型定死，
        # 只能比它小（LLM 上下文同一个语义）。
        self._secs_user = None
        self._warned_no_window = False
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
            elif k == "seconds":
                # API 专用覆盖（页面不再发它）：只能比模型输入窗小，大了被裁。
                # 记住这个显式值，_sync_seconds 在它与模型窗之间取小。
                self._secs_user = float(v)
                self.cfg["seconds"] = self._clamp_seconds(float(v))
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

    # ---------------- REC窗 ↔ 模型训练窗 ----------------
    def _clamp_seconds(self, sec):
        """秒数裁剪到模型输入窗：模型输入帧数 × hop 折合秒数，向下截断到
        0.1s 粒度（512 帧 × 6ms = 3.072s → 3.0s，约 500 帧；256 帧 =
        1.536s → 1.5s，约 250 帧 —— 不把 0.5s 白扔成 1.0s）。
        模型输入大小定死，前端/API 只能比它小（LLM 上下文同一个语义）。
        模型没记录输入窗（旧 ckpt 无 args.window）时原样返回。"""
        mx = getattr(self.infer, "max_seconds", None)
        if mx:
            sec = min(sec, max(0.5, math.floor(mx * 10 + 1e-9) / 10.0))
        return sec

    def _sync_seconds(self):
        """REC窗 = 模型输入窗（_auto_loop 每 0.2s 巡检 + trigger 入口）。

        位置嵌入与因果注意力只在训练窗 [0, window) 内训过（bridge 默认
        window=512 帧）：5s 窗 @6ms ≈ 830 帧，超出的帧 pos_emb 是随机
        初始化、从未拿到梯度，纯分布外。所以REC窗没有"放大"的自由——
        没被 API 显式设过（_secs_user is None）时直接采纳模型整窗；设过
        则取小。前端REC框读 state().cfg.seconds（piano.html 的
        rollListenMs），卷帘长度是另一项纯视图设置，与此解耦。
        """
        mx = getattr(self.infer, "max_seconds", None)
        if not mx:
            if self.infer.ready and not self._warned_no_window:
                self._warned_no_window = True
                _perr("ckpt 没有记录训练窗（args.window），REC窗无法按模型"
                      "输入窗收拢：长窗可能走在位置嵌入分布外")
            return
        base = self._secs_user if self._secs_user is not None else mx
        target = self._clamp_seconds(base)
        if abs(target - float(self.cfg["seconds"])) > 1e-9:
            self.cfg["seconds"] = target
            try:
                self._push_state()
            except Exception as e:      # noqa: BLE001
                _perr("推送复述状态失败: %s: %s" % (type(e).__name__, e))

    def _eff_seconds(self):
        """实际REC秒数：cfg 值，但不超模型训练窗。防「模型刚就绪、
        _auto_loop 还没巡检到」这一拍用长窗去推理。"""
        return self._clamp_seconds(float(self.cfg["seconds"]))

    def state(self, since_t=None):
        m = self.model_status()
        last = self.last
        if last is not None:
            # 事件本体在 batches 里（每批一份），last 只留摘要——状态帧每 0.2s
            # 推一次，整批事件塞进来就是白烧带宽
            last = {k: v for k, v in last.items()
                    if k not in ("all_events", "_sent")}
        # 批次列表：页面要同时看几批（卷帘右半屏可能叠着两批）。事件本体
        # 只在"还没送出去"的那批里带——送过就不再重复（页面按 request_id
        # 去重，自己攒着这一份）。
        batches = []
        newest = self.batches[0] if self.batches else None
        for b in self.batches:
            e = {k: v for k, v in b.items()
                 if k not in ("all_events", "_sent")}
            seen = since_t is not None \
                and float(b.get("t") or 0.0) <= float(since_t)
            # 最新那批永远带着事件：页面重连时靠它把卷帘上的模型输出重建
            # 出来（旧实现靠 last.all_events 同理）。其余批次只在"还没送出"
            # 时带一次。
            if (not b.get("_sent") or b is newest) and not seen:
                e["all_events"] = b.get("all_events") or []
            batches.append(e)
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
                "cfg": {k: self.cfg.get(k) for k in
                        ("seconds", "rounds", "init", "commit", "thr", "lead_ms",
                         "tol_ms", "max_notes", "auto_gap", "cooldown")},
                "last": last,
                "batches": batches}

    def _push_state(self):
        """把复述状态广播给所有 SSE 订阅者（页面卡片/预测刷新用）。

        页面不再轮询 /api/echo/state：预测批（last.all_events）必须赶在回弹播放
        之前画到 MIDI 时间线右侧，轮询的 150ms 间隔会直接把"预测未播"误判
        做出来。广播失败不影响复述本身（下次签名变化还会推）。
        """
        try:
            self.engine._broadcast({"kind": "echo", "state": self.state()})  # noqa: SLF001
            # 送出去的批次不再重复带事件（帧小；页面按 request_id 去重）
            for b in self.batches:
                if not b.get("_sent"):
                    b["_sent"] = True
        except Exception as e:      # noqa: BLE001
            _perr("推送复述状态失败: %s: %s" % (type(e).__name__, e))

    @staticmethod
    def _state_sig(s):
        """状态签名：只有这些字段变化才值得推一帧（否则 _auto_loop 每 0.2s
        做一次全量 state() 序列化 + 广播，平白烧 CPU/GIL）。"""
        m = s.get("model") or {}
        last = s.get("last") or {}
        svc = s.get("service") or {}
        cfg = s.get("cfg") or {}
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
                cfg.get("seconds"),
                w.get("reloads"), w.get("error"), w.get("loaded_mtime"))

    # ---------------- 播放（每批一套） ----------------
    def _stop_play(self):
        """停掉所有正在播放的批次（panic 用）。

        停完顺手清掉"还按着的音"：模型挂着的音必须补 off，否则引擎里一直
        亮着、页面卷轴上留着无结尾的条。
        """
        self._cancel.set()
        for p in list(self._plays.values()):
            p["cancel"].set()
        for p in list(self._plays.values()):
            th = p.get("thread")
            if th is not None:
                th.join(timeout=0.3)
        self._plays.clear()

    def _play(self, events, sr, rid=None, t0=None):
        """按事件时间重新弹一遍（port=PORT_ECHO 即 MIDI3，不计进 gap 的
        ground truth）。

        **每批自己一套播放状态**（cancel + 线程），新批次**不打断**旧批次：
        以前"来一批就掐掉上一批"，上一批还没轮到的音就此永远不响。两批的
        输出允许盖在一起同时播——用户自己控制输入时机。

        排期基准 = now+lead（每批都一样，和第一批同一套逻辑）：整批输出
        从 now+lead 起按批内相对时序回弹。t0 由调用方算好传进来——**显示
        和发声必须是同一个基准**，页面上画的位置 = 实际发声的位置。
        返回 t0（单调钟），trigger() 换算成墙钟给页面画位置。

        播放期间把引擎回写音频静音（set_echo_mute），否则模型下一轮会把自己
        上轮回弹的声音当输入再转写一遍，auto 模式下形成回声反馈。
        """
        notes = [e for e in events if e.get("status") == "note_on"]
        if len(notes) > int(self.cfg["max_notes"]):
            keep = {id(e) for e in notes[:int(self.cfg["max_notes"])]}
            events = [e for e in events
                      if e.get("status") != "note_on" or id(e) in keep]
        self._cancel.clear()        # panic 之后又来一批：解除全局停止标记
        rid = rid or ("p" + uuid.uuid4().hex[:8])
        if t0 is None:
            t0 = time.monotonic() + float(self.cfg["lead_ms"]) / 1000.0
        hold_max = float(self.cfg["seconds"])   # 一个REC窗内没有 off 就强释
        cancel = threading.Event()
        # 起音就登记（同步，不等播放线程）：这一批挂着的音要记清是谁按着的，
        # 止音迟到（下一批才来）时按它放行
        for e in events:
            if e.get("status") == "note_on":
                self._echo_held[int(e["note"])] = {"t": time.monotonic(),
                                                  "batch": rid}

        def alive():
            """本批播放是否还有效：没被 panic/停止。"""
            return not cancel.is_set() and not self._cancel.is_set()

        def run():
            try:
                try:
                    self.engine.set_echo_mute(True)
                except Exception as e:     # noqa: BLE001
                    _perr("set_echo_mute(True) 失败: %s: %s"
                          % (type(e).__name__, e))
                for e in events:
                    if not alive():
                        break
                    due = t0 + float(e.get("t_sec", 0.0))
                    dt = due - time.monotonic()
                    while dt > 0 and alive():
                        # 分片睡：取消时能及时醒（一次睡到底的话 panic 要等
                        # 整段睡完才生效）
                        time.sleep(min(0.05, dt))
                        dt = due - time.monotonic()
                    if not alive():
                        break
                    st = e.get("status")
                    if st == "note_on":
                        n = int(e["note"])
                        self._echo_held[n] = {"t": time.monotonic(),
                                              "batch": rid}   # 起音时刻起算
                        self.engine.note_on(n, int(e.get("velocity", 100)),
                                            port=PORT_ECHO)
                    elif st == "note_off":
                        n = int(e["note"])
                        # 无条件摘掉：off 可能来自**下一批**（起音在上一批、
                        # 止音跨窗才到），这个音到这里就该结束
                        self._echo_held.pop(n, None)
                        self.engine.note_off(n, port=PORT_ECHO)
                # 还挂着的音（本批没给 off）：等它真正的 off 在后续窗口出现
                # （游标过滤会为 _echo_held 里的音放行 off），不在这里擅自编
                # 一个 off——那会把"模型没预测止音"的缺陷盖掉。
                # 只有挂超一个REC窗还没有 off 的才强释，并打出来让人看见。
                stuck = []
                for n, info in list(self._echo_held.items()):
                    if not alive():
                        break
                    t_start = float(info.get("t") or 0.0)
                    dt = t_start + hold_max - time.monotonic()
                    while dt > 0 and alive():
                        time.sleep(min(0.05, dt))
                        dt = t_start + hold_max - time.monotonic()
                    if alive() and \
                            self._echo_held.get(n, {}).get("t") == t_start:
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
                # 这里不做 all_notes_off：被 panic 掐掉时 panic() 自己会全歇；
                # 单批自然放完时更不能碰——会把用户正按着的音一起掐掉。
                self._plays.pop(rid, None)     # 放完就注销（别让 _plays 无限长）

        th = threading.Thread(target=run, daemon=True, name="echo-play")
        self._plays[rid] = {"cancel": cancel, "thread": th}
        th.start()
        return t0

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
    def trigger(self, play=True, auto=False, request_id=None,
                win_ms=None, end_ms=None):
        """复述一次。request_id 供前端关联异步结果帧（推理中/完成/出错都带它）。

        win_ms / end_ms：前端提交的「REC 窗实际捕获到的」这一段——
          win_ms = 监听窗宽（毫秒），end_ms = 窗口末尾距此刻多少毫秒。
          前端在监听窗冻结那一刻就知道这一句真正是哪段；由它提交，句边界
          才和页面看到的对得上（否则后端按自己的 cfg.seconds 取，两边窗口
          不同步，页面会判「本句未复述」）。None = 后端按自身配置取最近 N 秒。

        auto 参数保留（调用方与状态帧口径），但**不再做命中判定取消回放**：
        以前「推理期间用户又弹了就整批枪毙」，是因为没有混音台、两路声音搅
        在一起没法分开控制。现在混音台（每槽音量/静音 + 复述取音口径）能管
        这个，用户想各取所需自己调——回弹照常播，重叠也播。
        """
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
            self._sync_seconds()   # 模型就绪/热替换后把REC窗收进训练窗
            # 前端提交了实际窗口就用它（前后端句边界一致）；否则按自身配置
            if win_ms:
                sec = max(0.5, float(win_ms) / 1000.0)
                end_ago = max(0.0, float(end_ms or 0) / 1000.0)
            else:
                sec = self._eff_seconds()
                end_ago = 0.0
            pcm, s0, sr = self.engine.echo_audio(sec, end_ago=end_ago)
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
            # 一批 = 一个 pair：这一批输入（音频窗口）↔ 这一批输出（整窗转写）。
            # **每批独立，不去关心前面那些批次**：输出就是模型对这一段输入的
            # 完整转写，整批从 now+lead 起回弹、整块画在时间线右边——和第一
            # 批完全同一套逻辑。前面那批还在响就让它响（允许多批叠着同时播），
            # 用户自己控制输入时机。
            # 游标 _echoed_to 只管 auto 触发判定（游标之后有没有新的用户键），
            # 不再切分输出。
            t0 = time.monotonic() + float(self.cfg["lead_ms"]) / 1000.0
            play_t0 = round(time.time() + (t0 - time.monotonic()), 3)
            if play and events:
                # 这一批自己播：新批次不打断旧批次（见 _play）
                self._play(events, sr, rid, t0=t0)
            self._echoed_to = s1
            self.count += 1
            self._last_fire = time.monotonic()
            self.error = ""
            # 给页面 MIDI 时间线：**这一批**的时间基（墙钟）+ 它的完整输出。
            # 实际回弹的音由按键日志（port 3）随流画出，不再拆增量单独推一遍。
            # 一批 = 一份完整状态（自己的 play_t0 / 事件），进 batches；
            # last 只是最新那批的摘要（兼容旧字段）。
            # all_events = 这一批的输出（= 显示 = 存档 = 发声，四者同一把尺子）。
            batch = {"ok": True, "t": round(time.time(), 3),
                     "request_id": rid,
                     "seconds": sec, "n_events": len(events),
                     "play_t0": play_t0,
                     "n_played": sum(1 for e in events
                                     if e.get("status") == "note_on"),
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
            self.batches.insert(0, batch)
            del self.batches[self._batch_max:]
            self.last = batch
            # 即时推送：预测批要赶在 lead_ms 后的回弹播放之前画到时间线右侧
            # （等 _auto_loop 的 0.2s 签名比对就晚了）
            self._push_state()
            # last/batches 保留在状态里（不清空）：结果帧只推一次，前端若恰
            # 在此刻断线错过，0.2s 签名比对无变化就永远不会再推——状态卡会停
            # 在"推理中…"。留着重连初值帧可恢复；页面按 request_id 去重，不会
            # 画两遍。
            return dict(batch)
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
        self._stop_play()           # 停掉所有批次（每批一套播放状态）
        self._echo_held.clear()      # 全部息音，挂音状态一并作废
        try:
            self.engine.all_notes_off(0)
        except Exception as e:      # noqa: BLE001
            _perr("panic all_notes_off 失败: %s: %s" % (type(e).__name__, e))

    def soft_clean(self):
        """断开/会话回收时的软清理（引擎的 soft_clean 管不到这里的状态）：

        * 停掉正在回弹的批次（panic：代次失效，迟醒也不会再发声）；
        * 清掉预测批缓存（last / batches——下一个连上来的页面初值帧不带旧结果）；
        * 清掉上一次的 error（旧页面的失败不该挂在状态卡上）。
        配置（enabled/auto/cfg）保留：刷新后的新页面会按原配置继续。
        """
        self.panic()
        self.last = None
        self.batches = []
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
                self._sync_seconds()   # 模型就绪后把REC窗收进训练窗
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
