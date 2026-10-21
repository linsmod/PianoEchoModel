# -*- coding: utf-8 -*-
"""
echo_bridge.py -- 复述（echo）桥：模型直接跑在 server 进程里（无 HTTP 包装）

链路：
  1. 引擎音频回调把「插件输出」写进环形缓冲（就是用户弹出来的声音）；
  2. 复述时取最近 N 秒 -> PianoInference.infer()（inference.py，进程内，torch 延迟加载）；
  3. 按事件时间把 MIDI 经 engine.note_on/note_off(src="echo") 弹回来；
  4. 用引擎的按键日志（src="user"）当 ground truth，算 gap：
     note F1 / 起音 F1（同一口径）/ 力度 MAE / 起音时延。

触发：
  * 手动：POST /api/echo/trigger
  * 自动：打开 auto 后，检测到「刚弹过、且停了 ~0.7s」就自动复述一次
"""
import threading
import time

import numpy as np

from inference import PianoInference

DEFAULTS = {
    "seconds": 5.0,
    "rounds": 6,
    "init": "aux",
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
        self.count = 0
        self.error = ""
        self._cancel = threading.Event()
        self._last_fire = 0.0
        self._last_use = 0.0
        self._thread = None
        self.infer = PianoInference(
            ckpt=self.cfg.get("ckpt"), stats=self.cfg.get("stats"),
            device=self.cfg.get("device"), rounds=int(self.cfg["rounds"]),
            init=self.cfg["init"], thr=float(self.cfg["thr"]),
            min_on=int(self.cfg["min_on"]), min_off=int(self.cfg["min_off"]))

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
        if self._thread is None:
            self._thread = threading.Thread(target=self._auto_loop, daemon=True,
                                            name="echo-auto")
            self._thread.start()
        return self.state()

    def state(self):
        m = self.model_status()
        return {"enabled": self.enabled, "auto": self.auto, "busy": self.busy,
                "count": self.count, "error": self.error,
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
                         "max_notes")},
                "last": self.last}

    # ---------------- 播放 ----------------
    def _play(self, events, sr):
        """按事件时间重新弹一遍（src='echo'，不计进 gap 的 ground truth）。"""
        self._cancel.clear()
        notes = [e for e in events if e.get("status") == "note_on"]
        if len(notes) > int(self.cfg["max_notes"]):
            keep = {id(e) for e in notes[:int(self.cfg["max_notes"])]}
            events = [e for e in events
                      if e.get("status") != "note_on" or id(e) in keep]
        lead = float(self.cfg["lead_ms"]) / 1000.0
        t0 = time.monotonic() + lead

        def run():
            try:
                for e in events:
                    if self._cancel.is_set():
                        break
                    due = t0 + float(e.get("t_sec", 0.0))
                    dt = due - time.monotonic()
                    if dt > 0:
                        time.sleep(dt)
                    if self._cancel.is_set():
                        break
                    st = e.get("status")
                    if st == "note_on":
                        self.engine.note_on(int(e["note"]),
                                            int(e.get("velocity", 100)),
                                            src="echo")
                    elif st == "note_off":
                        self.engine.note_off(int(e["note"]), src="echo")
            finally:
                if self._cancel.is_set():
                    try:
                        self.engine.all_notes_off(0)
                    except Exception:     # noqa: BLE001
                        pass

        th = threading.Thread(target=run, daemon=True, name="echo-play")
        th.start()
        return th

    # ---------------- gap ----------------
    def _gap(self, pred, user, sr, tol_ms=None):
        """pred: 模型事件（t_sec 相对音频起点）；user: 引擎记录的按键。"""
        tol = float(tol_ms if tol_ms is not None else self.cfg["tol_ms"]) \
            * sr / 1000.0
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
        return {"pred_notes": len(p), "gt_notes": len(u), "matched": tp,
                "precision": round(prec, 4), "recall": round(rec, 4),
                "f1": round(f1, 4),
                "dt_ms": round(float(np.mean(dts)), 1) if dts else None,
                "vel_mae": round(float(np.mean(vels)), 1) if vels else None}

    # ---------------- 主流程 ----------------
    def trigger(self, play=True):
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
        t_start = time.monotonic()
        try:
            sec = float(self.cfg["seconds"])
            pcm, s0, sr = self.engine.echo_audio(sec)
            if pcm.size < sr * 0.5:
                return {"ok": False, "error": "音频不足 0.5 秒"}
            peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
            if peak < 1e-3:
                return {"ok": False, "error": "这段是静音（先弹几个音再复述）",
                        "peak": peak}

            js = self.infer.infer(pcm, sr)
            if not js.get("ok"):
                self.error = str(js.get("error"))
                return {"ok": False, "error": self.error}

            events = js.get("events") or []
            s1 = s0 + int(pcm.size)
            user = self.engine.echo_notes(s0, s1, src="user")
            gap = self._gap(events, user, sr)
            if play and events:
                self._play(events, sr)
            self.count += 1
            self._last_fire = time.monotonic()
            self.error = ""
            self.last = {"ok": True, "t": round(time.time(), 2),
                         "seconds": sec, "n_events": len(events),
                         "infer_ms": js.get("latency_ms"),
                         "roundtrip_ms": round(
                             (time.monotonic() - t_start) * 1000.0, 1),
                         "gap": gap, "sr": sr, "peak": round(peak, 4),
                         "total_ms": round(
                             (time.monotonic() - t_start) * 1000.0, 1)}
            return self.last
        except Exception as e:      # noqa: BLE001
            self.error = "%s: %s" % (type(e).__name__, e)
            return {"ok": False, "error": self.error}
        finally:
            self.busy = False

    def panic(self):
        self._cancel.set()
        try:
            self.engine.all_notes_off(0)
        except Exception:      # noqa: BLE001
            pass

    # ---------------- 自动模式 ----------------
    def _auto_loop(self):
        while True:
            time.sleep(0.2)
            try:
                if not self.enabled:
                    continue
                now = time.monotonic()
                if self.auto and not self.busy \
                        and now - self._last_fire >= float(self.cfg["cooldown"]):
                    if self.engine.state == "running":
                        n0 = int(self.engine._echo_samples)   # noqa: SLF001
                        sr = int(self.engine.sample_rate or 48000)
                        win = int(float(self.cfg["seconds"]) * sr)
                        user = self.engine.echo_notes(n0 - win, n0, src="user")
                        if user:
                            last_on = max(e["sample"] for e in user
                                          if e.get("on"))
                            idle = (win - last_on) / float(sr)
                            if idle >= float(self.cfg["auto_gap"]):
                                self.trigger(play=True)
            except Exception as e:      # noqa: BLE001
                self.error = "auto: %s" % e
