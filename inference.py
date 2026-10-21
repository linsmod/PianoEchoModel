# -*- coding: utf-8 -*-
"""
inference.py -- 复述推理（类，进程内直接调用，不再有 HTTP 服务包装）

用法：
    from inference import PianoInference
    eng = PianoInference("runs/stageB/prog_audio2/best.pt",
                         "dataset/ardour8/progressions/dataset_stats.json")
    eng.ensure_loaded_async()          # 后台加载（torch 冷启动 ~10s）
    while not eng.ready: ...           # 或直接 eng.load() 同步加载
    r = eng.infer(pcm_float32_mono, 48000)
    r["events"]  # [{t_sec,status,note,velocity} | {t_sec,status,controller,value}]

设计要点：
  * torch/infer_stageB 都是**延迟导入**：server 在不带 torch 的 Python（3.13）里
    也能 import 本模块，只是 status() 里 available=False 并给出原因。
  * 推理串行（一把锁）：同一张 GPU 上并发推理只会互相拖慢，而且 ASIO 回调线程
    才是延迟敏感方。
  * 加载走后台线程：页面点「复述」时不会卡住 HTTP 请求。
"""
import os
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
HOP_MS = 5.0


class PianoInference(object):
    def __init__(self, ckpt=None, stats=None, device=None, rounds=6, init="aux",
                 thr=0.5, min_on=6, min_off=3):
        self.ckpt = ckpt or os.path.join(
            "runs", "stageB", "prog_audio2", "best.pt")
        self.stats = stats or os.path.join(
            "dataset", "ardour8", "progressions", "dataset_stats.json")
        self.device = device
        self.rounds = int(rounds)
        self.init = init
        self.thr = float(thr)
        self.min_on = int(min_on)
        self.min_off = int(min_off)

        self.model = None
        self._torch = None
        self._denoise = None
        self._frames_to_events = None
        self._stats = None
        self._lock = threading.Lock()
        self._load_lock = threading.Lock()
        self._thread = None
        self.starting = False
        self.error = ""
        self.loaded_at = 0.0
        self.load_sec = 0.0
        self.n_infer = 0
        self.last_ms = None

    # ---------------- 状态 ----------------
    @property
    def ready(self):
        return self.model is not None

    def status(self):
        return {"ready": self.ready, "starting": self.starting,
                "error": self.error,
                "ckpt": os.path.relpath(self._abs(self.ckpt), HERE)
                if self.ckpt else "",
                "device": self.device or "", "rounds": self.rounds,
                "n_infer": self.n_infer, "last_ms": self.last_ms,
                "load_sec": round(self.load_sec, 1)}

    @staticmethod
    def _abs(p):
        return p if os.path.isabs(p) else os.path.join(HERE, p)

    # ---------------- 加载 ----------------
    def ensure_loaded_async(self):
        """后台加载（幂等）。已在加载/已就绪直接返回。"""
        if self.ready or self.starting:
            return
        with self._load_lock:
            if self.ready or self.starting:
                return
            self.starting = True
        self._thread = threading.Thread(target=self._load_safe, daemon=True,
                                        name="inference-load")
        self._thread.start()

    def _load_safe(self):
        try:
            self.load()
        except Exception as e:      # noqa: BLE001
            if not self.error:      # load() 里已有更具体的原因（如缺 torch）就保留
                self.error = "%s: %s" % (type(e).__name__, e)
            print("[inference] 加载失败: %s" % self.error, flush=True)
        finally:
            self.starting = False

    def load(self):
        """同步加载模型（幂等）。返回 self。"""
        if self.ready:
            return self
        t0 = time.time()
        try:
            import torch
            from infer_stageB import denoise, frames_to_events, load_ckpt
        except Exception as e:      # noqa: BLE001
            self.error = ("当前 Python 没有 torch（server 请用 H:\\Python\\Python310\\"
                          "python.exe 启动）: %s" % e)
            raise
        ckpt_path = self._abs(self.ckpt)
        stats_path = self._abs(self.stats)
        if not os.path.exists(ckpt_path):
            self.error = "ckpt 不存在: %s" % ckpt_path
            raise FileNotFoundError(self.error)
        with open(stats_path, encoding="utf-8") as f:
            import json
            st = json.load(f)
        self._stats = {
            "mel_mean": np.asarray(st["mel_in_mean"], np.float32),
            "mel_std": np.asarray(st["mel_in_std"], np.float32),
            "cqt_mean": np.asarray(st["cqt_in_mean"], np.float32),
            "cqt_std": np.asarray(st["cqt_in_std"], np.float32),
        }
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, ck = load_ckpt(ckpt_path, dev)
        model.eval()
        self._torch, self.model, self.device = torch, model, dev
        self._denoise, self._frames_to_events = denoise, frames_to_events
        self.load_sec = time.time() - t0
        self.loaded_at = time.time()
        self.error = ""
        print("[inference] 模型就绪 ep=%s device=%s %.1fs"
              % (ck.get("epoch"), dev, self.load_sec), flush=True)
        return self

    # ---------------- 推理 ----------------
    def _features(self, pcm, sr):
        from audio_feats import audio_features
        mel, cqt = audio_features(pcm, sr, hop_ms=HOP_MS)
        st = self._stats
        mel = (mel - st["mel_mean"]) / (st["mel_std"] + 1e-6)
        cqt = (cqt - st["cqt_mean"]) / (st["cqt_std"] + 1e-6)
        feats = np.concatenate([mel, cqt], axis=1).astype(np.float32)
        return self._torch.from_numpy(feats)[None].to(self.device)

    def infer(self, pcm, sr=48000, rounds=None, init=None, thr=None,
              min_on=None, min_off=None):
        """波形 -> MIDI 事件。返回 {ok, events, latency_ms, frames, ...}。"""
        if not self.ready:
            return {"ok": False, "error": self.error or "模型未加载"}
        pcm = np.asarray(pcm, dtype=np.float32).ravel()
        if pcm.size < int(0.3 * sr):
            return {"ok": False, "error": "音频太短"}
        t0 = time.time()
        with self._lock:            # 串行推理
            torch = self._torch
            with torch.no_grad():
                audio = self._features(pcm, sr)
                note, onset, vel, pedal = self._denoise(
                    self.model, audio, int(audio.shape[1]),
                    rounds=int(self.rounds if rounds is None else rounds),
                    thr_note=float(self.thr if thr is None else thr),
                    init=init or self.init, thr_init=0.5, B=1)
                nb = note[0].cpu().numpy() > 0.5
                evs = self._frames_to_events(
                    nb, onset[0].cpu().numpy() > 0.5, vel[0].cpu().numpy(),
                    pedal[0].cpu().numpy(), hop_ms=HOP_MS, smooth=3,
                    min_on=int(self.min_on if min_on is None else min_on),
                    min_off=int(self.min_off if min_off is None else min_off))
        out = []
        for e in evs:
            st = e["status"]
            if st == "note_on":
                out.append({"t_sec": e["t_sec"], "status": st,
                            "note": e["note"],
                            "velocity": e.get("velocity", 100)})
            elif st == "note_off":
                out.append({"t_sec": e["t_sec"], "status": st,
                            "note": e["note"]})
            elif st == "cc":
                out.append({"t_sec": e["t_sec"], "status": st,
                            "controller": e.get("controller", 64),
                            "value": e.get("value", 0)})
        self.n_infer += 1
        self.last_ms = round((time.time() - t0) * 1000.0, 1)
        return {"ok": True, "events": out, "frames": int(audio.shape[1]),
                "n_events": len(out), "latency_ms": self.last_ms}

    def unload(self):
        """卸载模型、释放显存（仿 VST 的卸载；下次用时再懒加载）。"""
        with self._lock:
            self.model = None
            self._denoise = None
            self._frames_to_events = None
            self._stats = None
            torch = self._torch
            self._torch = None
        if torch is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:      # noqa: BLE001
                pass
        self.loaded_at = 0.0
        return self.status()

    def warmup(self):
        """跑一次短推理，把 CUDA kernel 预热（否则第一次真复述会多几百毫秒）。"""
        if not self.ready:
            return None
        try:
            return self.infer(np.zeros(int(0.5 * 48000), np.float32), 48000,
                              rounds=2)
        except Exception as e:      # noqa: BLE001
            self.error = "预热失败: %s" % e
            return None
