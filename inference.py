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

from pk_contract import HOP_MS as _PK_HOP_MS, load_profile  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# hop 兜底常量 = pk_contract.HOP_MS（6ms）：只在 ckpt 契约没记 hop 时用
# （R20/G13：旧 5.0 常量与现行 6ms 管线冲突，已废除）
HOP_MS = _PK_HOP_MS
# 模型输入的采样率口径 = 训练数据的渲染 sr：全部造数/渲染链路固定 48k
# （gen_scale_dataset.py SR / render_to_pack / gain_config.json sample_rate）。
# 线上引擎的 sr 跟着 ASIO 驱动走——切驱动可能 48000 -> 44100（ASIO4ALL 等）。
# mel/CQT 的 bin 频率 = arange*sr/n_fft，拿口径外的 sr 直接提特征 = 频率轴
# 整体错位（44100 比 48000 低 ~8.5%），模型会全军覆没（F1 0.00、0 音）。
# infer 收到口径外的 sr 时先重采样到这个口径再提特征；新 ckpt 契约可带
# audio_sr 覆盖（旧契约没有该键，按 48k 兜底）。
_TRAIN_AUDIO_SR = 48000
_PROFILE = load_profile()      # R22：解码默认值单一来源（decode_profile.json）


class PianoInference(object):
    def __init__(self, ckpt=None, stats=None, device=None, rounds=None,
                 init=None, thr=None, min_on=None, min_off=None, hop_ms=None,
                 chunk=1024, commit=None, agg_win=None, on_rel=None,
                 off_rel=None, off_from=None, thr_close=None):
        # 解码默认值 = decode_profile.json（R22）：线上 echo_bridge、离线
        # eval、CLI 三处同一份；调用方显式传参才覆盖
        self.ckpt = ckpt or os.path.join(
            "runs", "stageB", "prog_audio2", "best.pt")
        self.stats = stats or os.path.join(
            "dataset", "ardour8", "progressions", "dataset_stats.json")
        self.device = device
        # rounds=1 + commit="pos"（2026-10-24 实测）：迭代去噪里"先提交负例"
        # 会把可见上下文变成一片静音，模型据此把后面的音符也判静音，
        # 不同输入最终收敛到同一串音（真实模型帧 F1 0.746 -> 0.037）。
        self.rounds = int(_PROFILE.get("rounds", 1)
                          if rounds is None else rounds)
        self.init = _PROFILE.get("init", "zero") if init is None else init
        self.commit = (_PROFILE.get("commit", "pos")
                       if commit is None else commit)
        # hybrid 解码（2026-10-24 对照实验）：>0 时 note 概率先乘滑窗聚合先验
        # 再过阈值——on/off 仍走边沿 + thr 校准，不增加前向轮数。0=关闭。
        self.agg_win = int(_PROFILE.get("agg_win", 0)
                           if agg_win is None else agg_win)
        # onset 回溯吸附（迟滞双阈值）：>0 时每个上升沿向前回溯到第一个
        # p >= thr*on_rel 的帧，抵消高判决阈值造成的起音滞后。0=关闭。
        self.on_rel = float(_PROFILE.get("on_rel", 0.0)
                            if on_rel is None else on_rel)
        # off 侧对称回溯：下降沿回溯到第一个 p <= thr*off_rel 之后的帧。
        self.off_rel = float(_PROFILE.get("off_rel", 0.0)
                             if off_rel is None else off_rel)
        # 判决阈值：显式给了就用它；否则跟随 ckpt["thr_note"]（训练时在
        # calib 上扫出来的最优阈值，R14/R16）。自动 pos_weight 让正例概率
        # 压在 ~0.5 附近，0.5 直出会大量误触发（事件 F1 0.65 vs 0.9 的 0.97）。
        self._thr_user = None if thr is None else float(thr)
        self.thr = 0.5 if self._thr_user is None else self._thr_user
        self.min_on = int(_PROFILE.get("min_on", 6)
                          if min_on is None else min_on)
        self.min_off = int(_PROFILE.get("min_off", 3)
                           if min_off is None else min_off)
        # off 时刻来源：edge=note 下降沿（现行）| dur=时长头派生（旧口径）。
        # 显式接线（此前只吃 frames_to_events 的函数默认值，profile 改了
        # 也不会生效）
        self.off_from = (_PROFILE.get("off_from", "edge")
                         if off_from is None else off_from)
        # S1 close 头判决阈值（off_from="close" 时用）：close 头 pos_weight
        # 闭式自动把正例概率压在 ~0.5（同 note 口径），0.5 判决。
        self.thr_close = 0.5 if thr_close is None else float(thr_close)
        # 特征/事件换算的 hop：显式传入 > ckpt 契约 > 模块常量（5ms 旧管线）
        self._hop_override = float(hop_ms) if hop_ms else None
        self.hop_ms = self._hop_override or HOP_MS
        # 输入采样率口径：默认 48k，加载后跟随 ckpt 契约（audio_sr，可无）
        self.audio_sr = _TRAIN_AUDIO_SR
        # 去噪分块帧数：长片段按块跑再拼接（与 infer_stageB.run 同口径）。
        # 作用：① 注意力显存 ② 任何块都 < pos_emb 上限(4096)，不触发补零退化
        # ③ 块长接近训练窗(512)的整数倍，条件更贴近训练分布
        self.chunk = int(chunk)

        self.model = None
        self.max_frames = None       # 训练窗帧数（ckpt args.window，就绪后可知）
        self.max_seconds = None      # 训练窗折合秒数：推理序列超过即分布外
                                     # （位置嵌入/注意力只在 [0,window) 内训过）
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
        self._loaded_sig = None      # 当前在用模型的 (mtime,size) 签名
        self.ckpt_time = None        # 在用模型的 ckpt 文件时间戳（秒）
        self.epoch = None            # 在用模型的训练 epoch（ckpt 里记录的）
        self._reloading = False
        self.compat = None           # 最近一次校验结果（ckpt 契约）
        self.contract_md5 = None     # 在用模型的契约 md5（评测 json 用）
        self._watch = None
        self._watch_thread = None

    # ---------------- 状态 ----------------
    @property
    def ready(self):
        return self.model is not None

    def status(self):
        return {"ready": self.ready, "starting": self.starting,
                "error": self.error,
                "ckpt": os.path.relpath(self._abs(self.ckpt),
                                        HERE).replace(os.sep, "/")
                if self.ckpt else "",
                "device": self.device or "", "rounds": self.rounds,
                "thr": self.thr, "commit": self.commit,
                "n_infer": self.n_infer, "last_ms": self.last_ms,
                "load_sec": round(self.load_sec, 1),
                "ckpt_time": self.ckpt_time,
                "epoch": self.epoch,
                "hop_ms": self.hop_ms,
                "audio_sr": self.audio_sr,
                "max_frames": self.max_frames,
                "max_seconds": (round(self.max_seconds, 3)
                                if self.max_seconds else None),
                "compat": self.compat,
                "watch": self.watch_status()}

    @staticmethod
    def _abs(p):
        return p if os.path.isabs(p) else os.path.join(HERE, p)

    def _stats_for(self, ckpt_path=None):
        """该 ckpt 用哪份归一化统计：ckpt 旁边的 dataset_stats.json 优先
        （训练时拷贝进去，归一化口径与 ckpt 绑定），没有才退回全局默认。
        多数据根（不同 stats）的模型要在页面上共存切换，就必须按 ckpt 取。"""
        ckpt_path = ckpt_path or self._abs(self.ckpt)
        adj = os.path.join(os.path.dirname(ckpt_path), "dataset_stats.json")
        return adj if os.path.exists(adj) else self._abs(self.stats)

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

    def _build(self):
        """读盘 + 构造模型，**不改动 self 的在用状态**（热替换用）。"""
        t0 = time.time()
        try:
            import torch
            from infer_stageB import denoise, frames_to_events
        except Exception as e:      # noqa: BLE001
            self.error = ("当前 Python 没有 torch（server 请用 H:\\Python\\Python310\\"
                          "python.exe 启动）: %s" % e)
            raise
        ckpt_path = self._abs(self.ckpt)
        stats_path = self._stats_for(ckpt_path)
        if not os.path.exists(ckpt_path):
            self.error = "ckpt 不存在: %s" % ckpt_path
            raise FileNotFoundError(self.error)
        import json
        with open(stats_path, encoding="utf-8") as f:
            st = json.load(f)
        stats = {
            "mel_mean": np.asarray(st["mel_in_mean"], np.float32),
            "mel_std": np.asarray(st["mel_in_std"], np.float32),
            "cqt_mean": np.asarray(st["cqt_in_mean"], np.float32),
            "cqt_std": np.asarray(st["cqt_in_std"], np.float32),
        }
        # 先读契约再建模型：架构/阶段/统计口径对不上就不加载（保留旧模型）
        from ckpt_meta import verify
        ck_cpu = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        compat = verify(ck_cpu, stats_path=stats_path, expect_stage="B")
        self.compat = compat
        if not compat["ok"]:
            raise RuntimeError("模型不兼容：\n  - " + "\n  - ".join(compat["errors"]))
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        from model import build_model
        model = build_model(ck_cpu.get("preset", "mid"),
                            **(ck_cpu.get("model_cfg") or {})).to(dev)
        model.load_state_dict(ck_cpu["model"])
        model.eval()
        ep = ck_cpu.get("epoch")
        hop = float((ck_cpu.get("contract") or {}).get("hop_ms") or 0) or None
        # 输入采样率口径：契约记了 audio_sr 就用它；旧契约没有（训练数据
        # 全部 48k 渲染）按 _TRAIN_AUDIO_SR 兜底
        audio_sr = int((ck_cpu.get("contract") or {}).get("audio_sr") or 0) \
            or _TRAIN_AUDIO_SR
        # 训练窗（ckpt args.window）：位置嵌入与因果注意力只在 [0, window) 内
        # 训过，推理序列超过它就是分布外（pos_emb[window:] 是随机初始化、
        # 从未拿到梯度）。按 ckpt 的 hop 折算秒数；hop 缺失（旧 ckpt）时按
        # 当前 hop 口径折算。契约里没有 window，只在 args 里。
        _win = (ck_cpu.get("args") or {}).get("window")
        max_frames = int(_win) if _win else None
        max_seconds = (max_frames * (hop or self.hop_ms) / 1000.0
                       if max_frames else None)
        thr_note = ck_cpu.get("thr_note")
        # 契约 md5（评测 json 的 ckpt 块用）：契约内容变一改就换指纹
        from pk_contract import text_md5
        con_md5 = text_md5(json.dumps(ck_cpu.get("contract") or {},
                                      sort_keys=True, ensure_ascii=False))
        del ck_cpu
        return {"torch": torch, "model": model, "device": dev,
                "denoise": denoise, "frames_to_events": frames_to_events,
                "stats": stats, "sec": time.time() - t0, "epoch": ep,
                "hop_ms": hop, "audio_sr": audio_sr,
                "max_frames": max_frames,
                "max_seconds": max_seconds, "thr_note": thr_note,
                "contract_md5": con_md5}

    def _swap(self, new):
        """把新模型换上去（锁内）：正在跑的推理用旧模型跑完，之后的请求用新的。"""
        old = self.model
        with self._lock:
            self._torch = new["torch"]
            self.model = new["model"]
            self.device = new["device"]
            self._denoise = new["denoise"]
            self._frames_to_events = new["frames_to_events"]
            self._stats = new["stats"]
            self.load_sec = new["sec"]
            self.loaded_at = time.time()
            self.error = ""
            self._loaded_sig = self._file_sig()
            self.epoch = new["epoch"]
            self.contract_md5 = new.get("contract_md5")
            self.max_frames = new.get("max_frames")
            self.max_seconds = new.get("max_seconds")
            # 去噪分块也收进训练窗：块内位置 0..window-1 才全在训练分布内
            # （旧 chunk=1024 > 512 训练窗时，块内后半段的位置嵌入没训过；
            # 块长=训练窗时每块就是一个完整的训练条件）
            mf = self.max_frames
            if mf:
                self.chunk = min(self.chunk, int(mf))
            if self._hop_override is None:      # hop 跟随 ckpt 契约自适应
                self.hop_ms = float(new.get("hop_ms") or HOP_MS)
            self.audio_sr = int(new.get("audio_sr") or _TRAIN_AUDIO_SR)
            if self._thr_user is None:          # 阈值跟随 ckpt（val 扫出来的）
                self.thr = float(new.get("thr_note") or 0.5)
            try:
                mt = self._loaded_sig[0]
                self.ckpt_time = (mt[0] / 1e9) if mt else None
            except Exception:       # noqa: BLE001
                self.ckpt_time = None
            if self._watch is not None:      # 任何加载都算一次，避免紧接着重建
                self._watch["last_load"] = time.time()
        if old is not None:
            del old
            try:
                new["torch"].cuda.empty_cache()
            except Exception:       # noqa: BLE001
                pass
            print("[inference] 模型已热替换 ep=%s device=%s %.1fs"
                  % (new["epoch"], new["device"], new["sec"]), flush=True)
        else:
            print("[inference] 模型就绪 ep=%s device=%s %.1fs"
                  % (new["epoch"], new["device"], new["sec"]), flush=True)

    def load(self):
        """同步加载模型（幂等）。返回 self。"""
        if self.ready:
            return self
        self._swap(self._build())
        return self

    # ---------------- 切换 ckpt（前端「选择模型」） ----------------
    def set_ckpt(self, path):
        """换一个 ckpt 文件（stats 不变），立刻后台重建并热替换。

        切换前先在 CPU 上读契约校验：架构/阶段/归一化口径不合就直接拒绝，
        **不改动当前在用的模型**（避免切到一个跑不起来的 pt）。
        """
        if not path:
            return {"ok": False, "error": "空路径"}
        p = self._abs(path)
        if not os.path.exists(p):
            return {"ok": False, "error": "ckpt 不存在: %s" % path}
        if not os.path.isfile(p):
            return {"ok": False, "error": "不是文件: %s" % path}
        try:
            import torch
            from ckpt_meta import verify
            ck = torch.load(p, map_location="cpu", weights_only=False)
            v = verify(ck, stats_path=self._stats_for(p), expect_stage="B")
            del ck
        except Exception as e:      # noqa: BLE001
            return {"ok": False, "error": "读取失败: %s: %s" % (type(e).__name__, e)}
        if not v["ok"]:
            return {"ok": False, "compat": v,
                    "error": "模型不兼容：\n  - " + "\n  - ".join(v["errors"])}
        self.ckpt = os.path.relpath(p, HERE).replace(os.sep, "/")
        self._loaded_sig = None
        self.reload_async()
        return {"ok": True, "ckpt": self.ckpt, "compat": v}

    def reload_async(self):
        """后台重建 + 热替换（同一时间只跑一个）。"""
        if getattr(self, "_reloading", False):
            return False
        self._reloading = True

        def run():
            try:
                with self._load_lock:
                    self._swap(self._build())
                if self._watch is not None:
                    self._watch["reloads"] += 1
                    self._watch["error"] = ""
                    self._watch["failed_sig"] = None
            except Exception as e:      # noqa: BLE001
                self.error = "%s: %s" % (type(e).__name__, e)
                if self._watch is not None:
                    self._watch["error"] = self.error
                print("[inference] 切换模型失败（继续用旧模型）: %s"
                      % self.error, flush=True)
            finally:
                self._reloading = False

        threading.Thread(target=run, daemon=True, name="inference-reload").start()
        return True

    # ---------------- 监听 ckpt：训练一结束就无感换成新模型 ----------------
    def _file_sig(self):
        """(ckpt mtime_ns, size, stats mtime_ns, size)，用来发现文件变化。"""
        out = []
        for p in (self._abs(self.ckpt), self._abs(self.stats)):
            try:
                st = os.stat(p)
                out.append((st.st_mtime_ns, st.st_size))
            except OSError:
                out.append(None)
        return tuple(out)

    def watch_status(self):
        w = getattr(self, "_watch", None) or {}
        sig = self._file_sig()
        return {"enabled": bool(w.get("enabled")),
                "interval": w.get("interval", 0.0),
                "reloads": int(w.get("reloads", 0)),
                "error": str(w.get("error", "")),
                "pending": w.get("pending") is not None,
                "ckpt_mtime": (sig[0] or [None, None])[0],
                "loaded_mtime": (self._loaded_sig[0] or [None, None])[0]
                if self._loaded_sig else None}

    def start_watch(self, interval=2.0, min_interval=0.0):
        """启动监听线程（幂等）。文件写完且稳定后自动热替换，失败保留旧模型。

        min_interval: 两次热替换的最小间隔（训练中每个 epoch 都刷 best.pt 时，
        避免频繁重建模型抢 GPU；默认 0 = 变一次换一次）。
        """
        if getattr(self, "_watch_thread", None) is not None:
            return self
        self._watch = {"enabled": True, "interval": float(interval),
                       "min_interval": float(min_interval),
                       "reloads": 0, "error": "", "pending": None,
                       "last_load": 0.0, "failed_sig": None}
        self._loaded_sig = self._file_sig() if self.ready else None
        self._watch_thread = threading.Thread(target=self._watch_loop, daemon=True,
                                              name="inference-watch")
        self._watch_thread.start()
        return self

    def _watch_loop(self):
        iv = max(0.5, float(self._watch["interval"]))
        while True:
            time.sleep(iv)
            sig = None
            try:
                if not self._watch["enabled"]:
                    continue
                sig = self._file_sig()
                if sig == self._loaded_sig and self.ready:
                    self._watch["pending"] = None      # 没变化 / 已经是最新
                    continue
                if sig[0] is None or sig[1] is None:  # ckpt 或 stats 缺失
                    continue
                if sig == self._watch.get("failed_sig"):
                    continue                           # 同一份坏文件，不反复重试
                # 两次轮询看到同一个签名才认为写完了（torch.save 中间态不读）
                if sig != self._watch["pending"]:
                    self._watch["pending"] = sig
                    continue
                self._watch["pending"] = None
                # 乐观并发：页面/手动加载可能刚刚装上了同一份文件，别再装一遍
                if self.ready and sig == self._loaded_sig:
                    continue
                gap_min = max(3.0, float(self._watch.get("min_interval") or 0.0))
                if self.ready and time.time() - self._watch["last_load"] < gap_min:
                    continue                           # 刚换过，别连着重启
                with self._load_lock:                  # 与手动切换串行，避免装两次
                    if self.ready and sig == self._loaded_sig:
                        continue
                    new = self._build()                # 失败会抛，旧模型继续服务
                    if new["model"] is None:
                        continue
                    self._swap(new)
                self._watch["reloads"] += 1
                self._watch["last_load"] = time.time()
                self._watch["error"] = ""
                self._watch["failed_sig"] = None
            except Exception as e:      # noqa: BLE001
                # 保留旧模型；记下坏签名，等训练脚本写入新内容再试
                self._watch["error"] = "%s: %s" % (type(e).__name__, e)
                self._watch["failed_sig"] = sig
                self._watch["pending"] = None
                print("[inference] 热替换失败（继续用旧模型）: %s"
                      % self._watch["error"], flush=True)

    # ---------------- 推理 ----------------
    @staticmethod
    def _resample(x, sr_in, sr_out):
        """线性插值重采样（仅喂特征用）：音符内容 <=8kHz，48/44.1 这类近率
        换算下线性插值的高频衰减 <0.5dB，够用；不引 scipy/torchaudio 依赖。"""
        n_out = int(round(x.size * sr_out / float(sr_in)))
        if n_out <= 1:
            return x
        pos = np.arange(n_out, dtype=np.float64) * (sr_in / float(sr_out))
        return np.interp(pos, np.arange(x.size, dtype=np.float64),
                         x.astype(np.float64)).astype(np.float32)

    def _features(self, pcm, sr):
        from audio_feats import audio_features
        mel, cqt = audio_features(pcm, sr, hop_ms=self.hop_ms)
        # 训练侧 mel_in/cqt_in 是 pack 里的 **float16**（serialize 就这么存）。
        # 推理侧先落到同一精度再归一化：有些频段的 std 极小（静音 bin），
        # float32 与 float16 的 1e-3 级量化差会被放大成千级噪声——实测
        # mel 通道 max|Δ|=3010，模型据此把上行音阶全判成同一个音（C4）。
        mel = mel.astype(np.float16).astype(np.float32)
        cqt = cqt.astype(np.float16).astype(np.float32)
        cqt_raw = cqt.astype(np.float32)      # 归一化前的原始 log-CQT
        # 按当前模型的 audio_proj 输入维度决定拼不拼 flux：旧 ckpt(256) 只喂
        # mel+cqt，新 ckpt(384) 追加 flux。混用旧模型时不会再维度炸
        ap = getattr(self.model, "audio_proj", None)
        want = int(ap.in_features) if ap is not None else 256
        st = self._stats
        mel = (mel - st["mel_mean"]) / (st["mel_std"] + 1e-6)
        cqt = (cqt - st["cqt_mean"]) / (st["cqt_std"] + 1e-6)
        parts = [mel, cqt]
        if want > 256:
            # flux（起音瞬态）：与训练侧 BridgeDataset 同口径——原始 log-CQT
            # 的半波整流差分 /20dB。两侧都从原始 cqt 现算，不依赖 pack 格式
            flux = np.maximum(np.diff(cqt_raw, axis=0, prepend=cqt_raw[:1]),
                              0.0) / 20.0
            parts.append(flux[:, :want - 256])
        feats = np.concatenate(parts, axis=1).astype(np.float32)
        if feats.shape[1] != want:
            raise RuntimeError(
                "音频特征维度 %d 与模型期望 %d 不符（hop/特征口径不一致？）"
                % (feats.shape[1], want))
        return self._torch.from_numpy(feats)[None].to(self.device)

    def infer(self, pcm, sr=48000, rounds=None, init=None, thr=None,
              min_on=None, min_off=None, with_prob=False):
        """波形 -> MIDI 事件。返回 {ok, events, latency_ms, frames, ...}。

        with_prob=True 时返回额外带 "prob"（note 概率场 [T,N] float32，
        与 events 同帧域同 hop——A.11 失败归因的内部调试字段，schema v4）。
        缺省 False：线上/CR2 契约行为零变化（CR2 只约定 ok/events/
        latency_ms，多余键是扩展位；events 内容不受影响）。"""
        if not self.ready:
            return {"ok": False, "error": self.error or "模型未加载"}
        pcm = np.asarray(pcm, dtype=np.float32).ravel()
        if pcm.size < int(0.3 * sr):
            return {"ok": False, "error": "音频太短"}
        t0 = time.time()
        # 采样率口径对齐：引擎 sr 跟 ASIO 驱动走（切驱动会变 48k/44.1k），
        # 模型按训练渲染口径（audio_sr）提特征——口径不符先重采样。事件
        # 时间以 t_sec 输出、与 sr 无关，下游 gap/播放口径不受影响。
        if int(sr) != self.audio_sr:
            pcm = self._resample(pcm, int(sr), self.audio_sr)
            sr = self.audio_sr
        with self._lock:            # 串行推理
            torch = self._torch
            with torch.no_grad():
                audio = self._features(pcm, sr)
                T = int(audio.shape[1])
                r = int(self.rounds if rounds is None else rounds)
                thr = float(self.thr if thr is None else thr)
                # 分块去噪再拼接（与 infer_stageB.run 同口径）：任何块都
                # < pos_emb 上限，不触发 >4096 帧的补零退化；跨块音符的
                # off 时刻由 dur 全局派生，不受块边界影响
                use_close = (self.off_from == "close")
                if T <= self.chunk:
                    dr = self._denoise(
                        self.model, audio, T, rounds=r, thr_note=thr,
                        init=init or self.init, thr_init=0.5, B=1,
                        commit=self.commit, agg_win=self.agg_win,
                        return_prob=True, return_close=use_close)
                    if use_close:
                        note, onset, dur, vel, pedal, pnb, pclose = dr
                    else:
                        note, onset, dur, vel, pedal, pnb = dr
                        pclose = None
                else:
                    parts = []
                    t0f = 0
                    while t0f < T:
                        t1f = min(T, t0f + self.chunk)
                        parts.append(self._denoise(
                            self.model, audio[:, t0f:t1f], t1f - t0f,
                            rounds=r, thr_note=thr,
                            init=init or self.init, thr_init=0.5, B=1,
                            commit=self.commit, agg_win=self.agg_win,
                            return_prob=True, return_close=use_close))
                        t0f = t1f
                    note = torch.cat([p[0] for p in parts], dim=1)
                    onset = torch.cat([p[1] for p in parts], dim=1)
                    dur = torch.cat([p[2] for p in parts], dim=1)
                    vel = torch.cat([p[3] for p in parts], dim=1)
                    pedal = torch.cat([p[4] for p in parts], dim=1)
                    pnb = torch.cat([p[5] for p in parts], dim=1)
                    pclose = (torch.cat([p[6] for p in parts], dim=1)
                              if use_close else None)
                nb = note[0].cpu().numpy() > 0.5
                eff_off_from = self.off_from
                pclose_np = None
                if use_close:
                    if pclose is None:
                        # 旧 ckpt 无 close 头：回退 edge（告警一次，口径可预期）
                        if not getattr(self, "_close_warned", False):
                            print("!! off_from=close 但模型无 close 头（旧 "
                                  "ckpt），回退 edge 解码", flush=True)
                            self._close_warned = True
                        eff_off_from = "edge"
                    else:
                        pclose_np = pclose[0].cpu().numpy()
                evs = self._frames_to_events(
                    nb, onset[0].cpu().numpy() > 0.5, vel[0].cpu().numpy(),
                    pedal[0].cpu().numpy(), hop_ms=self.hop_ms, smooth=3,
                    min_on=int(self.min_on if min_on is None else min_on),
                    min_off=int(self.min_off if min_off is None else min_off),
                    dur=dur[0].cpu().numpy() if dur is not None else None,
                    p_note=(pnb[0].cpu().numpy()
                            if (self.on_rel > 0 or self.off_rel > 0) else None),
                    on_rel=(thr * self.on_rel if self.on_rel > 0 else 0.0),
                    off_rel=(thr * self.off_rel if self.off_rel > 0 else 0.0),
                    off_from=eff_off_from, p_close=pclose_np,
                    thr_close=self.thr_close)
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
        ret = {"ok": True, "events": out, "frames": int(audio.shape[1]),
               "n_events": len(out), "latency_ms": self.last_ms}
        if with_prob:
            ret["prob"] = pnb[0].cpu().numpy().astype(np.float32)
            if pclose is not None:
                ret["prob_close"] = pclose[0].cpu().numpy().astype(np.float32)
        return ret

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
        self._loaded_sig = None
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
