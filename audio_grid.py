# -*- coding: utf-8 -*-
"""
audio_grid.py -- 离线批量 CQT 网格（音频侧「声学描述符」，给声学代理/损失用）

和 cqt_spectrum.py 的关系：
  * 复用它的栅格与核（真常量 Q：每 bin 窗长 N_k = Q·fs/f_k，3 bins/半音 = bpo 36）；
  * 区别是**离线批量**：整段信号只做一次低通抽取，然后按帧右对齐取段，
    分组矩阵一次算一批帧（流式版每帧都重做一次 FFT 低通，批量时太浪费）。

每帧输出：
  db    [T, B]  log 幅值（满幅正弦 ≈ 0 dBFS），3 bins/半音 → B≈264（fmax 4.3k）
  dbfs  [T]     时域 RMS 的 dBFS（不靠网格定标，准）
  flat  [T]     谱平坦度（几何均值/算术均值，只用活跃 bin）
  cent  [T]     谱质心（Hz）
  act   [T]     活跃 bin 数（相对本帧峰值 -60dB 以上）

自检 / 试水报告：
  H:\\Python\\Python310\\python.exe audio_grid.py --root dataset/ardour8/progressions --limit 200
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from audio_feats import load_wav_mono      # noqa: E402
from cqt_spectrum import CQTSpectrum       # noqa: E402

CHUNK = 64          # 一次算多少帧（内存与速度的折中）


class AudioGrid(object):
    """PCM -> CQT dB 网格 + 派生统计量（离线批量）。"""

    def __init__(self, fs=48000, bpo=36, fmin=27.5, fmax=8000.0,
                 hop_ms=10.0, decim=None, rms_win_ms=50.0):
        # 抽取倍数要保证 Nyquist 覆盖 fmax
        if decim is None:
            decim = 4 if fmax <= 5200 else 2
        self.fs = int(fs)
        self.bpo = int(bpo)
        self.hop = max(1, int(round(self.fs * hop_ms / 1000.0)))
        self.hop_ms = float(hop_ms)
        self.rms_win = max(1, int(round(self.fs * rms_win_ms / 1000.0)))
        self.spec = CQTSpectrum(self.fs, fmin=fmin, fmax=fmax, bpo=bpo,
                                a_weighting=False, smoothing=0.0)
        self.spec.DECIM = int(decim)          # 必须在 _build 之前生效
        self.spec._build()
        self.freqs = self.spec.bin_freqs
        self.n_bins = len(self.freqs)
        self.decim = int(decim)
        self.win_d = self.spec.window_d

    # ---------------- 批量核心 ----------------
    def _decimate_once(self, x):
        """整段低通抽取一次（等价于流式版每帧的 _lowpass_decimate）。"""
        return self.spec._lowpass_decimate(np.asarray(x, dtype=np.float64))  # noqa: SLF001

    def mags(self, x):
        """返回线性幅值 [T, B]（float32）。"""
        x = np.asarray(x, dtype=np.float64)
        n = len(x)
        T = max(1, int(np.ceil(n / float(self.hop))))
        xd = self._decimate_once(x)
        pad = np.zeros(self.win_d, dtype=xd.dtype)
        xd_pad = np.concatenate([pad, xd])
        out = np.empty((T, self.n_bins), dtype=np.float32)
        hop_d = self.hop / float(self.decim)
        for idxs, K, gains in self.spec._groups:      # noqa: SLF001
            width = K.shape[1]
            KT = K.T.astype(np.complex128)
            for s in range(0, T, CHUNK):
                e = min(T, s + CHUNK)
                ends = np.minimum(
                    (np.arange(s, e) + 1) * hop_d, len(xd_pad) - self.win_d
                ).astype(np.int64)
                off = self.win_d + ends[:, None] - width + np.arange(width)[None, :]
                seg = xd_pad[off].astype(np.complex128)
                out[s:e, idxs] = np.abs(seg @ KT) * gains
        return out

    def stats(self, x, m=None):
        """派生量：dbfs / flat / cent / act。"""
        x = np.asarray(x, dtype=np.float64)
        if m is None:
            m = self.mags(x)
        T = m.shape[0]
        # 时域 dBFS（每帧末尾 rms_win 个样本，能量平均）
        sq = np.concatenate([[0.0], np.cumsum(x * x)])
        ends = np.minimum((np.arange(T) + 1) * self.hop, len(x))
        starts = np.maximum(0, ends - self.rms_win)
        mean_sq = (sq[ends] - sq[starts]) / np.maximum(1, ends - starts)
        dbfs = 10.0 * np.log10(np.maximum(mean_sq, 1e-12))
        # 谱统计
        p = (m.astype(np.float64) ** 2)
        peak = np.maximum(p.max(axis=1, keepdims=True), 1e-12)
        mask = p > (peak * 1e-6)                  # -60dB 以内的 bin 才算活跃
        n_act = mask.sum(axis=1)
        pa = np.where(mask, p, 1e-30)
        flat = np.exp(np.mean(np.log(pa), axis=1)) / np.maximum(
            np.mean(np.where(mask, p, 0.0), axis=1), 1e-30)
        cent = ((pa * self.freqs[None, :]).sum(axis=1)
                / np.maximum(pa.sum(axis=1), 1e-30))
        flat = np.where(n_act >= 2, flat, 0.0)
        return {"db": (20.0 * np.log10(m + 1e-12)).astype(np.float32),
                "dbfs": dbfs.astype(np.float32),
                "flat": flat.astype(np.float32),
                "cent": cent.astype(np.float32),
                "act": n_act.astype(np.int16)}

    def analyze(self, x):
        return self.stats(x)

    # ---------------- 逐键能量包络（桥接张量） ----------------
    def key_mats(self, max_h=12, harm_hz=4000.0):
        """88 键 -> bin 的归属矩阵，三种口径（都是 [88,n_bins] 0/1）：

        W0: 基频带（该半音的 3 个 bin）——键归属最干净
        Wh: 谐波求和（h ≤ max_h 且 h·f_k ≤ harm_hz）——响度/力度
            必须限谐波数：不限的话低音键（27.5Hz 有 291 个谐波）会覆盖
            125/295 个 bin，等于把整条谱又加一遍，失去区分度。
        Wa: attack 带（2–5kHz 的谐波）——窗短（10–25ms），用于 onset 定时；
            只对基频 ≥ 220Hz 的键有意义（更低键在该带的谐波太多，等于全谱）
        """
        key = (max_h, harm_hz)
        if getattr(self, "_keymats_key", None) == key:
            return self._keymats
        nb, bpo, f0 = self.n_bins, self.bpo, float(self.freqs[0])
        W0 = np.zeros((88, nb), dtype=np.float32)
        Wh = np.zeros((88, nb), dtype=np.float32)
        Wa = np.zeros((88, nb), dtype=np.float32)
        for k in range(88):
            fk = 440.0 * 2.0 ** ((21 + k - 69) / 12.0)
            h = 1
            while h <= max_h and h * fk <= harm_hz:
                c = int(round(bpo * np.log2(h * fk / f0)))
                if 0 <= c < nb:
                    lo, hi = max(0, c - 1), min(nb - 1, c + 1)
                    Wh[k, lo:hi + 1] = 1.0
                    if h == 1:
                        W0[k, lo:hi + 1] = 1.0
                    if fk >= 220.0 and 2000.0 <= h * fk <= 5000.0:
                        Wa[k, lo:hi + 1] = 1.0
                h += 1
        self._keymats = (W0, Wh, Wa)
        self._keymats_key = key
        return self._keymats

    def keyenv(self, db):
        """db [T,B] -> 逐键能量 [T,88]（线性功率）+ dB 版。

        返回 dict: E0/Eh/Ea（线性）, e0db/ehdb（dB，便于当损失目标）
        """
        p = 10.0 ** (np.asarray(db, dtype=np.float32) / 10.0)     # 功率
        W0, Wh, Wa = self.key_mats()
        out = {}
        for name, W in (("E0", W0), ("Eh", Wh), ("Ea", Wa)):
            out[name] = (p @ W.T).astype(np.float32)              # [T,88]
        out["e0db"] = (10.0 * np.log10(out["E0"] + 1e-10)).astype(np.float32)
        out["ehdb"] = (10.0 * np.log10(out["Eh"] + 1e-10)).astype(np.float32)
        return out


# ---------------- 试水报告 ----------------
def find_wavs(root, limit=0, shuffle_seed=0):
    paths = glob.glob(os.path.join(root, "**", "out.wav"), recursive=True)
    paths.sort()
    if shuffle_seed:
        rng = np.random.RandomState(shuffle_seed)
        rng.shuffle(paths)
    return paths[:limit] if limit else paths


def octave_table(freqs):
    """把 bin 按八度分组（以 27.5Hz 为基准）。"""
    oct_idx = np.floor(np.log2(freqs / 27.5)).astype(int)
    return oct_idx


def report(root, limit, bpo, fmax, hop_ms, seed=0):
    grid = AudioGrid(bpo=bpo, fmax=fmax, hop_ms=hop_ms)
    print("CQT: bpo=%d  半音 %.1f bin  bin 数=%d  范围 %.2f-%.0fHz  "
          "窗口 %.0fms(抽取后 %d 样点)  hop=%.1fms"
          % (bpo, bpo / 12.0, grid.n_bins, grid.freqs[0], grid.freqs[-1],
             1000.0 * grid.spec.window / grid.fs, grid.win_d, hop_ms),
          flush=True)
    if grid.spec.window_clamped:
        print("  注意: 最低 bin 的窗长被 1s 上限截断 -> 低频相邻 bin 会互相重叠",
              flush=True)

    wavs = find_wavs(root, limit, shuffle_seed=seed)
    if not wavs:
        print("没找到 out.wav", flush=True)
        return 1
    print("样本 %d 段" % len(wavs), flush=True)

    oct_idx = octave_table(grid.freqs)
    n_oct = int(oct_idx.max()) + 1
    sum_energy = np.zeros(grid.n_bins, dtype=np.float64)
    sum_actbins = np.zeros(grid.n_bins, dtype=np.float64)
    n_frames = 0
    diffs = []                     # 相邻 bin |ΔdB|（只统计活跃帧）
    dbfs_all, flat_all, cent_all, act_all = [], [], [], []
    t0 = time.time()
    rows = []
    for i, p in enumerate(wavs, 1):
        try:
            x, sr = load_wav_mono(p)
        except Exception as e:  # noqa: BLE001
            print("  跳过 %s: %s" % (p, e), flush=True)
            continue
        if sr != grid.fs:
            continue
        d = grid.analyze(x)
        db = d["db"]
        sum_energy += (10.0 ** (db / 10.0)).sum(axis=0)
        sum_actbins += (db > (db.max(axis=1, keepdims=True) - 60)).sum(axis=0)
        n_frames += db.shape[0]
        # 相邻 bin 差（衡量低频是否真有 1/3 半音分辨率）
        dd = np.abs(np.diff(db, axis=1))
        diffs.append(dd.mean(axis=0))
        dbfs_all.append(d["dbfs"])
        flat_all.append(d["flat"])
        cent_all.append(d["cent"])
        act_all.append(d["act"])
        rows.append({"wav": p, "T": int(db.shape[0]),
                     "dur": round(len(x) / float(sr), 2)})
        if i % 20 == 0 or i == len(wavs):
            el = time.time() - t0
            print("  [%d/%d] %.2fs/段  已用 %.1fmin" %
                  (i, len(wavs), el / max(1, i), el / 60.0), flush=True)
    if n_frames == 0:
        print("没有可用样本（采样率需为 %d）" % grid.fs, flush=True)
        return 1

    el = time.time() - t0
    dbfs = np.concatenate(dbfs_all)
    flat = np.concatenate(flat_all)
    cent = np.concatenate(cent_all)
    act = np.concatenate(act_all)
    diffs = np.mean(np.stack(diffs), axis=0) if diffs else np.zeros(grid.n_bins - 1)

    share = sum_energy / max(1e-12, sum_energy.sum())
    print("\n=== 全局 ===", flush=True)
    print("帧数 %d  总时长 %.1fs  平均 %.2fs/段  帧率 %.0fHz"
          % (n_frames, n_frames * hop_ms / 1000.0, el / max(1, len(wavs)),
             1000.0 / hop_ms), flush=True)
    print("dBFS: 中位 %.1f  p10 %.1f  p90 %.1f  (>-60 的帧占 %.1f%%)"
          % (np.median(dbfs), np.percentile(dbfs, 10), np.percentile(dbfs, 90),
             100.0 * np.mean(dbfs > -60)), flush=True)
    print("平坦度: 中位 %.2e  p10 %.2e  p90 %.2e（钢琴谐波谱，数值天然很小）"
          % (np.median(flat), np.percentile(flat, 10),
             np.percentile(flat, 90)), flush=True)
    print("质心: 中位 %.0fHz  p10 %.0f  p90 %.0f"
          % (np.median(cent), np.percentile(cent, 10),
             np.percentile(cent, 90)), flush=True)
    print("活跃 bin 数: 中位 %d / %d (%.0f%%)"
          % (np.median(act), grid.n_bins,
             100.0 * np.median(act) / grid.n_bins), flush=True)

    print("\n=== 按八度（检查 3 bin/半音是否真的有独立信息）===", flush=True)
    print(" 八度   频率范围          bin数  能量占比   相邻bin|ΔdB|  "
          "常活跃bin占比", flush=True)
    for k in range(n_oct):
        sel = oct_idx == k
        if not sel.any():
            continue
        f_lo, f_hi = grid.freqs[sel][0], grid.freqs[sel][-1]
        nb = int(sel.sum())
        e = 100.0 * share[sel].sum()
        dd = (diffs[sel[:-1]].mean() if nb > 1 else 0.0)
        actr = 100.0 * (sum_actbins[sel] / max(1, n_frames)).mean()
        print("  %d    %6.1f-%-6.1f Hz   %4d   %6.2f%%     %6.2f       %5.1f%%"
              % (k, f_lo, f_hi, nb, e, dd, actr), flush=True)
    print("\n提示: 相邻bin|ΔdB| 很小(<1dB) 说明该八度两个 bin 基本重复，"
          "该段 3bin/半音没带来新信息", flush=True)
    return 0


def _grid_one(task):
    """子进程：一段 out.wav -> 网格数组（pack 直出模式，不写盘）。
    返回 (wav, status, rel, db_f16, dbfs_f4, s1, s2, n)；err 时 dbfs 位放 traceback。"""
    wav, _unused, root, bpo, fmax, hop_ms = task
    try:
        x, sr = load_wav_mono(wav)
        if sr != 48000:
            return (wav, "sr=%d" % sr, None, None, None, None, None, 0)
        g = AudioGrid(fs=sr, bpo=bpo, fmax=fmax, hop_ms=hop_ms)
        d = g.analyze(x)
        rel = os.path.relpath(os.path.dirname(wav), root).replace(os.sep, "__")
        sel = d["dbfs"] > -50.0
        db = d["db"][sel].astype(np.float64)
        if db.size:
            s1, s2, n = db.sum(axis=0), (db ** 2).sum(axis=0), db.shape[0]
        else:
            s1, s2, n = None, None, 0
        return (wav, "ok", rel,
                np.ascontiguousarray(d["db"], dtype=np.float16),
                np.ascontiguousarray(d["dbfs"], dtype=np.float32),
                s1, s2, n)
    except Exception as e:  # noqa: BLE001
        import traceback
        return (wav, "err:%s: %s" % (type(e).__name__, e), None, None,
                traceback.format_exc(), None, None, 0)


def _feats_from_events(wav, hop_ms):
    """缺 features.npz 时就地派生 pack 需要的其余 6 个数组。

    适用 features=False 的渲染流程（render_to_pack.py / gen_ardour8_music.py
    只产 out.wav + events.jsonl，不产 features.npz）。口径与
    serialize.serialize_recording 完全一致：
      note/onset/velocity/pedal ← serialize.midi_to_frames(events.jsonl)
      mel_in/cqt_in             ← audio_feats.audio_features(out.wav)
    （serialize 在没有 out_with_env.wav 时也正是退化为用 out.wav 算的）。
    缺 events.jsonl 时返回 None（调用方跳过该段）。
    """
    evp = os.path.join(os.path.dirname(wav), "events.jsonl")
    if not os.path.exists(evp):
        return None
    from audio_feats import audio_features      # noqa: E402
    from serialize import midi_to_frames        # noqa: E402
    events = []
    with open(evp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    x, sr = load_wav_mono(wav)
    hop_samples = max(1, int(round(sr * hop_ms / 1000.0)))
    mel, cqt = audio_features(x, sr, hop_ms=hop_ms,
                              n_mels=128, n_cqt=128)
    T = mel.shape[0]
    note, onset, velocity, pedal = midi_to_frames(events, T, hop_samples)
    return {"note": note, "onset": onset, "velocity": velocity,
            "pedal": pedal, "mel_in": mel.astype(np.float16),
            "cqt_in": cqt.astype(np.float16)}


def _build_cache_pack(root, cache_dir, pack_path, wavs, workers, bpo, fmax,
                      hop_ms, report_sec, split_manifest_path="",
                      gen_meta_path=""):
    """pack 直出模式：worker 只算网格返回数组，主进程按提交顺序（=段序，
    保证 split 可复现）写 PACKv01 单文件，不落中间 npz。
    note/onset/velocity/pedal/mel_in/cqt_in 优先从现成 features.npz 补入；
    features.npz 缺失时（features=False 渲染流程）由 _feats_from_events
    从同目录 events.jsonl + out.wav 就地派生，口径与 serialize 一致。

    写盘一律走 packio.PackWriter（续传对账/每段 flush/结构自检的唯一实现）：
      数据写 <pack>.part，每段写完就 flush；清单逐行 append 到
      <pack>.idx.jsonl 并 flush（含该段的归一化统计 s1/s2/cnt）。
      重启后按 .part 实际大小对账：清单尾部越界的条目作废、.part 截断
      到最后一段末尾，已完成的段跳过不重算（省 CQT）。
      norm 由清单里的统计求和得出（含 mel/cqt 两套），**只嵌进 pack trailer**
      （packio.stamp_norm），不再写 cache/norm.json——训练/推理统一从 trailer
      读归一化。

    R3（防泄漏）：--split-manifest 给出时，norm 统计（295 bin mean/std 与
    mel/cqt 输入统计）**只累计 train+val 段**，trailer 嵌 norm_scope（段集 +
    names_md5 + split_md5）供审计；不给时按全段累计并大声警告（盲测制度下
    norm 含 test/盲测段 = 硬伤）。--gen-meta 把生成器命令/种子/指纹合并进
    trailer（R1 数据契约溯源）。"""
    import multiprocessing as mp
    import packio
    from pk_contract import names_md5, file_md5  # noqa: E402
    feats = {}
    for p in glob.glob(os.path.join(root, "**", "features.npz"), recursive=True):
        rel = os.path.relpath(os.path.dirname(p), root).replace(os.sep, "__")
        feats[rel] = p
    rels = [os.path.relpath(os.path.dirname(w), root).replace(os.sep, "__")
            for w in wavs]
    tasks = [(w, None, root, bpo, fmax, hop_ms) for w in wavs]
    print("共 %d 段 -> pack %s（workers=%d bpo=%d hop=%.1fms，无压缩）"
          % (len(tasks), pack_path, workers, bpo, hop_ms), flush=True)

    # ---- R3：norm 统计口径（train+val），不给 manifest 就警告 ----
    scope_set = None                     # None = 全段（旧口径，仅遗留数据）
    norm_scope = None
    if split_manifest_path:
        import split_manifest as _sm
        man_dir = split_manifest_path
        if os.path.basename(man_dir) == "split_manifest.json":
            man_dir = os.path.dirname(man_dir)
        man = _sm.load(man_dir)
        scope_set = set(man["splits"]["train"]) | set(man["splits"]["val"])
        norm_scope = {"segments": sorted(scope_set),
                      "n_segments": len(scope_set),
                      "names_md5": names_md5(scope_set),
                      "split_md5": file_md5(_sm.manifest_path(man_dir))}
        print("norm 口径：只累计 train+val（%d/%d 段，R3 防泄漏；"
              "norm_scope 随 trailer 走）" % (len(scope_set), len(tasks)),
              flush=True)
    else:
        print("!! 未给 --split-manifest：norm 统计将按全段累计（含 test/"
              "盲测段，R3 违规）。正式数据集必须给切分清单重新打 norm。",
              flush=True)

    def in_scope(rel):
        return scope_set is None or rel in scope_set

    # 增量语义：成品已存在≠成品完整。段数对得上才跳过；对不上（数据扩产、
    # 中断后补跑）走 PackWriter——老 pack 里已有的段直接搬数组（trailer 里
    # 带着每段 s1/s2/cnt，norm 口径不变），只给新段算 CQT。整包重打的代价
    # 是全量 CQT，能省则省。
    old = None
    if os.path.exists(pack_path):
        try:
            old = packio.PackReader(pack_path)
        except Exception:                                     # noqa: BLE001
            old = None                                       # 读不了就重打
    if old is not None and len(old) == len(tasks):
        print("成品已存在且段数完整（%d/%d），跳过（要重建先删）：%s"
              % (len(old), len(tasks), pack_path), flush=True)
        return 0
    if old is not None:
        print("成品已存在但只有 %d/%d 段：增量打包（老段搬数组，新段算 CQT）"
              % (len(old), len(tasks)), flush=True)

    def _log(m):
        print("  " + m, flush=True)

    w = packio.PackWriter(pack_path, progress=_log)

    def add_stats(s, ss, cnt, r1, r2, n):
        if r1 is None:
            return s, ss, cnt
        if s is None:
            s = np.zeros(r1.shape)
            ss = np.zeros(r1.shape)
        return s + r1, ss + r2, cnt + n

    # 续传时把清单里各段的统计加回来，norm 口径与一口气跑完一致
    s = ss = None
    cnt = 0
    ms = mss = None                       # mel_in 统计（trailer 里随 norm 一起走）
    mcnt = 0
    cs = css = None                       # cqt_in（128 维输入特征）统计
    ccnt = 0

    def acc_feat(which, x):
        """累计一段的 mel_in / cqt_in sum/sumsq（float64，输入特征口径）。
        注意与 trailer 里既有的 mean/std（295 bin CQT 网格，train_acoustic
        的目标口径）是两套东西，键名分开：mel_mean/mel_std、cqt_mean/cqt_std。"""
        nonlocal ms, mss, mcnt, cs, css, ccnt
        x = np.asarray(x, np.float64)
        if which == "mel":
            if ms is None:
                ms = np.zeros(x.shape[1])
                mss = np.zeros(x.shape[1])
            ms += x.sum(axis=0)
            mss += (x * x).sum(axis=0)
            mcnt += x.shape[0]
        else:
            if cs is None:
                cs = np.zeros(x.shape[1])
                css = np.zeros(x.shape[1])
            cs += x.sum(axis=0)
            css += (x * x).sum(axis=0)
            ccnt += x.shape[0]

    for e in w.entries:
        if not in_scope(e["name"]):
            continue                     # R3：scope 外的段不进 norm 统计
        s, ss, cnt = add_stats(
            s, ss, cnt,
            np.asarray(e["s1"], np.float64) if e.get("s1") else None,
            np.asarray(e["s2"], np.float64) if e.get("s2") else None,
            e.get("cnt", 0))

    # 增量：老 pack 里已有、这次 tasks 也还要的段，直接搬数组 + 搬统计
    n_copy = 0
    if old is not None:
        old_by_name = {e["name"]: e for e in old.entries}
        for t, r in zip(tasks, rels):
            e = old_by_name.get(r)
            if e is None or w.has(r):
                continue
            w.add_segment(r, old.arrays(r), extra={
                "s1": e.get("s1"), "s2": e.get("s2"),
                "cnt": int(e.get("cnt", 0))})
            if in_scope(r):
                s, ss, cnt = add_stats(
                    s, ss, cnt,
                    np.asarray(e["s1"], np.float64) if e.get("s1") else None,
                    np.asarray(e["s2"], np.float64) if e.get("s2") else None,
                    e.get("cnt", 0))
                _oa = old.arrays(r)
                acc_feat("mel", _oa["mel_in"])
                acc_feat("cqt", _oa["cqt_in"])
            n_copy += 1
        if n_copy:
            _log("增量：从老 pack 直接搬 %d 段（不重算 CQT）" % n_copy)

    todo = [t for t, r in zip(tasks, rels) if not w.has(r)]
    ok = err = skip = 0
    t0 = last = time.time()
    done = 0
    with mp.Pool(processes=workers) as pool:
        for wav, status, rel, db, dbfs, r1, r2, n in pool.imap(
                _grid_one, todo, chunksize=1):
            done += 1
            now = time.time()
            if status.startswith("err"):
                err += 1
                print("  %s 失败: %s\n%s" % (wav, status, dbfs), flush=True)
            elif status != "ok":
                skip += 1
                print("  %s 跳过: %s" % (wav, status), flush=True)
            else:
                ok += 1
                if r1 is not None and in_scope(rel):
                    s, ss, cnt = add_stats(s, ss, cnt, r1, r2, n)
                fp = feats.get(rel)
                if fp is not None:
                    feat = np.load(fp)
                else:
                    # 没配到 features.npz（features=False 渲染流程只产
                    # out.wav + events.jsonl）：就地派生，派生不了才跳过
                    feat = _feats_from_events(wav, hop_ms)
                if feat is None:
                    skip += 1
                    print("  %s 没配到 features.npz/events.jsonl，跳过" % rel,
                          flush=True)
                else:
                    T = min(len(db), len(feat["note"]))
                    arrays = {"db": db[:T], "dbfs": dbfs[:T]}
                    for key in ("note", "onset", "velocity", "pedal",
                                "mel_in", "cqt_in"):
                        arrays[key] = feat[key][:T]
                    if in_scope(rel):
                        acc_feat("mel", arrays["mel_in"])
                        acc_feat("cqt", arrays["cqt_in"])
                    w.add_segment(rel, arrays, extra={
                        "s1": r1.tolist() if r1 is not None else None,
                        "s2": r2.tolist() if r2 is not None else None,
                        "cnt": int(n)})
            if done % 20 == 0 or done == len(todo) or (now - last) >= report_sec:
                last = now
                el = now - t0
                print("  [%d/%d %.0f%%] ok=%d skip=%d err=%d  %.2fs/段  "
                      "已用 %.1fmin  剩余 %.1fmin"
                      % (done, len(todo), 100.0 * done / max(1, len(todo)),
                         ok, skip, err, el / max(1, done), el / 60.0,
                         (len(todo) - done) * el / max(1, done) / 60.0),
                      flush=True)
    w.close()
    n_seg = len(w)
    if cnt == 0:
        print("没有有声帧，无法统计归一化参数", flush=True)
        return 1
    mean = s / cnt
    var = np.maximum(ss / cnt - mean * mean, 1e-6)
    meta = {"n_bins": int(len(mean)), "bpo": bpo, "fmax": fmax,
            "hop_ms": hop_ms, "sample_rate": 48000, "frames": int(cnt),
            "clips": n_seg, "mean": mean.tolist(),
            "std": np.sqrt(var).tolist()}
    if mcnt:
        mmean = ms / mcnt
        mvar = np.maximum(mss / mcnt - mmean * mmean, 0.0)
        meta["mel_mean"] = mmean.tolist()
        meta["mel_std"] = np.sqrt(mvar).tolist()
    if ccnt:
        cmean = cs / ccnt
        cvar = np.maximum(css / ccnt - cmean * cmean, 0.0)
        meta["cqt_mean"] = cmean.tolist()
        meta["cqt_std"] = np.sqrt(cvar).tolist()
    # 渲染标定（这批网格是从哪套 gain 渲的音频算出来的 → 溯源/兼容校验）
    try:
        import gain_config
        meta["gain_sig"] = gain_config.sig()
        meta["gain"] = gain_config.GAIN
    except Exception:                                     # noqa: BLE001
        pass
    # R3 防泄漏审计字段：norm 统计的段集（train+val）+ 切分清单指纹。
    # 没有 norm_scope 的 pack 在盲测制度下视为旧口径（正式链路必须重打）。
    if norm_scope is not None:
        meta["norm_scope"] = norm_scope
    # R1 数据契约溯源：生成器命令/种子/指纹（gen_scale_dataset 落盘的
    # <root>/gen_meta.json，或 --gen-meta 显式给）
    gm_path = gen_meta_path or os.path.join(root, "gen_meta.json")
    if gm_path and os.path.exists(gm_path):
        try:
            with open(gm_path, encoding="utf-8") as f:
                meta["gen_meta"] = json.load(f)
            print("gen_meta 已嵌入 trailer（%s）" % os.path.basename(gm_path),
                  flush=True)
        except Exception as _e:                           # noqa: BLE001
            print("!! gen_meta 读取失败（忽略）：%s" % _e, flush=True)
    # norm 随 pack 走（只嵌 trailer，不再落 cache/norm.json——旧 pack 可用
    # packio.stamp_norm / pack_stats --stamp 补录）
    try:
        packio.stamp_norm(pack_path, meta)
        _full = mcnt and ccnt
        print("norm 已嵌入 pack trailer：%s（输入特征统计 %s，"
              "norm_scope=%s）"
              % (pack_path, "mel+cqt 完整" if _full
                 else "缺失，跑 pack_stats --stamp 补",
                 ("%d 段（train+val）" % norm_scope["n_segments"])
                 if norm_scope else "无（全段旧口径）"), flush=True)
    except Exception as _e:                                # noqa: BLE001
        print("!! norm 嵌入 pack 失败：%s（可用 pack_stats --stamp 补录）" % _e,
              flush=True)
    print("完成：pack %d 段，有声帧 %d，归一化统计已嵌入 trailer"
          % (n_seg, cnt), flush=True)
    return 0


def build_cache(root, cache_dir, limit=0, workers=8, bpo=36, fmax=8000.0,
                hop_ms=5.0, seed=0, report_sec=5.0, pack_path="",
                split_manifest="", gen_meta=""):
    """并行把每段的 CQT 网格缓存：必须用 --pack 直出单文件（已全面转向 pack 格式）。"""
    if not pack_path:
        print("!! --pack 参数必填（已全面转向 pack 格式，不再支持 npz 模式）", flush=True)
        return 2
    return _build_cache_pack(root, cache_dir, pack_path,
                             find_wavs(root, limit, shuffle_seed=seed),
                             workers, bpo, fmax, hop_ms, report_sec,
                             split_manifest_path=split_manifest,
                             gen_meta_path=gen_meta)


def keyenv_check(root, limit, bpo, fmax, hop_ms, seed=0):
    """S1 验收：逐键能量包络的「键归属」与「时间锚点」。

    用 features.npz 的 note/onset 当锚，检查：
      1. 单音起音后 argmax_k E0 是否就是那个键（键归属）
      2. E0 / Ea 从 onset 到半峰值需要几帧（时间锚点延迟）
      3. 和弦帧里 GT 的键是否落在 E0 的 top-N（多音能否分开）
    """
    g = AudioGrid(bpo=bpo, fmax=fmax, hop_ms=hop_ms)
    wavs = find_wavs(root, limit, shuffle_seed=seed)
    if not wavs:
        print("没找到 out.wav", flush=True)
        return 1
    print("keyenv: 88 键 × 3 口径（W0 基频 / Wh 谐波 h≤12 / Wa attack 2-5kHz）",
          flush=True)
    top1 = tot_single = 0
    ranks = []
    d0, da = [], []
    hit = tot_notes = 0
    for p in wavs:
        fp = os.path.join(os.path.dirname(p), "features.npz")
        if not os.path.exists(fp):
            continue
        x, sr = load_wav_mono(p)
        if sr != 48000:
            continue
        d = g.analyze(x)
        e = g.keyenv(d["db"])
        feat = np.load(fp)
        note, onset = feat["note"], feat["onset"]
        T = min(d["db"].shape[0], note.shape[0])
        note, onset = note[:T], onset[:T]
        e0, ea = e["E0"][:T], e["Ea"][:T]
        onset_cnt = onset.sum(axis=1)
        steady = int(round(0.20 / (hop_ms / 1000.0)))   # +200ms：基频带已到稳态

        # 1) 单音：稳态处看键归属（起音 15ms 处基频带还没起来，不能用）
        for t in np.where((onset_cnt == 1) & (note.sum(axis=1) == 1))[0]:
            if t + steady >= T:
                continue
            k = int(np.argmax(onset[t]))
            if note[t + steady].sum() != 1:
                continue
            tot_single += 1
            row = e0[t + steady]
            order = np.argsort(-row)
            rank = int(np.where(order == k)[0][0]) + 1
            ranks.append(rank)
            top1 += (rank == 1)
            # 半峰延迟（400ms 窗内）
            win = slice(t, min(T, t + 80))
            for arr, sink in ((e0, d0), (ea, da)):
                seg = arr[win, k]
                mx = float(seg.max())
                if mx > 0:
                    sink.append(int(np.argmax(seg >= 0.5 * mx)) * hop_ms)

        # 2) 和弦：稳态处 GT 键是否落在 E0 的 top-(n+1)
        for t in np.where((note.sum(axis=1) >= 2) & (note.sum(axis=1) <= 6)
                          & (onset_cnt >= 1))[0]:
            tt = min(T - 1, t + steady)
            gt = set(np.where(note[tt] > 0)[0].tolist())
            if not gt:
                continue
            n = len(gt) + 1
            pred = set(np.argsort(-e0[tt])[:n].tolist())
            tot_notes += len(gt)
            hit += len(gt & pred)

    if tot_single:
        a = np.array(ranks)
        print("单音 %d 个（稳态 +200ms）：键归属 top1 = %.0f%%  top3 = %.0f%%  "
              "中位排名 %.1f" % (tot_single, 100.0 * top1 / tot_single,
                                100.0 * np.mean(a <= 3), np.median(a)), flush=True)
    for name, arr in (("E0 基频带", d0), ("Ea attack带", da)):
        if arr:
            a = np.array(arr)
            print("%s 半峰延迟：中位 %.0fms  p90 %.0fms  ≤30ms 占 %.0f%%"
                  % (name, np.median(a), np.percentile(a, 90),
                     100.0 * np.mean(a <= 30)), flush=True)
    if tot_notes:
        print("和弦帧：GT 键落在 top-N 的比例 = %.1f%%（%d 个键）"
              % (100.0 * hit / tot_notes, tot_notes), flush=True)
    print("说明：基频带窗长 = Q·fs/f（110Hz→458ms、440Hz→114ms），"
          "所以低音区上升沿本来就慢；定时要用 Ea。", flush=True)
    return 0


def align_check(root, limit, bpo, fmax, hop_ms, seed=0):
    """验证「网格第 t 帧」与「MIDI 第 t 帧」对齐：dBFS 上升沿 vs note_on 时刻。

    如果对齐错了，后面把网格当损失目标就是灾难（监督信号会在时间上错位）。
    """
    grid = AudioGrid(bpo=bpo, fmax=fmax, hop_ms=hop_ms)
    wavs = find_wavs(root, limit, shuffle_seed=seed)
    all_dt = []
    for p in wavs:
        evp = os.path.join(os.path.dirname(p), "events.jsonl")
        if not os.path.exists(evp):
            continue
        x, sr = load_wav_mono(p)
        d = grid.analyze(x)["dbfs"]
        ons = []
        with open(evp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                e = json.loads(line)
                if e.get("status") == "note_on":
                    ons.append(float(e["t_sec"]))
        if not ons:
            continue
        ons = np.array(sorted(ons))
        rise = np.where(np.diff(d) > 6.0)[0] + 1          # dBFS 陡升的帧
        if rise.size == 0:
            continue
        rt = rise * hop_ms / 1000.0
        dt = [float(np.min(np.abs(rt - t)) * 1000.0) for t in ons]
        all_dt.extend(dt)
    if not all_dt:
        print("没有可对齐的样本", flush=True)
        return 1
    a = np.array(all_dt)
    print("对齐检查：%d 个 note_on，|Δt| 中位 %.1fms  p90 %.1fms  "
          "≤20ms 占 %.0f%%  ≤50ms 占 %.0f%%"
          % (len(a), np.median(a), np.percentile(a, 90),
             100.0 * np.mean(a <= 20), 100.0 * np.mean(a <= 50)), flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset/ardour8/progressions")
    ap.add_argument("--limit", type=int, default=0,
                    help="最多处理多少段（0=全部；旧默认 200 会静默少打段）")
    ap.add_argument("--bpo", type=int, default=36, help="每八度 bin 数（36=每半音 3）")
    ap.add_argument("--fmax", type=float, default=8000.0)
    # 必须与 features.npz 的 5ms 网格一致：网格帧 t 要和 MIDI 帧 t 对齐，
    # 否则监督信号在时间上被拉伸（10ms 缓存配 5ms 特征 = 整体错位一倍）
    ap.add_argument("--hop_ms", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0, help="抽样打乱种子（0=按路径顺序）")
    ap.add_argument("--align", action="store_true",
                    help="只做帧对齐检查（dBFS 上升沿 vs note_on）")
    ap.add_argument("--keyenv", action="store_true",
                    help="S1 验收：逐键能量包络的键归属与时间锚点")
    ap.add_argument("--build-cache", action="store_true",
                    help="批量缓存网格到 pack（必须配合 --pack）")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cache", default="",
                    help="（已废弃）norm 只进 pack trailer，不再写 cache 目录")
    ap.add_argument("--pack", default="",
                    help="直出 PACKv01 单文件（--build-cache 时必填）")
    ap.add_argument("--split-manifest", default="",
                    help="切分清单（R3）：给出时 norm 统计只累计 train+val "
                         "段，trailer 嵌 norm_scope；正式数据集必给")
    ap.add_argument("--gen-meta", default="",
                    help="生成元信息 json（R1：命令/种子/指纹入 trailer；"
                         "缺省读 <root>/gen_meta.json）")
    args = ap.parse_args()
    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    if args.align:
        return align_check(root, args.limit, args.bpo, args.fmax, args.hop_ms,
                           seed=args.seed)
    if args.keyenv:
        return keyenv_check(root, args.limit, args.bpo, args.fmax, args.hop_ms,
                            seed=args.seed)
    if args.build_cache:
        if not args.pack:
            print("!! --build-cache 需要 --pack 参数", flush=True)
            return 2
        cache = args.cache if os.path.isabs(args.cache) else os.path.join(HERE, args.cache)
        sm = args.split_manifest
        if sm and not os.path.isabs(sm):
            sm = os.path.join(HERE, sm)
        gm = args.gen_meta
        if gm and not os.path.isabs(gm):
            gm = os.path.join(HERE, gm)
        return build_cache(root, cache, limit=args.limit, workers=args.workers,
                           bpo=args.bpo, fmax=args.fmax, hop_ms=args.hop_ms,
                           seed=args.seed, pack_path=args.pack,
                           split_manifest=sm, gen_meta=gm)
    return report(root, args.limit, args.bpo, args.fmax, args.hop_ms, seed=args.seed)


if __name__ == "__main__":
    sys.exit(main())
