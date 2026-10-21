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


def report(root, limit, bpo, fmax, hop_ms, save_dir=None, seed=0):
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
        if save_dir:
            rec = os.path.relpath(os.path.dirname(p), root).replace(os.sep, "__")
            np.savez_compressed(
                os.path.join(save_dir, rec + ".npz"),
                db=db.astype(np.float16), dbfs=d["dbfs"], flat=d["flat"],
                cent=d["cent"], act=d["act"],
                freqs=grid.freqs.astype(np.float32),
                hop_ms=np.float32(hop_ms), bpo=np.int16(bpo),
                fmax=np.float32(fmax))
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
    if save_dir:
        with open(os.path.join(save_dir, "grid_meta.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"bpo": bpo, "fmax": fmax, "hop_ms": hop_ms,
                       "n_bins": grid.n_bins, "sample_rate": grid.fs,
                       "window_ms": 1000.0 * grid.spec.window / grid.fs,
                       "window_clamped": bool(grid.spec.window_clamped),
                       "n_clips": len(wavs), "rows": rows},
                      f, ensure_ascii=False, indent=2)
    return 0


def _cache_one(task):
    """子进程：一段 out.wav -> grid npz（+ 归一化统计）。"""
    wav, out_path, root, bpo, fmax, hop_ms = task
    try:
        x, sr = load_wav_mono(wav)
        if sr != 48000:
            return (wav, "sr=%d" % sr, None, None, 0)
        g = AudioGrid(fs=sr, bpo=bpo, fmax=fmax, hop_ms=hop_ms)
        d = g.analyze(x)
        rel = os.path.relpath(os.path.dirname(wav), root).replace(os.sep, "__")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        tmp = out_path + ".tmp.npz"
        np.savez_compressed(
            tmp, db=d["db"].astype(np.float16), dbfs=d["dbfs"],
            flat=d["flat"], cent=d["cent"], act=d["act"],
            freqs=g.freqs.astype(np.float32), hop_ms=np.float32(hop_ms),
            bpo=np.int16(bpo), fmax=np.float32(fmax), rel=np.array([rel]))
        os.replace(tmp, out_path)
        # 归一化统计：只在“有声帧”上统计（dBFS > -50）
        sel = d["dbfs"] > -50.0
        db = d["db"][sel].astype(np.float64)
        if db.size:
            return (wav, "ok", db.sum(axis=0), (db * db).sum(axis=0), db.shape[0])
        return (wav, "silent", None, None, 0)
    except Exception as e:  # noqa: BLE001
        import traceback
        return (wav, "err:%s: %s" % (type(e).__name__, e), None,
                traceback.format_exc(), 0)


def build_cache(root, cache_dir, limit=0, workers=8, bpo=36, fmax=8000.0,
                hop_ms=5.0, seed=0, report_sec=5.0):
    """并行把每段的 CQT 网格缓存成 npz + 汇总 per-bin 归一化统计。"""
    import multiprocessing as mp
    wavs = find_wavs(root, limit, shuffle_seed=seed)
    if not wavs:
        print("没找到 out.wav", flush=True)
        return 1
    os.makedirs(cache_dir, exist_ok=True)
    tasks = []
    for w in wavs:
        rel = os.path.relpath(os.path.dirname(w), root).replace(os.sep, "__")
        tasks.append((w, os.path.join(cache_dir, rel + ".npz"), root,
                      bpo, fmax, hop_ms))
    todo = [t for t in tasks if not os.path.exists(t[1])]
    print("共 %d 段，待算 %d（workers=%d bpo=%d hop=%.1fms）"
          % (len(tasks), len(todo), workers, bpo, hop_ms), flush=True)
    ok = err = 0
    t0 = last = time.time()
    done = 0
    if todo:
        with mp.Pool(processes=workers) as pool:
            for wav, status, a, b, n in pool.imap_unordered(_cache_one, todo,
                                                            chunksize=1):
                done += 1
                if status.startswith("err"):
                    err += 1
                    print("  %s 失败: %s\n%s" % (wav, status, b), flush=True)
                elif status == "ok":
                    ok += 1
                now = time.time()
                if done % 20 == 0 or done == len(todo) or (now - last) >= report_sec:
                    last = now
                    el = now - t0
                    print("  [%d/%d %.0f%%] ok=%d err=%d  %.2fs/段  已用 %.1fmin  "
                          "剩余 %.1fmin" % (done, len(todo),
                                            100.0 * done / len(todo), ok, err,
                                            el / max(1, done), el / 60.0,
                                            (len(todo) - done) * el / max(1, done) / 60.0),
                          flush=True)
    # 汇总：per-bin 均值/标准差。总是扫全部缓存文件（含之前跑的），
    # 这样断点续算后统计口径仍然一致。
    files = sorted(glob.glob(os.path.join(cache_dir, "*.npz")))
    s = ss = None
    cnt = 0
    for p in files:
        d = np.load(p)
        db = d["db"].astype(np.float32)
        sub = db[d["dbfs"] > -50.0]
        if sub.size == 0:
            continue
        if s is None:
            s = np.zeros(db.shape[1])
            ss = np.zeros(db.shape[1])
        s += sub.sum(axis=0)
        ss += (sub.astype(np.float64) ** 2).sum(axis=0)
        cnt += sub.shape[0]
    if cnt == 0:
        print("没有有声帧，无法统计归一化参数", flush=True)
        return 1
    mean = s / cnt
    var = np.maximum(ss / cnt - mean * mean, 1e-6)
    meta = {"n_bins": int(len(mean)), "bpo": bpo, "fmax": fmax,
            "hop_ms": hop_ms, "sample_rate": 48000, "frames": int(cnt),
            "clips": len(files), "mean": mean.tolist(),
            "std": np.sqrt(var).tolist()}
    with open(os.path.join(cache_dir, "norm.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    print("完成：缓存 %d 段，有声帧 %d，per-bin 统计已写入 norm.json"
          % (len(files), cnt), flush=True)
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
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--bpo", type=int, default=36, help="每八度 bin 数（36=每半音 3）")
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--hop_ms", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0, help="抽样打乱种子（0=按路径顺序）")
    ap.add_argument("--save", default="", help="把每段的网格缓存到该目录")
    ap.add_argument("--align", action="store_true",
                    help="只做帧对齐检查（dBFS 上升沿 vs note_on）")
    args = ap.parse_args()
    root = args.root if os.path.isabs(args.root) else os.path.join(HERE, args.root)
    if args.align:
        return align_check(root, args.limit, args.bpo, args.fmax, args.hop_ms,
                           seed=args.seed)
    save_dir = ""
    if args.save:
        save_dir = args.save if os.path.isabs(args.save) else os.path.join(HERE, args.save)
        os.makedirs(save_dir, exist_ok=True)
    return report(root, args.limit, args.bpo, args.fmax, args.hop_ms,
                  save_dir=save_dir or None, seed=args.seed)


if __name__ == "__main__":
    sys.exit(main())
