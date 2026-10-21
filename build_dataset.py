# -*- coding: utf-8 -*-
"""
build_dataset.py -- 批量序列化 + 构建训练数据集清单（PianoSoundLLM.md M1）

用法：
  python build_dataset.py [recordings_dir] [--hop-ms 5] [--split 0.8,0.1,0.1] [--seed 42]

产出（在 recordings_dir 下）：
  manifest.json       每条录制一行：rec_id / 相对路径 / split / 帧数 / 事件数 / 时长
  dataset_stats.json  音频特征的 per-dim 均值/方差（mel_in/cqt_in/mel_out/cqt_out）
                      + 总帧数、各 split 的录制数（按「演奏片段」划分，防泄漏）

划分原则（§2.2）：按录制（演奏片段）而不是按帧随机划分，避免 train/val 泄漏。
音频归一化（§4.1）：per-dataset 均值方差，这里用 Welford 流式累加，10h 也不爆内存。
"""
import argparse
import json
import os
import time

import numpy as np

from serialize import serialize_recording, N_NOTES, VEL_BUCKETS


class Welford(object):
    """流式均值/方差（sum/sumsq 向量化；13k 段也不会退化成逐帧 Python 循环）。"""
    def __init__(self, dim):
        self.n = 0
        self._s = np.zeros(dim, dtype=np.float64)
        self._ss = np.zeros(dim, dtype=np.float64)

    def add(self, block):
        block = np.asarray(block, dtype=np.float64)
        if block.ndim == 1:
            block = block[None, :]
        self.n += int(block.shape[0])
        self._s += block.sum(axis=0)
        self._ss += (block * block).sum(axis=0)

    @property
    def mean(self):
        return self._s / max(1, self.n)

    @property
    def std(self):
        if self.n < 2:
            return np.zeros_like(self._s)
        m = self.mean
        var = self._ss / (self.n - 1) - (self.n / (self.n - 1.0)) * m * m
        return np.sqrt(np.maximum(var, 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", nargs="?", default="recordings")
    ap.add_argument("--hop-ms", type=float, default=5.0)
    ap.add_argument("--split", type=str, default="0.8,0.1,0.1")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--force", action="store_true", help="强制重算 features.npz")
    ap.add_argument("--verbose", action="store_true", help="逐条打印每个录制")
    ap.add_argument("--strict", action="store_true",
                    help="任一录制序列化失败就立即报错退出（默认跳过）")
    args = ap.parse_args()

    ratios = [float(x) for x in args.split.split(",")]
    assert abs(sum(ratios) - 1.0) < 1e-3, "split 比例之和必须为 1"

    rec_root = args.recordings
    # 一段录制 = 任意含 events.jsonl 的目录（目录层级照搬源 MIDI 目录，故递归扫描）
    names = []
    for dp, dns, fns in os.walk(rec_root):
        if "events.jsonl" in fns:
            names.append(os.path.relpath(dp, rec_root))
            dns[:] = []                        # 命中即止，不再深入
    names.sort()
    if not names:
        print("未在 %s 找到含 events.jsonl 的录制目录" % rec_root, flush=True)
        return
    print("发现 %d 个录制目录，开始序列化..." % len(names), flush=True)

    mel_in_s = Welford(128)
    cqt_in_s = Welford(128)
    mel_out_s = Welford(128)
    cqt_out_s = Welford(128)

    entries = []
    bad = []
    t0 = last = time.time()
    for i, name in enumerate(names, 1):
        rec_dir = os.path.join(rec_root, name)
        npz = os.path.join(rec_dir, "features.npz")
        try:
            serialize_recording(rec_dir, hop_ms=args.hop_ms, force=args.force)
            # 读回 + 校验：损坏/截断的 npz（例如渲染进程被强杀时写了一半）
            # 会在解压时抛 BadZipFile / zlib.error，必须在这里兜住
            z = np.load(npz, allow_pickle=False)
            try:
                has_out = "mel_out" in z.files   # audio_out_dup 时没有 *_out
                mel_in = z["mel_in"]
                cqt_in = z["cqt_in"]
                mel_out = z["mel_out"] if has_out else mel_in
                cqt_out = z["cqt_out"] if has_out else cqt_in
                meta = json.loads(str(z["meta"][0]))
            finally:
                z.close()
            if mel_in.shape[0] != int(meta["n_frames"]):
                raise ValueError("帧数不一致 %s vs meta %s"
                                 % (mel_in.shape[0], meta["n_frames"]))
        except Exception as e:  # noqa: BLE001
            if getattr(args, "strict", False):
                print("!!! 读取失败，立即停止：%s: %s" % (name, e), flush=True)
                raise
            print(" 跳过 %s: %s" % (name, e), flush=True)
            bad.append(name)
            continue
        mel_in_s.add(mel_in)
        cqt_in_s.add(cqt_in)
        mel_out_s.add(mel_out)
        cqt_out_s.add(cqt_out)
        entries.append({
            "rec_id": name,
            "features": os.path.join(name, "features.npz"),
            "n_frames": int(meta["n_frames"]),
            "n_midi_events": int(meta["n_midi_events"]),
            "duration_sec": float(meta["duration_sec"]),
        })
        now = time.time()
        if args.verbose or i == len(names) or (now - last) >= 5.0:
            last = now
            el = now - t0
            print("  [%d/%d %.1f%%] %s  frames=%d dur=%.2fs  累计 %.1fs音频  已用 %.1fmin"
                  % (i, len(names), 100.0 * i / len(names), name,
                     meta["n_frames"], meta["duration_sec"],
                     sum(e["duration_sec"] for e in entries), el / 60.0),
                  flush=True)

    # 按演奏片段划分 train/val/test（确定性洗牌）
    rng = np.random.RandomState(args.seed)
    idx = np.arange(len(entries))
    rng.shuffle(idx)
    n = len(entries)
    n_train = int(round(ratios[0] * n))
    n_val = int(round(ratios[1] * n))
    splits = {}
    for i, j in enumerate(idx):
        if i < n_train:
            s = "train"
        elif i < n_train + n_val:
            s = "val"
        else:
            s = "test"
        splits[entries[j]["rec_id"]] = s
    for e in entries:
        e["split"] = splits[e["rec_id"]]

    stats = {
        "n_recordings": len(entries),
        "total_frames": int(sum(e["n_frames"] for e in entries)),
        "total_duration_sec": round(sum(e["duration_sec"] for e in entries), 1),
        "n_notes": N_NOTES,
        "vel_buckets": VEL_BUCKETS,
        "hop_ms": args.hop_ms,
        "splits": {
            "train": sum(1 for e in entries if e["split"] == "train"),
            "val": sum(1 for e in entries if e["split"] == "val"),
            "test": sum(1 for e in entries if e["split"] == "test"),
        },
        "mel_in_mean": mel_in_s.mean.tolist(),
        "mel_in_std": mel_in_s.std.tolist(),
        "cqt_in_mean": cqt_in_s.mean.tolist(),
        "cqt_in_std": cqt_in_s.std.tolist(),
        "mel_out_mean": mel_out_s.mean.tolist(),
        "mel_out_std": mel_out_s.std.tolist(),
        "cqt_out_mean": cqt_out_s.mean.tolist(),
        "cqt_out_std": cqt_out_s.std.tolist(),
    }
    with open(os.path.join(rec_root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(entries, f, ensure_ascii=False, indent=2)
    with open(os.path.join(rec_root, "dataset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("\n完成：%d 段录制，总时长 %.1fs，总帧数 %d" % (
        stats["n_recordings"], stats["total_duration_sec"], stats["total_frames"]))
    print("  splits:", stats["splits"])
    print("  写出 manifest.json / dataset_stats.json 到 %s" % rec_root)
    bpath = os.path.join(rec_root, "bad_files.txt")
    if bad:
        with open(bpath, "w", encoding="utf-8") as f:
            for n in bad:
                f.write(n + "\n")
        print("  ⚠ %d 段读取失败已跳过（清单 %s）—— 删掉这些 features.npz 后"
              "重跑渲染即可修复" % (len(bad), bpath))
    elif os.path.exists(bpath):
        # 上一轮的清单要清掉，否则会被误读成"这次还有坏文件"
        os.remove(bpath)
        print("  上一轮的 bad_files.txt 已清除（本次 0 个坏段）")


if __name__ == "__main__":
    main()
