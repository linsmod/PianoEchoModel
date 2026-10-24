# -*- coding: utf-8 -*-
"""pack_stats.py -- 从 PACKv01 pack 就地算归一化统计：写 <root>/dataset_stats.json
（兼容层）+ 可选 --stamp 把 mel 统计补录进 pack trailer（单一事实源）。

背景：归一化统计的唯一事实源是 **pack trailer 的 norm**（audio_grid --pack
直出时自动嵌入 mel+cqt 两套）。本脚本的两个用途：
  1. --stamp：老 pack（trailer 只有 cqt 的 mean/std、没有 mel_mean/mel_std）
     从 pack 数组重算 mel 统计并 stamp 进 trailer——补录后 train_bridge 的
     BridgeDataset 直接读 trailer，不再需要 dataset_stats.json；
  2. 兼容产物：无论 stamp 与否都写 <root>/dataset_stats.json（键名与
     build_dataset 一致），供 inference 的 ckpt 绑定口径等旧路径使用。

用法：
  H:\Python\Python310\python.exe pack_stats.py --pack F:\\packs\\music_composed.pack --root dataset/music_composed [--stamp]
"""
import argparse
import json
import os
import time

import numpy as np

import packio

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True,
                    help="PACKv01 单文件（packio.PackReader 可读）")
    ap.add_argument("--root", required=True,
                    help="数据集根目录，统计写 <root>/dataset_stats.json")
    ap.add_argument("--stamp", action="store_true",
                    help="把 mel 统计补录进 pack trailer（老 pack 补一次即可）")
    args = ap.parse_args()

    rd = packio.PackReader(args.pack)
    hop_ms = float((rd.norm or {}).get("hop_ms", 6.0))
    names = sorted(rd.segs.keys())
    print("pack=%s  段数=%d  hop=%.1fms  内嵌norm=%s"
          % (args.pack, len(names), hop_ms, "有" if rd.norm else "无"),
          flush=True)

    s = {"mel_in": None, "cqt_in": None}     # 每键 [sum, sumsq, n]
    n_frames = 0
    t0 = last = time.time()
    for i, name in enumerate(names):
        a = rd.arrays(name)
        T = rd.segs[name][1]
        n_frames += T
        for key in ("mel_in", "cqt_in"):
            x = a[key].astype(np.float64)
            acc = s[key]
            if acc is None:
                acc = s[key] = [np.zeros(x.shape[1]), np.zeros(x.shape[1]), 0]
            acc[0] += x.sum(axis=0)
            acc[1] += (x * x).sum(axis=0)
            acc[2] += x.shape[0]
        now = time.time()
        if (i + 1) % 20 == 0 or (i + 1) == len(names) or now - last >= 10:
            last = now
            print("  [%d/%d] frames=%d  已用 %.1fmin"
                  % (i + 1, len(names), n_frames, (now - t0) / 60),
                  flush=True)

    stats = {
        "n_recordings": len(names),
        "total_frames": int(n_frames),
        "total_duration_sec": round(n_frames * hop_ms / 1000.0, 1),
        "hop_ms": hop_ms,
        "source_pack": os.path.abspath(args.pack),
    }
    for key in ("mel_in", "cqt_in"):
        acc = s[key]
        if acc is None or acc[2] == 0:
            raise SystemExit("pack 里没有 %s 数据，无法统计" % key)
        mean = acc[0] / acc[2]
        var = np.maximum(acc[1] / acc[2] - mean * mean, 0.0)
        stats[key + "_mean"] = mean.tolist()
        stats[key + "_std"] = np.sqrt(var).tolist()

    out = os.path.join(args.root, "dataset_stats.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False)
    # --stamp：把 mel 统计补录进 trailer（唯一事实源）。cqt 的 mean/std 已在
    # trailer（audio_grid 直出时嵌入），不动它，只补缺失的 mel_mean/mel_std。
    if args.stamp:
        norm = dict(rd.norm or {})
        rd.close()                       # Windows：mmap 不释放就没法 truncate
        if s["mel_in"] is None:
            print("pack 里没有 mel_in 数组，无法 stamp", flush=True)
        else:
            for key in ("mel_in", "cqt_in"):
                acc = s[key]
                if acc is None or acc[2] == 0:
                    continue
                m = acc[0] / acc[2]
                v = np.maximum(acc[1] / acc[2] - m * m, 0.0)
                # 输入特征统计，键名与 295 bin 网格的 mean/std（train_acoustic
                # 目标口径）区分开
                norm["mel_mean" if key == "mel_in" else "cqt_mean"] = m.tolist()
                norm["mel_std" if key == "mel_in" else "cqt_std"] = \
                    np.sqrt(v).tolist()
            packio.stamp_norm(args.pack, norm)
            print("已把 mel/cqt 输入特征统计补录进 trailer：%s" % args.pack,
                  flush=True)
    print("完成：%d 段 / %d 帧 / %.1fs 音频 -> %s%s"
          % (len(names), n_frames, stats["total_duration_sec"], out,
             "（trailer 已补 mel）" if args.stamp else ""),
          flush=True)


if __name__ == "__main__":
    main()
